"""Package and compartment hypotheses from calibrated RGB observations."""
from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np
from poliact.perception.rgb_geometry import pixel_rays, project_points, triangulate_rays


CAN = .074      # lid to base, from multi-view RGB
DIAMETER = .065
RIM = .128
CARTON = .013


def on_plane(cam, uv, z):
    origin, ray = pixel_rays(cam, np.asarray(uv).reshape(-1,2))
    scale = (z - origin[2]) / np.minimum(-1e-6, ray[:,2])
    return origin[:2] + scale[:,None]*ray[:,:2]


def wood(rgb):
    r,g,b = np.moveaxis(rgb.astype(np.float32),-1,0)
    return (r > 85) & (b > .71*r) & (b < .92*r) & (r>g) & (g>b)


def stereo_plane(first, second, initial_z):
    """Sweep horizontal planes, comparing texture in common support pixels."""
    h,w = first.rgb.shape[:2]
    stride = max(4,w//85)
    v,u = np.mgrid[stride:int(.73*h):stride,stride:w-stride:stride]
    a = first.rgb[v,u]
    keep = wood(a)
    if keep.sum() < 100:
        return None
    a = a[keep].astype(np.float32)
    o,rays = pixel_rays(first,np.column_stack((u[keep],v[keep])))
    if np.linalg.norm(o-second.camera_to_world[:3,3]) < .052:
        return None
    rays /= rays[:,2:]
    b = second.rgb.astype(np.float32)

    def cost(z):
        uv,_ = project_points(second,o+(z-o[2])*rays)
        warped = cv2.remap(b,uv[:,None].astype(np.float32),None,cv2.INTER_LINEAR)[:,0]
        valid = wood(warped) & (uv[:,1]<.73*h)
        if valid.sum() < max(80,len(a)*.25):
            return np.inf
        error = warped[valid]-a[valid]
        error -= np.median(error,axis=0)
        return np.minimum(np.abs(error),10).mean()

    grid = initial_z - np.arange(.11,.42,.005)
    values = [cost(z) for z in grid]
    center = grid[np.argmin(values)]
    if not np.isfinite(min(values)):
        return None
    fine = center + np.arange(-.005,.0051,.0005)
    quality,z = min((cost(z),z) for z in fine)
    if quality < .72*np.median(values) and quality < 3:
        return float(z)
    return None


def support_height(cams, initial_z):
    for a,b in combinations(cams,2):
        if max(a.camera_to_world[2,2],b.camera_to_world[2,2]) < -.85:
            z = stereo_plane(a,b,initial_z)
            if z is not None:
                return z
    # Fallback for a smooth table. Triangulate round lid centers and infer
    # the surface beneath the can from the physical package height.
    rays = []
    for cam in cams:
        for c in blobs(metal(cam)):
            x,y,w,h = cv2.boundingRect(c)
            if .54 <= h/w <= 1.18 and cv2.contourArea(c) > .52*w*h:
                origin,dirs = pixel_rays(cam,[[x+w/2,y+h/2]])
                rays.append((origin,dirs[0],w/cam.intrinsics[0,0]))
    estimates = []
    for (a,u,s),(b,v,t) in combinations(rays,2):
        if u@v > .995 or np.linalg.norm(a-b)<.04:
            continue
        p,e = triangulate_rays([a,b],[u,v])
        if e < .005 and .04 < initial_z-p[2] < .34 and abs(np.linalg.norm(p-a)*s-DIAMETER)<.018:
            estimates.append(p[2]-CAN)
    return float(np.median(estimates)) if estimates else None


def metal(cam):
    r,g,b = cv2.split(cam.rgb.astype(np.float32))
    return (b > r+3) & (b > g+1) & (b<160) & (r>18)


def label(cam):
    r,g,b = cv2.split(cam.rgb.astype(np.float32))
    red = (r>27) & (r>1.65*g) & (r>1.8*b)
    green = (g>19) & (g>1.72*r) & (g>1.45*b)
    return red,green


def blobs(mask, gap=.005):
    k = max(3, int(mask.shape[1]*gap) | 1)
    binary = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    contours = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for contour in contours:
        if cv2.contourArea(contour) >= mask.size*.00011:
            yield contour.reshape(-1,2)


@dataclass
class Item:
    xy: np.ndarray
    score: float
    long: float
    short: float
    axis: np.ndarray
    height: float
    flat: bool = False

    def slots(self):
        offset = .25*self.long*self.axis
        return np.array([self.xy-offset,self.xy+offset])


def fit(xy, score, height):
    box = cv2.boxPoints(cv2.minAreaRect(xy.astype(np.float32)))
    edges = box[1:3]-box[:2]
    lens = np.linalg.norm(edges,axis=1)
    axis = edges[np.argmax(lens)]/max(1.e-6,max(lens))
    return Item(box.mean(axis=0).astype(float),score,max(lens),min(lens),axis,height)


def candidates(cam, table, kind):
    rgb = cam.rgb
    overhead = cam.camera_to_world[2,2] < -.85
    if kind == 'rack':
        # The two open compartments share a bright neutral rim.
        # Normalize against the visible tabletop. A fixed threshold can
        # erase the connecting rim under even modest exposure changes.
        sample = rgb[::4,::4]
        reference = sample[:,:,0][wood(sample)]
        level = np.median(reference) if reference.size>80 else 155.
        neutral = np.ptp(rgb,axis=2) < .09*level
        masks = [(neutral & (rgb[:,:,0]>.90*level),RIM,(.24,.21),.006,1.)]
    elif kind == 'cookies':
        h,s,v = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
        masks = [((s>69)&(h<28)&(v>52),CARTON,(.086,.063),.011,1.)]
    else:
        red,green = label(cam)
        masks = [(metal(cam),CAN,(DIAMETER,DIAMETER),.005,1.)]
        if overhead:
            masks.append((green|red,DIAMETER,(CAN,DIAMETER),.012,.31))
    for mask,height,size,gap,weight in masks:
        for contour in blobs(mask,gap):
            pts = on_plane(cam,contour,table+height)
            item = fit(pts,weight,height)
            ratio = np.array([item.long,item.short])/size
            if min(ratio)<.46 or max(ratio)>1.55:
                continue
            item.score *= np.exp(-2.6*np.linalg.norm(np.log(ratio)))
            u,v,w,h = cv2.boundingRect(contour)
            if min(u,v,mask.shape[1]-u-w,mask.shape[0]-v-h)<=1:
                item.score *= .19
            patch = np.s_[v:v+h,u:u+w]
            if kind=='sauce':
                if height == DIAMETER:
                    if not (green[patch].any() and red[patch].any()):
                        continue
                    item.flat = True
                elif not overhead:
                    region = np.s_[v:v+3*h,u:u+w]
                    if green[region].any() and red[region].any():
                        item.score *= 1.8
                    else:
                        item.score *= .36
            elif kind=='cookies':
                r,g,b = cv2.split(rgb[patch].astype(float))
                if np.count_nonzero((r>1.6*g)&(r>77))<.012*w*h:
                    item.score *= .25
            yield item


def estimate(cams, table, kind, exclude=(), prior=None):
    pool = []
    for k,cam in enumerate(cams):
        for item in candidates(cam,table,kind):
            if any(np.linalg.norm(item.xy-xy)<.069 for xy in exclude):
                continue
            if prior is not None:
                d = np.linalg.norm(item.xy-prior)
                item.score *= .05+np.exp(-.5*(d/.044)**2)
            pool.append((k,item))
    best,result = 0.,None
    for _,item in pool:
        by_view = {}
        for k,p in pool:
            d = np.linalg.norm(p.xy-item.xy)
            by_view[k] = max(by_view.get(k,0),p.score*np.exp(-.5*(d/.023)**2))
        score = item.score+sum(by_view.values())
        if score>best:
            result,best = item,score
    return result


def lid_direction(cams, obj, table):
    """Disambiguate end faces from the color and texture of the lid."""
    axis = np.r_[obj.axis,0.]
    transverse = np.array([-axis[1],axis[0],0.])
    origin = np.r_[obj.xy,table+obj.height/2]
    radius = obj.height/2
    fractions = np.linspace(-.76,.76,15)
    x,y = np.meshgrid(fractions,fractions)
    disc = (x*x+y*y)<.56
    samples = radius*(x[disc,None]*transverse+y[disc,None]*[0,0,1])
    scores = []
    for sign in (-1,1):
        end = origin+sign*axis*obj.long*.5
        evidence = []
        for cam in cams:
            eye = cam.camera_to_world[:3,3]-end
            visibility = sign*axis.dot(eye)/np.linalg.norm(eye)
            if visibility < .19:
                continue
            uv,depth = project_points(cam,end+samples)
            u,v = np.rint(uv).astype(int).T
            h,w = cam.rgb.shape[:2]
            if min(depth)<=0 or min(u)<0 or min(v)<0 or max(u)>=w or max(v)>=h:
                continue
            colors = cam.rgb[v,u].astype(float)
            contrast = np.std(colors.mean(axis=1))/50.
            chroma = np.median(np.ptp(colors,axis=1))/100.
            evidence.append((visibility,contrast+.5*chroma+metal(cam)[v,u].mean()))
        scores.append(np.average([e[1] for e in evidence],weights=[e[0] for e in evidence]) if evidence else None)
    if all(s is None for s in scores):
        return None
    return axis*(1 if (scores[1] if scores[1] is not None else .6) > (scores[0] if scores[0] is not None else .6) else -1)


def can_near(cam, xyz, radius):
    uv,depths = project_points(cam,[xyz])
    if depths[0]<=0:
        return False
    r = max(4,int(cam.intrinsics[0,0]*radius/depths[0]))
    x,y = np.round(uv[0]).astype(int)
    if x+r<=0 or y+r<=0:
        return False
    patch = np.s_[max(0,y-r):y+r,max(0,x-r):x+r]
    red,green = label(cam)
    return (green[patch].sum()>.009*r*r and red[patch].sum()>.012*r*r) or metal(cam)[patch].sum()>.095*r*r
