"""Calibrated front proposals and joint edge fitting of the two wooden boxes."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import differential_evolution
from poliact.perception.rgb_geometry import pixel_ray, intersect_horizontal_plane


def unit(v):
    return v / max(np.linalg.norm(v), 1e-8)


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def basis(camera):
    right = unit(camera.camera_to_world[:2, 0])
    return np.stack([right, [-right[1], right[0]]], axis=1)


def regions(mask, area=12, close=3):
    m = mask.astype(np.uint8)
    if close:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) >= area:
            yield c


def wood(rgb):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    # Dark, low-chroma stained timber is distinguishable from the brighter
    # table and saturated chairs even in deep shadow.
    return ((s < 111) & (v < 65) & (v>12)) | ((h >= 5) & (h <= 25) & (s > 66) & (s<149) & (v >= 65) & (v < 172))


def proposals(cam):
    """Rank pairs of similarly sized front silhouettes. Return approximate top pixels."""
    h, w = cam.rgb.shape[:2]
    hsv = cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV)
    dark = (hsv[:,:,1]<110)&(hsv[:,:,2]<64)
    blocks = []
    for c in regions(dark,.006*h*w,3):
        x,y,a,b = cv2.boundingRect(c)
        if .07*w<a<.38*w and .12*h<b<.54*h and .46<a/b<1.65 and cv2.contourArea(c)>.54*a*b:
            # Ignore thin handles that project beyond the carcass.
            cut=dark[y:y+b,x:x+a]
            cols=np.where(cut.sum(0)>.55*b)[0]
            rows=np.where(cut.sum(1)>.5*a)[0]
            if len(cols)>.53*a and len(rows)>.5*b:
                blocks.append([x+(cols[-1]+cols[0])/2,y+.245*rows[-1],cols[-1]-cols[0]+1,rows[-1]+1])
    if len(blocks)>=2:
        def pair_score(pair):
            p,q = pair
            return abs(np.log(p[2]/q[2]))+abs(np.log(p[3]/q[3]))+.6*abs(p[1]-q[1])/p[3]+.4*abs(np.log(p[2]/p[3]/.72))
        return list(map(np.array,min(((p,q) for i,p in enumerate(blocks) for q in blocks[i+1:]),key=pair_score)))
    m = wood(cam.rgb)
    candidates = []
    for c in regions(m, h*w*.007, max(3, int(.016*w))):
        x, y, a, b = cv2.boundingRect(c)
        if .075*w < a < .51*w and .085*h < b < .74*h and .43 < a/b < 2.7:
            candidates.append((cv2.contourArea(c)*min(a/b,b/a)**.4, x+a/2, y+.21*b, a, b))
    candidates.sort(reverse=True)
    if len(candidates) >= 2:
        _, a, b = max((np.sqrt(a[0]*b[0])*min(a[3], b[3])/max(a[3], b[3]), a, b)
                      for i, a in enumerate(candidates) for b in candidates[i+1:])
        return [np.array(a[1:]), np.array(b[1:])]
    # A connected table or partial occlusion can spoil the silhouettes. Vote
    # for pairs of long horizontal seams, pooling votes over the drawer fronts.
    edges = cv2.Canny(cam.rgb, 35, 95)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 25, minLineLength=.09*w, maxLineGap=.018*w)
    seams = []
    for x,y,u,v in ([] if lines is None else lines[:,0]):
        if abs(y-v) < .22*abs(x-u) and .09*w < abs(u-x) < .42*w:
            seams.append([(u+x)*.5,(y+v)*.5,abs(u-x)])
    out = [np.array(a[1:]) for a in candidates]
    for _ in range(2-len(out)):
        pts = np.asarray([q for q in seams if all(abs(p[0]-q[0]) > .63*p[2] for p in out)])
        if len(pts) == 0:
            break
        groups = [pts[(abs(pts[:,0]-x)<.05*w)&(abs(pts[:,1]-y)<.3*h)] for x,y,_ in pts]
        g = max(groups, key=lambda a: a[:,2].sum())
        width = np.percentile(g[:,2],75)
        out.append(np.array([np.median(g[:,0]), np.min(g[:,1])+.12*width,width,width]))
    return out


@dataclass
class Top:
    xy: np.ndarray
    z: float
    axes: np.ndarray
    size: np.ndarray
    height: float
    quality: float

    def local(self, xy):
        return (xy-self.xy) @ self.axes

    def margin(self, xy):
        return np.min(self.size*.5 - abs(self.local(xy)))


class EdgeImage:
    def __init__(self, camera):
        gray = cv2.cvtColor(camera.rgb, cv2.COLOR_RGB2GRAY)
        self.cam = camera
        self.h, self.w = gray.shape
        self.origin = camera.camera_to_world[:3,3]
        self.proj = camera.intrinsics @ camera.camera_to_world[:3,:3].T
        edges = cv2.Canny(cv2.GaussianBlur(gray,(3,3),.75), 24, 68)
        dist = cv2.distanceTransform(255-edges, cv2.DIST_L2, 3)
        self.score = (.64*np.exp(-dist/2.5) + .36*np.exp(-dist/12)).astype('f')
        self.timber = cv2.GaussianBlur(wood(camera.rgb).astype('f'), (9,9), 3)

    def sample(self, points, timber=False):
        rays = (points-self.origin) @ self.proj.T
        uv = (rays[...,:2]/np.maximum(.01, rays[...,2:])).astype('f')
        return cv2.remap(self.timber if timber else self.score, uv, None, cv2.INTER_LINEAR)


def lid_observations(cam):
    """Find complete rectangular top faces, accounting for hand-camera tilt."""
    hue,sat,val = cv2.split(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV))
    mask = (hue>4)&(hue<27)&(sat>34)&(sat<113)&(val>22)&(val<82)
    h,w = mask.shape
    for c in regions(mask,.02*w*h,5):
        x,y,a,b = cv2.boundingRect(c)
        if min(x,y,w-x-a,h-y-b)<3 or y+b>.848*h:
            continue
        # Rectify onto a temporary plane one meter below the camera. Both
        # dimensions scale linearly with the actual range to the top surface.
        o = cam.camera_to_world[:3,3]
        rays = np.column_stack([c[:,0],np.ones(len(c))]) @ np.linalg.inv(cam.intrinsics).T
        rays = rays @ cam.camera_to_world[:3,:3].T
        if np.any(rays[:,2]>-.35):
            continue
        q = (-rays[:,:2]/rays[:,2:]).astype('f')
        rect = cv2.minAreaRect(q)
        short,long = sorted(rect[1])
        if not .61<short/long<.89:
            continue
        cover = cv2.contourArea(q)/(short*long)
        if cover<.5:
            continue
        corners = cv2.boxPoints(rect)
        edges = np.diff(corners,axis=0)[:2]
        direction = unit(edges[np.argmin(np.linalg.norm(edges,axis=1))])
        yield o,np.array(rect[0]),long,short,direction,cover


def lid_fit(front, views, box):
    """Use wrist edge scale and front-to-wrist parallax for a shared top pose."""
    axes = basis(front.cam)
    u,v,a,b = box
    origin,ray = pixel_ray(front.cam,u,v)
    hypotheses = []
    for view in views:
        for o,unit_xy,long,short,direction,cover in lid_observations(view.cam):
            # Intersect the two center rays with a family of horizontal planes.
            z_scale = o[2]-.254/long
            slope = ray[:2]/ray[2]+unit_xy
            offset = origin[:2]-origin[2]*ray[:2]/ray[2]-o[:2]-o[2]*unit_xy
            delta = offset+z_scale*slope
            if np.linalg.norm(delta)>.092:
                continue
            z = z_scale-.24*delta.dot(slope)/max(.4,slope.dot(slope))
            if direction@axes[:,0]<0:
                direction = -direction
            angle = np.arctan2(direction@axes[:,1],direction@axes[:,0])
            xy = o[:2]+unit_xy*(o[2]-z)
            weight = cover**2/(1+(np.linalg.norm(delta)/.03)**2+(np.linalg.norm(unit_xy)/.52)**2)
            hypotheses.append((np.r_[xy,z,short*(o[2]-z),long*(o[2]-z),angle],weight))
    if not hypotheses:
        return None
    pts,wts = map(np.asarray,zip(*hypotheses))
    def median(a):
        idx = np.argsort(a)
        return a[idx[np.searchsorted(wts[idx].cumsum(),wts.sum()*.5)]]
    center = np.array([median(col) for col in pts.T])
    xy,z = center[:2],center[2]
    frame = axes@rotation(center[5])
    size = center[3:5]
    _,bottom = pixel_ray(front.cam,u,v+.755*(b-1))
    near = xy-frame[:,1]*size[1]/2
    depth = (near-origin[:2])@axes[:,1]/(bottom[:2]@axes[:,1])
    height = z-(origin[2]+bottom[2]*depth)
    return Top(xy,z,frame,size,np.clip(height,.17,.25),wts.sum())


def estimate(front, views, box, start_z):
    top = lid_fit(front,views,box)
    if top is not None:
        return top
    return edge_fit(front,views,box,start_z)


def edge_fit(front, views, box, start_z):
    """Intersect the rays to a proposed lid and fit physical dimensions to all views.

    Cabinet dimensions are weak size priors. Both surface elevations, planar
    translation and rotation are continuous variables in the edge fit.
    """
    u,v,a,b = box
    axes = basis(front.cam)
    origin, ray = pixel_ray(front.cam,u,v)
    far = axes[:,1]
    t = np.linspace(.035,.965,15)[None,:,None]
    def unpack(p):
        offx,offy,z,width,depth,height,angle = p
        center = origin + ((z-origin[2])/ray[2])[:,None]*ray
        center[:,:2] += np.stack([offx,offy],1) @ axes.T
        axis = np.cos(angle)[:,None]*axes[:,0]+np.sin(angle)[:,None]*far
        side = np.column_stack([-axis[:,1],axis[:,0]])
        x = np.column_stack([axis*width[:,None]/2, np.zeros(len(z))])
        y = np.column_stack([side*depth[:,None]/2, np.zeros(len(z))])
        dz = np.zeros_like(x)
        dz[:,2] = height
        return center, x, y, dz

    def loss(p):
        c,x,y,d = unpack(p)
        corners = [c-x-y,c+x-y,c+x+y,c-x+y]
        def line(a,b):
            return a[:,None,:]*(1-t) + b[:,None,:]*t
        lid = np.concatenate([line(corners[i-1],corners[i]) for i in range(4)],1)
        lo, hi = corners[:2]
        face = np.concatenate([line(lo,lo-d),line(hi,hi-d),line(lo-d,hi-d)],1)
        paint = np.concatenate([line(lo+f*(hi-lo)-.05*d,lo+f*(hi-lo)-.95*d) for f in (.2,.6,.8)],1)
        score = front.sample(lid).mean(1) + .8*front.sample(face).mean(1) + .24*front.sample(paint,True).mean(1)
        if views:
            wrist = np.stack([view.sample(lid) for view in views])
            score += .98*wrist.max(0).mean(1) + .54*wrist.mean((0,2))
        # Keep separate front proposals associated while refining the boxes.
        reg = .042*((p[0]/.06)**2+(p[1]/.095)**2) + .022*(p[6]/.18)**2
        reg += .041*(((p[3]-.193)/.036)**2+((p[4]-.254)/.045)**2+((p[5]-.21)/.042)**2)
        return reg-score
    bounds = [(-.09,.09),(-.15,.15),(start_z-.17,min(origin[2]-.08,start_z+.14)),
              (.15,.33),(.13,.31),(.105,.285),(-.32,.32)]
    result = differential_evolution(loss,bounds,seed=0, vectorized=True, updating='deferred',
                                    maxiter=68, popsize=14, polish=False,tol=.001)
    p = result.x
    c = unpack(p[:,None])[0][0]
    return Top(c[:2],c[2],axes @ rotation(p[6]),p[3:5],p[5],-result.fun)


def aim(cam, uv, z):
    return intersect_horizontal_plane(cam, float(uv[0]),float(uv[1]),float(z))
