"""Calibrated RGB landmarks and clearance geometry in the measured table frame."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import project_points, pixel_rays, triangulate_views_robust

norm = np.linalg.norm
# Metric dimensions estimated by stereo on the lid and the printed face of the packet.
CAN = .072
PACK = .013


def plane(cam,pixels,z):
    o,r = pixel_rays(cam,np.asarray(pixels,float).reshape(-1,2))
    return (o+r*((z-o[2])/np.minimum(-1e-6,r[:,2:3])))[:,:2]


def project(cam,point):
    uv,d = project_points(cam,np.asarray(point).reshape(1,3))
    return uv[0] if d[0]>0 else np.full(2,-10000.)


def tabletop(cam):
    h,s,v = cv2.split(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV))
    return (s<81)&(s>26)&(h>7)&(h<25)&(v>98)


def edge_height(front,wrist):
    # The front lip defines a plane of rays. Intersect it with many independent
    # rays on the matching wood boundary in the downward-looking camera.
    v = front.rgb.max(2).astype(float)
    dv = np.maximum(0,v[:-1]-v[1:])*(v[:-1]>115)
    j = dv.sum(1).argmax()+1
    of,rays = pixel_rays(front,np.array([[0,j],[v.shape[1],j]]))
    n = np.cross(*rays)
    wood = tabletop(wrist)
    row = np.diff(wood.astype(int),axis=0).sum(axis=1).argmax()+1
    pix = np.argwhere(wood[1:]&~wood[:-1])[:,::-1]+[.5,1]
    pix = pix[np.abs(pix[:,1]-row)<10]
    if len(pix)<.26*wood.shape[1]:
        return None
    o,d = pixel_rays(wrist,pix)
    good = np.abs(d@n)>1e-4
    if not np.any(good):
        return None
    d = d[good]
    z = o[2]+d[:,2]*((of-o)@n/(d@n))
    est = float(np.median(z))
    if np.median(np.abs(z-est))<.004 and .16<o[2]-est<.75:
        return est
    return None


def support(views,home):
    valid = [z for c in views[1:] if (z:=edge_height(views[0],c)) is not None]
    if valid:
        return float(np.median(valid))
    # A small, planar landmark can also supply a stereo estimate.
    for kind,height in [('sauce',CAN),('cookies',PACK)]:
        cams,points = [],[]
        for c in views:
            choices = list(candidates(c,kind,home[2]-.24,height))
            if choices:
                best = max(choices,key=lambda obj:obj[-1])
                cams.append(c)
                points.append(best[1])
        if len(points)>1:
            try:
                xyz,err,_,_ = triangulate_views_robust(cams,points,max_reproj_px=5)
                if err<.006 and .12<home[2]-xyz[2]+height<.36:
                    return float(xyz[2]-height)
            except (ValueError,RuntimeError,np.linalg.LinAlgError):
                pass
    return None


@dataclass
class Item:
    xy: np.ndarray
    height: float
    yaw: float
    score: float


@dataclass
class Oven:
    hinge: np.ndarray
    side: np.ndarray
    out: np.ndarray
    span: float
    height: float

    @property
    def mouth(self):
        return self.hinge+.50*self.span*self.side

    def arc(self,angle):
        return (np.cos(angle)*self.side+np.sin(angle)*self.out,
                np.cos(angle)*self.out-np.sin(angle)*self.side)

    def handle(self,angle):
        r,n = self.arc(angle)
        return self.hinge+(self.span-.023)*r+.036*n

    def clearance(self,xy):
        p = xy-self.hinge
        u,v = p@self.side,p@self.out
        theta = np.clip(np.arctan2(v,u),0,1.91)
        radial = self.arc(theta)[0]
        swing = norm(p-np.clip(p@radial,0,self.span)*radial)
        cabinet = norm(p-np.clip(u,0,self.span+.09)*self.side-np.clip(v,-.23,0)*self.out)
        return min(swing,cabinet)


def oven_from(cam,z):
    # The microwave is a dark neutral cabinet with a visible top and side.
    # Its feet raise the bottom corners ~30 mm off the measured surface.
    _,s,v = cv2.split(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV))
    dark = ((v<70)&(s<75)).astype('uint8')
    h,w = dark.shape
    options = []
    for cnt in cv2.findContours(dark,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,b,a = cv2.boundingRect(cnt)
        if not (.09*w<b<.52*w and .13*h<a<.56*h and y>0 and y+a<h):
            continue
        pts = cnt[:,0,:]
        bottom = pts[pts[:,1]>=y+a-2,0]
        top = pts[pts[:,1]<=y+1,0]
        if len(bottom)<2 or len(top)<2:
            continue
        # Fit both possible faces. The long dark seam between the door and
        # the top of the housing distinguishes the two even after translation.
        ends = plane(cam,[[fn(bottom)+.5,y+a-.5] for fn in (min,max)],z+.030)
        far = plane(cam,[[fn(top)+.5,y] for fn in (min,max)],z+.213)
        if not .15 < norm(ends[0]-ends[1]) < .285:
            continue
        def seam(i):
            across = ends[1-i]-ends[i]
            along = np.linspace(.15,.85,25)[:,None]*(far[i]-ends[i])+ends[i]
            strips = along+np.linspace(.009,.030,14)[:,None,None]*across/norm(across)
            pts = strips.reshape(-1,2)
            uv,_ = project_points(cam,np.c_[pts,np.full(len(pts),z+.213)])
            col,row = uv.astype(int).T
            values = v[row.clip(0,h-1),col.clip(0,w-1)].reshape(len(strips),-1)
            return np.median(values,axis=1).min()
        lead,end = (min,max) if seam(0)<=seam(1) else (max,min)
        base,back = plane(cam,[[lead(bottom)+.5,y+a-.5],[end(bottom)+.5,y+a-.5]],z+.030)
        corner = plane(cam,[[lead(top)+.5,y]],z+.213)[0]
        if not (.15<norm(base-back)<.285 and .24<norm(corner-base)<.45):
            continue
        out = (base-back)/norm(base-back)
        side = np.array([-out[1],out[0]])
        # Infer hinge and handle along the case using the active door fraction.
        case = abs((base-corner)@side)
        first = corner if (base-corner)@side>0 else base
        hinge = first+.004*side+(.5*(base+corner)-first)@out*out
        options.append((cv2.contourArea(cnt),Oven(hinge,side,out,.748*case,.213)))
    return max(options,key=lambda pair:pair[0])[1] if options else None


def opening(cam,before,z,oven,threshold=.34):
    """Match a projected door edge to newly dark pixels after arm withdrawal."""
    angles = np.linspace(.12,2.25,72)
    radial = np.cos(angles[:,None])*oven.side+np.sin(angles[:,None])*oven.out
    strip = oven.hinge+oven.span*np.linspace(.25,.95,23)[None,:,None]*radial[:,None,:]
    pts = strip.reshape(-1,2)

    def edge(dz):
        uv,d = project_points(cam,np.c_[pts,np.full(len(pts),z+oven.height+dz)])
        x,y = np.floor(uv).astype(int).T
        h,w = cam.rgb.shape[:2]
        valid = (x>=0)&(y>=0)&(x<w)&(y<h)&(d>0)
        x,y = x.clip(0,w-1),y.clip(0,h-1)
        v = cam.rgb[y,x].max(1).astype(float)
        newly_dark = (v<66)&(before[y,x].max(1)>v+17)&valid
        return newly_dark.reshape(len(angles),-1).mean(1)

    scores = edge(-.010)-.8*edge(.018)
    best = scores.argmax()
    return float(angles[best]) if scores[best]>threshold else None


def wrist_opening(cam,z,oven):
    """Inspect the top of the panel from above without a reference image."""
    angles = np.linspace(.15,2.25,71)
    r = np.cos(angles[:,None])*oven.side+np.sin(angles[:,None])*oven.out
    n = np.cos(angles[:,None])*oven.out-np.sin(angles[:,None])*oven.side
    strip = oven.hinge+oven.span*np.linspace(.30,.92,25)[None,:,None]*r[:,None,:]
    h,w = cam.rgb.shape[:2]

    def dark(offset):
        xy = (strip+offset*n[:,None,:]).reshape(-1,2)
        uv,d = project_points(cam,np.c_[xy,np.full(len(xy),z+oven.height-.004)])
        x,y = np.floor(uv).astype(int).T
        valid = (d>0)&(x>=0)&(x<w)&(y>=0)&(y<h*.75)
        v = cam.rgb[y.clip(0,h-1),x.clip(0,w-1)].max(1)
        return ((v<78)&valid).reshape(len(angles),-1).mean(1)

    # Score the dark rim with at least one adjacent strip of bare tabletop.
    scores = dark(0)-np.minimum(dark(-.036),dark(.036))
    best = scores.argmax()
    return float(angles[best]) if scores[best]>.28 else None


def masks(cam,kind):
    h,s,v = cv2.split(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV))
    if kind=='sauce':
        # Steel lid, distinct from the red printing on both products.
        m = (h>88)&(h<137)&(s>13)&(s<156)&(v>22)
    else:
        m = (s>83)&(v>53)&((h<32)|(h>169))
    k = max(3,round(cam.rgb.shape[1]/135)|1)
    return cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))


def candidates(cam,kind,z,height):
    mask = masks(cam,kind)
    for cnt in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if area<.00023*mask.size or area<.36*w*h:
            continue
        pts = plane(cam,cnt[:,0,:]+.5,z+height)
        center,(a,b),angle = cv2.minAreaRect(pts.astype('float32'))
        length,width = max(a,b),min(a,b)
        if not (.031<width<.093 and .041<length<.125):
            continue
        if kind=='sauce':
            uv = np.array([x+w/2,y+h/2])
            p = plane(cam,[uv],z+height)[0]
            penalty = abs(length-.064)+abs(width-.061)
        else:
            uv = project(cam,np.r_[center,z+height])
            p = np.array(center)
            penalty = abs(length-.085)+abs(width-.061)
        yaw = np.deg2rad(angle+(90 if a<b else 0))
        score = min(2.,np.sqrt(area/520))*np.exp(-penalty/.020)
        if x==0 or y==0 or x+w>=mask.shape[1] or y+h>=mask.shape[0]:
            score *= .18
        yield p,uv,yaw,score


def locate(views,kind,z,anchor=None,protected=None):
    height = CAN if kind=='sauce' else PACK
    # Filter each observation before grouping. A can label can look like a
    # small red packet, particularly in a cropped or partly occluded view.
    opts = [o for c in views for o in candidates(c,kind,z,height)
            if protected is None or norm(o[0]-protected)>=.16]
    groups = []
    for p,_,_,_ in opts:
        if anchor is not None and norm(p-anchor)>.30:
            continue
        neighbors = [o for o in opts if norm(o[0]-p)<.023]
        xy,_,yaw,q = zip(*neighbors)
        center = np.average(xy,axis=0,weights=q)
        score = sum(q)/(1+(norm(p-anchor)/.045)**2 if anchor is not None else 1)
        groups.append(Item(center,height,yaw[np.argmax(q)],float(score)))
    return max(groups,key=lambda item:item.score,default=None)


def seen(cam,kind,xyz,radius=.06):
    uv = project(cam,xyz)
    d = norm(cam.camera_to_world[:3,3]-xyz)
    r = int(radius*cam.intrinsics[0,0]/max(.05,d))
    x,y = np.rint(uv).astype(int)
    if x+r<0 or y+r<0:
        return False
    mask = masks(cam,kind)
    if kind=='sauce':
        h,s,v = cv2.split(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV))
        mask |= ((s>93)&(v>22)&((h<11)|(h>169)|((h>43)&(h<85)))).astype('uint8')
    return bool(mask[max(0,y-r):y+r,max(0,x-r):x+r].sum()>10)


def safe_spot(oven,p,cookie):
    return oven is not None and oven.clearance(p)>=.105 and norm(cookie-p)>=.16


def parking(cam,z,oven,sauce,cookie,avoid=()):
    if oven is None:
        return None
    h,w = cam.rgb.shape[:2]
    surface = tabletop(cam)
    opts = []
    for radius in (0,.085,.13,.17,.21,.25,.29,.33,.37,.41,.45):
        for a in np.linspace(0,2*np.pi,32 if radius else 1,endpoint=False):
            p = sauce+radius*np.array([np.cos(a),np.sin(a)])
            if not safe_spot(oven,p,cookie) or any(norm(p-old)<.07 for old in avoid):
                continue
            gap = min(oven.clearance(p)-.105,norm(cookie-p)-.16)
            x,y = np.rint(project(cam,np.r_[p,z])).astype(int)
            if not (18<x<w-18 and 18<y<h-18):
                continue
            if radius and surface[y-15:y+15,x-17:x+17].mean()<.92:
                continue
            score = min(.065,gap)-.34*radius
            opts.append((score,p))
    return max(opts,key=lambda o:o[0])[1] if opts else None
