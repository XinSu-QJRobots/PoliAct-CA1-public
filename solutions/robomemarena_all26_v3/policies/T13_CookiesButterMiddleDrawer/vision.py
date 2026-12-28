"""Metric observations of the wooden chest, metal pulls and carton labels."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import pixel_rays, project_points, triangulate_point

UP = np.array([0.,0.,1.])


def unit(v):
    return v / max(1.e-8, np.linalg.norm(v))


def project(cam, p):
    uv, d = project_points(cam, np.atleast_2d(p))
    return uv[0] if d[0] > 0 else np.array([-1.e4,-1.e4])


def on_plane(cam, pixels, z):
    o,d = pixel_rays(cam,np.asarray(pixels,float))
    t = (z-o[2])/np.where(abs(d[:,2])<.001,.001,d[:,2])
    return o+d*t[:,None]


def regions(mask, min_size, radius=1):
    mask = np.ascontiguousarray(mask,np.uint8)
    if radius:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,k)
    _,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    for i in np.argsort(-stats[1:,4])[:60]+1:
        x,y,w,h,a = stats[i]
        if a < min_size:
            break
        vs,us = np.nonzero(labels[y:y+h,x:x+w] == i)
        yield np.column_stack([us+x,vs+y])


def rectangle(pts):
    (x,y),(l,b),ang = cv2.minAreaRect(pts[:,:2].astype(np.float32))
    if l < b:
        b,l,ang = l,b,ang+90
    r = np.deg2rad(ang)
    return np.array([x,y]),np.array([np.cos(r),np.sin(r),0.]),l,b


@dataclass
class Drawer:
    shut: np.ndarray
    outward: np.ndarray
    table: float
    extension: float = 0.
    pitch: float = .076
    opened_bar: np.ndarray = None

    @property
    def side(self):
        return np.cross(UP,self.outward)

    @property
    def pull(self):
        return self.shut+self.extension*self.outward

    def slot(self,sign):
        bar = self.opened_bar if self.opened_bar is not None else self.pull
        return bar-(.5*self.extension+.015)*self.outward+sign*.048*self.side


def bars(cam):
    # Neutral metal against dark wood. Use the crossbar, excluding its two feet.
    h,s,v = cv2.split(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV))
    for uv in regions((s<35)&(v>52)&(v<123),12,0):
        size = np.ptp(uv,axis=0)+1
        if size.max()>.36*h.shape[1] or size.min()<2:
            continue
        axis = np.argmax(size)
        mid = (uv.min(0)+uv.max(0))*.5
        core = uv[abs(uv[:,axis]-mid[axis])<.24*size[axis]]
        if len(core)>2:
            mid[1-axis] = np.median(core[:,1-axis])
        yield mid, size


def localize(views,home):
    """Rectify the large wood top and select its handle-bearing long edge."""
    candidates = []
    # Height of the support below the reset gripper, refined by wrist parallax.
    support = home[2]-.265
    for cam in views:
        r,g,b = cv2.split(cam.rgb.astype(np.int16))
        wood = (r>=39)&(r<68)&(r-b>=7)&(r-b<19)&(r-g>=3)&(g-b>=2)
        metal = list(bars(cam))
        for uv in regions(wood,max(75,wood.size//500),1):
            center,axis,l,breadth = rectangle(on_plane(cam,uv,support+.279))
            if not (.208<l<.33 and .145<breadth<.245):
                continue
            for sign in [-1,1]:
                out = sign*np.cross(axis,UP)
                p = np.r_[center,support+.174]+(.5*breadth+.032)*out
                loss = abs(l-.265)+abs(breadth-.197)
                if np.linalg.norm(home-p)>.8:
                    continue
                for i in (-1,0,1):
                    pred = project(cam,p+i*.076*UP)
                    d = min((np.linalg.norm(pred-m) for m,_ in metal),default=1e3)
                    loss += min(.065,d*1.6/cam.intrinsics[0,0])
                candidates.append((loss,Drawer(p,out,support)))
    return min(candidates,key=lambda x:x[0])[1] if candidates else None


def refine_drawer(front,wrist,d):
    def closest(cam):
        pred = project(cam,d.shut)
        near = min(bars(cam),key=lambda b:np.linalg.norm(b[0]-pred),default=None)
        if near is not None and np.linalg.norm(near[0]-pred)<.38*np.linalg.norm(project(cam,d.shut+.076*UP)-pred):
            return near[0]
    u,v = closest(front),closest(wrist)
    if u is None or v is None:
        return
    pt,rms,_ = triangulate_point([front,wrist],[u,v])
    if rms<.006 and np.linalg.norm(pt-d.shut)<.024:
        d.shut = pt
        d.table = .5*(d.table+pt[2]-.174)


def measure_open(cam,drawer):
    travel = np.linspace(0.,.24,121)
    pts = drawer.shut+travel[:,None]*drawer.outward
    path = project_points(cam,pts)[0]
    scale = np.linalg.norm(project(cam,drawer.shut+drawer.pitch*UP)-path[0])
    options = []
    for uv,size in bars(cam):
        dist = np.linalg.norm(path-uv,axis=1)
        i = np.argmin(dist)
        if .42*scale<size.max()<1.85*scale and dist[i]<max(4,.35*scale):
            options.append((dist[i]/scale-.4*travel[i],travel[i]))
    return min(options)[1] if options else None


def locate_open_bar(front,wrist,d):
    """Triangulate after the pull, when the handle is isolated from the other two."""
    centers = []
    for cam in (front,wrist):
        pred = project(cam,d.pull)
        scale = np.linalg.norm(pred-project(cam,d.pull+.095*d.side))
        hypotheses = []
        for uv,size in bars(cam):
            if not .6*scale < max(size) < 1.65*scale:
                continue
            err = np.linalg.norm(uv-pred)/max(1.,scale)
            if err < .78:
                hypotheses.append((err+.2*abs(max(size)/scale-1),uv))
        if not hypotheses:
            return False
        centers.append(min(hypotheses,key=lambda x:x[0])[1])
    pt,rms,_ = triangulate_point([front,wrist],centers)
    if rms < .009 and np.linalg.norm(pt-d.pull) < .07:
        d.opened_bar = pt
        return True
    return False


def product_mask(rgb,kind):
    h,s,v = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    if kind=='butter':
        return (h>=5)&(h<=17)&(s>194)&(v>59)
    return (h>=17)&(h<=26)&(s>106)&(v>48)&(v<181)


@dataclass
class Box:
    center: np.ndarray
    long: np.ndarray
    score: float
    height: float


def candidates(cam,kind,drawer,prior=None):
    h,s,v = cv2.split(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV))
    label = product_mask(cam.rgb,kind)
    top = .027 if kind=='cookies' else .033
    length,width = (.077,.064) if kind=='cookies' else (.077,.039)
    # Use the silhouette, including unsaturated label print, for sub-jaw centering.
    for uv in regions((v<122)|(s>85),max(15,v.size//6000),1):
        if len(uv)>.22*v.size:
            continue
        colors = label[uv[:,1],uv[:,0]]
        frac = colors.mean()
        if frac<.039:
            continue
        pts = on_plane(cam,uv,drawer.table+top)
        xy,axis,l,b = rectangle(pts)
        if not .038<l<.155 or not .017<b<.10:
            continue
        p = np.r_[xy,drawer.table+.5*top]
        rel = p-drawer.shut
        if -.32<rel@drawer.outward<drawer.extension-.01 and abs(rel@drawer.side)<.125:
            continue
        cost = abs(np.log(l/length))+abs(np.log(b/width))-.7*min(frac,.4)
        if prior is not None:
            cost += 14*np.linalg.norm(prior[:2]-xy)
        yield Box(p,axis,cost,top)


def best_box(cams,kind,drawer,prior=None):
    boxes = [box for cam in cams for box in candidates(cam,kind,drawer,prior)]
    return min(boxes,key=lambda b:b.score,default=None)


def seated_label(cam,kind,d,sign):
    """Rectify a withdrawn wrist view at the expected seated carton height.

    Require the colored part of the print to span the narrow dimension and
    have its centroid inside the intended half. A label still in the fingers
    fills a much larger angle than one lying on the drawer floor.
    """
    slot = d.slot(sign)
    z = slot[2]-.006
    y,x = np.nonzero(product_mask(cam.rgb,kind))
    if len(x)<12 or cam.camera_to_world[2,3]-z<.15:
        return False
    pts = on_plane(cam,np.column_stack([x,y]),z)-slot
    along,across = pts@d.side,pts@d.outward
    mask = (abs(along)<.047)&(abs(across)<.071)
    if mask.sum()<15:
        return False
    center = np.median(across[mask])
    width = np.ptp(np.percentile(across[mask],[2,98]))
    nominal = .062 if kind=='cookies' else .038
    return (abs(center)<.027 and .42*nominal<width<1.4*nominal and
            abs(np.median(along[mask]))<.041)


def shifted_cookies(wrist,front,d):
    # A carton may slide underneath the overhang, outside its nominal slot.
    # Test the entire cavity in this case, excluding the front lip.
    mid = d.slot(0)
    y,x = np.nonzero(product_mask(wrist.rgb,'cookies'))
    if len(x)<30:
        return None
    pts = on_plane(wrist,np.column_stack([x,y]),mid[2]-.006)-mid
    side,depth = pts@d.side,pts@d.outward
    inside = (abs(side)<.104)&(depth>-.079)&(depth<.049)
    if inside.sum()<30:
        return None
    w = np.ptp(np.percentile(depth[inside],[2,98]))
    p = mid+np.median(pts[inside],axis=0)
    if .023<w<.082 and seen_near(front,'cookies',p,.039):
        return p
    return None


def seen_near(cam,kind,point,radius):
    uv = project(cam,point)
    xyz = cam.camera_to_world[:3,3]
    rad = int(radius*cam.intrinsics[0,0]/max(.055,np.linalg.norm(point-xyz)))
    x,y = np.round(uv).astype(int)
    h,w = cam.rgb.shape[:2]
    if x+rad<=0 or y+rad<=0 or x-rad>=w or y-rad>=h:
        return False
    patch = cam.rgb[max(y-rad,0):y+rad,max(x-rad,0):x+rad]
    return product_mask(patch,kind).sum()>max(5,.012*rad*rad)
