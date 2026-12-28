"""Calibrated metric reconstruction from the front view and moving wrist."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import pixel_rays, project_points, intersect_horizontal_plane

UP = np.array([0.,0.,1.])


def unit(v):
    return v/max(1e-8,np.linalg.norm(v))


def lateral(v):
    return np.cross(UP,v)


def plane(cam,uv,z):
    return intersect_horizontal_plane(cam,*uv,z)


def pixels(cam,xyz):
    return np.asarray(project_points(cam,np.atleast_2d(xyz))[0])


def hsv(im):
    return cv2.split(cv2.cvtColor(im,cv2.COLOR_RGB2HSV))


def paired_cloud(a,b):
    """Track textured patches with a forward/backward check and intersect ray pairs."""
    g,h = [cv2.cvtColor(c.rgb,cv2.COLOR_RGB2GRAY) for c in (a,b)]
    empty = np.empty((0,3))
    if g.shape != h.shape:
        return empty
    p = cv2.goodFeaturesToTrack(g,1200,.002,5,blockSize=5)
    if p is None:
        return empty
    prm = dict(winSize=(17,17),maxLevel=4)
    q,st,err = cv2.calcOpticalFlowPyrLK(g,h,p,None,**prm)
    rev,ok,_ = cv2.calcOpticalFlowPyrLK(h,g,q,None,**prm)
    keep = (st*ok).ravel().astype(bool) & (err.ravel()<15) & (np.linalg.norm((rev-p)[:,0],axis=1)<1.3)
    if not keep.any():
        return empty
    o,d = pixel_rays(a,p[keep,0]); w,e = pixel_rays(b,q[keep,0])
    base = np.asarray(w).reshape(-1,3)[0]-np.asarray(o).reshape(-1,3)[0]
    dot = np.sum(d*e,axis=1)
    t = (d@base-dot*(e@base))/np.maximum(1-dot**2,1e-8)
    s = t*dot-e@base
    x = o+d*t[:,None]; y = w+e*s[:,None]
    good = (dot<.999)&(np.linalg.norm(x-y,axis=1)<.004)&(s>.12)&(t>.12)
    return ((x+y)/2)[good]


def elevation(points,lo,hi,radius=.006):
    pts = points[(points[:,2]>lo)&(points[:,2]<hi)]
    if not len(pts):
        return None
    levels = np.arange(pts[:,2].min(),pts[:,2].max()+radius,radius*.6)
    peak = max(levels,key=lambda z:np.sum(abs(pts[:,2]-z)<radius))
    return float(np.median(pts[abs(pts[:,2]-peak)<radius,2]))


def table_edge(cam,front):
    """Fit the long edge of the pale wood support, as seen from opposing views."""
    hue,s,v = hsv(cam.rgb)
    wood = (hue>6)&(hue<28)&(s<78)&(s>18)&(v>105)
    m = cv2.morphologyEx(wood.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    h,w = wood.shape
    cc = cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cc or max(map(cv2.contourArea,cc))<h*w*.07:
        return None
    cv2.drawContours(m,[max(cc,key=cv2.contourArea)],-1,2,-1)
    use = m==2
    if front:
        use = use[::-1]
    x = np.nonzero(use.any(axis=0))[0]
    y = use[:,x].argmax(axis=0)
    select = (y>1)&(y<h-2)
    if select.sum()<w*.24:
        return None
    x,y = x[select],y[select]
    peak = np.argmax(np.convolve(np.bincount(y),np.ones(5),mode='same'))
    keep = abs(y-peak)<5
    if keep.sum()<.23*w:
        return None
    edge = np.polyfit(x[keep],y[keep],1)
    xx = np.array([.3,.7])*w
    if front:
        # The lit vertical apron may be classified as tabletop. The actual
        # support boundary is the sharp drop in brightness above that apron.
        row = h-1-int(np.median(y[keep]))
        radius = max(3,round(.025*h))
        low,high = max(1,row-radius),min(h-1,row+radius)
        cols = x[keep]
        fall = v[low-1:high-1,cols].astype(float)-v[low:high,cols]
        contrast = np.median(fall,axis=1)
        if len(contrast) and contrast.max()>18:
            row = low+int(contrast.argmax())-1
        yy = np.full(2,row+.5)
    else:
        yy = np.polyval(edge,xx)-.5
    return np.column_stack([xx,yy])


def table_level(front,views,cloud,home):
    ref = table_edge(front,True)
    levels = []
    if ref is not None:
        for c in views:
            pair = table_edge(c,False)
            if pair is None:
                continue
            # Backproject the two image lines at two candidate heights. Signed
            # distance between these parallel world lines varies linearly with z.
            def residual(z):
                a,b = [plane(front,uv,z) for uv in ref]
                p,q = [plane(c,uv,z) for uv in pair]
                if any(x is None for x in (a,b,p,q)) or abs(unit(a-b)@unit(p-q))<.995:
                    return None
                return unit(lateral(b-a))@((p+q)/2-a)
            z0 = home[2]-.45
            a,b = residual(z0),residual(z0+.40)
            if a is not None and b is not None and abs(b-a)>.08:
                z = z0-.4*a/(b-a)
                if .06<home[2]-z<.44:
                    levels.append(z)
    if levels:
        return float(np.median(levels))
    # The densest low textured surface in the otherwise plain tabletop view
    # is normally a printed package. Correct for thin package thickness.
    z = elevation(cloud,home[2]-.45,home[2]-.08,.009)
    return None if z is None else z-.013


@dataclass
class Patch:
    rgb: np.ndarray
    origin: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    scale: float

    def world(self,uv):
        return self.origin+(self.dx*uv[0]+self.dy*uv[1])/self.scale


def rectify(cam,center,size,dx=np.array([1.,0.,0.]),dy=np.array([0.,1.,0.]),scale=900.):
    """Resample the camera on a metric patch with specified world axes."""
    w,h = np.maximum(2,np.round(np.array(size)*scale).astype(int))
    origin = center-.5*((w-1)*dx+(h-1)*dy)/scale
    dst = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    xyz = origin+(dst[:,:1]*dx+dst[:,1:]*dy)/scale
    src = pixels(cam,xyz).astype(np.float32)
    rgb = cv2.warpPerspective(cam.rgb,cv2.getPerspectiveTransform(src,dst),(int(w),int(h)))
    return Patch(rgb,origin,dx,dy,scale)


@dataclass
class Cabinet:
    top: np.ndarray
    out: np.ndarray
    width: float
    pitch: float = .080

    def handle(self,row=0,pull=0.):
        return self.top-row*self.pitch*UP+pull*self.out

    @property
    def side(self):
        return lateral(self.out)

    @property
    def roof(self):
        return self.top[2]+.036


def metal(cam):
    _,s,v = hsv(cam.rgb)
    mask = (v>35)&(v<130)&(s<24)
    return cv2.GaussianBlur(mask.astype(np.float32),(5,5),1)


def bar_score(cam,mask,centers,side):
    """Support for a silver bar plus contrast on either side of its projected shaft."""
    pts = centers[:,None,:]+np.linspace(-.035,.035,21)[None,:,None]*side
    uv = pixels(cam,pts.reshape(-1,3)).reshape(pts.shape[:2]+(2,))
    vec = uv[:,-1]-uv[:,0]
    normal = np.stack((-vec[:,1],vec[:,0]),axis=1)/21
    def values(off):
        grid = np.float32(uv+off*normal[:,None,:])
        return cv2.remap(mask,grid,None,cv2.INTER_LINEAR).mean(axis=1)
    return values(0)-.27*(values(5)+values(-5))


def cabinet_in(cam,table):
    """Fit a metric rectangular roof. Score both facing directions against all three handles."""
    h,s,v = hsv(cam.rgb)
    silver = metal(cam)
    fits = []
    for low in (36,29,44):
        wood = (v>low)&(v<low*2)&(s>29)&(s<105)&(h<27)
        m = cv2.morphologyEx(wood.astype(np.uint8),cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
        for c in cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(c)<.003*h.size:
                continue
            poly = cv2.approxPolyDP(c,.022*cv2.arcLength(c,True),True).reshape(-1,2)
            if len(poly)!=4:
                continue
            corners = [plane(cam,p,table+.27) for p in poly]
            if any(p is None for p in corners):
                continue
            corners = np.array(corners)
            center = corners.mean(axis=0)
            diam = np.roll(corners,-1,axis=0)-corners
            widths = np.linalg.norm(diam,axis=1)
            if min(widths)<.13 or max(widths)>.34:
                continue
            i = int(np.argmax(widths[:2]+widths[2:]))
            side = unit(diam[i]-diam[i+2])
            width = np.mean(widths[i::2]); depth = np.mean(widths[1-i::2])
            rect_error = abs(unit(diam[1-i])@side)+abs(width-.26)/.15+abs(depth-.19)/.15
            # A cropped wrist rectangle biases the center and inferred bar position.
            # Retain it as a fallback, behind a full view with comparable evidence.
            if np.any(poly<2) or np.any(poly>=np.array(h.shape[::-1])-2):
                rect_error += 1.
            for out in (lateral(side),-lateral(side)):
                # The bar protrudes beyond the edge of the roof. Refine the
                # offset and height jointly from the repeated gray shafts.
                guess = center+(depth/2+.026)*out-.033*UP
                dz,ds = np.mgrid[-.012:.013:.003,-.015:.016:.003]
                offsets = dz.reshape(-1,1)*UP+ds.reshape(-1,1)*out
                centers = guess+offsets
                support = sum(bar_score(cam,silver,centers-r*.08*UP,side) for r in range(3))
                scores = support-18*np.linalg.norm(offsets,axis=1)-rect_error
                index = np.argmax(scores)
                cab = Cabinet(centers[index],out,width)
                fits.append((float(scores[index]),cab))
    return max(fits,key=lambda a:a[0]) if fits else None


def locate_handle(cam,cab,row,expected):
    dist = np.arange(-.008,.219,.001)
    track = cab.handle(row)+dist[:,None]*cab.out
    support = bar_score(cam,metal(cam),track,cab.side)
    best = np.argmax(support-.65*abs(dist-expected))
    return (float(support[best]),float(max(0.,dist[best])))
