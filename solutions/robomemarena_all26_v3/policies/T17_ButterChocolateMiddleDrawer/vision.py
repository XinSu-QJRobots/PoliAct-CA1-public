"""Top-face geometry and appearance of the food packages in calibrated RGB."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import pixel_rays, project_points

UP = np.array([0.,0.,1.])
length = np.linalg.norm


def xyunit(v):
    d = np.array([v[0],v[1],0.])
    return d/max(length(d),1.e-9)


def pixel(cam, p):
    return project_points(cam,np.asarray(p).reshape(1,3))[0][0]


def on_plane(cam, uv, z):
    eye,rays = pixel_rays(cam,uv)
    with np.errstate(divide='ignore',invalid='ignore'):
        return eye+rays*((z-eye[2])/rays[:,2:])


def gray(cam):
    return cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2GRAY)


def stereo(a, b, z_guess):
    """Forward/backward optical flow with ray consistency for support heights."""
    im,nxt = gray(a),gray(b)
    corners = cv2.goodFeaturesToTrack(im,900,.008,5,blockSize=5)
    if corners is None:
        return np.empty((0,3))
    p = corners.reshape(-1,2)
    q,depth = project_points(b,on_plane(a,p,z_guess))
    h,w = im.shape
    mask = (depth>0)&(q[:,0]>3)&(q[:,0]<w-4)&(q[:,1]>3)&(q[:,1]<h-4)
    p = p[mask].copy()
    if not len(p):
        return np.empty((0,3))
    args = dict(winSize=(15,15),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    q,ok,e = cv2.calcOpticalFlowPyrLK(im,nxt,p,q[mask].astype(np.float32),**args)
    r,back,_ = cv2.calcOpticalFlowPyrLK(nxt,im,q,p.copy(),**args)
    valid = ((ok & back).ravel()>0)&(e.ravel()<17)&(length(r-p,axis=1)<1.3)
    if not np.any(valid):
        return np.empty((0,3))
    o,u = pixel_rays(a,p[valid]+.5)
    t,v = pixel_rays(b,q[valid]+.5)
    dot = (u*v).sum(1)
    dist = ((u-dot[:,None]*v)@(t-o))/np.maximum(1-dot**2,1e-10)
    x = o+u*dist[:,None]
    y = t+v*((x-t)*v).sum(1)[:,None]
    return ((x+y)*.5)[(length(x-y,axis=1)<.003)&(dist>.12)&(dist<1.)&(dot<.998)]


# Appearance and physical size priors estimated from multi-view training RGB.
SIZES = {'butter':(.077,.04,.031),'chocolate':(.081,.056,.042)}


@dataclass
class Box:
    xyz: np.ndarray
    yaw: float
    score: float


def descriptors(rgb):
    r,g,b = rgb.astype(float).T
    gold = (r>g+36)&(g>b+7)
    cocoa = (r>g+10)&(r<97)&(abs(g-b)<14)
    blue = b>r+8
    return gold,cocoa,blue


def packages(cam, item, table, drawer=None, prior=None):
    """Segment packages against the warm table, then score rectified boxes."""
    long,short,thick = SIZES[item]
    z = table+thick
    r,g,b = cam.rgb.astype(np.int16).transpose(2,0,1)
    mask = (g<101)|(r>g+51)|(b>r+9)
    k = max(3,int(round(cam.rgb.shape[1]/145))|1)
    mask = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result=[]
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        if cv2.contourArea(c)<26 or max(w,h)>.52*max(mask.shape):
            continue
        pts = on_plane(cam,c[:,0,:]+.5,z)
        if not np.isfinite(pts).all():
            continue
        center,(a,b),angle = cv2.minAreaRect(pts[:,:2].astype('float32'))
        p = np.r_[center,z]
        if not (.04<max(a,b)<.137 and .018<min(a,b)<.094):
            continue
        if drawer is not None:
            delta = p-drawer.closed
            if abs(delta@drawer.side)<.14 and -.26<delta@drawer.outward<drawer.travel+.018:
                continue
        patch = cam.rgb[y:y+h,x:x+w]
        inside = cv2.drawContours(np.zeros((h,w),np.uint8),[c-[[[x,y]]]],0,1,-1).astype(bool)
        rgb = patch[inside]
        gold,cocoa,blue = descriptors(rgb)
        dark = np.mean(rgb[:,0]<74)
        if item=='butter':
            appearance = 5*gold.mean()+3*blue.mean()-cocoa.mean()
        else:
            appearance = 4*cocoa.mean()+3*blue.mean()+dark-3*gold.mean()
        score = appearance-abs(max(a,b)-long)/.023-abs(min(a,b)-short)/.015
        if x==0 or y==0 or x+w==mask.shape[1] or y+h==mask.shape[0]:
            score-=1.6
        if prior is not None:
            score-=min(4.,length(p-prior)/.025)
        yaw = np.deg2rad(angle)+(np.pi/2 if b>a else 0)
        result.append(Box(p,yaw,score))
    return result


def best_box(views, item, table, drawer=None, prior=None):
    boxes = [b for c in views for b in packages(c,item,table,drawer,prior)]
    if boxes:
        return max(boxes,key=lambda b:b.score+.36*sum(length(x.xyz-b.xyz)<.028 for x in boxes))


def support(views, guess):
    """Infer table level from triangulated texture on the two box tops."""
    heights=[]
    pairs = [stereo(a,b,guess+.036) for a,b in zip(views,views[1:])]
    points = np.vstack(pairs)
    for item in SIZES:
        box = best_box(views,item,guess)
        if box is None or box.score<.25:
            continue
        nearby = points[length(points[:,:2]-box.xyz[:2],axis=1)<.05,2]
        if len(nearby)>=5:
            z = np.median(nearby)-SIZES[item][2]
            if abs(z-guess)<.065:
                heights.append(z)
    return float(np.median(heights)) if heights else guess


def evidence(cam, item, p, radius=.045):
    uv = pixel(cam,p)
    if not np.isfinite(uv).all():
        return 0
    size = max(length(uv-pixel(cam,p+d*radius)) for d in np.eye(3))
    if not np.isfinite(size):
        return 0
    x,y = uv.astype(int)
    r = int(np.clip(size,4,132))
    crop = cam.rgb[max(0,y-r):max(0,y+r+1),max(0,x-r):max(0,x+r+1)]
    gold,cocoa,blue = descriptors(crop.reshape(-1,3))
    return int((gold if item=='butter' else cocoa).sum())
