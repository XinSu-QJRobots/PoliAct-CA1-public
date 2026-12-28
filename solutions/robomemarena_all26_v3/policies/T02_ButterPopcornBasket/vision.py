"""Calibrated package and basket measurements in a common tabletop frame."""
from dataclasses import dataclass
import numpy as np
import cv2
from poliact.perception.rgb_geometry import pixel_rays, project_points, intersect_horizontal_plane, triangulate_views_robust


# Metric size priors for the two flat cartons and the fabric-lined basket.
SIZES = np.array([[.077,.039,.012],[.061,.042,.014]])
RIM = .13
SIDE = .17


def on_plane(cam, uv, z):
    o,d = pixel_rays(cam, np.array(uv).reshape(-1,2))
    return o + d*((z-o[2])/d[:,2])[:,None]


def field_center(cam, z):
    h,w = cam.rgb.shape[:2]
    return intersect_horizontal_plane(cam, w*.5,h*.5,z)


def match_points(a, b):
    # Use only distinctive features. Wrist-fixed details do not have parallax.
    def features(cam):
        gray = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2GRAY)
        kp,f = cv2.SIFT_create(nfeatures=1400,contrastThreshold=.009).detectAndCompute(gray,None)
        return np.array([k.pt for k in kp]),f
    pa,da = features(a)
    pb,db = features(b)
    if da is None or db is None or len(db)<2:
        return np.empty((0,3))
    pairs = [(m.queryIdx,m.trainIdx) for m,n in cv2.BFMatcher().knnMatch(da,db,k=2) if m.distance<.73*n.distance]
    if not pairs:
        return np.empty((0,3))
    i,j = np.array(pairs).T
    o,u = pixel_rays(a,pa[i])
    p,v = pixel_rays(b,pb[j])
    c = (u*v).sum(1)
    t = ((p-o)@u.T - c*((p-o)@v.T))/np.maximum(1-c*c,1e-9)
    s = t*c - (p-o)@v.T
    x = o+u*t[:,None]
    y = p+v*s[:,None]
    good = (c<.997)&(t>.05)&(s>.05)&(np.linalg.norm(x-y,axis=1)<.004)
    return .5*(x+y)[good]


def support(views, prior):
    points = np.vstack([match_points(a,b) for a,b in zip(views,views[1:])])
    # Look for a spatially distributed plane, excluding the textured cartons.
    heights = points[:,2]
    best = None
    for z in np.arange(prior-.09,prior+.09,.003):
        plane = points[np.abs(heights-z)<.006]
        if len(plane)<6:
            continue
        # Exclude clusters confined to a printed label or two aligned boxes.
        # Use a trimmed spatial covariance so shifts and rotations of the
        # coordinate system do not affect plane selection.
        xy = plane[:,:2]
        dist = np.linalg.norm(xy-np.median(xy,axis=0),axis=1)
        spread = np.linalg.eigvalsh(np.cov(xy[dist<=np.percentile(dist,95)].T))
        if spread[0]<.032**2 or spread[1]<.068**2:
            continue
        score = len(plane)*np.sqrt(np.prod(spread))
        if best is None or score>best[0]:
            best = score,float(np.median(plane[:,2]))
    return (None if best is None else best[1]),points


@dataclass
class Region:
    xy: np.ndarray
    z: float
    length: float
    width: float
    yaw: float
    popcorn: float
    quality: float


def rectangle(xy):
    (x,y),(l,w),a = cv2.minAreaRect(np.array(xy,dtype=np.float32))
    if w>l:
        l,w,a = w,l,a+90
    return np.array([x,y]),l,w,np.deg2rad(a%180)


def colours(cam):
    h,s,v = cv2.split(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2HSV))
    saturated = (s>80)&(v>33)
    warm = ((h<18)|(h>=170))&saturated
    cool = (h>=85)&(h<140)&(s>60)&(v>35)
    return saturated|cool, warm, cool, s, v


def regions(cam, table, basket=False, height=None):
    packages,warm,cool,s,v = colours(cam)
    overhead = cam.camera_to_world[2,2]<-.81
    if basket:
        mask = (s<27)&(v>(65 if overhead else 135))
        binary = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),'uint8'))
        if overhead:
            binary = cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
    else:
        mask = packages
        size = max(3,int(mask.shape[0]*(.014 if overhead else .009))|1)
        binary = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((size,size),'uint8'))
    contours,_ = cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    z = table + (height if height is not None else (RIM if basket else SIZES[:,2].mean()))
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < mask.size*(.002 if basket else .00018):
            continue
        xy = on_plane(cam,cnt,z)[:,:2]
        if not np.isfinite(xy).all():
            continue
        center,l,w,angle = rectangle(xy)
        if basket:
            if not (.113<l<.222 and .09<w<.21):
                continue
        elif not (.031<l<.118 and .014<w<.083):
            continue
        fill = cv2.contourArea(cv2.convexHull(xy.astype('float32')))/(l*w)
        if fill<.38:
            continue
        u,v0,dx,dy = cv2.boundingRect(cnt)
        crop = np.s_[v0:v0+dy,u:u+dx]
        edge = min(u,v0,mask.shape[1]-u-dx,mask.shape[0]-v0-dy)<3
        quality = fill - edge*.7 - (0 if overhead else .35)
        if basket:
            quality -= 7*(abs(l-SIDE)+abs(w-SIDE))
            # The opening is nearly square. Keep the packing axis continuous
            # even if two nearly equal edges trade places in the rectangle fit.
            angle = (angle-np.pi/4)%(np.pi/2)+np.pi/4
            popcorn = 0.
        else:
            red = warm[crop].mean()
            blue = cool[crop].mean()
            # Butter has a large orange/red area, popcorn a blue border and
            # yellow kernels. Shape adds evidence under shadow or color drift.
            popcorn = np.clip(3.2*blue-2.2*red+.9*(1.64-l/w),-1.,1.)
            model = SIZES[int(popcorn>0)]
            quality += min(.55,2*(blue+red)) - 10*(abs(l-model[0])+abs(w-model[1]))
            if max(red,blue)<.026:
                continue
        candidates.append(Region(center,z,l,w,angle,float(popcorn),float(quality)))
    return candidates


def box_plane(front, views, prior):
    """Triangulate the top faces and subtract the estimated carton thickness."""
    estimates = []
    for item in (0,1):
        obs,uv = [],[]
        for c in [front]+views:
            b = choose_box(regions(c,prior),item)
            if b is None or b.quality<.65 or (2*item-1)*b.popcorn<.1:
                continue
            obs.append(c)
            uv.append(project_points(c,np.array([[*b.xy,b.z]]))[0][0])
        if len(obs)<2 or obs[0] is not front:
            continue
        try:
            point,err,_,inliers = triangulate_views_robust(obs,uv,max_reproj_px=5.)
        except ValueError:
            continue
        z = point[2]-SIZES[item,2]
        if 0 in inliers and err<.006 and abs(z-prior)<.09:
            estimates.append(z)
    return float(np.median(estimates)) if estimates else None


def merge(hits, radius):
    pool = sorted(hits,key=lambda d:(-d.quality,d.xy[0],d.xy[1]))
    result = []
    while pool:
        first = pool[0]
        nearby = [h for h in pool if np.linalg.norm(h.xy-first.xy)<radius]
        pool = [h for h in pool if np.linalg.norm(h.xy-first.xy)>=radius]
        good = [h for h in nearby if h.quality>first.quality-.28]
        xy = np.median([h.xy for h in good],axis=0)
        winner = max(good,key=lambda h:h.quality-10*np.linalg.norm(h.xy-xy))
        result.append(Region(xy,winner.z,winner.length,winner.width,winner.yaw,
                             float(np.median([h.popcorn for h in good])),first.quality+.14*min(len(nearby)-1,4)))
    return sorted(result,key=lambda h:-h.quality)


def choose_box(boxes, item, basket=None, stored=None):
    if not boxes:
        return None
    def score(b):
        taken = basket is not None and inside(b.xy,basket)
        affinity = (1 if item else -1)*b.popcorn
        consistency = 0 if stored is None else max(0, .5-6*np.linalg.norm(b.xy-stored.xy))
        return b.quality + affinity + consistency - 2.0*taken
    return max(boxes,key=score)


def axes(yaw):
    return np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])


def inside(xy, basket):
    return np.all(np.abs(axes(basket.yaw)@(xy-basket.xy)) < .5*np.array([basket.length,basket.width]))


def choose_basket(baskets, boxes, home):
    def utility(b):
        distance = np.mean([np.linalg.norm(b.xy-x.xy) for x in boxes]) if boxes else 0
        return b.quality-.55*distance-1.2*np.linalg.norm(b.xy-home)
    return max(baskets,key=utility,default=None)


def visible_near(cam, xyz, item, radius=.04):
    uv,d = project_points(cam,np.asarray([xyz]))
    if d[0]<.02:
        return False
    u,v = np.rint(uv[0]).astype(int)
    r = max(3,int(radius*cam.intrinsics[0,0]/d[0]))
    h,w = cam.rgb.shape[:2]
    if not (0<=u<w and 0<=v<h):
        return False
    patches = colours(cam)[1+item][max(0,v-r):v+r,max(0,u-r):u+r]
    return np.mean(patches)>(.016 if item else .035)
