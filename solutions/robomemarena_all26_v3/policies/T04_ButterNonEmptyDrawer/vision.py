"""Calibrated measurements for a cabinet with three horizontal metal pulls."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares
from poliact.perception.rgb_geometry import project_points, intersect_horizontal_plane, pixel_ray

Z = np.array([0., 0., 1.])
PITCH = .070
BAR_LENGTH = .090


def unit(a):
    return a / max(1e-9, np.linalg.norm(a))


def flat(a):
    return a - a[2] * Z


def project(cam, xyz):
    return project_points(cam, np.asarray(xyz).reshape(-1, 3))[0]


def plane(cam, uv, z):
    return intersect_horizontal_plane(cam, *uv, z)


def hsv(rgb):
    return cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))


def regions(mask, area=10):
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for j in np.argsort(-stats[1:,4])+1:
        x,y,w,h,a = stats[j]
        if a < area:
            break
        yield centres[j], (x,y,w,h,a), labels[y:y+h,x:x+w] == j


@dataclass
class Cabinet:
    handles: np.ndarray
    normal: np.ndarray
    pitch: float = PITCH

    @property
    def side(self):
        return np.cross(Z, self.normal)

    @property
    def table(self):
        return self.handles[-1,2] - .116

    @property
    def clear(self):
        return self.handles[0,2] + .097


def proposals(cam, z):
    """Rank recessed dark faces, retaining alternatives for wrist validation."""
    _,s,v = hsv(cam.rgb)
    h,w = v.shape
    black = cv2.morphologyEx((v<23).astype('uint8'),cv2.MORPH_CLOSE,np.ones((7,7),'uint8'))
    scores = []
    for pt,(x,y,b,d,a),roi in regions(black,.001*h*w):
        if d < .08*h or d > .55*h or b > 1.6*d or min(x,y,h-y-d,w-x-b) < 2:
            continue
        # Use the contrast with the wood to disambiguate the outward normal.
        l,r = max(0,x-d),min(w,x+b+d)
        wood = (v[y:y+d,l:r]>23)&(v[y:y+d,l:r]<67)&(s[y:y+d,l:r]>30)
        yy,xx = np.nonzero(wood)
        if len(xx) < a*.3:
            continue
        q = plane(cam,pt,z)
        centre = plane(cam,[l+np.median(xx),pt[1]],z)
        if q is None or centre is None:
            continue
        n = unit(flat(q-centre))
        score = min(a,len(xx)) * min(1,d/max(1,b))
        scores.append((score,q+.03*n,n))
    return [(q,n) for _,q,n in sorted(scores,key=lambda t:-t[0]) if np.linalg.norm(n)>.95]


def bars(cam):
    """Measure axes of narrow neutral metal cylinders on a very dark backing."""
    _,s,v = hsv(cam.rgb)
    mask = (s<27)&(v>40)&(v<158)
    results = []
    for pt,(x,y,b,d,a),roi in regions(mask,36):
        if min(x,y,v.shape[0]-y-d,v.shape[1]-x-b) < 1 or max(b,d)<18:
            continue
        pix = np.column_stack(np.nonzero(roi)[::-1])+[x,y]
        val,vec = np.linalg.eigh(np.cov(pix.T))
        if val[1] < 7*val[0]:
            continue
        axis = vec[:,-1]
        along,across = (pix@axis,pix@vec[:,0])
        length = np.ptp(along)+1
        mid = (along.min()+along.max())*.5*axis+np.median(across)*vec[:,0]
        probes = mid + np.array([-.26,.26])[:,None]*length*vec[:,0]
        u,q = probes.round().astype(int).T
        back = v[q.clip(0,v.shape[0]-1),u.clip(0,v.shape[1]-1)]
        if back.min()>40 or a/length**2>.31:
            continue
        results.append((mid,axis,length))
    return results


def column(cam,focus):
    """Group the three comparable, parallel bars along projected gravity."""
    parts = bars(cam)
    best,quality = None,np.inf
    for mid,axis,length in parts:
        o,d = pixel_ray(cam,*mid)
        m = o+d*np.linalg.norm(focus-o)
        pred = project(cam,[m+Z*PITCH,m,m-Z*PITCH])
        if not np.all(np.isfinite(pred)):
            continue
        for sign in (-1,1):
            step = pred[1+sign]-mid
            for near,a,l in parts:
                delta = near-mid
                if not .5 < np.linalg.norm(delta)/length < 1.25 or a@axis* (a@axis)<.83:
                    continue
                if unit(delta)@unit(step)<.85 or not .56<l/length<1.6:
                    continue
                # Perspective makes the higher gap slightly larger.
                farpt = mid-delta*(1+.14*sign)
                for far,c,k in parts:
                    if abs(c@axis)<.9 or not .55<k/length<1.55:
                        continue
                    err = np.linalg.norm(far-farpt)/length
                    if err>.38:
                        continue
                    score = err+np.linalg.norm(m-focus)+abs(np.log(l*k/length**2))*.3
                    if score<quality:
                        best = [(far,c,k),(mid,axis,length),(near,a,l)][::sign]
                        quality = score
    return best


def fit(views,focus,normal):
    """Bundle fit a vertical stack and common horizontal direction to wrist RGB."""
    if not views:
        return None
    cam,col = views[0]
    mid,axis,l = col[1]
    o,d = pixel_ray(cam,*mid)
    scale = cam.intrinsics[0,0]*BAR_LENGTH/l
    m = o+d*scale
    ends = [plane(cam,mid+sign*axis*l*.5,m[2]) for sign in (1,-1)]
    n = normal.copy()
    if all(e is not None for e in ends):
        n = unit(np.cross(ends[1]-ends[0],Z))
        if n@normal<0:
            n = -n
    def geometry(x):
        n = np.array([np.cos(x[3]),np.sin(x[3]),0.])
        return Cabinet(np.array([x[:3]+Z*x[4],x[:3],x[:3]-Z*x[4]]),n,x[4])
    def errors(x):
        cab = geometry(x)
        err = [(x[4]-PITCH)/.0015]
        for cam,col in views:
            # Cylindrical metal shading slightly favours the viewer-facing half.
            q = cab.handles
            ends = project(cam,np.stack((q-.045*cab.side,q,q+.045*cab.side),axis=1)).reshape(3,3,2)
            for (p,u,r),(a,b,c) in zip(col,ends):
                err.extend(.5*(a+c)-p)
                err.append((c-a)@np.array([u[1],-u[0]])*.35)
                err.append((np.linalg.norm(c-a)-r)*.38)
        return np.nan_to_num(err,nan=1e3)
    res = least_squares(errors,np.r_[m,np.arctan2(n[1],n[0]),PITCH],loss='soft_l1',max_nfev=45)
    cab = geometry(res.x)
    if np.linalg.norm(cab.handles[1]-focus)>.19 or not .06<cab.pitch<.08:
        return None
    return cab


def rectify(cam, points):
    uv = project(cam,points).reshape(*points.shape[:2],2).astype(np.float32)
    return cv2.remap(cam.rgb,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)


def slide(cam,cab,index):
    """Match the bright handle flanked by dark wood along its projected track."""
    dist = np.linspace(-.008,.227,236)
    mid = cab.handles[index]+cab.normal*dist[:,None]
    bar = mid[:,None]+cab.side*np.linspace(-.038,.038,23)[None,:,None]
    _,s,v = hsv(rectify(cam,bar))
    metal = (s<32)&(v>35)&(v<152)
    dark = np.minimum(rectify(cam,bar+.024*Z).max(2),rectify(cam,bar-.024*Z).max(2))<41
    weight = np.mean(metal*(1+dark.astype(float)),axis=1)
    if weight.max()<.68:
        return None
    selected = (weight>weight.max()*.73)&(abs(dist-dist[weight.argmax()])<.013)
    return max(0.,float(np.average(dist[selected],weights=weight[selected])))


def wrist_slide(cam,cab,index):
    """Match the full bar in perspective, using apparent length to resolve depth."""
    travel = np.linspace(0.,.195,196)
    centres = cab.handles[index]+travel[:,None]*cab.normal
    left = project(cam,centres-.045*cab.side)
    right = project(cam,centres+.045*cab.side)
    mid = (left+right)*.5
    axis = right-left
    size = np.linalg.norm(axis,axis=1)
    matches = []
    for point,u,length in bars(cam):
        error = np.linalg.norm(mid-point,axis=1)+.75*abs(size-length)
        error += .5*abs(axis@np.array([-u[1],u[0]]))
        error[~np.isfinite(error)] = np.inf
        j = np.argmin(error)
        if error[j]<max(6.,length*.15):
            matches.append((error[j]/length,float(travel[j])))
    return min(matches)[1] if matches else None


def drawer_grid(cab,index,distance):
    lateral, inward = np.meshgrid(np.linspace(-.102,.102,120),np.linspace(.047,max(.065,distance+.006),80))
    return (cab.handles[index]+(distance-inward[...,None])*cab.normal
            +lateral[...,None]*cab.side-.008*Z)


def contents(cam,cab,index,distance):
    grid = drawer_grid(cab,index,distance)
    rgb = rectify(cam,grid)
    # The package has cool blue and silver print. Bare wood has a warm
    # bias even in shadow. Use channel differences so dim print still votes.
    r,g,b = cv2.split(rgb.astype(np.float32))
    blue = b-r
    mask = (blue>8)&(b>34)
    mask = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
    # Keep a weak continuous contrast score even for fragmented detections.
    score = float(np.percentile(blue,97)+.12*np.percentile(b,96))
    centre = grid[40,60]
    for (x,y),(_,_,w,h,a),_ in regions(mask,12):
        val = a*(1+min(h,w)/max(h,w))
        if val>score:
            score,centre = val,grid[round(y),round(x)]
    return float(score),centre


def butter_mask(rgb):
    h,s,v = hsv(rgb)
    return ((h<17)|(h>170))&(s>93)&(v>45)


def boxes(cam,z,near=None):
    """Fit the dark outline of the flat red and gold printed carton on the table."""
    rgb = cam.rgb
    red = butter_mask(rgb)
    mask = (rgb.max(2)<130)|red
    mask = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((4,4),np.uint8))
    targets = []
    for uv,(x,y,w,h,a),region in regions(mask,35):
        if w>rgb.shape[1]*.62 or h>rgb.shape[0]*.65:
            continue
        frac = np.mean(red[y:y+h,x:x+w][region])
        if frac < .09:
            continue
        mid = plane(cam,uv,z)
        if mid is None or (near is not None and np.linalg.norm(flat(mid-near))>.085):
            continue
        pix = cv2.convexHull(np.column_stack(np.nonzero(region)[::-1]).astype('float32')).reshape(-1,2)+[x-.5,y-.5]
        pts = [plane(cam,p,z) for p in pix]
        if any(p is None for p in pts):
            continue
        box = cv2.boxPoints(cv2.minAreaRect(np.array(pts,np.float32)[:,:2].copy()))
        edges = np.roll(box,1,axis=0)-box
        size = np.linalg.norm(edges,axis=1)
        if size.max()>.14 or size.max()<.036 or size.min()<.017 or size.min()>.075:
            continue
        edge = edges[size.argmax()]
        centre = np.r_[box.mean(0),z]
        score = -abs(np.log(size.max()/.078))-abs(np.log(size.min()/.042))+.22*frac
        if near is not None:
            score -= 8*np.linalg.norm(flat(near-centre))
        targets.append((score,centre,float(np.arctan2(edge[1],edge[0]))))
    return sorted(targets,key=lambda t:-t[0])


def see_butter(cam,point):
    uv = project(cam,[point])[0]
    if not np.isfinite(uv).all():
        return False
    u,v = np.rint(uv).astype(int)
    r = int(max(10,cam.intrinsics[0,0]*.046/max(.09,np.linalg.norm(cam.camera_to_world[:3,3]-point))))
    mask = butter_mask(cam.rgb)
    return mask[max(0,v-r):max(0,v+r),max(0,u-r):max(0,u+r)].sum() > 12
