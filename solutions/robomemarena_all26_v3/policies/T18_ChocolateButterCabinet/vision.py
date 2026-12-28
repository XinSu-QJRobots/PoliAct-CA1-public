"""Calibrated RGB geometry for dark wooden supports and printed packages."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import pixel_rays, project_points, triangulate_rays


def on_plane(cam, pixels, z):
    o, d = pixel_rays(cam, np.asarray(pixels).reshape(-1, 2))
    return o[:2] + d[:, :2] * ((z-o[2])/d[:, 2:])


@dataclass
class Face:
    xy: np.ndarray
    z: float
    size: np.ndarray              # long, short
    angle: float
    score: float = 0.
    kind: int = -1                # chocolate, butter = 0, 1
    floor: float = 0.

    @property
    def axis(self):
        return np.array([np.cos(self.angle), np.sin(self.angle)])

    def distance(self, xy):
        ax = self.axis
        return np.max(np.abs(np.array([ax, [-ax[1], ax[0]]]) @ (xy-self.xy)) - self.size/2)

    def corners(self):
        ax = self.axis * self.size[0]/2
        bx = np.array([-self.axis[1],self.axis[0]]) * self.size[1]/2
        return self.xy + np.array([ax+bx, ax-bx, -ax-bx, -ax+bx])


def rectangle(points):
    xy,(a,b),degrees = cv2.minAreaRect(points.astype('float32'))
    theta = np.deg2rad(degrees + (90 if a<b else 0))
    return Face(np.asarray(xy),1.,np.array([max(a,b),min(a,b)]),theta)


def edges(samples):
    t = np.linspace(.04,.96,24)[:,None]
    return np.concatenate([a*(1-t)+b*t for a,b in zip(samples,np.roll(samples,-1,axis=0))])


def signals(rgb, gain=1.):
    h,s,v = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    # Pudding has dark maroon ink around its pale lettering. Butter has a
    # much brighter orange field. Both are more chromatic than the wood.
    warm = (h<21)|(h>165)
    chocolate = warm & (s>124) & (v<63*gain) & (v>18*gain)
    butter = ((h<33)|(h>174)) & (s>125) & (v>98*gain)
    return chocolate,butter


class View:
    def __init__(self, cam):
        self.cam = cam
        rgb = cv2.GaussianBlur(cam.rgb,(3,3),0)
        edge = cv2.Canny(rgb,32,80)
        self.edge = cv2.morphologyEx(edge,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        self.response = np.exp(-cv2.distanceTransform(255-edge,cv2.DIST_L2,3)/2.6)

    def sample(self, points):
        uv, d = project_points(self.cam, points.reshape(-1,3))
        u, v = np.rint(np.nan_to_num(uv,nan=-1)).astype(int).T
        h,w = self.edge.shape
        ok = (u>=0)&(v>=0)&(u<w)&(v<h)&(np.asarray(d).ravel()>0)
        out = np.zeros(len(u))
        out[ok] = self.response[v[ok],u[ok]]
        return out.reshape(points.shape[:-1])

    def rectangles(self):
        h,w = self.edge.shape
        o = self.cam.camera_to_world[:3,3]
        hue,sat,val = cv2.split(cv2.cvtColor(self.cam.rgb,cv2.COLOR_RGB2HSV))
        wood = (hue<30)&(sat>25)&(val>27)&(val<112)
        layers = [self.edge,cv2.morphologyEx(wood.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))]
        for layer in layers:
            for cnt in cv2.findContours(layer,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
                if not .021 < cv2.contourArea(cnt)/(w*h) < .82:
                    continue
                hull = cv2.convexHull(cnt)
                poly = cv2.approxPolyDP(hull, .019*cv2.arcLength(hull,True),True)
                uv = poly.reshape(-1,2)
                if len(uv)<4:
                    continue
                xy = on_plane(self.cam,uv,o[2]-1).astype('float32')-o[:2].astype('float32')
                rect = rectangle(xy)
                a,b = rect.size
                if b<.05 or a/b>2.1:
                    continue
                fill = cv2.contourArea(xy)/(a*b)
                if fill<.8:
                    continue
                patch = np.zeros((h,w),np.uint8)
                cv2.fillConvexPoly(patch,uv,1)
                rect.score = .35*wood[patch>0].mean()+.4*fill-.35*abs(a/b-1.33)
                yield rect


def faces(views,front,levels):
    """Fit height by agreement of all four projected rims in other views."""
    result = []
    for v in views:
        o = v.cam.camera_to_world[:3,3]
        for prop in v.rectangles():
            dz = o[2]-levels
            a,b = prop.size
            keep = (b*dz>.110)&(a*dz<.36)
            if not keep.any():
                continue
            zs,scale = levels[keep],dz[keep]
            xy = o[:2]+scale[:,None,None]*edges(prop.corners())
            xyz = np.concatenate([xy,np.broadcast_to(zs[:,None,None],xy.shape[:-1]+(1,))],axis=2)
            votes = [other.sample(xyz).mean(axis=1) for other in views+[front] if other is not v]
            merit = np.max(votes,axis=0)+.6*np.mean(votes,axis=0)
            k = np.argmax(merit)
            score = prop.score+merit[k]
            result.append(Face(o[:2]+prop.xy*scale[k],zs[k],prop.size*scale[k],prop.angle,score))
    return sorted(result,key=lambda f:-f.score)


def pair_cabinets(candidates):
    best = None
    quality = -np.inf
    for i,f in enumerate(candidates):
        for g in candidates[:i]:
            if min(f.distance(g.xy),g.distance(f.xy))<.04:
                continue
            cost = 8*abs(f.z-g.z)+5*np.linalg.norm(f.size-g.size)
            score = f.score+g.score - cost
            if score>quality:
                best,quality = [f,g],score
    return best


def table_height(pair,front,views=()):
    """Find the cabinet feet, using only edges facing each camera."""
    top = np.mean([c.z for c in pair])
    length = np.mean([c.size[0] for c in pair])
    levels = top - np.arange(.45*length,1.19*length,.001)
    votes = np.zeros(len(levels))
    for view in (front,*views):
        origin = view.cam.camera_to_world[:2,3]
        for cab in pair:
            p = cab.corners()
            q = np.roll(p,1,axis=0)
            for i,mid in enumerate((p+q)/2):
                normal = mid-cab.xy
                if np.dot(origin-mid,normal)<.05*np.linalg.norm(normal):
                    continue
                line = np.linspace(p[i],q[i],44)[4:-4]
                samples = np.empty((len(levels),len(line),3))
                samples[:,:,:2] = line
                samples[:,:,2] = levels[:,None]
                # Give the single wide front view comparable weight to the sweep.
                votes += (3 if view is front else 1)*view.sample(samples).mean(axis=1)
    base = float(levels[np.argmax(votes)])
    # The visible lower trim is raised above the tabletop. Triangulate the
    # long edge of the table itself, using the trim only for a search band.
    gray = cv2.cvtColor(front.cam.rgb,cv2.COLOR_RGB2GRAY)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    heights = base+np.arange(-.055,.009,.001)
    best,table = .15,base-.08*length
    if lines is not None and views:
        for line in lines[:,0]:
            a,b = line.reshape(2,2)
            if np.linalg.norm(b-a)<.38*gray.shape[1]:
                continue
            o,d = pixel_rays(front.cam,np.linspace(a,b,150))
            if d[:,2].max()>-.05:
                continue
            xyz = o+(heights[:,None,None]-o[2])*d[None,:,:]/d[None,:,2:]
            votes = np.max([other.sample(xyz) for other in views],axis=0).mean(axis=1)
            # Favor long upper edges over the lower lip of the table.
            weight = np.linalg.norm(b-a)/gray.shape[1]
            score = votes.max()*weight*np.exp((heights[votes.argmax()]-base)/.08)
            if score>best:
                best,table = score,heights[votes.argmax()]
    return float(table)


def surface_points(views):
    """Height evidence on printed labels, including tilted/overlapping boxes."""
    sift = cv2.SIFT_create(nfeatures=520,contrastThreshold=.018)
    features = [sift.detectAndCompute(cv2.cvtColor(v.cam.rgb,cv2.COLOR_RGB2GRAY),None) for v in views]
    points = []
    for i,(ka,da) in enumerate(features):
        for j,(kb,db) in enumerate(features[:i]):
            if da is None or db is None or len(db)<2:
                continue
            ca,cb = views[i].cam,views[j].cam
            if np.linalg.norm(ca.camera_to_world[:3,3]-cb.camera_to_world[:3,3])<.055:
                continue
            pairs = [(ka[m.queryIdx].pt,kb[m.trainIdx].pt) for m,n in cv2.BFMatcher().knnMatch(da,db,k=2) if m.distance<.70*n.distance]
            if not pairs:
                continue
            oa,ra = pixel_rays(ca,np.array(pairs)[:,0])
            ob,rb = pixel_rays(cb,np.array(pairs)[:,1])
            for a,b in zip(ra,rb):
                if a@b > .995:
                    continue
                p,err = triangulate_rays([oa,ob],[a,b])
                if err<.0025:
                    points.append(p)
    return np.array(points).reshape(-1,3)


def exposure(cam,cabs):
    mask = np.zeros(cam.rgb.shape[:2],np.uint8)
    for cab in cabs:
        uv,d = project_points(cam,np.c_[cab.corners(),np.full(4,cab.z)])
        if (d>0).all():
            cv2.fillConvexPoly(mask,np.rint(uv).astype('int32'),1)
    colors = cam.rgb[mask>0]
    if len(colors)<200:
        return 1.
    return np.clip(np.median(colors[:,0])/52,.79,1.22)


def regions(cam,cabs,relaxed=False):
    gain = exposure(cam,cabs)
    for k,mask in enumerate(signals(cam.rgb,gain)):
        s = cam.rgb.shape[1]/640
        if not relaxed and s>.65:
            mask = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),'uint8'))
        n = 2*max(1,round((5 if relaxed else 4)*s))+1
        joined = cv2.morphologyEx(mask.astype('uint8'),cv2.MORPH_CLOSE,np.ones((n,n),'uint8'))
        for cnt in cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(cnt)>75*s*s:
                yield k,cnt.reshape(-1,2)


def tabletop_regions(cam):
    """A separated package has a strong outline against the light table.

    This supplies a tighter center than fragments of the printed lettering
    observed at long range. Require the ink of the proposed class inside.
    """
    h,w = cam.rgb.shape[:2]
    gain = np.clip(np.percentile(cam.rgb[::6,::6,0],70)/178,.75,1.25)
    mask = (cam.rgb.max(axis=2)<119*gain).astype('uint8')
    joined = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
    ink = signals(cam.rgb,gain)
    for cnt in cv2.findContours(joined,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(cnt)
        if not .0004*h*w<area<.065*h*w:
            continue
        a,b = cv2.minAreaRect(cnt)[1]
        if a*b==0 or area<.69*a*b:
            continue
        blob = cv2.drawContours(np.zeros_like(mask),[cnt],0,1,-1).astype(bool)
        if ink[0][blob].mean()>.06:
            yield 0,cnt.reshape(-1,2)


def packages(views,cabs,table,relaxed=False,points=None):
    if points is None:
        points = surface_points(views)
    hits, sides = [], []
    for view in views:
        cam = view.cam
        o = cam.camera_to_world[:3,3]
        proposals = [(k,uv,'ink') for k,uv in regions(cam,cabs,relaxed)]
        proposals.extend((k,uv,'outline') for k,uv in tabletop_regions(cam))
        proposals.extend((0,uv,'side') for uv in side_regions(cam,cabs))
        for k,uv,region in proposals:
            outline = region=='outline'
            side = region=='side'
            for support in ([None] if outline else [*cabs,None]):
                floor = table if support is None else support.z
                height = ((.022,.014) if support is None else (.032,.019))[k]
                z = floor+(.046 if side else height)
                if z>=o[2]-.04:
                    continue
                initial = rectangle(on_plane(cam,uv,z))
                if support is not None:
                    if support.distance(initial.xy)>.012:
                        continue
                elif min(c.distance(initial.xy) for c in cabs)<.004 or min(c.distance(initial.xy) for c in cabs)>.36:
                    continue
                nearby = (np.linalg.norm(points[:,:2]-initial.xy,axis=1)<.028)
                near = points[nearby,2]
                if len(near)>=4 and abs(np.median(near)-z)>.10:
                    continue
                good = near[(near>floor+.005)&(near<floor+.10)]
                if len(good)>=4:
                    z = float(np.median(good))
                xy = on_plane(cam,uv,z).astype('float32')
                box = rectangle(xy)
                a,b = box.size
                if not (.029<a<.114 and .013<b<.074 and a/b<4.4):
                    continue
                fill = cv2.contourArea(xy)/(a*b)
                if fill<.14:
                    continue
                # Use package dimensions as soft appearance priors only.
                ideal = np.array([.080,.044] if k==0 else [.061,.035])
                if side:
                    if not (.058<a<.108 and .016<b<.043 and fill>.52):
                        continue
                    ideal = np.array([.080,.028])
                score = 1.5 - 23*np.linalg.norm(box.size-ideal) + .48*fill
                score += .42*min(1.,len(good)/10) - .65*np.linalg.norm(o[:2]-box.xy)
                if support is None:
                    score += .32*outline+.25*min(1.,len(good)/6)
                box.floor,box.z,box.kind,box.score = floor,z,k,score
                (sides if side else hits).append(box)
    # A leaning carton can show both faces. Keep the printed top as the
    # preferred pinch reference if clearly observed on this same support.
    tops = [b for b in hits if b.kind==0 and b.score>=.95]
    return hits+[s for s in sides if not any(b.floor==s.floor and
                 np.linalg.norm(b.xy-s.xy)<.045 for b in tops)]


def blue_ink(rgb, gain=1.):
    h,s,b = cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    return (h>88)&(h<130)&(s>42)&(b>68*gain)


def side_regions(cam,cabs):
    """The long blue side panel can face up at pickup or after release."""
    blue = blue_ink(cam.rgb,exposure(cam,cabs)).astype('uint8')
    radius = max(1,round(3*blue.shape[1]/640))
    kernel = np.ones((2*radius+1,)*2,'uint8')
    mask = cv2.morphologyEx(blue,cv2.MORPH_CLOSE,kernel)
    for cnt in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        if len(cnt)>=4 and cv2.contourArea(cnt)>.0004*blue.size:
            yield cnt.reshape(-1,2)


def on_top(box,cab):
    """Use the same measured support criterion for verification and retry."""
    # A sliver straddling the rim can be a projection from the table.
    inset = min(.012,box.size[1]/2)
    return abs(box.floor-cab.z)<.01 and cab.distance(box.xy)<=-inset


def role_score(cab,hits):
    def evidence(box):
        return max(0.,box.score)*np.exp(-max(0.,cab.distance(box.xy))/.08)
    return sum(max((evidence(b) for b in hits if b.kind==k),default=0.) for k in range(2))


def select(hits,k,src,dst,hint=None):
    def utility(box):
        bonus = .55*np.exp(-max(src.distance(box.xy),0)/.055)
        return box.score+bonus-(0 if hint is None else min(1.,12*np.linalg.norm(hint-box.xy)))
    return max((b for b in hits if b.kind==k and not on_top(b,dst)),key=utility,default=None)
