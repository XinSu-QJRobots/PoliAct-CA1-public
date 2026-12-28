"""Metric visual estimates from the glass silhouette, cork and mug rim."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import (
    pixel_rays, project_points, intersect_horizontal_plane, triangulate_point,
    triangulate_views_robust,
)

# Shape priors from apparent diameters and heights under calibrated projection.
HEIGHT = .166
MUG_HEIGHT = .114
RIM_RADIUS = .049


def unit(x):
    return x / max(1e-8, np.linalg.norm(x))


def components(mask, minimum):
    _, lab, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    order = np.argsort(-stats[1:, 4]) + 1
    for i in order[:48]:
        x, y, w, h, area = stats[i]
        if area < minimum:
            break
        yield centers[i], (x, y, w, h), area, lab[y:y+h, x:x+w] == i


@dataclass
class Bottle:
    top: np.ndarray
    score: float
    axis: np.ndarray
    length: float = HEIGHT

    @property
    def grasp(self):
        if self.axis[2] < .5:
            return self.top - self.axis * (.55 * self.length)
        # Grip low enough on the neck for pad contact, leaving headroom for the cork.
        return self.top - self.axis * .024

    @property
    def support(self):
        return self.top[2] - (self.length if self.axis[2] > .5 else .022)


class View:
    def __init__(self, camera):
        self.cam = camera
        im = camera.rgb
        self.h, self.w = im.shape[:2]
        self.k = self.h / 480.
        self.origin = np.asarray(camera.camera_to_world)[:3, 3]
        self.right = unit(np.r_[camera.camera_to_world[:2, 0], 0.])
        hue, sat, val = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
        r,g,b = cv2.split(im.astype('int16'))
        # The glass is nearly black with a faint green cast. Keep the
        # colour difference separate from brightness to reject chair shadows.
        self.glass = (g-r >= 2) & (g-b >= 2) & (val < 66)
        self.dark = (val < 38) | self.glass
        self.cork = (hue >= 8) & (hue <= 21) & (sat > 105) & (val > 104)
        self.yellow = (hue >= 21) & (hue <= 35) & (sat > 77) & (val > 125)
        self.white = (sat < 58) & (val > 145)

    def sample(self, points, field=None):
        uv, depth = project_points(self.cam, points.reshape(-1, 3))
        x,y = np.rint(np.nan_to_num(uv, nan=-1., neginf=-1., posinf=-1.)).astype(int).T
        good = (x >= 0) & (x < self.w) & (y >= 0) & (y < self.h) & (np.ravel(depth) > 0)
        out = np.zeros(len(x), dtype='float32')
        data = self.dark if field is None else field
        out[good] = data[y[good], x[good]]
        return out.reshape(points.shape[:-1])

    def stems(self):
        hits = []
        for mask, weight in [(self.glass,1.), (self.dark,.38)]:
            for _, (x,y,w,h), area, patch in components(mask, 24*self.k**2):
                if h < max(2.*w*.72,12*self.k) or w < 2 or h > .38*self.h or y < 1:
                    continue
                v,u = np.nonzero(patch[:max(2,h//5)])
                if len(u) < 2:
                    continue
                neck = np.ptp(u) + 1
                score = weight * min(h/w,3.) * min(1.,h/(33*self.k)) * min(1.,area/(w*h*.5))
                score *= min(1., w/(neck*1.65))
                tip = np.array([x+np.median(u), y-.055*h])
                foot = np.array([x+np.median(np.nonzero(patch[-max(2,h//5):])[1]), y+.945*h])
                hits.append((score,tip,foot))
        return sorted(hits,key=lambda a:-a[0])[:6]

    def caps(self):
        hits = []
        # A compact tan disk contiguous with dark glass, independent of
        # the azimuth of the view and of which way the background slopes.
        for centre,(x,y,w,h),area,_ in components(self.cork, 13*self.k**2):
            size = max(w,h)
            if size > self.h*.23 or min(w,h) < .52*size or area < .47*w*h:
                continue
            sl = np.s_[max(0,y-size):y+h+size, max(0,x-size):x+w+size]
            contact = self.glass[sl].sum()/area
            if contact < .16 and self.dark[sl].sum() < area*.55:
                continue
            quality = min(1.,.25+contact) * min(w,h)/size * area/(w*h)
            if quality > .17:
                hits.append((quality,centre))
        return sorted(hits,key=lambda a:-a[0])[:4]

    def rims(self):
        # Ellipses from both inner and outer edges can vote for the same
        # centre. Require a light rim with a yellow segment or handle.
        gray = cv2.cvtColor(self.cam.rgb,cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray,48,100)
        hits = []
        for contour in cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0]:
            if len(contour) < max(10,round(24*self.k)):
                continue
            ellipse = cv2.fitEllipse(contour)
            (x,y),(a,b),angle = ellipse
            if not (a > 12*self.k and b < .49*self.h and b < 1.83*a and len(contour) > 1.6*a):
                continue
            if min(x,y,self.w-x,self.h-y) < .30*a:
                continue
            ring = np.zeros_like(gray)
            cv2.ellipse(ring,ellipse,1,max(2,round(.12*b)))
            inside = ring.astype(bool)
            gold, white = self.yellow[inside].mean(), self.white[inside].mean()
            if gold < .012 or white < .06:
                continue
            quality = np.sqrt(min(1.,gold/.13)*min(1.,white/.35))
            hits.append((quality,np.array([x,y]),b))
        return sorted(hits,key=lambda a:-a[0])[:8]

    def mugs(self):
        return [(q,p) for q,p,_ in self.rims()]


def plane_grid(view, uv, height):
    origin, rays = pixel_rays(view.cam, np.asarray(uv).reshape(-1,2))
    rays = rays[rays[:,2] < -.04]
    t = (height-origin[2])/rays[:,2]
    return origin + rays[t>0] * t[t>0,None]


def apparent_top(front, tip, foot):
    # Solve for the range that makes the apparent axis one bottle tall.
    origin, rays = pixel_rays(front.cam,np.stack([tip,foot]))
    t = np.linalg.lstsq(np.column_stack([rays[0],-rays[1]]),[0.,0.,.94*HEIGHT],rcond=None)[0]
    return origin + t[0]*rays[0]


def single_cap(views, support, reference_z):
    # Preserve even a single credible cork when front segmentation merges
    # with the background. Prefer height from the independently observed mug.
    candidates = []
    for view, hits in views:
        for quality,uv in hits:
            if support is not None:
                z = support + HEIGHT
            else:
                # Use apparent cork diameter for a provisional survey target.
                # This also gives the next wrist sweep a parallax centre.
                x,y = np.rint(uv).astype(int)
                _, labels, stats, _ = cv2.connectedComponentsWithStats(view.cork.astype('uint8'))
                component = labels[y,x]
                if component:
                    diameter = np.sqrt(4*stats[component,4]/np.pi)
                    distance = .015*view.cam.intrinsics[0,0]/max(1.,diameter)
                    o,ray = pixel_rays(view.cam,uv[None])
                    optical = view.cam.camera_to_world[:3,2]
                    z = o[2] + distance*ray[0,2]/max(.1,ray[0]@optical)
                    z = np.clip(z,reference_z-.25,reference_z+.15)
                else:
                    z = reference_z-.5*HEIGHT
            p = intersect_horizontal_plane(view.cam,*uv,z)
            if p is not None:
                confidence = .22+.06*quality
                candidates.append(Bottle(p,float(confidence),np.array([0.,0.,1.])))
    return max(candidates,key=lambda b:b.score,default=None)


def locate_bottle(front, wrists, reference_z, prior=None, support=None):
    stems = front.stems()
    views = [(v,v.caps()) for v in wrists]
    up = np.array([0.,0.,1.])
    proposals = []
    # Match image landmarks, preferring front/wrist parallax. Multiple
    # wrist baselines alone can recover a cork hidden in the front image.
    groups = [(front,[(min(1.,q/2),uv) for q,uv,_ in stems])] + views
    for i,(a,aa) in enumerate(groups):
        for b,bb in groups[i+1:]:
            if np.linalg.norm(a.origin-b.origin) < .045:
                continue
            for sa,ua in aa:
                for sb,ub in bb:
                    try:
                        p,err,_ = triangulate_point([a.cam,b.cam],[ua,ub])
                    except (ValueError,np.linalg.LinAlgError):
                        continue
                    if not np.isfinite(p).all() or abs(p[2]-reference_z) > .27 or err > .019:
                        continue
                    quality = np.sqrt(sa*sb)/(1+(err/.009)**2)
                    if i == 0:
                        quality += .24
                    matches = []
                    for view, options in groups:
                        if not options:
                            continue
                        pix, depth = project_points(view.cam,p[None])
                        residual, uv = min(((np.linalg.norm(pix[0]-uv),uv) for _,uv in options),key=lambda a:a[0])
                        if depth[0] > 0 and residual < 6*view.k:
                            matches.append((view.cam,uv))
                    if len(matches) >= 3:
                        try:
                            p,_,_,ids = triangulate_views_robust(*zip(*matches),max_reproj_px=5.)
                            quality += .17*len(ids)
                        except (ValueError,np.linalg.LinAlgError):
                            pass
                    if prior is not None:
                        quality += .3*np.exp(-np.linalg.norm(p-prior.top)/.02)
                    proposals.append(Bottle(p,float(quality),up))
    if proposals:
        return max(proposals,key=lambda b:b.score)
    if prior is not None and prior.score >= .29:
        return prior
    if any(hits for _,hits in views):
        if support is None:
            rim = locate_mug([front]+wrists,None)
            if rim is not None and abs(rim[2]+HEIGHT-MUG_HEIGHT-reference_z) < .27:
                support = rim[2] - MUG_HEIGHT
        cap = single_cap(views,support,reference_z)
        if cap is not None:
            return cap
    if prior is not None:
        return prior
    for q,tip,foot in stems:
        p = apparent_top(front,tip,foot)
        if abs(p[2]-reference_z) > .25:
            p = intersect_horizontal_plane(front.cam,*tip,reference_z-.5*HEIGHT)
        if p is not None:
            return Bottle(p,.085*q,up)
    return None


def locate_mug(views, bottle):
    z = None if bottle is None else bottle.support + MUG_HEIGHT
    groups = [(view, view.rims()) for view in views]
    candidates = []
    for i,(a,aa) in enumerate(groups):
        for sa,ua,da in aa:
            if z is not None:
                q = intersect_horizontal_plane(a.cam,*ua,z)
                if q is not None:
                    depth = project_points(a.cam,q[None])[1][0]
                    radius = da*.5*depth/a.cam.intrinsics[0,0]
                    candidates.append((.65*sa/(1+((radius-RIM_RADIUS)/.009)**2),q))
            for b,bb in groups[i+1:]:
                if np.linalg.norm(a.origin-b.origin) < .055:
                    continue
                for sb,ub,db in bb:
                    try:
                        p,err,_ = triangulate_point([a.cam,b.cam],[ua,ub])
                    except (ValueError,np.linalg.LinAlgError):
                        continue
                    if not np.isfinite(p).all() or err > .022:
                        continue
                    penalty = (err/.009)**2 + (0 if z is None else ((p[2]-z)/.025)**2)
                    for view,diam in [(a,da),(b,db)]:
                        depth = project_points(view.cam,p[None])[1][0]
                        radius = diam*.5*depth/view.cam.intrinsics[0,0]
                        penalty += ((radius-RIM_RADIUS)/.011)**2
                    candidates.append((np.sqrt(sa*sb)/(1+penalty),p))
    if not candidates:
        return None
    scores = np.array([c[0] for c in candidates])
    pts = np.stack([c[1] for c in candidates])
    support = np.exp(-(np.linalg.norm(pts[:,None,:]-pts[None,:,:],axis=2)/.022)**2)
    best = np.argmax(scores + support @ scores)
    return np.average(pts,axis=0,weights=support[best]*scores)


def fallen_candidate(wrists, support):
    # Find a low elongated silhouette on the support. The narrow end is
    # the neck. A rim observation can supply the height even on first sight.
    result = []
    for v in wrists:
        for _, (x,y,w,h), _, mask in components(v.glass, 85*v.k**2):
            if x == 0 or y == 0 or x+w >= v.w or y+h >= v.h:
                continue
            vs,us = np.nonzero(mask)
            cloud = plane_grid(v,np.c_[us+x,vs+y][::3],support+.022)
            if len(cloud) < 10:
                continue
            mid = cloud.mean(0)
            axis = np.linalg.eigh(np.cov((cloud-mid).T))[1][:,-1]
            along = (cloud-mid)@axis
            across = (cloud-mid)@np.cross(axis,[0,0,1])
            length,width = np.ptp(along),np.ptp(across)
            if not (.115 < length < .22 and .029 < width < .069 and length > 2.35*width):
                continue
            lo,hi = along.min(),along.max()
            if np.std(across[along > hi-.035]) > np.std(across[along < lo+.035]):
                axis,hi = -axis,-lo
            result.append(Bottle(mid+hi*axis,.4-abs(HEIGHT-length),axis,length))
    return max(result,key=lambda b:b.score,default=None)


def attached(view, grasp, axis, depth):
    p = grasp - np.linspace(.037,depth-.008,14)[:,None]*axis
    normal = unit(np.cross(axis,grasp-view.origin))
    samples = p[:,None,:] + np.linspace(-.012,.012,7)[None,:,None]*normal
    return float(view.sample(samples,view.glass).mean())
