"""Calibrated table estimation and metric shape cues. Image axes in a crop are world X,Y."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.perception.rgb_geometry import project_points, pixel_rays


@dataclass
class Target:
    kind: str
    xy: np.ndarray
    score: float
    yaw: float = 0.0     # long axis modulo pi
    length: float = 0.
    width: float = 0.
    lid: bool = False  # A label fragment alone cannot establish an upright axis.

    def bays(self, origin):
        delta = self.length * .245 * np.array([np.cos(self.yaw), np.sin(self.yaw)])
        return sorted([self.xy + delta, self.xy - delta], key=lambda x: np.linalg.norm(origin - x))


def norm(x):
    return np.linalg.norm(x)


def support(cameras, tcp_z):
    """Fit the tabletop by aligning the subtle wood grain across wrist baselines.

    Feature counts alone bias the plane toward printed labels. Sample the broad
    low-saturation texture instead, trimming occlusions and the fingers.
    """
    estimates = []
    for c,d in zip(cameras,cameras[1:]):
        hsv = cv2.cvtColor(c.rgb,cv2.COLOR_RGB2HSV)
        good = cv2.inRange(hsv,(5,22,105),(35,91,232))
        good[int(len(good)*.74):] = 0
        v,u = np.where(good)
        if len(u)<1200:
            continue
        stride = max(1,len(u)//3600)
        u,v = u[::stride],v[::stride]
        origin,rays = pixel_rays(c,np.c_[u,v])
        origin = np.reshape(origin,(-1,3))[0]
        rays /= rays[:,2:3]
        colors = c.rgb[v,u].astype(np.float32)
        def fit(zs):
            errors = []
            for z in zs:
                uv,_ = project_points(d,origin+(z-origin[2])*rays)
                rgb = cv2.remap(d.rgb,np.float32(uv[:,None]),None,cv2.INTER_LINEAR)[:,0]
                errors.append(np.abs(colors-rgb).mean(axis=1))
            errors = np.array(errors)
            keep = (errors<14).mean(axis=0)>.65
            if keep.sum()<250:
                return None
            scores = np.minimum(errors[:,keep],6).mean(1)
            if scores.min()>.91*np.median(scores):
                return None
            return zs[np.argmin(scores)]
        coarse = fit(np.arange(tcp_z-.49,tcp_z-.11,.005))
        if coarse is not None:
            fine = fit(coarse+np.arange(-9,10)*.001)
            estimates.append(coarse if fine is None else fine)
    if estimates:
        return float(np.median(estimates))
    return features_plane(cameras,tcp_z)


def features_plane(cameras, tcp_z):
    """Fallback on stationary matched wrist features."""
    sift = cv2.SIFT_create(nfeatures=1700, contrastThreshold=.012)
    features = [sift.detectAndCompute(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY), None) for c in cameras]
    samples = []
    for i, (a, da) in enumerate(features):
        for j, (b, db) in enumerate(features[:i]):
            if da is None or db is None or len(db) < 2:
                continue
            pairs = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < .78*n.distance]
            if not pairs:
                continue
            o, u = pixel_rays(cameras[i], [a[m.queryIdx].pt for m in pairs])
            p, v = pixel_rays(cameras[j], [b[m.trainIdx].pt for m in pairs])
            rel = np.asarray(p).reshape(-1, 3)[0] - np.asarray(o).reshape(-1, 3)[0]
            uv = (u*v).sum(1)
            d = np.maximum(1 - uv**2, 1.e-9)
            x = o + u * (((u@rel) - uv*(v@rel))/d)[:, None]
            y = p + v * ((uv*(u@rel) - (v@rel))/d)[:, None]
            z = (x[:, 2] + y[:, 2]) * .5
            valid = (d > .01) & (np.linalg.norm(x-y, axis=1) < .004) & (z < tcp_z-.11) & (z > tcp_z-.52)
            samples.extend(z[valid])
    if not samples:
        return None
    z = np.sort(samples)
    counts = np.searchsorted(z, z+.005) - np.searchsorted(z, z-.005)
    peaks = z[counts >= max(2, .55 * counts.max())]
    if not len(peaks):
        return None
    top = z[np.argmax(counts * (z < peaks[0]+.018))]
    return float(np.median(z[abs(z-top)<.006]))


SCALE = 1000  # pixels / meter


def overhead(cam, center, z, span):
    n = int(round(span*SCALE))
    corners = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
    xy = (corners-n/2)/SCALE + center
    pixels, depths = project_points(cam, np.c_[xy, np.full(4, z)])
    if not np.all(depths > .001) or not np.isfinite(pixels).all():
        return None
    transform = cv2.getPerspectiveTransform(corners, np.float32(pixels))
    rgb = cv2.warpPerspective(cam.rgb, transform, (n,n), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                              borderValue=(123,123,123))
    return rgb


def masks(rgb):
    h,s,v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    warm = ((h <= 33) | (h >= 169)) & (s > 98) & (v > 43)
    lid = (h > 88) & (h < 133) & (s > 19) & (s < 125) & (v > 28) & (v < 119)
    label = ((h < 11) | (h > 169) | ((h > 36) & (h < 88))) & (s > 105) & (v > 19)
    return {
        'warm': warm,
        'butter': warm | (v < 121) | ((s > 77) & (h > 89) & (h < 132)),
        'sauce': lid,
        'label': label,
        'pan': (v < 106) & (s < 115),
        'rack': (s < 24) & (v > 136),
    }


def shape(contour):
    (u,v), (w,h), a = cv2.minAreaRect(contour)
    if h > w:
        w, h, a = h, w, a + 90
    return np.array([u,v]), w, h, np.deg2rad(a)


def extract(rgb, center, kind):
    cues = masks(rgb)
    n = len(rgb)
    k = {'rack': 17, 'pan': 7, 'butter': 5, 'sauce': 5}[kind]
    # The pan's center is table-colored. Detect the inner boundary of the dark ring,
    # which excludes its handle. Use the steel lid of the upright can, ignoring its side.
    layers = [kind]
    if kind == 'sauce':
        layers.append('label')
    if kind == 'butter':
        layers.append('warm')
    for layer in layers:
        mask = cues[layer].astype('uint8')
        filled = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k,k),np.uint8))
        for c in cv2.findContours(filled,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            if area < (5000 if kind in ('rack','pan') else 200):
                continue
            pt, length, width, a = shape(c)
            x,y,w,h = cv2.boundingRect(c)
            quality = 1.
            if kind == 'rack':
                if not (145 < length < 360 and 100 < width < 260):
                    continue
                size = ((length-234)/44)**2 + ((width-205)/56)**2
            elif kind == 'pan':
                if not (120 < length < 227 and .71*length < width):
                    continue
                (u,v),radius = cv2.minEnclosingCircle(c)
                pt = np.array([u,v])
                if not .63 < area/(np.pi*radius**2) < 1.02:
                    continue
                size = ((radius-76)/18)**2 + ((length-width)/32)**2
                if filled[round(v),round(u)]:
                    quality *= .65
            elif kind == 'sauce':
                if not (28 < length < 117 and 19 < width < 91):
                    continue
                if layer=='label':
                    quality = .23
                    size = ((length-76)/24)**2 + ((width-51)/17)**2
                else:
                    size = ((length-63)/18)**2 + ((width-59)/18)**2
            else:
                if not (34 < length < 113 and 17 < width < 63):
                    continue
                warm = cues['warm'][y:y+h,x:x+w].sum()
                if warm<.08*area:
                    continue
                size = ((length-79)/19)**2 + ((width-41)/13)**2
                if layer=='warm':
                    quality = .5
            score = quality*np.exp(-.5*size) * np.sqrt(area/(length*width))
            if min(x,y,n-x-w,n-y-h) < 2:
                score *= .23
            lid = layer == 'sauce' and width >= 38 and length <= 84 and length <= 1.45*width
            yield Target(kind, center+(pt-n*.5)/SCALE, float(score), a, length/SCALE, width/SCALE, lid)


HEIGHT = {'pan':.004, 'rack':.159, 'sauce':.074, 'butter':.011}


def detect(cam, center, table, kinds, span):
    out = []
    for kind in kinds:
        extent = max(span,1.63) if kind=='rack' and span>1 else span
        rgb = overhead(cam, center, table+HEIGHT[kind], extent)
        if rgb is not None:
            out.extend(extract(rgb, center, kind))
    return out


def select(candidates, kind, near=None):
    items = [t for t in candidates if t.kind == kind]
    if not items:
        return None
    radius = .05 if kind in ('rack','pan') else .032
    def weight(t):
        d = norm(t.xy-near) if near is not None else 0.
        votes = sum(s.score for s in items if norm(t.xy-s.xy) < radius)
        return t.score * (1 + .65*votes) / (1 + (d/.06)**2)
    return max(items, key=weight)


def in_view(cam, xyz, kind, radius):
    uv, z = project_points(cam, np.array([xyz]))
    if z[0] <= 0:
        return False
    u,v = np.rint(uv[0]).astype(int)
    r = int(cam.intrinsics[0,0]*radius/z[0])
    h,w = cam.rgb.shape[:2]
    crop = cam.rgb[max(0,v-r):min(v+r+1,h),max(0,u-r):min(u+r+1,w)]
    if not (0<=u<w and 0<=v<h and crop.size):
        return False
    cues = masks(crop)
    evidence = cues['warm'] if kind=='butter' else (cues['sauce'] | cues['label'])
    return evidence.sum() > max(6,.04*r*r)
