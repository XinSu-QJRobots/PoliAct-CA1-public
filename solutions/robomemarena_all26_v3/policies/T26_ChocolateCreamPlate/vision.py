"""Calibrated horizontal rectification, circular supports and package proposals."""
from dataclasses import dataclass
import numpy as np
import cv2
from poliact.perception.rgb_geometry import intersect_horizontal_plane, project_points, triangulate_rays


def principal(cam, z):
    p = intersect_horizontal_plane(cam, *cam.intrinsics[:2, 2], z)
    return None if p is None else p[:2]


def ortho(cam, center, z, span, scale):
    # Output image axes are world x and y. Pixel centers have metric spacing.
    n = int(span * scale + .5)
    origin = np.asarray(center) - n / (2 * scale)
    pose = cam.camera_to_world
    plane = np.eye(3) / scale
    plane[:, 2] = np.r_[origin, z] - pose[:3, 3]
    H = cam.intrinsics @ pose[:3, :3].T @ plane
    img = cv2.warpPerspective(cam.rgb, H, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return img, origin


@dataclass
class Ring:
    xy: np.ndarray
    z: float
    radius: float
    score: float
    eye: np.ndarray

    def at(self, z):
        fac = (z - self.eye[2]) / (self.z - self.eye[2])
        return Ring(self.eye[:2] + fac * (self.xy - self.eye[:2]), z, fac * self.radius, self.score, self.eye)


def rings(cam, z, center=None, wrist=False):
    if center is None:
        center = principal(cam, z)
    if center is None:
        return []
    scale = 780 if wrist else 480
    rgb, origin = ortho(cam, center, z, .64 if wrist else 1.36, scale)
    # The rim's three red stripes merge under foreshortening. Use local
    # red excess relative to the green-blue slope to reject warm wood.
    r,g,b = rgb.astype(np.float32).transpose(2,0,1)
    signal = np.clip((r-2*g+b-7)/34,0,1)*np.clip((r-88)/45,0,1)
    result = []
    for radius in np.arange(.053,.092,.004):
        R = radius*scale
        m = int(1.25*R)
        y,x = np.ogrid[-m:m+1,-m:m+1]
        d = np.hypot(x,y)/R
        band = np.exp(-.5*((d-.84)/.115)**2)
        flanks = ((d>.35)&(d<.61) | (d>1.04)&(d<1.24)).astype(float)
        kernel = band/band.sum() - flanks/flanks.sum()
        score = cv2.filter2D(signal, -1, kernel, borderType=cv2.BORDER_CONSTANT)
        peaks = (score == cv2.dilate(score,np.ones((m,m),np.uint8))) & (score>.038)
        for v,u in zip(*np.where(peaks)):
            result.append(Ring(origin + np.array([u,v])/scale, z, radius, float(score[v,u]),
                               cam.camera_to_world[:3,3].copy()))
    if result:
        distinct = []
        for circle in sorted(result,key=lambda r:-r.score):
            if all(np.linalg.norm(circle.xy-o.xy)>.06 for o in distinct):
                distinct.append(circle)
        return distinct
    # Achromatic fallback when red evidence is missing.
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 1.15)
    r_min, r_max = int(.065*scale), int(.195*scale)
    hough = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1.25, .025*scale, param1=60,
                              param2=23, minRadius=r_min, maxRadius=r_max)
    if hough is None:
        return []
    # Score concentric edge support over full azimuth, allowing occluded arcs.
    angles = np.arange(128) * (np.pi/64)
    c, s = np.cos(angles)[None], np.sin(angles)[None]
    rr = np.arange(r_min-12, r_max+5)[:, None]
    gx, gy = [cv2.Sobel(gray, cv2.CV_32F, dx, 1-dx) for dx in (1, 0)]
    valid = cv2.erode((rgb.max(2) > 5).astype(np.uint8), np.ones((7, 7), np.uint8))
    result = []
    for x, y, _ in hough[0, :80]:
        u = np.clip(np.rint(x+c*rr).astype(int), 0, len(rgb)-1)
        v = np.clip(np.rint(y+s*rr).astype(int), 0, len(rgb)-1)
        a, b = gx[v,u], gy[v,u]
        response = np.abs(a*c+b*s) - .9*np.abs(b*c-a*s)
        coverage = np.mean(np.clip((response-16)/65, 0, 1) * valid[v,u], axis=1)
        pooled = np.convolve(coverage, np.ones(5)/5, mode='same')
        peaks = np.where((pooled >= np.roll(pooled, 1)) & (pooled >= np.roll(pooled,-1)) &
                         (rr[:,0] >= r_min) & (pooled > max(.10, .46*max(pooled))))[0]
        if len(peaks) == 0:
            continue
        idx = peaks[-1]
        score = float(max(pooled) + .55*pooled[idx] + np.sum(pooled[max(0,idx-int(.035*scale)):idx+1])/(.024*scale))
        result.append(Ring(origin + np.array([x,y])/scale, z, float(rr[idx,0]/scale), score,
                           cam.camera_to_world[:3,3].copy()))
    return sorted(result, key=lambda r: -r.score)


def choose_pair(circles):
    pairs = []
    for i, a in enumerate(circles):
        for b in circles[i+1:]:
            dist = np.linalg.norm(a.xy-b.xy)
            ratio = min(a.radius, b.radius)/max(a.radius, b.radius)
            if dist > 1.55 * max(a.radius,b.radius) and ratio > .58:
                pairs.append((np.sqrt(a.score*b.score)*ratio, [a,b]))
    return max(pairs, key=lambda t:t[0])[1] if pairs else []


def fit_level(groups, prior):
    # Each group contains the same plate in different cameras. Its center
    # emits one calibrated ray per view regardless of rectification height.
    heights = []
    for g in groups:
        for i, a in enumerate(g):
            for b in g[i+1:]:
                rays = np.array([np.r_[r.xy,r.z]-r.eye for r in (a,b)])
                rays /= np.linalg.norm(rays,axis=1)[:,None]
                if np.linalg.norm(np.cross(*rays)) < .16:
                    continue
                p, err = triangulate_rays([a.eye,b.eye], rays)
                if err < .018 and abs(p[2]-prior) < .155:
                    heights.append(p[2])
    z = float(np.median(heights)) if heights else prior
    plates = []
    for g in groups:
        adjusted = [r.at(z) for r in g]
        xy = np.median([r.xy for r in adjusted], axis=0)
        plates.append(xy)
    radius = np.median([r.at(z).radius for g in groups for r in g])
    return plates, z, float(radius)


def labels(rgb):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    r, g, b = rgb.astype(np.float32).transpose(2,0,1)
    # Chocolate printing is much darker than the red glaze on the plates.
    brown = (r > 1.24*g+4) & (r > b*1.17) & (g < 69) & (v > 12) & (r < 172)
    blue = (h > 86) & (h < 137) & (s > 31) & (v > 40) & (b > r*1.12)
    return brown, blue


@dataclass
class Box:
    xy: np.ndarray
    yaw: float
    length: float
    width: float
    score: float
    kind: int
    top: float


def unpack_rect(rect):
    (u,v), (w,h), deg = rect
    yaw = np.deg2rad(deg) + (np.pi/2 if h > w else 0.)
    return np.array([u,v]), yaw % np.pi, max(w,h), min(w,h)


def packages(cam, center, z, radius, top=None):
    # Both the basin and its perimeter are searched. Use filled color regions
    # for printed panels and straight-edged outlines for multicolor faces.
    if top is None:
        top = z + .03
    scale = 1050
    img, origin = ortho(cam, center, top, 2*radius+.25, scale)
    cols = labels(img)
    r,g,b = img.astype(np.float32).transpose(2,0,1)
    # The side of the pudding carton is pale blue. Distinguish the gold
    # lettering there from the deep blue printing of the cream cheese.
    gold = (r > g+10) & (g > 1.12*b) & (r > 1.25*b) & (g < 130)
    indigo = (b > 1.45*g) & (g < 88) & (b > 55)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(gray, (5,5), 1.2), 32, 85)
    outlines = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((4,4),np.uint8))
    proposals = []
    for source, mask in enumerate((*cols, outlines)):
        if source < 2:
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9,9),np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5),np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < .00036 * scale**2:
                continue
            rect = cv2.minAreaRect(cnt)
            uv, yaw, length, width = unpack_rect(rect)
            fill = area/max(1,length*width)
            length, width = length/scale, width/scale
            xy = origin + uv/scale
            d = np.linalg.norm(xy-center)
            if not (.031 < length < .151 and .013 < width < .102 and fill > .32 and d < radius+.092):
                continue
            x,y,w,h = cv2.boundingRect(cnt)
            inside = np.zeros((h,w),np.uint8)
            cv2.fillConvexPoly(inside, np.rint(cv2.boxPoints(rect) - [x,y]).astype(np.int32), 1)
            frac = np.array([np.sum(m[y:y+h,x:x+w]*inside) for m in cols])/max(1, inside.sum())
            kind = int(np.argmax(frac))
            if frac[kind] < .035 or (source < 2 and source != kind):
                continue
            size = min(1, length/.070)*min(1,width/.036)*min(1,.060/width)
            confidence = fill * (min(1.,frac[kind]/.25) + .45) * size
            if kind == 1:
                ink, purple = [np.sum(m[y:y+h,x:x+w]*inside)/max(1,inside.sum()) for m in (gold,indigo)]
                if ink>.063 and purple<.032:
                    kind = 0
            if source == 2 and width > .056:
                confidence *= .45
            confidence *= 1. - .3 * min(1.,d/radius)
            proposals.append(Box(xy, yaw, length, width, float(confidence), kind, top))
    return sorted(proposals, key=lambda t:-t.score)


def occupancy(views):
    return np.array([sum(max((b.score for b in boxes if b.kind==k),default=0.)
                         for k in (0,1)) for boxes in views])


def source_index(views, evidence=None):
    scores = occupancy(views)
    if evidence is not None:
        scores += np.asarray(evidence)
    if abs(scores[0]-scores[1]) < 1e-6:
        return None
    return int(np.argmax(scores))


def covered(cam,xy,z,radius):
    # Dark panels on or near the basin resolve ambiguous detections.
    img,_ = ortho(cam,xy,z+.023,3.6*radius,600)
    y,x = np.ogrid[:len(img),:len(img)]
    d = np.hypot(y-len(img)/2,x-len(img)/2)/(600*radius)
    visible = (d<1.75) & (img.max(2)>6)
    weight = np.maximum(0.,1.-.45*d)*visible
    return float(np.sum((img.mean(2)<119)*weight)/max(weight.sum(),1))


def near_box(boxes, kind, hint=None):
    def merit(box):
        return box.score if hint is None else box.score / (1 + (np.linalg.norm(box.xy-hint)/.052)**2)
    return max([b for b in boxes if b.kind==kind], key=merit, default=None)


def color_near(cam, point, kind, half=.055):
    uv, depth = project_points(cam, np.asarray(point).reshape(1,3))
    if depth[0] <= .01:
        return False
    u,v = np.rint(uv[0]).astype(int)
    n = int(half * cam.intrinsics[0,0]/depth[0])
    patch = cam.rgb[max(0,v-n):max(0,v+n), max(0,u-n):max(0,u+n)]
    return bool(patch.size and np.count_nonzero(labels(patch)[kind]) > max(8,.012*n*n))
