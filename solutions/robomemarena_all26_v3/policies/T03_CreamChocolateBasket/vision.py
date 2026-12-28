"""Calibrated table survey, semantic carton and basket detection, multi-view fusion."""
from dataclasses import dataclass, replace
import cv2
import numpy as np
from poliact.perception.rgb_geometry import (
    project_points, pixel_rays, intersect_horizontal_plane, triangulate_rays,
)

# Approximate thicknesses of lying packages and height of the fabric cuff above the base.
HEIGHT = {'cream': .032, 'chocolate': .039, 'basket': .155}


def unit(a):
    return np.array([np.cos(a), np.sin(a)])


def axial(a):
    return (a + np.pi / 2) % np.pi - np.pi / 2


def center_ray(cam, z, fraction=.5):
    h, w = cam.rgb.shape[:2]
    p = intersect_horizontal_plane(cam, w / 2, h * fraction, z)
    return None if p is None else np.asarray(p[:2])


def stereo(a, b, ceiling):
    """Sparse RGB parallax. Reject moving gripper features and inconsistent matches."""
    g, h = [cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY) for c in (a, b)]
    if g.shape != h.shape:
        return np.empty((0, 3))
    sift = cv2.SIFT_create(nfeatures=1300, contrastThreshold=.015)
    k, d = sift.detectAndCompute(g, None)
    m, e = sift.detectAndCompute(h, None)
    if d is None or e is None or len(e) < 2:
        return np.empty((0, 3))
    pairs = [(k[i.queryIdx].pt, m[i.trainIdx].pt)
             for i, j in cv2.BFMatcher().knnMatch(d, e, k=2) if i.distance < .74 * j.distance]
    if len(pairs) < 3:
        return np.empty((0, 3))
    u, v = np.array(pairs).transpose(1, 0, 2)
    p, x = pixel_rays(a, u)
    q, y = pixel_rays(b, v)
    if np.linalg.norm(p - q) < .025:
        return np.empty((0, 3))
    out = []
    for i, j in zip(x, y):
        if abs(i @ j) > .999:
            continue
        r, err = triangulate_rays([p, q], [i, j])
        if err < .0035 and ceiling - .55 < r[2] < ceiling - .055 and (r - p) @ i > 0 and (r - q) @ j > 0:
            out.append(r)
    return np.asarray(out).reshape(-1, 3)


def support(points):
    """Find a populated, spatially distributed, low horizontal surface."""
    if len(points) < 4:
        return None
    z = points[:, 2]
    best = -1
    answer = None
    for level in np.arange(z.min(), z.max() + .003, .003):
        sel = np.abs(z - level) < .007
        if sel.sum() < 4:
            continue
        occupancy = len(np.unique(np.round(points[sel, :2] / .035), axis=0))
        score = (occupancy + .3 * np.sqrt(sel.sum())) * np.exp(-5 * (level - z.min()))
        if score > best:
            answer, best = float(np.median(z[sel])), score
    return answer


@dataclass
class Target:
    kind: str
    xy: np.ndarray
    angle: float
    length: float
    width: float
    height: float
    score: float
    uv: tuple = ()
    cam: object = None

    def distance(self, other):
        return float(np.linalg.norm(self.xy - other.xy))


def rectified(cam, xy, z, radius, scale):
    n = int(round(2 * radius / scale))
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    world = np.c_[xy + corners * radius, np.full(4, z)]
    uv, d = project_points(cam, world)
    if min(d) <= 0:
        return None, None
    transform = cv2.getPerspectiveTransform(np.float32(uv), np.float32((corners + 1) * n / 2))
    rgb = cv2.warpPerspective(cam.rgb, transform, (n, n))
    valid = cv2.warpPerspective(np.ones(cam.rgb.shape[:2], np.uint8), transform, (n, n))
    return rgb, cv2.erode(valid, np.ones((5, 5), np.uint8))


def label_mask(rgb, kind, overhead=False):
    r, g, b = cv2.split(rgb.astype(np.float32))
    if kind == 'cream':
        return (b > r * 1.115) & (b > g * 1.035) & (b > 48)
    if kind == 'chocolate':
        return (r > 1.23 * g) & (r > 1.24 * b) & (r > 17) & (g < 145)
    peak = np.maximum.reduce((r, g, b))
    # Normalize to highlights so the liner stays connected under exposure shifts.
    # At a steep view the shaded inner walls are visible. At oblique views keep
    # only the bright cuff to avoid merging it with the basket's outer weave.
    white = np.percentile(peak[::2, ::2], 99.7)
    threshold = (.31 if overhead else .56) * white
    return (np.minimum.reduce((r, g, b)) >= .895 * peak) & (peak > threshold)


def rectangles(rgb, valid, scale, kind, overhead):
    """The carton labels have distinct chromaticities. The fabric liner is achromatic."""
    basket = kind == 'basket'
    mask = label_mask(rgb, kind, overhead) & (valid > 0)
    def disk(mm):
        size = 2 * int(round(.0005 * mm / scale)) + 1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    binary = mask.astype(np.uint8)
    if basket:
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, disk(8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, disk(7 if basket else 8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, disk(6 if basket else 4))
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = abs(cv2.contourArea(c)) * scale**2
        if area < (.005 if basket else .00032):
            continue
        box = cv2.minAreaRect(c)
        (x, y), (l, w), a = box
        if w > l:
            l, w, a = w, l, a + 90
        l, w = l * scale, w * scale
        if basket:
            if not (.111 < l < .229 and .097 < w < .215 and l < 1.68 * w):
                continue
            size = (.175, .16)
        else:
            if not (.035 < l < .134 and .015 < w < .077 and l < 4.4 * w):
                continue
            size = (.081, .04 if kind == 'cream' else .049)
        fill = area / (l * w)
        if fill < (.25 if basket else .32):
            continue
        region = np.zeros_like(valid)
        cv2.fillConvexPoly(region, np.rint(cv2.boxPoints(box)).astype(np.int32), 1)
        region = region.astype(bool)
        if not region.any():
            continue
        coverage = mask[region].mean()
        if coverage < (.15 if basket else .12):
            continue
        shape = np.exp(-abs(np.log(l / size[0])) - abs(np.log(w / size[1])))
        texture = min(1., float(rgb[region].std()) / 43)
        conf = 2.1 * shape + fill + coverage + (.95 if basket else .35) * texture
        yield x, y, axial(np.deg2rad(a)), l, w, conf


def suppress(proposals, r, limit=10):
    kept = []
    for p in sorted(proposals, key=lambda obj: -obj.score):
        if all(p.distance(t) > r for t in kept):
            kept.append(p)
        if len(kept) == limit:
            break
    return kept


def detect(cam, center, table, kinds=('basket', 'cream', 'chocolate'), radius=.426, heights=None):
    scale = .0015 if radius > .26 else .0008
    found = []
    for kind in kinds:
        height = (heights or {}).get(kind, HEIGHT[kind])
        rgb, valid = rectified(cam, center, table + height, radius, scale)
        if rgb is None:
            continue
        local = []
        overhead = -cam.camera_to_world[2, 2] > .90
        for x, y, a, l, w, score in rectangles(rgb, valid, scale, kind, overhead):
            xy = center + (np.array([x, y]) - len(rgb) / 2) * scale
            uv, _ = project_points(cam, np.array([[*xy, table + height]]))
            local.append(Target(kind, xy, a, l, w, height, score, tuple(uv[0]), cam))
        found.extend(suppress(local, .09 if kind == 'basket' else .039))
    return found


def locate(track):
    if len(track) < 2:
        return None
    rays = [pixel_rays(t.cam, np.array([t.uv])) for t in track]
    dirs = np.array([d[0] for _, d in rays])
    if np.min(dirs @ dirs.T) > .982:
        return None
    xyz, err = triangulate_rays(np.array([p for p, _ in rays]), dirs)
    return xyz if err < .014 else None


def carton_plane(cams, center, guess, points):
    """Infer support from label parallax, then refine with actual matched texture points."""
    estimates = []
    views = [detect(c, center, guess, ('cream', 'chocolate')) for c in cams]
    for kind in ('cream', 'chocolate'):
        track = []
        for v in views:
            group = [a for a in v if a.kind == kind and (not track or a.distance(track[0]) < .077)]
            if group:
                track.append(group[0])
        xyz = locate(track)
        if xyz is None or abs(xyz[2] - guess - HEIGHT[kind]) > .105:
            continue
        top = xyz[2]
        if len(points):
            near = points[(np.linalg.norm(points[:, :2] - xyz[:2], axis=1) < .05) &
                          (np.abs(points[:, 2] - top) < .021)]
            if len(near) >= 4:
                top = np.median(near[:, 2])
        estimates.append(top - HEIGHT[kind])
    if estimates:
        return float(np.median(estimates))
    return support(points)


def fuse(views, kind, table):
    """Fuse image hypotheses in metric coordinates. Each view gets one vote per site."""
    is_bin = kind == 'basket'
    r = .055 if is_bin else .043
    pool = [[t for t in v if t.kind == kind] for v in views]
    fused = []
    for items in pool:
        for a in items:
            matches = []
            for v in pool:
                options = [t for t in v if t.distance(a) < r]
                if options:
                    matches.append(max(options, key=lambda t: t.score - t.distance(a) / r))
            best = max(matches, key=lambda t: t.score)
            score = .54 * best.score + .46 * np.mean([t.score for t in matches]) + .34 * min(3, len(matches) - 1)
            pos = np.median([t.xy for t in matches], axis=0)
            height = best.height
            xyz = locate(matches)
            if xyz is not None and abs(xyz[2] - table - height) < (.027 if is_bin else .016):
                pos = .6 * pos + .4 * xyz[:2]
                height = .7 * height + .3 * (xyz[2] - table)
            fused.append(replace(best, xy=pos, height=height, score=score))
    return suppress(fused, .11 if is_bin else .049, 6)


def interior(obj, basket, margin=0.):
    d = obj.xy - basket.xy
    return (abs(d @ unit(basket.angle)) < .5 * basket.length + margin and
            abs(d @ unit(basket.angle + np.pi / 2)) < .5 * basket.width + margin)


def select(views, table, reserved=None):
    bins = fuse(views, 'basket', table)[:2]
    if reserved is not None:
        close = [b for b in bins if b.distance(reserved) < .055]
        bins = [close[0] if close else reserved] + [b for b in bins if b.distance(reserved) > .09][:1]
    def options(kind):
        candidates = fuse(views, kind, table)
        outside = [t for t in candidates if not any(interior(t, b, .006) for b in bins)]
        return outside or [t for t in candidates if reserved is None or not interior(t, reserved)]
    cream, choc = options('cream'), options('chocolate')
    # Adjacent packages can have offset, partially visible labels. Proximity
    # lowers pair confidence but cannot eliminate either class's last proposal.
    if cream and choc and reserved is None:
        def joint(pair):
            a, b = pair
            overlap = max(0., 1. - a.distance(b) / .055)
            return a.score + b.score - 1.4 * overlap
        first, second = max(((a, b) for a in cream for b in choc), key=joint)
        return bins, first, second
    return bins, next(iter(cream), None), next(iter(choc), None)
