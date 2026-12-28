"""Calibrated RGB surveying, horizontal rectification and instance proposals."""
from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np
from poliact.perception.rgb_geometry import (
    intersect_horizontal_plane, pixel_rays, project_points, triangulate_views_robust,
)


@dataclass
class Target:
    xy: np.ndarray
    score: float
    yaw: float = 0.
    short: float = 0.
    long: float = 0.
    height: float = 0.


def gaze(camera, z):
    h, w = camera.rgb.shape[:2]
    p = intersect_horizontal_plane(camera, w/2, h/2, z)
    return None if p is None else p[:2]


def support_height(cameras, approximate):
    """Triangulate matched tabletop texture across a wrist baseline.

    Count separate surface patches instead of keypoints, so a label with
    fine print cannot outvote an extended textured support.
    """
    sift = cv2.SIFT_create(nfeatures=1100, contrastThreshold=.006)
    feats = [sift.detectAndCompute(cv2.cvtColor(c.rgb, cv2.COLOR_RGB2GRAY), None)
             for c in cameras]
    matcher = cv2.BFMatcher()
    hits = []
    for i, j in combinations(range(len(cameras)), 2):
        ki, a = feats[i]
        kj, b = feats[j]
        if a is None or b is None or len(b) < 2:
            continue
        matches = [m for m, n in matcher.knnMatch(a, b, k=2) if m.distance < .73*n.distance]
        if len(matches) < 3:
            continue
        o, r = pixel_rays(cameras[i], [ki[m.queryIdx].pt for m in matches])
        p, s = pixel_rays(cameras[j], [kj[m.trainIdx].pt for m in matches])
        if np.linalg.norm(o-p) < .055:
            continue
        cos = np.sum(r*s, axis=1)
        t = ((r@(p-o)) - cos*(s@(p-o)))/np.maximum(1-cos*cos, 1e-9)
        xyz = o + r*t[:, None]
        d = np.linalg.norm(np.cross(xyz-p, s), axis=1)
        good = (t > 0) & (cos < .995) & (d < .003) & (abs(xyz[:, 2]-approximate) < .17)
        hits.extend(xyz[good])
    if len(hits) < 4:
        return None
    hits = np.array(hits)
    z = hits[:, 2]
    def votes(h):
        patches = np.round(hits[abs(z-h) < .006, :2]/.035)
        return len(np.unique(patches, axis=0))
    levels = np.unique(np.round(z, 3))
    plane = max(levels, key=votes)
    cluster = hits[abs(z-plane) < .006]
    if votes(plane) < 4 or np.max(np.ptp(cluster[:, :2], axis=0)) < .13:
        return None
    return float(np.median(cluster[:, 2]))


def overhead(camera, center, z, radius, scale):
    """Local top-down image. Pixel columns follow world x and rows follow y."""
    n = int(np.ceil(radius/scale))
    corners = np.float32([[-1,-1], [1,-1], [1,1], [-1,1]])
    world = np.column_stack((center + corners*n*scale, np.full(4, z)))
    uv, _ = project_points(camera, world)
    H = cv2.getPerspectiveTransform((corners+1)*n, uv.astype(np.float32))
    return cv2.warpPerspective(camera.rgb, H, (2*n+1, 2*n+1),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


# Nominal visible surface offsets from a support, in metres. The fine pass
# measures the effective height again using parallax between wrist views.
SURFACE = {'pan': .026, 'box': .022, 'sauce': .073, 'rack': .134}


def appearance(rgb, kind, bright=140):
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    if kind == 'pan':
        return (v > 3) & (v < 95) & (s < 118)
    if kind == 'rack':
        return (s < 28) & (v > bright)
    if kind == 'sauce':
        # The circular steel lid is visible even directly overhead.
        return (h > 93) & (h < 133) & (s > 17) & (v > 28)
    return ((h < 26) | (h > 171)) & (s > 62) & (v > 16) & (v < 145)


def lift_evidence(cameras, tcp, kind):
    # Look for the exposed label in a physical region about the closed
    # fingers. From the side the lid itself can be entirely behind a finger.
    for name, camera in cameras.items():
        uv, depth = project_points(camera, [tcp[:3]])
        if depth[0] <= 0:
            continue
        u, v = np.rint(uv[0]).astype(int)
        k = camera.intrinsics[0, 0]/depth[0]
        r = int(.054*k)
        im = camera.rgb[max(0,v-r):v+r+1, max(0,u-r):u+r+1]
        if not im.size:
            continue
        mask = appearance(im, kind)
        if kind == 'sauce':
            h, s, val = cv2.split(cv2.cvtColor(im, cv2.COLOR_RGB2HSV))
            mask |= (s > 103) & (val > 18) & ((h < 12) | (h > 172) | ((h > 35) & (h < 85)))
        if np.count_nonzero(mask) > max(8, .00013*k*k):
            return True
    return False


def candidates(rgb, center, scale, kind, bright=140):
    mask = appearance(rgb, kind, bright)
    size = max(1, round((.009 if kind == 'rack' else .004)/scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*size+1,)*2)
    cm = cv2.morphologyEx(mask.astype('uint8'), cv2.MORPH_CLOSE, kernel)
    contours = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    middle = (np.array(mask.shape[::-1])-1)/2
    out = []
    for contour in contours:
        area = cv2.contourArea(contour)*scale**2
        if area < .00019:
            continue
        (x,y), (w,l), angle = cv2.minAreaRect(contour)
        yaw = np.deg2rad(angle + (90 if l > w else 0))
        small, large = sorted([w*scale, l*scale])
        if kind == 'pan':
            if small < .102 or large > .52:
                continue
            tile = np.zeros_like(cm)
            cv2.drawContours(tile, [contour], -1, 1, -1)
            tile[[0,-1],:] = tile[:,[0,-1]] = 0
            dt = cv2.distanceTransform(tile, cv2.DIST_L2, 5)
            radius = dt.max()*scale
            if not .048 < radius < .156:
                continue
            yy, xx = np.where(dt > .95*dt.max())
            x,y = xx.mean(), yy.mean()
            score = np.exp(-abs(radius-.094)/.052)
            small = large = 2*radius
        elif kind == 'rack':
            if not (.072 < small < .24 and .142 < large < .39):
                continue
            score = np.exp(-abs(large-.237)/.049-abs(small-.203)/.052)
        else:
            if not (.012 < small < .093 and .024 < large < .132):
                continue
            coverage = min(1., area/max(1e-6, small*large))
            if kind == 'box':
                score = np.exp(-abs(large-.080)/.025-abs(small-.046)/.018)
                score *= .15+.85*coverage**2
            else:
                score = np.exp(-abs(large-.068)/.019-abs(small-.063)/.024)
                silhouette = np.zeros_like(cm)
                cv2.drawContours(silhouette, [contour], -1, 1, -1)
                silhouette[[0,-1],:] = silhouette[:,[0,-1]] = 0
                dt = cv2.distanceTransform(silhouette, cv2.DIST_L2, 5)
                if dt.max() <= 0:
                    continue
                # Inscribed disc rejects the small protrusion of the pull tab.
                yy,xx = np.where(dt >= .90*dt.max())
                x,y = xx.mean(),yy.mean()
        xy = center + (np.array([x,y])-middle)*scale
        out.append(Target(xy, float(score), yaw, small, large, SURFACE[kind]))
    return sorted(out, key=lambda t: -t.score)


def propose(cam, kind, center, floor, radius=.46):
    scale = .001 if radius < .25 else .002
    patch = overhead(cam, center, floor+SURFACE[kind], radius, scale)
    found = candidates(patch, center, scale, kind)
    if kind == 'rack':
        # Bracket the white rim against the slightly darker exterior even
        # when exposure shifts. Select the metric opening, not the sidewall.
        for threshold in (112, 168, 126, 154, 182):
            if found and found[0].score > .57:
                break
            found.extend(candidates(patch, center, scale, kind, threshold))
            found.sort(key=lambda c: -c.score)
    return found


def consensus(groups, hint=None):
    """Score by appearance and independent view support. One vote per camera."""
    pool = [c for group in groups for c in group]
    if not pool:
        return None
    def cost(c):
        return np.linalg.norm(c.xy-hint) if hint is not None else 0.
    def score(c):
        votes = sum(max((p.score*np.exp(-np.linalg.norm(p.xy-c.xy)/.048) for p in g),
                        default=0.) for g in groups)
        return (c.score+votes)*np.exp(-cost(c)/.068)
    return max(pool, key=score)


def lid_support(cameras, center, approximate):
    """When wood grain is lost, intersect rays to the round lid instead."""
    views, pixels = [], []
    for camera in cameras:
        lids = propose(camera, 'sauce', center, approximate, .55)
        if not lids or lids[0].score < .22:
            continue
        lid = lids[0]
        uv, depth = project_points(camera, [np.r_[lid.xy, approximate+lid.height]])
        if depth[0] > 0:
            views.append(camera)
            pixels.append(uv[0])
    if len(views) >= 2:
        try:
            p, err, _, _ = triangulate_views_robust(views, pixels, max_reproj_px=6.)
            base = float(p[2] - SURFACE['sauce'])
            if err < .005 and abs(base-approximate) < .15:
                return base
        except (ValueError, np.linalg.LinAlgError):
            pass
    return None


def refine(views, kind, original, floor):
    groups = [propose(cam, kind, original.xy, floor, .19) for cam in views]
    match = consensus(groups, original.xy)
    if match is None or np.linalg.norm(match.xy-original.xy) > .10:
        return original
    cams, uvs = [], []
    for cam, group in zip(views, groups):
        if not group:
            continue
        c = min(group, key=lambda q: np.linalg.norm(q.xy-match.xy))
        if np.linalg.norm(c.xy-match.xy) < .05:
            uv, depth = project_points(cam, [np.r_[c.xy, floor+c.height]])
            if depth[0] > 0:
                cams.append(cam)
                uvs.append(uv[0])
    if len(cams) >= 2:
        try:
            pos, err, _, _ = triangulate_views_robust(cams, uvs, max_reproj_px=11.)
            if (err < .008 and .012 < pos[2]-floor < .15 and
                    np.linalg.norm(pos[:2]-match.xy) < .034):
                match.xy = pos[:2]
                match.height = pos[2]-floor
        except (ValueError, np.linalg.LinAlgError):
            pass
    return match
