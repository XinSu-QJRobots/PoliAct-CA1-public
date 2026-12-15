"""Calibrated square surfaces, with lengths in metres and angles in radians."""
from dataclasses import dataclass
import colorsys
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from poliact.contracts import NeedObservation


def angle_delta(a, b):
    return (a - b + np.pi / 4) % (np.pi / 2) - np.pi / 4


NEUTRAL = {'black': (0., .38), 'gray': (.38, .72), 'white': (.72, 1.)}
CHROMATIC = {'red':(-.06, .045), 'orange':(.045, .138), 'yellow':(.138, .22),
             'green':(.22, .44), 'cyan':(.44, .55), 'blue':(.55, .745),
             'purple':(.745, .94)}


def color_name(rgb, offset=0.):
    h, s, v = colorsys.rgb_to_hsv(*(np.asarray(rgb) / 255.0))
    if s < .24:
        return next(name for name, (_, hi) in NEUTRAL.items() if v <= hi)
    h = (h - offset + .06) % 1. - .06
    return next(name for name, (_, hi) in CHROMATIC.items() if h <= hi)


def hue_offset(samples):
    """Estimate a shared shift from the entire observed palette.

    Each hue family gets at most one vote, independent of the request and
    of how many cubes have that color. Require several independent anchors.
    """
    centers = np.array([0., 30., 60., 120., 180., 240., 280.])/360
    hsv = [colorsys.rgb_to_hsv(*(rgb/255.)) for rgb in samples]
    hues = [h for h, s, v in hsv if s > .35 and v > .2]
    if len(hues) < 3:
        return 0.
    errors = (np.subtract.outer(hues, centers) + .5) % 1 - .5

    def support(bias):
        residual = np.min(np.abs(errors-bias), axis=0)
        return np.maximum(0., 1 - residual/.03).sum()

    candidates = [0., *errors[np.abs(errors) <= .1]]
    shift = min(candidates, key=lambda d: (-support(d), abs(d)))
    if support(shift) >= 2.6 and support(shift) > support(0.) + 1.:
        return float(shift)
    return 0.


def color_cost(rgb, shift, name, bounded=True):
    """Distance to the nearest edge of a plausible neighboring HSV class."""
    if color_name(rgb, shift) == name:
        return 0.
    h, s, v = colorsys.rgb_to_hsv(*(rgb/255.))
    if name in NEUTRAL:
        lo, hi = NEUTRAL[name]
        # Brightness is unreliable in shadow. Keep the full neutral range
        # ranked by distance, so a uniquely neutral surface stays usable.
        cost = max(0., lo-v, v-hi) + max(0., s-.24)/.18
    else:
        lo, hi = CHROMATIC[name]
        delta = abs((h-shift-(lo+hi)/2+.5) % 1 - .5)
        cost = max(0., delta-(hi-lo)/2)/.055 + max(0., .24-s)/.12
    return cost if not bounded or cost <= 1. else np.inf


class View:
    def __init__(self, camera):
        self.camera = camera
        self.origin = camera.camera_to_world[:3, 3]
        self.rays = camera.camera_to_world[:3, :3] @ np.linalg.inv(camera.intrinsics)
        d = camera.depth_m
        y, x = np.ogrid[.5:d.shape[0], .5:d.shape[1]]
        rx, ry, rz = self.rays[2]
        self.z = np.where(np.isfinite(d) & (d > 0), (rx*x + ry*y + rz)*d + self.origin[2], np.nan)

    def points(self, y, x):
        uv = np.column_stack((x + .5, y + .5, np.ones(len(x))))
        return (uv * self.camera.depth_m[y, x, None]) @ self.rays.T + self.origin


def views(frame):
    return [View(c) for c in frame.cameras.values()]


def components(view, mask):
    _, labels, boxes, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for ident, (x, y, w, h, count) in enumerate(boxes[1:], 1):
        if count < 5 or min(w, h) < 2:
            continue
        iy, ix = np.nonzero(labels[y:y+h, x:x+w] == ident)
        iy, ix = iy+y, ix+x
        pts = view.points(iy, ix)
        rect = cv2.minAreaRect(pts[:, :2].astype(np.float32))
        yield rect, pts, iy, ix


def mode_height(z):
    """Millimetre histogram, refined by the median near the peak."""
    if not len(z):
        raise NeedObservation('No usable depth plane')
    mm = np.rint(z * 1000).astype(int)
    lo = mm.min()
    counts = np.bincount(mm - lo)
    peak = lo + np.argmax(np.convolve(counts, [1, 2, 1], 'full')) - 1
    return float(np.median(z[np.abs(z - peak * .001) < .0016]))


def filled_center(points, center, width):
    # The convex hull alone is identical for a solid plate and a rim.
    radial2 = np.sum((points[:, :2] - center)**2, axis=1)
    return np.count_nonzero(radial2 < (.18*width)**2) >= max(1, .04*len(points))


def square_plane(vs, table, ceiling, band, cubes=False, opening=np.inf):
    """Find the elevated depth mode best supported by filled square faces.

    The shoulder is perforated, vertical walls give narrow strips and the
    gripper is above the work volume. Measure width independently of height.
    """
    z = np.concatenate([v.z[(v.z > table + 2*band) & (v.z < ceiling)] for v in vs])
    best = None
    best_score = 0.
    for _ in range(6):
        if len(z) < 5:
            break
        level = mode_height(z)
        z = z[np.abs(z-level) > 2*band]
        widths = []
        score = 0.
        for v in vs:
            higher = v.points(*np.nonzero((v.z > level + 2*band) & (v.z < ceiling)))
            for (center, dims, _), pts, iy, ix in components(v, np.abs(v.z-level) < band):
                if min(dims) < .55*max(dims) or min(dims) <= band:
                    continue
                width = np.mean(dims)
                if width >= opening or not filled_center(pts, center, width):
                    continue
                above = np.sum((higher[:, :2]-center)**2, axis=1) < (.28*width)**2
                if np.count_nonzero(above) > .05*len(pts):
                    continue
                if cubes and not .55 < width/(level-table) < 1.4:
                    continue
                # Surface area per pixel on the horizontal plane, correcting
                # perspective. An annular step fills little of its rectangle.
                c = v.camera
                focal_area = c.intrinsics[0, 0]*c.intrinsics[1, 1]
                area = np.sum(c.depth_m[iy, ix]**3) / (focal_area*max(band, abs(v.origin[2]-level)))
                fill = min(1., area / np.prod(dims))
                score += len(pts) * fill**2 * min(dims)/max(dims)
                if fill > .65:
                    widths.append(width)
        if widths and score > best_score:
            best = level, float(np.median(widths))
            best_score = score
    return best


@dataclass
class Shape:
    table: float
    top: float
    side: float
    band: float
    opening: float
    cube: float = 0.

    @classmethod
    def measure(cls, frame):
        vs = views(frame)
        z = np.concatenate([v.z[np.isfinite(v.z)] for v in vs])
        table = mode_height(z)
        residual = np.abs(z - table)
        mad = np.median(residual[residual < .01])
        band = max(4*mad, .0017)
        opening = float(np.sum(frame.fingers_m))
        boss = square_plane(vs, table, frame.tcp[2], band, opening=opening)
        if boss is None:
            raise NeedObservation('No square grasp surface')
        return cls(table, *boss, band, opening)


@dataclass
class Patch:
    xy: np.ndarray
    z: float
    yaw: float
    quality: float
    rgb: object = None


def patches(view, level, side, tolerance, cubes=False):
    band = np.abs(view.z - level) < tolerance
    if cubes:
        # Include exposed sides when the hand masks part of the top.
        band |= (view.z > level - .75*side) & (view.z <= level)
    result = []
    for (center, dims, angle), pts, iy, ix in components(view, band):
        if min(dims) < .14*side or max(dims) > 1.53*side:
            continue
        area = cv2.contourArea(cv2.convexHull(pts[:, :2].astype(np.float32)))
        if area < .055*side**2:
            continue
        shape_error = np.linalg.norm(np.asarray(dims)/side - 1.)
        quality = min(1., area/side**2) / (1 + shape_error)
        if not cubes and not filled_center(pts, center, np.mean(dims)):
            # Retain fragments for tracking only. Never pinch a ring.
            quality = min(quality, .35)
        rgb = None
        if cubes:
            # Reject walls continuing upwards through the cube plane.
            near = view.z[max(iy.min()-2, 0):iy.max()+3, max(ix.min()-2, 0):ix.max()+3] - level
            if np.count_nonzero((near > tolerance) & (near < .5*side)) > .22*len(pts):
                continue
            top = pts[:, 2] > level - tolerance
            if top.sum() < 3:
                continue
            footprint = cv2.convexHull(pts[top, :2].astype(np.float32))
            if cv2.contourArea(footprint) < .04*side**2:
                continue
            pixels = view.camera.rgb[iy, ix]
            rgb = np.median(pixels[top] if top.sum() >= 5 else pixels, axis=0)
        result.append(Patch(np.array(center), float(np.median(pts[:, 2])),
                            angle_delta(np.deg2rad(angle), 0), quality, rgb))
    return result


def pair_near(existing, incoming, radius):
    """One-to-one within a spatial gate, including unmatched alternatives."""
    if not existing or not incoming:
        return {}
    cost = cdist([a.xy for a in existing], [b.xy for b in incoming])
    n = len(existing)
    ii, jj = linear_sum_assignment(np.hstack((cost, np.full((n, n), radius))))
    return {j:i for i, j in zip(ii, jj) if j < len(incoming) and cost[i,j] < radius}


def detect(frame, shape, cubes=False, vs=None):
    if vs is None:
        vs = views(frame)
    if cubes and not shape.cube:
        measured = square_plane(vs, shape.table, shape.top - 2*shape.band, shape.band, True)
        if measured is None:
            return []
        # A cube has the same height and width. Use the measured top level
        # even when most visible rectangles have a clipped side.
        shape.cube = measured[0] - shape.table
    side = shape.cube if cubes else shape.side
    level = shape.table + side if cubes else shape.top
    kept = []
    if cubes:
        for view in vs:
            incoming = patches(view, level, side, shape.band, True)
            pairs = pair_near(kept, incoming, side)
            for j, p in enumerate(incoming):
                if j not in pairs:
                    kept.append(p)
                    continue
                q = kept[pairs[j]]
                best = p if p.quality > q.quality else q
                best.rgb = (q.quality*q.rgb + p.quality*p.rgb)/(q.quality+p.quality)
                kept[pairs[j]] = best
        return kept
    # Suppress duplicate views and split fragments of a single hood.
    candidates = [p for v in vs for p in patches(v, level, side, shape.band)]
    for p in sorted(candidates, key=lambda p: -p.quality):
        if all(np.linalg.norm(p.xy-q.xy) > .96*side for q in kept):
            kept.append(p)
    return kept
