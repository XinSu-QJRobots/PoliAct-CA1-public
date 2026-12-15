"""Calibrated tabletop geometry and close-range cube measurements (metres)."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree
from poliact.perception.geometry import backproject


COLOR_SAT = 110  # Shared boundary between neutral fixtures and painted cubes.


@dataclass
class Cube:
    color: str
    xy: np.ndarray
    yaw: float
    side: float
    top: float
    quality: float


@dataclass
class Layout:
    table: float
    surface: float
    rim: np.ndarray
    span: float
    button: np.ndarray
    button_size: float
    rim_yaw: float
    opening: np.ndarray
    belt: object = None


def axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def square_angle(angle):
    return (angle + np.pi / 4) % (np.pi / 2) - np.pi / 4


def cloud(cam, mask=None):
    xyz, uv = backproject(cam, mask)
    # Depth samples represent pixel centres. Correct the half-pixel ray offset.
    delta = cam.camera_to_world[:3, :2] @ (.5 / np.diag(cam.intrinsics)[:2])
    xyz = xyz + cam.depth_m[uv[:, 1], uv[:, 0], None] * delta
    return xyz, uv


def plane_height(z):
    bins, counts = np.unique(np.rint(z * 250).astype(int), return_counts=True)
    mode = bins[counts.argmax()] / 250
    return float(np.median(z[np.abs(z - mode) < .003]))


def components(mask, minimum):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for i in range(1, n):
        if stats[i, 4] >= minimum:
            x, y, w, h = stats[i, :4]
            v, u = np.where(labels[y:y+h, x:x+w] == i)
            yield v + y, u + x


def rectangle(xy):
    center, widths, angle = cv2.minAreaRect(np.asarray(xy, np.float32))
    return np.array(center), np.array(widths), square_angle(np.radians(angle))


def inner_edges(points, span):
    """Distance to the inner lip on both sides of each rim axis."""
    # First estimate a square contained in the opening, independent of the
    # frame thickness. Probe inside it to avoid sampling the adjacent lips.
    inner = np.percentile(np.max(np.abs(points), axis=1), 2)
    half_band = .8 * min(inner, .5 * span)
    margins = []
    for dim in (0, 1):
        band = points[np.abs(points[:, 1 - dim]) < half_band, dim]
        sides = [sign * band[sign * band > 0] for sign in (1, -1)]
        if min(map(len, sides)) < 2:
            return None
        margins.append(min(np.percentile(side, 3) for side in sides))
    return np.array(margins)


def fixture_candidates(obs, view):
    """Find the fixed rim and switch before the arm crosses the work area."""
    cam = obs.cameras[view]
    xyz, uv = cloud(cam)
    if len(xyz) < 40:
        return None
    table = plane_height(xyz[:, 2])
    heights = np.full(cam.depth_m.shape, np.nan)
    heights[uv[:, 1], uv[:, 0]] = xyz[:, 2] - table
    surface, belt = table, None
    raised = xyz[(xyz[:, 2] > table + .006) & (xyz[:, 2] < table + .03)]
    if len(raised) > .04 * len(xyz):
        level = plane_height(raised[:, 2])
        strip = raised[np.abs(raised[:, 2] - level) < .0025, :2]
        if len(strip) > .04 * len(xyz):
            axis = np.linalg.eigh(np.cov(strip.T))[1][:, -1]
            bounds = np.percentile(strip @ axis, [.25, 99.75])
            if np.ptp(bounds) > .25:
                surface, belt = level, (axis, bounds)

    hsv = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV)
    fixtures = (heights > .021) & (heights < .085) & (hsv[:, :, 1] < COLOR_SAT)
    bins, switches = [], []
    for v, u in components(fixtures, 20):
        z = heights[v, u]
        top = np.percentile(z, 88)
        face = np.abs(z - top) < .003
        if face.sum() < 14:
            continue
        mask = np.zeros_like(fixtures)
        mask[v[face], u[face]] = True
        pts, _ = cloud(cam, mask)
        center, size, yaw = rectangle(pts[:, :2])
        pose = np.r_[center, np.median(pts[:, 2])]
        if size.min() > .067 and size.max() < .23:
            # Measure the lip in the frame of the rim. A recess supplies
            # geometric evidence independent of its apparent brightness.
            flat = abs(pts[:, 2] - pose[2]) < .0018
            basis = axes(yaw)
            edges = inner_edges((pts[flat, :2] - center) @ basis, size.min())
            if edges is None or edges.min() < .015:
                continue
            inside = np.all(abs((xyz[:, :2] - center) @ basis) < edges, axis=1)
            inside &= (xyz[:, 2] < pose[2] - .006) & (xyz[:, 2] > table - .01)
            if inside.sum() >= 5:
                bins.append((inside.sum(), pose, float(size.min()), yaw, edges))
        elif .016 < size.min() and size.max() < .066 and face.mean() > .3:
            gray = np.median(hsv[v[face], u[face], 1])
            score = len(pts) * size.min() / size.max() * (1 - gray / 255)
            switches.append((score, pose, float(size.min())))
    return (table, surface, belt), bins, switches


def layout(obs, memory=None):
    """Accumulate independent fixed landmarks across views and reset frames."""
    if memory is None:
        memory = {}
    bins = memory.setdefault('rims', [])
    switches = memory.setdefault('switches', [])
    support = memory.get('support')
    for view in ('front', 'wrist'):
        if view not in obs.cameras:
            continue
        sample = fixture_candidates(obs, view)
        if sample is None:
            continue
        plane, rims, buttons = sample
        if support is None or (support[2] is None and plane[2] is not None):
            support = plane
            memory['support'] = support
        bins.extend(rims)
        switches.extend(buttons)
        if bins and switches:
            table, surface, belt = support
            _, rim, span, yaw, edges = max(bins, key=lambda x: x[0])
            _, button, button_size = max(switches, key=lambda x: x[0])
            return Layout(table, surface, rim, span, button, button_size, yaw, edges, belt)
    return None


# Contiguous half-degree hue bins, split at the red wrap-around.
HUES = {'red': (170, 10), 'orange': (10, 26), 'yellow': (26, 43),
        'green': (43, 76), 'cyan': (76, 105), 'blue': (105, 130),
        'purple': (130, 145), 'magenta': (145, 170)}


def color_mask(hsv, color):
    lo, hi = HUES[color]
    h, s, v = cv2.split(hsv)
    hue = (h >= lo) & (h < hi) if lo < hi else (h >= lo) | (h < hi)
    return hue & (s >= COLOR_SAT) & (v > 25)


def top_patches(mask, heights):
    """Split colored components by their local horizontal surfaces."""
    for rows, cols in components(mask, 8):
        z = heights[rows, cols]
        while len(z) >= 8:
            level = plane_height(z)
            at_level = np.abs(z - level) < .003
            if at_level.sum() >= 8:
                y, x = rows[at_level], cols[at_level]
                v0, u0 = y.min(), x.min()
                patch = np.zeros((np.ptp(y) + 1, np.ptp(x) + 1), bool)
                patch[y - v0, x - u0] = True
                for v, u in components(patch, 8):
                    yield v + v0, u + u0
            keep = ~at_level
            rows, cols, z = rows[keep], cols[keep], z[keep]


def cubes(obs, surface, view='front', colors=None):
    """Fit oriented squares on colored top faces. Reject slivers and merged tops."""
    cam = obs.cameras[view]
    hsv = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV)
    xyz, uv = cloud(cam, (hsv[:, :, 1] >= COLOR_SAT) & (hsv[:, :, 2] > 25))
    heights = np.zeros_like(cam.depth_m)
    heights[uv[:, 1], uv[:, 0]] = xyz[:, 2] - surface
    valid = (heights > .018) & (heights < .076)
    out = []
    for color in colors or HUES:
        for v, u in top_patches(valid & color_mask(hsv, color), heights):
            mask = np.zeros_like(valid)
            mask[v, u] = True
            pts, _ = cloud(cam, mask)
            xy, widths, angle = rectangle(pts[:, :2])
            depth_side = np.median(pts[:, 2]) - surface
            ratio = widths / depth_side
            if ratio.min() < .66 or ratio.max() > 1.25:
                continue
            hull = cv2.convexHull(pts[:, :2].astype(np.float32))
            coverage = cv2.contourArea(hull) / np.prod(widths)
            if coverage < .68:
                continue
            quality = coverage * min(1., ratio.min())
            out.append(Cube(color, xy, angle, depth_side, surface + depth_side, quality))
    return out


def fixture_visible(obs, pose, radius, *, button=False):
    """Reconfirm a static horizontal fixture from either calibrated view."""
    for view in ('wrist', 'front'):
        cam = obs.cameras[view]
        hsv = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV)
        pts, _ = cloud(cam, hsv[:, :, 1] < COLOR_SAT)
        d = pts - pose
        patch = d[(np.linalg.norm(d[:, :2], axis=1) < radius) & (abs(d[:, 2]) < .004)]
        if button and np.sum(np.linalg.norm(patch[:, :2], axis=1) < radius * .27) >= 5:
            return True
        if len(patch) >= 12:
            center, widths, _ = rectangle(patch[:, :2])
            if np.linalg.norm(center) < .32 * radius and widths.min() > .8 * radius:
                return True
    return False


def opening_clear(obs, scene, color):
    """Check for a visible cavity and rule out a matching cube lodged at the rim."""
    visible = False
    for cam in obs.cameras.values():
        pts, uv = cloud(cam)
        d = pts - scene.rim
        local = abs(d[:, :2] @ axes(scene.rim_yaw))
        inside = np.all(local < scene.opening, axis=1)
        # A cube resting wholly below the lip is already contained.
        recessed = inside & (d[:, 2] < -.0025) & (pts[:, 2] > scene.table - .01)
        visible |= recessed.sum() >= 12
        hsv = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV)
        colored = color_mask(hsv, color)[uv[:, 1], uv[:, 0]]
        blocked = (local.max(axis=1) < .52 * scene.span) & (d[:, 2] >= -.0025) & colored
        if blocked.sum() > 8:
            return False
    return bool(visible)


def contents(obs, scene, cube):
    """Observed matching material below the inner lip in world coordinates."""
    patches = []
    for cam in obs.cameras.values():
        hsv = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV)
        pts, _ = cloud(cam, color_mask(hsv, cube.color))
        local = abs((pts[:, :2] - scene.rim[:2]) @ axes(scene.rim_yaw))
        inside = np.all(local < scene.opening, axis=1)
        lower = (pts[:, 2] < scene.rim[2] - .0025) & (pts[:, 2] > scene.table - .01)
        patches.append(pts[inside & lower])
    return np.vstack(patches)


def new_contents(obs, scene, cube, before):
    # Compare occupied area in the same metric grid before and after.
    # Contact can split the added area into disconnected strips or stack
    # a face above an existing one. Count each cell once across both views.
    pitch = cube.side / 6
    def heights(points):
        xy = (points[:, :2] - scene.rim[:2]) @ axes(scene.rim_yaw)
        cells = np.floor(xy / pitch).astype(int)
        surface = {}
        for cell, z in zip(map(tuple, cells), points[:, 2]):
            surface[cell] = max(z, surface.get(cell, -np.inf))
        return surface
    old = heights(before)
    new = heights(contents(obs, scene, cube))
    higher = sum(new[k] - old[k] > .5 * cube.side for k in new.keys() & old.keys())
    gain = (len(new) - len(old) + higher) * pitch**2
    return gain >= .45 * cube.side**2


def falling_center(obs, scene, cube):
    """Observe the released face below the jaws, still over the opening."""
    for view in ('wrist', 'front'):
        pose = falling_view(obs.cameras[view], obs.tcp, scene, cube)
        if pose is not None:
            return pose
    return None


def falling_view(cam, tcp, scene, cube):
    hsv = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV)
    pts, _ = cloud(cam, color_mask(hsv, cube.color))
    above = pts[(np.linalg.norm(pts[:, :2] - scene.rim[:2], axis=1) < .65 * scene.span)
                & (pts[:, 2] > scene.rim[2])]
    if len(above) < 30:
        return None
    top = np.percentile(above[:, 2], 95)
    if top > tcp[2] + .1 * cube.side:
        return None
    # During free fall the top may tilt. Both side and top pixels constrain
    # the footprint. The local volume excludes the rim and table below it.
    xy, widths, angle = rectangle(above[:, :2])
    if widths.min() < .62 * cube.side or widths.max() > 1.5 * cube.side:
        return None
    return xy, angle


def exterior(obs, scene, cube, *, baseline=False):
    """Matching foreground near the bin but beyond its outside walls."""
    clouds = []
    for cam in obs.cameras.values():
        hsv = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV)
        pts, _ = cloud(cam, color_mask(hsv, cube.color))
        d = (pts[:, :2] - scene.rim[:2]) @ axes(scene.rim_yaw)
        radius = np.max(abs(d), axis=1)
        # A departing cube must cross the walls. Allow for one full tick
        # at the free-fall impact speed between camera samples.
        impact = np.sqrt(2 * 9.81 * max(0., obs.tcp[2] - scene.table))
        outer = .5 * (scene.span + cube.side) + obs.control_dt * impact
        near = radius > .5 * scene.span
        if not baseline:
            near &= radius < outer
        clouds.append(pts[near & (pts[:, 2] > scene.table + .35 * cube.side)])
    return np.vstack(clouds)


def spill_seen(before, after, scene, cube, velocity, *, slip=False):
    """Look for the cube exiting after a bounce, including below lip level.

    Test against the pre-release surroundings allowing for the displacement
    of already visible conveyor cubes. The two views cover opposite shadows.
    """
    # Keep the full visible exterior in memory, including upstream traffic
    # which can enter the near field while the released cube is falling.
    baseline = cKDTree(exterior(before, scene, cube, baseline=True))
    for obs in after:
        # After an early slip, inspect the whole settled workspace as
        # well as every intermediate wall crossing during the transit.
        pts = exterior(obs, scene, cube, baseline=slip and obs is after[-1])
        if len(pts) < 8:
            continue
        tol = .32 * cube.side
        fresh = baseline.query(pts)[0] > tol
        if scene.belt is not None:
            drift = velocity * (obs.ref.time_s - before.ref.time_s)
            fresh &= baseline.query(pts - np.r_[drift, 0.])[0] > tol
        if fresh.sum() >= 8 and np.ptp(pts[fresh], axis=0).max() > .4 * cube.side:
            return True
    return False


def near_face(obs, cube, held=False, orientation=False, view='wrist'):
    """Measure the visible top at the jaws, including partial wrist views.

    The wrist sees the forward edge even when the rear edge leaves the image.
    Reconstruct the centre from this edge and the measured side length.
    """
    cam = obs.cameras[view]
    tcp = obs.tcp
    hsv = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV)
    colored, _ = cloud(cam, color_mask(hsv, cube.color))
    side = cube.side
    z = tcp[2] + .5 * side if held else cube.top
    pts = colored[np.abs(colored[:, 2] - z) < (.32 * side if held else .004)]
    minimum = 6 if view == 'front' else 30
    if len(pts) < minimum:
        return None
    angle = tcp[5] if held else tcp[5] + square_angle(cube.yaw - tcp[5])
    basis = axes(angle)
    local = (pts[:, :2] - tcp[:2]) @ basis
    local = local[np.max(abs(local), axis=1) < .85 * side]
    if len(local) < minimum:
        return None
    lo, hi = np.percentile(local, [1, 99], axis=0)
    extent = (hi - lo) / side
    if extent[1] < .58 or extent.max() > 1.24:
        return None
    offset = (hi + lo) * .5
    if view == 'front':
        # A cropped top alone cannot identify the exposed edge. Require a
        # full-width face or corroborate the edge on a vertical side wall.
        if extent[1] < .80:
            return None
        if extent[0] < .89:
            walls = colored[(colored[:, 2] < z - .16 * side) & (colored[:, 2] > z - .8 * side)]
            wall = (walls[:, :2] - tcp[:2]) @ basis
            wall = wall[abs(wall[:, 1] - offset[1]) < .55 * side]
            sign = np.sign((cam.camera_to_world[:2, 3] - tcp[:2]) @ basis[:, 0])
            edge = hi[0] if sign > 0 else lo[0]
            support = wall[abs(wall[:, 0] - edge) < .003]
            if len(support) < 4 or np.ptp(support[:, 1]) < .4 * side:
                return None
            offset[0] = np.median(support[:, 0]) - sign * .5 * side
    elif extent[0] >= .12:
        offset[0] = hi[0] - .49 * side
    else:
        return None
    xy = tcp[:2] + basis @ offset
    if orientation:
        _, _, relative = rectangle(local)
        return xy, angle + relative
    return xy
