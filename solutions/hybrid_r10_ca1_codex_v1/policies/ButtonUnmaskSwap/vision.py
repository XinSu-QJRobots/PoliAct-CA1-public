"""Calibrated surface extraction for the initial reveal and the cover drop."""
from dataclasses import dataclass
from functools import lru_cache
import re

import cv2
import numpy as np
from poliact.perception.color import color_name


@lru_cache(16)
def _rays(shape, fx, fy, cx, cy):
    y, x = np.indices(shape, dtype=np.float32)
    return (x + .5 - cx) / fx, (y + .5 - cy) / fy


def cloud(camera):
    depth = camera.depth_m.astype(np.float32, copy=False)
    # Invalid depth has no position. In particular it must not project to
    # the optical center and masquerade as a surface above the workpiece.
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan)
    k = camera.intrinsics
    x, y = _rays(depth.shape, *map(float, (k[0, 0], k[1, 1], k[0, 2], k[1, 2])))
    return tuple((x * a + y * b + c) * depth + d
                 for a, b, c, d in camera.camera_to_world[:3].astype(np.float32))


def components(mask, minimum):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for j, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area >= minimum:
            rows, cols = np.where(labels[y:y+h, x:x+w] == j)
            yield rows + y, cols + x


def after_target(prefix):
    """Does the last 'after' introduce this target as a prerequisite?"""
    clause = re.split(r'\bafter\b', prefix)
    if len(clause) == 1:
        return False
    tail = clause[-1].strip()
    # A time adjunct, earlier event or anaphora introduces the next action
    # in narrative order. A pickup clause (including one with its own
    # subject) instead names an action that should happen first.
    if re.search(r"[,.;]|^(?:that|this|it)\b|\b(then|button\w*|switch\w*|press\w*|wait\w*|"
                 r"paus\w*|delay\w*|moment\w*|second\w*|tick\w*|while|break|"
                 r"return\w*|replac\w*|back|release\w*)\b", tail):
        return False
    return True


def colors_in_order(goal):
    words = {'red': 'red', 'scarlet': 'red', 'crimson': 'red', 'green': 'green',
             'lime': 'green', 'blue': 'blue', 'azure': 'blue', 'yellow': 'yellow',
             'orange': 'orange', 'purple': 'purple', 'violet': 'purple',
             'white': 'white', 'black': 'black', 'pink': 'pink', 'cyan': 'cyan'}
    requested = []
    prefix = ''
    for word in re.findall(r"[a-z']+|[,.;]", goal.lower()):
        if word not in words:
            prefix += ' ' + word
            continue
        if not re.search(r"\b(?:not|except|excluding|ignore|skip|avoid|don't|instead of)\b[^,;.]*$", prefix):
            # Reverse only an explicit dependency on another color, not a delay.
            if requested and after_target(prefix):
                requested.insert(len(requested) - 1, words[word])
            else:
                requested.append(words[word])
        prefix = ''
    return requested


@dataclass(eq=False)
class Patch:
    xyz: np.ndarray
    rgb: np.ndarray
    ledge: float
    base_rgb: np.ndarray
    color: str = ''


def support(views):
    # Compare modal horizontal planes by absolute support, so depth dropout
    # in either view leaves the other camera available.
    best, floor = 0, None
    for cam, (_, _, z) in views:
        valid = z[np.isfinite(z) & (cam.depth_m > 0)]
        if valid.size:
            bins, counts = np.unique(np.rint(valid / .003), return_counts=True)
            peak = counts.argmax()
            if counts[peak] > best:
                best = counts[peak]
                floor = float(np.median(valid[abs(valid - .003 * bins[peak]) < .004]))
    return floor


def patches(cam, xyz, floor):
    x, y, z = xyz
    h = z - floor
    for m in components((h > .005) & (cam.depth_m > 0) & np.isfinite(h), 14):
        top = np.percentile(h[m], 95)
        cap = h[m] > top - .003
        if cap.sum() < 10:
            continue
        pts = np.stack((x[m][cap], y[m][cap], z[m][cap]), axis=1)
        # Cubes and button caps both have compact footprints. Tall thin
        # surfaces and long strips on the arm do not look like either.
        span = np.ptp(pts[:, :2], axis=0)
        if span.min() < .4 * top or span.min() < .5 * span.max():
            continue
        lower = (h[m] > .18 * top) & (h[m] < .8 * top)
        base = np.median(cam.rgb[m][lower], 0) if lower.any() else np.zeros(3)
        # A broad second horizontal plateau distinguishes a button plinth
        # from the thin projected sides of a cube.
        ledge = 0.
        if lower.any():
            middle = np.median(h[m][lower])
            ledge = (abs(h[m] - middle) < .0025).sum() / cap.sum()
        yield Patch(pts.mean(0), np.median(cam.rgb[m][cap], 0), ledge, base)


def label(cubes, buttons, goal):
    # Estimate illumination from the broad bases, independent of cap paint.
    # Ignore weak, inconsistent or strongly colored references.
    gains = np.ones(3)
    if len(buttons) == 2:
        bases = np.array([b.base_rgb for b in buttons])
        ref = bases.mean(0)
        if ref.min() > .45 * ref.max() and np.ptp(bases, axis=0).max() < .25 * ref.max():
            gains = ref.mean() / ref
    for c in cubes:
        rgb = np.clip(c.rgb * gains, 0, 255)
        c.rgb = rgb
        c.color = color_name(rgb)
        if c.color == 'gray' and rgb.max() < 90:
            c.color = 'black'
    # Canonical yellow includes some oranges. Split the warmer cluster only
    # when the request needs to distinguish colors in this family.
    warm = [c for c in cubes if c.color == 'yellow']
    requested = set(colors_in_order(goal))
    if warm and requested & {'orange', 'yellow'}:
        hues = np.array([cv2.cvtColor(c.rgb.astype('float32')[None, None],
                                      cv2.COLOR_RGB2HSV)[0, 0, 0] for c in warm])
        if np.ptp(hues) > 10:
            for c, hue in zip(warm, hues):
                if hue < (hues.min() + hues.max()) / 2:
                    c.color = 'orange'
        elif ('orange' in requested and 'yellow' not in requested
              and not any(c.color == 'orange' for c in cubes)):
            # Resolve the boundary between the 30 and 60 degree hues using
            # the request only when a plausible orange is otherwise missing.
            for c, hue in zip(warm, hues):
                if abs(hue - 30) < abs(hue - 60):
                    c.color = 'orange'


def color_error(cube, name):
    """Continuous evidence when coarse color bins overlap. Lower is better."""
    hue, saturation, value = cv2.cvtColor((cube.rgb / 255).astype('float32')[None, None],
                                         cv2.COLOR_RGB2HSV)[0, 0]
    if name in ('white', 'black'):
        return float(saturation + abs(value - float(name == 'white')))
    wheel = {'red': 0, 'orange': 30, 'yellow': 60, 'green': 120, 'cyan': 180,
             'blue': 240, 'purple': 285, 'pink': 330}
    angle = abs((float(hue) - wheel[name] + 180) % 360 - 180)
    return angle / 45 + .5 * (1 - saturation) + .2 * (1 - value)


def reveal(observation):
    views = [(cam, cloud(cam)) for cam in observation.cameras.values()]
    floor = support(views)
    if floor is None:
        return None, [], []
    items = []
    for cam, xyz in views:
        for p in patches(cam, xyz, floor):
            near = next((q for q in items if np.linalg.norm(p.xyz - q.xyz) < p.xyz[2] - floor), None)
            if near is None:
                items.append(p)
            elif p.ledge > near.ledge:
                items[items.index(near)] = p
    buttons = [p for p in items if p.ledge > .70]
    cubes = [p for p in items if p.ledge <= .70]
    label(cubes, buttons, observation.goal)
    return floor, [p.xyz for p in buttons], cubes


def measure_bosses(obs, seeds):
    """Measure the new square plateaus above the original cube locations."""
    estimates = []
    for cam in obs.cameras.values():
        x, y, z = cloud(cam)
        for center, scale in seeds:
            # Only a neighborhood of the original top can bind this drop.
            mask = ((x - center[0]) ** 2 + (y - center[1]) ** 2 < scale ** 2)
            mask &= (z > center[2] + .005) & (cam.depth_m > 0)
            if mask.sum() < 12:
                continue
            xx, yy, zz = x[mask], y[mask], z[mask]
            level = np.percentile(zz, 85)
            top = abs(zz - level) < .0025
            if top.sum() < 12:
                continue
            pts = np.column_stack((xx[top], yy[top]))
            pos, dims, _ = cv2.minAreaRect(pts)
            if min(dims) < .65 * max(dims) or np.linalg.norm(pos - center[:2]) > .6 * scale:
                continue
            if min(dims) <= 0 or cv2.contourArea(cv2.convexHull(pts)) < .68 * np.prod(dims):
                continue
            estimates.append((np.median(zz[top]), np.mean(dims)))
    if len(estimates) >= min(2, len(seeds)):
        return tuple(map(float, np.median(estimates, 0)))
    return None
