"""Language, short-baseline RGB-D association and grasp selection."""
import re
from dataclasses import replace
from collections import Counter
import numpy as np
from .vision import HUES, axes, cubes, square_angle


NUMBERS = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve'.split())}
NUMBERS.update(a=1, an=1, single=1, pair=2, couple=2, double=2, triple=3)
ALIASES = {'scarlet': 'red', 'crimson': 'red', 'lime': 'green', 'azure': 'blue',
           'turquoise': 'cyan', 'violet': 'purple', 'pink': 'magenta'}


def quotas(goal):
    """Bind counts in either direction, keeping distributive groups local."""
    words = re.findall('[a-z]+|[0-9]+|[,;.]', goal.lower())
    result = Counter()
    pending = []
    number = shared = None
    exclude = False
    for i, w in enumerate(words):
        if w in ('press', 'push', 'hit', 'tap') and (pending or result):
            break
        if w in ('except', 'ignore', 'exclude', 'excluding', 'without', 'not', 'no', 'avoid', 'skip'):
            exclude = True
        elif w in (',', ';', '.', 'but', 'then'):
            exclude = False
            number = None
            if w != ',':
                result.update(pending)
                pending.clear()
                shared = None
        elif w in NUMBERS or w.isdigit():
            number = NUMBERS[w] if w in NUMBERS else int(w)
            shared = None
            following_colors = False
            for token in words[i + 1:]:
                if token in NUMBERS or token.isdigit() or token in ('then', ';', '.', 'press'):
                    break
                if token in ('each', 'apiece', 'per', 'both'):
                    shared = number
                if ALIASES.get(token, token).rstrip('s') in HUES:
                    following_colors = True
            # A trailing quantity labels the pending colors, as in
            # 'red and blue cubes, two of each' or 'red: 2, blue: 1'.
            if pending and (not following_colors or words[i-1].rstrip('s') in HUES):
                if shared is not None or len(pending) == 1:
                    for name in pending:
                        result[name] += number
                    pending.clear()
                    number = shared = None
            result.update(pending)
            pending.clear()
        else:
            name = ALIASES.get(w, w).rstrip('s')
            if name not in HUES or exclude:
                continue
            count = number if number is not None else shared
            if count is None:
                pending.append(name)
            else:
                result[name] += count
            number = None
    result.update(pending)
    return +result


def match(candidates, color, xy, radius):
    choices = [(np.linalg.norm(c.xy - xy), c) for c in candidates if c.color == color]
    choices.sort(key=lambda x: x[0])
    if not choices or choices[0][0] > radius:
        return None
    if len(choices) > 1 and choices[1][0] - choices[0][0] < .012:
        return None
    return choices[0][1]


def measure_motion(current, previous, dt):
    """Estimate common translation and retain separate confirmed observations."""
    pairs = []
    for c in current:
        # Associate over a short interval within the hand's servo speed.
        old = match(previous, c.color, c.xy, .21 * dt + .005)
        if old is not None and abs(square_angle(c.yaw - old.yaw)) < .22:
            pairs.append((c, (c.xy - old.xy) / dt))
    if not pairs:
        return []
    bulk = np.median([v for _, v in pairs], axis=0)
    confirmed = []
    for c, v in pairs:
        if np.linalg.norm(v) < .012:
            v = np.zeros(2)
        elif np.linalg.norm(v - bulk) < .018:
            v = bulk
        if np.linalg.norm(v) <= .21:
            confirmed.append((c, v))
    return confirmed


def finger_space(c, yaw, neighbors, scene):
    # Clearance around each open finger, including the inward closing sweep.
    basis = axes(yaw)
    sweep = np.array([.012, .053])
    obstacles = [(o.xy, o.yaw, .5 * o.side) for o in neighbors if o is not c]
    obstacles += [(scene.button[:2], 0., .55 * scene.button_size),
                  (scene.rim[:2], scene.rim_yaw, .5 * scene.span)]
    gap = .04
    for xy, angle, half_side in obstacles:
        # Separating axes of the finger sweep and the other square.
        other = axes(angle)
        delta = xy - c.xy
        cross = abs(basis.T @ other)
        in_hand = abs(delta @ basis) - sweep - half_side * cross.sum(axis=1)
        in_object = abs(delta @ other) - half_side - sweep @ cross
        gap = min(gap, max(in_hand.max(), in_object.max()))
    return gap


def sweep_clear(scene, cube, xy, yaw, views, previous):
    """Recheck both views each descent tick, including the closing tick."""
    target = replace(cube, xy=xy)
    neighbors = []
    for view, detections in views.items():
        for other in detections:
            offset = other.xy - xy
            if other.color == cube.color and np.linalg.norm(offset) < .55 * cube.side:
                continue
            if np.linalg.norm(offset) > .14:
                continue
            neighbors.append(other)
            if previous is None:
                continue
            prev_xy, prev_views = previous
            old = match(prev_views[view], other.color, other.xy, .022)
            if old is not None:
                # Leave braking distance when a neighbor moves relative to the
                # target. This extrapolation only vetoes unsafe motions.
                drift = offset - (old.xy - prev_xy)
                if drift @ offset < 0 and np.linalg.norm(drift) > .002:
                    neighbors.append(replace(other, xy=other.xy + 2 * drift))
    return finger_space(target, yaw, neighbors, scene) >= 0


def supported(scene, xy, yaw, side):
    if scene.belt is None:
        return True
    axis, bounds = scene.belt
    radius = .5 * side * abs(axis @ axes(yaw)).sum()
    return bounds[0] + radius <= xy @ axis <= bounds[1] - radius


def select(ctx, scene, remaining, misses, view='front', *, table=False):
    now = ctx.current
    history = ctx.exec_frames
    old = history[max(0, len(history) - 1 - max(1, round(.20 / now.control_dt)))]
    dt = now.ref.time_s - old.ref.time_s
    if dt < .14:
        return None
    support = scene.table if table else scene.surface
    current = cubes(now, support, view)
    previous = cubes(old, support, view)
    ranked = []
    for c, vel in measure_motion(current, previous, dt):
        if remaining[c.color] < 1:
            continue
        distance = np.linalg.norm(c.xy - now.tcp[:2])
        lead = (.8 + distance / .3)
        intercept = c.xy + vel * lead
        if table:
            # Fixed cubes can also sit beside the moving support.
            if np.linalg.norm(vel) > .01:
                continue
        elif not supported(scene, intercept, c.yaw, c.side):
            continue
        for yaw in [c.yaw, c.yaw - np.copysign(np.pi / 2, c.yaw)]:
            gap = finger_space(c, yaw, current, scene)
            if gap < 0 or c.side * .5 + .003 > scene.opening.min():
                continue
            penalty = sum(1 for color, xy, time, angle in misses if color == c.color
                          and abs(np.cos(yaw - angle)) > .7 and
                          np.linalg.norm(c.xy - xy - vel * (now.ref.time_s - time)) < c.side)
            # Prefer isolated, reachable, high-quality grasps and outstanding colors.
            score = (np.clip(gap / c.side, -.6, .55) + c.quality + .16 * remaining[c.color]
                     - .65 * distance - .20 * abs(yaw) - 1.5 * penalty)
            ranked.append((score, c, vel, yaw))
    return max(ranked, key=lambda x: x[0])[1:] if ranked else None
