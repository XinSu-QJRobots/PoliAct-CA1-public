"""Interpret the button-relative instruction and transfer the demonstrated identity."""
import re
from itertools import combinations, groupby

import cv2
import numpy as np
from scipy.spatial.distance import cdist
from poliact.perception.color import SATURATED_COLORS, color_mask
from poliact.perception.geometry import backproject

from .vision import View, discs


def instruction(goal):
    words = re.findall(r'[a-z]+|\d+(?:st|nd|rd|th)?', goal.lower())
    colors = {k: k for k in SATURATED_COLORS}
    colors.update(crimson='red', scarlet='red', azure='blue', lime='green', violet='purple')
    positive = []
    matches = []
    for i, w in enumerate(words):
        if set(words[max(0, i-2):i]).intersection({'except', 'not', 'excluding'}):
            continue
        positive.append(w)
        if w in colors:
            noun = i + 1 < len(words) and words[i+1] in ('cube', 'block', 'box')
            matches.append((noun, colors[w]))
    color = max(matches, key=lambda m: m[0])[1] if matches else None
    # Interpret the order of the two events. "The press came before the
    # placement" and "the placement came after the press" mean the same thing.
    before = False
    earlier = {'before', 'preceding', 'prior', 'earlier', 'preceded', 'precedes'}
    later = {'after', 'following', 'later', 'subsequent', 'followed', 'follows'}
    press = {'button', 'switch', 'press', 'pressed', 'pressing', 'activation', 'push',
             'pushed', 'pushing', 'tap', 'tapped', 'tapping'}
    drop = {'place', 'placed', 'placing', 'placement', 'set', 'setting', 'drop', 'dropped',
            'dropping', 'put', 'putting', 'deposit', 'deposited', 'release', 'released',
            'cube', 'block', 'box'}
    for i, w in enumerate(positive):
        if w in earlier or w in later:
            # In a leading subordinate clause the event immediately following
            # the connective is its object. In "after placing ..., press ..."
            # it is the placement, just as in "press after placing ...".
            obj = next((x for x in positive[i+1:] if x in press or x in drop), None)
            subject = next((x for x in reversed(positive[:i]) if x in press or x in drop), None)
            reverse = obj in drop if obj is not None else subject in press
            passive = w in ('followed', 'preceded') and positive[i+1:i+2] == ['by']
            before = (w in earlier) ^ reverse ^ passive
            break
    ranks = {'first': 0, 'second': 1, 'third': 2, 'fourth': 3,
             'last': -1, 'latest': -1, 'final': -1, 'previous': -1}
    rank = -1 if before else 0
    for w in positive:
        if w in ranks:
            rank = ranks[w]
        elif re.fullmatch(r'\d+(st|nd|rd|th)', w):
            rank = int(w[:-2]) - 1
    return color, before, rank


def intervals(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def carried_fraction(frame, color, side):
    """Measure the requested color close to the TCP in either camera."""
    best = 0.
    for name in ('wrist', 'front'):
        c = frame.cameras[name]
        p, uv = backproject(c, stride=2)
        near = np.linalg.norm(p - frame.tcp[:3], axis=1) < side * .9
        u, v = uv[near].T
        rgb = c.rgb[v, u]
        if len(rgb) >= 8:
            if color is None:
                return 1.
            matches = color_mask(rgb, color, min_saturation=.15, min_value=.08)
            best = max(best, float(matches.mean()))
            if best > .5:
                break
    return best


def placements(frames, cube, layout, color):
    tcp = np.array([o.tcp[:3] for o in frames])
    z = tcp[:, 2] - layout.support
    width = np.array([o.fingers_m.sum() for o in frames])
    # A press is a low excursion with empty, closed jaws. Cube transfers maintain
    # a finite gap and end in an opening at a surface, even through arm occlusion.
    press = np.flatnonzero((width < cube.side * .35) & (z < 1.5 * cube.side))
    # If the fully closed portion is missing, use the lowest closed approach.
    anchor = int(press[z[press].argmin()] if len(press) else np.argmin(z + width))
    drops = []
    opened = np.percentile(width, 95)
    # Separate the grasp plateau from this demonstration's actual open state,
    # including cubes that take up most of the available jaw span.
    upper = min((cube.side + opened) / 2, .96 * opened)
    grasped = (width > .5 * cube.side) & (width < upper)
    for start, stop in intervals(grasped):
        if stop == len(width) or width[stop] <= width[stop-1]:
            continue
        release = stop - 1
        if z[release] > 1.5 * cube.side:
            continue
        distances = np.linalg.norm(layout.positions - tcp[release, :2], axis=1)
        if distances.min() > layout.radius:
            continue  # return to a bare spot on the table
        # Search the full transfer, preferring frames where the jaws are well
        # above table clutter. Stop as soon as the color is clearly visible.
        ordered = start + np.argsort(-z[start:stop])
        strength = 0.
        for t in ordered:
            strength = max(strength, carried_fraction(frames[t], color, cube.side))
            if strength > .5:
                break
        # Retain geometrically supported releases even when the hue is weak.
        error = distances.min() / layout.radius
        confidence = min(1., 2 * strength) / (1 + error**2)
        drops.append((int(release), int(distances.argmin()), float(confidence)))
    return anchor, drops


def occupancy(camera, layout, positions):
    """Measure table and disc coverage, ignoring foreground occluders."""
    x, y = np.mgrid[-.7:.71:.14, -.7:.71:.14]
    offsets = np.stack([x, y], -1)[x*x + y*y <= .5] * layout.radius
    xy = positions[:, None, :] + offsets
    world = np.dstack((xy, np.full(xy.shape[:2], layout.support + layout.relief)))
    pose = camera.camera_to_world
    local = (world - pose[:3, 3]) @ pose[:3, :3]
    uv = local @ camera.intrinsics.T
    u, v = np.floor(uv[:, :, :2] / np.maximum(uv[:, :, 2:], 1e-6)).astype(int).transpose(2, 0, 1)
    h, w = camera.depth_m.shape
    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (local[:, :, 2] > 0)
    d = camera.depth_m[v.clip(0, h-1), u.clip(0, w-1)]
    missing = valid & (~np.isfinite(d) | (d <= 0))
    valid &= ~missing
    # Convert the measured range difference to normalized height above the table.
    dz = layout.support + layout.relief - pose[2, 3]
    height = 1 + (d / np.maximum(local[:, :, 2], 1e-6) - 1) * dz / layout.relief
    free = valid & (abs(height) < .47)
    filled = valid & (abs(height - 1) < .47)
    if missing.any():
        label = layout.classify(camera.rgb[v[missing], u[missing]])
        free[missing], filled[missing] = label < 0, label > 0
    return free.mean(axis=1), filled.mean(axis=1)


def visibility(frame, layout, positions):
    free, filled = occupancy(frame.cameras['front'], layout, positions)
    if np.any(free + filled < .7):
        f, p = occupancy(frame.cameras['wrist'], layout, positions)
        use = f + p > free + filled
        free[use], filled[use] = f[use], p[use]
    return free, filled


def marker_observations(frame, layout, views, detailed):
    for name in (('front', 'wrist') if detailed else ('front',)):
        c = frame.cameras[name]
        if name not in views or not views[name].matches(c):
            views[name] = View(c)
        view = views[name]
        h = cv2.medianBlur(view.height_map(c, layout.support), 3)
        holes = (c.depth_m <= 0) | ~np.isfinite(c.depth_m)
        if holes.any():
            holes[holes] = layout.classify(c.rgb[holes]) > 0
        yield from discs(view, h, layout.support, layout.radius, .55 * layout.relief,
                         1.45 * layout.relief, partial=True, appearance=holes)


def evidence(frames, layout, pairs, detailed=False):
    """Measure vacant sites and in-flight pairs, including simultaneous exchanges."""
    mids = layout.positions[pairs].mean(axis=1)
    votes = np.zeros((len(frames), len(pairs)))
    free = np.zeros((len(frames), len(layout.positions)))
    present = np.zeros_like(free)
    views = {}
    for t, frame in enumerate(frames):
        free[t], present[t] = visibility(frame, layout, layout.positions)
        active = (free[t, pairs].max(axis=1) > .25) & (present[t, pairs].max(axis=1) < .8)
        if not active.any():
            continue
        incomplete = np.any(free[t] + present[t] < .5)
        for point, _, _, coverage in marker_observations(frame, layout, views, detailed or incomplete):
            offsets = np.linalg.norm(layout.positions - point, axis=1) / layout.radius
            nearest = offsets.argmin()
            nearby = offsets[nearest] < .65
            if nearby and (coverage < .8 or offsets[nearest] <= .25):
                continue
            # Opposing arcs preserve the pair midpoint. Look for the counterpart
            # even if only part of its face is visible in the other camera.
            reflected = 2 * mids[active] - point
            distinct = np.linalg.norm(reflected - point, axis=1) > 1.5 * layout.radius
            distinct &= cdist(reflected, layout.positions).min(axis=1) > layout.radius
            if distinct.any():
                indices = np.flatnonzero(active)[distinct]
                empty, seen = visibility(frame, layout, reflected[distinct])
                if nearby:
                    # An offset face could be a return or a passing ring.
                    # Treat it as equivocal only with a visible counterpart
                    # on another pair's arc. Retain joint return evidence.
                    crossing = (pairs[indices] != nearest).all(axis=1) & (seen - empty > .5)
                    if crossing.any():
                        present[t, nearest] = min(.5, present[t, nearest])
                else:
                    votes[t, indices] = np.maximum(votes[t, indices], seen - empty)
    return free, present, votes


def visible_return(left, right):
    """Either one clear return or corroborating coverage at both sites."""
    return (np.maximum(left, right) > .6) | (np.minimum(left, right) >= .5)


def exchanges(free, present, votes, pairs):
    """Pair up simultaneous departures, conserving every identity exactly once."""
    candidates = []
    vacant = free > .25
    count = vacant.sum(axis=1)
    for k, (i, j) in enumerate(pairs):
        both = vacant[:, i] & vacant[:, j]
        # Only reserve time supported by this pair. Bridge a dropped observation
        # inside an ongoing motion bout unless the two endpoints visibly reset.
        signal = both | (votes[:, k] > 0)
        ongoing = vacant[:, i] | vacant[:, j] | ~visible_return(present[:, i], present[:, j])
        signal[1:-1] |= signal[:-2] & signal[2:] & ongoing[1:-1]
        for a, b in intervals(signal):
            motion = votes[a:b, k].sum()
            # When several markers leave together, vacancy supports every
            # possible partner. Share that evidence among them, favoring the
            # more discriminative observations of actual arcs.
            joint = (both[a:b] / np.maximum(count[a:b] - 1, 1)).sum()
            if motion > .5 or both[a:b].sum() >= 2:
                candidates.append((motion + .5 * joint, a, b, int(i), int(j)))
    occupied = np.zeros_like(vacant)
    events = []
    # Do not break equal-evidence conflicts using the arbitrary site numbering.
    for _, group in groupby(sorted(candidates, reverse=True), key=lambda item: item[0]):
        available = [(int(a), int(b), i, j) for _, a, b, i, j in group
                     if not occupied[a:b, [i, j]].any()]
        for a, b, i, j in available:
            conflicts = [other for other in available if other[0] < b and a < other[1]
                         and {i, j}.intersection(other[2:])]
            occupied[a:b, [i, j]] = True
            if len(conflicts) == 1:
                events.append((a, b, i, j))
    # Partial visibility can split one exchange. Combine fragments only if
    # neither member has changed partner and there was no visible rest in between.
    merged = []
    previous = {}
    for a, b, i, j in sorted(events):
        prev = previous.get(i)
        if prev is not None and prev == previous.get(j):
            begin, end, _, _ = merged[prev]
            # A visible return to either site suffices when the other is hidden.
            # A crossing marker alone cannot end a swap if its partner's site
            # is still visibly bare.
            returned = visible_return(present[end:a, i], present[end:a, j])
            still_empty = vacant[end:a, [i, j]].any(axis=1)
            if not np.any(returned & ~still_empty):
                merged[prev] = (begin, b, i, j)
                continue
        previous[i] = previous[j] = len(merged)
        merged.append((a, b, i, j))
    return merged


def propagate(support, pairs, site, start):
    """Transport identity probabilities through observed and unresolved swaps."""
    free, present, votes = support
    events = exchanges(free, present, votes, pairs)
    timeline = [(a, (i, j)) for a, _, i, j in events]
    # Under partial visibility the last bare observation can be immediately
    # adjacent to the first motion sample, or vice versa. A touching run at
    # that endpoint needs no second partner. Do not extend the actual event
    # across unobserved time when accounting for other sites.
    missing = np.zeros_like(free, dtype=bool)
    for s in range(free.shape[1]):
        for lo, hi in intervals(free[:, s] > .25):
            if not any(s in (i, j) and lo <= b and a <= hi for a, b, i, j in events):
                missing[lo:hi, s] = free[lo:hi, s] > .5
    for a, b in intervals(missing.any(axis=1)):
        group = np.flatnonzero(missing[a:b].sum(axis=0) >= 2)
        if len(group) == 1:
            # An obscured counterpart can only be at a site not visibly occupied.
            hidden = (free[a:b] + present[a:b]).mean(axis=0) < .4
            # A confirmed swap already accounts for both of its partners,
            # even if their sites are still empty or temporarily obscured.
            for lo, hi, i, j in events:
                if lo < b and a < hi:
                    hidden[[i, j]] = False
            group = np.union1d(group, np.flatnonzero(hidden))
        if len(group) > 1:
            timeline.append((int(a), tuple(map(int, group))))
    mass = np.zeros(free.shape[1])
    mass[site] = 1.
    changes = []
    for a, endpoints in sorted(timeline):
        ids = list(endpoints)
        if not mass[ids].any():
            continue
        # For a pair this is an exact transposition. For indistinguishable
        # simultaneous departures, marginalize over exchangeable partners.
        mass[ids] = (mass[ids].sum() - mass[ids]) / (len(ids) - 1)
        changes.append((start + a, int(mass.argmax()) if mass.max() == 1 else None))
    return mass, changes


def ranked_drop(candidates, rank):
    """Score each possible release as the requested ordinal, including weak cues."""
    if not candidates:
        return None, None
    if rank == -1:
        candidates = candidates[::-1]
        rank = 0
    rank = min(rank, len(candidates) - 1)
    # Distribution of the number of preceding matches. Each candidate is a
    # measured release on a ring and can be the requested color despite shadow.
    counts = np.zeros(rank + 1)
    counts[0] = 1.
    weights = []
    for _, _, confidence in candidates:
        p = np.clip(confidence, .01, .99)
        weights.append(p * counts[rank])
        counts = (1 - p) * counts + p * np.r_[0., counts[:-1]]
    return candidates[int(np.argmax(weights))][:2]


def resolve(frames, cube, layout, request, detailed=False):
    color, before, rank = request
    anchor, drops = placements(frames, cube, layout, color or cube.color)
    candidates = [x for x in drops if (x[0] < anchor) == before]
    if not candidates and not detailed:
        raise ValueError('Recheck placement relative to the press')
    # Rank across every observed release. A partial view in the middle of a
    # sequence must not shift the ordinal of all subsequent placements.
    start, site = ranked_drop(candidates, rank)
    count = len(layout.positions)
    mass = np.full(count, 1 / count)
    changes = []
    if site is not None and count > 1:
        pairs = np.array(list(combinations(range(count), 2)))
        support = evidence(frames[start:], layout, pairs, detailed=detailed)
        mass, changes = propagate(support, pairs, site, start)
        if not detailed and mass.max() < 1:
            raise ValueError('Need further views of the exchange')
    # These are discrete identity hypotheses over individually measured live
    # discs. Never average coordinates. Break equal likelihood by travel cost.
    best = np.flatnonzero(mass == mass.max())
    travel = np.linalg.norm(layout.positions[best] - cube.xy, axis=1)
    selected = int(best[travel.argmin()])
    return selected, dict(press=anchor, placements=drops, release=start, path=changes,
                          probability=float(mass[selected]))
