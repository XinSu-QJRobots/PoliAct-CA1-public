"""Recover the demonstrated interaction, then associate it to live geometry."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from poliact.perception.geometry import backproject


class InsufficientEvidence(Exception):
    pass


class CloseMatch(InsufficientEvidence):
    pass


def require(condition, reason):
    if not condition:
        raise InsufficientEvidence(reason)


def basis(direction):
    x, y = direction[:2] / np.linalg.norm(direction[:2])
    return np.array([[x, -y, 0.], [y, x, 0.], [0., 0., 1.]])


def points(cam):
    """Use pixel centers and the midpoint of each truncated depth bin."""
    p, uv = backproject(cam)
    if not len(p):
        return p, uv.astype(int)
    T = cam.camera_to_world
    delta = p - T[:3, 3]
    depth = delta @ T[:3, 2]
    ray = delta / np.maximum(depth[:, None], 1e-7)
    ray += T[:3, :2] @ (0.5 / cam.intrinsics.diagonal()[:2])
    mm = depth[::100] * 1000
    quantized = np.median(np.abs(mm - np.round(mm))) < 0.001
    p = T[:3, 3] + ray * (depth[:, None] + (0.0005 if quantized else 0))
    return p, uv.astype(int)


def support(p):
    bins, counts = np.unique(np.rint(p[:, 2] / .003), return_counts=True)
    require(len(bins), 'no support depth')
    peak = .003 * bins[counts.argmax()]
    return np.median(p[np.abs(p[:, 2] - peak) < .002, 2])


@dataclass
class Block:
    center: np.ndarray
    axis: np.ndarray
    size: np.ndarray
    colors: np.ndarray


def rectangle(p, rgb, floor):
    height = np.percentile(p[:, 2], 85)
    keep = np.abs(p[:, 2] - height) < .0018
    q = p[keep, :2]
    if len(q) < 14:
        return
    c, (w, h), a = cv2.minAreaRect(q.astype('float32'))
    if min(w, h) <= 0:
        return
    a = np.deg2rad(a + (90 if h > w else 0))
    axis = np.array([np.cos(a), np.sin(a)])
    along = (q - c) @ axis
    length = max(w, h)
    colors = []
    for end in (-1, 1):
        pixels = rgb[keep][along * end > .10 * length].astype(float)
        if not len(pixels):
            return
        chroma = np.median(pixels / (pixels.sum(axis=1, keepdims=True) + 1), axis=0)
        colors.append(np.r_[chroma, np.median(pixels.mean(axis=1))/255])
    return Block(np.array(c), axis, np.array([length, min(w, h), height - floor]), np.array(colors))


def fit_tops(p, rgb, floor):
    """Resolve joined peg tops by comparing one and two rectangle footprints."""
    item = rectangle(p, rgb, floor)
    if item is None:
        return []
    length, width, height = item.size
    if length <= 2 * width:
        return [item]
    # A true rectangle has no large empty corners. A pair that meets at
    # one end can be a single connected component even in both images.
    top = abs(p[:, 2] - floor - height) < .0018
    xy = p[top, :2].astype('float32')
    area = length * width
    if cv2.contourArea(cv2.convexHull(xy)) > .90 * area:
        return [item]
    along = (p[:, :2] - item.center) @ item.axis
    best = .8 * area
    partition = None
    for cut in np.linspace(-.3, .3, 25) * length:
        left = along < cut
        groups = [p[top & mask, :2] for mask in (left, ~left)]
        if min(map(len, groups)) < 20:
            continue
        sizes = [cv2.minAreaRect(g.astype('float32'))[1] for g in groups]
        total = sum(a*b for a, b in sizes)
        if total < best and all(max(a, b) > 2 * min(a, b) for a, b in sizes):
            best, partition = total, left
    if partition is not None:
        pair = [rectangle(p[m], rgb[m], floor) for m in (partition, ~partition)]
        if all(pair):
            # Missing depth at a corner can also reduce area. Demand evidence
            # of two full two-tone cycles before treating them as two pegs.
            a, b = pair
            ca = a.colors[1, :3] - a.colors[0, :3]
            cb = b.colors[1, :3] - b.colors[0, :3]
            # A brightness ramp is not a second color cycle. If one strip
            # stays inside the continuation of the other, keep the full top
            # hypothesis for wrist refinement even under strong color drift.
            broad, thin = sorted(pair, key=lambda obj: -obj.size[1])
            cross = basis(broad.axis)[:2, 1]
            extent = abs(cross @ (thin.center - broad.center)) + thin.size[1]/2
            if (extent > broad.size[1]/2 + .002 and
                    min(np.linalg.norm(ca), np.linalg.norm(cb)) > .025 and
                    abs(ca @ cb) > .65 * np.linalg.norm(ca) * np.linalg.norm(cb)):
                return pair
    return [item]


def scene(frame):
    groups = []
    levels = []
    for name in ('front', 'wrist'):
        cam = frame.cameras[name]
        p, uv = points(cam)
        if not len(p):
            continue
        level = support(p)
        if levels and abs(level - levels[0]) > .004:
            # A close wrist image can be filled by the tool or the hand.
            level = levels[0]
        levels.append(level)
        u, v = uv.T
        z = p[:, 2]
        # Separate horizontal layers before labeling. Pegs can touch the box
        # in both images even though their tops are at different heights.
        raised = z > level + .004
        while np.count_nonzero(raised) >= 20:
            bins, counts = np.unique(np.rint((z[raised] - level) / .002), return_counts=True)
            if counts.max() < 16:
                break
            peak = level + .002 * bins[counts.argmax()]
            band = raised & (abs(z - peak) < .0025)
            raised[band] = False
            mask = np.zeros(cam.rgb.shape[:2], np.uint8)
            mask[v, u] = band
            mask[cv2.boxFilter(mask, -1, (3, 3), normalize=False) < 4] = 0
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            ix = labels[v, u]
            for j in range(1, n):
                if stats[j, 4] < 20:
                    continue
                keep = ix == j
                q, rgb = p[keep], cam.rgb[v[keep], u[keep]]
                item = rectangle(q, rgb, level)
                if item is None:
                    continue
                for group in groups:
                    a, b = sorted((group[0], item), key=lambda obj: -obj.size[0])
                    local = (b.center - a.center) @ basis(a.axis)[:2, :2]
                    if abs(a.size[2] - b.size[2]) < .004 and np.all(abs(local) < a.size[:2] / 2):
                        group[1].append(q)
                        group[2].append(rgb)
                        break
                else:
                    groups.append((item, [q], [rgb]))
    require(levels, 'empty scene')
    floor = np.mean(levels)
    items = [item for _, q, rgb in groups for item in fit_tops(np.vstack(q), np.vstack(rgb), floor)]
    items = [b for b in items if b and b.size[2] > 0]
    # The gripper needs a principal axis. Cross section and length are
    # measured independently, with the pinch identifying the relevant top.
    pegs = [b for b in items if b.size[0] > b.size[1]]
    require(pegs, 'no raised components')
    return floor, items, pegs


def interaction(frames):
    """Use the observed jaw excursion and final insertion stroke, independent of roof height."""
    width = np.array([f.fingers_m.sum() for f in frames])
    tcp = np.array([f.tcp[:3] for f in frames])
    require(np.ptp(width) > .001, 'no pinch event')
    closed = np.flatnonzero(width < width.min() + .55 * np.ptp(width))
    require(len(closed) > 1, 'incomplete demonstrated grasp')
    pick, end = closed[0], closed[-1]
    # Measure the direction of the final sustained horizontal motion, skipping
    # repeated frames without making any assumptions about video rate.
    delta = tcp[end] - tcp[closed]
    travel = np.linalg.norm(delta[:, :2], axis=1)
    # A final rebound or a lateral correction at contact may oppose the
    # approach. Use a baseline comparable with the open gripper and pool
    # directions across the low part of the approach, before that contact.
    horizontal = abs(delta[:, 2]) < .25 * travel
    stroke = np.flatnonzero(horizontal & (travel >= .5 * width.max()) & (travel < 1.5 * width.max()))
    direction = None
    if len(stroke):
        start = np.flatnonzero(np.diff(stroke) > 1)
        tail = stroke[start[-1]+1:] if len(start) else stroke
        direction = np.median(delta[tail, :2] / travel[tail, None], axis=0)
    return frames[pick], frames[end], direction


def demonstrated_box(items, peg, end, direction, floor, held_axis=None):
    options = []
    for box in items:
        if box is peg or min(box.size[1:]) <= min(peg.size[1:]):
            continue
        axes = basis(box.axis)[:2, :2]
        delta = box.center - end.tcp[:2]
        for side in (0, 1):
            axis = axes[:, side] * np.sign(delta @ axes[:, side])
            dist = delta @ axis - box.size[side]/2
            lateral = abs(delta @ axes[:, 1-side])
            # A peg reaching the face must span the stand-off, with the hand
            # outside the wall, inside the lateral limits and below the roof.
            error = (abs(dist - .35 * peg.size[0]) + max(0., -dist) * 3
                     + max(0., lateral - box.size[1-side]/2) * 3
                     + max(0., end.tcp[2] - floor - box.size[2]) * 3) / peg.size[0]
            # The final tool orientation survives short axial strokes, lateral
            # staging and rebound. Motion is only a signed tie breaker.
            if held_axis is not None:
                error += 1 - abs(held_axis @ axis)
            if direction is not None:
                error += .1 * (1 - direction @ axis)
            options.append((error, box, axis))
    options.sort(key=lambda item: item[0])
    require(options and options[0][0] < 1 and (len(options) == 1 or options[1][0] > options[0][0] + .03), 'unclear demonstrated face')
    return options[0][1:]


def orient(a, nose, b, transform):
    # Resolve end polarity separately from the global layout. A peg can turn
    # in place. Use the signed two-tone contrast whenever both halves resolve.
    da, db = a.colors[1] - a.colors[0], b.colors[1] - b.colors[0]
    ca, cb = da[:3], db[:3]
    contrast = np.linalg.norm(ca) * np.linalg.norm(cb)
    if min(np.linalg.norm(ca), np.linalg.norm(cb)) > .025 and abs(ca @ cb) > .55 * contrast:
        return b.axis * np.sign((a.axis @ nose) * (ca @ cb))
    if min(abs(da[3]), abs(db[3])) > .08 and max(np.linalg.norm(ca), np.linalg.norm(cb)) < .05:
        return b.axis * np.sign((a.axis @ nose) * da[3] * db[3])
    dot = b.axis @ transform @ nose
    require(abs(dot) > .5, 'unresolved end')
    return b.axis * np.sign(dot)


def match(db, demo, which, nose, boxes, live, inward, margin=.04):
    """Jointly match the box, its local frame and the surrounding peg set."""
    trials = []
    for box in boxes:
        if min(box.size[1:]) <= min(demo[which].size[1:]) * .5:
            continue
        scale = box.size.mean() / db.size.mean()
        candidates = [b for b in live if b is not box]
        if not candidates:
            continue
        # Enumerate permutations as well as sign changes. Width/length order
        # can flip at a square, even in two views of an unchanged scene.
        for order in ([0, 1], [1, 0]):
            axes = basis(box.axis)[:2, order]
            shape = np.linalg.norm(np.log(box.size[order + [2]] / (scale * db.size)))
            for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                M = (axes * [sx, sy]) @ basis(db.axis)[:2, :2].T
                cost = np.empty((len(demo), len(candidates)))
                for i, a in enumerate(demo):
                    center = box.center + scale * (M @ (a.center - db.center))
                    for j, b in enumerate(candidates):
                        # Relative centers and sizes register the scene. Peg yaw
                        # can change independently and cannot rotate the box.
                        ac, bc = a.colors[:, :3], b.colors[:, :3]
                        color = min(np.linalg.norm(ac - bc), np.linalg.norm(ac - bc[::-1]))
                        displacement = np.linalg.norm(center - b.center) / b.size[0]
                        # Position is informative for a common layout. Bound
                        # its influence for an independently relocated object.
                        cost[i, j] = (displacement / (1 + displacement) + color
                                      + np.linalg.norm(np.log(a.size * scale / b.size)))
                # Allow unmatched components. A visible sliver of robot or
                # wall in one view must not force a correspondence elsewhere.
                unmatched = np.full((len(demo), len(demo)), 1.5)
                unmatched[which] = np.inf  # Always rank a physical target when available.
                augmented = np.hstack((cost, unmatched))
                rows, cols = linear_sum_assignment(augmented)
                j = cols[rows == which][0]
                if j < len(candidates) and min(box.size[1:]) > min(candidates[j].size[1:]):
                    # Prefer small changes only to break scene symmetries.
                    change = np.linalg.norm(M - np.eye(2)) + np.linalg.norm(box.center - db.center)/db.size[0]
                    score = (augmented[rows, cols].mean() + cost[which, j]) / 2 + shape + .12 * change
                    trials.append((score, cost[which, j], candidates[j], box, M))
    require(trials, 'no live match')
    trials.sort(key=lambda t: t[0])
    score, residual, peg, box, M = trials[0]
    require(residual < 1.5, 'peg identity uncertain')
    direction = orient(demo[which], nose, peg, M)
    if margin is not None:
        for other, _, b, obj, A in trials[1:]:
            if other > score + margin:
                break
            if not (b is peg and obj is box and (A @ inward) @ (M @ inward) > .9 and
                    orient(demo[which], nose, b, A) @ direction > .9):
                raise CloseMatch('ambiguous layout')
    return peg, direction, box, M @ inward, score


@dataclass
class Task:
    floor: float
    peg: Block
    nose: np.ndarray
    box: Block
    face: np.ndarray
    axes: np.ndarray
    pick_hint: np.ndarray
    insert_hint: np.ndarray
    span: float
    grip_offset: float
    reach: float | None = None


def refine(frame, task):
    """Re-observe the selected top from the closer wrist before descending."""
    peg = task.peg
    cam = frame.cameras['wrist']
    p, uv = points(cam)
    local = (p[:, :2] - peg.center) @ basis(task.nose)[:2, :2]
    inside = (np.all(abs(local) < peg.size[:2] * [.53, .65], axis=1)
              & (abs(p[:, 2] - task.floor - peg.size[2]) < .002))
    require(inside.sum() > 40, 'peg lost before descent')
    u, v = uv[inside].T
    new = rectangle(p[inside], cam.rgb[v, u], task.floor)
    require(new and np.linalg.norm(new.center - peg.center) < .08 * peg.size[0] and
            abs(new.axis @ task.nose) > .98 and new.size[0] > .82 * peg.size[0], 'unstable grasp candidate')
    return new.center, np.sign(new.axis @ task.nose) * new.axis


def interpret(frames, current, reobserved=False):
    require(len(frames), 'missing conditioning')
    pick, insert, stroke = interaction(frames)
    last = next(i for i, f in enumerate(frames) if f is pick)
    live_scene = scene(current)
    # The hand may expose the relevant surfaces at different times. Search
    # the pre-grasp interval without assuming that its first frame is clear.
    choices = []
    for i in np.unique(np.linspace(0, last, min(last + 1, 7), dtype=int)):
        try:
            sample = scene(frames[i])
            task, cost = associate(sample, live_scene, pick, insert, stroke, None if reobserved else .04)
        except InsufficientEvidence:
            continue
        if not reobserved:
            return task
        choices.append((task, cost))
    require(choices, 'unresolved demonstration or layout')

    def rank(choice):
        task, cost = choice
        support = sum(other.peg is task.peg and other.box is task.box and
                      other.nose @ task.nose > .95 and other.axes[:, 0] @ task.axes[:, 0] > .95
                      for other, _ in choices)
        return -support, cost

    # After reacquiring live data use the most supported physical match,
    # breaking vote ties by registration error. Verify it again at hover.
    return min(choices, key=rank)[0]


def associate(sample, live_scene, pick, insert, stroke, margin):
    df, items, demo = sample
    xy = pick.tcp[:2]
    distances = []
    for peg in demo:
        u, v = (xy - peg.center) @ basis(peg.axis)[:2, :2]
        dz = pick.tcp[2] - df - peg.size[2]/2
        distances.append(np.linalg.norm([max(0, abs(u) - peg.size[0]/2), v, dz]))
    order = np.argsort(distances)
    which = order[0]
    a = demo[which]
    require(distances[which] < a.size[1] and (len(order) == 1 or distances[order[1]] > distances[which] + .003), 'unclear demonstration target')
    # Transfer the peg axis through the two measured hand orientations. The
    # side of the grasp and the end entering the opening are separate facts.
    rotations = Rotation.from_euler('xyz', np.array([pick.tcp[3:], insert.tcp[3:]])).as_matrix()
    held_axis = (rotations[1] @ rotations[0].T @ np.r_[a.axis, 0])[:2]
    db, inward = demonstrated_box(items, a, insert, stroke, df, held_axis)
    alignment = held_axis @ inward
    require(abs(alignment) > .6, 'inconsistent hand and insertion axes')
    free_end = np.sign(alignment) * a.axis
    grip_offset = (a.center - xy) @ free_end / a.size[0]
    floor, boxes, live = live_scene
    companions = [b for b in demo if b is not db and b.size[2] < db.size[2] and b is not a]
    peg, nose, box, entry, cost = match(db, [a] + companions, 0, free_end, boxes, live, inward, margin)
    side = np.argmax(abs(entry @ basis(box.axis)[:2, :2]))
    face = np.r_[box.center - entry * box.size[side]/2, floor]
    return Task(floor, peg, nose, box, face, basis(entry), pick.joints, insert.joints,
                box.size[1-side], grip_offset), cost
