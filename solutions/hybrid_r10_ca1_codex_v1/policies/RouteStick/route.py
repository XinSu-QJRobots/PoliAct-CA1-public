"""Extract passages at measured obstacles and transfer them in local coordinates."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.contracts import NeedObservation
from .scene import normal


@dataclass
class Passage:
    index: int
    direction: int
    side: float
    along: np.ndarray
    across: np.ndarray


def passage(row, index, direction, xy):
    length, axis, depth, lateral = row.leg(index)
    # Independent mappings on the approach and departure account for
    # nonuniform distances from each dot to the intervening pillar.
    u = np.interp(xy @ axis, depth, [0, .5, 1])
    x = xy @ normal(axis) - np.interp(u, [0, .5, 1], lateral)
    u[0], u[-1] = (0, 1) if direction > 0 else (1, 0)
    x[[0, -1]] = 0.
    # Only the side at the actual crossing specifies the route. An entry
    # lobe or a return swing may have a larger displacement on the other side.
    events = np.flatnonzero((u[:-1]-.5)*(u[1:]-.5) <= 0)
    offsets = []
    for j in events:
        du = u[j+1] - u[j]
        fraction = (.5-u[j]) / du if du else .5
        offsets.append(x[j] + fraction*(x[j+1]-x[j]))
    side = np.sign(np.median(offsets))
    if not side or np.any(np.array(offsets)*side <= 0):
        raise NeedObservation('Ambiguous pillar crossing')
    return Passage(index, direction, side, u, x/length)


def strokes(demo, row):
    poses = np.stack([o.tcp for o in demo])
    tips = poses[:, :3] + Rotation.from_euler('xyz', poses[:, 3:]).apply(row.tip * [1, -1, -1])
    low = np.percentile(tips[:, 2], 15)
    drawing = tips[:, 2] < low + .10*row.pitch
    height = np.median(tips[drawing, 2]) - row.floor
    distance = np.linalg.norm(tips[:, None, :2] - row.dots, axis=2)
    nearest = distance.argmin(axis=1)
    gaps = np.linalg.norm(np.diff(row.dots, axis=0), axis=1)
    window = .25 * np.minimum(np.r_[gaps[0], gaps], np.r_[gaps, gaps[-1]])
    visits = []
    for i in np.flatnonzero(drawing & (distance.min(axis=1) < window[nearest])):
        node = nearest[i]
        if not visits or node != nearest[visits[-1]]:
            visits.append(i)
        elif distance[i, node] < distance[visits[-1], node]:
            visits[-1] = i
    if len(visits) < 2:
        raise NeedObservation('No complete passage')
    paths = []
    for i, j in zip(visits, visits[1:]):
        start, stop = nearest[i], nearest[j]
        step = int(np.sign(stop-start))
        # A sampled gap may span more than one obstacle. Retain the
        # intervening crossings in temporal order even without a dot dwell.
        for k in range(start, stop, step):
            end = j if k+step == stop else i + int(distance[i:j, k+step].argmin())
            if end <= i+1:
                raise NeedObservation('Insufficient samples across pillar')
            paths.append(passage(row, min(k, k+step), step, tips[i:end+1, :2]))
            i = end
    return height, paths


def hand_path(row, path, low_hand, initial_yaw, pitch=0., reverse_wrist=False):
    length, axis, depth, lateral = row.leg(path.index)
    width, thickness = row.sizes[path.index]
    knots = [0, .5, 1]
    if not low_hand:
        # Transfer the measured tip trace, widening near the obstacle if
        # the live footprint plus shaft radius requires more clearance.
        t = np.linspace(0, len(path.along)-1, max(101, len(path.along)))
        u = np.interp(t, np.arange(len(path.along)), path.along)
        x = length * np.interp(t, np.arange(len(path.across)), path.across)
        y = np.interp(u, knots, depth)
        center = np.interp(u, knots, lateral)
        yaw = np.full(len(x), initial_yaw)
    else:
        # Round the approaches so the long side of the palm clears the
        # neighboring obstacles. Reserve room for the projecting wrist camera.
        span = max(np.max(path.side*path.across)*length, width/2 + .067)
        t = np.linspace(0, np.pi, 101)
        x = path.side*span*np.sin(t)
        u = .5 - .5*path.direction*np.cos(t)
        y = np.interp(u, knots, depth)
        center = np.interp(u, knots, lateral)
        angle = np.arctan2(-axis[0], axis[1])
        angle -= np.rint((angle-initial_yaw)/np.pi)*np.pi
        # Delay most rotation until the outside bend. Begin unwinding
        # between pillars while still drawing to shorten the gap at the dot.
        # With pitch the upper palm reaches farther toward the adjacent
        # post. Allow extra rotation before descending into the dot and
        # shift more of the turn toward the wide part of the passage.
        tangent = np.arctan2(-path.side*path.direction*span*2*np.cos(t),
                             length*.5*np.sin(t))
        limit = np.pi/3 + .8*abs(pitch) + .5*abs(x)/width
        yaw = angle + np.clip(tangent, -limit, limit)
    if reverse_wrist:
        yaw += np.pi if np.mean(yaw) <= initial_yaw else -np.pi
    cs, sn = np.cos(yaw), np.sin(yaw)
    heading = np.column_stack((cs, sn))
    side = np.column_stack((-sn, cs))
    offset = heading*row.tip[0] + side*row.tip[1]
    # Project the shaft segment onto the two local axes. A tilt along a
    # pillar face uses no extra space perpendicular to that face.
    lean = heading*(row.mount*np.sin(pitch)) - offset
    dx, dy = lean @ normal(axis), lean @ axis
    buffer = row.radius + .004
    around = ((np.minimum(y, y+dy) < depth[1] + thickness/2 + buffer) &
              (np.maximum(y, y+dy) > depth[1] - thickness/2 - buffer))
    bound = (path.side*(lateral[1] - center) + width/2 + buffer
             + np.maximum(0., -path.side*dx))
    # Never move a dot to resolve a conflict. Ask for another posture.
    if np.any((around & (path.side*x < bound))[[0, -1]]):
        raise NeedObservation('Shaft would overlap pillar at dot')
    x[around] = path.side * np.maximum(path.side*x[around], bound[around])
    xy = np.outer(center+x, normal(axis)) + np.outer(y, axis) - offset
    return np.column_stack((xy, yaw))
