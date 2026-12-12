"""Track a closed population of square tops through slides and occlusion."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .vision import cloud, components, measure_bosses


def wrap(a):
    return (a + np.pi / 4) % (np.pi / 2) - np.pi / 4


@dataclass
class Top:
    xy: np.ndarray
    z: float
    angle: float
    score: float
    side: float = 0.
    fill: float = 0.

    @property
    def confidence(self):
        # Keep the square score for multiview selection. A rectangular
        # boss can also provide a complete face for the final approach.
        return max(self.score, self.fill)


def outline_support(z, rows, cols, ceiling):
    """How much of each outer border has observable neighboring depth?"""
    support = 1.
    for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        neighbor = z[rows + dr, cols + dc]
        if (neighbor > ceiling).any():
            return 0.
        if not np.isfinite(neighbor).all():
            # Check only the outermost sample per scan line. Interior
            # holes don't truncate a face, but an entire missing edge can.
            line, along = (cols, dr * rows) if dr else (rows, dc * cols)
            outer = np.full(line.max() + 1, -np.inf)
            np.maximum.at(outer, line, along)
            visible = np.isfinite(neighbor[along == outer[line]])
            support = min(support, float(visible.mean()))
    return support


def surfaces(camera, level, side):
    x, y, z = cloud(camera)
    band = (abs(z - level) < side * .095) & (camera.depth_m > 0)
    overhead = None
    for m in components(band, 8):
        points = np.column_stack((x[m], y[m]))
        center, size, deg = cv2.minAreaRect(points)
        short, long = sorted(size)
        if long > side * 1.36 or short < side * .32 or long < side * .62:
            continue
        # Rank views by measured support on the common scene scale. A
        # clipped square should not beat a more complete view by shrinking
        # its own denominator. Use local outline fill below for graspability.
        area = cv2.contourArea(cv2.convexHull(points))
        quality = min(area / side**2, short / side, 1.)
        if quality < .24:
            continue
        if quality < .70:
            # A slice through a tall wall can look like a partial boss. Its
            # footprint persists above the slice, unlike an exposed top.
            if overhead is None:
                raised = (z > level + .16 * side) & (z < level + .70 * side)
                overhead = cKDTree(np.column_stack((x[raised], y[raised])))
            if np.mean(overhead.query(points)[0] < .24 * side) > .5:
                continue
        fill = 0.
        rows, cols = m
        if (quality < .8 and rows.min() > 0 and cols.min() > 0
                and rows.max() < z.shape[0] - 1 and cols.max() < z.shape[1] - 1):
            # A rectangular visible fragment next to a higher occluder
            # is not evidence that we have seen the entire boss.
            support = outline_support(z, rows, cols, level + .15 * side)
            fill = min(support, area / (long * short))
        yield Top(np.array(center), float(np.median(z[m])), wrap(math.radians(deg)), quality, long, fill)


def detect(obs, level, side):
    candidates = [s for camera in obs.cameras.values() for s in surfaces(camera, level, side)]
    selected = []
    for s in sorted(candidates, key=lambda s: -s.score):
        # A closed hand near table height exposes little strips of pad
        # in the top band. Do not treat these as partially seen hoods.
        if sum(obs.fingers_m) < side and s.confidence < .60 and math.dist(s.xy, obs.tcp[:2]) < side:
            continue
        if all(math.dist(s.xy, t.xy) > side for t in selected):
            selected.append(s)
    return selected


class Track:
    def __init__(self, xy, color=None):
        self.color = color
        self.xy = xy.astype(float)
        self.angle = None
        self.last = None
        self.now = None
        self.measures = []
        self.ambiguous = False
        self.exit_path = None

    def occluded(self):
        """Record one incoming trajectory at an actual loss of visibility."""
        if self.now is None:
            return
        self.exit_path = None
        good = [(t, top) for t, top in self.measures[-8:] if top.confidence > .65]
        if len(good) < 3:
            return
        tc, c = good[-1]
        ta, a = good[-3]
        tb, b = good[-2]
        if 0 < tc - ta <= .3 and self.last - tc <= .2:
            v = (c.xy - a.xy) / (tc - ta)
            if math.dist(b.xy, a.xy + v * (tb - ta)) < .003:
                self.exit_path = tc, c, v

    def update(self, top, time, side):
        self.xy = top.xy
        if top.confidence > .65:
            self.angle = top.angle
        self.now = top
        if self.exit_path is not None:
            # A second distinct hood must have cleared the observed footprint
            # at *every* measurement since the gap. Once contradicted, the
            # incoming motion is no longer a candidate for a later split.
            tc, c, vel = self.exit_path
            if (time - tc > .9 or (top.confidence > .65 and
                    math.dist(c.xy + vel * (time - tc), top.xy) < side)):
                self.exit_path = None
        self.last = time
        self.measures.append((time, top))


    def released(self, origin, time):
        # Association prior for a vertically returned or dropped hood. It
        # is not actionable until a new RGB-D measurement is assigned.
        self.xy = origin.copy()
        self.now = None
        self.last = time
        self.exit_path = None
        self.measures.clear()

    def velocity(self, window=.20):
        """Short-baseline observed translation, for following the visible top."""
        if self.now is None or len(self.measures) < 2:
            return np.zeros(2)
        for time, top in self.measures[-8:-1]:
            dt = self.last - time
            if 0 < dt <= window + 1e-6 and top.confidence > .65:
                return (self.xy - top.xy) / dt
        return np.zeros(2)


def continuation(track, alternate, time, side):
    """Test if a late arrival continues the path into an apparent stop.

    After an overlap the stationary patch at the previous center may be
    an empty hood. Compare both exits to recent measured translation and
    square orientation. This estimate is only for association.
    """
    if track.exit_path is None:
        return 0.
    tc, c, vel = track.exit_path
    if time - tc > .9 or math.dist(c.xy, track.xy) > .6 * side:
        return 0.
    path = c.xy + vel * (time - tc)
    def residual(s):
        return math.dist(s.xy, path) / side + abs(wrap(s.angle - c.angle))
    error = residual(alternate)
    return max(0., residual(track.now) - error) if error < .85 else 0.


class Scene:
    def __init__(self, floor, cubes):
        self.seeds = [(c.xyz, float(c.xyz[2] - floor)) for c in cubes]
        self.level = self.side = None
        self.tracks = [Track(c.xyz[:2], c.color) for c in cubes]
        self.t = 0.
        self.carrying = None
        self.drop_time = None

    def observe(self, obs):
        tops = [] if self.level is None else detect(obs, self.level, self.side)
        # During a drop the entire top plane can move. Re-measure above
        # the latest centers when the plane loses support, and continuously
        # refine small height changes from simultaneous visible tops.
        if len(tops) < max(1, len(self.seeds) * .5):
            anchors = [(np.r_[tr.xy, seed[2]], scale)
                       for tr, (seed, scale) in zip(self.tracks, self.seeds)
                       if tr is not self.carrying]
            geometry = measure_bosses(obs, anchors) if anchors else None
            if geometry is not None:
                candidate = detect(obs, *geometry)
                if len(candidate) > len(tops):
                    self.level, self.side = geometry
                    tops = candidate
        if self.level is not None:
            if tops and len(tops) >= len(self.seeds) * .5:
                self.level = float(np.median([s.z for s in tops]))
            self.assign(tops, obs.ref.time_s)

    def assign(self, tops, time):
        self.t = time
        if self.carrying is not None:
            # The held boss can briefly intersect the ground height band
            # as it rises or returns. Reserve it throughout the vertical lift.
            tops = [s for s in tops if math.dist(s.xy, self.carrying.xy) > self.side]
        if not tops:
            for tr in self.tracks:
                tr.occluded()
                tr.now = None
            return
        # An unmatched observation can introduce a new competitor below.
        # Competition for detections favors continuity of visible histories.
        # Use displacement from the measurement. Short velocity estimates are
        # unreliable at abrupt reversals and when only a corner is visible.
        pred = np.array([tr.xy for tr in self.tracks])
        dist = np.linalg.norm(pred[:, None] - [s.xy for s in tops], axis=2)
        if self.drop_time is None:
            self.drop_time = time
        age = np.array([time - (tr.last if tr.last is not None else self.drop_time)
                        for tr in self.tracks])
        width = self.side * .65 + .19 * age
        cost = dist / width[:, None] + np.minimum(age[:, None], 1.) * .35
        cost += .3 * (1. - np.array([s.confidence for s in tops]))
        if self.carrying is not None:
            cost[self.tracks.index(self.carrying)] = 10.
        # A cropped edge is useful for following a visible hood, but can
        # grab the wrong identity when several hoods emerge in succession.
        # Defer contested fragments until the face becomes measurable.
        # On a full face compare the yaw innovation to the distinguishable
        # range of a square, allowing for rotation during the gap.
        lost = np.array([tr.now is None and tr.last is not None for tr in self.tracks])
        for j, s in enumerate(tops):
            possible = lost & (cost[:, j] < 1.25)
            if possible.sum() < 2:
                continue
            if s.confidence < .60:
                cost[possible, j] = 2.
                continue
            for i in np.flatnonzero(possible):
                # The final sliver before disappearance may align with
                # the occluder edge. Compare to the last clear heading.
                for stamp, prior in reversed(self.tracks[i].measures):
                    if prior.confidence >= .8:
                        scale = math.pi / 4 + .15 * (time - stamp)
                        # An in-place rotation is not evidence of exchange.
                        # Let orientation matter chiefly beyond one footprint.
                        influence = min(1., (dist[i, j] / self.side) ** 2)
                        cost[i, j] += influence * abs(wrap(prior.angle - s.angle)) / scale
                        break
        dummy = np.full((len(pred), len(pred)), 1.25)
        unused = set(range(len(tops)))
        for i, j in zip(*linear_sum_assignment(np.hstack((cost, dummy)))):
            if j < len(tops):
                self.tracks[i].update(tops[j], time, self.side)
                unused.remove(j)
            else:
                self.tracks[i].occluded()
                self.tracks[i].now = None
        alternatives = [tops[j] for j in sorted(unused) if tops[j].confidence >= .70]
        self.resolve(alternatives, time, len(tops))

    def resolve(self, alternatives, time, count):
        # A third hood can still be hidden. Test all unmatched full surfaces
        # jointly, independently of whether the total count has increased.
        players = [tr for tr in self.tracks if tr.now and tr.color is not None]
        for tr in players:
            tr.ambiguous = False
        if not alternatives:
            return
        blocked = set()
        used = set()
        if players:
            benefit = np.array([[continuation(tr, s, time, self.side) for s in alternatives]
                                for tr in players])
            # An observed identity and each surface can each participate in
            # at most one correction. Defer near ties and re-evaluate with
            # the next measurements rather than breaking them by input order.
            weights = np.maximum(0., benefit - .5)
            pairs = list(zip(*linear_sum_assignment(-weights)))
            for i, j in pairs:
                if weights[i, j] <= 0:
                    continue
                rivals = np.flatnonzero(benefit[:, j] >= benefit[i, j] - .15)
                exits = np.flatnonzero(benefit[i, :] >= benefit[i, j] - .15)
                if len(exits) > 1 or len(rivals) > 1:
                    for k in rivals:
                        players[k].ambiguous = True
                    blocked.update(exits)
            for i, j in pairs:
                tr = players[i]
                if weights[i, j] <= 0 or tr.ambiguous or j in blocked:
                    continue
                old = tr.now
                tr.measures.clear()
                tr.exit_path = None
                tr.update(alternatives[j], time, self.side)
                alternatives[j] = old
                used.add(j)
        # Preserve anonymous competitors, including the displaced patch of
        # a corrected split. A contested surface remains free for comparison.
        for j, s in enumerate(alternatives):
            if j in blocked:
                continue
            if j in used or count > len(self.tracks) - int(self.carrying is not None):
                extra = Track(s.xy)
                extra.update(s, time, self.side)
                self.tracks.append(extra)
