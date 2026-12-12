"""Associate disk centres across arbitrary slides and recover release-time locations."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .exchanges import TableView, paired_paths


class Tracks:
    def __init__(self, sites, radius):
        self.xy = sites.copy()
        self.radius = radius
        self.vel = np.zeros_like(sites)
        self.seen = np.ones(len(sites), bool)
        self.time = None
        self.age = np.zeros(len(sites))
        self.misses = np.zeros(len(sites), int)

    def update(self, time, detections, fixed=()):
        # Propagate velocity and grow association uncertainty over a gap.
        # Missing observations never supply measured positions for contact.
        dt = abs(time - self.time) if self.time is not None else 0.
        self.time = time
        self.age += dt
        self.seen[:] = False
        allowed = np.ones(len(self.xy), bool)
        allowed[list(fixed)] = False
        ids = np.flatnonzero(allowed)
        if fixed:
            self.vel[list(fixed)] = 0
            self.age[list(fixed)] = 0
            self.misses[list(fixed)] = 0
            if len(detections):
                distances = cdist(detections, self.xy[list(fixed)])
                # Inside the sum of two radii the measured footprint may
                # merge with a known arc. Do not assign it a second time.
                detections = detections[distances.min(axis=1) > 2*self.radius]
        if not len(detections) or not len(ids):
            self.misses[ids] += 1
            return
        travel = self.vel[ids] * self.age[ids, None]
        prediction = self.xy[ids] + travel
        gap = self.misses[ids, None]
        cost = cdist(prediction, detections) / self.radius
        # Blend stationary and continuing-motion hypotheses on reappearance.
        prior = cdist(self.xy[ids], detections) / self.radius
        cost = (cost + gap*prior) / (1 + gap)
        gate = 1.5 + np.sqrt(gap) + np.minimum(np.linalg.norm(travel, axis=1, keepdims=True) / self.radius, 2.)
        # Normalize dummy costs so an uncertain track cannot displace a
        # precise association solely because its search region is larger.
        cost = cost / gate + .3 * gap / (1 + gap)
        rows, cols = linear_sum_assignment(np.column_stack((cost, np.ones((len(ids), len(ids))))))
        take = cols < len(detections)
        matched, points = ids[rows[take]], detections[cols[take]]
        if dt:
            speed = (points - self.xy[matched]) / self.age[matched, None]
            self.vel[matched] = .75 * speed + .25 * self.vel[matched]
        self.xy[matched] = points
        self.seen[matched] = True
        self.misses[ids] += 1
        self.misses[matched] = 0
        self.age[matched] = 0


def history(frames, layout, extra=()):
    grid = TableView(layout, extra)
    stamps = np.array([f.ref.time_s for f in frames])
    if np.any(np.diff(stamps) <= 0):
        stamps = np.arange(len(frames), dtype=float)
    x, y = grid.index(layout.sites).T
    peaks, resting, moving = [], [], []
    for f in frames:
        area, novel = grid.measure(f)
        peaks.append(grid.peaks(area))
        resting.append(area[y, x])
        moving.append(novel)
    pairs = paired_paths(grid, layout, stamps, np.array(resting), np.array(moving))
    # A simultaneous sighting can prove that distinct earlier and later
    # locations are separate disks even when boundary counts are identical.
    # Reserve such tracks for the demonstration only. An early location on
    # an unpaired slide is never duplicated just for differing from its end.
    seeds = layout.sites.copy()
    for point in extra:
        if np.min(np.linalg.norm(seeds-point, axis=1)) <= 1.5*layout.radius:
            continue
        trial = np.vstack((seeds, point))
        if any(len(p) >= len(trial) and np.all(cdist(trial, p).min(axis=1) < .7*layout.radius)
               for p in peaks):
            seeds = trial
    tracks = Tracks(seeds, layout.radius)
    positions = np.empty((len(frames), len(seeds), 2))
    measured = np.zeros(positions.shape[:2], bool)
    # A backward pass labels each history by its measured end-of-video disk.
    # Constrain a pair only when both tracks and its joint motion fit. All
    # other tracks, including multi-way cycles, use one-to-one association.
    active = []
    pending = iter(pairs)
    upcoming = next(pending, None)
    for k in reversed(range(len(frames))):
        t = stamps[k]
        keep = []
        fixed = []
        for e, ids in active:
            if t < e.time - .37*e.period:
                tracks.xy[ids] = layout.sites[list(reversed(e.ends))]
            else:
                keep.append((e, ids))
                fixed.extend(ids)
        active = keep
        while upcoming is not None and t <= upcoming.time + .37*upcoming.period:
            e, upcoming = upcoming, next(pending, None)
            # The preceding observation in this reverse pass can already be
            # on the arc. Compare at its timestamp, including the stationary
            # endpoint hypothesis for a temporarily hidden marker.
            previous = stamps[min(k+1, len(stamps)-1)]
            ends = layout.sites[list(e.ends)]
            dist = np.minimum(cdist(e.points(previous, layout), tracks.xy),
                              cdist(ends, tracks.xy))
            ids = dist.argmin(axis=1)
            if (ids[0] != ids[1] and max(dist.min(axis=1)) < 1.5*layout.radius
                    and not any(i in fixed for i in ids)):
                active.append((e, ids))
                fixed.extend(ids)
        for e, ids in active:
            tracks.xy[ids] = e.points(t, layout)
        tracks.update(t, peaks[k], fixed)
        positions[k], measured[k] = tracks.xy, tracks.seen
    return positions, measured, pairs, peaks


def live_match(sites, chosen, live, *, final=False):
    """Resolve correspondences, deferring incomplete or distant matches.

    On the last view, compare every measured disk as a destination. Unmatched
    histories have a finite occlusion cost, so they cannot veto the only
    physically available choice or force an arbitrarily distant match.
    """
    cost = cdist(sites, live.sites) / live.radius
    rows, cols = cost.shape
    others = np.delete(cost, chosen, axis=0)
    ranks = []
    for j in range(cols):
        rest = np.delete(others, j, axis=1)
        rest = np.column_stack((rest, np.full((rows-1, rows-1), 2.)))
        a, b = linear_sum_assignment(rest)
        ranks.append(cost[chosen, j] + rest[a, b].sum())
    best = int(np.argmin(ranks))
    if not final:
        if rows != cols or cost[chosen, best] > 1.5:
            return None
        if cols > 1 and np.partition(ranks, 1)[1] - ranks[best] < .5:
            return None
    # Break an assignment tie by direct spatial continuity of this disk.
    return min(range(cols), key=lambda j: (ranks[j], cost[chosen, j]))


def recall(frames, layout, releases, ordinal, initial=None, *, origin=None):
    if not releases:
        return None
    bounds = [p for _, p in releases]
    if initial is not None:
        bounds.extend(initial.sites)
    positions, measured, pairs, peaks = history(frames, layout, bounds)
    events = []
    for j, (t, xy) in enumerate(releases):
        # Establish placement evidence separately from identity. In particular,
        # an observed disk with unresolved correspondence keeps its own slot.
        left = (releases[j-1][0] + t) // 2 if j else 0
        right = (t + releases[j+1][0]) // 2 if j+1 < len(releases) else len(frames)
        local = np.array([np.any(np.linalg.norm(p-xy, axis=1) < layout.radius)
                          for p in peaks[left:right]])
        visible_disk = local[t-left] or np.count_nonzero(local) >= 2
        nearby = np.flatnonzero(np.linalg.norm(positions[t]-xy, axis=1) < layout.radius)
        resolved = None
        if len(nearby) == 1:
            track = int(nearby[0])
            observed = positions[measured[:, track], track]
            if np.any(np.linalg.norm(observed-xy, axis=1) < layout.radius):
                visible_disk = True
                if track < len(layout.sites):
                    resolved = track
        if resolved is None:
            # Rank local measured histories, including partially visible disks.
            # One clear view after an occlusion can corroborate an extended
            # run before it. Do not depend on visibility of unrelated disks.
            start = releases[j-1][0] if j else 0
            stop = releases[j+1][0] if j+1 < len(releases) else len(frames)
            distance = np.linalg.norm(positions-xy, axis=2) / layout.radius
            evidence = measured * np.maximum(0., 1 - distance**2)
            before = np.log1p(evidence[start:t].sum(axis=0))
            after = np.log1p(evidence[t+1:stop].sum(axis=0))
            # Either side can be the only visible interval if a disk slides
            # under cover. Agreement across the release adds confidence.
            scores = .5*(before + after) + np.sqrt(before*after) + evidence[t]
            # Prefer support nearest the release when counts are equal.
            proximity = 1 / (1 + np.abs(np.arange(start, stop) - t))
            scores *= 1 + .1 * (evidence[start:stop] * proximity[:, None]).max(axis=0)
            if np.any(scores > 0):
                visible_disk = True
                # A demonstration-only trajectory can establish the event,
                # but cannot displace a supported destination. Resolve equal
                # semantic scores by preferring a shorter physical transfer.
                eligible = np.flatnonzero(scores[:len(layout.sites)] > 0)
                if len(eligible):
                    start_xy = xy if origin is None else origin
                    travel = np.linalg.norm(layout.sites - start_xy, axis=1)
                    resolved = int(min(eligible, key=lambda i: (-scores[i], travel[i])))
        if visible_disk:
            events.append(resolved)
    if not -len(events) <= ordinal < len(events) or events[ordinal] is None:
        return None
    return events[ordinal], events, len(pairs)
