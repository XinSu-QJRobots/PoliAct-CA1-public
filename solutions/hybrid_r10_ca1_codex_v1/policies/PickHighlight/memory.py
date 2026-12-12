"""Keep cube identities through rearrangements and in-hand occlusion."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


# Only trust the orientation of squares clear enough for approach.
MIN_TOP_QUALITY = .79


def relative_heading(a, b):
    if min(a.quality, b.quality) <= MIN_TOP_QUALITY:
        return np.zeros(2)
    angles = 4*np.array([a.yaw, b.yaw])
    turns = np.stack((np.cos(angles), np.sin(angles)), axis=1)
    return turns[0] - turns[1]


class Track:
    def __init__(self, cube, time, base):
        self.color = cube.rgb.copy()
        self.side = cube.top - base
        self.cube = cube
        self.velocity = np.zeros(2)
        self.time = time
        self.anchor = cube.xy
        self.since = time
        self.seen = True
        self.ambiguous = False
        self.alternatives = {}
        self.cue = 0.
        self.cue_total = 0.
        self.hidden_during_cues = 0.
        self.target = False
        self.done = False
        self.attempts = 0

    def update(self, cube, time, ambiguous):
        dt = time - self.time
        if dt > 0:
            delta = cube.xy - self.cube.xy
            # A clipped square can shift the fitted centre by half the
            # lost diagonal. Reduce that part of the velocity innovation
            # but retain some motion evidence when truncation coincides
            # with real translation. Position remains the measurement.
            crop = abs(cube.quality - self.cube.quality)*self.side / np.sqrt(2)
            delta *= max(.25, 1 - crop / max(1e-8, np.linalg.norm(delta)))
            self.velocity = .6 * delta / dt + .4 * self.velocity * np.exp(-dt / .25)
        if not self.seen or ambiguous or np.linalg.norm(cube.xy - self.anchor) > .085*self.side:
            self.since = time
            self.anchor = cube.xy
        self.time = time
        self.cube = cube
        self.seen = True
        self.ambiguous = ambiguous or self.unresolved

    @property
    def unresolved(self):
        return bool(self.alternatives)

    def ready(self):
        return (self.seen and not self.ambiguous and self.cube.quality > MIN_TOP_QUALITY
                and self.time - self.since >= .2 and np.linalg.norm(self.velocity) < self.side)


class Memory:
    def __init__(self, table, obs):
        self.table = table
        self.tracks = []
        self.carried = None
        self.releasing = None
        self.discover = True
        self.ingest(obs)

    def release(self, site, obs):
        # The verified lift and controlled descent conserve the identity
        # between the pads. Time spent in the hand is not a tracking gap.
        t = self.carried
        t.cube.xy = site.copy()
        t.time = obs.ref.time_s
        self.releasing = t

    def ingest(self, obs):
        blocks = self.table.observe(obs, self.discover)
        if self.releasing is not None:
            t = self.releasing
            local = [b for b in blocks if np.linalg.norm(b.xy - t.cube.xy) < .6*t.side
                     and abs(b.top - self.table.base - t.side) < .2*t.side]
            if len(local) == 1:
                # A measured, spatially isolated return in the open jaws
                # takes precedence over appearance through finger occlusion.
                t.update(local[0], obs.ref.time_s, False)
                blocks = [b for b in blocks if b is not local[0]]
                self.associate(blocks, obs.ref.time_s)
                self.releasing = self.carried = None
                return
            if obs.ref.time_s - t.time > .35:
                self.releasing = self.carried = None
        # A held top can cross the tabletop slice at pickup and release.
        # Once raised, retain any new occupation of its original footprint.
        if self.carried is not None:
            t = self.carried
            t.seen = False
            t.velocity[:] = 0
            if obs.tcp[2] < t.cube.top + .75*t.side:
                blocks = [b for b in blocks if np.linalg.norm(b.xy - obs.tcp[:2]) > .8*t.side]
        self.associate(blocks, obs.ref.time_s)

    def associate(self, blocks, now):
        tracks = [t for t in self.tracks if t is not self.carried]
        used = set()
        if blocks and tracks:
            used = self.match(tracks, blocks, now)
        else:
            for t in tracks:
                t.seen = False
        # Admission stays open throughout observation, including late reveals.
        if self.discover:
            for j, b in enumerate(blocks):
                if j in used or b.quality <= .72:
                    continue
                if all(np.linalg.norm(t.cube.xy - b.xy) > .8*t.side for t in tracks):
                    self.tracks.append(Track(b, now, self.table.base))

    def match(self, tracks, blocks, now):
        h = np.array([t.side for t in tracks])[:, None]
        dt = np.maximum(now - np.array([t.time for t in tracks]), 0)[:, None]
        # Extrapolation is only used for association, never for control.
        expected = np.array([t.cube.xy for t in tracks]) + np.minimum(dt, .3) * np.array([t.velocity for t in tracks])
        dist = cdist(expected, [b.xy for b in blocks]) / h
        height = abs(h - np.array([b.top - self.table.base for b in blocks])) / h
        rgb = np.array([b.rgb for b in blocks])
        ref = np.array([t.color for t in tracks])
        # A common change in exposure must survive a complete occlusion.
        # When all tops are visible the sorted channel distributions supply
        # an assignment-independent estimate even with one or two objects.
        missed = np.array([not t.seen for t in tracks])
        local = (~missed) & (dist.min(axis=1) < .4)
        if len(rgb) == len(ref):
            offset = np.median(np.sort(rgb, axis=0) - np.sort(ref, axis=0), axis=0)
        elif local.any():
            offset = np.median((rgb[dist.argmin(axis=1)] - ref)[local], axis=0)
        else:
            offset = 0.
        color = cdist(ref + offset, rgb)
        scale = np.maximum(1., np.minimum(6*dt, 5.))
        # Bound the photometric cost so that illumination alone cannot
        # force a physically unique reappearance into an unmatched slot.
        appearance = np.minimum(2.75, color / np.where(missed[:, None], 3., 18.))
        # Top height is an independent identity cue, even for identical
        # colors. Compare it to the RGB-D depth resolution after a gap.
        size_error = np.where(missed[:, None], height*h/.002, 6*height)
        # Fourfold symmetry maps all equivalent square orientations to
        # the same pair of coordinates. Retain pre-gap pose differences
        # as continuity evidence for visually indistinguishable pairs.
        yaw = np.array([t.cube.yaw for t in tracks])
        observed_yaw = np.array([b.yaw for b in blocks])
        # A cropped square can have a diagonal as the longest visible
        # edge. Its fitted yaw should not outweigh centre continuity.
        quality = np.array([b.quality for b in blocks])
        coverage = np.minimum(quality, np.array([t.cube.quality for t in tracks])[:, None])
        rotation = (1 - np.cos(4*(yaw[:, None] - observed_yaw))) * (coverage > MIN_TOP_QUALITY)
        previous = [t.cube for t in tracks]
        cost = dist/scale + appearance + size_error + 1 - quality
        looks_alike = (color < 1.5) & (height*h < .0015)
        cost += rotation * missed[:, None] * np.where(looks_alike, 1., .25)
        possible = (dist < .75 + 8*dt) & (height < .2)
        gated = np.where(possible, cost, np.inf)
        rows, cols = linear_sum_assignment(np.hstack((gated, np.full((len(tracks), len(tracks)), 6.))))
        used = set()
        for i, j in zip(rows, cols):
            t = tracks[i]
            if j >= len(blocks):
                t.seen = False
                continue
            used.add(j)
            rivals = (gated[:, j] < cost[i, j] + .25)
            rivals[i] = False
            # If two indistinguishable cubes disappeared together long enough
            # for a hidden exchange, subsequent stationarity cannot resolve it.
            if missed[i]:
                for k in np.flatnonzero(missed & possible[:, j]):
                    other = tracks[k]
                    # With only a partial population in view an apparent
                    # color match can be a shifted distractor. Require the
                    # pair to resolve jointly whenever a swap was feasible.
                    exchange = cols[k] >= len(blocks) or possible[i, cols[k]]
                    if exchange and (t.target, t.done) != (other.target, other.done):
                        heading = relative_heading(previous[i], previous[k])
                        prior = np.r_[expected[i] - expected[k], heading]
                        t.alternatives.setdefault(other, (prior, 0, 0.))
                        other.alternatives.setdefault(t, (-prior, 0, 0.))
                        other.ambiguous = True
            t.update(blocks[j], now, bool(rivals.any()) or dist[i, j] > .72 or color[i, j] > 25)
        # Resolve a pair on repeated simultaneous appearance and size
        # evidence. Common lighting and support offsets cancel in differences.
        corrections = []
        for i, t in enumerate(tracks):
            for k in range(i+1, len(tracks)):
                other = tracks[k]
                if other not in t.alternatives:
                    continue
                prior, count, total = t.alternatives[other]
                if not (t.seen or other.seen):
                    continue
                identity = np.r_[t.color - other.color, (t.side - other.side)/.001]
                indistinct = np.linalg.norm(identity) < 1.5
                if t.seen and other.seen:
                    delta = np.r_[t.cube.rgb - other.cube.rgb, (t.cube.top - other.cube.top)/.001]
                    preference = delta @ identity / max(1., np.linalg.norm(identity))
                    if indistinct:
                        direction = prior[:2] / max(t.side, np.linalg.norm(prior[:2]))
                        separation = (t.cube.xy - other.cube.xy) @ direction / t.side
                        preference = separation + relative_heading(t.cube, other.cube) @ prior[2:]
                elif indistinct:
                    # A lone face cannot distinguish references separated
                    # by less than the measurement resolution. Keep the
                    # global motion match pending a joint view.
                    preference = 0.
                else:
                    # Compare the lone returning face under both assignments
                    # on the same scale, independent of which one is visible.
                    a, b = (i, k) if t.seen else (k, i)
                    j = cols[a]
                    evidence = color[:, j]/3. + height[:, j]*h[:, 0]/.002
                    preference = evidence[b] - evidence[a]
                # Integrate weak votes instead of discarding them. With
                # repeated clear poses, select the better association. A
                # tie retains the global minimum-cost one-to-one matching.
                total += np.clip(preference, -1., 1.)
                count += 1
                if abs(total) < 3 and count < 8:
                    t.alternatives[other] = (prior, count, total)
                    other.alternatives[t] = (-prior, count, total)
                    continue
                del t.alternatives[other], other.alternatives[t]
                if total < 0:
                    corrections.append((total, t, other))
        # Apply disjoint corrections after voting. Exchange the entire
        # observation state, including absence, preserving the cue identities.
        changed = set()
        for _, t, other in sorted(corrections, key=lambda item: item[0]):
            if t in changed or other in changed:
                continue
            changed.update((t, other))
            t.cube, other.cube = other.cube, t.cube
            t.velocity, other.velocity = other.velocity, t.velocity
            t.seen, other.seen = other.seen, t.seen
            t.time, other.time = other.time, t.time
            for track in (t, other):
                track.anchor = track.cube.xy
                track.ambiguous = True
                track.since = now
        return used

    def remaining(self):
        return [t for t in self.tracks if t.target and not t.done]
