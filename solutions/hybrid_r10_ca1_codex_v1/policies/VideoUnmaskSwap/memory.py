"""Reveal evidence and continuous one-to-one tracking through manipulation."""
from collections import deque
import re
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from .vision import Shape, angle_delta, color_cost, color_name, detect, hue_offset, pair_near, views


ALIASES = {'crimson':'red', 'scarlet':'red', 'emerald':'green', 'azure':'blue',
           'violet':'purple', 'magenta':'purple', 'grey':'gray', 'gold':'yellow'}
COLORS = 'red green blue yellow orange purple cyan black white gray'.split()


def requests(goal):
    """Sequence of (color, quantity), where None means the remaining group."""
    normalized = re.sub(r"n['’]t\b", ' not', goal.lower()).replace('never', 'not')
    words = re.findall(r'[a-z]+|[0-9]+', normalized)
    numbers = {'one':1, 'single':1, 'another':1, 'two':2, 'both':2, 'three':3, 'four':4}
    exclude = False
    result, clause = [], []
    for i, word in enumerate(words):
        if word in ('except', 'ignore', 'skip', 'excluding', 'avoid', 'not', 'without'):
            exclude = True
            clause = []
        elif word in ('then', 'finally', 'next', 'instead', 'but') or (
                word in ('lift', 'pick', 'raise', 'uncover', 'reveal', 'take', 'remove')
                and words[max(0, i-1):i] != ['not']):
            exclude = False
        name = ALIASES.get(word, word)
        if name not in COLORS:
            clause.append(word)
            continue
        if not exclude:
            count = None
            if not set(clause) & {'all', 'every', 'each'}:
                for w in reversed(clause):
                    if w.isdigit() or w in numbers:
                        count = int(w) if w.isdigit() else numbers[w]
                        break
                if count is None and words[i+1:i+2] == ['cube'] and 'containers' not in clause:
                    count = 1
            if result and 'after' in clause and 'followed' not in clause:
                result.insert(len(result)-1, (name, count))
            else:
                result.append((name, count))
        clause = []
    return result


class Track:
    def __init__(self, patch):
        self.xy = patch.xy
        self.velocity = np.zeros(2)
        self.gap = 0.
        self.face = None
        self.axis = 0j
        self.history = deque(maxlen=24)
        self.color = ''
        self.rgb = None
        self.samples = []
        self.covered = False

    def reveal(self, patch):
        self.samples.append(patch)
        # Prefer the most complete geometry. Combine chromatic evidence from
        # all observations before committing a label, including short glimpses.
        self.xy = max(self.samples, key=lambda p: p.quality).xy

    def bind(self):
        if self.samples:
            rgb = np.average([p.rgb for p in self.samples], axis=0,
                             weights=[p.quality for p in self.samples])
            self.rgb = rgb
            self.color = color_name(rgb)
            self.samples.clear()

    @property
    def yaw(self):
        return np.angle(self.axis)/4 if self.axis else (self.face.yaw if self.face else 0.)

    def update(self, face, dt, side):
        if face is None:
            self.gap += dt
            self.velocity *= .55
        else:
            dx = face.xy - self.xy
            v = dx / (dt + self.gap)
            self.gap = 0.
            v /= max(1., np.linalg.norm(v) / (4 * side))
            self.velocity = .55*self.velocity + .45*v
            # Even a small corner can sustain continuity. Limit its leverage
            # on the center, and use only complete faces for orientation.
            self.xy = self.xy + min(.4 + face.quality, 1.)*dx
            self.covered = True
            if face.quality > .55:
                self.axis = .8*self.axis + face.quality*np.exp(4j*face.yaw)
        self.face = face
        self.history.append(face)

    def stationary(self, window, tolerance, required):
        recent = list(self.history)[-window:]
        points = [p.xy for p in recent if p is not None and p.quality > .45]
        if required and (len(recent) < window or len(points) < .7*window or
                         self.face is None or self.face.quality <= .45):
            return False
        # A distractor can veto on positive motion evidence only.
        if len(points) < 3:
            return True
        excursion = np.linalg.norm(points - np.median(points, axis=0), axis=1)
        return np.partition(excursion, -2)[-2] < tolerance and (not required or excursion[-1] < tolerance)


class Memory:
    def __init__(self, demo, current, shape=None):
        self.shape = shape if shape is not None else Shape.measure(current)
        self.tracks = []
        self.last_time = None
        self.carried = None
        self.colors = requests(current.goal or demo[-1].goal)
        # Collect per-object reveal evidence throughout the demo. Uncovered
        # cubes and sliding hoods can coexist, including after a long gap.
        for frame in demo:
            vs = views(frame)
            faces = detect(frame, self.shape, vs=vs)
            cubes = detect(frame, self.shape, cubes=True, vs=vs)
            visible = [c for c in cubes if all(np.linalg.norm(c.xy-p.xy) > .9*self.shape.side
                                                for p in faces)]
            exposed = [t for t in self.tracks if not t.covered]
            pairs = pair_near(exposed, visible, self.shape.cube)
            for j, p in enumerate(visible):
                if j in pairs:
                    t = exposed[pairs[j]]
                else:
                    t = Track(p)
                    self.tracks.append(t)
                t.reveal(p)
                t.gap = 0.
            if any(t.covered for t in self.tracks) or any(p.quality > .45 for p in faces):
                self.advance(frame, faces)
        for t in self.tracks:
            t.bind()
            t.history.clear()
        self.advance(current)
        self.reconsider()

    def reconsider(self):
        measured = [t for t in self.tracks if t.rgb is not None]
        shift = hue_offset([t.rgb for t in measured])
        if shift:
            initial = self.tasks()
            for t in measured:
                t.color = color_name(t.rgb, shift)
            if initial and not self.tasks():
                shift = 0.
                for t in measured:
                    t.color = color_name(t.rgb)
        self.shift = shift
        if self.tasks() or self.by_elimination():
            return
        # Allocate the minimum requested multiplicities jointly. A spare
        # observation of one requested hue may be the only credible match
        # for its neighbor. Leave other observations at their primary labels.
        if not self.colors or not measured:
            return
        # Assign even a partial set of supported roles. Dummy columns leave
        # unsupported slots open and protect exact matches in later groups.
        slots = [c for c, n in self.colors for _ in range(min(n or 1, len(measured)))]
        costs = [[color_cost(t.rgb, shift, c) for t in measured] for c in slots]
        costs = np.hstack((costs, np.full((len(slots), len(slots)), 1.1)))
        rows, cols = linear_sum_assignment(costs)
        for i, j in zip(rows, cols):
            if j < len(measured):
                measured[j].color = slots[i]

    def by_elimination(self):
        """Use population conservation only for an unambiguous missing role."""
        unknown = [t for t in self.tracks if not t.color]
        if not unknown or any(t.face is None or t.face.quality <= .45 for t in self.tracks):
            return False
        remaining = [c for c, n in self.colors for _ in range(n or 1)]
        for t in self.tracks:
            if t.color in remaining:
                remaining.remove(t.color)
        if len(remaining) != len(unknown) or len(set(remaining)) != 1:
            return False
        for t in unknown:
            t.color = remaining[0]
        return True

    def advance(self, frame, faces=None):
        if faces is None:
            faces = detect(frame, self.shape)
        dt = frame.control_dt
        if self.last_time is not None:
            elapsed = frame.ref.time_s - self.last_time
            if elapsed > 0:
                dt = min(elapsed, 5*dt)
        self.last_time = frame.ref.time_s
        s = self.shape.side
        # With the TCP near the boss plane, the two open finger pads
        # themselves produce short coplanar patches. Suppress only small
        # fragments at the proprioceptively measured finger locations.
        if abs(frame.tcp[2]-self.shape.top) < .025:
            c, d = np.cos(frame.tcp[-1]), np.sin(frame.tcp[-1])
            half = np.mean(frame.fingers_m)
            def pad(p):
                x, y = p.xy - frame.tcp[:2]
                return (p.quality < .35 and abs(x*c+y*d) < .018 and
                        abs(abs(y*c-x*d) - half) < .02)
            faces = [p for p in faces if not pad(p)]
        faces = [p for p in faces if p.quality > .07 and (self.carried is None or
                 np.linalg.norm(p.xy-self.carried.xy) > 1.2*s)]
        tracks = [t for t in self.tracks if t is not self.carried]
        assignments = {}
        n = len(tracks)
        if n and faces:
            pred = [t.xy + t.velocity*min(dt, .1) for t in tracks]
            cost = cdist(pred, [p.xy for p in faces]) / s
            for i, t in enumerate(tracks):
                # Only the current gap increases uncertainty. Use the last
                # observed orientation as a local cue, never relabel a
                # continuous trajectory by its final orientation.
                if not t.covered:
                    # Give the initial drop a tight spatial gate. Distant
                    # reappearances compete only for unclaimed observations
                    # after local continuity has been accounted for.
                    cost[i] += .4
                    continue
                spread = 1 + 2*t.gap
                uncertainty = .55*(1 - 1/spread)
                cost[i] = cost[i]/spread + uncertainty
                if abs(t.axis) > 1:
                    for j in np.flatnonzero(cost[i] < 2):
                        p = faces[j]
                        if p.quality > .55:
                            delta = abs(angle_delta(p.yaw, t.yaw))
                            # A consistent edge direction can recover the
                            # uncertainty penalty on reappearance. This bonus
                            # vanishes on the next uninterrupted observation.
                            cost[i, j] += .5*delta - uncertainty*max(0., 1-delta/.12)
            # Unmatched alternatives for occluded or badly clipped objects.
            rows, cols = linear_sum_assignment(np.hstack((cost, np.full((n, n), 1.5))))
            assignments = {i:j for i, j in zip(rows, cols) if j < len(faces)}
            # A drop and the start of the slide can both be hidden. Use the
            # same speed bound as the track filter to widen the drop gate
            # with time, but only for solid faces left over by local matching.
            pending = [i for i,t in enumerate(tracks) if i not in assignments
                       and not t.covered and t.gap > 0]
            if pending:
                free = [j for j,p in enumerate(faces) if j not in assignments.values() and p.quality > .45]
                if free:
                    d = cdist([tracks[i].xy for i in pending], [faces[j].xy for j in free]) / s
                    reach = np.array([1.1 + 4*tracks[i].gap for i in pending])
                    ii, jj = linear_sum_assignment(np.hstack((d/reach[:, None], np.ones((len(pending),)*2))))
                    assignments.update({pending[i]:free[j] for i,j in zip(ii,jj) if j < len(free)})
        for i, track in enumerate(tracks):
            track.update(faces[assignments[i]] if i in assignments else None, dt, s)
        # Preserve the population, admitting new anonymous distractors only
        # when the number of distinct faces actually exceeds it.
        for j, p in enumerate(faces):
            if len(faces) > len(tracks) and j not in assignments.values() and p.quality > .55:
                t = Track(p)
                t.update(p, dt, s)
                self.tracks.append(t)
                tracks.append(t)

    def roles(self):
        roles = []
        for name, count in self.colors:
            if count is None:
                seen = sum(t.color == name for t in self.tracks)
                count = max(1, seen - roles.count(name))
            roles.extend([name]*min(count, len(self.tracks)+1))
        return roles

    def residual_cost(self, track, name):
        # This score concerns the hidden color only. Visibility, stationarity
        # and physical separation of the grasp target are checked independently.
        if track.color == name:
            return 0.
        if track.rgb is None:
            return 1.
        return color_cost(track.rgb, self.shift, name, bounded=False)

    def tasks(self, prefix=False):
        result = []
        for color, count in self.colors:
            group = [t for t in self.tracks if t.color == color and t not in result]
            group.sort(key=lambda t: t.face.quality if t.face is not None else 0, reverse=True)
            result.extend(group[:count])
            if len(group) < (count or 1):
                return result if prefix else []
        return result

    def settled(self, dt, target=None):
        if target is None:
            plan = self.tasks()
            if not plan:
                return False
            target = plan[0]
        window = min(24, max(4, int(np.ceil(.4/dt))))
        tolerance = max(.09*self.shape.side, 1.4*self.shape.band)
        if not target.stationary(window, tolerance, True):
            return False
        # Only nearby motion is a contact hazard. Include the open fingers,
        # the wider skirt of a neighbor, and a margin for the descent.
        radius = .5*self.shape.opening + 1.6*self.shape.side
        for t in self.tracks:
            if t is target or t is self.carried or t.stationary(window, tolerance, False):
                continue
            if np.linalg.norm(t.xy-target.xy) < radius:
                return False
            # A brief pause is weak evidence during a shuffle. Require a
            # longer stationary history, without waiting for remote motion
            # itself to cease.
            if not target.stationary(min(24, 3*window), tolerance, True):
                return False
        return True
