"""Count geometric visits from reset, then press a visually confirmed fixed control."""
import re

import numpy as np
from poliact.contracts import EpisodeEnded
from poliact.perception.geometry import top_down
from poliact.runtime import EpisodeContext

from .vision import BAND, Surface, disk_candidate, same_place, separate, visible_cap

ACTION_SPACE = 'joint_servo'
CENTER = .55  # traversal tolerance as a fraction of the measured radius


def requested_pass(goal):
    ordinal = ('first second third fourth fifth sixth seventh eighth ninth tenth eleventh '
               'twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth '
               'nineteenth twentieth').split()
    cardinal = ('one two three four five six seven eight nine ten eleven twelve thirteen '
                'fourteen fifteen sixteen seventeen eighteen nineteen twenty').split()
    values = {w: i for names in (ordinal, cardinal) for i, w in enumerate(names, 1)}
    # Resolve the number in the affirmative action clause. Earlier quantities
    # may describe passes to ignore, or other objects in the scene.
    options = []
    text = re.sub(r'\b(?:instead of|rather than)\b', ', not ', goal.lower())
    action = re.compile(r'\b(?:press|push|stop|tap|hit|halt|freeze)\b')
    text = re.sub(r'\bno\.', 'number', text)
    clauses = re.split(r'[,;.]|\b(?:but|and|then|until)\b|(?=\b(?:not|after|following)\b)', text)
    for clause in clauses:
        if re.search(r"\b(?:not|except|avoid|skip|ignore|don['’]t)\b", clause):
            continue
        tokens = re.findall(r'[a-z]+|\d+(?:st|nd|rd|th)?', clause)
        for i, word in enumerate(tokens):
            if word in values:
                if word == 'twenty' and i+1 < len(tokens) and values.get(tokens[i+1], 10) < 10:
                    continue
                tens = 20 if i and tokens[i-1] == 'twenty' else 0
                number, order = tens + values[word], word in ordinal
            elif word[0].isdigit():
                number, order = int(re.match(r'\d+', word)[0]), word[-1].isalpha()
            else:
                continue
            # Bind the quantity locally. A count of presses or buttons is
            # distinct from the ordinal of a pass, even in the same clause.
            before = tokens[i-1] if i else ''
            if before in ('number', 'no', 'twenty') and i >= 2:
                before = tokens[i-2]
            after = tokens[i+1] if i+1 < len(tokens) else ''
            events = ('pass', 'passes', 'visit', 'visits', 'arrival', 'crossing', 'crossings')
            event = after in events or before in events
            if not event and after in ('button', 'buttons', 'presses', 'taps', 'cube', 'cubes'):
                continue
            prefix = ' '.join(tokens[:i])
            follows_action = bool(action.search(prefix))
            if not event and not order and before in ('button', 'press', 'tap', 'push'):
                continue
            # A completed quantity is context for a subsequent stop. Scope it
            # to the text before the action, including unpunctuated requests.
            prerequisite = not follows_action and bool(re.search(
                r'\b(?:after|following|let|allow|wait|already|past|previous|once)\b', prefix))
            if not follows_action and re.search(r'\b(?:elapsed|completed|gone by|go by)\b', clause):
                prerequisite = True
            role = (not prerequisite, event or order, follows_action, order, event)
            options.append((role, number))
    if not options:
        return None
    priority = max(score for score, _ in options)
    best = {n for score, n in options if score == priority}
    return best.pop() if len(best) == 1 else None


def segment_distance(p, delta):
    fraction = -np.dot(p, delta) / max(np.dot(delta, delta), 1e-12)
    return np.linalg.norm(p + np.clip(fraction, 0, 1)*delta)


def approaching(p, velocity, previous_velocity, dt):
    # Measured from stroke onset to terminal feedback on the native arm.
    # Include half a sample to choose the closest discrete arrival time.
    horizon = .10 + .5*dt
    distance = np.linalg.norm(p)
    speed = np.linalg.norm(velocity)
    if -p @ velocity <= .55 * distance * speed:
        return False
    # Test a short chord and the current tangent. Only use the curvature
    # estimate when successive directions agree, as noisy centroids can
    # produce large spurious accelerations.
    mean = .5*(velocity + previous_velocity)
    trend = 2*velocity - previous_velocity
    pace = np.clip(np.linalg.norm(trend), speed, 1.25*speed)
    if distance > min(pace, 1.4*np.linalg.norm(mean))*horizon:
        return False
    directions = [velocity, mean]
    if velocity @ previous_velocity > .65*speed*np.linalg.norm(previous_velocity):
        directions.append(trend)
    return any(segment_distance(p, horizon*u) < CENTER for u in directions)


class PassCounter:
    """One count per traversal of the disk center, with a separate exit radius."""
    def __init__(self, ring, target):
        self.ring = ring
        self.target = target
        self.hits = []
        self.inside = False
        self.previous = None
        self.due = False
        self.missed = False

    def update(self, xy, now, dt):
        self.due = False
        if xy is None:
            return
        p = (xy - self.ring.center[:2]) / self.ring.radius
        distance = np.linalg.norm(p)
        approach = distance
        v = old_v = None
        if self.previous is not None:
            then, last, old_v = self.previous
            elapsed = now - then
            delta = p-last
            # Intersect a short observed chord even if the crossing itself
            # was hidden. For longer gaps require motion consistent with the
            # measured entry velocity, so we do not bridge unrelated passes.
            consistent = (old_v is not None and
                          np.linalg.norm(delta-elapsed*old_v) <= .5 + .35*np.linalg.norm(delta))
            if elapsed > 0 and (elapsed <= max(4.1*dt, .2) or consistent):
                approach = segment_distance(last, delta)
                v = delta/elapsed
                if elapsed > 4.1*dt:
                    # A long chord can supply historical evidence, but a
                    # fresh local velocity is needed to lead the stroke.
                    v = None
        self.previous = now, p, v
        if not self.inside and approach < CENTER:
            self.hits.append(now)
            self.inside = True
        if self.inside and distance > 1.25:
            self.inside = False
            self.missed = len(self.hits) >= self.target

        # Only measured traversals advance the count. Predict just the last
        # approach, and only while the cube is currently measured.
        if len(self.hits) - int(self.inside) == self.target - 1:
            self.due = distance < CENTER or (v is not None and approaching(
                p, v, old_v if old_v is not None else v, dt))


class Watch:
    def __init__(self, plane, cap, target):
        self.plane = plane
        self.cap = cap
        self.target = target
        self.counters = []
        self.pending = []
        self.reference = []
        self.history = []
        self.last_seen = None
        self.position = None
        self.velocity = None
        self.search_origin = []
        self.unmatched = []
        self.losses = 0

    @property
    def counter(self):
        # A second stationary pad can resemble a target. Preserve each count
        # independently until observed passes distinguish the candidates.
        active = [c for c in self.counters if not c.missed]
        if not active:
            return None
        def evidence(c):
            return len(c.hits), c.due, c.ring.banded
        strongest = max(map(evidence, active))
        tied = [c for c in active if evidence(c) == strongest]
        # Equal hypotheses can agree on the same physical action even
        # when their position estimates differ. Never merge visit totals.
        if len(tied) == 1 or all(c.due for c in tied):
            return max(tied, key=lambda c: c.ring.roundness)
        return None

    def associate(self, candidates, now, dt):
        """Use motion for association only. Return a measured top or abstain."""
        if not candidates:
            return None
        radius = self.template.radius
        if self.position is None:
            if len(candidates) == 1:
                return candidates[0]
        else:
            elapsed = now - self.last_seen
            if 0 < elapsed <= 4.1*dt:
                travel = np.zeros(2) if self.velocity is None else elapsed*self.velocity
                expected = self.position + travel
                gate = 2*(radius*elapsed/dt + np.linalg.norm(travel))
            else:
                # After loss, nearby measurements can still continue a slow
                # track. A lone, distant top needs independent motion evidence.
                expected = self.position
                gate = radius
            errors = [np.linalg.norm(p.center[:2]-expected) for p in candidates]
            order = np.argsort(errors)
            if errors[order[0]] <= gate and (
                    len(order) == 1 or errors[order[1]]-errors[order[0]] > .3*radius):
                return candidates[order[0]]
        # Retain the first unresolved observations across retries. Comparing
        # adjacent frames alone would lose slow, cumulative displacements.
        if not self.search_origin:
            self.search_origin = list(candidates)
            return None
        changing = [p for p in candidates if not any(same_place(p, q) for q in self.search_origin)]
        return changing[0] if len(changing) == 1 else None

    def measure(self, obs):
        now, dt = obs.ref.time_s, obs.control_dt
        observed = []
        for view in ('front', 'wrist'):
            scene = Surface(obs, self.plane, view)
            for obj in scene.tops(self.template, self.cap):
                if any(same_place(obj, other) for other in self.clutter):
                    continue
                if not any(obj.distance(p) < self.template.radius for p, _ in observed):
                    observed.append((obj, scene))
        # Associate the union, including a wrist-only continuation even when
        # the front has a seemingly unique candidate.
        match = self.associate([p for p, _ in observed], now, dt)
        cube = match.center[:2] if match is not None else None
        if cube is None:
            self.losses += 1
        else:
            self.search_origin.clear()
            extras = []
            for obj, source in observed:
                if obj is match:
                    scene = source
                    continue
                # Confirm clutter only when the tracked object has moved
                # appreciably while the extra top stayed at its original site.
                anchor, start = next(((p, q) for p, q in self.unmatched
                                      if same_place(obj, p)), (obj, match))
                if match.distance(start) > self.template.radius:
                    self.clutter.append(anchor)
                else:
                    extras.append((anchor, start))
            self.unmatched = extras
            self.velocity = None
            if self.last_seen is not None and 0 < now-self.last_seen <= 2.1*dt:
                self.velocity = (cube-self.position)/(now-self.last_seen)
            self.position, self.last_seen = cube, now
            # A pad may be visible before the actual ring clears. Continue
            # discovering stable disks until one has a measured traversal.
            if not any(c.hits for c in self.counters):
                for disk in scene.faces(self.cap):
                    if not disk_candidate(disk, match):
                        continue
                    if any(disk.distance(c.ring) < min(disk.radius, c.ring.radius)
                           for c in self.counters):
                        continue
                    if not any(same_place(disk, p) for p in self.reference):
                        self.reference.append(disk)
                        continue
                    counter = PassCounter(disk, self.target)
                    for sample in self.history:
                        counter.update(*sample)
                    self.counters.append(counter)
        sample = cube, obs.ref.time_s, obs.control_dt
        for counter in self.counters:
            counter.update(*sample)
        if not any(c.hits for c in self.counters):
            self.history.append(sample)
        else:
            self.history.clear()

    def __call__(self, obs):
        if self.counters:
            self.measure(obs)
            return
        # A ring partly covered at reset can be measured a few frames later.
        # Reprocess the initial observations in order at the learned height.
        self.pending.append(obs)
        # Fuse by world-space overlap at the same relief level. Either view
        # can contribute an object hidden from the other, regardless of count.
        faces = Surface(obs, self.plane).faces(self.cap)
        for obj in Surface(obs, self.plane, 'wrist').faces(self.cap):
            if not any(abs(obj.height-p.height) < 2*BAND and
                       obj.distance(p) < .5*(obj.radius+p.radius) for p in faces):
                faces.append(obj)
        result = separate(faces, self.reference)
        if result is not None:
            disks, self.template, self.clutter = result
            self.counters = [PassCounter(disk, self.target) for disk in disks]
            for frame in self.pending:
                self.measure(frame)
            self.pending.clear()


def press(ctx, counter, cap, hover, rpy, deadline):
    """One bounded stroke. Unload on a visual interruption before engagement."""
    down = np.r_[cap.center - [0, 0, .014], rpy, -1]
    up = np.r_[hover, rpy, -1]
    interrupted = False
    descent_ticks = 0
    # Allow a short reacquisition interval in addition to servo settling.
    limit = min(deadline, ctx.current.ref.step + 10)
    while ctx.current.ref.step < limit and not ctx.current.terminal:
        obs = ctx.current
        if not visible_cap(obs, cap):
            # The closed fingertips protrude about 8 mm. A TCP this low
            # indicates substantial depression. Do not issue a second press.
            if obs.tcp[2] <= cap.center[2] + .003:
                break
            interrupted = True
        elif not interrupted or (counter.due and not counter.missed):
            if descent_ticks >= 5:
                break
            ctx.act(down)
            descent_ticks += 1
            interrupted = False
            continue
        if counter.missed:
            break
        # Only retreat to the measured clearance during loss. Require both
        # fresh cap evidence and the same visit before resuming descent.
        ctx.act(up)


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    obs = ctx.current
    target = requested_pass(obs.goal)
    if not target:
        return {'summary': ctx.summary(), 'reason': 'uncertain instruction'}
    # Depth can be missing at reset. A cube exactly over the ring can also
    # look like a second actuator. Refresh both fits, retaining execution frames.
    # Allow up to one approach duration for visual recovery, reserving
    # the rest of the episode for staging, counting and the stroke.
    approach_ticks = 80
    search_ticks = min(approach_ticks, max(1, (obs.max_steps-obs.ref.step)//4))
    initial = []
    for _ in range(search_ticks):
        if initial:
            ctx.hold(1, gripper=-1)
        if ctx.current.terminal:
            return {'summary': ctx.summary()}
        initial.append(ctx.current)
        plane = ctx.perception.estimate_support(ctx.current)
        if plane is not None:
            cap = Surface(ctx.current, plane).button()
            if cap is None:
                cap = Surface(ctx.current, plane, 'wrist').button()
            if cap is not None:
                break
    else:
        return {'summary': ctx.summary(), 'reason': 'uncertain support or button'}
    watch = Watch(plane, cap, target)
    for frame in initial:
        watch(frame)
    detach = ctx.register_observer(watch)
    # Closed fingers extend below the TCP. Retain clearance while waiting,
    # then make one short vertical stroke without a second approach phase.
    hover = cap.center + [0, 0, .014]
    rpy = top_down()
    deadline = obs.max_steps
    start_press = None
    try:
        with ctx.control_deadline(deadline):
            ctx.move(hover, rpy, gripper=-1, tolerance_m=.003,
                     max_step_m=.04, max_ticks=approach_ticks)
            staged = ctx.current.ref.time_s
            while ctx.current.ref.step < deadline and not ctx.current.terminal:
                counter = watch.counter
                if watch.counters and all(c.missed for c in watch.counters):
                    break
                # Cadence can change between passes. Use the bounded visual
                # search allowance even after a sequence of short intervals.
                last = staged if watch.last_seen is None else watch.last_seen
                if ctx.current.ref.time_s - last > search_ticks*obs.control_dt:
                    break
                if (counter is not None and counter.due and np.linalg.norm(ctx.current.tcp[:3]-hover) < .005
                        and visible_cap(ctx.current, cap)):
                    start_press = ctx.current.ref.step
                    press(ctx, counter, cap, hover, rpy, deadline)
                    break
                ctx.act(np.r_[hover, rpy, -1])
    except EpisodeEnded:
        pass
    finally:
        detach()
    return {'summary': ctx.summary(), 'target': target, 'cap': cap.center.tolist(),
            'disk': watch.counter.ring.center.tolist() if watch.counter else None,
            'hits_s': watch.counter.hits if watch.counter else [],
            'missing': watch.losses, 'press_from': start_press}
