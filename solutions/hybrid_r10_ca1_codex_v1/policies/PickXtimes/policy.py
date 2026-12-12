"""Repeated, observed pick, lift, place and retreat transactions."""
import numpy as np
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded, SkillStatus
from poliact.control import press_contact
from poliact.perception.color import color_mask
from poliact.perception.geometry import top_down
from .vision import Ring, cube, button, cloud
from .language import instruction

ACTION_SPACE = 'joint_servo'


def contact_visible(obs, color, side):
    """Require cube surface between the fingers. Prefer the close wrist view."""
    for view in ('wrist', 'front'):
        cam = obs.cameras[view]
        p, _ = cloud(cam, color_mask(cam.rgb, color))
        offsets = p-obs.tcp[:3]
        near = np.linalg.norm(offsets[:, :2], axis=1) < .8*side
        above = (offsets[:, 2] > .12*side) & (offsets[:, 2] < .85*side)
        if np.count_nonzero(near & above) >= 10:
            return True
    return False


def limited(v, norm):
    return v * min(1., norm/max(np.linalg.norm(v), 1.e-9))


class Miss(RuntimeError):
    """A physically observed miss, safe to reacquire without counting."""


class Transfer:
    def __init__(self, ctx):
        self.ctx = ctx
        obs = ctx.current
        self.color, self.count = instruction(obs.goal)
        support = ctx.perception.estimate_support(obs)
        if support is None:
            raise NeedObservation('support not measured')
        self.floor = support['center'][2]
        self.source = cube(obs, self.floor, self.color)
        self.s = self.source.side
        self.aperture = obs.fingers_m.sum()
        self.stop = button(obs, self.floor)
        self.ring = Ring(obs, self.floor)
        self.last_xy = self.ring.measure(obs)
        if self.last_xy is None:
            self.last_xy = self.ring.center  # measured disk, only for clearing occlusion
        self.high = max(self.floor+3.7*self.s, self.stop[2]+self.aperture)
        self.completed = 0
        self.rpy = top_down(self.source.yaw)

    def move(self, xy, z, grip, tol=.004, step=.022):
        return self.ctx.move(np.r_[xy, z], self.rpy, gripper=grip, tolerance_m=tol,
                             max_step_m=step, max_ticks=90)

    def read_cube(self, near):
        return cube(self.ctx.current, self.floor, self.color, near, self.s, self.ring.height)

    def observe_open(self, measure):
        try:
            return measure()
        except NeedObservation:
            # Raise the empty hand to widen wrist coverage and clear occlusion.
            p = self.ctx.current.tcp[:3]
            self.move(p[:2], max(p[2]+self.s, self.high), 1)
            return measure()

    def check_empty(self, reason):
        obs = self.ctx.hold(2, -1)
        if obs.fingers_m.sum() >= .4*self.s:
            raise NeedObservation('uncertain grasp')
        self.move(obs.tcp[:2], self.high, -1)
        self.ctx.hold(7, 1)
        raise Miss(reason)

    def pick(self, attempt):
        ctx = self.ctx
        s = self.s
        self.rpy = top_down(self.source.yaw)
        self.move(self.source.center, self.high, 1)
        source = self.observe_open(lambda: self.read_cube(self.source.center))
        self.rpy = top_down(source.yaw)
        # Follow any drift during approach while still above the object.
        # Use the most recent observed top for the final descent even if the
        # support has not stopped moving.
        for _ in range(3):
            self.move(source.center, source.top + s, 1, .003)
            refined = self.observe_open(lambda: self.read_cube(source.center))
            if np.linalg.norm(refined.center-source.center) <= .2*s:
                break
            source = refined
            self.rpy = top_down(source.yaw)
        depth = min(.60, .48 + .05*attempt)*s
        grab_z = max(self.floor+.013, refined.top-depth)
        self.move(refined.center, grab_z, 1, .0025, .013)
        if not contact_visible(ctx.current, self.color, s):
            if not contact_visible(ctx.hold(2, 1), self.color, s):
                self.move(refined.center, self.high, 1)
                raise Miss('cube missing before close')
        ctx.hold(8, -1)
        self.move(refined.center, self.high, -1, step=.016)
        for probe in range(2):
            obs = ctx.current
            if .65*s < obs.fingers_m.sum() < min(1.4*s, self.aperture) and contact_visible(obs, self.color, s):
                return
            if obs.fingers_m.sum() < .4*s:
                self.check_empty('empty lift')
            if probe == 0:
                self.move(refined.center, self.high+.5*s, -1)
        raise NeedObservation('uncertain lift')

    def align(self):
        """Visual servo in free space. A fresh fit gates descent and release."""
        ctx = self.ctx
        goal_z = self.floor + self.ring.height + .70*self.s
        r = self.ring.radius
        prev = None
        speed = np.zeros(2)
        misses = 0
        for _ in range(130):
            obs = ctx.current
            if obs.fingers_m.sum() < .6*self.s:
                self.check_empty('slip in transit')
            xy = self.ring.measure(obs, self.last_xy if prev is not None else None)
            tcp = obs.tcp[:3]
            now = obs.ref.time_s
            if xy is None:
                # Clear the view above the work surface. No contact on memory.
                misses += 1
                # Coast laterally over short gaps without descending. On sustained
                # occlusion regain height before moving to the last sighting.
                if prev is not None and misses <= 2:
                    approach = self.last_xy + speed*(now - prev[0] + 2.9*obs.control_dt)
                    aim = np.r_[approach, tcp[2]]
                else:
                    approach = self.last_xy if tcp[2] >= self.high - .015 else tcp[:2]
                    height = self.high
                    if misses*obs.control_dt > .55:
                        # Widen the wrist footprint, then center its optical axis
                        # over the last measurement to see around the held cube.
                        height += self.aperture
                        if tcp[2] >= self.high:
                            wrist = obs.cameras['wrist'].camera_to_world[:2, 3]
                            approach = self.last_xy + tcp[:2]-wrist
                    aim = np.r_[approach, height]
                    prev = None
                    speed[:] = 0
            else:
                self.last_xy = xy
                misses = 0
                if prev is not None:
                    dt = max(now-prev[0], obs.control_dt)
                    speed = .5*speed + .5*limited((xy-prev[1])/dt, .30)
                delta = xy-tcp[:2]
                gap = np.linalg.norm(delta)
                if (prev is not None and gap < .32*r and abs(tcp[2]-goal_z) < .12*self.s
                        and contact_visible(obs, self.color, self.s)):
                    return
                prev = now, xy
                # In Original rollouts a tick moves about 40% of a Cartesian
                # increment. Reserve lateral speed throughout descent so a fast
                # ring cannot outrun the arm as the height error grows.
                z = goal_z if gap < .85*r else self.high
                lateral = limited(delta + speed*(2.9*obs.control_dt), .027)
                vertical = np.clip(z-tcp[2], -.018, .018)
                aim = tcp + np.r_[lateral, vertical]
            target = tcp + limited(aim-tcp, .030)
            ctx.act(np.r_[target, self.rpy, -1])
        raise NeedObservation('intercept limit')

    def landing(self, frames, at):
        """Find simultaneous cube and disk observations during release."""
        previous = None
        opening = []
        early = []
        pairs = []
        radius = self.ring.radius
        # Approximate the free fall time from the measured release height.
        # The hand can mask the cube until the first part of vertical retreat.
        drop = max(0., at[2]-self.floor-self.s/2)
        fall_time = np.sqrt(2*drop/9.81)
        for obs in frames:
            elapsed = obs.ref.time_s-frames[0].ref.time_s
            marker = self.ring.measure(obs, opening[-1] if opening else self.last_xy)
            if marker is not None:
                opening.append(marker)
                if elapsed <= fall_time+obs.control_dt:
                    early.append(marker)
            if obs.fingers_m.sum() <= self.s:
                continue
            try:
                c = cube(obs, self.floor, self.color, at[:2], self.s, self.ring.height)
            except NeedObservation:
                continue
            if (previous is not None and marker is not None
                    and abs(previous[0].top-c.top) < .06*self.s):
                # If the disk disappeared during opening, require synchronized
                # observations after the gap consistent with the release pose.
                old, old_marker = previous
                relative = c.center-marker
                fixed = all(np.linalg.norm(x-marker) < .2*radius for x in opening)
                anchor = early[0] if early else self.last_xy
                consistent = (old_marker is not None and
                              np.linalg.norm((old.center-old_marker)-relative) < .2*radius)
                together = consistent and np.linalg.norm((at[:2]-anchor)-relative) < .45*radius
                # Also examine the clear view at the end of retreat. A disk
                # moving away from a stationary cube is evidence of a miss,
                # even when it was invisible as the hand opened.
                missed = (old_marker is not None and np.linalg.norm(relative) > radius
                          and np.linalg.norm(old.center-old_marker) > radius)
                if elapsed <= fall_time+obs.control_dt or together or missed or (fixed and (early or consistent)):
                    pairs.append((c.center, marker))
                    # Check marginal landings across frames before deciding
                    # which side of the measured perimeter the center is on.
                    if len(pairs) >= 3 or (len(pairs) == 1 and np.linalg.norm(relative) < .75*radius):
                        break
            previous = c, marker
        if not pairs:
            return None
        pairs.sort(key=lambda pair:np.linalg.norm(pair[0]-pair[1]))
        return pairs[len(pairs)//2]

    def place(self):
        self.align()
        ctx = self.ctx
        at = ctx.current.tcp[:3].copy()
        start = len(ctx.exec_frames)
        ctx.hold(7, 1)
        if ctx.current.fingers_m.sum() < .92*self.aperture:
            ctx.hold(5, 1)
        obs = self.move(at[:2], self.high, 1, step=.017)
        event = self.landing(ctx.exec_frames[start:], at)
        clear = self.s + .5*(self.aperture-self.s)
        if obs.fingers_m.sum() < clear or obs.tcp[2]-at[2] < 2*self.s:
            raise NeedObservation('release or retreat incomplete')
        if event is None:
            # Seek additional synchronized pairs with the fingers clear.
            self.move(at[:2], self.high+self.s, 1)
            ctx.hold(3, 1)
            event = self.landing(ctx.exec_frames[start:], at)
            if event is None:
                raise NeedObservation('landing not observed')
        landed, marker = event
        offset = np.linalg.norm(landed-marker)
        if offset > self.ring.radius:
            raise Miss('cube landed outside the disk')
        self.completed += 1
        ctx.log('cycle', count=self.completed, offset_m=float(offset))

    def finish(self):
        ctx = self.ctx
        self.rpy = top_down(0.)
        for attempt in range(2):
            self.move(self.stop[:2], self.high + attempt*self.s, 1)
            cap = self.observe_open(lambda: button(ctx.current, self.floor, self.stop))
            start = len(ctx.exec_frames)
            try:
                result = press_contact(ctx, cap, hover_m=.065, close_ticks=7,
                                       max_ticks=85, button_id='stop')
                ctx.log('stop', outcome=result.reason)
                if result.status in (SkillStatus.VERIFIED, SkillStatus.TERMINAL) or result.data.get('latched'):
                    return
            except NeedObservation as err:
                ctx.log('press_preparation', reason=str(err))
            # Only a definite pre-contact failure is eligible. Preserve the
            # same once latch, and never repeat a possible physical press.
            if (ctx.current.terminal or ctx.current.steps_left < 30 or
                    any(f.tcp[2] <= cap[2]+.025 and np.linalg.norm(f.tcp[:2]-cap[:2]) < self.aperture
                        for f in ctx.exec_frames[start:])):
                return

    def run(self):
        ctx = self.ctx
        misses = 0
        while self.completed < self.count:
            if ctx.current.steps_left < 40*(self.count-self.completed)+18:
                raise NeedObservation('insufficient steps for remaining cycles')
            if self.completed or misses:
                self.source = self.observe_open(lambda: self.read_cube(None))
            try:
                self.pick(misses)
                self.place()
                misses = 0
            except Miss as err:
                misses += 1
                ctx.log('miss', reason=str(err), attempts=misses)
                if misses >= 4:
                    raise NeedObservation('cycle recovery limit')
        self.finish()


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    task = None
    try:
        with ctx.control_deadline(ctx.current.max_steps):
            # Public Panda finger travel is 40 mm per finger. Observe the
            # actual clear span with an open hand before sizing grasps.
            if min(ctx.current.fingers_m) < .039:
                ctx.hold(9, 1)
            try:
                task = Transfer(ctx)
            except NeedObservation:
                # Change wrist range and parallax for a second look. Stay in
                # free space between the measured table and initial vantage.
                plane = ctx.perception.estimate_support(ctx.current)
                if plane is not None:
                    pose = ctx.current.tcp.copy()
                    pose[:3] += .2*(plane['center']-pose[:3])
                    ctx.move(pose[:3], pose[3:], gripper=1, max_ticks=35)
                else:
                    ctx.hold(3, 1)
                task = Transfer(ctx)
            task.run()
        note = 'stop attempted'
    except (EpisodeEnded, NeedObservation) as err:
        note = str(err)
    return {'summary': ctx.summary(), 'cycles': task.completed if task else 0, 'note': note}
