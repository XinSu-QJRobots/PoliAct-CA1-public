"""Limited-rate joint-servo control with feedback and trial boundaries."""
import numpy as np
from poliact.contracts import NeedObservation
from .vision import wrap, angle, left


class NewTrial(Exception):
    pass


def fresh(measurement):
    """Briefly hold and sample new RGB-D frames on intermittent visibility loss."""
    def confirmed(arm, *args, **kwargs):
        for attempt in range(4):
            try:
                return measurement(arm, *args, **kwargs)
            except NeedObservation:
                if attempt == 3:
                    raise
                arm.wait(1+attempt)
    return confirmed


class Arm:
    def __init__(self, ctx, scene):
        self.ctx = ctx
        self.scene = scene
        self.trial = ctx.current.ref.trial
        self.home = ctx.current.tcp[:3].copy()
        self.grip = 1
        self.attempted = False
        self.yaw = self.frame.tcp[5]
        self.pitch = 0.

    @property
    def frame(self):
        return self.ctx.current

    @property
    def xyz(self):
        return self.frame.tcp[:3] - [0., 0., self.scene.table]

    def tick(self, xy, z, yaw, pitch=0.):
        self.command([*xy, self.scene.table+z, -np.pi, pitch, yaw, self.grip])

    def command(self, values, mode=None):
        if self.frame.max_steps and self.frame.ref.step >= self.frame.max_steps:
            raise NeedObservation('no control budget')
        last = self.frame
        self.ctx.act(values, mode=mode)
        # Some native resets leave the public step and trial counters continuous.
        home_jump = (np.linalg.norm(self.frame.tcp[:3]-last.tcp[:3]) > .14
                     and np.linalg.norm(self.frame.tcp[:3]-self.home) < .02
                     and self.frame.fingers_m.sum() > .07)
        if self.frame.ref.trial != self.trial or self.frame.ref.step < last.ref.step or home_jump:
            raise NewTrial

    def go(self, xy, z, yaw=None, pitch=None, *, speed=.013, turn=.055, tol=.002, settle=1):
        if yaw is not None:
            self.yaw = yaw
        if pitch is not None:
            self.pitch = pitch
        target = np.r_[xy, z]
        # Allow slow, heavily loaded motion while it continues to make progress.
        nominal = int(np.linalg.norm(target-self.xyz)/speed+abs(wrap(self.yaw-self.frame.tcp[5]))/turn)
        cap = 35 + 6*nominal
        best, stale = np.inf, 0
        for _ in range(cap):
            d = target-self.xyz
            da = wrap(self.yaw-self.frame.tcp[5])
            dp = self.pitch-self.frame.tcp[4]
            dist = np.linalg.norm(d)
            if dist < tol and abs(da) < .01 and abs(dp) < .01:
                break
            residual = dist+.08*(abs(da)+abs(dp))
            if residual < best-.0004:
                best, stale = residual, 0
            stale += 1
            if stale > 15:
                break
            n = max(1., dist/speed, abs(da)/turn, abs(dp)/min(turn, .028))
            p = self.xyz + d/n
            self.tick(p[:2], p[2], self.yaw-da*(1-1/n), self.pitch-dp*(1-1/n))
        for _ in range(settle):
            self.tick(xy, z, self.yaw, self.pitch)
        if np.linalg.norm(target-self.xyz) > max(.008, 2*tol) or abs(wrap(self.yaw-self.frame.tcp[5])) > .05:
            raise NeedObservation('motion stalled')

    def clamp(self, grip, ticks=9):
        self.grip = grip
        p = self.xyz
        for _ in range(ticks):
            self.tick(p[:2], p[2], self.yaw, self.pitch)

    @property
    def remaining(self):
        return self.frame.max_steps-self.frame.ref.step

    @property
    def loaded(self):
        return self.grip == -1 and .008 < self.frame.fingers_m.sum() < .077

    def withdraw(self):
        self.clamp(1)
        self.go(self.xyz[:2], max(.22, self.xyz[2]), pitch=0.)
        self.go(self.home[:2], self.home[2]-self.scene.table, 0.)

    def held(self):
        if not self.loaded:
            raise NeedObservation('empty or obstructed grasp')

    def grasp(self, xy, z, yaw, lift=.23, lift_speed=.006):
        self.go(xy, max(lift, z+.095), yaw, 0.)
        self.go(xy, z+.04)
        self.go(xy, z, speed=.005, settle=4)
        self.clamp(-1)
        self.held()
        self.go(xy, z+.045, speed=lift_speed)
        self.held()
        self.go(xy, lift)
        self.held()

    def wait(self, ticks):
        p = self.xyz
        for _ in range(ticks):
            self.tick(p[:2], p[2], self.yaw, self.pitch)


def simple(arm, kind):
    s = arm.scene
    d = s.travel
    if kind == 'carry':
        arm.grasp(s.cube, .019, wrap(s.yaw, np.pi/2), .15)
        arm.go(s.goal, .15)
        arm.go(s.goal, .031, speed=.007)
        arm.clamp(1)
        arm.go(s.goal, .12)
    elif kind == 'bar':
        bar = s.tool('bar')
        yaw = wrap(angle(left(d)), np.pi)
        along = np.array([np.cos(yaw), np.sin(yaw)])
        offset = .070*along
        arm.grasp(bar.grip-.052*bar.u*np.sign(np.cos(angle(bar.u))), .012, wrap(angle(bar.u), np.pi), .15)
        start = s.cube-.065*d-offset
        arm.go(start, .15, yaw)
        arm.go(start, .020)
        arm.go(s.goal-.032*d-offset, .020, speed=.006)
        arm.clamp(1)
    else:
        arm.go(s.cube-.064*d, .12, wrap(angle(d), np.pi))
        arm.clamp(-1)
        arm.go(s.cube-.064*d, .021)
        arm.go(s.goal-.033*d, .022, speed=.006)
        arm.clamp(1)
    arm.wait(20)
