"""Tabletop survey, upright pickup, counted pouring, and rack insertion."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded, NeedObservation, SkillStatus
from poliact.control.visual_servo import descend_until_contact, tilt_pour_cycle
from .vision import surface_height, survey, select, candidates, carton_visible

ACTION_SPACE = 'ee_pose'


def down(yaw):
    return np.array([np.pi, 0., yaw])


def closest_yaw(yaw, reference, period=np.pi):
    return reference + (yaw-reference + period/2) % period - period/2


def level(rpy):
    return -Rotation.from_euler('xyz', rpy).as_matrix()[2, 2] > np.cos(.095)


class Transfer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.home = ctx.current.tcp.copy()
        self.center = self.home[:2]
        self.rpy = down(self.home[5])
        self.pours = 0
        # Spend a tilt before sending any part of its trajectory. A failure
        # during the arc can leave the amount dispensed unknowable forever.
        self.tilts_started = 0
        self.attached = False
        self.seated = False
        self.targets = {}
        self.grasp_height = .100
        self.last_loss = None
        self.sweeps = 0

    @property
    def obs(self):
        return self.ctx.current

    @property
    def gap(self):
        return float(np.abs(self.obs.fingers_m).sum())

    def go(self, xyz, grip, fine=False, limit=65, pace=None):
        tol = .0035 if fine else .011
        try:
            self.ctx.move(xyz, self.rpy, gripper=grip, max_step_m=pace or (.013 if fine else .038),
                          tolerance_m=tol, rotation_tolerance_rad=.045, max_ticks=limit)
        except NeedObservation:
            pass
        return np.linalg.norm(self.obs.tcp[:3]-xyz) < tol*1.6 and level(self.obs.tcp[3:])

    def vertical(self, z, grip, **kwargs):
        return self.go(np.r_[self.obs.tcp[:2], z], grip, **kwargs)

    def collect(self):
        """Clear the view and remember the two destinations before grasping."""
        views = [(self.obs.cameras['front'], False)]
        wrist = []
        offsets = np.array([[0., 0.], [0., .13], [0., -.15], [.135, 0.], [-.125, .04]])
        if self.sweeps:
            offsets = offsets @ Rotation.from_euler('z', .85*self.sweeps).as_matrix()[:2,:2]
        self.sweeps += 1
        positions = list(self.center + offsets)
        if self.last_loss is not None:
            positions.insert(0, self.last_loss)
        for xy in positions:
            self.go(np.r_[xy, self.clearance], 1)
            self.ctx.hold(2, 1)
            wrist.append(self.obs.cameras['wrist'])
            views.extend([(wrist[-1], True), (self.obs.cameras['front'], False)])
            if len(wrist) < 3:
                continue
            if len(wrist) == 3 and not self.targets:
                self.floor = surface_height(views, self.floor)
                self.clearance = self.floor+.291
            scene = survey(views, self.center, self.floor)
            if all(p is not None and p.score > .12 for p in scene.values()):
                break
        for k, p in scene.items():
            if p is not None and (k == 'milk' or k not in self.targets):
                self.targets[k] = p
        self.ctx.log('survey', support=self.floor, locations={k:p.xy.tolist() for k,p in self.targets.items()})
        # Lifting the carton may be the only way to see the rim behind it.
        return 'milk' in self.targets

    def refine(self, kind):
        p = self.targets[kind]
        self.go(np.r_[p.xy, self.clearance], 1)
        self.ctx.hold(2, 1)
        fits = list(candidates(self.obs.cameras['wrist'], self.center, self.floor, True, kind))
        estimate = select(fits, near=p.xy)
        if estimate is not None:
            self.targets[kind] = estimate
        return self.targets[kind]

    def in_hand(self):
        if self.gap < .019:
            self.attached = False
            return False
        probe = self.obs.tcp[:3] - [0., 0., .059]
        self.attached = any(carton_visible(self.obs.cameras[name], probe) for name in ('front', 'wrist'))
        return self.attached

    def stabilize(self):
        """Correct wrist drift at fixed position, without another pour arc."""
        if self.gap < .019:
            self.attached = False
            return False
        if level(self.obs.tcp[3:]):
            return True
        xyz = self.obs.tcp[:3].copy()
        for _ in range(2):
            for _ in range(10):
                self.ctx.act(np.r_[xyz, self.rpy, -1.])
            if not self.in_hand():
                return False
            if level(self.obs.tcp[3:]):
                return True
        return False

    def uncover(self, kind, retry):
        """Observe the area hidden by the carton, then move it aside at clearance."""
        if kind in self.targets:
            return True
        if not self.vertical(self.clearance, -1, pace=.02):
            return False
        pool = []
        baseline = .14 + .03*retry
        for delta in (None, (0., baseline), (0., -baseline), (-baseline, 0.)):
            if delta is not None:
                self.go(np.r_[self.center+delta, self.clearance], -1, pace=.022)
            if not self.in_hand():
                return False
            for name in ('front', 'wrist'):
                pool.extend(candidates(self.obs.cameras[name], self.center, self.floor, name=='wrist', kind))
            found = select(pool)
            if found is not None and found.score > .45:
                break
        if found is None:
            return False
        self.targets[kind] = found
        return True

    def open_and_rise(self):
        self.ctx.hold(14, 1)
        if self.gap < .066:
            self.vertical(self.obs.tcp[2]+.008, 1, fine=True)
            self.ctx.hold(10, 1)
        self.attached = False
        self.vertical(self.clearance, 1)

    def pick(self, retry):
        p = self.refine('milk')
        # The carton footprint is nearly square. Align the jaw line with
        # a side normal, so the wrist can tilt back over the arm base.
        yaw = closest_yaw(p.yaw, np.pi, np.pi/2)
        if retry:
            yaw -= np.pi/2
        self.rpy = down(yaw)
        if not self.go(np.r_[p.xy, self.floor+.232], 1, fine=True):
            return False
        p2 = select(list(candidates(self.obs.cameras['wrist'], self.center, self.floor, True, 'milk')), p.xy)
        if p2 is not None and np.linalg.norm(p2.xy-p.xy) < .035:
            p = p2
        self.targets['milk'] = p
        if not self.go(np.r_[p.xy, self.floor+.205], 1, True):
            return False
        descend_until_contact(self.ctx, self.floor+self.grasp_height, rpy=self.rpy, gripper=1, step_z_m=.011)
        self.ctx.hold(17, -1)
        if self.gap < .019 or self.obs.tcp[2] > self.floor+.175:
            return False
        self.grasp_height = float(self.obs.tcp[2]-self.floor)
        self.vertical(self.obs.tcp[2]+.055, -1, fine=True)
        if not self.in_hand():
            return False
        if not self.vertical(self.clearance, -1, pace=.022):
            return False
        return self.in_hand()

    def pour(self):
        mug = self.targets['mug']
        if self.tilts_started != self.pours:
            return False
        transit = np.r_[mug.xy, self.clearance]
        if not self.go(transit, -1, pace=.024):
            if not self.in_hand() or not self.go(transit, -1, pace=.015):
                return False
        above = np.r_[mug.xy, self.floor+self.grasp_height+.167]
        if not self.go(above, -1, True):
            above[2] += .012
            if not self.in_hand() or not self.go(above, -1, True):
                return False
        # Bend toward the middle of the surveyed workspace to preserve arm reach.
        jaws = np.array([np.cos(self.rpy[2]), np.sin(self.rpy[2])])
        sign = 1 if jaws @ (mug.xy-self.center) > 0 else -1
        while self.tilts_started < 2:
            # Reacquire the same absolute upright pose for both arcs. Small
            # residuals after reversing the wrist must not accumulate.
            for _ in range(12):
                self.ctx.act(np.r_[above, self.rpy, -1.])
            if not self.in_hand() or not level(self.obs.tcp[3:]):
                return False
            self.tilts_started += 1
            result = tilt_pour_cycle(self.ctx, tilt_rad=sign*1.05, tilt_axis='y', num_pours=1, hold_tilt_ticks=9,
                                     upright_hold_ticks=16, max_rot_step_rad=.071, gripper=-1)
            if result.status != SkillStatus.VERIFIED:
                self.go(self.obs.tcp[:3].copy(), -1, True)
                # An ambiguous excursion is never repeated.
                self.ctx.log('uncertain_cycle', reason=result.reason)
                self.attached = self.gap > .019
                return False
            self.pours += 1
            self.ctx.log('upright', count=self.pours)
            if not self.in_hand() or not self.stabilize():
                return False
        for _ in range(32):
            self.ctx.act(np.r_[above, self.rpy, -1.])
        return self.in_hand() and self.stabilize()

    def place(self):
        if not self.vertical(self.clearance, -1, pace=.022):
            return False
        bays = self.targets['rack'].bays()
        for bay in sorted(bays, key=lambda xy: np.linalg.norm(xy-self.center)):
            if not self.go(np.r_[bay, self.clearance], -1, pace=.023):
                continue
            if not self.in_hand():
                return False
            z = self.floor+self.grasp_height
            if not self.go(np.r_[bay, z+.094], -1, True):
                self.vertical(self.clearance, -1)
                continue
            descend_until_contact(self.ctx, z+.015, rpy=self.rpy, gripper=-1, step_z_m=.008)
            if self.obs.tcp[2] > z+.059:
                self.vertical(self.clearance, -1, pace=.017)
                continue
            self.open_and_rise()
            self.ctx.hold(8, 1)
            self.seated = self.gap > .064 and any(carton_visible(self.obs.cameras[n], np.r_[bay, self.floor+.121])
                                                   for n in ('front', 'wrist'))
            return self.seated
        return False

    def advance(self):
        """Retry each operation while attached. A loss always returns to pickup."""
        for kind, operation in (('mug', self.pour), ('rack', self.place)):
            if kind == 'mug' and self.pours == 2:
                continue
            for retry in range(3):
                if not self.attached or self.obs.ref.step > 2230:
                    return False
                if not self.stabilize() or not self.uncover(kind, retry):
                    continue
                if operation():
                    break
                if self.tilts_started != self.pours:
                    return False
                if not self.attached or not self.in_hand():
                    return False
                if kind == 'mug' and self.pours == 2:
                    # Both returns were verified. Recover residual drift in
                    # the rack approach without resubmitting a tilt.
                    break
            else:
                return False
        return self.seated

    def lower_at_source(self):
        """Allow a different grasp after exhausting held approach retries."""
        if not self.stabilize() or not self.vertical(self.clearance, -1, pace=.018):
            return False
        source = self.targets['milk'].xy
        if not self.go(np.r_[source, self.clearance], -1, pace=.022):
            return False
        if not self.in_hand():
            return False
        pickup = self.floor + self.grasp_height
        if not self.go(np.r_[source, pickup+.083], -1, True):
            return False
        descend_until_contact(self.ctx, pickup+.004, rpy=self.rpy, gripper=-1, step_z_m=.009)
        return self.obs.tcp[2] < pickup+.023

    def run(self):
        # Provisional survey height from the reset hand clearance.
        self.floor = self.home[2]-.24
        self.clearance = self.floor+.343
        self.vertical(self.clearance, 1)
        for attempt in range(3):
            if self.obs.ref.step > 1880 + 90*self.pours:
                break
            if not self.collect():
                continue
            if not attempt:
                if 'rack' in self.targets and self.targets['rack'].score < .35:
                    self.refine('rack')
                if 'mug' in self.targets and self.targets['mug'].score < .75:
                    self.refine('mug')
            if self.pick(attempt) and self.advance():
                return
            if self.tilts_started != self.pours:
                self.ctx.hold(32, -1 if self.attached else 1)
                return
            if self.attached:
                lowered = self.lower_at_source()
                if not lowered and self.in_hand():
                    # Opening at height would drop a still-held carton.
                    return
            self.last_loss = self.obs.tcp[:2].copy()
            self.open_and_rise()
            self.targets.pop('milk', None)
            self.rpy = down(self.home[5])


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    job = Transfer(ctx)
    try:
        with ctx.control_deadline(2420):
            job.run()
    except NeedObservation as error:
        ctx.log('motion_bound', reason=str(error))
    except EpisodeEnded:
        # A terminal observation ends control, even during the final dwell.
        pass
    return {'summary': ctx.summary(), 'arcs_started': job.tilts_started,
            'upright_holds_verified': job.pours, 'seated': job.seated}
