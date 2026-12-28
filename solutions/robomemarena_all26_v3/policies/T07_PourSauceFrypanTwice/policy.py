"""Upright pick, counted wrist arcs over the basin, then vertical rack insertion."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded
from . import vision as v

ACTION_SPACE = 'ee_pose'
OPEN, CLOSE = 1, -1


def upright(yaw):
    return R.from_euler('xyz', [np.pi, 0., yaw])


def gap(obs):
    return float(np.sum(np.abs(obs.fingers_m)))


class PourTask:
    def __init__(self, ctx):
        self.ctx = ctx
        start = np.array(self.obs.tcp)
        self.home = start[:3].copy()
        self.anchor = start[:2].copy()
        self.yaw = start[5]
        self.down = upright(self.yaw)
        self.steps = 0
        self.count = 0
        self.picked = False
        self.pan = self.rack = self.source = None
        self.slots = []
        self.blocked = []
        self.table = start[2] - .24  # provisional range until stereo measurements
        self.events = []

    @property
    def obs(self):
        return self.ctx.current

    @property
    def pos(self):
        return np.array(self.obs.tcp[:3])

    @property
    def rot(self):
        return R.from_euler('xyz', self.obs.tcp[3:6])

    def camera(self, name='wrist'):
        return self.obs.cameras[name]

    def tick(self, point, attitude, grip, linear=.035, angular=.105):
        delta = point-self.pos
        xyz = self.pos + delta*min(1., linear/max(1e-8, np.linalg.norm(delta)))
        error = (attitude*self.rot.inv()).as_rotvec()
        inc = error * min(1., angular/max(np.linalg.norm(error), 1e-8))
        goal = R.from_rotvec(inc)*self.rot
        self.ctx.act(np.r_[xyz, goal.as_euler('xyz'), grip].tolist())
        self.steps += 1

    def move(self, point, grip=OPEN, *, tol=.009, speed=.036, settle=2, limit=92, attitude=None):
        point = np.asarray(point, dtype=float)
        attitude = self.down if attitude is None else attitude
        for i in range(limit):
            if (np.linalg.norm(point-self.pos) < tol and (attitude*self.rot.inv()).magnitude() < .055):
                break
            if self.picked and gap(self.obs) < .009:
                self.picked = False
                return False
            self.tick(point, attitude, grip, speed)
        for _ in range(settle):
            self.tick(point, attitude, grip, speed)
        return np.linalg.norm(point-self.pos) < max(tol*1.7, .008)

    def survey(self):
        views = [self.camera('front'), self.camera()]
        for offset in (None, [.07, -.16], [.07, .16], [-.10, 0.]):
            if offset is not None:
                self.move(np.r_[self.anchor+offset, self.home[2]+.085], tol=.014, speed=.043)
                views = [self.camera('front'), self.camera()] + views
            z, source, pan, slots = v.survey(views, self.table, self.anchor)
            self.table, self.source, self.pan = z, source, pan
            if slots:
                self.slots = slots
                self.rack = slots[0]
            if self.source is not None and self.pan is not None and len(self.slots) >= 2:
                break
        if self.pan is not None and len(self.slots) < 2:
            self.search_rack()

    def search_rack(self):
        """Look across the far side of the basin when the rack is clipped."""
        grip = CLOSE if self.picked else OPEN
        high = self.table+.30
        along = self.pan-self.anchor
        along = along/max(.01, np.linalg.norm(along))
        across = np.array([-along[1], along[0]])
        if not self.move(np.r_[self.pos[:2], high], grip, speed=.024, tol=.014):
            return
        for offset in (.18, -.18, 0.):
            if self.steps > 2050 or (grip == CLOSE and not self.picked):
                break
            xy = self.pan + .14*along + offset*across
            self.move(np.r_[xy, high], grip, speed=.024, tol=.012, limit=70)
            fresh = v.drainer([self.camera(), self.camera('front')], self.table, self.anchor)
            for slot in fresh:
                if all(np.linalg.norm(slot[:2]-s[:2]) > .05 for s in self.slots):
                    self.slots.append(slot)
            if len(self.available_slots()) >= 2:
                break
        if self.slots and self.rack is None:
            self.rack = self.slots[0]

    def available_slots(self):
        return [s for s in self.slots if all(np.linalg.norm(s[:2]-b[:2]) > .05 for b in self.blocked)]

    def label_at_tool(self):
        return any(v.near_label(self.camera(name), self.pos) for name in ('front', 'wrist'))

    def hover(self, xy):
        high = self.table + .255
        if self.pos[2] < high-.01:
            self.move(np.r_[self.pos[:2], high])
        self.move(np.r_[xy, high], tol=.008)

    def recover(self, attempt):
        # A missed image check need not mean that the can fell. Put a
        # potentially held can back down before re-opening and re-centering.
        if self.picked and gap(self.obs) > .024:
            clearance = self.table+.226
            if self.pos[2] > self.table+.12:
                self.move(np.r_[self.pos[:2], clearance], CLOSE, speed=.018)
                if self.picked and self.pos[2] >= clearance-.02:
                    self.move(np.r_[self.source[:2], clearance], CLOSE, speed=.022)
            if self.picked and np.linalg.norm(self.pos[:2]-self.source[:2]) < .018:
                self.move(self.source+[0., 0., .006], CLOSE, speed=.014)
            if self.picked and self.pos[2] > self.table+.09:
                return False
        self.picked = False
        self.move(self.pos, OPEN, settle=12, limit=0)
        if gap(self.obs) < .05:
            self.move(self.pos+[0., 0., .012], OPEN, speed=.009, settle=8)
        self.move(np.r_[self.pos[:2], max(self.table+.26, self.pos[2])])
        self.down = upright(self.yaw + (.38 if attempt % 2 else -.38))
        views = [self.camera(), self.camera('front')]
        for delta in ([.075, .05], [-.075, -.07]):
            estimate = v.locate(views, self.table, self.anchor)
            xy = self.pos[:2] if estimate is None else estimate[:2]
            self.hover(xy+delta)
            views.extend([self.camera(), self.camera('front')])
        self.source = v.locate(views, self.table, self.anchor)
        return True

    def pick(self):
        self.hover(self.source[:2])
        for height in (.211, .165):
            self.source = v.refine(self.camera(), self.source)
            self.move(np.r_[self.source[:2], self.table+height], tol=.0045, speed=.023)
        self.source = v.refine(self.camera(), self.source)
        self.move(self.source, tol=.003, speed=.012, limit=54, settle=4)
        if np.linalg.norm(self.pos-self.source) > .022:
            return False
        self.move(self.source, CLOSE, limit=0, settle=15)
        if gap(self.obs) < .014:
            return False
        self.picked = True
        self.grasp_height = self.pos[2]-self.table
        lift = np.r_[self.pos[:2], self.table+.226]
        self.move(lift, CLOSE, speed=.017, settle=5)
        self.picked = self.picked and .014 < gap(self.obs) < .076
        return self.picked and self.pos[2] > self.table+.198 and self.label_at_tool()

    def pours(self):
        high = np.r_[self.pan, self.table+.226]
        if not self.move(high, CLOSE, speed=.023, tol=.012) or not self.picked:
            return False
        point = high - [0., 0., .044]
        if not self.move(point, CLOSE, tol=.007, speed=.016, settle=5) or not self.label_at_tool():
            return False
        # Rotate perpendicular to the jaw separation, with the wrist moving
        # inwards. Only a distinct excursion with an upright reset counts.
        sign = 1 if self.down.apply([1.,0.,0.])[:2] @ (self.pan-self.anchor) > 0 else -1
        tilted = self.down*R.from_rotvec([0., sign*1.105, 0.])

        def turn(target, increment):
            # Counter lateral deviation induced by wrist acceleration. The
            # Cartesian correction remains bounded even at the reversal.
            self.tick(point + .35*(point-self.pos), target, CLOSE, .036, increment)

        while self.count < 2:
            # The fixed impedance wrist moves about a quarter of the commanded
            # angle per tick. Reverse promptly after a distinct, verified apex.
            for _ in range(55):
                if (tilted*self.rot.inv()).magnitude() < .063:
                    break
                turn(tilted, .245)
            for _ in range(2):
                turn(tilted, .14)
            valid = ((tilted*self.rot.inv()).magnitude() < .09 and gap(self.obs) > .014
                     and np.linalg.norm(point-self.pos) < .06)
            if valid:
                self.count += 1
                self.events.append('tilted')
            for _ in range(50):
                if (self.down*self.rot.inv()).magnitude() < .045:
                    break
                turn(self.down, .40)
            returned = (self.down*self.rot.inv()).magnitude() < .08
            if returned:
                self.events.append('upright')
            self.move(point, CLOSE, settle=16, limit=0)
            if not valid or not returned or (self.down*self.rot.inv()).magnitude() > .08:
                self.events.append('uncertain arc')
                return False
            if gap(self.obs) < .014:
                # A completed pour stays counted even if the grasp is lost
                # during the upright pause. Reacquire for the remaining work.
                self.picked = False
                self.events.append('slipped after return')
                return False
        return True

    def place(self):
        high = self.table + .235
        self.move(np.r_[self.pos[:2], high], CLOSE, speed=.016)
        if not self.picked or self.pos[2] < high-.03:
            return False
        # Keep the lid up while aligning the fingers with the deep dimension
        # of the rack openings. Retain the confirmed grasp through occlusion.
        # The parallel jaws are invariant to a half turn.
        yaw = self.rack[2] + np.pi*round((self.yaw + np.pi/2 - self.rack[2])/np.pi)
        self.down = upright(yaw)
        goal = np.r_[self.rack[:2], high]
        if not self.move(goal, CLOSE, speed=.020, tol=.009) or not self.picked:
            return False
        if not self.label_at_tool() and gap(self.obs) < .024:
            return False
        if (self.down*self.rot.inv()).magnitude() > .09:
            return False
        self.move(np.r_[self.rack[:2], self.table+v.RIM_HEIGHT], CLOSE, speed=.016, tol=.005)
        if not self.picked:
            return False
        seat = np.r_[self.rack[:2], self.table+self.grasp_height+.016]
        # A slow final approach also handles a raised rack floor.
        prev = self.pos.copy()
        for i in range(48):
            if self.pos[2] <= seat[2]+.004:
                break
            self.tick(seat, self.down, CLOSE, .010)
            if i % 5 == 4:
                if prev[2]-self.pos[2] < .0015:
                    break
                prev = self.pos.copy()
        self.picked = False
        release = self.pos.copy()
        self.move(release, OPEN, settle=14, limit=0)
        if gap(self.obs) < .052:
            self.move(release+[0., 0., .009], OPEN, speed=.006, settle=10)
        self.move(np.r_[release[:2], high], OPEN, speed=.016, settle=8)
        return gap(self.obs) > .05 and any(v.near_label(self.camera(n), seat, .065) for n in ('front', 'wrist'))

    def run(self):
        self.survey()
        if self.pan is None:
            return 'pan not identified'
        for attempt in range(4):
            if self.steps > 1810:
                break
            if attempt or self.source is None:
                if not self.recover(attempt):
                    return 'unable to set down safely'
                # After a slip, open and rise clear in recover() before
                # surveying a missing alternative with an empty gripper.
                if self.count == 2 and self.blocked and not self.available_slots():
                    self.search_rack()
            if self.source is None or not self.pick():
                self.events.append('reacquire')
                continue
            if self.count < 2 and not self.pours():
                if 'uncertain arc' in self.events:
                    return 'arc incomplete'
                self.events.append('transfer interrupted')
                continue
            # Each iteration consumes a distinct opening or one fresh survey.
            surveyed = False
            while self.picked and self.steps <= 2180:
                options = self.available_slots()
                if not options:
                    if surveyed:
                        break
                    surveyed = True
                    self.search_rack()
                    continue
                self.rack = options[0]
                if self.place():
                    return 'seated'
                # Preserve failed targets across both regrasp and resurvey,
                # including a slip at the rim or an unconfirmed release.
                self.blocked.append(self.rack.copy())
                if not self.picked or gap(self.obs) < .014:
                    self.picked = False
                else:
                    self.events.append('opening unreachable')
            if self.picked:
                return 'no reachable opening'
            self.events.append('verify placement')
        return 'recovery limit'


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    task = PourTask(ctx)
    try:
        with ctx.control_deadline(2450):
            result = task.run()
    except EpisodeEnded as end:
        # Some environments terminate on the pours, before rack transfer.
        result = f'episode ended ({end})'
    return {'summary': ctx.summary(), 'result': result, 'pours': task.count, 'events': task.events,
            'table': float(task.table), 'estimates': [None if x is None else x.tolist()
                                                     for x in (task.source, task.pan, task.rack)]}
