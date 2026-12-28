"""Single-episode chocolate transfer, two measured pours, upright storage."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded
from poliact.control.visual_servo import tilt_pour_cycle
from .vision import (consensus, gaze, lid_support, lift_evidence,
                     propose, refine, support_height)

ACTION_SPACE = 'ee_pose'


class StopMotion(Exception):
    pass


def limit(v, magnitude):
    return v*min(1., magnitude/max(1e-8, np.linalg.norm(v)))


def down(yaw):
    return Rotation.from_euler('xyz', [np.pi, 0., yaw])


def near_yaw(angle, current):
    # A parallel-jaw grasp has pi symmetry.
    return current + (angle-current+np.pi/2) % np.pi - np.pi/2


class Cook:
    def __init__(self, ctx):
        self.ctx = ctx
        self.deadline = min(2480, (ctx.current.max_steps or 2500)-8)
        self.reset = self.tcp.copy()
        self.home = self.tcp[5]
        self.yaw = self.home
        self.floor = self.tcp[2]-.20  # survey range prior, refined from multiple views
        self.measured = False
        self.center = self.tcp[:2].copy()
        self.targets = {}
        self.seated = None
        self.held = None
        self.count = 0
        self.arc_started = False
        self.done = False
        self.log = []

    @property
    def tcp(self):
        return np.asarray(self.ctx.current.tcp, dtype=float)

    @property
    def step(self):
        return self.ctx.current.ref.step

    @property
    def gap(self):
        return float(np.abs(self.ctx.current.fingers_m).sum())

    @property
    def cameras(self):
        return self.ctx.current.cameras

    def event(self, what, *values):
        self.log.append([int(self.step), what]+[np.round(v, 4).tolist() for v in values])

    def act(self, xyz, orientation, grip):
        if self.step >= self.deadline:
            raise StopMotion()
        self.ctx.act(np.r_[xyz, orientation.as_euler('xyz'), grip])

    def go(self, xyz, grip=1, *, speed=.039, tol=.012, ticks=65, settle=1):
        goal = np.asarray(xyz, float)
        rotation = down(self.yaw)
        for _ in range(ticks):
            delta = goal-self.tcp[:3]
            start = Rotation.from_euler('xyz', self.tcp[3:])
            error = (rotation*start.inv()).as_rotvec()
            if np.linalg.norm(delta) < tol and np.linalg.norm(error) < .054:
                for _ in range(settle):
                    self.act(goal, rotation, grip)
                return True
            R = Rotation.from_rotvec(limit(error, .145))*start
            self.act(self.tcp[:3]+limit(delta, speed), R, grip)
        angle = (rotation*Rotation.from_euler('xyz', self.tcp[3:]).inv()).magnitude()
        return np.linalg.norm(goal-self.tcp[:3]) < 2*tol and angle < .07

    def clamp(self, grip, ticks=14):
        pos = self.tcp[:3].copy()
        for _ in range(ticks):
            self.act(pos, down(self.yaw), grip)

    def up(self, z, grip=1):
        return self.go(np.r_[self.tcp[:2], z], grip, speed=.028 if grip < 0 else .04)

    def hover(self, xy, height, grip=1):
        clear = self.floor + height
        if self.tcp[2] < clear-.014 and not self.up(clear, grip):
            return False
        return self.go(np.r_[xy, clear], grip, speed=.027 if grip < 0 else .042)

    def survey(self, kinds, extended=False):
        front = self.cameras['front']
        look = gaze(front, self.floor)
        if look is not None:
            self.center = self.reset[:2]+limit(look-self.reset[:2], .24)
        side = front.camera_to_world[:2,0].copy()
        side /= max(1e-6, np.linalg.norm(side))
        forward = np.array([-side[1],side[0]])
        self.yaw = self.home
        cameras = [front, self.cameras['wrist']]
        shifts = [(-.14,0), (0,0), (.14,0)]
        if extended:
            shifts += [(.12,-.13),(-.12,-.13),(-.12,.13),(.12,.13)]
            if 'rack' in kinds and ('rack' not in self.targets or self.targets['rack'].score < .35):
                # The wide rack can be outside all of the central wrist views.
                shifts += [(.39, .035),(-.39, .035)]
        for lateral, reach in shifts:
            desired = self.center+lateral*side+reach*forward
            field = gaze(self.cameras['wrist'], self.floor+.04)
            offset = limit(field-self.tcp[:2],.09) if field is not None else 0.
            self.hover(desired-offset, .305)
            cameras.append(self.cameras['wrist'])
        cameras.append(self.cameras['front'])
        height = support_height(cameras[1:-1], self.floor)
        if height is None and not self.measured:
            height = lid_support(cameras[1:], self.center, self.floor)
        if height is not None:
            self.floor = height
            self.measured = True
        self.event('survey', self.center, self.floor)
        for k in kinds:
            radius = .78 if k == 'rack' else .49
            options = [propose(c,k,self.center,self.floor,radius) for c in cameras]
            t = consensus(options)
            if t is not None:
                self.targets[k] = t
                self.event(k, t.xy, t.score, t.yaw, t.short, t.long)

    def zoom(self, kind, target):
        self.yaw = self.home
        views = []
        for shift in [-.052,.052,0.]:
            self.hover(target.xy + np.array([0.,shift]), .233)
            views.append(self.cameras['wrist'])
        t = refine(views,kind,target,self.floor)
        self.event('refine '+kind, t.xy, t.yaw, t.short, t.long, t.height)
        return t

    def visible_near(self, kind, xy, z, distance):
        groups = [propose(cam, kind, xy, z, .19) for cam in self.cameras.values()]
        best = consensus(groups, xy)
        return best if best is not None and np.linalg.norm(best.xy-xy) < distance else None

    def clear_hand(self, retreat=None):
        self.clamp(1)
        if self.gap < .065:
            self.go(self.tcp[:3]+[0,0,.009], 1, speed=.009, tol=.004)
            self.clamp(1, 9)
        self.held = None
        if retreat is None:
            self.up(self.floor+.26)
        else:
            self.go(retreat, 1, speed=.026)

    def pick(self, kind, trial):
        target = self.zoom(kind, self.targets[kind])
        if kind == 'box':
            # In this TCP frame the jaw closing direction is local x.
            yaw = target.yaw + np.pi/2 + [0.,.10,-.10,0.][trial%4]
            depth = np.clip(target.height*.51,.009,.014)
        else:
            yaw = self.home + [0.,.27,-.27,0.][trial%4]
            depth = np.clip(target.height*.58,.039,.045)
            if target.long > 1.85*target.short and target.height < .045:
                yaw, depth = target.yaw + np.pi/2, .029
        self.yaw = near_yaw(yaw,self.home)
        if not self.hover(target.xy, .19):
            return False
        above = np.r_[target.xy, self.floor+max(.10,depth+.063)]
        if not self.go(above,tol=.004,settle=3):
            return False
        grasp = np.r_[target.xy,self.floor+depth]
        self.go(grasp, speed=.014, tol=.003, ticks=46, settle=4)
        if np.linalg.norm(grasp-self.tcp[:3]) > .016:
            return False
        self.clamp(-1,17)
        gap = self.gap
        self.event('pinch '+kind, self.tcp, gap)
        if not .009 < gap < .079:
            return False
        pinch = self.tcp[:3].copy()
        lifted = self.go(np.r_[pinch[:2], self.floor+.146], -1, speed=.018, tol=.007)
        low_lift = self.tcp[:3].copy()
        check = lifted and lift_evidence(self.cameras, self.tcp, kind)
        self.event('lift '+kind, self.gap, int(check))
        if self.gap < max(.010, gap*.62) or not check:
            if self.gap > .01:
                self.go(grasp,-1,speed=.016,tol=.006)
            return False
        self.held = kind
        self.source = target.xy.copy()
        self.depth = depth
        self.min_gap = max(.01,gap*.64)
        if self.up(self.floor+.254, -1):
            return self.attached()
        # No lateral travel has occurred. Reverse the two measured lift
        # segments at this yaw, without requiring the unreachable clearance.
        if self.attached():
            self.go(low_lift, -1, speed=.018, tol=.006)
            if self.attached():
                self.go(pinch, -1, speed=.013, tol=.004, ticks=55)
                if np.linalg.norm(self.tcp[:3]-pinch) < .016:
                    self.clear_hand(retreat=low_lift)
                    self.event('reversed partial lift', self.gap)
        return False

    def attached(self):
        return self.held is not None and self.gap >= self.min_gap

    def release(self, xy, base):
        if not self.hover(xy,.25,-1) or not self.attached():
            return False
        bottom = self.floor+base+self.depth
        self.go(np.r_[xy,bottom+.066],-1,tol=.006,speed=.024)
        self.go(np.r_[xy,bottom+.006],-1,tol=.004,speed=.012,ticks=42,settle=3)
        self.event('setting '+self.held,self.tcp,self.gap)
        if np.linalg.norm(xy-self.tcp[:2]) > .026 or self.tcp[2] > bottom+.044:
            return False
        self.clear_hand()
        return self.gap > .058

    def recover(self):
        if self.held is None and self.gap > .065 and self.tcp[2] > self.floor+.12:
            return  # already reopened and backed out along the pickup path
        # A blocked transit can leave the object firmly in the fingers.
        # Lower it back onto its observed support before opening for a retry.
        if self.attached():
            if self.release(self.source, 0.):
                return
            if self.attached():
                self.clamp(-1, 12)
                raise StopMotion('blocked return')
        self.clear_hand()

    def pour(self):
        if self.seated is None or self.count == 2 or self.arc_started:
            return False
        xy = self.seated.xy
        if not self.hover(xy,.245,-1) or not self.attached():
            return False
        center = np.r_[xy,self.floor+.209]
        if not self.go(center,-1,tol=.006,settle=6):
            return False
        while self.count < 2:
            if self.step+175 >= self.deadline or not self.attached():
                return False
            self.arc_started = True
            result = tilt_pour_cycle(self.ctx,tilt_rad=1.26,tilt_axis='y',
                                     hold_tilt_ticks=10,upright_hold_ticks=13,
                                     num_pours=1,max_rot_step_rad=.092,gripper=-1)
            self.event('arc',self.tcp,self.gap,int(result.verified))
            upright = self.go(center,-1,tol=.006,settle=8)
            if not (result.verified and upright and self.attached()):
                return False  # uncertain tilt, never replay it
            self.count += 1
            self.arc_started = False
        self.clamp(-1,32)
        return self.attached()

    def store(self):
        if 'rack' not in self.targets:
            return False
        rack = self.targets['rack']
        axis = np.array([np.cos(rack.yaw), np.sin(rack.yaw)])
        slots = [rack.xy + sign*.24*rack.long*axis for sign in (-1,1)]
        slots.sort(key=lambda p: np.linalg.norm(p-self.reset[:2]))
        if not self.up(self.floor+.25, -1):
            return False
        # Close and open along the wider dimension of a single compartment.
        # Use the equivalent yaw toward the arm swing, rotating only about z.
        lateral = self.cameras['front'].camera_to_world[:2, 0]
        swing = np.sign((rack.xy-self.reset[:2]) @ lateral)
        self.yaw = near_yaw(rack.yaw+np.pi/2, self.home+swing*np.pi/4)
        if not self.go(self.tcp[:3].copy(), -1, ticks=95, settle=5):
            return False
        for xy in slots:
            if not self.attached():
                break
            if self.release(xy, .018):
                placed = self.visible_near('sauce', xy, self.floor+.018, .055)
                if placed is None:
                    # A tall wall or a fingertip can mask the lid.
                    self.hover(xy-.075*lateral*swing, .285)
                    placed = self.visible_near('sauce', xy, self.floor+.018, .055)
                self.event('rack check', xy, int(placed is not None))
                return placed is not None
        return False

    def run(self):
        objects = ['box','pan','sauce','rack']
        self.survey(objects)
        if not self.measured or any(k not in self.targets or self.targets[k].score < .35
                                    for k in objects):
            self.survey(objects, True)
        for trial in range(4):
            if self.step+550 >= self.deadline:
                return
            if trial:
                self.survey(['box','pan'],trial >= 2)
            if 'pan' not in self.targets or 'box' not in self.targets:
                continue
            pan = self.zoom('pan',self.targets['pan'])
            if self.pick('box', trial) and self.release(pan.xy,.016):
                self.seated = self.visible_near('box',pan.xy,self.floor+.016, .32*pan.short)
                if self.seated is None:
                    self.hover(pan.xy+[0,.085],.26)
                    self.seated = self.visible_near('box',pan.xy,self.floor+.016,.32*pan.short)
                if self.seated is not None:
                    self.event('seated', self.seated.xy)
                    break
            self.recover()
        if self.seated is None:
            return
        for trial in range(4):
            if self.step+265 >= self.deadline or self.arc_started:
                return
            if trial or 'sauce' not in self.targets or 'rack' not in self.targets:
                self.survey(['sauce','rack'], trial >= 2)
            if 'sauce' not in self.targets:
                continue
            if self.pick('sauce',trial):
                if self.count == 2 or self.pour():
                    self.done = self.store()
                    if self.done:
                        return
                if self.arc_started:
                    self.clamp(-1,32)
                    return
            self.recover()


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    cook = Cook(ctx)
    try:
        cook.run()
    except StopMotion as exc:
        cook.event(str(exc) or 'budget')
    except EpisodeEnded:
        # Native termination can interrupt the final upright hold. Do not
        # issue any further motion or claim a release in that case.
        return {'summary': ctx.summary(), 'tilts_started': cook.count + int(cook.arc_started),
                'stored': cook.done}
    return {'summary': ctx.summary(), 'events': str(cook.log),
            'tilts_started': cook.count + int(cook.arc_started), 'stored': cook.done}
