"""Locate and pick up the wine bottle, then count two upright-to-upright arcs."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded
from poliact.perception.rgb_geometry import diff_change_mask, intersect_horizontal_plane
from .vision import View, locate_bottle, locate_mug, attached, fallen_candidate, unit, MUG_HEIGHT

ACTION_SPACE = 'ee_pose'
UP = np.array([0., 0., 1.])


def tilt(axis, angle, base):
    return (Rotation.from_rotvec(angle*axis) * Rotation.from_euler('xyz', base)).as_euler('xyz')


def closer_yaw(angle, current):
    return current + (angle-current + np.pi/2) % np.pi - np.pi/2


class PourTask:
    def __init__(self, ctx):
        self.ctx = ctx
        self.home = self.pos.copy()
        self.down = np.array([np.pi, 0., self.pose[5]])
        self.sky = self.home[2] + .195
        self.mug = None
        self.bottle = None
        self.cycles = 0
        self.gripping = False
        self.peak = 0.

    @property
    def pose(self):
        return np.asarray(self.ctx.current.tcp)

    @property
    def pos(self):
        return self.pose[:3]

    @property
    def width(self):
        return np.sum(np.abs(self.ctx.current.fingers_m))

    @property
    def step(self):
        return self.ctx.current.ref.step

    def see(self, name='front'):
        return View(self.ctx.current.cameras[name])

    def stay(self, target, rpy, grip, ticks):
        cmd = np.r_[target,rpy,grip]
        for _ in range(ticks):
            self.ctx.act(cmd.copy())

    def go(self, target, rpy, grip, *, speed=.041, tol=.012, rate=.14,
           angle_tol=.065, limit=None, monitor=False):
        # Servo in SE(3) using measured progress, including across Euler wraps.
        target = np.asarray(target)
        goal = Rotation.from_euler('xyz', rpy)
        if limit is None:
            limit = 30 + int(8*np.linalg.norm(target-self.pos)/speed)
        stalled = 0
        best = np.inf
        for _ in range(limit):
            cur = Rotation.from_euler('xyz', self.pose[3:])
            rot = (goal * cur.inv()).as_rotvec()
            angle = np.linalg.norm(rot)
            delta = target - self.pos
            dist = np.linalg.norm(delta)
            if monitor and self.width < .006:
                self.gripping = False
                return False
            if dist < tol and angle < angle_tol:
                return True
            err = dist + .1*angle
            if err < best-.00045:
                best, stalled = err, 0
            else:
                stalled += 1
            if stalled > 14:
                break
            xyz = self.pos + delta*min(1., speed/max(dist,1e-6))
            move = Rotation.from_rotvec(rot*min(1.,rate/max(angle,1e-6))) * cur
            self.ctx.act(np.r_[xyz,move.as_euler('xyz'),grip])
        return False

    def rise(self):
        p = self.pos.copy()
        p[2] = max(self.sky,p[2])
        self.go(p,self.down,1)
        self.stay(self.pos.copy(),self.down,1,2)

    def survey(self, retry):
        self.rise()
        front = self.see()
        wrist_views = [self.see('wrist')]
        support = self.mug[2]-MUG_HEIGHT if self.mug is not None else None
        rough = locate_bottle(front,wrist_views,self.home[2],support=support)
        # Parallax about the image cue. Include a clear view of the table
        # when the initial arm posture hides the neck or the mug.
        right = front.right
        centre = self.home.copy()
        if rough is not None:
            d = rough.top - centre
            centre[:2] += d[:2] * min(1., .33/max(1e-6,np.linalg.norm(d[:2])))
        for shift in (-.085, .085):
            target = centre + shift*right
            target[2] = self.sky
            self.go(target,self.down,1)
            self.stay(self.pos.copy(),self.down,1,2)
            wrist_views.append(self.see('wrist'))
            new = self.see()
            if not front.stems() or new.stems() and new.stems()[0][0] > front.stems()[0][0]:
                front = new
        bottle = locate_bottle(front,wrist_views,self.home[2],support=support)
        if bottle is None or bottle.score < .29 or retry:
            more = [self.home + sign*.19*right for sign in (-1,1)]
            for target in more:
                target[2] = self.sky
                self.go(target,self.down,1)
                self.stay(self.pos.copy(),self.down,1,2)
                wrist_views.append(self.see('wrist'))
                clear = self.see()
                b = locate_bottle(clear,wrist_views,self.home[2],support=support)
                if b is not None and (bottle is None or b.score > bottle.score):
                    front, bottle = clear, b
            if bottle is None or bottle.score < .29:
                rim = locate_mug([front]+wrist_views,None)
                support = self.bottle.support if self.bottle is not None else None
                if support is None and rim is not None:
                    support = rim[2] - MUG_HEIGHT
                if support is not None:
                    low = fallen_candidate(wrist_views,support)
                    if low is not None:
                        bottle = low
        if bottle is None:
            return False
        self.bottle = bottle
        mug = locate_mug([front]+wrist_views,bottle)
        if mug is None or not any(v.mugs() for v in wrist_views):
            target = self.home.copy()
            if mug is not None:
                target[:2] = mug[:2]
            elif front.mugs():
                p = intersect_horizontal_plane(front.cam,*front.mugs()[0][1],bottle.support+.05)
                if p is not None:
                    target[:2] = p[:2]
            for shift in (-.10,.10):
                p = target + shift*right
                p[2] = self.sky
                self.go(p,self.down,1)
                self.stay(self.pos.copy(),self.down,1,2)
                wrist_views.append(self.see('wrist'))
            mug = locate_mug([self.see(),front]+wrist_views,bottle)
        if mug is not None:
            self.mug = mug
        self.front, self.views = front, wrist_views
        self.sky = max(self.sky, bottle.top[2]+.105)
        self.ctx.log('survey', top=bottle.top.tolist(), confidence=bottle.score,
                     rim=None if self.mug is None else self.mug.tolist())
        return self.mug is not None

    def release(self):
        p, angle = self.pos.copy(), self.pose[3:].copy()
        self.stay(p,angle,1,10)
        if self.width < .05:
            self.stay(p+.012*UP,angle,1,9)
        self.gripping = False
        self.rise()

    def acquire(self, attempt):
        b = self.bottle
        yaw = self.down[2] + (0., .55, -.55)[attempt]
        if b.axis[2] < .5:
            # Close across the horizontal body, perpendicular to its long axis.
            yaw = closer_yaw(np.arctan2(b.axis[1],b.axis[0])+np.pi/2,self.pose[5])
        rpy = np.array([np.pi, 0., yaw])
        high = np.r_[b.grasp[:2], self.sky]
        self.rise()
        self.go(high,rpy,1)
        self.stay(self.pos.copy(),rpy,1,3)
        if b.axis[2] > .5:
            # Servo the last lateral correction from the live approach view.
            local = locate_bottle(self.front,self.views+[self.see('wrist')],self.home[2],b,
                                  support=self.mug[2]-MUG_HEIGHT)
            if local is not None and np.linalg.norm(local.top-b.top) < .065:
                self.bottle = b = local
        grasp = b.grasp
        hover = grasp + .087*UP
        self.go(hover,rpy,1,speed=.026,tol=.005)
        if np.linalg.norm(self.pos[:2]-grasp[:2]) > .017:
            return False
        self.go(grasp,rpy,1,speed=.012,tol=.0035)
        self.stay(grasp,rpy,1,4)
        if np.linalg.norm(self.pos-grasp) > .025:
            return False
        before = self.see()
        self.stay(grasp,rpy,-1,16)
        self.ctx.log('grasp', target=grasp.tolist(), actual=self.pos.tolist(), width=float(self.width))
        if self.width < .007:
            return False
        self.gripping = True
        vertical = b.axis[2] > .5
        self.depth = np.linalg.norm(grasp - b.top + b.axis*b.length)
        above = grasp.copy()
        above[2] = max(grasp[2]+.112,self.mug[2]+self.depth+.055)
        self.go(above,rpy,-1,speed=.022,tol=.007,monitor=True)
        self.stay(self.pos.copy(),rpy,-1,4)
        after = self.see()
        visible = attached(after,self.pos,b.axis,self.depth)
        change = diff_change_mask(before.cam.rgb,after.cam.rgb,threshold=20.)
        line = self.pos - np.linspace(.04,self.depth,30)[:,None]*b.axis
        moved = after.sample(line,change.astype(bool)).mean()
        self.ctx.log('lift', visible=visible, changed=float(moved), width=float(self.width))
        if (not self.gripping or self.width < .007 or self.pos[2] < grasp[2]+.068 or
                visible < .18 or moved < .09):
            if self.width > .007:
                self.go(grasp,rpy,-1,speed=.016)
            return False
        if not vertical:
            new = tilt(unit(np.cross(b.axis, UP)),np.pi/2,rpy)
            self.go(self.pos.copy(),new,-1,rate=.075,limit=115,monitor=True)
            rpy = new
        self.upright = rpy
        return self.gripping

    def transfer(self):
        p = self.mug + (self.depth+.048)*UP
        lift = self.pos.copy()
        lift[2] = max(lift[2],p[2])
        self.go(lift,self.upright,-1,speed=.025,tol=.007,monitor=True)
        if not self.gripping or self.pos[2] < p[2]-.032:
            return False
        self.lifted = self.pos.copy()
        # Rotate across the jaws for torque support. Swing the wrist link
        # toward the interior of the reach envelope, away from joint limits.
        axis = Rotation.from_euler('xyz',self.upright).apply([0.,1.,0.])
        if self.bottle.axis[2] < .5:
            axis = Rotation.from_euler('xyz',self.upright).apply([0.,0.,1.])
        direction = np.cross(axis, UP)
        if np.dot(direction,p-self.home) > 0:
            axis, direction = -axis,-direction
        neck = np.linalg.norm(self.bottle.top-self.bottle.grasp)
        p -= .80*neck*direction
        self.axis = axis
        self.go(p,self.upright,-1,speed=.028,tol=.008,monitor=True)
        if not self.gripping or np.linalg.norm(self.pos-p) > .044:
            return False
        self.stay(p,self.upright,-1,8)
        self.anchor = p
        return self.width > .006 and attached(self.see(),self.pos,UP,self.depth) > .14

    def upright_error(self):
        current = Rotation.from_euler('xyz',self.pose[3:])
        reference = Rotation.from_euler('xyz',self.upright)
        return float((current*reference.inv()).magnitude())

    def pivot(self, rpy, rate, settle, outward=False):
        # Keep the pinch point over the mug. Fast wrist rotation couples to
        # translation in the arm, so damp sway through deceleration and settling.
        prev = self.pos.copy()
        goal = Rotation.from_euler('xyz',rpy)
        holding = 0
        velocity = np.zeros(3)
        for i in range(70 + settle):
            if self.width < .006:
                self.gripping = False
                return
            cur = Rotation.from_euler('xyz',self.pose[3:])
            delta = (goal*cur.inv()).as_rotvec()
            angle = np.linalg.norm(delta)
            if holding or angle < .045:
                holding += 1
                command = rpy
            else:
                omega = min(1.25*angle,rate,.18*(i+1))
                rotation = Rotation.from_rotvec(omega*delta/angle)*cur
                command = rotation.as_euler('xyz')
            velocity = .45*velocity + .55*(self.pos-prev)
            correction = .5*(self.anchor-self.pos)-2.4*velocity
            target = self.anchor + np.clip(correction,-.014,.014)
            prev = self.pos.copy()
            self.ctx.act(np.r_[target,command,-1])
            if outward:
                self.peak = max(self.peak,self.upright_error())
            if holding >= settle:
                return

    def settle_upright(self):
        # Recheck during the pause. A slow return is still the same arc.
        for _ in range(13):
            self.stay(self.anchor,self.upright,-1,5)
            if self.width < .006 or not self.gripping:
                self.gripping = False
                return False
            if self.upright_error() < .10 and np.linalg.norm(self.pos-self.anchor) < .035:
                return True
        return False

    def pour(self):
        # False hands an interrupted attempt back to the bounded recovery
        # loop. The count survives a regrasp and never exceeds two.
        while self.cycles < 2 and self.step < 2220:
            self.peak = 0.
            tip = tilt(self.axis,1.10,self.upright)
            self.pivot(tip,rate=.15,settle=3,outward=True)
            # Latch a clear tilt before returning. Even a subsequent slip
            # cannot cause a completed tilt to be replayed.
            poured = self.peak >= .90
            if poured:
                self.cycles += 1
            self.pivot(self.upright,rate=.39,settle=14)
            stable = self.settle_upright()
            self.ctx.log('arc',peak=self.peak,upright=self.upright_error(),width=float(self.width))
            if self.cycles == 2:
                break
            if not stable or not poured:
                return False
        self.stay(self.anchor,self.upright,-1,40)
        return True

    def execute(self):
        for attempt in range(3):
            if self.step > 1770:
                break
            if not self.survey(attempt > 0):
                continue
            if self.acquire(attempt):
                self.lifted = self.pos.copy()
                if self.transfer() and self.pour():
                    break
                # A failed transfer or interrupted arc with a jaw gap can still
                # mean the bottle is held. Backtrack before opening.
                if self.gripping and self.width > .006:
                    p = self.lifted.copy()
                    p[2] = max(self.pos[2],p[2])
                    self.go(p,self.upright,-1,speed=.022,monitor=True)
                    if self.gripping and np.linalg.norm(self.pos[:2]-p[:2]) < .018:
                        p[2] = self.bottle.support + self.depth + .005
                        self.go(p,self.upright,-1,speed=.015,tol=.004,monitor=True)
            self.release()


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    task = PourTask(ctx)
    try:
        with ctx.control_deadline(2460):
            task.execute()
    except EpisodeEnded:
        # The environment may terminate during the final upright hold.
        pass
    return {'summary': ctx.summary(), 'cycles': task.cycles, 'peak': task.peak}
