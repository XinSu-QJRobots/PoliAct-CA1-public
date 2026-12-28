"""Pour twice, park upright, open a hinged door and insert a packet."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded
from .vision import support, locate, oven_from, parking, safe_spot, seen, norm, opening, wrist_opening

ACTION_SPACE = 'ee_pose'
pi = np.pi


def nearest_jaw(yaw, ref):
    return ref + (yaw-ref+pi/2) % pi-pi/2


def down(yaw):
    return Rotation.from_euler('xyz', [pi, 0, yaw])


def towards(direction, pitch=1.46):
    # Finger separation runs along local x. Pitch the hand around that axis
    # so the pads straddle the bar and later clear the ceiling of the oven.
    yaw = np.arctan2(direction[1], direction[0])-pi/2
    axis = np.array([direction[1], -direction[0], 0])
    return Rotation.from_rotvec(pitch*axis)*down(yaw)


class Limit(Exception):
    pass


class Controller:
    def __init__(self, ctx):
        self.ctx = ctx
        self.home = self.tcp.copy()
        self.yaw = self.home[5]
        self.events = []
        self.pours = 0
        self.tilt_started = False
        self.parked = None

    @property
    def tcp(self):
        return self.ctx.current.tcp

    @property
    def rotation(self):
        return Rotation.from_euler('xyz', self.tcp[3:])

    @property
    def gap(self):
        return float(np.sum(np.abs(self.ctx.current.fingers_m)))

    @property
    def step(self):
        return self.ctx.current.ref.step

    def cam(self, view='front'):
        return self.ctx.current.cameras[view]

    def views(self):
        return [self.cam(), self.cam('wrist')]

    def log(self, event, *args):
        self.events.append(f'{self.step} {event} {self.tcp[:3].round(3)} gap {self.gap:.3f} {args}')

    def tick(self, p, r, grip):
        if self.step >= 2450:
            raise Limit
        self.ctx.act(np.r_[p, r.as_euler('xyz'), grip])

    def move(self, p, r, grip, step=.041, tol=.011, timeout=70, ang=.145):
        """Cap translation and SO(3) rotation independently, stopping on contact."""
        p = np.asarray(p)
        stalls = 0
        for _ in range(timeout):
            now = self.tcp[:3].copy()
            rotation = self.rotation
            err = (r*rotation.inv()).as_rotvec()
            delta = p-now
            if norm(delta) < tol and norm(err) < (.035 if tol < .006 else .082):
                return True
            goal = now+delta*min(1, step/max(norm(delta), 1e-7))
            dr = Rotation.from_rotvec(err*min(1, ang/max(norm(err), 1e-7)))
            self.tick(goal, dr*rotation, grip)
            if norm(self.tcp[:3]-now) < .00055 and norm(err) < .06:
                stalls += 1
                if stalls >= 5:
                    break
            else:
                stalls = 0
        return norm(self.tcp[:3]-p) < max(.009, tol) and (r*self.rotation.inv()).magnitude() < .11

    def hold(self, p, r, grip, ticks):
        for _ in range(ticks):
            self.tick(p, r, grip)

    def lift(self, z, r, grip, step=.036):
        return self.move(np.r_[self.tcp[:2], max(z, self.tcp[2])], r, grip, step, .008)

    def release(self, r):
        p = self.tcp[:3].copy()
        self.hold(p, r, 1, 12)
        if self.gap < .069:
            p[2] += .006
            self.hold(p, r, 1, 9)
        return self.gap > .067

    def survey(self):
        home = self.home[:3]
        views = self.views()
        r = down(self.yaw)
        high = home[2]+.11
        self.lift(high, r, 1)
        right = self.cam().camera_to_world[:2, 0].copy()
        right /= max(.001, norm(right))
        forward = np.array([right[1], -right[0]])
        for d, dx in [(.15, .06), (.10, -.115)]:
            self.move(np.r_[home[:2]+dx*right+d*forward, high], r, 1)
            views.append(self.cam('wrist'))
        self.z = support(views, home)
        if self.z is None:
            self.move(np.r_[home[:2]+.19*forward, high], r, 1)
            views.append(self.cam('wrist'))
            self.z = support(views, home)
            if self.z is None:
                return False
        fronts = [views[0], self.cam()]
        for offset in [None, -.20, .20]:
            if offset is not None:
                self.move(np.r_[home[:2]+offset*right, high+.035], r, 1)
                views.append(self.cam('wrist'))
                fronts.append(self.cam())
            ovens = (oven_from(f, self.z) for f in reversed(fronts))
            self.oven = next((o for o in ovens if o is not None), None)
            self.bottle = locate(views+fronts[1:], 'sauce', self.z)
            self.cookies = locate(views+fronts[1:], 'cookies', self.z)
            if self.oven and self.bottle and self.cookies and norm(self.cookies.xy-self.bottle.xy) > .045:
                break
        self.log('survey', self.z, self.bottle, self.cookies, self.oven)
        if not (self.bottle and self.cookies):
            return False
        self.clear = self.z+max(.28, (self.oven.height if self.oven else .28)+.055)
        self.park = None
        for cam in reversed(fronts):
            self.park = parking(cam, self.z, self.oven, self.bottle.xy, self.cookies.xy)
            if self.park is not None:
                break
        # Over the open tabletop the can only needs to clear the other product.
        self.pour_z = self.clear
        if self.oven and self.park is not None:
            path = np.vstack([np.linspace(p, self.cookies.xy, 12) for p in (self.bottle.xy, self.park)])
            if min(map(self.oven.clearance, path)) > .14:
                self.pour_z = self.z+.18
        return True

    def attached(self, kind):
        return .012 < self.gap < .075 and any(seen(c, kind, self.tcp[:3], .078) for c in self.views())

    def refresh(self, kind, item):
        protected = self.parked.xy if kind == 'cookies' and self.parked is not None else None
        obs = locate(self.views(), kind, self.z, item.xy, protected)
        if obs is None or (protected is not None and norm(obs.xy-protected) < .16):
            return False
        item.xy, item.yaw = obs.xy, obs.yaw
        return True

    def pick(self, kind, item, attempt):
        # Oblique grasp keeps the elbow flexed through both pours. Across the
        # thin packet align the jaws to the short axis of its visible top.
        sauce = kind == 'sauce'
        yaw = self.yaw+.84 if sauce else nearest_jaw(item.yaw+pi/2, self.yaw)
        yaw += ((0, .30, -.30) if sauce else (0, .095, -.095))[attempt]
        r = down(yaw)
        self.lift(self.clear, self.rotation, 1)
        self.move(np.r_[item.xy, self.clear], r, 1)
        if not self.refresh(kind, item):
            # Keep the last verified pose across occlusion. Seek a less
            # oblique view before using that pose as the fallback.
            axis = self.oven.out if self.oven else np.array([np.cos(yaw), np.sin(yaw)])
            for dx in (.07, -.07):
                self.move(np.r_[item.xy+dx*axis, self.clear+.018], r, 1)
                if self.refresh(kind, item):
                    break
        if not sauce and norm(item.xy-self.parked.xy) < .16:
            self.log('packet approach blocked by parked can')
            return None
        if norm(self.tcp[:2]-item.xy) > .018:
            self.move(np.r_[item.xy, self.clear], r, 1)
        height = .56*item.height if sauce else (.009, .006, .012)[attempt]
        p = np.r_[item.xy, self.z+height]
        self.move(p+[0, 0, .072], r, 1, .032, .006)
        self.move(p, r, 1, .013, .0035, 42)
        if norm(self.tcp[:3]-p) > .02:
            self.log('descent obstructed', p)
            self.release(r)
            self.lift(self.clear, r, 1)
            return None
        self.hold(p, r, -1, 14)
        self.log('close '+kind, p)
        self.move(p+[0, 0, .063], r, -1, .017, .005)
        lifted = self.lift(self.pour_z if sauce else self.clear, r, -1, .027)
        self.log('lift '+kind)
        if not lifted or not self.attached(kind):
            if self.gap > .012:
                self.move(p, r, -1, .018, .005)
            self.release(r)
            self.lift(self.clear, r, 1)
            return None
        return r

    def pour(self, r):
        p = np.r_[self.cookies.xy, self.z+self.cookies.height+.139]
        self.move(np.r_[p[:2], self.pour_z], r, -1, .026, .008)
        self.move(p, r, -1, .018, .004)
        self.hold(p, r, -1, 6)
        if not self.attached('sauce') or norm(self.tcp[:3]-p) > .036:
            return False
        tilted = r*Rotation.from_rotvec([-1.11, 0, 0])
        while self.pours < 2:
            if (self.rotation*r.inv()).magnitude() > .10 or self.gap < .012:
                return False
            self.tilt_started = True
            self.move(p, tilted, -1, .012, .004, 70, .115)
            self.hold(p, tilted, -1, 8)
            angle = (self.rotation*r.inv()).magnitude()
            self.log('tilt', angle)
            self.move(p, r, -1, .012, .004, 70, .115)
            self.hold(p, r, -1, 12)
            if self.gap < .012 or angle < .88 or (self.rotation*r.inv()).magnitude() > .10:
                return False
            self.pours += 1
            self.log('upright', self.pours)
        return True

    def put_aside(self, r):
        if not self.lift(self.pour_z, r, -1, .022):
            if not self.lift(self.pour_z, r, -1, .015):
                return False
        if self.park is None:
            self.oven = self.oven or oven_from(self.cam(), self.z)
            for camera in self.views():
                self.park = parking(camera, self.z, self.oven, self.bottle.xy, self.cookies.xy)
                if self.park is not None:
                    break
        if self.park is None or not safe_spot(self.oven, self.park, self.cookies.xy):
            self.log('holding upright, no confirmed safe site')
            return False
        rejected = []
        for attempt in range(4):
            if attempt:
                self.pour_z = self.clear
                if not self.lift(self.clear, r, -1, .022):
                    return False
                self.park = parking(self.cam(), self.z, self.oven, self.bottle.xy, self.cookies.xy, rejected)
                if self.park is None:
                    return False
            if self.gap < .012 or (self.rotation*r.inv()).magnitude() > .10:
                return False
            place = np.r_[self.park, self.z+.56*self.bottle.height+.003]
            if self.move(np.r_[self.park, self.pour_z], r, -1, .023, .008):
                self.move(place+[0, 0, .055], r, -1, .024, .006)
                self.move(place, r, -1, .011, .003)
                self.hold(self.tcp[:3].copy(), r, -1, 4)
                self.log('park', place)
                if (norm(self.tcp[:3]-place) <= .012 and self.gap > .012 and
                        (self.rotation*r.inv()).magnitude() < .10 and
                        safe_spot(self.oven, self.tcp[:2], self.cookies.xy)):
                    break
            # Reject both unreachable transits and high contacts. The next
            # attempt starts by rising upright before choosing a fresh site.
            rejected.append(self.park.copy())
        else:
            self.lift(self.clear, r, -1, .022)
            return False
        if not self.release(r) and not self.release(r):
            return False
        self.lift(self.clear, r, 1, .024)
        for dx in (0., .077, -.077):
            if dx:
                self.move(np.r_[self.park+dx*self.oven.side, self.clear], r, 1)
            obs = locate(self.views(), 'sauce', self.z, self.park)
            self.log('park check', obs)
            if obs and norm(obs.xy-self.park) < .043 and safe_spot(self.oven, obs.xy, self.cookies.xy):
                self.hold(self.tcp[:3].copy(), r, 1, 6)
                confirm = locate(self.views(), 'sauce', self.z, self.park)
                if confirm and norm(confirm.xy-obs.xy) < .012 and safe_spot(self.oven, confirm.xy, self.cookies.xy):
                    self.parked = confirm
                    return True
        return False

    def sauce_phase(self):
        for attempt in range(3):
            r = self.pick('sauce', self.bottle, attempt)
            if r is not None:
                success = self.pour(r)
                if self.gap > .012:
                    if not self.put_aside(r):
                        return False
                else:
                    self.release(r)
                    self.lift(self.clear, r, 1)
                if success:
                    return self.parked is not None
                # Never replay a potentially counted tilt.
                if self.tilt_started:
                    return False
            self.refresh('sauce', self.bottle)
        return False

    def pull(self, a, attempt):
        oven = self.oven
        out = oven.arc(a)[1]
        p = np.r_[oven.handle(a)-.007*out, self.z+oven.height*(.56+.06*attempt)]
        r = towards(-out)
        entry = p+np.r_[.092*out, 0]
        self.lift(self.clear, down(self.yaw), 1)
        self.move(np.r_[entry[:2], self.clear], down(self.yaw), 1)
        self.move(entry, r, 1, .031, .009)
        self.move(p, r, 1, .012, .004)
        self.hold(p, r, -1, 19)
        self.log('handle', p)
        # Stop the pull before the fifth joint saturates.
        for angle in np.linspace(a, .82, max(2, int((.82-a)*22)))[1:]:
            out = oven.arc(angle)[1]
            q = np.r_[oven.handle(angle)-.007*out, p[2]]
            r = towards(-out)
            if not self.move(q, r, -1, .017, .008, 10) and norm(self.tcp[:3]-q) > .035:
                break
            if self.gap < .007:
                break
            a = angle
        self.log('pull', a)
        self.release(r)
        self.move(self.tcp[:3]+np.r_[.058*out, 0], r, 1, .018)
        self.lift(self.clear, r, 1)
        self.move(np.r_[oven.mouth+.29*oven.out, self.clear+.034], down(self.yaw), 1, ang=.19)

    def push_door(self, a):
        # Descend behind the partially open panel. Push its inside rim with
        # closed fingers, following the hinge rather than sliding sideways.
        oven = self.oven
        r = down(self.yaw)
        radius = .80*oven.span
        start = max(.16, a-.36)
        xy = oven.hinge+radius*oven.arc(start)[0]
        self.move(np.r_[xy, self.clear+.026], r, -1)
        z = self.z+oven.height-.026
        self.move(np.r_[xy, z], r, -1, .013, .005)
        if self.tcp[2] < z+.018:
            for angle in np.linspace(start, 1.79, 27)[1:]:
                xy = oven.hinge+radius*oven.arc(angle)[0]
                self.move(np.r_[xy, z], r, -1, .018, .009, 10)
        self.log('push complete')
        self.lift(self.clear+.02, r, -1)
        self.move(np.r_[oven.mouth+.32*oven.out, self.clear], r, 1)

    def check_opening(self, before):
        oven = self.oven
        direct = opening(self.cam(), before, self.z, oven)
        if direct is not None:
            return direct
        partial = opening(self.cam(), before, self.z, oven, threshold=.16)
        # The wrist sees the narrow top of the panel even when very few
        # pixels differ in the foreshortened side view.
        xy = oven.hinge+.10*oven.side+(oven.span+.02)*oven.out
        yaw = np.arctan2(oven.side[1], oven.side[0])+pi
        self.move(np.r_[xy, self.clear+.058], down(yaw), 1)
        wrist = wrist_opening(self.cam('wrist'), self.z, oven)
        repeat = opening(self.cam(), before, self.z, oven, threshold=.16)
        if partial is not None and repeat is not None and abs(partial-repeat) < .14:
            return (partial+repeat)/2
        if wrist is not None:
            return wrist
        return repeat if repeat is not None else partial

    def open_door(self):
        oven = self.oven
        if self.parked is None or not safe_spot(oven, self.parked.xy, self.cookies.xy):
            return False
        before = self.cam().rgb.copy()
        a = 0.
        for attempt in range(2):
            if a < .39:
                self.pull(a, attempt)
                a = self.check_opening(before) or 0.
                self.log('observed pull', a)
            if .39 <= a < 1.35:
                self.push_door(a)
                measured = self.check_opening(before)
                if measured is None:
                    # Clear self-occlusion over the open panel.
                    self.move(np.r_[self.cookies.xy, self.clear], down(self.yaw), 1)
                    measured = opening(self.cam(), before, self.z, oven, threshold=.12)
                self.log('observed opening', measured)
                if measured is None:
                    return False
                a = measured
            if a >= 1.35:
                return True
        return False

    def insert(self):
        oven = self.oven
        face = oven.mouth
        direction = -oven.out
        r = towards(direction)
        p = np.r_[face+.125*oven.out, self.z+oven.height*.56]
        # Begin pitching in free space so joint 7 stays away from its yaw stop.
        self.move(np.r_[p[:2], self.clear], towards(direction, .59), -1, .034)
        self.move(p, r, -1, .022, .006, 93, .107)
        self.log('entry', p)
        if self.gap < .012:
            self.release(r)
            self.lift(self.clear, r, 1)
            return False
        goal = p+np.r_[.215*direction, 0]
        self.move(goal, r, -1, .016, .005, 85)
        depth = float((self.tcp[:2]-face)@direction)
        self.log('insert', depth)
        placed = depth > .045 and (self.release(r) or self.release(r))
        grip = 1 if placed else -1
        retreat = self.tcp[:3].copy()+[0, 0, .009]
        self.move(retreat, r, grip, .012, .005)
        retreat[:2] = p[:2]
        self.move(retreat, r, grip, .017, .008)
        self.lift(self.clear, r, grip)
        if not placed:
            self.move(np.r_[self.cookies.xy, self.clear], down(self.yaw), -1, .023)
            self.move(np.r_[self.cookies.xy, self.z+.009], down(self.yaw), -1, .015, .004)
            self.release(down(self.yaw))
            self.lift(self.clear, down(self.yaw), 1)
            return False
        seated = any(seen(cam, 'cookies', goal, .09) for cam in self.views())
        self.log('seating', seated)
        return seated

    def run(self):
        if not self.survey() or not self.sauce_phase() or not self.open_door():
            return
        for attempt in range(3):
            if self.step > 2050:
                break
            self.refresh('cookies', self.cookies)
            if self.pick('cookies', self.cookies, attempt) is not None and self.insert():
                break


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    robot = Controller(ctx)
    try:
        robot.run()
    except Limit:
        robot.log('step reserve')
    except EpisodeEnded:
        # The environment may terminate during entry before the release.
        return {'summary': ctx.summary(), 'pours': robot.pours}
    return {'summary': ctx.summary(), 'pours': robot.pours, 'events': robot.events}
