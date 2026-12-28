"""Sequential carton transfers, with an episode-local map of the two plates."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.perception.rgb_geometry import project_points
from .vision import (Chart, boxes, box_match, choose_pair, label_support, norm,
                     occupancy, rings, ring_match, view_center)

ACTION_SPACE = 'ee_pose'
OPEN, GRASP = 1, -1
NEUTRAL = np.pi/2


def jaw_angle(long_axis):
    # For this Panda TCP, finger separation is along local X. The two
    # antipodal grasps are equivalent, so prefer the one near reset yaw.
    return (long_axis + np.pi/2) % np.pi


class Arm:
    def __init__(self, ctx):
        self.ctx = ctx
        self.steps = 0
        self.yaw = NEUTRAL
        self.events = []
        self.ends = False
        self.obstructed = False
        self.prev_gap = self.gap

    @property
    def xyz(self):
        return self.ctx.current.tcp[:3].copy()

    @property
    def gap(self):
        return np.abs(self.ctx.current.fingers_m).sum()

    def camera(self, key='wrist'):
        return self.ctx.current.cameras[key]

    def log(self, tag, *values):
        self.events.append([tag, self.steps]+[np.asarray(x).round(4).tolist() for x in values])

    def tick(self, xyz, grip, ori=None):
        if self.steps >= 2440:
            return
        if ori is None:
            ori = [np.pi, 0, self.yaw]
        # During the final approach keep the jaws just wider than the box,
        # leaving room for a neighbouring carton. Anticipate the finger lag.
        if 0 < grip < .08:
            grip = GRASP if self.gap + 2.5*(self.gap-self.prev_gap) > grip else OPEN
        self.prev_gap = self.gap
        self.ctx.act(np.r_[xyz, ori, grip])
        self.steps += 1

    def wait(self, ticks, grip):
        p = self.xyz
        for _ in range(ticks):
            self.tick(p, grip)

    def move(self, xyz, grip=OPEN, yaw=None, fine=False, guarded=False):
        if yaw is not None:
            self.yaw = yaw
        pose = Rotation.from_euler('xyz', [np.pi, 0., self.yaw])
        speed = .012 if fine else (.029 if grip == GRASP else .042)
        positions = []
        for _ in range(85):
            if self.steps >= 2440:
                return False
            cur = self.ctx.current.tcp
            delta = np.asarray(xyz)-cur[:3]
            rot = Rotation.from_euler('xyz', cur[3:6])
            dr = (pose*rot.inv()).as_rotvec()
            if norm(delta) < (.0022 if fine else .009) and norm(dr) < (.035 if fine else .075):
                return True
            positions.append(cur[:3].copy())
            if guarded and len(positions) > 5 and positions[-5][2]-cur[2] < .0018:
                return False
            if len(positions) > 14 and norm(positions[-13]-cur[:3]) < .001 and norm(dr) < .08:
                return False
            turn = Rotation.from_rotvec(dr*min(1, .16/max(1e-7, norm(dr))))
            self.tick(cur[:3]+delta*min(1, speed/max(1e-7, norm(delta))), grip,
                      (turn*rot).as_euler('xyz'))
        return False

    def rise(self, z, grip=OPEN):
        p = self.xyz
        self.move(np.r_[p[:2], max(z, p[2])], grip)
        return self.xyz[2] > z-.022

    def overhead(self, xy, z):
        if not self.rise(z):
            return False
        self.move(np.r_[xy, z], OPEN, NEUTRAL)
        self.wait(2, OPEN)
        return norm(self.xyz[:2]-xy) < .07

    def release(self, high):
        self.wait(11, OPEN)
        if self.gap < .055:
            self.move(self.xyz+[0, 0, .012], OPEN, fine=True)
            self.wait(8, OPEN)
        self.rise(high)
        self.wait(3, OPEN)


class Transfer(Arm):
    def survey(self):
        # A temporary chart plane relative to the initial arm. Its scale and
        # height will be corrected from parallax between actual ring detections.
        z = self.xyz[2]-.23
        center = view_center(self.camera('front'), z)
        center = self.xyz[:2] if center is None else center[:2]
        front, wrist = [], []

        def inspect():
            f = Chart(self.camera('front'), center, z, [1.11, .95], .0014)
            front.extend(rings(f)[:6])
            xy = view_center(self.camera(), z)
            if xy is not None:
                w = Chart(self.camera(), xy[:2], z, .83, .0014)
                wrist.extend(rings(w)[:8])

        inspect()
        pair = choose_pair(front) or choose_pair(wrist)
        mid = np.mean([a.xy for a in pair], axis=0) if pair else self.xyz[:2]
        high = z+.245
        for off in ([-.05, 0], [-.10, .15], [-.10, -.15], [.06, 0]):
            self.overhead(mid+off, high)
            inspect()
            pair = choose_pair(front) or choose_pair(wrist) or choose_pair(front+wrist)
            if pair and all(ring_match(a, wrist) is not None for a in pair):
                break
        if not pair:
            self.log('missing plate pair', len(front), len(wrist))
            return False
        heights = []
        for a in pair:
            match = ring_match(a, wrist)
            if match is not None:
                heights.append(match[2])
        if not heights:
            for a in pair:
                self.overhead(a.xy+[-.13, 0], high)
                match = ring_match(a, rings(Chart(self.camera(), a.xy, z, .55, .0013)))
                if match is not None:
                    heights.append(match[2])
        self.rim = float(np.median(heights)) if heights else z
        self.floor = self.rim-.020
        self.high = self.rim+.166
        plates = [a.at(self.rim) for a in pair]
        scores = []
        for a in plates:
            self.overhead(a.xy+[-.05, 0], self.rim+.21)
            tile = Chart(self.camera(), a.xy, self.rim, .37)
            near = [c for c in rings(tile) if norm(c.xy-a.xy) < .045 and .62 < c.r/a.r < 1.45]
            if near:
                a.xy = near[0].xy
                a.r = (a.r+near[0].r)/2
            scores.append(occupancy(tile, a.xy, a.r))
        src = int(np.argmax(scores))
        self.src, self.dst = plates[src], plates[1-src]
        # The fixed view preserves a reference to the initially empty basin.
        self.empty = Chart(self.camera('front'), self.dst.xy, self.rim, 3*self.dst.r)
        self.log('map', self.src.xy, self.dst.xy, self.rim, self.src.r, self.dst.r, scores)
        return True

    def observe_box(self, name, xy, reach, loose=False, key='wrist', z=None):
        tile = Chart(self.camera(key), xy, self.rim+.016 if z is None else z, 2*(reach+.065))
        return boxes(tile, name, xy, reach, loose)

    def localize(self, name, center, attempt):
        reach = 1.8*self.src.r+.035
        views = [center, center+[.085, 0], center-[.085, 0],
                 center+[0, .10], center-[0, .10]]
        if attempt:
            views.extend([self.src.xy, self.dst.xy, (self.src.xy+self.dst.xy)/2])
        seen = []
        for p in views:
            self.overhead(p+[-.05, 0], self.rim+.205)
            nearby = self.observe_box(name, p, reach)
            if nearby:
                seen.extend(nearby)
                if nearby[0].score > .011:
                    break
            else:
                seen.extend(self.observe_box(name, p, reach, True))
        if not seen:
            seen = self.observe_box(name, center, reach+.12, True, 'front')
        if not seen:
            return None
        a = max(seen, key=lambda box: box.score/(1+norm(box.xy-center)*5))
        # A long lateral baseline for the printed label, then a central view
        # of the complete outline without parallax from the side faces.
        offset = .128 if a.chart.cam.camera_to_world[1, 3] < a.xy[1] else -.128
        self.overhead(a.xy+[-.075, offset], self.rim+.208)
        other = self.observe_box(name, a.xy, .064)
        if not other:
            other = self.observe_box(name, a.xy, .064, True)
        self.overhead(a.xy+[-.050, 0], self.rim+.14)
        close = self.observe_box(name, a.xy, .055)
        if not close:
            close = self.observe_box(name, a.xy, .055, True)
        if close and close[0].score > a.score*.42:
            a = close[0]
        pt = box_match(a, other[0], name) if other else None
        on = min(norm(a.xy-p.xy)/p.r for p in [self.src, self.dst]) < 1.05
        support = self.floor if on else self.floor-.012
        top = pt[2] if pt is not None else support+.032
        if not support+.016 < top < support+.075:
            top = support+.032
        # Centre at roughly half height with extra clearance for the rim.
        depth = .013 if name == 'butter' else .016
        z = max(support+.011, top-depth-.002*(attempt % 2))
        self.log('localized '+name, a.xy, a.yaw, a.length, a.width, top, z)
        return a, z

    def attached(self, name):
        if not .012 < self.gap < .079:
            return False
        for key in ('front', 'wrist'):
            cam = self.camera(key)
            uv, d = project_points(cam, np.array([self.xyz]))
            if d[0] <= 0:
                continue
            u, v = uv[0]
            r = cam.intrinsics[0, 0]*.047/d[0]
            patch = cam.rgb[max(0, int(v-r)):int(v+r+1), max(0, int(u-r)):int(u+r+1)]
            if patch.size and label_support(patch, name, True).sum() > max(8, .012*r*r):
                return True
        return False

    def blocked_side(self, a):
        """Is the other carton inside the swept area of one finger?"""
        neighbors = boxes(a.chart, 'cream', a.xy, .108)
        if not neighbors:
            return False
        b = neighbors[0]
        u = np.array([np.cos(a.yaw), np.sin(a.yaw)])
        v = np.array([-u[1], u[0]])
        d = a.xy-b.xy
        return abs(d@v) < b.width/2+.042 and abs(d@u) < b.length/2+.013

    def acquire(self, name, a, z, attempt):
        # When a neighbour blocks the usual narrow-axis approach, the
        # butter can also fit end-to-end in the fully opened jaws.
        self.ends = (name == 'butter' and attempt % 2 == 1 and
                     (attempt == 3 or self.obstructed) and
                     .059 < a.length < .081 and self.blocked_side(a))
        angle = jaw_angle(a.yaw)+[0., .09, -.09, 0.][attempt % 4]
        if self.ends:
            angle = jaw_angle(a.yaw)-NEUTRAL
        self.move(np.r_[a.xy, self.rim+.097], OPEN, angle)
        if norm(self.xyz[:2]-a.xy) > .016:
            return False
        gap = OPEN
        if name == 'butter' and not self.ends:
            gap = np.clip(a.width+.016, .054, .062)
        self.move(np.r_[a.xy, z+.04], gap, fine=True)
        if self.ends:
            self.move(np.r_[a.xy, z+.024], OPEN, fine=True)
        self.move(np.r_[a.xy, z], gap, fine=True, guarded=True)
        self.log('contact', self.xyz, self.gap, angle)
        self.obstructed = self.xyz[2] > z+.018
        if self.obstructed:
            return False
        self.wait(17, GRASP)
        self.log('closed', self.xyz, self.gap)
        self.move(self.xyz+[0., 0., .055], GRASP, fine=True)
        if self.gap < .012:
            return False
        if not self.rise(self.high, GRASP):
            return False
        self.wait(3, GRASP)
        self.log('lift', self.xyz, self.gap)
        return self.attached(name)

    def land(self, name):
        # Parallel long axes. The second inner jaw must clear the seated butter.
        shift = np.clip(self.dst.r*.37, .021, .026)
        aim = self.dst.xy + [0, shift]
        if name == 'cream':
            shift = np.clip(.048-(self.butter[1]-self.dst.xy[1]), .021, .029)
            aim = self.dst.xy - [0, shift]
        self.move(np.r_[aim, self.high], GRASP, 0. if self.ends else NEUTRAL)
        self.wait(2, GRASP)
        if norm(self.xyz[:2]-aim) > .018 or not self.attached(name):
            self.log('transit loss', self.xyz, self.gap)
            return False
        z = self.floor+(.020 if name == 'butter' else .042)
        self.move(np.r_[aim, z+.047], GRASP)
        self.move(np.r_[aim, z], GRASP, fine=True, guarded=True)
        self.log('release', self.xyz, self.gap)
        return True

    def front_check(self, name, release_xy):
        """Resolve wrist occlusion with an independent view of the landing.

        The destination was empty at survey time. Even an unprinted face
        changes its white interior once the verified load is released.
        """
        center, r = self.dst.xy, self.dst.r
        self.overhead((center+self.src.xy)*.5+[-.08, 0], self.rim+.20)
        for loose in (False, True):
            candidates = self.observe_box(name, center, 1.6*r, loose, 'front', self.rim+.008)
            for b in candidates:
                if norm(b.xy-center) < .64*r and b.score > .004:
                    return True, b.xy
        if name == 'butter' and release_xy is not None and self.gap > .055:
            now = Chart(self.camera('front'), center, self.rim, 3*r)
            basin = (now.distances(center) < .66*r) & (self.empty.gray > 150)
            changed = (self.empty.gray.astype(float)-now.gray > 32) & basin
            near = now.distances(release_xy) < .53*r
            if changed.sum() > .065*basin.sum() and (changed & near).sum() > .03*basin.sum():
                ij = np.argwhere(changed & near).mean(axis=0)[::-1]
                return True, .5*(now.xy(ij)+release_xy)
        return False, center

    def verify(self, name, release_xy):
        center = self.dst.xy
        seen = []
        weak = []
        for off in ([-.05, 0], [.04, 0], [-.13, 0]):
            self.overhead(center+off, self.rim+.19)
            found = self.observe_box(name, center, self.dst.r*1.65)
            if found:
                seen.extend(found)
                if norm(found[0].xy-center) < self.dst.r*.57 and found[0].score > .009:
                    break
            else:
                weak.extend(self.observe_box(name, center, self.dst.r*1.65, True))
        a = max(seen or weak, key=lambda b: b.score, default=None)
        if not seen or norm(a.xy-center) >= self.dst.r*.63:
            # A detected spill can be recovered. For an occluded print,
            # also check the fixed camera before spending another grasp.
            ok, location = self.front_check(name, release_xy if not seen else None)
            if ok:
                self.log('front confirmation '+name, location)
                return True, location
        if a is None:
            return False, release_xy if release_xy is not None else center
        self.log('seated '+name, a.xy, norm(a.xy-center)/self.dst.r)
        return norm(a.xy-center) < self.dst.r*.63, a.xy

    def transfer(self, name):
        search = self.src.xy
        for attempt in range(4):
            if self.steps > (1720 if name == 'butter' else 2180):
                break
            result = self.localize(name, search, attempt)
            if result is None:
                self.log('missing '+name)
                search = self.src.xy
                continue
            a, z = result
            search = a.xy
            if not self.acquire(name, a, z, attempt):
                self.release(self.high)
                continue
            placed = self.land(name)
            search = self.xyz[:2]
            release_xy = search if placed and .012 < self.gap < .079 else None
            self.release(self.high)
            ok, last = self.verify(name, release_xy)
            if ok:
                if name == 'butter':
                    self.butter = last
                return True
            if placed:
                search = last
        return False


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    controller = Transfer(ctx)
    completed = controller.survey() and controller.transfer('butter') and controller.transfer('cream')
    return {'summary': ctx.summary(), 'events': [] if completed else controller.events}
