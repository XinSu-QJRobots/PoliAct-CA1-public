"""Sequential transfer between visually identical dishes."""
import numpy as np
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation
from poliact.control.visual_servo import descend_until_contact
from .vision import (principal, rings, choose_pair, fit_level, packages, source_index,
                     near_box, color_near, occupancy, covered)

ACTION_SPACE = 'ee_pose'


def align(yaw, base):
    return base + (yaw-base+np.pi/2) % np.pi - np.pi/2


def slots(center, radius, yaw, kind, first=None):
    # The finger separation axis is the tool's local X direction.
    normal = np.array([np.cos(yaw), np.sin(yaw)])
    half = np.clip(.49*radius, .028, .036)
    if kind == 0:
        return center - half*normal
    if first is not None:
        if normal @ (first-center) > 0:
            normal = -normal
        # Leave a finger's clearance between the two short sides while
        # allowing for the tendency of a carton to settle toward the center.
        half = np.clip(.055-abs(normal @ (first-center)), .36*radius, .44*radius)
    return center + half*normal


class Transfer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.home = self.obs.tcp.copy()
        self.yaw = self.home[5]
        # A slight forward pitch about the jaw axis keeps the elbow bent
        # at the long end of the reach. Maintain this through the transfer.
        self.lean = .26
        self.rot = np.array([np.pi-self.lean,0.,self.yaw])
        self.z = self.home[2] - .22  # provisional rectification plane only
        self.high = self.home[2]+.075
        self.history = []
        self.first = None

    @property
    def obs(self):
        return self.ctx.current

    @property
    def step(self):
        return self.obs.ref.step

    def record(self, event, *values):
        self.history.append([int(self.step),event,*[np.round(x,4).tolist() for x in values]])

    def go(self, xy, z, grip=1, yaw=None, fine=False):
        if yaw is not None:
            self.rot[2] = yaw
        xyz = np.r_[xy,z]
        try:
            self.ctx.move(xyz,self.rot.copy(),gripper=grip, max_step_m=.013 if fine else .042,
                          tolerance_m=.003 if fine else .011, max_ticks=46 if fine else 78,
                          rotation_tolerance_rad=.05 if fine else .08)
        except NeedObservation:
            pass
        return np.linalg.norm(self.obs.tcp[:3]-xyz)

    def rise(self, grip=1, z=None):
        self.go(self.obs.tcp[:2], self.high if z is None else z, grip)

    def look(self, center, offset=(0.,0.), height=.29):
        height = min(height,.235)
        z = self.z + height
        if self.obs.tcp[2] < z-.045:
            self.rise(1,z)
        # Aim the offset camera, keeping the wrist on the near side of
        # the object. Recompute the displacement from its measured rays.
        axis = np.array([np.sin(self.yaw),-np.cos(self.yaw)])
        delta = axis * (.05/np.cos(self.lean) + height*np.tan(self.lean))
        self.go(np.asarray(center)+offset-delta, z, 1, self.yaw)
        self.ctx.hold(2,1)
        cam = self.obs.cameras['wrist']
        # If the wrist camera is oblique, recenter the field of view.
        focus = principal(cam,self.z)
        if focus is not None:
            delta = np.asarray(center)+offset-focus
            if .047 < np.linalg.norm(delta) < .21:
                self.go(self.obs.tcp[:2]+delta, z)
                self.ctx.hold(2,1)
        return self.obs.cameras['wrist']

    def survey(self):
        front = self.obs.cameras['front']
        early = rings(front,self.z)
        self.rise()
        fresh = rings(self.obs.cameras['front'],self.z)
        pair = choose_pair(fresh+early)
        axis = front.camera_to_world[:2,0]
        axis = axis / max(.01,np.linalg.norm(axis))
        if not pair:
            anchor = principal(front,self.z)
            if anchor is None:
                anchor = self.home[:2]
            # A clear front view and several wrist tiles are complementary
            # when the forearm covers one or both rims.
            pool = fresh+early
            for shift in (.22,-.22,0.):
                pos = anchor + axis*shift
                cam = self.look(pos)
                pool += rings(self.obs.cameras['front'],self.z)
                pool += rings(cam,self.z,pos,True)
                pair = choose_pair(pool)
                if pair:
                    break
        if not pair:
            self.record('no paired rim evidence',len(early),len(fresh))
            return False
        self.record('initial rims',*[np.r_[p.xy,p.radius,p.score] for p in pair],self.z)
        groups = [[p] for p in pair]
        views = [[],[]]
        for j,p in enumerate(pair):
            for off in (0.,.078,-.078):
                cam = self.look(p.xy,axis*off)
                views[j].append(cam)
                choices = rings(cam,self.z,p.xy,True)
                matches = [r for r in choices if np.linalg.norm(r.xy-p.xy) < p.radius*.97]
                if matches:
                    groups[j].append(max(matches,key=lambda r:r.score/(.04+np.linalg.norm(r.xy-p.xy))))
                if len(groups[j]) >= 2 and off != 0.:
                    break
        centers, self.z, self.radius = fit_level(groups,self.z)
        self.high = self.z+.143
        candidates = [[b for cam in cameras for b in packages(cam,xy,self.z,self.radius)]
                      for xy,cameras in zip(centers,views)]
        for j,xy in enumerate(centers):
            if not candidates[j]:
                candidates[j] += packages(self.obs.cameras['front'],xy,self.z,self.radius)
        if abs(np.diff(occupancy(candidates))[0]) < .25:
            for j,xy in enumerate(centers):
                cam = self.look(xy,-axis*.055,.19)
                views[j].append(cam)
                candidates[j].extend(packages(cam,xy,self.z,self.radius))
        evidence = [np.median([covered(cam,xy,self.z,self.radius) for cam in cams])
                    for xy,cams in zip(centers,views)]
        src = source_index(candidates,evidence)
        if src is None:
            # A partly covered rim also supports the occupancy hypothesis.
            visibility = [np.mean([r.score for r in g]) for g in groups]
            src = source_index(candidates,-np.array(visibility))
            if src is None:
                return False
        self.source,self.dest = centers[src],centers[1-src]
        self.record('source, destination, rim z/r',self.source,self.dest,[self.z,self.radius],
                    [len(g) for g in groups],[[max([b.score for b in c if b.kind==k],default=0.) for k in (0,1)] for c in candidates])
        self.initial = [near_box(candidates[src],k) for k in (0,1)]
        return True

    def locate(self, kind, remembered=None):
        # Keep the complete observation, including the short axis and the
        # estimated top plane, even if the identifying panel turns away.
        hint = remembered.xy if remembered is not None else None
        anchor = self.source if hint is None else hint
        pool = []
        for shift in ((0.,0.),(.07,.055),(-.08,-.055)):
            if self.step > 2100 and (remembered is not None or pool):
                break
            cam = self.look(anchor,shift,.24)
            pool.extend(packages(cam,anchor+shift,self.z,self.radius))
            candidate = near_box(pool,kind,hint)
            if candidate and candidate.score > .34:
                break
        if near_box(pool,kind,hint) is None:
            pool.extend(packages(self.obs.cameras['front'],anchor,self.z,self.radius))
        candidate = near_box(pool,kind,hint)
        if remembered is not None and (candidate is None or candidate.score < .4*remembered.score):
            candidate = remembered
        return candidate

    def refine(self,candidate):
        kind = candidate.kind
        if self.step > 2120:
            return candidate
        # Refine the grasp from a closer calibrated wrist view, including
        # narrow side panels whose opposite face is higher above the support.
        cam = self.look(candidate.xy, height=.18)
        narrow = candidate.width < .033
        top = self.z + (.054 if narrow else .027)
        refined = near_box(packages(cam,candidate.xy,self.z,self.radius,top), kind,candidate.xy)
        if refined is not None and np.linalg.norm(refined.xy-candidate.xy)<.055:
            candidate = refined
        self.record('localize',kind,candidate.xy,[candidate.length,candidate.width,candidate.yaw,candidate.score])
        return candidate

    def gap(self):
        return float(np.sum(np.abs(self.obs.fingers_m)))

    def holding(self,kind):
        p = self.obs.tcp[:3].copy()
        seen = any(color_near(cam,p,kind) for cam in self.obs.cameras.values())
        self.record('hold check',self.gap(),int(seen),p)
        return self.gap() > .009 and seen

    def open_clear(self):
        self.ctx.hold(11,1)
        if self.gap() < .057:
            self.go(self.obs.tcp[:2],self.obs.tcp[2]+.012,1,fine=True)
            self.ctx.hold(7,1)
        self.rise()

    def descend(self, xy, floor, grip):
        self.go(xy,max(floor+.048,self.z+.077),grip,fine=True)
        if np.linalg.norm(self.obs.tcp[:2]-xy) > .014:
            return False
        descend_until_contact(self.ctx, floor, rpy=self.rot.copy(),gripper=grip,
                              step_z_m=.011, stall_count=3, stall_tol_m=.001, max_steps=48)
        return self.obs.tcp[2] < floor+.025

    def pick(self, b, retry):
        yaw = align(b.yaw+np.pi/2,self.yaw) + (0.,.12,-.14,.06)[retry%4]
        self.go(b.xy,self.high,1,yaw)
        distance = min(np.linalg.norm(b.xy-xy) for xy in (self.source,self.dest))
        support = self.z - (.023 if distance > self.radius else .010)
        depth = np.clip(.46*(b.top-support),.012,.035)
        floor = support+depth - min(retry,2)*.003
        if not self.descend(b.xy,floor,1):
            self.open_clear()
            return False
        self.ctx.hold(14,-1)
        self.record('close',self.obs.tcp,self.gap())
        self.rise(-1)
        self.ctx.hold(2,-1)
        if self.obs.tcp[2] < self.z+.105 or not self.holding(b.kind):
            self.open_clear()
            return False
        return True

    def land(self, kind):
        target = slots(self.dest,self.radius,self.yaw,kind,self.first)
        self.go(target,self.high,-1,self.yaw)
        if self.gap()<.009:
            self.open_clear()
            return False
        if not self.descend(target,self.z+.012,-1):
            self.rise(-1)
            if self.gap()<.009:
                self.open_clear()
                return False
            # Re-approach with extra elbow clearance. Check the actual
            # landing height and lateral error before opening the jaws.
            self.rot[0] -= .12
            self.go(target,self.high,-1)
            arrived = self.descend(target,self.z+.018,-1)
            self.rot[0] += .12
            if not arrived or np.linalg.norm(self.obs.tcp[:2]-target)>.018:
                self.rise(-1)
                self.go(self.source,self.high,-1)
                self.descend(self.source,self.z+.022,-1)
                self.open_clear()
                return False
        self.record('release',target,self.obs.tcp,self.gap())
        self.open_clear()
        return True

    def verify(self,kind):
        target = slots(self.dest,self.radius,self.yaw,kind,self.first)
        findings = []
        for off in ((0.,0.),(.072,-.05)):
            cam = self.look(self.dest, off, .255)
            findings.extend(packages(cam,self.dest+off,self.z,self.radius))
            b = near_box(findings,kind,target)
            if b and b.score>.20 and np.linalg.norm(b.xy-self.dest) < self.radius*.69:
                self.record('seated',kind,b.xy)
                if kind == 0:
                    self.first = b.xy
                return True, b
        return False, near_box(findings,kind,target)

    def recover(self,kind,prev):
        # Sweep the transfer path, then the outer tabletop on both sides.
        # Shift the metric search window together with the optical field.
        boxes = []
        mid = (self.source+self.dest)/2
        axis = self.dest-self.source
        axis = axis/max(.001,np.linalg.norm(axis))
        side = np.array([axis[1],-axis[0]])
        tiles = (prev,mid,self.source,self.dest,self.source-.108*axis,
                 self.source-.108*side,self.source+.108*side,self.dest+.108*axis)
        for anchor in tiles:
            if self.step > 2100:
                break
            cam = self.look(anchor)
            boxes.extend(packages(cam,anchor,self.z,self.radius))
            best = near_box(boxes,kind,prev)
            if best is not None and best.score>.55:
                break
        return near_box(boxes,kind,prev)

    def transfer(self,kind):
        remembered = None
        search_at = self.source
        retry = 0
        # Budget by actual control progress. Every pick includes a timed
        # closure or a timed open-and-clear, so each round advances time.
        while self.step < 2170:
            if retry and remembered is None:
                proposal = self.recover(kind,search_at)
            elif remembered is not None and self.step > 2060:
                proposal = remembered
            else:
                proposal = self.locate(kind,remembered)
                if proposal is None or (retry >= 2 and proposal is remembered):
                    recovered = self.recover(kind,search_at)
                    if recovered is not None and (proposal is None or recovered.score > .4*proposal.score):
                        proposal = recovered
            if proposal is None and retry == 0:
                proposal = self.initial[kind]
            if proposal is None:
                return False
            # Attempt a recovered proposal in this same round. A closer view
            # can refine its pose, but lack of a match cannot erase it.
            b = self.refine(proposal)
            acquired = self.pick(b,retry)
            retry += 1
            if not acquired:
                remembered, search_at = b, b.xy
                continue
            released = self.land(kind)
            seated, observed = self.verify(kind)
            if seated:
                return True
            # After motion the pre-grasp pose is stale. Use the full box
            # from verification or search the route if it went out of view.
            remembered = observed
            search_at = self.dest if released else (self.source+self.dest)/2
            if remembered is not None:
                search_at = remembered.xy
        return False

    def run(self):
        if self.survey() and self.transfer(0):
            self.transfer(1)


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    task = Transfer(ctx)
    try:
        with ctx.control_deadline(2450):
            task.run()
    except NeedObservation:
        task.record('control boundary')
    return {'summary':ctx.summary()}
