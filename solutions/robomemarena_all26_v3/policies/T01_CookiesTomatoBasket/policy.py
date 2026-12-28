"""Ordered tabletop transfers with an episode-local, visually registered basket."""
from dataclasses import dataclass, replace
import numpy as np
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded
from .vision import (Target, HEIGHT, distance, centre, support_height, detect, fuse,
                     candidates, visible_near, colour_masks, plane_xy)

ACTION_SPACE = 'ee_pose'


def unit(a):
    return a/max(np.linalg.norm(a),1.e-8)


def perpendicular(a):
    return np.array([-a[1],a[0]])


def yaw_near(axis,base):
    theta = np.arctan2(axis[1],axis[0])
    return base+(theta-base+np.pi/2)%np.pi-np.pi/2


def same_site(a,b):
    radius = .084 if a.kind=='basket' else .048
    return a.kind==b.kind and distance(a.xyz,b.xyz)<radius


class Sightings:
    """Retain last observations through occlusions and associate failures spatially."""
    def __init__(self):
        self.targets = []
        self.failed = []

    def update(self,observations,only=None):
        fresh = sorted(observations,key=lambda t:-t.score)
        for old in self.targets:
            if only and old.kind!=only:
                fresh.append(old)
            elif not any(same_site(old,t) for t in observations):
                # A lower-confidence fallback remains available even after several missed views.
                fresh.append(replace(old,score=.80*old.score))
        self.targets = fresh

    def misses(self,target):
        return sum(same_site(target,t) for t in self.failed)

    def ranked(self,kind):
        return sorted(candidates(self.targets,kind),key=self.misses)

    def baskets(self):
        rims = self.ranked('basket')
        if not rims:
            return []
        fewest = self.misses(rims[0])
        return [r for r in rims if self.misses(r)==fewest]


def choose_basket(rims,source,other,shoulder):
    def cost(b):
        travel = distance(b.xyz,source.xyz)
        if other is not None:
            travel += distance(b.xyz,other.xyz)
        reach = distance(b.xyz,shoulder)
        return .45*travel + reach + 5*max(0.,reach-.68) - .035*np.log(.05+b.score)
    # The task has two liners. Prefer repeated, high-confidence outlines before
    # comparing reach so a transient patch of the moving white arm can't win on distance.
    pair = sorted(rims,key=lambda b:-b.score)[:2]
    return min(pair,key=cost)


@dataclass
class Packing:
    rim: Target
    box_side: np.ndarray
    seated: bool = False

    @staticmethod
    def plan(rim,source):
        side = rim.axis.copy()
        if rim.size[1]>.85*rim.size[0] and abs(side@source.axis)>.707:
            side = perpendicular(side)
        if np.dot(source.xyz[:2]-rim.xyz[:2],side)<0:
            side = -side
        return Packing(rim,side)

    def slot(self,kind):
        # Reserve margin for the tapered walls and for the can's wider bottom edge.
        span = np.clip(np.mean(self.rim.size),.15,.17)
        offset = span*(.175 if kind=='cookies' else -.135)
        return self.rim.xyz[:2]+self.box_side*offset

    def refresh(self,rims):
        if not rims:
            return
        closest = min(rims,key=lambda b:distance(b.xyz,self.rim.xyz))
        # Never change identity because another basket becomes more visible.
        if distance(closest.xyz,self.rim.xyz)<.049 and closest.score>.22:
            a = closest.axis
            if abs(a@self.box_side)<.707:
                a = perpendicular(a)
            self.box_side = a*np.sign(a@self.box_side)
            self.rim = closest


class Transfer:
    def __init__(self,ctx):
        self.ctx = ctx
        self.home = ctx.current.tcp.copy()
        self.table = self.home[2]-.24  # initial estimate only, refine using package stereo
        self.clearance = self.home[2]+.02
        self.yaw = self.home[5]
        self.packing = None
        self.scene = Sightings()
        self.events = []
        front = ctx.current.cameras['front']
        self.across = unit(front.camera_to_world[:2,0])
        self.back = unit(front.camera_to_world[:2,2])
        self.shoulder = self.home[:2]+.445*self.back

    @property
    def obs(self):
        return self.ctx.current

    @property
    def tcp(self):
        return self.obs.tcp

    @property
    def wrist(self):
        return self.obs.cameras['wrist']

    @property
    def gap(self):
        return float(np.sum(abs(self.obs.fingers_m)))

    @property
    def remaining(self):
        return min(2500,self.obs.max_steps or 2500)-self.obs.ref.step

    def event(self,name,*data):
        self.events.append([int(self.obs.ref.step),name]+[np.round(np.asarray(v,float),4).tolist() for v in data])

    def move(self,xy,z,grip=1,yaw=None,fine=False,ticks=84):
        if yaw is not None:
            self.yaw = (yaw+np.pi)%(2*np.pi)-np.pi
        goal = np.r_[xy,z]
        try:
            self.ctx.move(goal,[np.pi,0,self.yaw],gripper=grip,max_ticks=ticks,
                          tolerance_m=.002 if fine else .011,
                          max_step_m=.012 if fine else (.030 if grip<0 else .041),
                          rotation_tolerance_rad=.045 if fine else .08)
        except NeedObservation:
            pass
        return np.linalg.norm(self.tcp[:3]-goal)<(.012 if fine else .028)

    def rise(self,grip=1):
        if self.tcp[2]<self.clearance-.011:
            self.move(self.tcp[:2],self.clearance,grip)
        return self.tcp[2]>=self.clearance-.026

    def open_and_clear(self):
        self.ctx.hold(12,1)
        if self.gap<.065:
            self.move(self.tcp[:2],self.tcp[2]+.018,1,fine=True,ticks=16)
            self.ctx.hold(8,1)
        self.rise()

    def survey(self,initial=False):
        views = [(self.obs.cameras['front'],False),(self.wrist,True)]
        if not self.rise():
            self.scene.update(fuse(views,self.table))
            return
        base = self.home[:2]
        for shift in (-.11,.11):
            self.move(base+self.across*shift+self.back*.067,self.clearance,1,self.home[5],ticks=62)
            self.ctx.hold(2,1)
            views.append((self.wrist,True))
        views.append((self.obs.cameras['front'],False))
        if initial:
            self.table = support_height(views,self.table)
        observed = fuse(views,self.table)
        for direction in (-1,1):
            complete = len(candidates(observed,'basket'))>=2 and all(candidates(observed,k) for k in ('cookies','sauce'))
            if complete or self.remaining<380:
                break
            optical = centre(self.wrist,self.table+.05)
            delta = self.tcp[:2]-optical if optical is not None else np.zeros(2)
            aim = base+direction*self.back*.155+np.clip(delta,-.10,.10)
            self.move(aim,self.clearance,1,self.home[5],ticks=60)
            self.ctx.hold(2,1)
            views.extend([(self.wrist,True),(self.obs.cameras['front'],False)])
            observed = fuse(views,self.table)
        self.scene.update(observed)
        rims = candidates(self.scene.targets,'basket')[:2]
        self.clearance = max([self.table+.233]+[b.xyz[2]+.109 for b in rims])
        if self.packing:
            self.packing.refresh(rims)
        self.event('survey',self.table,*[t.xyz for t in observed[:6]])

    def align(self,obj,yaw):
        if not self.rise():
            return None
        self.move(obj.xyz[:2],self.clearance,1,yaw)
        for i,gate in enumerate((.054,.024)):
            if i:
                self.move(obj.xyz[:2],self.table+.154,1,fine=True,ticks=56)
            self.ctx.hold(2,1)
            near = candidates(detect(self.wrist,self.table,True,obj.kind),obj.kind,obj.xyz)
            if near and distance(near[0].xyz,obj.xyz)<gate and near[0].score>.37:
                obj = near[0]
        return obj

    def descend(self,xy,z,grip):
        # Keep the lateral setpoint through contact and stop on sustained vertical stall.
        self.move(xy,z+.041,grip,fine=True,ticks=55)
        start = self.tcp[2]
        for i in range(36):
            if self.tcp[2]<=z+.0015:
                break
            self.ctx.act(np.r_[xy,max(z,self.tcp[2]-.011),np.pi,0,self.yaw,grip].tolist())
            if i%5==4:
                if start-self.tcp[2]<.0015:
                    break
                start = self.tcp[2]

    def pick(self,obj,attempt):
        box = obj.kind=='cookies'
        # The pad separation is along tool X. Close across the narrow side of the carton.
        jaw = perpendicular(obj.axis) if box or obj.tipped else self.across
        yaw = yaw_near(jaw,self.home[5])
        if attempt:
            yaw += (.047 if box else .64)*(1 if attempt%2 else -1)
        obj = self.align(obj,yaw)
        if obj is None:
            return False
        if box:
            self.yaw = yaw_near(perpendicular(obj.axis),self.yaw) + (yaw-yaw_near(jaw,self.home[5]))
        grip_z = self.table + (.010 if box else (.033 if obj.tipped else .041)) - .003*min(attempt,2)
        self.descend(obj.xyz[:2],grip_z,1)
        self.ctx.hold(14,-1)
        self.event('close',self.tcp,self.gap)
        if self.gap<.018:
            return False
        self.move(self.tcp[:2],self.tcp[2]+.055,-1,fine=True,ticks=42)
        if self.gap<.018 or not self.rise(-1):
            return False
        self.ctx.hold(2,-1)
        held = any(visible_near(c,obj.kind,self.tcp[:3],.056) for c in (self.wrist,self.obs.cameras['front']))
        self.event('lift',self.tcp,self.gap,held)
        return held and self.gap>.018

    def verify(self,kind):
        # Look down into the liner after withdrawal. Demand package pixels inside its footprint.
        pack = self.packing
        z = self.table+HEIGHT[kind]+.016
        for i in range(2):
            focus = centre(self.wrist,z)
            if focus is not None:
                offset = pack.rim.xyz[:2]-focus+i*.045*self.back
                self.move(self.tcp[:2]+np.clip(offset,-.095,.095),self.clearance)
                self.ctx.hold(3,1)
            pack.refresh(detect(self.wrist,self.table,True,'basket'))
            masks = colour_masks(self.wrist.rgb)
            mask = masks[kind] if kind=='cookies' else masks[kind]|masks['green']
            y,x = np.nonzero(mask)
            if len(x)<15:
                continue
            xy = plane_xy(self.wrist,np.column_stack((x,y)),z)
            local = (xy-pack.rim.xyz[:2])@np.stack([pack.box_side,perpendicular(pack.box_side)]).T
            near = local[(abs(local)<.115).all(1)]
            pitch = (self.wrist.camera_to_world[2,3]-z)/self.wrist.intrinsics[0,0]
            if len(near)*pitch**2 < .00038:
                continue
            center = np.median(near,axis=0)
            self.event('seat',center,len(near),self.gap)
            if (abs(center)<.063).all() and ((abs(near)<.078).all(1)).mean()>.66 and self.gap>.063:
                return True
        return False

    def plan(self,obj,rims):
        others = self.scene.ranked('sauce')
        rim = choose_basket(rims,obj,others[0] if others else None,self.shoulder)
        self.packing = Packing.plan(rim,obj)

    def carry(self,obj):
        # Try the alternative while still holding the box. After confirmed seating
        # the only legal destination is the remembered rim, even on a failed transit.
        for leg in range(2):
            pack = self.packing
            axis = pack.box_side if obj.kind=='cookies' else perpendicular(pack.box_side)
            radial = unit(pack.rim.xyz[:2]-self.shoulder)
            turn = np.arctan2(radial@perpendicular(-self.back),radial@(-self.back))
            yaw = yaw_near(axis,self.home[5]+turn)
            if not self.rise(-1):
                return False
            reached = self.move(pack.slot(obj.kind),self.clearance,-1,yaw,ticks=125)
            if self.gap<.018:
                return False
            if reached:
                return True
            if pack.seated:
                # Change wrist angle to relieve a joint limit without changing baskets.
                self.move(self.tcp[:2],self.clearance,-1,yaw+.32,ticks=30)
                continue
            self.scene.failed.append(pack.rim)
            alternatives = [r for r in self.scene.baskets() if not same_site(pack.rim,r)]
            if not alternatives or leg:
                return False
            self.plan(obj,alternatives)
        return False

    def place(self,obj):
        kind = obj.kind
        pickup_yaw = self.yaw
        if not self.carry(obj):
            # A stalled arm may still hold the package well outside the opening.
            # Try to set it back down at the observed pickup site before re-surveying.
            if self.gap>.018 and self.rise(-1):
                if self.move(obj.xyz[:2],self.clearance,-1,pickup_yaw,ticks=120):
                    self.descend(obj.xyz[:2],self.table+HEIGHT[kind]*.5+.012,-1)
            return False
        pack = self.packing
        # The load occludes one side of the rim. Use the last unobstructed registration.
        z = pack.rim.xyz[2]+(.014 if kind=='cookies' else -.037)
        self.descend(pack.slot(kind),z,-1)
        if self.tcp[2]>z+.025 and self.gap>.018:
            self.rise(-1)
            inner = .5*(pack.slot(kind)+pack.rim.xyz[:2])
            self.move(inner,self.clearance,-1,fine=True,ticks=32)
            self.descend(inner,z,-1)
        self.event('release',self.tcp,self.gap)
        self.open_and_clear()
        self.ctx.hold(5,1)
        verified = self.verify(kind)
        if not verified and not pack.seated:
            self.scene.failed.append(pack.rim)
        return verified

    def update_sauce(self):
        live = detect(self.obs.cameras['front'],self.table,False,'sauce')
        self.scene.update(live,only='sauce')

    def run(self):
        self.survey(initial=True)
        for kind in ('cookies','sauce'):
            for attempt in range(6):
                if attempt:
                    self.open_and_clear()
                    if self.remaining>400:
                        self.survey()
                if self.remaining<195:
                    return
                options = self.scene.ranked(kind)
                if not options:
                    continue
                obj = options[0]
                if self.packing is None or not self.packing.seated:
                    baskets = self.scene.baskets()
                    if not baskets:
                        continue
                    self.plan(obj,baskets)
                self.event(kind,obj.xyz,self.packing.rim.xyz,self.packing.slot(kind))
                if not self.pick(obj,self.scene.misses(obj)):
                    self.scene.failed.append(obj)
                    continue
                if not self.place(obj):
                    # A slip may leave the package at a new site. Prefer fresh alternatives.
                    self.scene.failed.append(obj)
                    continue
                if kind=='cookies':
                    self.packing.seated = True
                    self.update_sauce()
                break
            else:
                self.open_and_clear()
                return


def run_episode(sim,reset_packet):
    ctx = EpisodeContext.from_sandbox(sim,reset_packet)
    transfer = Transfer(ctx)
    try:
        with ctx.control_deadline(min(2480,(ctx.current.max_steps or 2500)-2)):
            transfer.run()
    except (EpisodeEnded,NeedObservation):
        pass
    return {'summary':ctx.summary(),'transfers':str([ev for ev in transfer.events if ev[1] in ('close','release','seat')])}
