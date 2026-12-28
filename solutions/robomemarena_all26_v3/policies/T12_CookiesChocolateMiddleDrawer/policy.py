"""Open the middle drawer, pack both boxes in order and verify them at rest."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded
from . import vision as vis
from .vision import Z, unit, xy

ACTION_SPACE = 'ee_pose'
DOWN = np.array([np.pi,0.,0.])


def pinch(axis,bias=0.):
    # The TCP's local X axis runs through the opposing pads.
    yaw = np.arctan2(axis[1],axis[0]) % np.pi
    return DOWN+Z*(yaw+bias)


def face(out,slope):
    approach = unit(-out-slope*Z)
    x = unit(Z-approach*(Z@approach))
    if (np.cross(approach,x))[0]<0:
        x *= -1
    return Rotation.from_matrix(np.column_stack([x,np.cross(approach,x),approach])).as_euler('xyz')


def at_height(p,z):
    return p+(z-p[2])*Z


class Transfer:
    def __init__(self,ctx):
        self.ctx = ctx
        self.home = self.tcp.copy()
        self.steps = 0
        self.placed = {}
        self.cab = None
        self.memory = {}
        self.events = []

    @property
    def tcp(self):
        return self.ctx.current.tcp[:3]

    @property
    def gap(self):
        return np.abs(self.ctx.current.fingers_m).sum()

    def camera(self,view='wrist'):
        return self.ctx.current.cameras[view]

    def mark(self,key,*data):
        self.events.append([self.steps,key,*np.round(np.hstack(data),4).tolist()])

    def go(self,target,rpy=DOWN,g=1,*,fine=False,limit=72):
        """Bounded servo with contact/stall detection from measured TCP history."""
        step,tol = (.014,.003) if fine else (.044,.011)
        desired = Rotation.from_euler('xyz',rpy)
        history = []
        for _ in range(limit):
            if self.steps>=2440:
                raise NeedObservation('control reserve')
            now = Rotation.from_euler('xyz',self.ctx.current.tcp[3:6])
            rot = (desired*now.inv()).as_rotvec()
            delta = target-self.tcp
            if np.linalg.norm(delta)<tol and np.linalg.norm(rot)<(.045 if fine else .095):
                return True
            err = np.linalg.norm(delta)+.1*np.linalg.norm(rot)
            if len(history)>=10 and err>history[-10]-.0015:
                break
            history.append(err)
            pos = self.tcp+delta*min(1,step/max(1e-6,np.linalg.norm(delta)))
            turn = Rotation.from_rotvec(rot*min(1,.24/max(np.linalg.norm(rot),1e-6)))
            self.ctx.act(np.r_[pos,(turn*now).as_euler('xyz'),g])
            self.steps+=1
        return False

    def wait(self,n,g=1):
        self.ctx.hold(n,g)
        self.steps+=n

    def rise(self,z,rpy=DOWN,g=1):
        self.go(at_height(self.tcp,max(z,self.tcp[2])),rpy,g)

    def survey(self):
        fronts = [self.camera('front')]
        wrists = [self.camera()]
        right = unit(xy(fronts[0].camera_to_world[:3,0]))
        high = self.home+.098*Z-.025*unit(xy(fronts[0].camera_to_world[:3,2]))

        def capture(point,rpy=DOWN):
            self.go(point,rpy)
            self.wait(3)
            fronts.append(self.camera('front'))
            wrists.append(self.camera())

        capture(high)
        coarse = vis.cabinet(fronts+wrists,self.home[2]-.24)
        direction = coarse.out if coarse else -right
        self.sweep = high+.16*direction
        capture(self.sweep)
        self.table = vis.support(wrists[-2],wrists[-1],self.home)
        self.cab = vis.cabinet(fronts+wrists,self.table)
        if self.cab is None:
            # Oblique views see the top and the projecting handles even if
            # the cabinet lies outside the fixed camera's field of view.
            for sign in (1,-1):
                offset = sign*right
                pose = face(-offset,.66)
                capture(high+.20*offset,pose)
                self.cab = vis.cabinet(fronts+wrists,self.table)
                if self.cab:
                    break
        if self.cab is None:
            return False
        self.clear = self.table+.285
        self.mark('survey',self.table,self.cab.shut,self.cab.out)
        for name in ('cookies','chocolate'):
            box = vis.detect(wrists+fronts,name,self.table,self.cab)
            if box:
                self.memory[name]=box
                self.mark(name,box.center,box.short,box.score)
        return True

    def observe_slide(self):
        for key in ('front','wrist'):
            distance = vis.travel(self.camera(key),self.cab)
            if distance is not None:
                self.cab.travel = distance
                break
        return self.cab.travel

    def open_middle(self):
        cab = self.cab
        if cab.travel>.126:
            return True
        for attempt,slope in enumerate((.27,.42,.18)):
            p = cab.handle
            rpy = face(cab.out,slope)
            approach = cab.out+slope*Z
            self.rise(self.clear)
            self.go(at_height(p+.18*cab.out,self.clear))
            self.go(p+.138*approach,rpy)
            self.wait(4)
            if attempt==0 and cab.travel<.005:
                if not vis.refine(self.camera('front'),self.camera(),cab):
                    vis.refine(cab.view,self.camera(),cab)
                self.mark('refine',cab.shut)
            p = cab.handle
            self.go(p+.038*approach,rpy,fine=True)
            target = p+Z*(0.,-.006,.005)[attempt]-.002*cab.out
            self.go(target,rpy,fine=True)
            self.wait(14,-1)
            start = self.tcp.copy()
            self.mark('engaged',start,self.gap)
            self.go(target+cab.out*(.19-cab.travel),rpy,-1,fine=True,limit=80)
            if self.gap>.005:
                cab.travel = np.clip(cab.travel+(self.tcp-start)@cab.out,0,.19)
            self.mark('pull',self.tcp,self.gap)
            self.wait(10)
            self.go(self.tcp+.090*approach,rpy)
            if vis.travel(self.camera('front'),cab) is None:
                self.observe_slide()
            self.go(at_height(self.tcp,self.clear),DOWN)
            self.wait(4)
            self.mark('extension',self.observe_slide())
            if cab.travel>.126:
                return True
        return cab.travel>.099

    def locate(self,name,retry):
        box = self.memory.get(name)
        if box is None or retry:
            views = [self.camera(),self.camera('front')]
            # Include the transit path in the fresh search after a slip.
            for offset in (np.zeros(3),-.26*self.cab.out,.12*self.cab.across,
                           -.15*self.cab.across,.10*self.cab.out):
                self.go(self.sweep+offset)
                self.wait(3)
                views.extend([self.camera(),self.camera('front')])
                new = vis.detect(views,name,self.table,self.cab)
                if new and new.score<.95:
                    break
            if new:
                box = new
        if box:
            self.memory[name]=box
        return box

    def release(self,rpy):
        self.wait(12)
        if self.gap<.062:
            self.go(self.tcp+.013*Z,rpy,fine=True)
            self.wait(8)
        self.rise(self.clear,rpy)
        self.wait(2)

    def crosses_top(self,start,end):
        # The extended drawer lies below normal transit height. The cabinet
        # itself needs higher clearance on paths to and from its far side.
        cab = self.cab
        for p in np.linspace(start,end,36):
            if (p-cab.shut)@cab.out<.055 and cab.covers(p,margin=.055):
                return True
        return False

    def pickup(self,name,box,bias):
        rpy = pinch(box.short,bias)
        # Pitch along the package length at the outer edge of the arm's reach.
        extension = np.clip((box.center[0]-self.home[0]-.14)*2.3,0,.37)
        rpy[0] -= extension
        if self.crosses_top(self.tcp,box.center):
            self.rise(self.clear+.065,rpy)
            self.go(at_height(box.center,self.clear+.065),rpy,limit=98)
        else:
            self.go(at_height(box.center,self.clear-.055),rpy,limit=98)
        self.go(box.center+.118*Z,rpy)
        self.wait(3)
        fresh = vis.detect([self.camera()],name,self.table,self.cab,box.center)
        if fresh and np.linalg.norm(fresh.center-box.center)<.045 and abs(fresh.short@box.short)>.95:
            box = fresh
        target = at_height(box.center,self.table+.5*box.height)
        self.go(target+.048*Z,rpy,fine=True)
        self.go(target,rpy,fine=True)
        self.wait(15,-1)
        self.mark('pinch',target,self.tcp,self.gap)
        self.go(target+.078*Z,rpy,-1,fine=True)
        evidence = self.print_score(self.tcp,name)
        self.mark('lift',self.tcp,self.gap,evidence)
        if not .026<self.gap<.073 or evidence<.065:
            self.release(rpy)
            return False
        entry = self.cab.handle+.08*self.cab.out
        if self.crosses_top(self.tcp,entry):
            self.rise(self.clear+.065,rpy,-1)
            self.go(at_height(entry,self.clear+.065),rpy,-1,limit=100)
        else:
            self.rise(self.clear-.041,rpy,-1)
        return True

    def print_score(self,point,name):
        return max(vis.evidence(self.camera(key),point,name) for key in ('front','wrist'))

    def seated(self,name,side):
        # Assess colour in a small disc inside this slot, below the rim. The
        # front camera can see the box even when a finger occludes the wrist.
        center = self.cab.slot(side)-.014*Z
        return self.print_score(center,name)

    def inspect_interior(self):
        """Centre the wrist camera over both slots if the front sightline is lost."""
        pose = pinch(self.cab.out)
        offset = Rotation.from_euler('xyz',pose).apply([0.,.05,0.])
        target = self.cab.slot(0)-offset
        self.rise(self.clear)
        self.go(at_height(target,self.clear+.012),pose)
        self.wait(4)
        self.observe_slide()

    def pack(self,name,side):
        cab = self.cab
        slot = cab.slot(side)
        rpy = pinch(cab.out)
        # A slight tilt along the package length gives the elbow room to
        # remain bent when the second slot is near the limit of reach.
        reach = slot[0]-self.home[0]
        tilt = np.clip(3.*(reach-.18),0.,.20)
        rpy[0] -= tilt
        rpy[1] += tilt*.45*cab.out[1]
        # Bleed off forward velocity before the elbow straightens.
        self.go(at_height(slot+.073*cab.out,self.clear),rpy,-1,limit=100)
        self.go(at_height(slot,self.clear-.009),rpy,-1,fine=True)
        if self.gap<.025 or self.print_score(self.tcp,name)<.055:
            self.release(rpy)
            return False
        # Keep the outer pad over the lip and the rear pad off the upper rail.
        self.go(slot+.079*Z,rpy,-1,fine=True)
        self.wait(4,-1)
        self.mark('drop',slot,self.tcp,self.gap)
        self.release(rpy)
        self.wait(3)
        overhead = self.seated(name,side)
        self.go(self.tcp+cab.out*.19,rpy)
        self.wait(4)
        self.observe_slide()
        score = self.seated(name,side)
        if score<=.055 or max(score,overhead)<=.10:
            self.inspect_interior()
            score = self.seated(name,side)
        self.mark('inspect',cab.travel,overhead,score)
        if self.gap>.065 and score>.055 and max(score,overhead)>.10:
            self.placed[name]=side
            return True
        return False

    def fetch(self,name,side):
        for attempt,bias in enumerate((0.,.055,-.07,.02)):
            if self.steps>2110:
                break
            self.rise(self.clear)
            if not self.open_middle():
                break
            box = self.locate(name,attempt)
            if box and self.pickup(name,box,bias) and self.pack(name,side):
                return True
        return False

    def run(self):
        if not self.survey() or not self.open_middle():
            return
        if not self.fetch('cookies',-1) or not self.fetch('chocolate',1):
            return
        # Leave the middle drawer open, move the arm clear and recheck both
        # contents from the unobstructed front after the second withdrawal.
        self.go(at_height(self.home,self.clear))
        self.wait(12)
        self.observe_slide()
        for cycle in range(2):
            scores = {name:self.seated(name,side) for name,side in self.placed.items()}
            if any(value<.08 for value in scores.values()):
                self.inspect_interior()
                for name,side in self.placed.items():
                    scores[name] = max(scores[name],self.seated(name,side))
            missing = []
            for name,value in scores.items():
                self.mark('settled '+name,value)
                if value<.08:
                    missing.append((name,self.placed.pop(name)))
                    self.memory.pop(name,None)
            if not missing or cycle or self.steps>1950:
                break
            # A displaced packet must be reacquired from fresh observations.
            for name,side in missing:
                if not self.fetch(name,side):
                    break


def run_episode(sim,reset_packet):
    ctx = EpisodeContext.from_sandbox(sim,reset_packet)
    task = Transfer(ctx)
    try:
        task.run()
    except EpisodeEnded:
        return {'summary':ctx.summary(),'packed':list(task.placed)}
    except NeedObservation:
        ctx.log('motion_limit',steps=task.steps)
    return {'summary':ctx.summary(),'events':task.events[-2:] if len(task.placed)==2 else task.events,
            'packed':list(task.placed)}
