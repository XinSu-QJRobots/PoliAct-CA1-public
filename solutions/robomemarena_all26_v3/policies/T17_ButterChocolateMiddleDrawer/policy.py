"""Visually survey the table, open the middle drawer and pack in order."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.perception.rgb_geometry import intersect_horizontal_plane
from . import vision as vis
from . import fixture
from .vision import UP, length, xyunit

ACTION_SPACE = 'ee_pose'


class StopMotion(Exception):
    pass


def downward(yaw):
    return Rotation.from_euler('xyz', [np.pi,0,yaw])


def closest_axis(rot, angle):
    return min([downward(angle+k*np.pi) for k in range(2)], key=lambda r:(rot.inv()*r).magnitude())


class Arm:
    def __init__(self, ctx):
        self.ctx = ctx
        self.home = self.pos.copy()
        self.high = self.home[2]+.10
        self.stop = min(self.obs.max_steps or 2500,2500)-15
        self.top = downward(self.obs.tcp[5])

    @property
    def obs(self):
        return self.ctx.current

    @property
    def pos(self):
        return self.obs.tcp[:3]

    @property
    def rot(self):
        return Rotation.from_euler('xyz', self.obs.tcp[3:6])

    @property
    def gap(self):
        return abs(self.obs.fingers_m).sum()

    @property
    def front(self):
        return self.obs.cameras['front']

    @property
    def wrist(self):
        return self.obs.cameras['wrist']

    @property
    def left(self):
        return self.stop-self.obs.ref.step

    def act(self, p, r, g):
        if self.left<=0 or self.obs.terminal:
            raise StopMotion
        self.ctx.act(np.r_[p,r.as_euler('xyz'),g])

    def hold(self, ticks, grip):
        p, r = self.pos.copy(), self.rot
        for _ in range(ticks):
            self.act(p,r,grip)

    def move(self, p, r, g=1, step=.042, tol=.009, ticks=65):
        """Limit Cartesian and angular increments and detect contact stalls."""
        history = []
        for _ in range(ticks):
            delta = p-self.pos
            rv = (r*self.rot.inv()).as_rotvec()
            if length(delta)<tol and length(rv)<.04:
                return True
            history.append(self.pos.copy())
            if len(history)>10 and length(history[-10]-self.pos)<.0016 and length(rv)<.055:
                break
            q = self.pos+delta*min(1,step/max(length(delta),1e-7))
            dr = Rotation.from_rotvec(rv*min(1,.23/max(length(rv),1e-7)))
            self.act(q,dr*self.rot,g)
        return False

    def lift(self, z, r, g, **kw):
        self.move(self.pos+(z-self.pos[2])*UP,r,g,**kw)

    def look(self, target, r, height):
        self.lift(height,r,1)
        for _ in range(2):
            cam = self.wrist
            h,w = cam.rgb.shape[:2]
            hit = intersect_horizontal_plane(cam,w*.5,h*.5,target[2])
            if hit is None:
                break
            delta = target-hit
            if length(delta)<.012:
                break
            self.move(self.pos+delta*min(.97,.37/length(delta)),r)
        self.hold(2,1)
        return self.wrist


class Packing:
    def __init__(self, ctx):
        self.arm = a = Arm(ctx)
        self.views = []
        self.drawer = None
        self.items = {}
        self.placed = {}
        self.releases = {}
        self.occluded = set()
        self.table = a.home[2]-.26
        self.toward = xyunit(a.front.camera_to_world[:3,3]-a.home)
        self.cross = np.cross(UP,self.toward)
        self.center = a.home+.04*self.toward
        self.center[2] = self.table

    def survey(self):
        a = self.arm
        front = [a.front]
        self.views = [a.wrist]
        a.lift(a.high,a.top,1)
        self.views.append(a.wrist)
        for shift in (.08,-.095):
            target = self.center-.128*self.toward+shift*self.cross
            self.views.append(a.look(target,a.top,a.high))
        front.append(a.front)
        self.table = vis.support(self.views[1:],self.table)
        self.center[2] = self.table
        a.high = self.table+.339
        # A roof may only be visible on the initial central wrist sweep.
        candidates = [fixture.cabinet(c,self.table) for c in front+self.views]
        if max(s for s,d in candidates)<.4:
            for sign in (-1,1):
                self.views.append(a.look(self.center+sign*.218*self.cross,a.top,a.high+.052))
                front.append(a.front)
                candidates.extend(fixture.cabinet(c,self.table) for c in (a.front,a.wrist))
        quality,self.drawer = max(candidates,key=lambda t:t[0])
        print('survey',self.table,self.drawer,quality,flush=True)
        for name in vis.SIZES:
            self.items[name] = vis.best_box(self.views+front,name,self.table,self.drawer)
        print('packages',self.items,flush=True)

    def release(self, rot):
        a = self.arm
        a.hold(14,1)
        if a.gap<.068:
            a.move(a.pos+.009*UP,rot,1,.01,.003,12)
            a.hold(8,1)

    def pull(self):
        a,d = self.arm,self.drawer
        n = d.outward
        for tilt,penetration,correction in ((.23,.006,0.),(.34,.011,-.006),(.14,.013,.005)):
            if a.left<440:
                break
            # Jaw separation is local X. Put one finger above and one below.
            approach = -n*np.cos(tilt)-UP*np.sin(tilt)
            rot = Rotation.from_matrix(np.stack([np.cross(-d.side,approach),-d.side,approach],axis=1))
            rot2 = rot*Rotation.from_euler('z',np.pi)
            r = min((rot,rot2),key=lambda v:(a.top.inv()*v).magnitude())
            start = d.handle+correction*UP
            a.lift(a.high,a.top,1)
            outside = start+.083*n+.018*UP
            a.move(outside+(a.high-outside[2])*UP,a.top)
            a.move(outside,r,1,.032,.006,60)
            a.move(start-penetration*n,r,1,.013,.0025,46)
            a.hold(16,-1)
            anchor = a.pos.copy()
            gap = a.gap
            print('engaged',anchor,'error',anchor-start,'gap',gap,'approach',a.rot.as_matrix()[:,2],flush=True)
            a.move(start+(.191-d.travel)*n,r,-1,.015,.004,80)
            a.hold(3,-1)
            hint = np.clip(d.travel+(a.pos-anchor)@n,0,.21)
            grip = a.gap
            handle_z = a.pos[2]
            self.release(r)
            a.move(a.pos+.066*n,r,1,.019)
            a.move(a.pos+.094*UP+.02*n,a.top,1,.022)
            a.lift(a.high,a.top,1)
            seen = fixture.slide(a.front,d,hint)
            print('drawer travel',hint,seen,'gap at end',grip,flush=True)
            if seen is None:
                cam = a.look(start+n*.09,a.top,a.high)
                seen = fixture.slide(cam,d,hint)
            if seen is not None:
                d.travel = seen
            elif min(grip,gap)>.007:
                d.travel = hint
            if d.travel>.115:
                d.refine_center(a.wrist,handle_z)
                break
        return d.travel>.078

    def locate(self, name, retry):
        a = self.arm
        prev = self.items.get(name)
        target = self.center if prev is None else prev.xyz
        cams = [a.front,a.look(target,a.top,a.high)]
        box = vis.best_box(cams,name,self.table,self.drawer)
        if retry or box is None or box.score<.65:
            for offset in (.16,-.16):
                cams.append(a.look(self.center+offset*self.cross,a.top,a.high))
            box = vis.best_box(cams+[a.front],name,self.table,self.drawer)
        if box is None:
            box = prev
        if box is None:
            return None
        cam = a.look(box.xyz,a.top,self.table+.20)
        fine = vis.best_box([cam],name,self.table,self.drawer,box.xyz)
        if fine is not None and length(fine.xyz-box.xyz)<.052:
            box = fine
        self.items[name] = box
        return box

    def held(self, name):
        a = self.arm
        # A held box projects large in the wrist, immediately between the jaws.
        width = .039 if name=='butter' else .046
        mass = vis.evidence(a.wrist,name,a.pos-.009*UP)
        return abs(a.gap-width)<.011 and mass>550*(a.wrist.rgb.shape[1]/640.)**2

    def pick(self, name, box, trial):
        a = self.arm
        rot = closest_axis(a.rot,box.yaw+np.pi/2+(0,.09,-.09,.04)[trial])
        z = self.table+(.014 if name=='butter' else .018)
        p = box.xyz.copy()
        p[2] = z
        a.move(p+.14*UP,rot)
        a.move(p+.05*UP,rot,1,.024,.004)
        a.move(p,rot,1,.012,.0025,36)
        a.hold(16,-1)
        print('contact',name,box,'tcp',a.pos,'width',a.gap,flush=True)
        a.lift(z+.094,rot,-1,step=.015)
        a.hold(2,-1)
        print('lift',a.pos,'gap',a.gap,'visual',self.held(name),flush=True)
        if not self.held(name):
            return False
        a.lift(a.high,rot,-1,step=.033)
        return self.held(name)

    def pack(self, name, slot):
        a,d = self.arm,self.drawer
        # Open across the drawer, keeping the palm clear of the upper pull
        # and the second pair of fingertips clear of the first box.
        heading = np.arctan2(d.side[1],d.side[0])
        rot = closest_axis(Rotation.from_euler('z',1.25)*a.top,heading)
        p = d.slot(slot)
        # Approach over the open lip to keep the elbow bent at long reach.
        gate = p+.145*d.outward-.028*slot*d.side
        gate[2] = a.high
        a.move(gate,rot,-1,.037,ticks=105)
        if not self.held(name):
            return False
        a.move(p+.106*UP+.026*d.outward,rot,-1,.026,.008)
        a.move(p+.078*UP,rot,-1,.018,.004,30)
        # Stop promptly on a vertical stall, even when contact is moving
        # the drawer sideways. The carton can settle the last few cm.
        z0 = a.pos[2]
        for _ in range(6):
            if a.move(p+.024*UP,rot,-1,.013,.004,4):
                break
            if z0-a.pos[2]<.002:
                break
            z0 = a.pos[2]
        a.hold(3,-1)
        print('deposit',name,p,'at',a.pos,'gap',a.gap,flush=True)
        if length((a.pos-p)[:2])>.029:
            return False
        # The upper drawer can hide a correctly seated carton. Preserve
        # the measured release pose only after a verified carry, a low
        # aligned descent, sustained finger contact and full reopening.
        release_pose = a.pos.copy()
        contact = .023 < a.gap < .060
        self.release(rot)
        if contact and a.gap>.066 and abs(release_pose[2]-p[2])<.085:
            self.releases[name] = release_pose
        a.lift(min(a.high,p[2]+.125),rot,1,step=.021)
        a.hold(4,1)
        cam = a.look(p,a.top,a.high)
        count = vis.evidence(cam,name,p,.042)
        print('placed',name,p,'evidence',count,flush=True)
        if count<65:
            cam = a.look(p-.035*d.side+.04*d.outward,a.top,a.high)
            if vis.evidence(cam,name,p)<50 and vis.evidence(a.front,name,p)<10:
                if name not in self.releases:
                    return False
                # Distinguish an escape onto the table from disappearance
                # under the overhang. Require a fresh, plausible match to
                # override the in-drawer release and retry a tabletop grasp.
                outside = vis.best_box([a.front,cam],name,self.table,d)
                if outside is not None and outside.score>1.2:
                    self.items[name] = outside
                    del self.releases[name]
                    return False
                self.occluded.add(name)
        self.placed[name] = p
        return True

    def run(self):
        self.survey()
        if self.drawer is None or not self.pull():
            return
        for name,slot in (('butter',1),('chocolate',-1)):
            for trial in range(4):
                if self.arm.left<165:
                    break
                box = self.locate(name,trial)
                if box is not None and self.pick(name,box,trial) and self.pack(name,slot):
                    break
                self.release(self.arm.rot)
                self.arm.lift(self.arm.high,self.arm.rot,1)
            if name not in self.placed:
                break


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim,reset_packet)
    plan = Packing(ctx)
    try:
        plan.run()
    except StopMotion:
        pass
    return {'summary':ctx.summary(), 'placed':list(plan.placed),
            'inferred_after_release':sorted(plan.occluded)}
