"""Open the door, place cookies, then bring pudding to the remembered opening."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded, NeedObservation
from poliact.perception.rgb_geometry import diff_change_mask
from .vision import (UP, unit, flat, features, correspondences, support, wood_plane,
                     packages, select, visible, seated, warp)
from .appliance import find_oven, refine_handle

ACTION_SPACE = 'ee_pose'


class TimeLimit(Exception):
    pass


def attitude(jaw, approach, current):
    z = unit(approach)
    # Wrist image horizontal is the negative TCP X axis, parallel to the jaws.
    y = unit(np.cross(z,jaw))
    x = np.cross(y,z)
    if np.dot(x,current[:,0])+np.dot(y,current[:,1]) < 0:
        x,y = -x,-y
    return np.stack((x,y,z),axis=1)


def face(cam, oven):
    return warp(cam,oven.mouth-.33*oven.width*oven.right+.13*oven.height*UP,
                oven.right,UP,.66*oven.width,.70*oven.height)


def changed(before, after):
    if before is None or after is None:
        return 0.
    return np.mean(diff_change_mask(before,after,threshold=20.)>0)


class Cook:
    def __init__(self, ctx):
        self.ctx = ctx
        self.steps = 0
        self.limit = min(2450,(ctx.current.max_steps or 2500)-10)
        self.home = self.pos.copy()
        self.down = attitude(self.rot[:,0],-UP,self.rot)
        self.cloud = []
        self.views = []
        self.view_poses = []
        self.table = None
        self.oven = None
        self.cavity = None
        self.placed = []
        self.events = []

    @property
    def pos(self):
        return np.asarray(self.ctx.current.tcp[:3])

    @property
    def rot(self):
        return Rotation.from_euler('xyz',self.ctx.current.tcp[3:]).as_matrix()

    @property
    def gap(self):
        return float(np.sum(np.abs(self.ctx.current.fingers_m)))

    def cam(self, name='front'):
        return self.ctx.current.cameras[name]

    def event(self, name, *values):
        self.events.append(' '.join([str(self.steps),name]+[str(np.round(v,4).tolist()) for v in values]))

    def step(self, p, r, grip):
        if self.steps >= self.limit:
            raise TimeLimit
        self.ctx.act(np.r_[p,Rotation.from_matrix(r).as_euler('xyz'),grip])
        self.steps += 1

    def stay(self, n, grip):
        p,r = self.pos.copy(),self.rot
        for _ in range(n):
            self.step(p,r,grip)

    def go(self, p, r, grip=1, speed=.042, tol=.012, ticks=75, holding=False):
        # Limit both linear and rotational increments. Watch progress along the
        # requested motion, including when a lip or hinge stops the fingers.
        history = []
        for _ in range(ticks):
            cur = self.rot
            delta = p-self.pos
            rv = Rotation.from_matrix(r @ cur.T).as_rotvec()
            d,angle = np.linalg.norm(delta),np.linalg.norm(rv)
            if d<tol and angle<(.058 if tol<.009 else .105):
                return True
            if holding and self.gap<.009:
                return False
            history.append(d+.10*angle)
            if len(history)>=10 and history[-10]-history[-1]<.0015:
                break
            target = self.pos + delta*min(1.,speed/max(d,1e-7))
            dr = rv*min(1.,.145/max(angle,1e-7))
            self.step(target,Rotation.from_rotvec(dr).as_matrix() @ cur,grip)
        return np.linalg.norm(self.pos-p)<max(.009,tol)

    def rise(self, z, grip=1):
        return self.go(self.pos+UP*max(0.,z-self.pos[2]),self.rot,grip,holding=grip<0)

    def release(self):
        self.stay(12,1)
        if self.gap<.058:
            self.go(self.pos+.009*UP,self.rot,1,.009,.004,12)
            self.stay(6,1)
        return self.gap>.05

    def survey(self):
        front = [self.cam()]
        origin = self.cam().camera_to_world[:3,3]
        lateral = unit(np.cross(UP,flat(origin-self.home)))
        high = self.home+.095*UP
        previous = None
        models = []
        for shift in (0.,.116,-.116,.205,-.205):
            self.go(high+shift*lateral,self.down)
            self.stay(2,1)
            front.append(self.cam())
            self.views.append(self.cam('wrist'))
            self.view_poses.append((self.pos.copy(),self.rot.copy()))
            current = features(self.views[-1])
            if previous is not None:
                self.cloud.extend(correspondences(previous,current))
                wood = wood_plane(self.views[-2],self.views[-1],self.pos)
                if wood is not None:
                    self.table = wood
                elif self.table is None:
                    self.table = support(self.cloud,self.pos)
            previous = current
            if self.table is None:
                continue
            # Include views taken before the plane was known. Keep earlier
            # successful fits across occlusion and a changing plane estimate.
            models.extend(m for f in front if (m:=find_oven(f,self.table)) is not None)
            front.clear()
            if not models:
                models.extend(m for f in self.views if (m:=find_oven(f,self.table)) is not None)
            if models and abs(shift)>=.115 and shift<0:
                break
        if not models:
            return False
        self.oven = max(models,key=lambda m:m[0])[1]
        o = self.oven
        self.clear = self.table+o.height+.108
        # Pair each package with the viewpoint that identified it. A repeat
        # observation from the same angle can recover a partial label.
        sightings = [(b,pose) for cam,pose in zip(self.views,self.view_poses)
                     for b in self.objects([cam])]
        candidates = [b for b,_ in sightings]
        self.identities = [select(candidates,i) for i in (0,1)]
        self.revisit = [next((pose for b,pose in sightings if b is item),None)
                        for item in self.identities]
        self.event('survey',self.table,len(self.cloud),o.base,o.axis,o.width,o.height,o.door(0)[0])
        return True

    def inspect_opening(self, closed_views):
        """Reinspect the original handle from the safe side of the swing."""
        o = self.oven
        h,u,v = o.door(0.)
        r = attitude(-u,v-.42*UP,np.stack((-u,UP,v),axis=1))
        center = h-.145*v+.045*UP
        self.rise(self.clear)
        self.go(flat(center)+self.clear*UP,r)
        votes = []
        for offset,reference in zip((0.,.042),closed_views):
            self.go(center+offset*u,r,1,.035,.007)
            self.stay(2,1)
            current = self.cam('wrist')
            # Compare rectified patches on the door and across the foot of
            # the bar. This excludes background motion and the wrist itself.
            def patch(cam):
                return warp(cam,h-.055*u-.052*UP,u,UP,.11,.104,900)
            old,now = patch(reference),patch(current)
            if old is None or now is None:
                continue
            valid = (np.min(now,axis=2)<170)&(np.min(old,axis=2)<170)
            if valid.mean()<.55 or np.std(old[valid])<6:
                continue
            delta = np.mean(diff_change_mask(old,now,threshold=14.)[valid]>0)
            votes.append(float(delta))
        self.rise(self.clear)
        self.event('wrist opening check',votes)
        # A bar still in its original position is evidence of a missed pull.
        # With both views truncated rely on the measured held arc.
        if not votes:
            return o.angle>1.22
        if np.median(votes)<.12:
            o.angle = 0.
            return False
        return o.angle>1.22 or (o.angle>1.0 and min(votes)>.27)

    def open(self):
        o = self.oven
        before = face(self.cam(),o)
        closed_views = None
        for trial in range(3):
            angle = o.angle
            handle,u,v = o.door(angle)
            r = attitude(-u,v-.42*UP,np.stack((-u,UP,v),axis=1))
            self.rise(self.clear)
            approach = handle-.145*v+.045*UP
            self.go(approach+UP*(self.clear-approach[2]),r)
            self.go(approach,r)
            scans = [self.cam(), self.cam('wrist')]
            self.go(approach+(.042 if trial%2==0 else -.042)*u,r)
            scans.append(self.cam('wrist'))
            if closed_views is None:
                closed_views = scans[1:]
            correction = refine_handle(o,scans,angle)-handle
            o.handle_x += correction@u
            handle = handle+correction
            self.go(handle-.052*v+.016*UP,r,1,.023,.006)
            self.go(handle+(.006+.004*trial)*v,r,1,.012,.004)
            self.stay(14,-1)
            self.event('handle',handle,self.pos,self.gap)
            # Advance on the measured radius. A slipped handle only updates the
            # saved angle as far as the last physically supported pose.
            for t in np.arange(angle+.07,1.84,.07):
                target,u,v = o.door(t)
                r = attitude(u,v-.42*UP,self.rot)
                self.go(target+.004*v,r,-1,.022,.007,12)
                if self.gap<.006 or np.linalg.norm(self.pos-target)>.044:
                    break
                o.angle = t
            self.release()
            self.go(self.pos-.11*v+.03*UP,self.rot)
            self.rise(self.clear)
            self.stay(3,1)
            opened = face(self.cam(),o)
            change = changed(before,opened)
            self.event('swing',o.angle,change)
            verified = change>.13 and o.angle>1.22
            if not verified:
                verified = self.inspect_opening(closed_views)
            if verified:
                # Refine the aperture only when the front view is usable.
                # Both transfers use this same stored frame.
                cols = []
                if opened is not None:
                    g = cv2.cvtColor(opened,cv2.COLOR_RGB2GRAY)
                    cols = np.where(g<np.percentile(g,45))[1]
                frontal = abs(unit(self.cam().camera_to_world[:3,3]-o.mouth)@o.axis)
                dx = np.clip((np.mean(cols)/g.shape[1]-.5)*.66,-.04,.04) if len(cols) and frontal>.55 else 0.
                self.cavity = o.mouth+dx*o.width*o.right, o.axis.copy(), o.right.copy()
                self.empty_view = opened
                self.views.clear()
                self.cloud.clear()
                return True
        return False

    def objects(self, cams):
        return [b for cam in cams for b in packages(cam,self.table,self.oven,self.cloud)]

    def search(self, role, prior=None):
        self.rise(self.clear)
        identity = self.identities[role]
        cue = prior if prior is not None else identity
        items = self.objects([self.cam(),self.cam('wrist')])
        best = select(items,role,cue)
        uncertain = best is None or best.scores[role]<3.6 or np.argmax(best.scores)!=role
        if cue is not None and best is not None:
            uncertain |= np.linalg.norm(flat(cue.center-best.center))>.09
        if uncertain or prior is not None:
            # Revisit the remembered neighborhood and scan farther afield
            # after a displacement. Only current views contribute candidates.
            vantages = [(flat(self.home+dx*self.oven.right)+UP*self.clear,self.down)
                        for dx in (-.16,.13)]
            if identity is not None:
                vantages.insert(0,(flat(identity.center)+UP*self.clear,self.down))
            if self.revisit[role] is not None:
                vantages.insert(0,self.revisit[role])
            for point,rotation in vantages:
                if self.limit-self.steps<260:
                    break
                self.go(point,rotation,1,.042,.006)
                self.stay(2,1)
                items.extend(self.objects([self.cam(),self.cam('wrist')]))
                best = select(items,role,cue)
                if best is not None and best.scores[role]>4.8 and np.argmax(best.scores)==role:
                    break
            # A label can vanish from all current masks without the package
            # moving. Outside the door sweep retain the survey estimate for a
            # close wrist search and a physical attempt if still unobserved.
            if identity is not None and (best is None or best.scores[role]<3.6 or np.argmax(best.scores)!=role):
                o = self.oven
                hinge = o.base-.46*o.side*o.width*o.right
                clear_of_swing = np.linalg.norm(flat(identity.center-hinge))>o.width+.06
                if clear_of_swing or visible(self.cam(),identity.center,identity.signature):
                    best = select(items+[identity],role,cue)
            if best is None:
                best = cue
        return best

    def center(self, box, role):
        previous = None
        for offset in (.05,-.045,0.):
            hover = flat(box.center)+UP*(self.table+max(.195,box.height+.135))
            self.go(flat(hover)+UP*max(self.pos[2],hover[2])+offset*self.oven.right,self.down)
            self.go(hover+offset*self.oven.right,self.down)
            self.stay(1,1)
            cam = self.cam('wrist')
            current = features(cam)
            if previous is not None:
                self.cloud.extend(correspondences(previous,current))
            previous = current
            close = [b for b in self.objects([cam]) if np.linalg.norm(flat(b.center-box.center))<.092]
            if close:
                box = select(close,role,box)
        return box

    def pick(self, box, trial):
        yaw = (0.,.065,-.065,0.)[trial%4]
        jaw = Rotation.from_rotvec(UP*yaw).apply(box.short)
        r = attitude(jaw,-UP,self.rot)
        pad = max(.005,box.height*(.48 if trial%2==0 else .34))
        p = flat(box.center)+UP*(self.table+pad)
        self.go(p+UP*(.055+.55*box.height),r,1,.026,.006)
        self.go(p,r,1,.012,.0015)
        # Thin cartons need overlap at the pad before closing. Maintain the
        # target through closure so the fingertips cannot ride over the lid.
        for _ in range(15):
            self.step(p,r,-1)
        self.event('pinch',p,box.short,box.width,box.height,self.pos,self.gap)
        if self.gap<.009:
            return False
        self.go(self.pos+UP*.07,r,-1,.021,.006,holding=True)
        if not self.rise(self.clear,-1) or self.gap<.009:
            return False
        for delta in (0.,.035):
            if delta:
                self.go(self.pos+UP*delta,r,-1,holding=True)
            if self.gap>=.009 and any(visible(self.cam(name),self.pos,box.signature) for name in ('front','wrist')):
                self.event('lift',self.pos,self.gap)
                return True
        return False

    def insert(self, box, role):
        o = self.oven
        mouth,v,u = self.cavity
        offset = (.137 if role==0 else -.072)*o.width*o.side
        lip = mouth+offset*u+UP*.555*o.height
        # Bring the palm through the middle while aiming the fingers toward
        # the selected side. The outer knuckle then trails the leading edge.
        skew = (-.27 if role==0 else .14)*o.side
        r = attitude(-u-skew*v,v-skew*u-.29*UP,np.stack((-u,UP,v),axis=1))
        # Descend well away from the swing panel. Approach the hinge-side
        # slot diagonally only after the palm is below the top rail.
        entry = lip-.127*v+role*.155*o.width*o.side*u
        high = flat(entry)+self.clear*UP
        if not self.go(high,self.rot,-1,holding=True):
            return False
        if not self.go(high,r,-1,holding=True) and self.gap<.009:
            return False
        if not self.go(entry,r,-1,.032,.008,holding=True):
            self.event('entry contact',self.pos,self.gap)
            entry = entry+.036*o.side*u
            if not self.go(entry,r,-1,.024,.01,holding=True):
                return False
        before = self.empty_view
        destination = lip+v*.29*o.width
        self.go(destination,r,-1,.014,.005,95,holding=True)
        depth = float((self.pos-mouth)@v)
        if depth<.050 and self.gap>.009:
            self.event('lip contact',self.pos,depth)
            adjust = -.014*u*np.sign(offset)-.009*UP
            self.go(self.pos-.022*v+adjust,r,-1,.012,.006,25,holding=True)
            self.go(destination+adjust,r,-1,.016,.005,62,holding=True)
            depth = float((self.pos-mouth)@v)
        self.event('insert',role,self.pos,depth,self.gap)
        if depth<.008 and self.gap>=.009:
            self.go(entry,r,-1,.018,.008,holding=True)
            return False
        released = self.release()
        self.go(self.pos+.013*UP,r,1,.011,.004,18)
        self.go(self.pos-v*(max(0.,depth)+.045),r,1,.017,.007,45)
        self.go(entry+.013*UP,r,1,.022,.007,50)
        self.stay(4,1)
        seat = seated(self.cam('wrist'),o,role,self.placed)
        self.rise(self.clear)
        after = face(self.cam(),o)
        change = changed(before,after)
        outside = [b for b in self.objects([self.cam()]) if np.linalg.norm(flat(b.center-lip))<.19 and b.scores[role]>3.5 and np.argmax(b.scores)==role]
        self.event('seat',role,change,seat if seat is not None else 0,self.gap,len(outside))
        if released and not outside and (seat is not None or (depth>.047 and change>.035)):
            self.empty_view = after
            self.placed.append((role,seat.copy() if seat is not None else lip+depth*v))
            return True
        return False

    def transfer(self, role):
        box = None
        for trial in range(4):
            if self.limit-self.steps<185:
                break
            box = self.search(role,box)
            if box is None:
                continue
            box = self.center(box,role)
            self.event('target',role,box.center,box.scores,box.signature)
            if self.pick(box,trial) and self.insert(box,role):
                return True
            self.release()
            self.rise(self.clear)
        return False

    def run(self):
        try:
            if self.survey() and self.open() and self.transfer(0):
                self.transfer(1)
        except (EpisodeEnded,TimeLimit,NeedObservation):
            pass
        return {'summary':self.ctx.summary(),'events':self.events}


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    return Cook(ctx).run()
