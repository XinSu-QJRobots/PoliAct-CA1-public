"""Remember the initially occupied cabinet, then transfer pudding and butter."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded
from poliact.perception.rgb_geometry import pixel_ray, project_points, diff_change_mask
from .vision import (View, on_plane, table_height, faces, pair_cabinets, packages,
                     role_score, select, signals, blue_ink, on_top)

ACTION_SPACE = 'ee_pose'


def wrap(angle):
    return (angle+np.pi/2)%np.pi-np.pi/2


def unit(x):
    return x/max(np.linalg.norm(x),1e-7)


def slot(dst,k,pudding=None):
    """Keep butter clear of the observed resting position of the pudding."""
    offset = .214*dst.size[0]
    if k==0:
        return dst.xy-offset*dst.axis
    if pudding is not None:
        along = (pudding.xy-dst.xy)@dst.axis
        extent = np.max(np.abs((pudding.corners()-pudding.xy)@dst.axis))
        # Reserve half a butter pack plus a margin at both the rim and load.
        spacing = max(.04,extent)+.04
        offset = min(dst.size[0]/2-.04,max(offset,spacing-abs(along)))
        if along>0:
            offset = -offset
    return dst.xy+offset*dst.axis


def patch(cam, p, radius):
    uv,d = project_points(cam, np.asarray([p]))
    if d[0]<=0 or not np.all(np.isfinite(uv)):
        return None
    u,v = np.round(uv[0]).astype(int)
    r = int(np.ceil(radius*cam.intrinsics[0,0]/d[0]))
    h,w = cam.rgb.shape[:2]
    return np.s_[max(v-r,0):min(v+r+1,h), max(u-r,0):min(u+r+1,w)] if 0<=u<w and 0<=v<h else None


class Transfer:
    def __init__(self,ctx):
        self.ctx = ctx
        self.initial = self.tcp.copy()
        self.yaw0 = self.initial[5]
        self.views = []
        self.cabs = None
        self.table = None
        self.completed = []
        self.pudding = None
        self.candidates = [[],[]]
        self.events = []
        self.high = self.initial[2]+.185
        front = self.cam('front')
        h,w = front.rgb.shape[:2]
        origin,ray = pixel_ray(front,w/2,h/2)
        self.screen = unit(front.camera_to_world[:2,0])
        self.across = np.array([-self.screen[1],self.screen[0]])
        # A coarse survey aim point only. Actual support levels come from
        # matching projected rims across the moving wrist and front cameras.
        self.aim = self.initial[:2].copy()
        if ray[2]<-.1:
            point = origin[:2]+ray[:2]*(self.initial[2]-.11-origin[2])/ray[2]
            self.aim += (point-self.aim)/max(1.,np.linalg.norm(point-self.aim)/.26)

    @property
    def tcp(self):
        return self.ctx.current.tcp

    @property
    def left(self):
        return (self.ctx.current.max_steps or 2500)-self.ctx.current.ref.step

    @property
    def gap(self):
        return np.sum(abs(np.asarray(self.ctx.current.fingers_m)))

    def cam(self,name='wrist'):
        return self.ctx.current.cameras[name]

    def log(self,*data):
        self.events.append(' '.join(str(x) for x in data))

    def move(self,p,yaw,grip=1,fine=False,guard=False,lean=None):
        # Incremental pose control allows stall monitoring during the descent.
        target = np.asarray(p)
        goal = Rotation.from_euler('xyz',[np.pi,0,yaw])
        if lean is not None:
            goal = Rotation.from_rotvec(lean)*goal
        step,tol = (.013,.0025) if fine else (.043,.012)
        stalled = 0
        for _ in range(58 if fine else 80):
            if self.left<4:
                return False
            tcp = self.tcp.copy()
            delta = target-tcp[:3]
            rot = Rotation.from_euler('xyz',tcp[3:6])
            error = (goal*rot.inv()).as_rotvec()
            if np.linalg.norm(delta)<tol and np.linalg.norm(error)<(.045 if fine else .09):
                return True
            pos = tcp[:3]+delta/max(1.,np.linalg.norm(delta)/step)
            rpy = (Rotation.from_rotvec(error/max(1.,np.linalg.norm(error)/.16))*rot).as_euler('xyz')
            self.ctx.act(np.r_[pos,rpy,grip])
            if guard:
                stalled = stalled+1 if tcp[2]-self.tcp[2]<.0008 else 0
                if stalled>=4:
                    return np.linalg.norm(self.tcp[:3]-target)<.009
        return False

    def rise(self,height,grip=1):
        if self.tcp[2]<height-.008:
            self.move(np.r_[self.tcp[:2],height],self.tcp[5],grip)

    def observe(self,xy,z):
        self.rise(self.high)
        cam = self.cam()
        h,w = cam.rgb.shape[:2]
        offset = on_plane(cam,[(w/2,h/2)],z)[0]-self.tcp[:2]
        goal = xy-offset/max(1.,np.linalg.norm(offset)/.135)
        self.move(np.r_[goal,self.high],self.yaw0)
        self.ctx.hold(2,1)
        self.views.append(View(self.cam()))
        self.front = View(self.cam('front'))

    def survey(self,extra=False):
        z = self.initial[2] if not self.cabs else np.mean([c.z for c in self.cabs])
        if not extra:
            self.views = []
            self.rise(self.high)
            center = self.aim if not self.cabs else np.mean([c.xy for c in self.cabs],axis=0)
            centers = [center+t*self.screen for t in (-.19,-.103,.103,.19)]
        else:
            pivot = self.src.xy if self.cabs else self.aim
            centers = [pivot+t*self.across for t in (.136,-.136)]
        for xy in centers:
            if self.left>155:
                self.observe(xy,z)

    def discover(self):
        for more in [False,True]:
            self.survey(more)
            top = min(v.cam.camera_to_world[2,3] for v in self.views)-.125
            candidates = faces(self.views,self.front,np.arange(top-.5,top,.002))
            pair = pair_cabinets(candidates)
            if not pair:
                continue
            # At the edge of a survey image the outer rim can be clipped.
            # Re-observe a mismatched pair before assigning either role.
            if not more and (abs(pair[0].z-pair[1].z)>.010 or
                             np.linalg.norm(pair[0].size-pair[1].size)>.018):
                for c in pair:
                    self.observe(c.xy,c.z)
                refined = faces(self.views,self.front,np.arange(top-.5,top,.002))
                pair = pair_cabinets(refined) or pair
            table = table_height(pair,self.front,self.views)
            hits = packages(self.views,pair,table,relaxed=more)
            pair.sort(key=lambda c:-role_score(c,hits))
            margin = role_score(pair[0],hits)-role_score(pair[1],hits)
            if margin<=0 or (not more and margin<.4):
                continue
            self.table = table
            self.cabs = pair
            self.src,self.dst = pair
            self.high = max(c.z for c in pair)+.185
            for c in pair:
                self.log('support',np.round(np.r_[c.xy,c.z,c.size,c.angle,role_score(c,hits)],3))
            self.log('table',round(table,4))
            return hits
        return []

    def remember(self,hits):
        # Keep metric observations across camera sweeps and stage boundaries.
        # A failed redetection does not invalidate a previously visible box.
        for b in hits:
            if b.kind in self.completed or on_top(b,self.dst):
                continue
            pool = self.candidates[b.kind]
            for i,prev in enumerate(pool):
                if prev.floor==b.floor and np.linalg.norm(prev.xy-b.xy)<.018:
                    if b.score>prev.score:
                        pool[i] = b
                    break
            else:
                pool.append(b)
        return hits

    def locate(self,relaxed=False):
        return self.remember(packages(self.views,self.cabs,self.table,relaxed))

    def aim_grasp(self,box,k,retry):
        # Panda jaw travel is along tool X. Pinch across the narrow dimension.
        yaw = self.yaw0+wrap(box.angle+np.pi/2-self.yaw0)
        clearance = max(self.high,box.z+.093)
        self.rise(clearance)
        self.move(np.r_[box.xy,clearance],yaw)
        self.ctx.hold(2,1)
        xy = box.xy.copy()
        view = View(self.cam())
        fresh = self.remember(packages([view],self.cabs,self.table))
        match = select(fresh,k,self.src,self.dst,xy)
        if match is not None and np.linalg.norm(xy-match.xy)<.026:
            center = match.xy
            o = view.cam.camera_to_world[:3,3]
            if abs(match.z-box.z)<.055:
                center = o[:2]+(center-o[:2])*(o[2]-box.z)/(o[2]-match.z)
            xy += .72*(center-xy)
            if abs(wrap(match.angle-box.angle))<.33:
                yaw += .65*wrap(match.angle-box.angle)
        if retry:
            yaw += (.10 if retry%2 else -.10)
        return xy,yaw,clearance

    def open(self,yaw):
        self.ctx.hold(12,1)
        if self.gap<.063:
            self.move(self.tcp[:3]+[0,0,.007],yaw,1,True)
            self.ctx.hold(10,1)
        self.ctx.held = None
        return self.gap>.055

    def lifted(self,k,before):
        if self.gap<.009:
            return False
        # Require compatible printed color near the lifted TCP as well as
        # nonzero finger spacing. The static front also allows differencing.
        cam = self.cam('front')
        roi = patch(cam,self.tcp[:3],.037)
        if roi is not None:
            change = diff_change_mask(before.rgb,cam.rgb)[roi].astype(bool)
            if np.mean(change & signals(cam.rgb,.8)[k][roi])>.013:
                return True
            if k==0 and np.mean(change & blue_ink(cam.rgb[roi],.8))>.04:
                return True
        cam = self.cam()
        roi = patch(cam,self.tcp[:3],.032)
        return roi is not None and (signals(cam.rgb)[k][roi].mean()>.014 or
                    (k==0 and blue_ink(cam.rgb[roi]).mean()>.04))

    def grasp(self,box,k,retry):
        xy,yaw,clearance = self.aim_grasp(box,k,retry)
        height = box.z-box.floor
        grip_z = box.floor+max(.006,height-min(.021,.53*height)-.003*min(2,retry))
        lean = None
        low = box.floor==self.table
        if low:
            # A package on the table may be lower than the cabinet trim.
            # Use its observed label height directly, guarded by TCP stall.
            grip_z = max(self.table+.004,box.z-(.015 if k==0 else .010))
            if retry:
                # Give the wrist and forearm more clearance when reaching
                # beside a cabinet. Keep the pinch near the label center.
                nearest = min(self.cabs,key=lambda c:c.distance(xy))
                away = unit(xy-nearest.xy)
                lean = np.r_[away[1],-away[0],0.] * min(.19,.095*retry)
                if retry>1:
                    xy += (.012 if retry==2 else -.012)*box.axis
        self.log('target',k,np.round(np.r_[xy,grip_z,box.z,box.size,yaw],3))
        if not self.move(np.r_[xy,box.z+.034],yaw,lean=lean) and np.linalg.norm(xy-self.tcp[:2])>.026:
            return None
        before = self.cam('front')
        if not self.move(np.r_[xy,grip_z],yaw,1,True,True,lean) and self.tcp[2]>box.z-.005:
            return None
        self.ctx.hold(15,-1)
        picked = self.tcp[2]-box.floor
        if low:
            # Use the thickness observed on elevated packages to avoid
            # pressing the load into the destination when levels differ.
            picked = max(picked,self.tcp[2]-box.z+(.030 if k==0 else .019))
        self.log('pinch',round(self.gap,4),self.tcp[:3].round(4))
        self.move(np.r_[self.tcp[:2],clearance],yaw,-1)
        self.ctx.hold(2,-1)
        self.log('lift',round(self.gap,4),self.tcp[:3].round(3))
        if self.tcp[2]<clearance-.035 or not self.lifted(k,before):
            return None
        return yaw,picked,clearance

    def place(self,k,box,grasp):
        yaw,offset,clearance = grasp
        # Leave room for a tilted package and avoid the rim even when the
        # far end of the cabinet was only partly visible on the initial sweep.
        target = slot(self.dst,k,self.pudding)
        yaw += wrap(self.dst.angle-box.angle)
        z = self.dst.z+offset+.003
        self.move(np.r_[target,clearance],yaw,-1)
        if self.gap<.009 or np.linalg.norm(self.tcp[:2]-target)>.032:
            return False
        self.move(np.r_[target,z+.041],yaw,-1)
        self.move(np.r_[target,z],yaw,-1,True,True)
        if self.gap<.009:
            return False
        opened = self.open(yaw)
        self.log('release',self.tcp[:3].round(3),round(self.gap,4))
        self.rise(clearance)
        return opened

    def verify(self,k,hits):
        if self.gap<=.055:
            return False
        seated = (b for b in hits if b.kind==k and on_top(b,self.dst))
        found = max(seated,key=lambda b:b.score,default=None)
        if found is None:
            return False
        if k==0:
            self.pudding = found
        self.log('seated',k,found.xy.round(3))
        return True

    def transfer(self,k,hits):
        tried = []
        moved = False

        def repeats(b):
            return sum(p.floor==b.floor and np.linalg.norm(p.xy-b.xy)<.023 for p in tried)

        first = select(hits,k,self.src,self.dst)
        if first is None or first.score<.95 or first.floor==self.table:
            self.survey(True)
            hits = hits+self.locate(True)
            if select(hits,k,self.src,self.dst) is None:
                self.survey()
                hits = self.locate()

        while self.left>220 and len(tried)<6:
            box = select([b for b in hits if repeats(b)<4],k,self.src,self.dst)
            # Prefer fresh evidence. Revisit earlier sightings (including the
            # tabletop) if they were lost from view or a local pickup failed.
            prior = select([b for b in self.candidates[k] if not repeats(b)],k,self.src,self.dst)
            if prior is not None and (box is None or repeats(box)>=2 or
                                      (box.score<.95 and prior.score>box.score)):
                self.views = []
                self.observe(prior.xy,prior.z)
                local = self.locate()+self.locate(True)
                if moved and self.verify(k,local):
                    return True
                nearby = [b for b in local if b.floor==prior.floor and
                          np.linalg.norm(b.xy-prior.xy)<.045 and repeats(b)<4]
                box = select(nearby,k,self.src,self.dst,prior.xy) or prior
                self.log('revisit',k,box.xy.round(3))
            if box is None or self.left<150:
                break
            retry = repeats(box)
            tried.append(box)
            grasp = self.grasp(box,k,retry)
            released = grasp is not None and self.place(k,box,grasp)
            if not released:
                self.open(self.tcp[5])
                self.rise(self.high)
            # Only observations taken after opening can establish seating.
            # Check each new search before excluding destination detections.
            self.views = []
            if grasp is not None:
                moved = True
                self.observe(self.dst.xy,self.dst.z)
                if self.verify(k,self.locate()) or self.verify(k,self.locate(True)):
                    return True
            if self.left<120:
                break
            self.survey()
            hits = self.locate()
            if moved and self.verify(k,hits):
                return True
            self.survey(True)
            hits += self.locate(True)
            if moved and self.verify(k,hits):
                return True
        return False

    def run(self):
        hits = self.discover()
        if not self.cabs:
            self.log('inconclusive survey')
            return
        self.remember(hits)
        for k in range(2):
            if k==1:
                self.views = []
                self.observe(self.src.xy,self.src.z)
                hits = self.locate()
            if not self.transfer(k,hits):
                return
            self.completed.append(k)


def run_episode(sim,reset_packet):
    ctx = EpisodeContext.from_sandbox(sim,reset_packet)
    controller = Transfer(ctx)
    try:
        with ctx.control_deadline(2475):
            controller.run()
    except (NeedObservation,EpisodeEnded) as exc:
        controller.log(type(exc).__name__)
    return {'summary':ctx.summary(),'events':controller.events,'seated':controller.completed}
