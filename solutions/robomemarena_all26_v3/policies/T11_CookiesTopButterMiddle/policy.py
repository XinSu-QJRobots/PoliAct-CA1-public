"""Sequential drawer loading using the two RGB views and proprioception."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded
from poliact.control.visual_servo import descend_until_contact
from .geometry import (UP,lateral,paired_cloud,elevation,table_level,cabinet_in,
                       locate_handle,plane)
from .vision import optical_center,best_package,free_space,hand_evidence,seating

ACTION_SPACE = 'ee_pose'


def down(direction,reference):
    """Close along local x, perpendicular to the carton long axis."""
    angle = np.arctan2(direction[1],direction[0])+np.pi/2
    angle = reference+(angle-reference+np.pi/2)%np.pi-np.pi/2
    return np.array([np.pi,0.,angle])


def on_axis(out,reference,tilt):
    """Enter from outside with a finger above and below the bar."""
    z = -np.cos(tilt)*out-np.sin(tilt)*UP
    x = np.cos(tilt)*UP-np.sin(tilt)*out
    if -out@np.array([np.cos(reference),np.sin(reference),0.])<0:
        x = -x
    return Rotation.from_matrix(np.column_stack((x,np.cross(z,x),z))).as_euler('xyz')


class Loader:
    def __init__(self,ctx):
        self.ctx = ctx
        self.home = self.tcp.copy()
        self.yaw = self.home[5]
        self.vertical = np.array([np.pi,0.,self.yaw])
        self.limit = min(2470,(ctx.current.max_steps or 2500)-12)
        self.views = []
        self.cab = None
        self.table = None
        self.memory = {}
        self.completed = []
        self.pull = 0.
        self.events = []

    @property
    def tcp(self):
        return self.ctx.current.tcp

    @property
    def step(self):
        return self.ctx.current.ref.step

    @property
    def gap(self):
        return float(np.sum(abs(self.ctx.current.fingers_m)))

    @property
    def wrist(self):
        return self.ctx.current.cameras['wrist']

    @property
    def front(self):
        return self.ctx.current.cameras['front']

    def note(self,label,*values):
        self.events.append([int(self.step),label]+[np.round(v,4).tolist() for v in values])

    def move(self,xyz,rpy=None,g=1,speed=.042,tol=.011,ticks=78):
        if self.step>=self.limit:
            raise NeedObservation('Control reserve reached')
        try:
            self.ctx.move(xyz,rpy,gripper=g,tolerance_m=tol,max_step_m=speed,
                          max_ticks=min(ticks,self.limit-self.step))
        except NeedObservation:
            self.note('residual',np.asarray(xyz)-self.tcp[:3])
        return np.linalg.norm(xyz-self.tcp[:3])<max(.016,1.4*tol)

    def rise(self,z,g=1,rpy=None,speed=.04):
        return self.move(np.r_[self.tcp[:2],max(z,self.tcp[2])],rpy,g,speed,.009)

    def look(self,point,z):
        """Translate the measured optical axis onto a patch, accounting for the hand offset."""
        self.rise(z,1,self.vertical)
        focal = optical_center(self.wrist,point[2])
        target = point.copy()
        if focal is not None:
            target[:2] += np.clip(self.tcp[:2]-focal[:2],-.13,.13)
        target[2] = z
        self.move(target,self.vertical)
        self.ctx.hold(2,1)
        return self.wrist

    def survey(self):
        front = self.front
        z = self.home[2]+.145
        self.rise(z,1,self.vertical)
        self.ctx.hold(2,1)
        anchor = self.tcp[:3].copy()
        self.views = [self.wrist]
        clouds = []
        for offset in ([.055,.058,0],[.105,.0,0],[.13,-.08,0]):
            self.move(anchor+offset,self.vertical,tol=.007)
            self.ctx.hold(2,1)
            clouds.append(paired_cloud(self.views[-1],self.wrist))
            self.views.append(self.wrist)
        self.table = table_level(front,self.views,np.concatenate(clouds),self.home)
        if self.table is None:
            for side in (-1,1):
                self.move(anchor+[.03,.16*side,0],self.vertical)
                a = self.wrist
                self.move(self.tcp[:3]+[.06,0,0],self.vertical)
                self.views.extend([a,self.wrist])
                clouds.append(paired_cloud(a,self.wrist))
            self.table = table_level(self.front,self.views,np.concatenate(clouds),self.home)
        if self.table is None:
            return False
        # A complete roof may only be visible during the central wrist sweep.
        # Keep its candidates even if we need to collect lateral views too.
        fits = [cabinet_in(cam,self.table) for cam in (front,self.front,*self.views)]
        if not any(f and f[0]>.65 for f in fits):
            # Clear an arm occlusion and bring either half of the table into view.
            for side in (-1,1):
                view = self.look(np.r_[self.home[:2],self.table]+[.12,side*.30,0],z)
                self.views.append(view)
                fits.extend([cabinet_in(self.front,self.table),cabinet_in(view,self.table)])
        fits = [p for p in fits if p is not None]
        if not fits:
            return False
        score,self.cab = max(fits,key=lambda p:p[0])
        self.note('cabinet',self.table,self.cab.top,self.cab.out,score)
        self.high = self.cab.roof+.086
        for name in ('cookies','butter'):
            obj = best_package(self.views+[front],name,self.table+.014,self.cab)
            if obj:
                self.memory[name] = obj
                self.note('survey '+name,obj.xyz,obj.quality)
        return True

    def observe_slide(self,row):
        # Lift clear of the camera ray to the handle. The fixed camera sees
        # the full stroke while the wrist provides a second view on weak fits.
        score,pull = locate_handle(self.front,self.cab,row,self.pull)
        if score<.40:
            point = self.cab.handle(row,self.pull)
            wrist = self.look(point+.07*self.cab.out,self.high)
            score,pull = max(locate_handle(cam,self.cab,row,self.pull) for cam in (self.front,wrist))
        self.note('slide',row,pull,score)
        if score>.23:
            self.pull = pull
            return True
        return False

    def slide(self,row):
        cab = self.cab
        self.pull = 0.
        for trial in range(3):
            if self.step>self.limit-300:
                break
            handle = cab.handle(row,self.pull)
            rpy = on_axis(cab.out,self.yaw,(.12,.23,.055)[trial])
            pre = handle+cab.out*.088+UP*.009
            self.rise(self.high)
            # Reorient with the elbow bent. At long reach a direct change from
            # the pushing wrist pose to a side grasp can drive joint 4 to its stop.
            if row or trial:
                ready = .72*self.home[:2]+.28*pre[:2]
                self.move(np.r_[ready,self.high],self.vertical,speed=.045,tol=.015)
                self.ctx.hold(2,1)
            self.move(np.r_[pre[:2],self.high],rpy)
            self.move(pre,rpy,speed=.032,tol=.006)
            engage = handle-cab.out*(.005+.003*trial)
            self.move(engage,rpy,1,.014,.004,24)
            self.ctx.hold(13,-1)
            self.note('grip',row,self.tcp,self.gap)
            # Keep the compliant grip height and stop at the end of the
            # observed travel instead of continuing to load the drawer stops.
            end = cab.handle(row,.166)
            end[2] = self.tcp[2]
            self.move(end,rpy,-1,.019,.006,46)
            self.ctx.hold(3,-1)
            if self.gap>.007:
                self.pull = max(0.,(self.tcp[:3]-cab.handle(row))@cab.out)
            self.ctx.hold(11,1)
            self.move(self.tcp[:3]+cab.out*.08,rpy,1,.022)
            self.rise(self.high,1,self.vertical)
            if self.observe_slide(row) and self.pull>.12:
                break
        if self.pull<=.08:
            return False
        mid = cab.handle(row,self.pull)-cab.out*(.03+.5*self.pull)
        self.interior = self.look(mid,self.high)
        return True

    def close(self,row):
        c = self.cab
        # Close the fingers parallel to the shaft. A perpendicular hand
        # contacts the panel with the palm before the bar reaches its stop.
        rpy = down(c.out,self.yaw+.3)
        for attempt in range(2):
            point = c.handle(row,self.pull+.058)
            self.rise(self.high)
            self.move(np.r_[point[:2],self.high],rpy)
            self.ctx.hold(12,-1)
            self.move(point,rpy,-1,.033,.006)
            self.move(c.handle(row,.011),rpy,-1,.018,.004,68)
            self.ctx.hold(3,-1)
            self.move(self.tcp[:3]+.07*c.out,rpy,-1,.024)
            self.rise(self.high,-1)
            self.ctx.hold(8,1)
            if self.observe_slide(row) and self.pull<.024:
                return True
        return False

    def search(self,name,trial):
        obj = self.memory.get(name)
        if obj is None or trial:
            fresh = [self.front]
            if obj is not None:
                fresh.append(self.look(obj.xyz,self.high))
            fresh.append(self.look(self.cab.handle(0,self.pull),self.high))
            for side in (1,-1):
                if self.step>self.limit-300:
                    break
                point = np.r_[self.home[:2],self.table]+[.12,side*.21,0]
                fresh.append(self.look(point,self.high))
            for z in (self.table+.014,self.table+.045,self.cab.roof+.014):
                new = best_package(fresh,name,z,self.cab if z<self.cab.roof else None)
                if new is not None:
                    obj = new
                    break
        if obj is None:
            return None
        # Approach from above the table clutter, keeping the optical axis over
        # the object and the arm away from a reach singularity at full height.
        self.rise(self.high,1,self.vertical)
        vantage = np.r_[obj.xyz[:2],self.table+.215]
        focal = optical_center(self.wrist,obj.xyz[2])
        if focal is not None:
            vantage[:2] += np.clip(self.tcp[:2]-focal[:2],-.10,.10)
        self.move(vantage,self.vertical)
        self.ctx.hold(2,1)
        first = self.wrist
        self.move(self.tcp[:3]+.047*lateral(obj.long),self.vertical,1,.032,.006)
        self.ctx.hold(2,1)
        local = paired_cloud(first,self.wrist)
        local = local[np.linalg.norm(local[:,:2]-obj.xyz[:2],axis=1)<.049]
        surface = elevation(local,obj.xyz[2]-.009,obj.xyz[2]+.055,radius=.004)
        if surface is None:
            surface = obj.xyz[2]
        refined = best_package([first,self.wrist],name,surface,self.cab,obj.xyz)
        if refined is not None:
            obj = refined
        self.memory[name] = obj
        self.note('local '+name,obj.xyz,obj.long,obj.length,obj.width)
        return obj

    def reopen(self):
        self.ctx.hold(11,1)
        if self.gap<.059:
            self.move(self.tcp[:3]+.013*UP,g=1,speed=.009,tol=.004)
            self.ctx.hold(8,1)
        self.rise(self.high)

    def held(self,name):
        visible = any(hand_evidence(cam,self.tcp[:3],name,self.gap) for cam in (self.wrist,self.front))
        self.note('lift',self.gap,int(visible),self.tcp[:3])
        return self.gap>.018 and visible

    def pick(self,name,obj,trial):
        rpy = down(obj.long,self.yaw)
        rpy[2] += [0,.055,-.065][trial]
        hover = np.r_[obj.xyz[:2],obj.xyz[2]+.107]
        self.move(hover,rpy,1,.033,.005)
        near = best_package([self.wrist],name,obj.xyz[2],self.cab,obj.xyz)
        if near and np.linalg.norm(near.xyz-obj.xyz)<.016:
            hover[:2] = near.xyz[:2]
            self.move(hover,rpy,1,.014,.003)
        # Reset the horizontal servo at the start of the short contact stroke.
        # The OSC only realizes a fraction of each requested increment.
        self.move(np.r_[hover[:2],obj.xyz[2]+.044],rpy,1,.021,.003,35)
        floor = max(self.table+.002,obj.xyz[2]-.008-.002*trial)
        try:
            descend_until_contact(self.ctx,floor,rpy=rpy,gripper=1,step_z_m=.013,
                                  stall_tol_m=.0006,stall_count=4,max_steps=45)
        except NeedObservation:
            pass
        self.note('pickup',self.tcp,self.gap)
        self.ctx.hold(15,-1)
        if self.gap<.014:
            return False
        self.rise(self.table+.209,-1,rpy,.026)
        if self.held(name):
            self.rise(self.cab.roof+.052,-1,rpy,.033)
            # A long reach can stall the final rise. Verify actual clearance
            # for the carton underside before permitting any loaded transit.
            if self.tcp[2]>=self.cab.roof+.025 and self.held(name):
                return True
        # Set a retained carton down over its source before opening for retry.
        if self.gap>.014 and self.tcp[2]>obj.xyz[2]+.04:
            self.move(np.r_[self.tcp[:2],obj.xyz[2]+.022],rpy,-1,.024,.006)
        return False

    def place(self,name,obj,row):
        c = self.cab
        target,d = free_space(self.interior,c,row,self.pull,obj.length,obj.width)
        rpy = down(d,self.tcp[5])
        self.move(np.r_[target[:2],self.high],rpy,-1,.036,.007,108)
        if not self.held(name):
            return False
        rim = c.handle(row)[2]+c.pitch*.45
        release_z = rim+.004
        self.move(np.r_[target[:2],release_z+.045],rpy,-1,.028,.006)
        try:
            descend_until_contact(self.ctx,release_z,rpy=rpy,gripper=-1,step_z_m=.012,
                                  stall_tol_m=.0007,stall_count=4,max_steps=35)
        except NeedObservation:
            pass
        if np.linalg.norm(self.tcp[:2]-target[:2])>.032:
            return False
        self.note('release '+name,self.tcp[:3],target)
        self.reopen()
        view = self.look(target,self.high)
        inside = seating(self.interior,view,c,row,self.pull,target,name)
        if not inside:
            view = self.look(target+.045*c.side,self.high)
            inside = seating(self.interior,view,c,row,self.pull,target,name)
        self.note('seating',int(inside),self.gap)
        return self.gap>.055 and inside

    def transfer(self,name,row):
        if not self.slide(row):
            return False
        for trial in range(3):
            if self.step>self.limit-180:
                break
            obj = self.search(name,trial)
            if obj is None:
                continue
            if self.pick(name,obj,trial) and self.place(name,obj,row):
                self.completed.append(name)
                return True
            self.reopen()
        return False

    def run(self):
        if self.survey() and self.transfer('cookies',0) and self.close(0):
            self.completed.append('top closed')
            self.transfer('butter',1)


def run_episode(sim,reset_packet):
    ctx = EpisodeContext.from_sandbox(sim,reset_packet)
    loader = Loader(ctx)
    try:
        loader.run()
    except EpisodeEnded:
        return {'summary':ctx.summary()}
    except NeedObservation as exc:
        ctx.log('motion_bound',reason=str(exc))
    return {'summary':ctx.summary(),'completed':loader.completed,
            'events':' '.join(str(e) for e in loader.events) if len(loader.completed)<3 else ''}
