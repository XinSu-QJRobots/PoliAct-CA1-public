"""Open once, remember the measured cavity frame and fill two lanes in order."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded
from .vision import (X,Y,UP,top_plane,appliance,refine_pull,door_angle,
                     boxes,select,color_near)

ACTION_SPACE = 'ee_pose'


def orientation(jaw, approach=-UP):
    # The observed fingers close along local X (horizontal in the wrist image).
    return Rotation.from_matrix(np.column_stack([jaw,np.cross(approach,jaw),approach]))


def nearest_jaw(jaw, current):
    return jaw if jaw @ current.as_matrix()[:,0] >= 0 else -jaw


class TimeLimit(Exception):
    pass


class Task:
    def __init__(self,ctx):
        self.ctx = ctx
        self.home = self.xyz.copy()
        self.down = orientation(nearest_jaw(Y,self.rot))
        self.limit = min(ctx.current.max_steps or 2500,2500)-12
        # Initial survey range from the reset clearance, refined by parallax.
        self.top = self.home[2]-.227
        self.oven = None
        self.memory = [None,None]  # Complete Box observations, including the grasp axes
        self.survey_pose = None
        self.seated = []
        self.events = []

    @property
    def step(self):
        return self.ctx.current.ref.step

    @property
    def front(self):
        return self.ctx.current.cameras['front']

    @property
    def wrist(self):
        return self.ctx.current.cameras['wrist']

    @property
    def xyz(self):
        return np.array(self.ctx.current.tcp[:3])

    @property
    def rot(self):
        return Rotation.from_euler('xyz',self.ctx.current.tcp[3:6])

    @property
    def width(self):
        return float(np.sum(np.abs(self.ctx.current.fingers_m)))

    def event(self,name,*data):
        self.events.append(f'{self.step} {name} ' + ' '.join(f'{v:.4f}' for v in np.hstack(data)))

    def move(self,target,rot,grip=1,speed=.045,tol=.011,cap=72):
        """Stop at contact or target. Bound both angular and positional increments."""
        history = []
        for _ in range(cap):
            if self.step >= self.limit:
                raise TimeLimit
            v = target-self.xyz
            d = np.linalg.norm(v)
            angular = (rot*self.rot.inv()).as_rotvec()
            theta = np.linalg.norm(angular)
            if d < tol and theta < .048:
                return True
            if len(history)>=9 and np.linalg.norm(history[-9]-self.xyz)<.0017 and theta<.09:
                break
            history.append(self.xyz)
            p = self.xyz+v*min(1.,speed/max(d,1e-6))
            q = Rotation.from_rotvec(angular*min(1.,.26/max(theta,1e-6)))*self.rot
            self.ctx.act(np.r_[p,q.as_euler('xyz'),grip])
        return np.linalg.norm(target-self.xyz)<tol*1.6

    def hold(self,ticks,grip):
        if self.step+ticks>self.limit:
            raise TimeLimit
        self.ctx.hold(ticks,grip)

    def rise(self,height,rot=None,grip=1):
        target = self.xyz
        target[2] = max(target[2],height)
        return self.move(target,self.rot if rot is None else rot,grip)

    def on_table(self,items):
        """Reject the appliance footprint, keeping tabletop on either side."""
        m = self.oven
        if m is None:
            return items
        def inside(point):
            rel = point-m.face
            return .015 <= rel@m.inward <= m.depth and abs(rel@m.right) <= m.width/2
        return [item for item in items if not inside(item.top)]

    def survey(self,repeat=False):
        views = [self.front,self.wrist]
        rough = self.on_table(boxes(self.front,self.top))
        known = [b.top for b in (select(rough,i) for i in range(len(self.seated),2)) if b is not None]
        focus = np.mean(known,axis=0) if known else self.home.copy()
        focus[2] = self.top+.285
        self.rise(focus[2])
        poses = [focus-.047*X]
        if repeat:
            poses = [poses[0]+dy*Y for dy in (-.13,.12)]
            if self.survey_pose is not None:
                poses.insert(0,self.survey_pose)
        for pose in poses:
            self.move(pose,self.down)
            self.hold(2,1)
            if self.survey_pose is None:
                self.survey_pose = self.xyz
            views.append(self.wrist)
        views.append(self.front)
        if self.oven is None:
            self.top = top_plane([boxes(v,self.top) for v in views[:-1]],self.top)
            self.oven = appliance(self.front,self.top-.014) or appliance(views[0],self.top-.014)
        items = self.on_table([b for v in views for b in boxes(v,self.top)])
        for i in range(len(self.seated),2):
            b = select(items,i)
            if b is not None:
                self.memory[i] = b
        self.event('top',self.top)

    def check_door(self):
        model = self.oven
        # Keep the top of the open panel near the principal ray, clear of
        # the fingers that mask the lower part of the wrist image.
        watch = model.hinge-.02*model.right-.155*model.inward+(model.height+.15)*UP
        self.move(watch,self.down)
        self.hold(2,1)
        w,f = door_angle(self.wrist,model),door_angle(self.front,model)
        self.event('angles',w,f)
        if w[0]<.3:
            return f[1]
        if f[0]>.4 and abs(w[1]-f[1])>.55:
            return min(w[1],f[1])
        return w[1]

    def swing(self,angle):
        # Once a gap exists, push on the inside of the panel, avoiding the handle.
        m = self.oven
        r,n = m.axes(angle)
        point = m.hinge+.55*m.width*r+.055*n+UP*(m.height-.036)
        down = orientation(-r)
        self.move(point+.128*UP,down,-1)
        self.move(point,down,-1,.024,.006)
        for t in np.linspace(angle,1.86,16):
            r,n = m.axes(t)
            point = m.hinge+.55*m.width*r+.026*n+UP*(m.height-.036)
            self.move(point,orientation(-r),-1,.027,.009,12)
        self.rise(m.face[2]+m.height+.10,grip=-1)
        self.hold(7,1)

    def open_door(self):
        m = self.oven
        clear = m.face[2]+m.height+.10
        self.event('door',m.face,m.inward,m.handle)
        angle = 0.
        for attempt in range(3):
            if angle>.42:
                self.swing(angle)
            else:
                self.rise(clear)
                down = orientation(-m.right)
                view = m.handle-.124*m.inward+UP*(clear-m.handle[2])
                self.move(view,down)
                self.hold(2,1)
                refine_pull(self.wrist,m)
                inset = (.006,.002,.009)[attempt]
                start = m.handle+m.inward*inset-UP*(.005+.002*attempt)
                # Reach the crosspiece elevation OUTSIDE the fascia first.
                # During a long reach, transient joint lag can put a finger
                # on the roof even if the commanded descent is vertical.
                approach = start-(.034+.008*attempt)*m.inward
                self.move(approach+.064*UP,down,tol=.006)
                self.move(approach,down,speed=.018,tol=.003,cap=42)
                self.move(start,down,speed=.011,tol=.002,cap=30)
                if np.linalg.norm(self.xyz-start)>.012:
                    self.move(approach,down,1,.013,.004,23)
                    self.rise(clear)
                    continue
                self.hold(13,-1)
                self.event('handle',start,self.xyz,self.width)
                if self.width<.009 or self.width>.046:
                    self.release()
                    self.move(approach,down,1,.013,.004,23)
                    self.rise(clear)
                    continue
                for t in np.linspace(.07,1.79,24):
                    target,_ = m.swept(t)
                    r,n = m.axes(t)
                    target += (start[2]-target[2])*UP+inset*n
                    self.move(target,orientation(-r),-1,.022,.007,12)
                    if np.linalg.norm(self.xyz-target)>.041 or self.width<.005:
                        break
                self.hold(9,1)
                self.rise(clear)
            angle = self.check_door()
            if angle>1.39:
                return True
        # Keep one finishing push available even after the last pinch.
        if .42<angle<=1.39 and self.step+320<self.limit:
            self.swing(angle)
            angle = self.check_door()
        return angle>1.09

    def locate(self,index,retry):
        if retry and self.step+420<self.limit:
            # Revisit the survey vantage even if an old pickup is remembered.
            self.survey(True)
        previous = self.memory[index]
        candidates = self.on_table(boxes(self.front,self.top))
        prior = previous.top if previous is not None and not retry else None
        seed = select(candidates,index,prior) or previous
        if seed is None:
            self.survey(True)
            seed = self.memory[index]
        if seed is None:
            return None
        prior = seed.top
        self.rise(self.top+.285)
        self.move(prior+.272*UP,self.down)
        views = []
        for shift in ((-.052,.056) if retry else (0.,.075)):
            self.move(prior-.05*X+shift*Y+.164*UP,self.down,tol=.007)
            self.hold(2,1)
            views.extend(self.on_table(boxes(self.wrist,self.top)))
            item = select(views,index,prior)
            if item is not None and item.score>.4:
                break
        # A previously observed carton can still be grasped during occlusion.
        self.memory[index] = item or seed
        return self.memory[index]

    def release(self):
        self.hold(11,1)
        if self.width<.057:
            self.move(self.xyz+UP*.009,self.rot,1,.009,.003,8)
            self.hold(8,1)

    def pick(self,item,attempt):
        index = item.identity
        axis = np.cross(UP,item.long)
        if item.length<.069 and attempt%2:
            axis = item.long
        elif attempt:
            # A quarter turn will not fit the long carton. Bias the grip
            # slightly either way if the measured edge was poorly resolved.
            axis = Rotation.from_rotvec(UP*(.054 if attempt==1 else -.054)).apply(axis)
        down = orientation(nearest_jaw(axis,self.rot))
        center = item.top-UP*(.005+.002*attempt)
        self.move(center+.085*UP,down,tol=.005)
        self.move(center+.023*UP,down,speed=.024,tol=.003)
        self.move(center,down,speed=.011,tol=.0018,cap=26)
        self.hold(14,-1)
        self.event('pinch',center,self.xyz,self.width)
        if self.width < .012:
            self.release()
            self.rise(self.top+.18)
            return False
        origin = self.xyz
        self.move(origin+.085*UP,down,-1,.022,.006)
        self.rise(self.top+.295,down,-1)
        self.hold(2,-1)
        evidence = max(color_near(self.front,self.xyz,.096,index),color_near(self.wrist,self.xyz,.074,index))
        self.event('lift',evidence,self.width,self.xyz)
        if self.width<.012 or self.xyz[2]-origin[2]<.043 or evidence<.002:
            if self.width>=.012:
                self.move(origin+UP*.015,down,-1)
            self.release()
            self.rise(self.top+.28)
            return False
        return True

    def insert(self,index):
        m = self.oven
        n = m.inward
        slot = m.slot(index)
        entry = slot-.113*n
        high = entry.copy()
        high[2] = self.top+.293
        jaw = -m.right
        self.rise(high[2],self.rot,-1)
        self.move(high,orientation(jaw),-1,.036)
        if self.width<.012:
            self.release()
            return False
        side = orientation(jaw,n)
        self.move(high-.052*UP,side,-1,.021,.009,83)
        if self.width<.012:
            self.release()
            self.rise(high[2])
            return False
        self.move(entry,side,-1,.022,.005,58)
        self.event('entry',entry,self.xyz,self.width)
        if self.width<.01 or np.linalg.norm(entry-self.xyz)>.046:
            self.release()
            self.rise(high[2])
            return False
        # Stop against the fascia when the gripper body reaches it. The
        # panel beside the second lane permits less travel than the first.
        target = slot+.32*m.depth*n
        self.move(target,side,-1,.016,.004,84)
        progress = (self.xyz-slot)@n
        held = self.width>.01
        if held and progress<.018:
            self.move(entry,side,-1,.017,.006)
            middle = .5*(m.slot(0)+m.slot(1))
            self.move(target+.18*(middle-slot),side,-1,.014,.005,84)
            progress = (self.xyz-slot)@n
            held = self.width>.01
        self.event('insert',self.xyz,progress,self.width)
        self.release()
        self.move(self.xyz+.008*UP,side,1,.008,.003,9)
        self.move(entry+.008*UP,side,1,.021,.007,70)
        # The horizontal wrist view now looks into the remembered lane.
        inside = max(color_near(self.wrist,slot+d*n-.028*UP,.105,index) for d in (.045,.10,.15))
        self.event('check',inside,self.width)
        self.rise(high[2])
        self.move(high-.035*n,self.down)
        return held and progress>.018 and self.width>.048 and inside>.02

    def run(self):
        self.survey()
        if self.oven is None or any(p is None for p in self.memory):
            self.survey(True)
        if self.oven is None or not self.open_door():
            return
        for index in range(2):
            for attempt in range(3):
                if self.step+240>self.limit:
                    return
                item = self.locate(index,attempt)
                if item is not None and self.pick(item,attempt) and self.insert(index):
                    self.seated.append(self.oven.slot(index))
                    break
            else:
                return


def run_episode(sim,reset_packet):
    ctx = EpisodeContext.from_sandbox(sim,reset_packet)
    task = Task(ctx)
    try:
        with ctx.control_deadline(task.limit):
            task.run()
    except (TimeLimit,EpisodeEnded):
        pass
    return {'summary':ctx.summary(),'motion':task.events}
