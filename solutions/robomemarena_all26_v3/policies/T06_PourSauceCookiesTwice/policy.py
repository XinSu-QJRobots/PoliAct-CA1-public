"""Pick a sauce can, pour twice over cookies, then stow upright."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded
from .vision import can_near, estimate, lid_direction, support_height

ACTION_SPACE = 'ee_pose'


def down(yaw):
    return Rotation.from_euler('xyz', [np.pi, 0., yaw])


def nearest_axis(axis, yaw):
    angle = np.arctan2(axis[1],axis[0])
    return yaw + (angle - yaw + np.pi/2) % np.pi - np.pi/2


class PourTask:
    def __init__(self, ctx):
        self.ctx = ctx
        self.home = self.tcp[:3].copy()
        self.yaw = self.tcp[5]
        self.clear = self.home[2]+.095
        self.views = []
        self.events = []
        self.n_pours = 0
        self.peaks = 0
        self.arc_max = None
        self.slot_attempts = [0,0]
        self.grip = 1
        self.table = None
        self.set_grasp_frame(self.yaw)
        self.cookies = self.rack = self.sauce = None
        self.last = None
        self.seated = False

    @property
    def obs(self):
        return self.ctx.current

    @property
    def step(self):
        return self.obs.ref.step

    @property
    def tcp(self):
        return np.asarray(self.obs.tcp)

    @property
    def rot(self):
        return Rotation.from_euler('xyz',self.tcp[3:6])

    @property
    def width(self):
        return np.sum(np.abs(self.obs.fingers_m))

    def note(self, name, *values):
        self.events.append([self.step,name,*[np.round(v,4).tolist() for v in values]])

    def command(self, action):
        self.ctx.act(action)
        if self.arc_max is not None:
            # Latch the first crossing immediately, even if the wrist
            # rebounds, tracking stalls, or attachment is lost later.
            angle = self.tilt_angle()
            if self.arc_max < .78 <= angle:
                self.peaks += 1
            self.arc_max = max(self.arc_max,angle)

    def move(self, xyz, orientation=None, *, speed=.038, tol=.009, limit=90,
             settle=1, turn=.15, angle_tol=.045, check=False, tipping=False):
        """Limit live tracking error, including through the Euler wrap at pi."""
        target = self.upright if orientation is None else orientation
        stable = 0
        for _ in range(limit):
            if self.step >= 2420:
                raise NeedObservation('motion reserve')
            if check and self.width < .009:
                return False
            d = xyz - self.tcp[:3]
            diff = (target*self.rot.inv()).as_rotvec()
            if np.linalg.norm(d) < tol and np.linalg.norm(diff) < angle_tol:
                if stable >= settle:
                    return True
                stable += 1
            else:
                stable = 0
            p = self.tcp[:3] + d*min(1.,speed/max(1e-7,np.linalg.norm(d)))
            rot = Rotation.from_rotvec(diff*min(1.,turn/max(1e-7,np.linalg.norm(diff))))*self.rot
            self.command(np.r_[p,rot.as_euler('xyz'),self.grip])
            if tipping and self.arc_max >= .78 and self.tilt_angle() < self.arc_max-.09:
                return False
        return False

    def dwell(self, xyz, ticks, orientation=None):
        rot = self.upright if orientation is None else orientation
        action = np.r_[xyz,rot.as_euler('xyz'),self.grip]
        for _ in range(ticks):
            self.command(action)

    def rise(self):
        return self.move(np.r_[self.tcp[:2], max(self.clear,self.tcp[2])],tol=.012)

    def survey(self, retry):
        front = self.obs.cameras['front']
        self.rise()
        center = self.home[:2]
        if retry and self.last is not None:
            center = .65*self.last + .35*center
        elif retry:
            center = center + [.035*retry,.075*(-1)**retry]
        wrists = []
        fronts = [front]
        for offset in ((0.,-.065),(0.,.065),(.12,.02),(-.11,-.04)):
            self.move(np.r_[center+offset,self.clear],tol=.014,limit=48)
            wrists.append(self.obs.cameras['wrist'])
            fronts.append(self.obs.cameras['front'])
            if len(wrists) >= 2 and self.table is None:
                self.table = support_height(wrists,self.home[2])
                if self.table is None and len(wrists) == 4:
                    self.table = support_height([front,*wrists],self.home[2])
                if self.table is not None:
                    self.clear = self.table + .295
            if self.table is None:
                continue
            self.views = [fronts[0],fronts[-1],*wrists]
            self.sauce = estimate(self.views,self.table,'sauce',prior=self.last)
            if self.sauce is None:
                continue
            if self.cookies is None or not retry:
                self.cookies = estimate(self.views,self.table,'cookies',exclude=[self.sauce.xy])
            if self.rack is None or not retry:
                self.rack = estimate(self.views,self.table,'rack',exclude=[self.sauce.xy])
            if all((self.cookies,self.rack)) and self.sauce.score > .36:
                break
        if self.table is None:
            self.note('no support')
            return False
        self.note('survey',self.table,*[o.xy if o else [] for o in (self.sauce,self.cookies,self.rack)])
        return self.sauce is not None and self.cookies is not None

    def release(self):
        self.grip = 1
        here = self.tcp[:3].copy()
        self.dwell(here,12)
        if self.width < .072:
            self.move(here + [0,0,.008],speed=.008,tol=.004,settle=5,limit=20)
            self.dwell(self.tcp[:3].copy(),8)
        opened = self.width >= .071
        self.rise()
        return opened

    def tilt_angle(self):
        return float(np.arccos(np.clip(self.rot.apply(self.can_axis)[2],-1.,1.)))

    def set_grasp_frame(self, yaw, end=None):
        self.upright = down(yaw)
        self.can_axis = np.array([0.,0.,-1.])
        # The jaw opening seen in the wrist view follows tool X, so a
        # side grasp has the long axis along one of the two tool Y rays.
        across = self.upright.apply([0.,1.,0.])
        # Oblique tipping keeps the last joints away from the wrist
        # singularity and joint 7's negative stop at the carton.
        self.tip_axis = -down(self.yaw+.49).apply([1.,0.,0.])
        if end is not None:
            sign = np.sign(end.dot(across))
            self.can_axis = np.array([0.,sign,0.])
            self.upright = self.upright*Rotation.from_euler('x',-sign*np.pi/2)

    def acquire(self, attempt):
        obj = self.sauce
        yaw = self.yaw + (1.10,1.31,.87,1.46)[attempt%4]
        if obj.flat:
            yaw = nearest_axis([-obj.axis[1],obj.axis[0]],self.yaw)
        self.set_grasp_frame(yaw)
        xy = obj.xy.copy()
        end = None
        if obj.flat:
            for sign in (-1,1):
                self.move(np.r_[xy + sign*.15*obj.axis,self.clear],tol=.012,limit=50)
                self.views.append(self.obs.cameras['wrist'])
            end = lid_direction(self.views,obj,self.table)
            if end is None:
                return False
        if not self.rise() or not self.move(np.r_[xy,self.clear],tol=.007):
            return False
        for dz in (.238,.174):
            if not self.move(np.r_[xy,self.table+dz],speed=.025,tol=.004,settle=2):
                return False
            wrist = self.obs.cameras['wrist']
            local = estimate([wrist],self.table,'sauce',prior=xy)
            if local and local.flat==obj.flat and np.linalg.norm(local.xy-xy)<.038:
                xy += .75*(local.xy-xy)
        self.last = xy.copy()
        self.lift_offset = obj.height*(.53 if not obj.flat else .50)
        target = np.r_[xy,self.table+self.lift_offset]
        self.note('grasp',target,yaw)
        self.move(np.r_[xy,self.table+obj.height+.028],speed=.015,tol=.004,limit=38)
        self.move(target,speed=.012,tol=.003,limit=65,settle=3)
        if np.linalg.norm(self.tcp[:2]-xy) > .013 or self.tcp[2]-target[2] > .023:
            self.note('blocked',self.tcp)
            return False
        self.grip = -1
        self.dwell(self.tcp[:3].copy(),16)
        self.note('closed',self.tcp,self.width)
        if self.width < .012:
            return False
        # First clear vertically, then verify co-motion before translating.
        self.move(np.r_[self.tcp[:2], self.clear-.025],speed=.019,tol=.008,check=True,settle=3)
        visible = (can_near(self.obs.cameras['front'],self.tcp[:3],.057) or
                   can_near(self.obs.cameras['wrist'],self.tcp[:3],.052))
        self.note('lift',self.tcp[:3],self.width,int(visible))
        if self.width < .012 or not visible or self.tcp[2]-self.table < .19:
            if self.width >= .012:
                self.move(target+[0,0,.008],speed=.014,tol=.006,limit=100)
            return False
        if obj.flat:
            self.set_grasp_frame(yaw,end)
            self.lift_offset = .5*obj.long
            if not self.move(self.tcp[:3].copy(),turn=.085,check=True):
                return False
        return self.tilt_angle() < .10

    def carry(self, target):
        high = max(self.table+.226,target[2]+.014)
        for p,speed,tol in [(np.r_[self.tcp[:2],high],.019,.011),
                            (np.r_[target[:2],high],.021,.013), (target,.014,.009)]:
            # The trip from the carton to the drainer can span most of
            # the table. Size its allowance for partial OSC tracking.
            ticks = 45+int(np.linalg.norm(p-self.tcp[:3])/(.16*speed))
            if not self.move(p,speed=speed,tol=tol,settle=3,check=True,limit=min(360,max(100,ticks))):
                self.note('transit',p,self.tcp,self.width)
                return False
        return True

    def finish_return(self, hold):
        """Resolve a pending physical tilt after motion recovery or regrasp."""
        if self.width < .01:
            return False
        if self.tilt_angle() > .10:
            # Drop the lateral constraint if it prevents a full return.
            hold = self.tcp[:3].copy()
            hold[2] = max(hold[2],self.table+.18)
            self.move(hold,turn=.12,speed=.012,tol=.017,check=True,limit=55)
        if self.tilt_angle() > .10 or self.width < .01:
            return False
        if self.n_pours < self.peaks:
            self.n_pours = self.peaks
            self.note('upright',self.n_pours,self.tilt_angle(),self.width)
            self.dwell(hold,16)
        return self.tilt_angle() <= .10 and self.width >= .01

    def pour(self):
        if self.peaks > self.n_pours and not self.finish_return(self.tcp[:3].copy()):
            return False
        if self.n_pours == 2:
            return True
        point = np.r_[self.cookies.xy,self.table+self.cookies.height+self.lift_offset+.113]
        # Keep the elbow flexed near the outer workspace boundary. Begin
        # and finish over the near part of the carton. As the lid tips
        # inward the wrist retracts and the TCP can reach the center.
        radial = self.cookies.xy-self.home[:2]
        inset = np.r_[radial/max(.01,np.linalg.norm(radial)),0.]*.044
        ready = point-inset
        if not self.carry(ready):
            return False
        while self.n_pours < 2:
            if self.peaks >= 2:
                return False
            # Tilt across the jaws, so both fingers rotate the container.
            peak = Rotation.from_rotvec(1.035*self.tip_axis) * self.upright
            mid = Rotation.from_rotvec(.38*self.tip_axis) * self.upright
            self.arc_max = 0.
            started = self.move(ready,mid,turn=.115,check=True,settle=1,limit=30,tipping=True)
            if started and self.peaks == self.n_pours:
                arrived = self.move(point,peak,speed=.014,turn=.130,tol=.019,
                                    angle_tol=.066,check=True,settle=0,limit=46,tipping=True)
                if arrived and self.width >= .01:
                    self.dwell(point,2,self.rot)
            self.note('tilt',self.arc_max,self.width)
            returned = self.move(ready,speed=.045,turn=.31,tol=.026,angle_tol=.075,
                                 settle=0,limit=65)
            self.arc_max = None
            if self.peaks == self.n_pours:
                return False
            if not self.finish_return(ready if returned else self.tcp[:3].copy()):
                return False
        return True

    def stow(self):
        if self.rack is None:
            for offset in ((.08,-.11),(-.09,.11)):
                if not self.carry(np.r_[self.home[:2]+offset,self.clear]):
                    return False
                self.views.extend([self.obs.cameras['front'],self.obs.cameras['wrist']])
                self.rack = estimate(self.views,self.table,'rack',exclude=[self.tcp[:2],self.cookies.xy])
                if self.rack is not None:
                    break
            if self.rack is None:
                return False
        slots = self.rack.slots()
        order = sorted(range(len(slots)),key=lambda i: (self.slot_attempts[i],
                                                        np.linalg.norm(self.tcp[:2]-slots[i])))
        for i in order:
            self.slot_attempts[i] += 1
            if self.place_in_slot(slots[i]):
                return True
            if self.grip > 0 or self.width < .01 or self.step > 2040:
                break
            # A blocked approach need not cost the grasp. Rise straight
            # clear of the walls, then try the other compartment.
            if self.tcp[2] < self.table+.20 and not self.move(
                    np.r_[self.tcp[:2],self.table+.226],speed=.016,
                    tol=.013,check=True,limit=100):
                break
        return False

    def place_in_slot(self, xy):
        start = np.r_[xy, self.table+self.lift_offset+self.rack.height+.04]
        if not self.carry(start):
            return False
        self.note('stow',xy,self.width)
        floor = self.table+self.lift_offset+.017
        self.move(np.r_[xy,floor],speed=.009,tol=.004,limit=120,settle=3,check=True)
        if self.width < .01 or self.tcp[2] > floor+.044 or np.linalg.norm(self.tcp[:2]-xy)>.022:
            return False
        opened = self.release()
        # The rack hides the label from the front. Look down for the
        # round lid inside the selected opening after lifting the fingers.
        for view in range(2):
            if view:
                shift = self.tcp[:2]-self.obs.cameras['wrist'].camera_to_world[:2,3]
                self.move(np.r_[xy+shift,self.clear],tol=.01,limit=45)
            seated = estimate([self.obs.cameras['wrist']],self.table+.012,'sauce',prior=xy)
            if opened and seated and not seated.flat and np.linalg.norm(seated.xy-xy)<.039:
                self.seated = True
                break
        self.note('placed',int(self.seated),self.width)
        return self.seated

    def run(self):
        for attempt in range(4):
            if self.step > 1890:
                break
            self.upright = down(self.yaw)
            if not self.survey(attempt):
                continue
            if self.acquire(attempt):
                complete = self.pour()
                if not complete and self.peaks > self.n_pours and self.width >= .012:
                    self.move(np.r_[self.tcp[:2],self.table+.226],speed=.016,
                              turn=.12,tol=.012,check=True,limit=75)
                    if self.finish_return(self.tcp[:3].copy()):
                        complete = self.pour()
                if complete and self.stow():
                    break
                if self.grip < 0 and self.width >= .012:
                    # Keep an attached can upright and lower at its vacated
                    # source before a new survey if a transit was blocked.
                    self.carry(np.r_[self.last,self.table+self.lift_offset+.012])
                self.last = self.tcp[:2].copy()
            if self.grip < 0:
                self.release()
            else:
                self.rise()


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    task = PourTask(ctx)
    try:
        with ctx.control_deadline(2440):
            task.run()
    except (EpisodeEnded, NeedObservation):
        task.note('stopped')
    return {'summary':ctx.summary(), 'events':task.events, 'tilts':task.peaks,
            'upright_returns':task.n_pours, 'seated':task.seated}
