"""Ordered butter transfer and two pours, using only in-episode RGB and proprioception."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded, SkillStatus
from poliact.control.visual_servo import tilt_pour_cycle
from . import vision as eye

ACTION_SPACE = 'ee_pose'


def down(yaw):
    return np.array([np.pi,0.,yaw])


def jaw_yaw(angle, reference=0.):
    return reference + (angle-reference+np.pi/2)%np.pi - np.pi/2


def tilt_error(tcp):
    return np.arccos(np.clip(-R.from_euler('xyz',tcp[3:]).as_matrix()[2,2],-1.,1.))


class Sequence:
    def __init__(self, ctx):
        self.ctx = ctx
        self.initial = self.tcp.copy()
        self.height = self.initial[2]-.26  # rough survey prior, updated from visual parallax
        center = eye.under(self.cam(), self.height)
        self.center = self.initial[:2].copy()
        if center is not None:
            d = center[:2]-self.center
            self.center += d*min(1.,.32/max(np.linalg.norm(d),.001))
        self.high = max(self.height+.324,self.initial[2])
        self.pan = None
        self.seated = None
        self.pours = 0
        self.tilted = False
        self.events = []

    def observe_pour(self, obs):
        # Watch the actual excursion. A terminal frame can arrive during the
        # final upright pause, before the motion primitive returns.
        angle = tilt_error(obs.tcp)
        if np.sum(np.abs(obs.fingers_m))<.012:
            self.tilted = False
        elif angle>1.0:
            self.tilted = True
        elif self.tilted and angle<.115:
            self.pours += 1
            self.tilted = False

    @property
    def tcp(self):
        return self.ctx.current.tcp

    @property
    def step(self):
        return self.ctx.current.ref.step

    def cam(self, name='wrist'):
        return self.ctx.current.cameras[name]

    def gap(self):
        return np.sum(np.abs(self.ctx.current.fingers_m))

    def record(self, event, *vals):
        self.events.append([self.step,event]+[np.round(v,4).tolist() for v in vals])

    def go(self, xy, z, yaw=np.pi/2, grip=1, fine=False, ticks=78):
        goal = np.r_[xy,z]
        try:
            self.ctx.move(goal,down(yaw),gripper=grip,max_ticks=ticks,
                          max_step_m=.013 if fine else .042,
                          tolerance_m=.0035 if fine else .012,
                          rotation_tolerance_rad=.045 if fine else .08)
        except NeedObservation:
            pass
        return np.linalg.norm(self.tcp[:3]-goal) < (.012 if fine else .034)

    def rise(self, yaw, grip, z=None):
        self.go(self.tcp[:2], self.high if z is None else z,yaw,grip)
        return self.tcp[2]>self.height+.217

    def survey(self, kinds, initial=False):
        # Cover both sides of the central sight line. Recalculate the camera
        # footprint at each stop to compensate for the eye-in-hand offset.
        views = [self.cam()] if initial else []
        if not self.rise(self.tcp[5],1):
            return {}
        for i,offset in enumerate(((0,0),(.108,.115),(-.10,-.125),(-.10,.145),(.10,-.145))):
            if self.step>2060:
                break
            aim = self.center + offset
            if i:
                spot = eye.under(self.cam(),self.height)
                if spot is not None:
                    aim -= np.clip(spot[:2]-self.tcp[:2],-.10,.10)
            self.go(aim,self.high,ticks=47)
            self.ctx.hold(2,1)
            views.append(self.cam())
            if i==2 and initial:
                table = eye.support(views+[self.cam('front')],self.center,self.height)
                if table is not None:
                    self.height = table
                self.high = self.height+.31
                self.record('support',self.height,self.center)
            if i>=2:
                seen = {k:eye.find(views,self.center,self.height,k) for k in kinds}
                if all(t and t.strength>.45 for t in seen.values()):
                    break
        result = {}
        if views:
            views.append(self.cam('front'))
            for k in kinds:
                t = eye.find(views,self.center,self.height,k,relaxed=not initial)
                if t is None:
                    t = eye.find(views,self.center,self.height,k,relaxed=True)
                if t:
                    self.record(k,t.xyz,t.angle,t.span,t.strength)
                    result[k]=t
        return result

    def center_item(self, item, yaw, elevation=0.):
        # Lateral visual correction at safe height, then a closer wrist view.
        table = self.height+elevation
        self.go(item.xy,self.high,yaw)
        for z in (self.high,table+(.185 if item.kind=='butter' else .251)):
            spot = eye.under(self.cam(),item.xyz[2])
            bias = spot[:2]-self.tcp[:2] if spot is not None else np.zeros(2)
            self.go(item.xy-bias,z,yaw,1,True,42)
            self.ctx.hold(2,1)
            refined = eye.refine(self.cam(),item,table)
            if refined is None:
                refined = eye.find([self.cam()],self.center,table,item.kind,item.xy,True)
            if refined and np.linalg.norm(refined.xy-item.xy)<.050:
                item = refined
        self.go(item.xy,self.tcp[2],yaw,1,True,36)
        return item

    def on_hand(self, item, grasp_z):
        # Look at the projected package on the closed hand from both cameras.
        # The old stationary object cannot explain pigment on the raised hand
        # in the oblique front view.
        point = self.tcp[:3].copy()
        point[2] += item.xyz[2]-grasp_z-.012
        for name in ('front','wrist'):
            cam = self.cam(name)
            uv,depth = eye.project_points(cam,point[None])
            if depth[0]<=.025:
                continue
            x,y = np.rint(uv[0]).astype(int)
            radius = int(np.clip(.048*cam.intrinsics[0,0]/depth[0],9,120))
            h,w = cam.rgb.shape[:2]
            roi = cam.rgb[max(0,y-radius):min(h,y+radius),max(0,x-radius):min(w,x+radius)]
            if roi.size and np.count_nonzero(eye.pigment(roi,item.kind))>max(6,.003*roi.shape[0]*roi.shape[1]):
                return True
        return False

    def open_clear(self, yaw):
        self.ctx.hold(14,1)
        if self.gap()<.056:
            self.go(self.tcp[:2],self.tcp[2]+.008,yaw,1,True,18)
            self.ctx.hold(10,1)
        self.rise(yaw,1)

    def pick(self, item, attempt):
        milk = item.kind=='milk'
        # Fingers travel along local X. Line up with the package's short side.
        yaw = np.pi/2 if milk else np.pi/2+jaw_yaw(item.angle)
        if attempt:
            yaw += (.18 if attempt==1 else -.22)
        if not self.rise(self.tcp[5],1):
            return None
        on_rim = self.pan and np.linalg.norm(item.xy-self.pan.xy)<self.pan.span*.62
        elev = (.019 if on_rim and not milk else 0.)
        item = self.center_item(item,yaw,elev)
        side = milk and item.span>.105
        if not milk or side:
            yaw = jaw_yaw(item.angle+np.pi/2,np.pi/2) + (0.,.10,-.13)[attempt%3]
        else:
            yaw = np.pi/2 + (item.angle+np.pi/4)%(np.pi/2)-np.pi/4 + (0.,.08,-.08)[attempt%3]
        # Keep the palm above the gable while pinching the straight walls.
        dz = (.034 if side else (.114,.118,.110)[attempt%3]) if milk else .022
        z = self.height + elev + dz
        self.record('approach '+item.kind,item.xy,z,yaw)
        self.go(item.xy,z+.044,yaw,1,True)
        # From 44 mm above, bound contact time even if a fingertip hits the table.
        self.go(item.xy,z,yaw,1,True,18)
        if np.linalg.norm(self.tcp[:2]-item.xy)>.022 or self.tcp[2]>z+.037:
            self.open_clear(yaw)
            return None
        self.ctx.hold(17,-1)
        grip_height = self.tcp[2]
        self.go(self.tcp[:2],z+.070,yaw,-1,True,55)
        raised = self.rise(yaw,-1)
        self.ctx.hold(3,-1)
        visual = self.on_hand(item,grip_height)
        self.record('lift',self.gap(),grip_height,int(visual),self.tcp)
        if self.gap()<.012 or not visual or not raised:
            if self.gap()>.012:
                self.go(item.xy,grip_height+.007,yaw,-1)
            self.open_clear(yaw)
            return None
        return yaw,grip_height-self.height-elev,side

    def seated_butter(self, surveyed=None):
        # Inspect a free view of the pan after withdrawing the hand.
        if self.pan is None:
            return None
        detected = False
        for shift in ((.055,0),(-.06,.06)):
            self.go(self.pan.xy+shift,self.high)
            self.ctx.hold(3,1)
            views = [self.cam(),self.cam('front')]
            update = eye.find(views,self.center,self.height,'pan',self.pan.xy)
            if update and np.linalg.norm(update.xy-self.pan.xy)<.033:
                self.pan = update
            # Apply both survey appearance models here too. A weak gold
            # signal can be consistent across all views of a seated box.
            for relaxed in (False,True):
                butter = eye.find(views,self.center,self.height+.012,'butter',
                                  self.pan.xy,relaxed=relaxed)
                if butter is not None:
                    detected = True
                    dist = np.linalg.norm(butter.xy-self.pan.xy)
                    self.record('in pan check',butter.xyz,dist)
                    if dist < min(.059,self.pan.span*.32):
                        return butter
        # Retain recent multiview evidence across temporary occlusion. The
        # caller invalidates this observation whenever a grasp is attempted.
        if not detected and surveyed and surveyed.strength>1.0:
            if np.linalg.norm(surveyed.xy-self.pan.xy)<min(.046,self.pan.span*.25):
                return surveyed
        return None

    def transfer(self, item):
        for attempt in range(3):
            fresh = item if not attempt else None
            if self.step>1450:
                break
            if not item or not self.pan or attempt:
                seen = self.survey(['pan','butter'])
                self.pan = seen.get('pan',self.pan)
                fresh = seen.get('butter')
                item = fresh or item
            if not self.pan or not item:
                continue
            if np.linalg.norm(item.xy-self.pan.xy)<self.pan.span*.34:
                self.seated = self.seated_butter(fresh)
                if self.seated:
                    return True
            grasp = self.pick(item,attempt)
            if grasp is None:
                continue
            yaw,dz,_ = grasp
            arrived = self.go(self.pan.xy,self.high,yaw,-1)
            if not arrived or self.gap()<.012:
                self.open_clear(yaw)
                continue
            place_z = self.height+max(.014,dz)+.017
            self.go(self.pan.xy,place_z+.056,yaw,-1)
            self.go(self.pan.xy,place_z,yaw,-1,True,44)
            self.record('release',self.tcp,self.gap())
            self.open_clear(yaw)
            self.seated = self.seated_butter()
            if self.seated:
                return True
        return False

    def stand_carton(self, yaw, length):
        # Reorient a side grasp away from the pan, set down on the table and
        # resurvey before acquiring a vertical grasp. The narrower printed
        # end of a gable carton points towards its top.
        pos = self.tcp[:3].copy()
        cam = self.cam()
        mask = eye.pigment(cam.rgb,'milk')
        y,x = np.nonzero(mask)
        base = R.from_euler('xyz',down(yaw))
        along = base.apply([0.,1.,0.])
        uv = eye.project(cam,pos)
        axis = eye.project(cam,pos+.05*along)-uv
        t = (np.column_stack((x,y))-uv)@axis/(axis@axis+1e-6)
        sign = 1 if np.sum(t>.6)<np.sum(t<-.6) else -1
        for angle in np.linspace(0,sign*1.52,28):
            rpy = (base*R.from_rotvec([-angle,0.,0.])).as_euler('xyz')
            for _ in range(2):
                self.ctx.act(np.r_[pos,rpy,-1])
        if abs(tilt_error(self.tcp)-1.52)<.22 and self.gap()>.012:
            pos[2] = self.height + .5*length+.009
            try:
                self.ctx.move(pos,rpy,gripper=-1,max_step_m=.015,max_ticks=68)
            except NeedObservation:
                pass
        self.ctx.hold(15,1)
        retreat = self.tcp[:3] - .105*R.from_euler('xyz',self.tcp[3:]).apply([0.,0.,1.])
        try:
            self.ctx.move(retreat,self.tcp[3:],gripper=1,max_ticks=46)
            self.ctx.move(np.r_[retreat[:2],self.high],rpy,gripper=1,max_ticks=57)
        except NeedObservation:
            pass
        self.rise(yaw,1)

    def pour(self, milk):
        # Count failed acquisitions separately from righting the carton.
        # Every righting motion advances the control clock by at least 71
        # steps and transitions back to a fresh survey and grasp, even if
        # the previous release tipped the carton over again.
        misses = 0
        resurvey = milk is None
        while misses<3 and self.step<=2050:
            if resurvey:
                milk = self.survey(['milk']).get('milk',milk)
            resurvey = True
            if not milk:
                misses += 1
                continue
            grasp = self.pick(milk,misses)
            if not grasp:
                misses += 1
                continue
            yaw,offset,side = grasp
            if side:
                self.stand_carton(yaw,max(.114,milk.span))
                continue
            target = .75*self.seated.xy+.25*self.pan.xy
            axis = -np.array([np.cos(yaw),np.sin(yaw)])
            pivot = target-.030*axis
            above = self.height+max(.192,offset+.097)
            self.go(pivot,self.high,yaw,-1)
            self.go(pivot,above,yaw,-1,True,66)
            self.ctx.hold(5,-1)
            if self.gap()<.012 or np.linalg.norm(self.tcp[:2]-pivot)>.035 or tilt_error(self.tcp)>.12:
                if self.gap()>.012:
                    self.rise(yaw,-1)
                    self.go(milk.xy,self.high,yaw,-1)
                    self.go(milk.xy,self.height+offset+.006,yaw,-1)
                self.open_clear(yaw)
                misses += 1
                continue
            self.record('ready',self.tcp,self.gap())
            unsubscribe = self.ctx.register_observer(self.observe_pour)
            try:
                for expected in (1,2):
                    # One committed excursion at a time. No retry of ambiguous tilts.
                    result = tilt_pour_cycle(self.ctx,tilt_rad=1.16,tilt_axis='y',num_pours=1,
                        hold_tilt_ticks=11,upright_hold_ticks=16,max_rot_step_rad=.095,gripper=-1)
                    if (self.pours!=expected or self.gap()<.012 or tilt_error(self.tcp)>.15
                            or result.status != SkillStatus.VERIFIED):
                        self.go(pivot,above,yaw,-1,True)
                        break
            finally:
                unsubscribe()
            # Fixed upright pose with explicit feedback throughout the monitor window.
            for _ in range(43):
                self.ctx.act(np.r_[pivot,above,down(yaw),-1])
            return

    def run(self):
        seen = self.survey(['pan','butter','milk'],initial=True)
        self.pan = seen.get('pan')
        if self.transfer(seen.get('butter')):
            self.pour(seen.get('milk'))


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    task = Sequence(ctx)
    try:
        with ctx.control_deadline(2460):
            task.run()
    except (NeedObservation, EpisodeEnded):
        pass
    return {'summary':ctx.summary(),'events':task.events if task.pours<2 else [],'pours':task.pours}
