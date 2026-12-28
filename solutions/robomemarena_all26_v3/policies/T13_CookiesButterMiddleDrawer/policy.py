"""Open the middle drawer and pack the two requested cartons in order."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, UncertainAction, EpisodeEnded
from poliact.perception.rgb_geometry import intersect_horizontal_plane
from .vision import (UP, unit, localize, refine_drawer, measure_open,
                     locate_open_bar, best_box, seen_near, seated_label, shifted_cookies)

ACTION_SPACE = 'ee_pose'
OPEN, CLOSE = 1, -1


def downward(axis):
    # In the observed TCP frame the jaws close along local x.
    yaw = (np.arctan2(axis[1],axis[0])+np.pi/2)%np.pi
    return np.array([np.pi,0.,yaw])


def hook(out, angle):
    z = -np.sin(angle)*out - np.cos(angle)*UP
    y = unit(np.cross(UP,out))
    if y[0]<0:
        y = -y
    return Rotation.from_matrix(np.column_stack((np.cross(y,z),y,z))).as_euler('xyz')


class Packer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.home = self.xyz.copy()
        self.down = downward(np.array([1.,0.,0.]))
        self.drawer = None
        self.survey = []
        self.seated = {}
        self.limit = min(2490,self.obs.max_steps or 2500)-8

    @property
    def obs(self):
        return self.ctx.current

    @property
    def xyz(self):
        return self.obs.tcp[:3]

    @property
    def gap(self):
        return np.sum(np.abs(self.obs.fingers_m))

    @property
    def remaining(self):
        return self.limit-self.obs.ref.step

    def cam(self, key='front'):
        return self.obs.cameras[key]

    def move(self, xyz, rpy, grip=OPEN, fine=False, ticks=55):
        if not fine:
            ticks = max(ticks, int(20+np.linalg.norm(self.xyz-xyz)/.009))
        try:
            self.ctx.move(xyz, rpy, gripper=grip, max_ticks=ticks,
                          max_step_m=.014 if fine else .042,
                          tolerance_m=.0035 if fine else .012,
                          rotation_tolerance_rad=.05 if fine else .08)
        except (NeedObservation, UncertainAction):
            pass
        return np.linalg.norm(self.xyz-xyz)

    def hold(self, n, grip):
        self.ctx.hold(n,grip)

    def height(self, z, rpy, grip=OPEN):
        return self.move(self.xyz+UP*(z-self.xyz[2]), rpy, grip)

    def survey_scene(self):
        front = self.cam()
        self.survey = [front,self.cam('wrist')]
        h,w = front.rgb.shape[:2]
        center = intersect_horizontal_plane(front,w*.5,h*.55,self.home[2]-.19)
        if center is None:
            center = self.home.copy()
        shift = center-self.home
        shift[2] = 0
        center = self.home + unit(shift)*min(.29,np.linalg.norm(shift))
        right = front.camera_to_world[:3,0].copy()
        right[2] = 0.
        right = unit(right)
        self.vantages = [center+.16*UP+off*right for off in (.18,-.18,0.)]
        self.drawer = localize([front],self.home)
        if self.drawer is None:
            self.height(self.vantages[0][2],self.down)
            for v in self.vantages:
                self.move(v,self.down)
                self.hold(2,OPEN)
                self.survey.extend([self.cam(),self.cam('wrist')])
                self.drawer = localize(self.survey,self.home)
                if self.drawer is not None:
                    break
        if self.drawer is not None:
            d = self.drawer
            aim = d.shut+.205*d.outward+.035*UP
            self.move(aim+.11*UP,self.down)
            self.move(aim-.045*d.side,hook(d.outward,1.37),ticks=75)
            self.hold(3,OPEN)
            refine_drawer(front,self.cam('wrist'),d)

    @property
    def clear(self):
        # Stay above the lip and upper handle, within reach at full lateral stretch.
        return self.drawer.shut[2]+.142

    def open_middle(self):
        d = self.drawer
        for attempt in range(3):
            if self.remaining < 300:
                break
            out = d.outward
            pose = hook(out,1.32+.06*attempt)
            target = d.pull + (.0,.006,-.006)[attempt]*UP
            entry = target+.112*out
            if attempt:
                self.move(entry+UP*(self.clear-entry[2]), self.down)
                self.move(entry+.07*UP,pose)
            else:
                self.move(entry+.05*out,pose)
            self.move(entry,pose,fine=True)
            err = self.move(target-.006*out,pose,fine=True,ticks=38)
            self.hold(12,CLOSE)
            start = self.xyz.copy()
            if err<.035 and self.gap>.004:
                self.move(start+(.195-d.extension)*out,pose,CLOSE,True,68)
                self.hold(3,CLOSE)
            travel = (self.xyz-start)@out
            engaged = self.gap > .004
            self.hold(9,OPEN)
            self.move(self.xyz+.085*out,pose)
            self.height(self.clear,pose)
            self.move(self.xyz+.08*d.side,self.down)
            self.hold(2,OPEN)
            extension = measure_open(self.cam(),d)
            if extension is not None:
                d.extension = extension
            elif engaged:
                d.extension = np.clip(d.extension+travel,0,.195)
            if d.extension > .135:
                return True
        return d.extension > .095

    def map_interior(self):
        # The slide distance alone does not resolve foreshortening of the top.
        # Re-observe the isolated middle bar from above to locate both slots.
        d = self.drawer
        front = self.cam()
        for lateral in (-.035,-.078):
            look = d.pull+.061*d.outward+lateral*d.side+.181*UP
            self.move(look,self.down)
            self.hold(3,OPEN)
            if locate_open_bar(front,self.cam('wrist'),d):
                break

    def locate(self, kind, retry):
        views = [self.cam('wrist'),self.cam()]
        if not retry:
            views += self.survey
        box = best_box(views,kind,self.drawer)
        if box is None or retry or box.score > .85:
            for v in self.vantages:
                if self.remaining < 200:
                    break
                self.move(v+UP*(self.clear-v[2]),self.down)
                self.hold(2,OPEN)
                views.extend([self.cam('wrist'),self.cam()])
                box = best_box(views,kind,self.drawer)
                if box is not None and box.score < .45:
                    break
        return box

    def grasp(self, kind, box, attempt):
        center = box.center.copy()
        self.height(self.clear,self.down)
        # Avoid unfolding the elbow at full height on the way to a distant box.
        # Observe from slightly inboard and extend only at the lower hover.
        inward = self.home-center
        inward[2] = 0.
        inset = unit(inward)*np.clip(np.linalg.norm(inward)-.31,0,.105)
        self.move(center+inset+UP*(self.clear-center[2]),self.down)
        self.height(center[2]+.19,self.down)
        self.hold(2,OPEN)
        # Update lateral center and jaw orientation in the close overhead view.
        fresh = best_box([self.cam('wrist')],kind,self.drawer,center)
        if fresh is not None and np.linalg.norm(fresh.center-center)<.105:
            box, center = fresh, fresh.center.copy()
        angle = downward(box.long)
        angle[2] += (0.,.10,-.11,0.)[attempt%4]
        self.move(center+.50*inset+.102*UP,angle)
        # A small offset along the carton leaves the jaws centered across it.
        center += .085*(inset@box.long)*box.long
        self.move(center+.047*UP,angle,fine=True)
        error = self.move(center,angle,fine=True,ticks=22)
        if error > .024:
            return False
        self.hold(13,CLOSE)
        self.move(self.xyz+.081*UP,angle,CLOSE,True,36)
        self.hold(3,CLOSE)
        if self.gap < .009:
            return False
        visual = any(seen_near(self.cam(k),kind,self.xyz,.055) for k in ('wrist','front'))
        # At the edge of reach the elbow can straighten during the lift.
        # First clear the tabletop vertically, then bring the elbow back into
        # flexion by completing the rise on an inward path.
        toward_home = self.home-self.xyz
        toward_home[2] = 0.
        if np.linalg.norm(toward_home) > .33:
            self.height(self.drawer.table+.224,angle,CLOSE)
            if self.gap < .009 or self.xyz[2] < self.drawer.table+.190:
                return False
            waypoint = self.xyz+.135*unit(toward_home)
            waypoint[2] = self.clear
            self.move(waypoint,angle,CLOSE)
        else:
            self.height(self.clear,angle,CLOSE)
        self.hold(2,CLOSE)
        visual |= any(seen_near(self.cam(k),kind,self.xyz,.058) for k in ('wrist','front'))
        return self.gap>.009 and visual and self.xyz[2]>self.clear-.052

    def remember_seating(self,kind,sign):
        """Update memory from a fresh view after the fingers have cleared the lip."""
        d = self.drawer
        slot = d.slot(sign)
        if self.gap<=.066 or self.xyz[2]<=slot[2]+.075:
            return False
        if seated_label(self.cam('wrist'),kind,d,sign):
            self.seated[kind] = slot.copy()
            return True
        if kind=='cookies':
            observed = shifted_cookies(self.cam('wrist'),self.cam(),d)
            if observed is not None:
                self.seated[kind] = observed
                return True
        return False

    def inspect_after_transfer(self,kind,sign):
        # Slipping into the drawer and missing the drawer can produce the
        # same finger readings. Return for a settled view before regrasping.
        if self.remember_seating(kind,sign):
            return True
        if self.remaining < 60:
            return False
        d = self.drawer
        target = d.slot(sign)+.025*d.outward
        target[2] = self.clear+.042
        self.move(target,downward(d.side))
        self.hold(4,OPEN)
        return self.remember_seating(kind,sign)

    def release(self,kind,box,sign):
        d = self.drawer
        slot = d.slot(sign)
        pose = downward(d.side)
        high = slot + UP*(self.clear-slot[2])
        self.move(high,pose,CLOSE)
        if self.gap>=.009:
            if np.linalg.norm(self.xyz[:2]-slot[:2])>.036:
                return False
            # Keep a clearance above the top pull while the jaws separate.
            self.move(slot+.088*UP,pose,CLOSE,True,22)
        # Always withdraw and inspect, including a slip during transit or descent.
        self.hold(10,OPEN)
        if self.gap < .054:
            self.move(self.xyz+.014*UP,pose,OPEN,True,10)
            self.hold(6,OPEN)
        self.move(self.xyz+.106*UP,pose,OPEN,True,34)
        self.height(self.clear,pose)
        self.hold(3,OPEN)
        for shift in (None, .060*d.outward-.036*d.side):
            if shift is not None:
                self.move(high+shift+.03*UP,pose)
                self.hold(3,OPEN)
            if self.remember_seating(kind,sign):
                return True
        return False

    def pack(self, kind, sign):
        pending = False
        for i in range(4):
            if self.remaining < 140:
                break
            box = self.locate(kind,i)
            # The table search excludes the drawer. Resolve an uncertain
            # transfer independently, even if no new grasp candidate exists.
            if pending and self.inspect_after_transfer(kind,sign):
                return True
            if box is None:
                continue
            if self.grasp(kind,box,i):
                pending = True
                if self.release(kind,box,sign):
                    return True
            self.hold(8,OPEN)
            self.move(self.xyz+.055*UP,self.obs.tcp[3:],OPEN,True,20)
            self.height(self.clear,self.down)
            self.hold(2,OPEN)
            if pending and self.remember_seating(kind,sign):
                return True
        return pending and self.inspect_after_transfer(kind,sign)

    def run(self):
        self.survey_scene()
        if self.drawer is None or not self.open_middle():
            return
        self.map_interior()
        if self.pack('cookies',-1):
            side = (self.seated['cookies']-self.drawer.slot(0))@self.drawer.side
            self.pack('butter',1 if side<0 else -1)


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    arm = Packer(ctx)
    try:
        with ctx.control_deadline(arm.limit):
            arm.run()
    except (EpisodeEnded, NeedObservation, UncertainAction):
        pass
    return {'summary': ctx.summary(), 'seated': list(arm.seated)}
