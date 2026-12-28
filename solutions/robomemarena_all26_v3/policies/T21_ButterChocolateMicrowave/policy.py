"""Open the hinged door, load butter, then load pudding beside it."""
import numpy as np
from scipy.spatial.transform import Rotation as R
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded, NeedObservation
from .geometry import UP, unit, flat, survey_points, find_oven
from .boxes import observe, choose, visible, support, THICKNESS

ACTION_SPACE = 'ee_pose'


def attitude(approach,jaw,ref=None):
    # The reported hand frame has X across the pads and Z toward the tips.
    z=unit(approach)
    y=unit(np.cross(z,jaw))
    x=np.cross(y,z)
    options=[R.from_matrix(np.stack([k*x,k*y,z],axis=1)) for k in (1,-1)]
    if ref is None:
        return options[0]
    return min(options,key=lambda q:(q*ref.inv()).magnitude())


class Arm:
    """Short receding-horizon motions with explicit angle and stall limits."""
    def __init__(self,ctx):
        self.ctx=ctx
        self.limit=min(ctx.current.max_steps or 2500,2500)-14

    @property
    def obs(self):
        return self.ctx.current

    @property
    def pos(self):
        return self.obs.tcp[:3].copy()

    @property
    def rot(self):
        return R.from_euler('xyz',self.obs.tcp[3:6])

    @property
    def gap(self):
        return np.abs(self.obs.fingers_m).sum()

    @property
    def left(self):
        return self.limit-self.obs.ref.step

    def hold(self,n,g):
        if self.left<=n:
            raise NeedObservation('step reserve')
        self.ctx.hold(n,gripper=g)

    def go(self,p,q,g=1,fine=False,cap=86,speed=None):
        tol,atol=(.0026,.045) if fine else (.010,.098)
        speed=speed or (.014 if fine else .042)
        best,stale=10.,0
        for _ in range(cap):
            if self.left<=0:
                raise NeedObservation('step reserve')
            d=p-self.pos
            rot=self.rot
            v=(q*rot.inv()).as_rotvec()
            dist,angle=np.linalg.norm(d),np.linalg.norm(v)
            if dist<tol and angle<atol:
                return True
            error=dist+.07*angle
            if error<best-.00075:
                best,stale=error,0
            else:
                stale+=1
                if stale>10:
                    break
            xyz=self.pos+unit(d)*min(dist,speed)
            rpy=(R.from_rotvec(unit(v)*min(.20,angle))*rot).as_euler('xyz')
            self.ctx.act(np.r_[xyz,rpy,g])
        return np.linalg.norm(p-self.pos)<tol*2.4 and (q*self.rot.inv()).magnitude()<atol*2

    def raise_to(self,z,g=1):
        p=self.pos
        p[2]=max(p[2],z)
        self.go(p,self.rot,g)
        return self.pos[2]>=z-.018

    def transit(self,p,q,z,g=1):
        if not self.raise_to(z,g):
            return False
        return self.go(p+UP*(z-p[2]),q,g)

    def release(self):
        self.hold(12,1)
        if self.gap<.064:
            self.go(self.pos+.008*UP,self.rot,1,True,cap=10)
            self.hold(7,1)
        return self.gap>.057


class Load:
    def __init__(self,ctx):
        self.arm=Arm(ctx)
        self.oven=None
        self.initial=self.arm.pos
        self.down=attitude(-UP,self.arm.rot.as_matrix()[:,0])
        self.side=unit(flat(self.cam('front').camera_to_world[:3,0]))
        self.forward=np.cross(UP,self.side)
        self.placed=[]
        self.held=None
        self.table=None
        self.views=[]
        self.closed=self.cam('front')

    def cam(self,which):
        return self.arm.obs.cameras[which]

    def note(self,tag,**data):
        self.arm.ctx.log(tag,**data)

    def look(self,offsets,anchor):
        a=self.arm
        if not a.raise_to(anchor[2]):
            return
        for x,y in offsets:
            if a.left<260:
                break
            a.go(anchor+self.side*x+self.forward*y,self.down,cap=59)
            a.hold(2,1)
            self.views.append(self.cam('wrist'))

    def survey(self):
        self.views=[self.cam('wrist')]
        anchor=self.initial+UP*.097
        for offsets in [[(-.13,-.046),(.126,-.05)],[(-.2,.104),(.032,-.146),(.197,.107)]]:
            self.look(offsets,anchor)
            points=survey_points(self.views)
            self.table=support(points,self.views,self.initial)
            if self.table is None:
                continue
            choices=[(find_oven(cam,self.table),cam) for cam in (self.closed,self.cam('front'))]
            self.oven,self.closed=max(choices,key=lambda pair:pair[0].confidence if pair[0] else -10)
            if self.oven:
                self.note('appliance',base=self.oven.base.tolist(),handle=self.oven.handle.tolist())
                return True
        return False

    @property
    def high(self):
        return self.oven.base[2]+self.oven.height+.069

    def pull(self,trial,angle):
        a,o=self.arm,self.oven
        # Reacquire the connector at its measured location after a slip.
        q=attitude(-UP,-o.right)
        offset=o.inward*(.005+trial*.004)-UP*(.004+trial*.003)
        def pose(t):
            turn=R.from_rotvec(-UP*t)
            return o.arc(t)+turn.apply(offset),turn*q
        handle,hand=pose(angle)
        if not a.transit(handle,hand,self.high):
            return angle
        a.go(handle+.036*UP,hand,1,True)
        a.go(handle,hand,1,True)
        a.hold(14,-1)
        last=angle
        for t in np.arange(angle+.074,1.71,.074):
            if a.gap<.004:
                break
            target,hand=pose(t)
            a.go(target,hand,-1,True,cap=13,speed=.018)
            if np.linalg.norm(a.pos-target)>.027 or a.gap<.004:
                break
            last=t
        a.release()
        a.raise_to(self.high)
        return last

    def push_panel(self,t):
        # If the handle slips, finish from the exposed inside of the panel.
        a,o=self.arm,self.oven
        q=attitude(-UP,o.inward,self.down)
        hinge=o.hinge-UP*.012
        def point(angle):
            return hinge+.226*(o.right*np.cos(angle)-o.inward*np.sin(angle))
        start=max(.18,t-.39)
        if not a.transit(point(start),q,self.high):
            return
        a.hold(10,-1)
        a.go(point(start),q,-1,True)
        for theta in np.arange(start,1.60,.09):
            if not a.go(point(theta),q,-1,cap=16,speed=.021):
                break
        a.raise_to(self.high,-1)
        a.release()

    def check_door(self,previous,contact):
        a,o=self.arm,self.oven
        a.go(self.initial+UP*(self.high-self.initial[2]),self.down)
        a.hold(3,1)
        front=o.door_angle(self.cam('front'),self.closed)
        # An outward push may hide the frame against a dark background.
        # Preserve the latest supported angle and look down at the opening.
        estimate=max(previous,contact-.075,front if front is not None else 0.)
        if front is None or estimate<1.29:
            # Sight along the hinge to minimize foreshortening of the rail.
            for depth in (-.009,.003):
                view=o.base-.166*o.right-depth*o.inward+UP*(o.height+.165)
                q=attitude(-UP,o.right+o.inward)
                if not a.transit(view,q,view[2]):
                    continue
                a.hold(2,1)
                measured=o.overhead_angle(self.cam('wrist'))
                if measured is not None:
                    # An absent rail cannot undo positive opening evidence.
                    if measured+.15>=estimate:
                        estimate=max(previous,contact-.075,measured)
                        break
        self.note('swing',angle=float(estimate))
        return estimate

    def open(self):
        angle=0.
        for trial in range(4):
            if self.arm.left<730 or angle>1.29:
                break
            contact=0.
            if angle>.34:
                self.push_panel(angle)
            else:
                contact=self.pull(trial,angle)
            angle=self.check_door(angle,contact)
        return angle

    def search(self,kind,recover):
        anchor=self.initial+UP*(self.high-self.initial[2]+.024)
        if recover:
            self.views=[]
            self.look([(-.135,-.065),(.145,-.063)],anchor)
        candidates=observe(self.cam('front'),self.table,True)
        for cam in self.views:
            candidates.extend(observe(cam,self.table,recover=recover))
        best=choose(candidates,kind,self.oven)
        if best is None or best.scores[kind]<.16:
            self.views=[]
            self.look([(-.19,.08),(.03,-.13),(.21,.025)],anchor)
            for cam in self.views:
                candidates.extend(observe(cam,self.table,recover=recover))
            best=choose(candidates,kind,self.oven)
        return best

    def pick(self,box,kind,attempt):
        a=self.arm
        q=attitude(-UP,box.jaw,self.down)
        if not a.transit(box.top,q,self.high):
            return False
        a.go(box.top+UP*.139,q)
        a.hold(2,1)
        near=choose(observe(self.cam('wrist'),self.table,recover=attempt>0),kind,self.oven,box.top)
        if near is not None and np.linalg.norm(flat(near.top-box.top))<.045:
            box=near
        q=R.from_rotvec(UP*[0,.12,-.14][attempt])*attitude(-UP,box.jaw,a.rot)
        # Seat the fingertips at the table before closing, especially on the
        # thin butter carton. Bias toward the end that turns up on insertion.
        p=box.top+q.as_matrix()[:,1]*[.005,0.,.008][attempt]
        thickness=THICKNESS[kind]
        p[2]=self.table+.005+.24*thickness
        # A standing package is pinched across its thin dimension. Empty
        # closures settle below 4 mm, including when the fingers touch.
        self.min_gap=.015
        if box.top[2]>self.table+thickness+.009:
            self.min_gap=max(.006,.57*thickness)
            p[2]=self.table+.56*(box.top[2]-self.table)
        self.note('grasp',item=kind,p=p.tolist(),jaw=box.jaw.tolist())
        a.go(p+.055*UP,q)
        a.go(p,q,1,True)
        if np.linalg.norm(a.pos-p)>.019 or a.left<30:
            return False
        for _ in range(9):
            a.ctx.act(np.r_[p,q.as_euler('xyz'),-1])
        a.hold(6,-1)
        if a.gap<self.min_gap or np.linalg.norm(flat(a.pos-p))>.023:
            a.release()
            return False
        a.go(a.pos+.084*UP,q,-1,True,speed=.021)
        seen=any(visible(self.cam(k),a.pos-UP*.008,kind) for k in ('front','wrist'))
        if a.gap<self.min_gap or not seen:
            if a.gap>self.min_gap:
                a.go(p,q,-1,True)
            a.release()
            return False
        self.held=box
        if not a.raise_to(self.high,-1):
            a.go(p,q,-1)
            a.release()
            self.held=None
            return False
        return a.gap>self.min_gap

    def insert(self,kind):
        a,o=self.arm,self.oven
        # Projected opening spans about 21 cm, centred toward the hinge.
        # Aim diagonally so the wide palm stays near the centre of the opening.
        lane=-1 if not self.placed else 1
        side=o.right*(-.039+lane*.036)
        mouth=o.base+side+UP*.091
        advance=o.inward+lane*.39*o.right
        q=attitude(advance-.21*UP,-o.right)
        start=mouth-o.inward*.134-lane*.036*o.right
        # Turn in free space beyond the swung panel. Finish yaw before
        # tipping so the pads do not have to resist both rotations at once.
        align=attitude(-UP,-o.right)
        staging=o.base+.038*o.right-.21*o.inward+.104*UP
        if not a.transit(staging,align,self.high,-1) or a.gap<self.min_gap:
            return False
        a.go(staging,align,-1,speed=.029)
        a.go(staging,q,-1,True,speed=.022)
        if a.gap<self.min_gap or not a.go(start,q,-1,True,speed=.024) or a.gap<self.min_gap:
            return False
        for depth in np.arange(-.113,.121,.021):
            offset=np.clip((depth-.077)*.39,-.036,.006)*lane
            target=mouth+depth*o.inward+offset*o.right
            a.go(target,q,-1,True,cap=13,speed=.019)
            x,d,h=o.local(a.pos)
            if depth-d>.016 or a.gap<self.min_gap:
                break
        end=a.pos
        # A palm stop after the tips have cleared the sill is a valid release
        # pose. Keep the pads open during an axial withdrawal.
        x,d,h=o.local(end)
        safe=d>.039 and a.gap>self.min_gap and abs(h-.091)<.025
        released=False
        if safe:
            a.go(end-UP*(.013 if kind==0 else .007),q,-1,True,cap=14)
            end=a.pos
            if a.gap>self.min_gap:
                released=a.release()
        if released:
            a.go(end+.014*UP,q,1,True)
        grip=1 if released else -1
        a.go(start,q,grip,speed=.018)
        if o.local(a.pos)[1]>-.068:
            # If a finger catches a lip, centre vertically and back out
            # along the cavity normal before attempting a clearance lift.
            here=a.pos
            centered=here+UP*(mouth[2]-here[2])
            a.go(centered,q,grip,True,cap=16)
            a.go(centered-o.inward*(o.local(centered)[1]+.122),q,grip,speed=.014)
            if o.local(a.pos)[1]>-.055:
                raise NeedObservation('withdrawal obstructed')
        if not released:
            return False
        self.held=None
        # The side panel occludes the floor from front. Inspect through the
        # aperture with the wrist and check the sill for accidental withdrawal.
        a.hold(5,1)
        seen=visible(self.cam('wrist'),end-.031*UP,kind,.050)
        if not seen:
            a.go(start-.026*o.inward+.016*UP,q)
            a.hold(3,1)
            seen=visible(self.cam('wrist'),end-.046*UP,kind,.068)
        a.raise_to(self.high)
        loose=choose(observe(self.cam('front'),self.table,True),kind,o,near=mouth-o.inward*.044)
        self.note('seat',position=end.tolist(),visible=bool(seen),width=float(a.gap))
        if not seen or (loose is not None and loose.scores[kind]>.28):
            return False
        self.placed.append(end)
        return True

    def recover(self):
        a=self.arm
        if self.held is not None and a.gap>self.min_gap:
            # A blocked load is returned to the source if clearance allows.
            src=self.held.top
            if a.transit(src,self.down,self.high,-1):
                a.go(src+.008*UP,self.down,-1)
        a.release()
        self.held=None
        a.raise_to(self.high)

    def run(self):
        if not self.survey():
            return
        angle=self.open()
        if angle<1.05:
            self.note('entrance_obstructed',angle=angle)
            return
        for kind in (0,1):
            for attempt in range(3):
                if self.arm.left<195:
                    return
                box=self.search(kind,attempt>0)
                if box is None:
                    continue
                if self.pick(box,kind,attempt) and self.insert(kind):
                    break
                self.recover()
            else:
                return


def run_episode(sim,reset_packet):
    ctx=EpisodeContext.from_sandbox(sim,reset_packet)
    task=Load(ctx)
    try:
        task.run()
    except (EpisodeEnded,NeedObservation):
        pass
    return {'summary':ctx.summary()}
