"""Inspect, remember and return to a drawer before transferring the butter."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded
from . import vision as vis
from .vision import Z, unit, flat

ACTION_SPACE = 'ee_pose'


def rot(rpy):
    return Rot.from_euler('xyz',rpy)


def downward(yaw):
    return rot([np.pi,0,yaw])


def closest(reference, desired):
    return min((desired,desired*rot([0,0,np.pi])),key=lambda r:(r*reference.inv()).magnitude())


def facing(n,tilt):
    # Local x is the jaw axis and z points from palm to fingertips.
    z = -np.cos(tilt)*n - np.sin(tilt)*Z
    y = np.cross(Z,n)
    return Rot.from_matrix(np.column_stack([np.cross(y,z),y,z]))


class Arm:
    def __init__(self,ctx):
        self.ctx = ctx
        self.home = self.xyz
        self.end = min(ctx.current.max_steps or 2500,2500)-5

    @property
    def remaining(self):
        return self.end-self.ctx.current.ref.step

    @property
    def xyz(self):
        return self.ctx.current.tcp[:3].copy()

    @property
    def orientation(self):
        return rot(self.ctx.current.tcp[3:6])

    @property
    def gap(self):
        return float(np.abs(self.ctx.current.fingers_m).sum())

    def cam(self,name='wrist'):
        return self.ctx.current.cameras[name]

    def move(self,p,R,g=1,fine=False,limit=48,contacts=None):
        """Use measured progress to stop at contacts and cap rotation per tick."""
        speed,tol = (.016,.003) if fine else (.044,.009)
        history = []
        for _ in range(min(limit,self.remaining)):
            d = p-self.xyz
            a = (R*self.orientation.inv()).as_rotvec()
            length,angle = np.linalg.norm(d),np.linalg.norm(a)
            if length < tol and angle < (.05 if fine else .10):
                return True
            history.append(length+.07*angle)
            if len(history)>7 and history[-7]-history[-1] < .001:
                break
            target = self.xyz + d*min(1,speed/max(length,1e-7))
            dest = Rot.from_rotvec(a*min(1,.28/max(angle,1e-7)))*self.orientation
            self.ctx.act(np.r_[target,dest.as_euler('xyz'),g])
            if contacts is not None and .011<self.gap<.029:
                contacts.append(self.xyz)
        return False

    def hold(self,ticks,g):
        if self.remaining>0:
            self.ctx.hold(min(ticks,self.remaining),g)

    def rise(self,z,g=1):
        if self.xyz[2]<z:
            self.move(np.r_[self.xyz[:2],z],self.orientation,g)


def search_views(arm):
    """Try ranked proposals, refresh after clearing the arm, then scan both sides."""
    base = arm.xyz
    tested = []
    for refresh in (False,True):
        if refresh:
            arm.rise(base[2]+.13)
            arm.move(base+.13*Z,closest(arm.orientation,downward(np.pi/2)))
        for focus,n in vis.proposals(arm.cam('front'),base[2]-.065):
            if any(np.linalg.norm(focus-p)<.04 and n@direction>.9 for p,direction in tested):
                continue
            if np.linalg.norm(focus-base)>.90:
                continue
            tested.append((focus,n))
            yield focus,n
            if len(tested)>=4:
                break
    frame = arm.cam('front').camera_to_world
    cross = unit(flat(frame[:3,0]))
    center = base-.06*Z-.15*unit(flat(frame[:3,2]))
    for n in (cross,-cross):
        yield center-.40*n,n


def survey(arm):
    for focus,n in search_views(arm):
        if arm.remaining<1400:
            break
        t = np.cross(Z,n)
        views = []
        for shift,tilt in [(-.17,.48),(-.012,.48),(-.092,.29),(-.21,.62)]:
            pos = focus+shift*t+.30*n+.16*Z
            arm.move(pos,facing(n,tilt))
            arm.hold(3,1)
            cam = arm.cam()
            col = vis.column(cam,focus)
            if col is not None:
                views.append((cam,col))
                if len(views)>=2 and np.linalg.norm(cam.camera_to_world[:3,3]-views[0][0].camera_to_world[:3,3])>.09:
                    break
        cab = vis.fit(views,focus,n)
        if cab is not None:
            arm.ctx.log('cabinet',handles=cab.handles.tolist(),direction=cab.normal.tolist())
            return cab
    return None


class Drawers:
    def __init__(self,arm,cab):
        self.arm,self.cab = arm,cab
        self.memory = []
        self.extent = np.zeros(3)

    def measure(self,i,physical):
        """Check a conflicting front track using independent wrist observations."""
        arm,cab = self.arm,self.cab
        front = vis.slide(arm.cam('front'),cab,i)
        if front is not None and abs(front-physical)<.033:
            return front
        wrist = vis.wrist_slide(arm.cam(),cab,i)
        if wrist is not None and abs(wrist-physical)<.03:
            return wrist
        # Move off the handle axis so projected slide motion is visible.
        n,t,h = cab.normal,cab.side,cab.handles[i]
        arm.move(h+.265*n+.04*Z,arm.orientation)
        arm.move(h+.29*n+.122*Z-.13*t,facing(n,.48))
        arm.hold(2,1)
        oblique = vis.wrist_slide(arm.cam(),cab,i)
        if oblique is not None:
            if wrist is not None and abs(wrist-oblique)<.028:
                return .5*(oblique+wrist)
            if abs(oblique-physical)<.04 or (front is not None and abs(oblique-front)<.025):
                return oblique
        # With no corroborated contradiction, trust sustained finger contact.
        return physical

    def pull(self,i):
        arm,cab = self.arm,self.cab
        h,n = cab.handles[i],cab.normal
        goal = .182
        travel = self.extent[i]
        for attempt in range(3):
            if arm.remaining<125:
                break
            start = h+n*travel
            R = facing(n,(.18,.33,.08)[attempt])
            entry = start+.095*n
            if arm.xyz[2]>entry[2]+.065:
                arm.move(np.r_[entry[:2],arm.xyz[2]],R)
            arm.move(entry,R)
            arm.move(start+.030*n,R)
            contact = start+n*(.000,-.006,-.003)[attempt]
            arm.move(contact,R,1,True)
            arm.hold(11,-1)
            # The pads can slip off the bar after the drawer hits its stop.
            # Track the last sustained engagement before that slip.
            contacts = []
            arm.move(h+goal*n,R,-1,True,68,contacts)
            predicted = travel
            if len(contacts)>=4:
                predicted = float(np.clip((contacts[-3]-h)@n,0,goal))
            arm.hold(9,1)
            arm.move(arm.xyz+.108*n,R)
            travel = self.measure(i,predicted)
            arm.ctx.log('pull',drawer=i,measured=travel,estimate=predicted)
            if travel>.115:
                break
        self.extent[i] = travel
        return travel>.086

    def inspect(self,i):
        arm,cab = self.arm,self.cab
        d = self.extent[i]
        front = cab.handles[i]+d*cab.normal
        target = front-(.04+.47*d)*cab.normal
        z = max(front[2]+.146,cab.handles[0,2]+.075)
        arm.rise(z)
        samples = []
        for lateral in (-.055,.008):
            eye = np.r_[front[:2],z]+cab.side*lateral+.024*cab.normal
            arm.move(eye,facing(cab.normal,np.arctan2(z-target[2],.058+.46*d)))
            arm.hold(3,1)
            cam = arm.cam()
            result = vis.contents(cam,cab,i,d)
            samples.append(result)
            if result[0]>130:
                break
        record = max(samples,key=lambda s:s[0])
        self.memory.append(record)
        arm.ctx.log('inspection',drawer=i,evidence=record[0],location=record[1].tolist())

    def close(self,i):
        arm,cab = self.arm,self.cab
        n,h = cab.normal,cab.handles[i]
        for attempt in range(2):
            R = facing(n,.29)
            p = h+n*(self.extent[i]+.080)
            arm.move(np.r_[p[:2],arm.xyz[2]],R,-1)
            arm.move(p,R,-1)
            arm.move(h+.010*n,R,-1,True,68)
            contact = (arm.xyz-h)@n
            arm.hold(3,-1)
            arm.move(h+.114*n,R,-1)
            self.extent[i] = self.measure(i,max(0.,contact-.016))
            if self.extent[i]<.021:
                return True
        return False

    def check_all(self):
        for i in range(len(self.cab.handles)):
            if not self.pull(i):
                return None
            self.inspect(i)
            if not self.close(i):
                return None
        winner = max(range(len(self.memory)),key=lambda i:self.memory[i][0])
        if self.pull(winner):
            return winner
        return None


def find_box(arm,cab,recover=False):
    arm.rise(cab.clear)
    height = cab.table+.020
    candidates = vis.boxes(arm.cam('front'),height)
    n,t = cab.normal,cab.side
    R = closest(arm.orientation,facing(n,np.pi/2))
    # On a possible drop, look past each end of the drawer front, even if
    # a red tabletop distractor is already visible to the fixed camera.
    views = [(.18,-.20),(.18,.20),(.30,0.)] if recover else []
    views += [(.47,0.),(.47,-.20),(.47,.20)]
    for j,(out,side) in enumerate(views):
        if (candidates and (not recover or j>=2)) or arm.remaining<145:
            break
        focus = cab.handles[-1]+out*n+side*t
        arm.move(np.r_[focus[:2],cab.clear],R)
        arm.hold(2,1)
        candidates.extend(vis.boxes(arm.cam(),height))
        candidates.extend(vis.boxes(arm.cam('front'),height))
    if not candidates:
        return None
    _,pt,yaw = max(candidates,key=lambda t:t[0])
    arm.move(np.r_[pt[:2],cab.clear],R)
    arm.hold(2,1)
    updated = vis.boxes(arm.cam(),height,pt)
    if updated:
        _,pt,yaw = updated[0]
    return pt,yaw


def carry(arm,cab,drawers,index):
    h,n,t = cab.handles[index],cab.normal,cab.side
    d = drawers.extent[index]
    _,existing = drawers.memory[index]
    # Leave space for the long cheese carton. Among sites with enough
    # separation favour the one nearer the initial arm pose for reach.
    sites = [h+(d*.52-.017)*n+side*.074*t for side in (-1,1)]
    def clearance(site):
        gap = abs((site-existing)@t)-.061
        return min(gap,.010)-.18*np.linalg.norm(flat(site-arm.home))
    spot = max(sites,key=clearance)
    for yaw_offset in (0.,.12,-.16):
        if arm.remaining<110:
            break
        target = find_box(arm,cab,recover=yaw_offset!=0.)
        if target is None:
            continue
        top,yaw = target
        R = closest(arm.orientation,downward(yaw+np.pi/2+yaw_offset))
        arm.move(top+.112*Z,R)
        local = vis.boxes(arm.cam(),top[2],top)
        if local:
            _,top,yaw = local[0]
            R = closest(arm.orientation,downward(yaw+np.pi/2+yaw_offset))
        arm.move(top+.032*Z,R,1,True)
        arm.move(top-.012*Z,R,1,True)
        arm.hold(13,-1)
        arm.rise(cab.clear,-1)
        visible = any(vis.see_butter(arm.cam(name),arm.xyz) for name in ('front','wrist'))
        arm.ctx.log('lift',target=top.tolist(),visible=visible,width=arm.gap)
        if arm.gap<.014 or not visible:
            arm.hold(10,1)
            continue
        R = closest(arm.orientation,downward(np.arctan2(t[1],t[0])))
        arm.move(np.r_[spot[:2],cab.clear],R,-1,limit=78)
        if arm.gap<.014:
            arm.hold(10,1)
            continue
        arm.move(spot+.083*Z,R,-1)
        # Open just above the rim, keeping the outer fingertip clear of the wall.
        arm.move(spot+.041*Z,R,-1,True)
        arm.hold(13,1)
        if arm.gap<.054:
            arm.move(arm.xyz+.014*Z,R,1,True)
            arm.hold(9,1)
        arm.rise(cab.clear)
        eye = np.r_[h[:2],max(cab.clear,h[2]+.145)]+(d+.022)*n-.055*t
        arm.move(eye,facing(n,np.arctan2(eye[2]-h[2],.055+.46*d)))
        arm.hold(3,1)
        inside = vis.rectify(arm.cam(),vis.drawer_grid(cab,index,d))
        red = int(vis.butter_mask(inside).sum())
        arm.ctx.log('seating',red_pixels=red,gap=arm.gap)
        if arm.gap>.054 and (red>55 or vis.see_butter(arm.cam('front'),spot)):
            return True
        # Resolve a missed seating check from the other side of the cavity.
        # Failure returns to the search and grasp loop with both lateral views.
        arm.move(eye+.105*t,facing(n,1.10))
        arm.hold(4,1)
        inside = vis.rectify(arm.cam(),vis.drawer_grid(cab,index,d))
        if arm.gap>.054 and vis.butter_mask(inside).sum()>55:
            return True
    return False


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    arm = Arm(ctx)
    try:
        cab = survey(arm)
        if cab is not None:
            drawers = Drawers(arm,cab)
            winner = drawers.check_all()
            if winner is not None and carry(arm,cab,drawers,winner):
                drawers.close(winner)
    except (EpisodeEnded,NeedObservation) as e:
        ctx.log('control_stop',reason=str(e))
    return {'summary':ctx.summary()}
