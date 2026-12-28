"""Pick butter into the pan, tip the sauce twice and stow it upright."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded
from poliact.perception.rgb_geometry import intersect_horizontal_plane
from .vision import HEIGHT, norm, detect, select, in_view, support

ACTION_SPACE = 'ee_pose'


def down(yaw):
    return Rotation.from_euler('xyz', [np.pi, 0., yaw])


def nearest_yaw(angle, reference):
    return reference + (angle-reference+np.pi/2) % np.pi - np.pi/2


def position(xy,z):
    return np.r_[xy,z]


class Dropped(Exception):
    pass


class Stop(Exception):
    pass


class Cook:
    def __init__(self, ctx):
        self.ctx = ctx
        self.deadline = min(2470, self.obs.max_steps or 2500)-10
        self.origin = self.xyz.copy()
        self.yaw = self.obs.tcp[5]
        self.held = None
        self.upright_grasp = False
        self.placed = None
        self.pours = 0
        self.cycled = False
        self.memory = {}

    @property
    def obs(self):
        return self.ctx.current

    @property
    def xyz(self):
        return np.asarray(self.obs.tcp[:3])

    @property
    def gap(self):
        return float(np.abs(self.obs.fingers_m).sum())

    @property
    def left(self):
        return self.deadline-self.obs.ref.step

    def cam(self, name='wrist'):
        return self.obs.cameras[name]

    def command(self, xyz, rot, grip):
        if self.left <= 0:
            raise Stop('step reserve')
        self.ctx.act(np.r_[xyz, rot.as_euler('xyz'), grip])
        if self.held and self.gap < .009:
            self.held = None
            raise Dropped()

    def steady(self, xyz, rot, grip, ticks):
        for _ in range(ticks):
            self.command(xyz, rot, grip)

    def move(self, xyz, rot, grip=1, *, fine=False, guard=False, limit=85):
        """Closed-loop pose servo. Bound position and SO(3) error per command."""
        step, tol = (.013, .0035) if fine else (.041, .012)
        stall = 0
        for _ in range(limit):
            err = xyz-self.xyz
            cur = Rotation.from_euler('xyz', self.obs.tcp[3:])
            angle = (rot*cur.inv()).as_rotvec()
            if norm(err) < tol and norm(angle) < (.046 if fine else .085):
                return True
            goal = self.xyz + err*min(1, step/max(1.e-8, norm(err)))
            target = Rotation.from_rotvec(angle*min(1,.18/max(1.e-8,norm(angle))))*cur
            last = self.xyz.copy()
            self.command(goal,target,grip)
            stall = stall+1 if norm(self.xyz-last)<(.0011 if guard else .00028) and norm(angle)<.1 else 0
            if stall >= (4 if guard else 10):
                break
        return norm(self.xyz-xyz) < (.008 if fine else .022)

    def rise(self, rot, grip=1):
        return self.move(position(self.xyz[:2], self.high),rot,grip)

    def sweep(self, center, kinds):
        views = []
        for dx,dy in ((0,0),(.085,-.16),(.085,.16),(-.11,.12),(-.11,-.12)):
            if self.left < 350:
                break
            xy = center+np.array([dx,dy])
            self.move(position(xy,self.high),down(self.yaw))
            views.extend(detect(self.cam(),self.xyz[:2],self.table,kinds,.58))
            views.extend(detect(self.cam('front'),self.center,self.table,kinds,1.02))
        return views

    def survey(self):
        start = self.origin
        rot = down(self.yaw)
        cameras = []
        front = [self.cam('front')]
        for offset in (0., .108, -.108):
            self.move(start+np.array([.025,offset,.065]),rot)
            cameras.append(self.cam())
            front.append(self.cam('front'))
        self.table = support(cameras, self.xyz[2])
        if self.table is None:
            for d in (-.07,.07):
                self.move(start+np.array([.14,d,.045]),rot)
                cameras.append(self.cam())
            self.table = support(cameras,self.xyz[2])
        if self.table is None:
            # A rough hover-distance prior for low-texture views. Refine by contact on descent.
            self.table = start[2]-.23
        self.high = self.table+.255
        mid = front[0].intrinsics[:2,2]
        look = intersect_horizontal_plane(front[0], *mid, self.table+.03)
        self.center = start[:2].copy()
        if look is not None and norm(look[:2]-self.center)<.48:
            self.center = look[:2]
        seen = []
        for c in front:
            seen.extend(detect(c,self.center,self.table,HEIGHT,1.02))
        for c in cameras:
            seen.extend(detect(c,start[:2],self.table,HEIGHT,.84))
        missing = [k for k in HEIGHT if select(seen,k) is None or select(seen,k).score < .46]
        if missing:
            self.rise(rot)
            seen.extend(self.sweep(self.center, missing))
        self.memory = {k: select(seen,k) for k in HEIGHT}
        self.ctx.log('survey', support_z=self.table, targets={k: t.xy.tolist() if t else None for k,t in self.memory.items()})
        # Recheck the two destinations while the hand is empty.
        for k in ('rack','pan'):
            item = self.memory[k]
            if item is None:
                continue
            self.rise(rot)
            self.move(position(item.xy,self.high),rot)
            local = self.local(k, item.xy)
            if local is not None and local.score > item.score*.67:
                self.memory[k] = local

    def local(self, kind, near, extra=0.):
        span = .56 if kind in ('pan','rack') else .29
        hits = detect(self.cam(),near,self.table+extra,[kind],span)
        t = select(hits,kind,near)
        if t and norm(t.xy-near)<.092:
            return t
        return None

    def find(self, kind, near=None):
        seen = detect(self.cam('front'), self.center, self.table, [kind], 1.05)
        seen += detect(self.cam(), self.xyz[:2], self.table, [kind], .57)
        candidate = select(seen,kind,near)
        if candidate is None or candidate.score < .35:
            seen.extend(self.sweep(self.center, [kind]))
            candidate = select(seen,kind,near)
        return candidate

    def open(self, rot):
        self.held = None
        here = self.xyz.copy()
        self.steady(here,rot,1,12)
        if self.gap < .065:
            here[2] += .008
            self.steady(here,rot,1,10)
        self.rise(rot)
        self.ctx.hold(3,1)

    def stand_on_end(self, rot, length, contact):
        """Right a horizontal cylinder at its own site, then regrasp with a vertical tool.

        Its axis at pickup is tool Y, so a quarter turn around tool X takes it
        vertical. Choose the sign that puts the wrist closer to the robot.
        Never use this side grasp as the reference for counting pours.
        """
        self.upright_grasp = False
        axis = rot.as_matrix()[:,1]
        direction = 1 if np.dot(axis[:2], contact[:2]-self.origin[:2]) >= 0 else -1
        radial = direction*axis
        sideways = rot*Rotation.from_rotvec([-direction*np.pi/2,0.,0.])
        # Only rotate after a straight vertical lift. Both ends stay above the table.
        pivot = position(contact[:2],self.high)
        if not self.move(pivot,sideways,-1, fine=True):
            self.move(pivot,rot,-1)
            self.move(contact,rot,-1,fine=True,guard=True)
            self.open(rot)
            return
        seat = position(contact[:2],self.table+max(.04,length*.52))
        self.move(seat,sideways,-1,fine=True,guard=True)
        self.held = None
        self.steady(self.xyz.copy(),sideways,1,14)
        self.move(self.xyz-.084*radial,sideways,1,fine=True)
        self.rise(sideways)
        self.move(pivot,rot,1)

    def grasp(self, kind, target, attempt):
        xy = target.xy.copy()
        rot = down(self.yaw)
        self.rise(rot)
        self.move(position(xy,self.high),rot)
        self.upright_grasp = False
        # Keep the front estimate and a clearance view. A closer view may
        # contain only a sliver of the label or be entirely behind a finger.
        if kind == 'sauce':
            clear = self.local(kind,xy)
            if clear and clear.lid and norm(clear.xy-xy) < .055:
                target = clear
        for height in (.205,.155):
            self.move(position(xy,self.table+height),rot, fine=True)
            t = self.local(kind,xy)
            if t and (kind!='sauce' or t.lid or not target.lid):
                target = t
                xy = t.xy.copy()
        if kind=='sauce':
            # View directly above the cylinder to disambiguate perspective elongation.
            wrist = self.cam()
            view = intersect_horizontal_plane(wrist,*wrist.intrinsics[:2,2],self.table+HEIGHT[kind])
            if view is not None and norm(view[:2]-xy)<.14:
                self.move(position(self.xyz[:2]+(xy-view[:2]),self.table+.19),rot, fine=True)
                t = self.local(kind,xy)
                if t and (t.lid or not target.lid):
                    target = t
            if not target.lid:
                # Look from the opposite side of the finger occlusion before
                # committing to the best available contour.
                delta = .074*np.array([np.cos(self.yaw),np.sin(self.yaw)])
                for sign in (1,-1):
                    self.move(position(xy+sign*delta,self.high),rot)
                    t = self.local(kind,xy)
                    if t and t.lid:
                        target = t
                        break
            xy = target.xy.copy()
        elongated = target.length > target.width*1.45
        # The fingertips bracket the optical horizontal, parallel to tool X.
        if kind=='butter' or elongated:
            a = nearest_yaw(target.yaw+np.pi/2,self.yaw)
            if kind=='butter' and attempt:
                a += (.08 if attempt%2 else -.08)
        else:
            # Retain yaw travel in both directions for tilting. With a nearly
            # lateral grip the wrist can swing sideways without folding back.
            a = self.yaw + [.26,.05,.46,-.15][attempt]
        rot = down(a)
        self.move(position(xy,self.table+.15),rot,fine=True)
        t = self.local(kind,xy)
        if t is not None and norm(t.xy-xy)<.035 and (kind=='butter' or t.lid):
            target = t
            xy = t.xy.copy()
        # Butter is barely more than a centimeter high. Let both tips reach the
        # support before pinching, then keep that measured contact height fixed.
        lift = .001 if kind=='butter' else (.031 if elongated else .046-.003*attempt)
        self.move(position(xy,self.table+lift+.04),rot,fine=True)
        self.move(position(xy,self.table+lift),rot,fine=True,guard=True)
        contact = self.xyz.copy()
        self.steady(contact,rot,-1,15)
        if self.gap < .011:
            self.open(rot)
            return None
        self.held = kind
        self.move(contact+np.array([0,0,.061]),rot,-1,fine=True)
        self.rise(rot,-1)
        seen = in_view(self.cam('front'),self.xyz,kind,.061) or in_view(self.cam(),self.xyz,kind,.055)
        self.ctx.log('lift', item=kind, seen=seen, gap=self.gap, contact=contact.tolist())
        if self.gap < .013 or not seen or self.xyz[2] < self.high-.04:
            self.move(contact,rot,-1,fine=True,guard=True)
            self.open(rot)
            return None
        if kind == 'sauce':
            if elongated and not target.lid and self.pours==0:
                self.stand_on_end(rot,target.length,contact)
                return None
            if not target.lid:
                # A side label can be nearly square. Test for a round metal
                # top at the expected lifted height before using this grip.
                top = self.local(kind,self.xyz[:2],self.xyz[2]-contact[2])
                if not (top and top.lid and norm(top.xy-self.xyz[:2])<.03):
                    self.move(contact,rot,-1,fine=True,guard=True)
                    self.open(rot)
                    return None
            self.upright_grasp = True
        self.pick_point = contact.copy()
        return rot, contact[2]-self.table

    def put_back(self, rot):
        # A failed approach leaves the source footprint clear. Avoid releasing at transit height.
        self.rise(rot,-1)
        above = position(self.pick_point[:2],self.high)
        if not self.move(above,rot,-1):
            raise Stop('cannot safely return to pick site')
        self.move(self.pick_point,rot,-1,fine=True,guard=True)
        self.open(rot)

    def seat(self, kind, goal, rot, height):
        pan = kind=='butter'
        if not pan:
            # The divider is parallel to the bay depth. Turn only in yaw, so
            # the opening fingers extend along it and stay clear of both walls.
            yaw = nearest_yaw(self.memory['rack'].yaw+np.pi/2,self.obs.tcp[5])
            rot = down(yaw)
            if not self.move(position(self.xyz[:2],self.high),rot,-1,fine=True):
                return False
        if not self.move(position(goal,self.high),rot,-1):
            if not self.move(position(goal,self.high-.022),rot,-1,fine=True):
                return False
        bottom = self.table + height + .012
        approach = bottom+.055 if pan else self.table+HEIGHT['rack']+height+.012
        if not self.move(position(goal,approach),rot,-1,fine=not pan):
            self.rise(rot,-1)
            return False
        self.move(position(goal,bottom),rot,-1,fine=True,guard=True)
        if norm(self.xyz[:2]-goal)>.026 or self.xyz[2]>bottom+.045:
            self.rise(rot,-1)
            return False
        self.steady(self.xyz.copy(),rot,-1,3)
        self.open(rot)
        local = self.local(kind,goal,.012 if pan else .021)
        radius = min(.058,self.memory['pan'].width*.31) if pan else .064
        if local is not None and norm(local.xy-goal)<radius:
            return local.xy
        front = self.cam('front')
        center = position(goal,self.table+HEIGHT[kind]+(.012 if pan else .021))
        if in_view(front,center,kind,.037) and not in_view(front,self.xyz,kind,.035):
            return goal.copy()
        return None

    def tilt(self):
        # The can's vertical axis is invariant to yaw about that axis.
        z = Rotation.from_euler('xyz',self.obs.tcp[3:]).as_matrix()[2,2]
        return float(np.arccos(np.clip(-z,-1,1)))

    def pour(self, rot, height):
        if self.held != 'sauce' or not self.upright_grasp or self.cycled:
            return False
        # At full tilt the palm sweeps sideways beyond the pan rim. Keep its
        # entire cross section and the can above the taller drainer throughout.
        wrist_clearance = max(.089, height+.035)
        point = position(self.placed,self.table+HEIGHT['rack']+wrist_clearance)
        if not self.move(position(self.placed,self.high),rot,-1):
            return False
        if not self.move(point,rot,-1,fine=True):
            return False
        self.steady(point,rot,-1,7)
        arc = np.linspace(0.,-1.27,24)
        retreat = np.linspace(arc[-1],0.,12)
        arc_ticks = len(arc)+len(retreat)+10+20
        while self.pours < 2:
            if self.left < (2-self.pours)*arc_ticks + 17 + 110:
                return False
            self.cycled = True
            for theta in arc[1:]:
                goal = rot*Rotation.from_rotvec([0.,theta,0.])
                self.command(point,goal,-1)
            for tick in range(10):
                self.command(point,goal,-1)
                tipped = self.tilt()
                if tipped>1.13 and tick>=2:
                    break
            if tipped>.99:
                self.pours += 1
            for theta in retreat[1:]:
                self.command(point,rot*Rotation.from_rotvec([0.,theta,0.]),-1)
            self.steady(point,rot,-1,20)
            error = self.tilt()
            self.ctx.log('cycle',tilt=tipped, upright_error=error)
            if error>.10 or norm(self.xyz-point)>.022:
                # A deflection on the return stroke is still the same pour.
                # Unload the wrist vertically and re-center with only upright
                # targets. Leave the count locked if the hand cannot recover.
                raised = position(self.xyz[:2],max(self.xyz[2],point[2]+.045))
                self.move(raised,rot,-1,limit=45)
                self.move(point,rot,-1,fine=True,limit=45)
                self.steady(point,rot,-1,14)
                error = self.tilt()
            if error>.10 or tipped<=.99 or norm(self.xyz-point)>.022:
                return False
            self.cycled = False
        vertical = down(self.obs.tcp[5])
        self.steady(point,vertical,-1,17)
        return self.rise(vertical,-1)

    def work(self):
        self.survey()
        for kind,dest in (('butter','pan'),('sauce','rack')):
            fixture = self.memory[dest]
            if dest == 'pan' and fixture is None:
                fixture = self.memory[dest] = self.find(dest)
                if fixture is None:
                    return 'no visible pan'
            hint = self.memory[kind]
            for attempt in range(4):
                reserve = 380 if kind=='sauce' and self.pours<2 else 165
                if self.left < reserve or self.cycled:
                    break
                if kind=='sauce' and self.pours==2 and fixture is None:
                    fixture = self.memory[dest] = self.find(dest)
                    if fixture is None:
                        continue
                if attempt or not hint or kind=='sauce':
                    hint = self.find(kind,hint.xy if hint else None) or hint
                if hint is None:
                    continue
                try:
                    picked = self.grasp(kind,hint,attempt)
                    if not picked:
                        continue
                    rot,height = picked
                    if kind=='sauce' and self.pours<2:
                        if not self.pour(rot,height):
                            if self.cycled:
                                return 'incomplete arc'
                            self.put_back(rot)
                            continue
                    if fixture is None:
                        # Stowing is independent of counting. Check the newly cleared
                        # front view, then park upright before an empty-hand search.
                        fresh = detect(self.cam('front'),self.center,self.table,[dest],1.05)
                        fixture = self.memory[dest] = select(fresh,dest)
                        if fixture is None:
                            self.put_back(rot)
                            continue
                    goals = [fixture.xy] if dest=='pan' else fixture.bays(self.origin[:2])
                    for goal in goals:
                        result = self.seat(kind,goal,rot,height)
                        if result is not False:
                            break
                    if isinstance(result,np.ndarray):
                        if kind=='butter':
                            self.placed = result
                        else:
                            return 'stowed'
                        break
                    if self.held:
                        self.put_back(rot)
                    hint = None
                except Dropped:
                    self.open(down(self.obs.tcp[5]))
                    hint = None
            if kind=='butter' and self.placed is None:
                return 'butter unconfirmed'
        return 'stow unconfirmed'


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    cook = Cook(ctx)
    try:
        reason = cook.work()
    except (Stop, NeedObservation, EpisodeEnded) as exc:
        reason = str(exc)
    return {'summary':ctx.summary(), 'result':reason, 'pours':cook.pours}
