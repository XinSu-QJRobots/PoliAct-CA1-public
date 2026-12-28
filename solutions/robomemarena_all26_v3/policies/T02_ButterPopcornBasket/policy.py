"""Sequential pickup and side-by-side packing from calibrated RGB."""
import numpy as np
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation
from . import vision as vis

ACTION_SPACE = 'ee_pose'


def nearest_yaw(angle, ref):
    return ref + (angle-ref+np.pi/2)%np.pi-np.pi/2


def slot(basket, item, first=None):
    axis = vis.axes(basket.yaw)[0]
    sign = 1 if item else -1
    if first is not None and item:
        sign = -1 if (first-basket.xy)@axis>0 else 1
    offset = np.clip(.18*basket.length,.026,.033)
    return basket.xy + sign*offset*axis, basket.yaw


class Transfer:
    def __init__(self, ctx):
        self.ctx = ctx
        self.home = self.tcp[:3].copy()
        self.yaw = self.tcp[5]
        # Survey standoff prior. Refined with calibrated stereo before picking.
        self.table = self.home[2]-.255
        center = vis.field_center(self.wrist,self.table)
        self.center = self.home[:2] if center is None else center[:2]
        self.basket = None
        self.first = None
        self.boxes = []
        self.baskets = []
        self.support_points = np.empty((0,3))

    @property
    def tcp(self):
        return self.ctx.current.tcp

    @property
    def wrist(self):
        return self.ctx.current.cameras['wrist']

    @property
    def front(self):
        return self.ctx.current.cameras['front']

    @property
    def step(self):
        return self.ctx.current.ref.step

    @property
    def gap(self):
        return np.sum(np.abs(self.ctx.current.fingers_m))

    def move(self, xy, z, yaw, grip=1, precise=False):
        target = np.r_[xy,z]
        try:
            self.ctx.move(target,[np.pi,0.,yaw],gripper=grip,tolerance_m=.0035 if precise else .012,
                          max_ticks=44 if precise else 58, max_step_m=.015 if precise else .041,
                          rotation_tolerance_rad=.045 if precise else .08)
        except NeedObservation:
            pass
        return np.linalg.norm(self.tcp[:3]-target)

    def lift(self, z, grip=1):
        xy = self.tcp[:2].copy()
        yaw = self.tcp[5]
        self.move(xy,max(z,self.tcp[2]),yaw,grip)
        return self.tcp[2]>z-.037

    def free(self):
        self.ctx.hold(10,1)
        if self.gap<.054:
            self.move(self.tcp[:2],self.tcp[2]+.012,self.tcp[5],1,True)
            self.ctx.hold(7,1)
        self.lift(self.table+.26)

    def viewpoint(self, focus, z):
        look = vis.field_center(self.wrist,self.table)
        offset = np.zeros(2) if look is None else self.tcp[:2]-look[:2]
        if np.linalg.norm(offset)>.18:
            offset = np.zeros(2)
        self.move(focus+offset,z,self.yaw)
        self.ctx.hold(2,1)
        return self.wrist

    def survey(self, initial=False, focus=None):
        z = self.table+.30
        views = [self.wrist]
        front = self.front
        self.lift(z)
        self.move(self.center,z,self.yaw)
        path = [[.055,-.16],[.055,.035],[-.06,.16]] if initial else [[-.12,-.13],[.10,-.10],[.10,.14],[-.11,.14]]
        for delta in path:
            if self.step>2110:
                break
            views.append(self.viewpoint(self.center+delta,z))
        if focus is not None:
            views.append(self.viewpoint(focus,z))
        if len(views)>1:
            plane,self.support_points = vis.support(views,self.table)
            if plane is None:
                plane = vis.box_plane(front,views,self.table)
            if plane is not None and (initial or abs(self.table-plane)<.02):
                self.table = plane
            self.ctx.log('support',height=float(self.table),matches=len(self.support_points))
        def collect(basket):
            hits = [h for cam in views+[front,self.front] for h in vis.regions(cam,self.table,basket)]
            return vis.merge(hits,.083 if basket else .035)
        baskets = collect(True)
        if baskets:
            self.baskets = baskets
        boxes = collect(False)
        # Save unmatched sightings through occlusion, preferring fresh evidence.
        for old in self.boxes:
            if not any(np.linalg.norm(old.xy-b.xy)<.047 for b in boxes):
                old.quality -= .6
                boxes.append(old)
        self.boxes = boxes
        if self.basket is None:
            self.basket = vis.choose_basket(self.baskets,self.boxes[:2],self.home[:2])
        if self.basket is not None and self.first is None:
            self.viewpoint(self.basket.xy,z)
            self.refine_basket()
        self.ctx.log('survey',baskets=[b.xy.tolist() for b in self.baskets[:4]],
                     boxes=[[*b.xy.tolist(),b.popcorn] for b in self.boxes[:4]])

    def refine_basket(self):
        # Associate by proximity to the remembered basket, not detection order.
        hits = vis.regions(self.wrist,self.table,True)
        near = [b for b in hits if np.linalg.norm(self.basket.xy-b.xy)<.065 and b.quality>.41]
        if near:
            self.basket = max(near,key=lambda b:b.quality)

    def center_box(self, box, item, retry):
        offset = (0,.13,-.14,.05)[retry%4]
        yaw = nearest_yaw(box.yaw+np.pi/2,self.yaw)+offset
        self.lift(self.table+.255)
        self.move(box.xy,self.table+.255,yaw)
        # Update in the wrist frame at two scales. Reject jumps to adjacent packages.
        for height in (.203,.126):
            self.move(box.xy,self.table+height,yaw,1,True)
            self.ctx.hold(2,1)
            candidates = vis.regions(self.wrist,self.table,height=vis.SIZES[item,2])
            near = [h for h in candidates if np.linalg.norm(h.xy-box.xy)<.045]
            if near:
                best = max(near,key=lambda h:h.quality-13*np.linalg.norm(h.xy-box.xy))
                if best.quality>.54:
                    box = best
                    yaw = nearest_yaw(box.yaw+np.pi/2,self.yaw)+offset
        return box,yaw

    def lower(self, xy, z, yaw, grip):
        self.move(xy,z+.045,yaw,grip,True)
        if np.linalg.norm(self.tcp[:2]-xy)>.025:
            return False
        previous = self.tcp[2]
        stalls = 0
        for _ in range(32):
            target_z = max(self.tcp[2]-.013,z)
            self.ctx.act(np.r_[xy,target_z,np.pi,0.,yaw,grip])
            stalls = stalls+1 if previous-self.tcp[2]<.0007 else 0
            previous = self.tcp[2]
            if stalls>=4 or self.tcp[2]<z+.002:
                break
        return self.tcp[2]<z+.019

    def grasp(self, box, item, retry):
        box,yaw = self.center_box(box,item,retry)
        p = self.support_points
        local = p[np.linalg.norm(p[:,:2]-box.xy,axis=1)<.032,2]-self.table
        local = local[(local>.006)&(local<.09)]
        h = float(np.median(local)) if len(local)>4 else vis.SIZES[item,2]
        # Thin cartons need the pads down to the support. The stall guard
        # stops descent when the tips first touch. Allow a higher side grasp
        # if the multi-view surface points show a tipped carton.
        floor = self.table+max(-.003,h*.43-.005-.003*(retry%2))
        self.ctx.log('pick',item=item,xy=box.xy.tolist(),height=float(h),yaw=float(yaw))
        if not self.lower(box.xy,floor,yaw,1):
            return False,box
        self.ctx.hold(14,-1)
        if self.gap<.006:
            return False,box
        lifted = self.lift(self.table+.245,-1)
        self.ctx.hold(3,-1)
        seen = vis.visible_near(self.front,self.tcp[:3],item) or vis.visible_near(self.wrist,self.tcp[:3],item)
        self.ctx.log('lift',seen=bool(seen),gap=float(self.gap))
        return lifted and seen and self.gap>.007,box

    def deliver_box(self, item):
        xy,angle = slot(self.basket,item,self.first)
        yaw = nearest_yaw(angle,self.yaw)
        clearance = self.table+.245
        self.move(xy,clearance,yaw,-1)
        self.ctx.hold(2,-1)
        if self.gap<.007:
            return False
        # Lower the carton base just inside the rim. This gives the opening
        # jaws room above the inward-sloping walls during withdrawal.
        z = self.basket.z-.002
        aligned = self.lower(xy,z,yaw,-1)
        if not aligned or np.linalg.norm(self.tcp[:2]-xy)>.021:
            self.lift(clearance,-1)
            xy = .5*(xy+self.basket.xy)
            self.move(xy,clearance,yaw,-1)
            self.lower(xy,z+.02,yaw,-1)
        self.ctx.log('place',xy=xy.tolist(),gap=float(self.gap))
        if np.linalg.norm(self.tcp[:2]-xy)>.025:
            self.lift(clearance,-1)
            return False
        self.free()
        self.move(self.basket.xy,self.table+.29,self.yaw)
        self.viewpoint(self.basket.xy,self.table+.29)
        self.refine_basket()
        seen = self.seated(xy,item)
        if not seen:
            self.viewpoint(self.basket.xy+.04*vis.axes(self.basket.yaw)[1],self.table+.315)
            seen = self.seated(xy,item)
        self.ctx.log('released',visible=bool(seen),gap=float(self.gap))
        return self.gap>.05 and seen

    def seated(self, xy, item):
        height = vis.SIZES[item,2]+.012
        boxes = vis.regions(self.wrist,self.table,height=height)
        def distinct(p):
            return not item or self.first is None or np.linalg.norm(p-self.first)>.035
        packed = [b for b in boxes if vis.inside(b.xy,self.basket) and distinct(b.xy)
                  and (2*item-1)*b.popcorn>0 and np.linalg.norm(b.xy-xy)<.045]
        nearest = min(packed,key=lambda b:np.linalg.norm(b.xy-xy),default=None)
        # A merged silhouette may obscure a label. Check the target-specific
        # patch strictly in the new slot, separate from the earlier occupant.
        seen = nearest is not None or (distinct(xy) and vis.visible_near(
            self.wrist,np.r_[xy,self.table+height],item,.022))
        if seen and not item:
            self.first = nearest.xy if nearest is not None else xy
        return seen

    def run(self):
        self.survey(True)
        if len(self.baskets)<2 or len(self.boxes)<2:
            self.survey()
        for item in (0,1):
            previous = None
            for retry in range(4):
                if self.step>2180:
                    return
                if retry or self.basket is None or not self.boxes:
                    self.survey(focus=None if previous is None else previous.xy)
                box = vis.choose_box(self.boxes,item,self.basket,previous)
                if box is None or self.basket is None:
                    continue
                acquired,previous = self.grasp(box,item,retry)
                if acquired and self.deliver_box(item):
                    self.boxes = [b for b in self.boxes if np.linalg.norm(b.xy-box.xy)>.043]
                    break
                self.free()
            else:
                return
        self.ctx.hold(12,1)


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    with ctx.control_deadline(2450):
        Transfer(ctx).run()
    return {'summary':ctx.summary()}
