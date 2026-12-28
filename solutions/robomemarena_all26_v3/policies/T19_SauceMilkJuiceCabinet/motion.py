"""Clearance, grasp and packing primitives for a parallel jaw hand."""
import numpy as np
from .vision import ORDER, visible
from .scene import rotation


def nearest_yaw(yaw,home):
    return home+(yaw-home+np.pi/2)%np.pi-np.pi/2


def grasp_yaws(item,neighbors,tops,home):
    # TCP x follows the line between fingertips in the calibrated hand view.
    # Score the complete approach of both fingers,
    # including gaps to standing neighbors and vertical cabinet walls.
    angle = np.arctan2(item.axis[1],item.axis[0])
    base = angle+np.pi/2 if item.side else home
    choices = []
    if item.name!='sauce' and not item.side:
        # Recover the square-carton frame from the wrist contour. For a
        # partially hidden roof use the measured support frame as a prior.
        if item.support is not None:
            side = item.support.axes[:,0]
            angle = np.arctan2(side[1],side[0])
        base = angle
    for a in np.arange(-6,6)*np.pi/12:
        # The distal joint starts positive and winds up farther on a positive
        # lateral reach. Use the equivalent half-turn with more joint reserve.
        yaw = nearest_yaw(base+a,home+.58)
        if item.side and abs(a)>.48:
            continue
        frame = rotation(yaw)
        error = abs(np.sin(2*(yaw-angle)))
        # Cartons can twist violently under corner loading. Favor a full
        # face pinch even if this costs a longer wrist rotation.
        cost = .09*abs(yaw-home) + (2.4*abs(a) if item.side else 2.2*error if item.name!='sauce' else 0.)
        for sign in (-1,1):
            if item.support is None:
                # The palm projects farther along the finger span than the
                # fingertips. Keep it parallel to nearby cabinet walls.
                palm = item.xy + frame[:,0]*sign*.086
                cost += sum(max(0.,t.margin(palm)+.018)*45 for t in tops)
            jaw = item.xy + frame[:,0]*sign*.044
            for n in neighbors:
                if n.floor+n.height<item.grasp-.023 or np.linalg.norm(n.xy-item.xy)<.035:
                    continue
                d = np.linalg.norm(jaw-n.xy)-n.radius
                cost += max(0,.028-d)*120
            for top in tops:
                if top.z>item.grasp-.025:
                    cost += max(0.,top.margin(jaw)+.016)*170
        choices.append((cost,yaw))
    return [yaw for cost,yaw in sorted(choices)]


def landing(top,item,occupied,index):
    """Pack the actual footprints, leaving room for the remaining items."""
    half = item.half_size(top.axes)
    room = np.maximum(.002,top.size/2-half-.009)
    empty = len(ORDER)-index-1
    options = []
    for x in np.linspace(-room[0],room[0],13):
        for y in np.linspace(-room[1],room[1],13):
            p = np.array([x,y])
            margin = np.min(top.size/2-abs(p)-half)
            gaps = [np.max(abs(top.local(n.xy)-p)-n.half_size(top.axes)-half) for n in occupied]
            value = min(.027,margin)+min([.026]+gaps)*1.55
            if empty:
                value += .009*np.linalg.norm(p/room)+.004*y/room[1]
            else:
                value -= .004*np.linalg.norm(p/room)
            options.append((value,top.xy+top.axes@p))
    return max(options,key=lambda p:p[0])[1]


class Arm:
    def __init__(self,ctx):
        self.ctx = ctx
        self.home = self.yaw = float(ctx.current.tcp[5])
        self.limit = min(ctx.current.max_steps or 2500,2500)-5
        self.tilt = 0.
        self.closed_on_item = False

    @property
    def step(self):
        return self.ctx.current.ref.step

    @property
    def xyz(self):
        return np.array(self.ctx.current.tcp[:3])

    @property
    def opening(self):
        return float(np.sum(abs(np.asarray(self.ctx.current.fingers_m))))

    def steady(self,ticks,grip):
        goal = self.xyz
        for _ in range(ticks):
            if self.step>=self.limit:
                break
            self.ctx.act([*goal,np.pi+self.tilt,0.,self.yaw,grip])

    def move(self,goal,grip=1,yaw=None,fine=False,guard=False,watch=False):
        if yaw is not None:
            self.yaw = yaw
        goal = np.array(goal)
        speed,tol = (.012,.0035) if fine else ((.030,.008) if grip<0 else (.043,.013))
        record = []
        for _ in range(92):
            if self.step>=self.limit:
                return False
            delta = goal-self.xyz
            gap = np.linalg.norm(delta)
            angle = np.array(self.ctx.current.tcp[3:])-np.array([np.pi+self.tilt,0.,self.yaw])
            rot = np.linalg.norm(np.arctan2(np.sin(angle),np.cos(angle)))
            if watch and self.opening<.009:
                return False
            if gap < tol and rot < (.048 if fine else .11):
                return True
            record.append(gap+.08*rot)
            window = 5 if guard else 11
            if len(record)>window and record[-window]-record[-1]<.0013:
                break
            aim = self.xyz+delta*min(1.,speed/max(gap,1e-8))
            self.ctx.act([*aim,np.pi+self.tilt,0.,self.yaw,grip])
        return np.linalg.norm(self.xyz-goal) < 1.7*tol

    def rise(self,z,grip=1):
        self.move([*self.xyz[:2],max(z,self.xyz[2])],grip,watch=grip<0)

    def recover(self,item,goal,top,min_clearance,verified):
        # Never open a loaded hand in free space. If a transit stalls, retry
        # the approach to a known support, keeping vertical clearance first.
        if self.closed_on_item and self.opening>=.009:
            source = (item.xy,item.grasp)
            target = (goal,top.z+item.grasp-item.floor)
            options = [source,target] if verified and top is not item.support else [source]
            for xy,z in sorted(options,key=lambda pair:np.linalg.norm(self.xyz[:2]-pair[0])):
                if np.linalg.norm(self.xyz[:2]-xy)>.019:
                    self.rise(min_clearance+.022,-1)
                    if self.xyz[2]<min_clearance:
                        continue
                    self.move([*xy,min_clearance+.012],-1,watch=True)
                if np.linalg.norm(self.xyz[:2]-xy)<.019:
                    self.move([*xy,z+.005],-1,fine=True,guard=True,watch=True)
                    if self.xyz[2]<=z+.023 and np.linalg.norm(self.xyz[:2]-xy)<.019:
                        break
            else:
                if self.opening>=.009:
                    return False
        return self.release()

    def release(self):
        self.steady(12,1)
        self.closed_on_item = False
        if self.tilt:
            self.rise(self.xyz[2]+.085)
            self.tilt = 0.
        if self.opening<.066:
            self.move(self.xyz+[0,0,.008],1,fine=True)
            self.steady(7,1)
        return self.opening>.058

    def sight(self,item):
        center = self.xyz+[0,0,item.floor+.5*item.height-item.grasp]
        side_print = item.side and .040<self.opening<.061
        return any(visible(cam,item.name,center,.067,side_print and key=='wrist')
                   for key,cam in self.ctx.current.cameras.items())

    def grasp(self,item,clearance,yaw,tops):
        self.rise(clearance)
        self.move([*item.xy,clearance],1,yaw)
        approach = item.floor+item.height+.045
        if item.support is None:
            # Lean the palm away from a wall about the closing axis. This
            # keeps the fingertips level and clear of the container's sides.
            wall = max(tops,key=lambda t:t.margin(item.xy))
            d = wall.local(item.xy)
            outward = wall.axes@(d-np.clip(d,-wall.size/2,wall.size/2))
            gap = np.linalg.norm(outward)
            normal = rotation(yaw)[:,1]
            if .035<gap<.098:
                self.tilt = -.21*(outward@normal)/gap
        self.move([*item.xy,approach])
        # Near the base and at the far edge, elbow flexion and extension
        # respectively constrain reach. Change inclination before contact.
        if item.support is None:
            elbow = self.ctx.current.joints[3]
            along = np.sin(yaw-self.home+np.pi/2)
            if elbow<-3.0 and abs(along)>.75:
                self.tilt = .47*np.sign(along)
            elif elbow>-.19 and abs(along)>.55 and gap>.083:
                self.tilt = -.44*np.sign(along)
            self.move([*item.xy,approach-.007],1,fine=True,guard=True)
        self.move([*item.xy,item.grasp],1,fine=True,guard=True)
        if np.linalg.norm(self.xyz[:2]-item.xy)>.019 or self.xyz[2]>item.grasp+.028:
            return False
        self.steady(14,-1)
        if self.opening<.01:
            return False
        self.closed_on_item = True
        self.move([*item.xy,item.grasp+.055],-1,fine=True,watch=True)
        self.rise(clearance,-1)
        self.steady(2,-1)
        if self.opening<=.01 or self.xyz[2]<=item.grasp+.042:
            return False
        if not self.sight(item):
            self.steady(3,-1)
            if not self.sight(item):
                # Return a possible grasp to its support before opening.
                self.move([*item.xy,item.grasp+.006],-1,fine=True,guard=True,watch=True)
                return False
        return True

    def carton_patch(self,item):
        # Measure print near the fingertips in the moving wrist view. A
        # released roof shrinks during withdrawal. An attached one does not.
        import cv2
        from .vision import colors
        from .scene import aim, regions
        wrist = self.ctx.current.cameras['wrist']
        mask = colors(wrist)[int(item.name=='juice')]
        patches = []
        for contour in regions(mask,mask.size*.0007,6):
            x,y,w,h = cv2.boundingRect(contour)
            p = aim(wrist,(x+w/2,y+h/2),self.xyz[2]+.016)
            if p is not None and np.linalg.norm(p[:2]-self.xyz[:2])<.050:
                patches.append((w/mask.shape[1],(p[:2]-self.xyz[:2])@rotation(self.yaw)[:,0]))
        return max(patches,default=(0.,0.))

    def transfer(self,item,goal,top,clearance,min_clearance):
        if self.xyz[2]<min_clearance:
            self.rise(clearance,-1)
            if self.xyz[2]<min_clearance:
                self.move([*item.xy,item.grasp+.004],-1,fine=True,guard=True)
                return False
        z = min(clearance,self.xyz[2])
        if self.tilt:
            self.move([*(item.xy*.55+goal*.45),z],-1,watch=True)
            self.tilt = 0.
        self.move([*goal,z],-1,watch=True)
        if self.opening<.01:
            return False
        if np.linalg.norm(self.xyz[:2]-goal)>.022:
            # Recover reach by spending only spare vertical clearance.
            self.move([*goal,min_clearance+.009],-1,watch=True)
            if self.opening<.01:
                return False
            if np.linalg.norm(self.xyz[:2]-goal)>.022:
                self.move([*item.xy,min_clearance+.009],-1,watch=True)
                if np.linalg.norm(self.xyz[:2]-item.xy)<.022:
                    self.move([*item.xy,item.grasp+.003],-1,fine=True,guard=True,watch=True)
                return False
        floor = top.z+item.grasp-item.floor
        self.move([*goal,floor+.042],-1,watch=True)
        self.move([*goal,floor-.002],-1,fine=True,guard=True,watch=True)
        if self.opening<.01:
            return False
        self.steady(3,-1)
        if self.xyz[2]>floor+.023 or np.linalg.norm(self.xyz[:2]-goal)>.022:
            return False
        opened = self.release()
        roof = item.name!='sauce' and not item.side
        initial = self.carton_patch(item)[0] if roof else 0.
        self.move([*self.xyz[:2],floor+.068],1,fine=True)
        if initial>.18:
            width,offset = self.carton_patch(item)
            if width>.84*initial and self.xyz[2]>floor+.046:
                # An open finger can still snag a gable. Put the load down,
                # then center the jaws on the observed roof before retreat.
                self.move([*goal,floor+.003],1,fine=True,guard=True)
                shift = rotation(self.yaw)[:,0]*np.clip(offset,-.012,.012)
                self.move([*(goal+shift),floor+.006],1,fine=True,guard=True)
                opened = self.release()
                self.move([*self.xyz[:2],floor+.068],1,fine=True)
        self.rise(clearance)
        self.steady(2,1)
        return opened
