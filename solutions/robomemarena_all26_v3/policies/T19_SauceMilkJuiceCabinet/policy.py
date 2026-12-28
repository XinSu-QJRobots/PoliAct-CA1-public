"""Ordered food transfer. All geometry and memory are local to run_episode."""
from dataclasses import replace
import numpy as np
from poliact.runtime import EpisodeContext
from .scene import aim, basis, proposals, estimate, EdgeImage, unit
from .vision import ORDER, Look, candidates, cabinet_order, visible
from .motion import Arm, grasp_yaws, landing

ACTION_SPACE = 'ee_pose'


class Transfer:
    def __init__(self,ctx):
        self.ctx = ctx
        self.arm = Arm(ctx)
        self.start = self.arm.xyz
        self.frame = basis(self.cam('front'))
        self.placed = []
        self.history = []
        self.hints = {}
        self.memory = {}
        self.looks = []

    def remember(self,item):
        # Keep complete visual hypotheses while earlier containers move. A
        # weak glimpse from another view should not erase a good oblique fit.
        poses = self.memory.setdefault(item.name,[])
        for i,old in enumerate(poses):
            if old.support is item.support and old.side==item.side and np.linalg.norm(old.xy-item.xy)<.04:
                if item.score>=old.score:
                    poses[i] = item
                break
        else:
            poses.append(item)
        poses.sort(key=lambda p:-p.score)
        del poses[4:]

    def recalled(self,name):
        return next((p for p in self.memory.get(name,[]) if all(
            old.support is not p.support or np.linalg.norm(p.xy-old.xy)>.039
            for old in self.placed)),None)

    def cam(self,key):
        return self.ctx.current.cameras[key]

    def log(self,event,*values):
        def compact(x):
            if isinstance(x,str):
                return x
            return np.round(x,4).tolist()
        self.history.append([self.arm.step,event,*map(compact,values)])

    def view(self,center,height):
        # Compensate the hand camera's offset from the tool at the survey plane.
        wrist = self.cam('wrist')
        h,w = wrist.rgb.shape[:2]
        p = aim(wrist,[w/2,h/2],height)
        offset = np.zeros(2) if p is None else p[:2]-self.arm.xyz[:2]
        offset *= min(1.,.13/max(1e-6,np.linalg.norm(offset)))
        target = center-offset
        self.arm.move([*target,self.clear],1,self.arm.home)
        self.arm.steady(2,1)
        self.looks.append(Look(self.cam('wrist')))

    def survey(self):
        initial = self.cam('front')
        boxes = proposals(initial)
        z = self.start[2]
        self.clear = z+.235
        self.arm.rise(self.clear)
        overhead = self.cam('wrist')
        # Expose the work surface even if reset has the wrist over the food.
        self.arm.move([*(self.start[:2]-.135*self.frame[:,0]),self.clear],1)
        self.arm.steady(2,1)
        front = self.cam('front')
        shifted = proposals(front)
        if len(shifted)>=len(boxes):
            boxes = shifted
        else:
            front = initial
        self.log('front',boxes,self.arm.xyz)
        self.looks = [Look(front,True),Look(overhead),Look(self.cam('wrist'))]
        if len(boxes)<2:
            for sign in (1,-1):
                self.view(self.start[:2]+sign*.21*self.frame[:,0],z)
                other = self.cam('front')
                if len(proposals(other))>len(boxes):
                    front,boxes = other,proposals(other)
        if len(boxes)<2:
            from poliact.perception.rgb_geometry import project_points
            from .scene import wood, regions
            import cv2
            # Recover an occluded proposal by transferring a wrist wood region
            # to the front frame. Its elevation is subsequently fitted jointly.
            for look in self.looks:
                if look.front:
                    continue
                for contour in sorted(regions(wood(look.cam.rgb),look.cam.rgb.shape[0]*look.cam.rgb.shape[1]*.026,7),key=cv2.contourArea,reverse=True):
                    (x,y),(a,b),_ = cv2.minAreaRect(contour)
                    if min(a,b)<.4*max(a,b) or max(a,b)>.92*max(look.cam.rgb.shape[:2]):
                        continue
                    q = aim(look.cam,(x,y),z)
                    if q is None:
                        continue
                    pix,depth = project_points(front,q[None])
                    width = front.intrinsics[0,0]*.23/max(.1,depth[0])
                    if all(abs(pix[0,0]-other[0])>.78*width for other in boxes):
                        boxes.append(np.r_[pix[0],width,width])
                    if len(boxes)==2:
                        break
                if len(boxes)==2:
                    break
        if len(boxes)<2:
            return False
        for box in boxes:
            p = aim(front,box,z-.025)
            if p is not None:
                # Baselines on both sides of the proposed lid, so that the
                # gripper, specular highlights and neighboring food move aside.
                d = p[:2]-self.start[:2]
                center = self.start[:2]+d*min(1.,.40/max(1e-6,np.linalg.norm(d)))
                for sign in (-1,1):
                    self.view(center+sign*self.frame@np.array([.062,.056]),z)
        edge = EdgeImage(front)
        wrist = [EdgeImage(l.cam) for l in self.looks if not l.front]
        from .scene import lid_fit
        tops = [lid_fit(edge,wrist,b) for b in boxes]
        if not any(tops):
            tops = [estimate(edge,wrist,b,z) for b in boxes]
        elif not all(tops):
            # The matching cabinets share a support plane. When a box is
            # truncated, transfer the measured height to its front ray.
            ref = next(t for t in tops if t is not None)
            for i,t in enumerate(tops):
                if t is None:
                    xy = aim(front,boxes[i],ref.z)[:2]
                    tops[i] = replace(ref,xy=xy,quality=0.)
        # The matched lids are coplanar. Food extending above the rear edge
        # biases the front silhouette upward. Prefer the lid whose measured
        # aspect ratio agrees with the uncropped panel and whose front is clear.
        weights = None
        if abs(tops[0].z-tops[1].z) < .028:
            weights = [max(.1,t.quality)/(1+((t.size[1]-.254)/.003)**2+((t.height-.207)/.006)**2) for t in tops]
            level = np.average([t.z for t in tops],weights=weights)
            tops = [replace(t,z=level) for t in tops]
        # The visible drawer face ends above the recessed toe of the cabinet.
        # Use top scale to include that recess in the support height, and use
        # the observed front height for a consistency check.
        self.table = np.average([t.z-np.clip(t.height+.046,.246,.261) for t in tops],weights=weights)
        self.looks.append(Look(self.cam('front'),True))
        items = []
        for name in ORDER:
            modes = candidates(name,self.looks,tops,self.table,[p.xy for p in items])
            if modes:
                items.append(modes[0])
                self.hints[name] = modes[0].xy
        if not items:
            for top in tops:
                self.view(top.xy,top.z)
                self.looks.append(Look(self.cam('front'),True))
            for name in ORDER:
                modes = candidates(name,self.looks,tops,self.table,[p.xy for p in items])
                if modes:
                    items.append(modes[0])
                    self.hints[name] = modes[0].xy
        for item in items:
            self.remember(item)
        # A proximity-only assignment is provisional. Search both lids even
        # when the initial sweep could not resolve any food labels.
        self.src,self.dst = self.tops = cabinet_order(tops,items)
        for top in self.tops:
            self.log('cabinet',top.xy,top.z,top.size,top.height,top.quality)
        self.clear = max(t.z for t in self.tops)+.220
        return True

    def locate(self,name,retry=False):
        prior = self.recalled(name)
        hint = self.hints.get(name) if prior is None else prior.xy
        def search():
            # Occupancy is evidence about cabinet identity. Never censor the
            # other lid on the basis of a provisional source assignment.
            opts = candidates(name,self.looks,self.tops,self.table,[p.xy for p in self.placed],hint)
            if self.placed and not self.carried:
                # Do not let the sauce label dominate a fresh carton search.
                opts = [p for p in opts if p.support is not self.dst] or opts
            return opts
        if retry or not self.looks:
            self.looks = [Look(self.cam('front'),True)]
            self.arm.rise(self.clear)
            self.arm.move(self.arm.xyz,1,self.arm.home)
            for sign in (1,-1):
                self.view(self.src.xy+sign*self.frame@np.array([.064,.044]),self.src.z)
        modes = search()
        if not modes or modes[0].score<1.26 or modes[0].support is None:
            # Sweep both the gap and the tabletop around the initially loaded cabinet.
            toward = unit(self.dst.xy-self.src.xy)
            centers = [self.src.xy+.21*toward, self.src.xy-.18*self.frame[:,1],
                       self.src.xy-.16*toward, self.src.xy+.16*self.frame[:,1]]
            if modes:
                centers.insert(0,modes[0].xy)
            if hint is not None:
                centers.insert(0,hint)
            if not self.placed or self.carried:
                centers.insert(1,self.dst.xy)
            for q in centers:
                reserve = 345 if prior is not None or modes else 215
                if self.arm.step+reserve>self.arm.limit:
                    break
                self.view(q,self.table+.08)
                modes = search()
                if modes and modes[0].score>1.8:
                    break
        if not modes and prior is None:
            return None,[]
        # An occluded pose remains actionable until a lift invalidates it.
        # Favor fresh detections when comparable. Permit guarded attempts on
        # the remembered support even if the print stays out of sight.
        def best(options):
            if prior is not None and (not options or options[0].score<.25*prior.score):
                return prior
            return options[0] if options else None
        chosen = best(modes)
        self.view(chosen.xy+.035*self.frame[:,0],chosen.floor+chosen.height)
        chosen = best(search()) or chosen
        self.remember(chosen)
        self.hints[name] = chosen.xy
        neighbors = []
        for other in ORDER[ORDER.index(name)+1:]:
            options = candidates(other,self.looks,self.tops,self.table,[chosen.xy]+[p.xy for p in self.placed])
            if options:
                self.remember(options[0])
                self.hints[other] = options[0].xy
            neighbor = options[0] if options else self.recalled(other)
            if neighbor is not None and np.linalg.norm(neighbor.xy-chosen.xy)>.035:
                neighbors.append(neighbor)
        if not self.placed and not self.carried:
            # Direct evidence of the first item's support takes precedence
            # over the proximity of fallen cartons. Lock roles upon pickup.
            if chosen.support is not None:
                source = chosen.support
            else:
                source = cabinet_order(self.tops,[chosen]+neighbors)[0]
            if source is self.dst:
                self.src,self.dst = self.tops = [self.dst,self.src]
                self.log('reassign',self.src.xy,self.dst.xy)
        self.log(name,chosen.xy,chosen.floor,int(chosen.side),chosen.score)
        return chosen,neighbors

    def verify(self,item,goal):
        top = self.dst
        obs = [Look(self.cam('front'),True),Look(self.cam('wrist'))]
        def check():
            opts = candidates(item.name,obs,[top],self.table,[p.xy for p in self.placed],goal)
            return next((p for p in opts if p.support is top and p.score>.32 and top.margin(p.xy)>.012 and np.linalg.norm(p.xy-goal)<.049),None)
        found = check()
        if found is None:
            self.view(goal+.085*top.axes[:,0],top.z)
            obs.extend([self.looks[-1],Look(self.cam('front'),True)])
            found = check()
        if found is not None:
            self.placed.append(found)
            self.log('seated',found.xy)
            return True
        return False

    def handle(self,index,name):
        arm = self.arm
        tried = []
        self.carried = False
        for retry in range(4):
            if arm.step+165>arm.limit:
                return False
            item,neighbors = self.locate(name,retry)
            if item is None:
                self.looks = []
                continue
            if retry and self.carried and item.support is self.dst and self.dst.margin(item.xy)>item.radius and self.verify(item,item.xy):
                return True
            # Reserve the descent and withdrawal as well as the loaded carry.
            carry = np.linalg.norm(item.xy-self.dst.xy)
            travel = max(0.,self.clear-item.grasp)+max(0.,self.clear-self.dst.z-item.grasp+item.floor)
            if arm.step+int(63+carry/.009+travel/.006)>arm.limit:
                return False
            yaws = grasp_yaws(item,neighbors,self.tops,arm.home)
            yaw = next((y for y in yaws if all(abs(np.sin(y-a))>.22 for a in tried)),yaws[0])
            tried.append(yaw)
            goal = landing(self.dst,item,self.placed,index)
            min_z = max([self.src.z,self.dst.z]+[n.floor+n.height for n in neighbors+self.placed])
            min_z += item.grasp-item.floor+.016
            clearance = max(self.clear,min_z+.03)
            acquired = arm.grasp(item,clearance,yaw,self.tops)
            if acquired:
                self.carried = True
                self.memory.pop(name,None)
                self.log('lift',arm.xyz,arm.opening,yaw,goal)
                if arm.transfer(item,goal,self.dst,clearance,min_z):
                    if self.verify(item,goal):
                        return True
                    self.hints[name] = goal
                else:
                    self.hints[name] = arm.xyz[:2]
            self.log('recover',arm.xyz,arm.opening,yaw)
            if not arm.recover(item,goal,self.dst,min_z,acquired):
                self.log('stalled',arm.xyz,arm.opening)
                return False
            if not acquired:
                # A failed approach can displace a target. Retain a weaker
                # hypothesis while allowing fresh geometry to replace it.
                self.memory[name] = [replace(p,score=p.score*.40) if np.linalg.norm(p.xy-item.xy)<.04 else p
                                     for p in self.memory.get(name,[])]
                self.memory[name].sort(key=lambda p:-p.score)
            arm.rise(self.clear)
            self.looks = []
        return False

    def run(self):
        if self.survey():
            for i,name in enumerate(ORDER):
                if not self.handle(i,name):
                    break
                self.looks = []


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    task = Transfer(ctx)
    task.run()
    import json
    return {'summary':ctx.summary(),'events':json.dumps(task.history,separators=(',',':')),'placed':[p.name for p in task.placed]}
