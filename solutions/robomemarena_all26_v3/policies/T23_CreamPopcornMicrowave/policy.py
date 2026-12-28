"""Open a hinged microwave and pack the two cartons in order."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import EpisodeEnded, NeedObservation
from vision import UP, roofs, print_height, best_box, standing_box, visible_at, unit
from motion import Arm, Reserve, down, frame

ACTION_SPACE = 'ee_pose'


def survey(arm):
    front = arm.obs.cameras['front']
    lateral = unit(front.camera_to_world[:3,0]*[1,1,0])
    forward = np.cross(UP,lateral)
    center = arm.pos.copy()
    wrist = [arm.obs.cameras['wrist']]
    fronts = [front]
    for side in (1,-1):
        arm.go(center+UP*.075+.13*side*lateral,arm.vertical)
        arm.pause(2,1)
        wrist.append(arm.obs.cameras['wrist'])
        fronts.append(arm.obs.cameras['front'])
    label_z = print_height(wrist)
    candidates = [item for camera in fronts for item in roofs(camera,label_z)]
    if not candidates or label_z is None or max(s for s,_ in candidates)<.65:
        for side in (-1,1):
            arm.go(center+UP*.06+.21*side*lateral-.09*forward,arm.vertical)
            arm.pause(2,1)
            wrist.append(arm.obs.cameras['wrist'])
            fronts.append(arm.obs.cameras['front'])
        label_z = print_height(wrist)
        candidates = [item for camera in fronts for item in roofs(camera,label_z)]
    if not candidates or max(score for score,_ in candidates)<.65:
        # The arm can uncover the fixed camera but cannot change its crop.
        # Evaluate every wrist view too, retaining the view of the winning seam.
        candidates.extend(item for camera in wrist for item in roofs(camera,label_z))
    if not candidates:
        return None, {}
    oven = max(candidates,key=lambda t:t[0])[1]
    hints = {name:best_box(wrist+fronts,name,oven) for name in ('cream','popcorn')}
    return oven,hints


class Kitchen:
    def __init__(self,arm,oven,hints):
        self.arm = arm
        self.oven = oven
        self.hints = hints
        self.clear = oven.base[2]+oven.height+.067
        self.seated = {}
        self.spines = {}
        self.events = []

    def mark(self,event,*data):
        values = ' '.join(f'{x:.3f}' for x in data)
        self.events.append(f'{self.arm.obs.ref.step} {event} {values}'.strip())

    def door_view(self):
        a,o = self.arm,self.oven
        if not a.rise(self.clear) and a.pos[2]<self.clear-.026:
            a.go(a.pos+.054*UP,a.vertical)
        if a.pos[2]>self.clear-.026:
            a.go(o.point(0,-1.15*o.width,self.clear-o.base[2]),a.vertical)
        a.pause(3,1)
        angle = o.angle(a.obs.cameras['front'])
        self.mark('door angle',angle)
        return angle

    def open_door(self):
        a,o = self.arm,self.oven
        target = o.handle(o.survey_camera or a.obs.cameras['front'])
        self.mark('handle',*target)
        angle = 0.
        pinches = pushes = 0
        # A successful last pinch still leaves a full push budget.
        while a.remaining>180:
            if angle>.37:
                if pushes>=2:
                    break
                pushes += 1
                # Enter the gap from above and push against the inside face.
                r = frame(-o.right,-UP)
                a.pause(10,-1)
                start = max(.10,angle-.29)
                for theta in np.linspace(start,1.83,20):
                    swing = Rotation.from_rotvec(-UP*theta)
                    pos = o.pivot+swing.apply(.64*o.width*o.right)+UP*.057
                    if theta==start:
                        if not a.over(pos,self.clear,r,-1):
                            break
                    elif theta<1.38:
                        a.go(pos,r,-1,False,9,.023)
                    else:
                        a.go(pos,r,-1,True,13,.012)
                # Let contact velocity decay to avoid rebounding from the stop.
                a.pause(14,-1)
                a.rise(self.clear,-1)
                a.pause(9,1)
            else:
                if pinches>=3:
                    break
                pinches += 1
                tilt = Rotation.from_rotvec(-UP*(.37 if pinches==2 else 0))
                grip = tilt*frame(-o.right,o.axis)
                start = target-.125*tilt.apply(o.axis)
                if not a.over(start,self.clear,grip):
                    angle = self.door_view()
                    continue
                handle = target+(.008 if pinches==1 else .004)*o.axis
                a.go(handle,grip,fine=True)
                a.pause(12,-1)
                self.mark('pinch',*a.pos,a.gap)
                radius = handle-o.pivot
                # Stop the pinch while the arm still has room to retract. Finish
                # from above to avoid the wrist joint limit at the hinge.
                for theta in np.linspace(.075,.70,10):
                    swing = Rotation.from_rotvec(-UP*theta)
                    pos = o.pivot+swing.apply(radius)
                    a.go(pos,swing*grip,-1,True,12,.021)
                    if np.linalg.norm(a.pos-pos)>.053 or a.gap<.004:
                        break
                a.pause(10,1)
                # Back clear of the bar, undo the yaw and extend away from the
                # arm base before pitching upright. This frees joints 5 and 6.
                a.go(a.pos-.060*swing.apply(o.axis),swing*grip,ticks=22)
                a.go(o.point(.27*o.width,-.86*o.width,.56*o.height),grip,speed=.026)
                a.go(o.point(.27*o.width,-.86*o.width,self.clear-o.base[2]),grip)
                a.go(o.point(.18*o.width,-1.02*o.width,self.clear-o.base[2]),a.vertical)
            angle = self.door_view()
            if angle>=1.72:
                return True
        return angle>1.48

    def locate(self,name,trial):
        a,o = self.arm,self.oven
        if not a.rise(self.clear) and a.pos[2]<self.clear-.026:
            return None
        hint = self.hints.get(name)
        front = a.obs.cameras['front']
        prior = None if hint is None or trial else hint.center
        b = best_box([front,a.obs.cameras['wrist']],name,o,prior)
        guess = b if b is not None else hint
        views = [front]
        if guess is None or trial:
            for lateral in (0.,.52,-.52):
                a.go(o.point(o.width*lateral,-1.38*o.width,self.clear-o.base[2]),a.vertical)
                a.pause(2,1)
                views += [a.obs.cameras['wrist'],a.obs.cameras['front']]
            flat = best_box(views,name,o)
            if flat is None:
                # Preserve spine detections across sweeps. Agreement adds
                # confidence, but a single plausible sighting is actionable.
                history = self.spines.setdefault(name,[])
                fresh = [standing_box(cam,name,o) for cam in views[::2]]
                fresh = [b for b in fresh if b is not None]
                history.extend(fresh)
                def support(candidate):
                    matches = sum(np.linalg.norm(candidate.center-b.center)<.016 for b in history)
                    return candidate.score+.2*matches
                if history:
                    return max(fresh or history,key=support)
            else:
                self.spines.pop(name,None)
            guess = flat or guess
        if guess is None:
            return None
        r = down(guess.long,a.rot)
        hover = guess.center+UP*(self.clear-guess.center[2])
        a.go(hover,r)
        a.pause(2,1)
        views = []
        for side in (0.,.065,-.065):
            if side:
                a.go(hover+side*o.right,r)
                a.pause(2,1)
            views.append(a.obs.cameras['wrist'])
            refined = best_box(views,name,o,guess.center)
            if refined is not None and np.linalg.norm(refined.center-guess.center)<.075:
                guess = refined
                break
        self.hints[name] = guess
        return guess

    def release(self):
        a = self.arm
        a.pause(10,1)
        if a.gap<.06:
            a.go(a.pos+.009*UP,g=1,fine=True,ticks=10)
            a.pause(7,1)

    def pick(self,name,b,trial):
        a = self.arm
        r = down(b.long,a.rot,(0.,.08,-.08)[trial])
        p = b.center+.003*UP
        self.mark(name+' grasp target',*p,*b.long)
        if not a.over(p+.067*UP,self.clear,r):
            return False
        a.go(p,r,fine=True)
        if np.linalg.norm(a.pos-p)>.021:
            return False
        a.pause(14,-1)
        self.mark('closed',*a.pos,a.gap)
        if a.gap<.008:
            return False
        a.go(p+.085*UP,r,-1,speed=.019)
        a.pause(2,-1)
        if a.gap<.008 or not visible_at(a.obs,name,a.pos,.054):
            a.go(p+.012*UP,r,-1,speed=.018)
            return False
        if not a.rise(self.clear,-1) and a.pos[2]<self.clear-.026:
            return False
        return a.gap>.008

    def return_carton(self,b,turn,pose):
        a = self.arm
        a.go(turn,pose,-1,speed=.022)
        if not a.rise(self.clear,-1):
            a.go(turn+.09*UP,pose,-1)
            a.rise(self.clear,-1)
        pickup = down(b.long,a.vertical)
        a.go(turn+UP*(self.clear-turn[2]),pickup,-1)
        if a.gap>.008 and a.pos[2]>self.clear-.026:
            for approach in (pickup,a.vertical):
                if a.over(b.center+.025*UP,self.clear,approach,-1):
                    a.go(b.center+.007*UP,approach,-1,True)
                    return
                if not a.rise(self.clear,-1):
                    break

    def insert(self,name,b):
        a,o = self.arm,self.oven
        across = -.233*o.width
        if name=='popcorn':
            # Leave room for the open left jaw alongside the seated cream.
            cream = (self.seated['cream']-o.base)@o.right
            across = np.clip(cream+.071,-.003*o.width,.035*o.width)
        h = o.height*.49
        entry = o.point(across,-.123,h)
        seat = o.point(across,.068,h)
        pose = frame(-o.right,o.axis)
        # Rotate in free space on the latch side. The swept volume of the
        # wrist is much larger than the insertion corridor near the hinge.
        turn = o.point(.18*o.width,-.56*o.width,h)
        a.go(turn+UP*(self.clear-turn[2]),g=-1,speed=.032)
        if a.gap < .008:
            return False
        a.go(turn+.057*UP,pose,-1,speed=.024)
        for attempt in range(2):
            a.go(turn,pose,-1,speed=.023)
            if a.gap < .008:
                return False
            a.go(entry,pose,-1,speed=.024)
            a.go(entry,pose,-1,True,ticks=24)
            if np.linalg.norm(a.pos-entry)<.026:
                break
            a.go(a.pos-.058*o.axis,pose,-1,speed=.021)
        self.mark('entry',*a.pos,a.gap)
        if a.gap < .008:
            return False
        if np.linalg.norm(a.pos-entry)>.035:
            self.return_carton(b,turn,pose)
            return False
        a.go(seat,pose,-1,True,80,.016)
        inside = (a.pos-o.base)@o.axis
        held = a.gap>.008
        if inside<.022 and held:
            a.go(a.pos-.03*o.axis,pose,-1)
            a.go(seat+.012*UP,pose,-1,True,42)
        placed = a.pos.copy()
        if (placed-o.base)@o.axis<=.022 and a.gap>.008:
            a.go(entry,pose,-1,speed=.02)
            self.return_carton(b,turn,pose)
            return False
        self.mark('release',*placed,a.gap)
        self.release()
        # Jaws straddle the narrow sides. Retract along the measured normal.
        a.go(placed+.008*UP,pose,1,True,12)
        a.go(entry+.008*UP,pose,1,False,65,.022)
        a.pause(3,1)
        seen = visible_at(a.obs,name,placed-.014*UP,.042)
        if not seen:
            # Check again with the palm clear of the line of sight.
            a.go(entry-.035*o.axis+.026*UP,pose,1)
            a.pause(3,1)
            seen = visible_at(a.obs,name,placed-.014*UP,.052)
        a.go(turn+.015*UP,pose,1,speed=.027)
        a.rise(self.clear)
        a.pause(3,1)
        front = a.obs.cameras['front']
        fresh = best_box([front],name,o,entry) or standing_box(front,name,o)
        outside = fresh is not None and np.linalg.norm(fresh.center-entry)<.19
        if (placed-o.base)@o.axis>.022 and a.gap>.055 and not outside and (seen or held):
            self.seated[name] = placed
            self.mark(name+(' visible inside' if seen else ' released inside, occluded'))
            return True
        return False

    def pack(self,name):
        a = self.arm
        for trial in range(3):
            if a.remaining<160:
                break
            b = self.locate(name,trial)
            if b is None:
                self.mark(name+' search')
                continue
            if self.pick(name,b,trial):
                self.mark(name+' lifted')
                if self.insert(name,b):
                    return True
                self.mark(name+' retry transfer')
            else:
                self.mark(name+' retry grasp')
            self.release()
            a.rise(self.clear)
        return False


def run_episode(sim,reset_packet):
    ctx = EpisodeContext.from_sandbox(sim,reset_packet)
    arm = Arm(ctx)
    log = []
    try:
        oven,hints = survey(arm)
        if oven is not None:
            task = Kitchen(arm,oven,hints)
            log = task.events
            task.mark('door base',*oven.base,*oven.axis,oven.width,oven.label_z)
            if task.open_door() and task.pack('cream'):
                task.pack('popcorn')
        else:
            log.append([int(arm.obs.ref.step),'no roof outline'])
    except (Reserve,EpisodeEnded,NeedObservation):
        pass
    return {'summary':ctx.summary(),'events':log}
