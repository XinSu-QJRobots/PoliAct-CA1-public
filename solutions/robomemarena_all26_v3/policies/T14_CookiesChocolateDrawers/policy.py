"""Ordered transfers with a shared visual drawer model and episode-local memory."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from . import vision as v

ACTION_SPACE='ee_pose'
Z=v.Z


def down(along,extra=0.):
    # Local X is the jaw axis. Use symmetry near the reset wrist yaw.
    a=np.arctan2(along[1],along[0])+extra
    return np.array([np.pi,0.,(a+np.pi/2)%np.pi])


def at(p,z):
    return np.r_[p[:2],z]


class Robot:
    def __init__(self,ctx):
        self.ctx=ctx
        self.home=self.xyz.copy()
        self.done=[]
        self.source={}
        self.extension=0.
        self.held=None
        self.events=[]

    @property
    def obs(self): return self.ctx.current
    @property
    def xyz(self): return self.obs.tcp[:3]
    @property
    def front(self): return self.obs.cameras['front']
    @property
    def wrist(self): return self.obs.cameras['wrist']
    @property
    def left(self): return (self.obs.max_steps or 2500)-self.obs.ref.step
    @property
    def gap(self): return np.sum(np.abs(self.obs.fingers_m))

    def mark(self,name,*data):
        self.events.append([self.obs.ref.step,name,np.round(np.hstack(data),4).tolist()])

    def move(self,point,rpy,grip=1,fine=False,limit=105):
        """Bound velocity and monitor actual progress even during contact."""
        dest=Rotation.from_euler('xyz',rpy)
        radius,step=(.003,.014) if fine else (.011,.044)
        history=[]
        for _ in range(min(limit,max(0,self.left-4))):
            delta=point-self.xyz
            dist=np.linalg.norm(delta)
            here=Rotation.from_euler('xyz',self.obs.tcp[3:])
            turn=(dest*here.inv()).as_rotvec()
            rot=np.linalg.norm(turn)
            if dist<radius and rot<.05: return True
            error=dist+.06*rot
            if len(history)>=10 and error>history[-10]-.001: break
            history.append(error)
            stride=.023 if fine and dist>.034 else step
            cmd=self.xyz+delta*min(1.,stride/max(1e-6,dist))
            orient=Rotation.from_rotvec(turn*min(1.,.24/max(rot,1e-6)))*here
            self.ctx.act(np.r_[cmd,orient.as_euler('xyz'),grip])
        return np.linalg.norm(point-self.xyz)<radius*2

    def wait(self,n,grip):
        if self.left>n+3: self.ctx.hold(n,grip)

    def transit(self,point,rpy,grip=1):
        clearance=max(self.cab.clear,self.xyz[2],point[2])
        self.move(at(self.xyz,clearance),self.obs.tcp[3:],grip)
        self.move(at(point,clearance),rpy,grip)
        if np.linalg.norm(self.xyz[:2]-point[:2])<.035:
            return self.move(point,rpy,grip)
        return False

    def survey(self):
        # Rough standoff from reset is used only to aim the first wrist view.
        rough=self.home[2]-.26
        initial=self.front
        targets=[v.choose(initial,k,rough,wrist=False) for k in ['cookies','chocolate']]
        places=[t.center for t in targets if t and np.linalg.norm(t.center-self.home)<.65]
        spot=np.mean(places,axis=0) if places else self.home
        self.move(self.home+.105*Z,down([1,0]))
        self.move(at(spot,self.home[2]+.105),down([1,0]))
        self.wait(3,1)
        wide=self.wrist
        table=v.table_height(self.front,wide,rough)
        if table is None:
            # Seek parallax when one camera missed the printed faces. The
            # shifted wrist also gives an independent pair if front is blocked.
            baseline=wide.camera_to_world[:3,0]*.17
            for sign in (-1,1):
                self.move(at(spot+sign*baseline,self.home[2]+.105),down([1,0]))
                self.wait(3,1)
                table=v.table_height(self.front,self.wrist,rough)
                if table is None and np.linalg.norm(self.wrist.camera_to_world[:3,3]-wide.camera_to_world[:3,3])>.09:
                    table=v.table_height(wide,self.wrist,rough)
                if table is not None: break
        need_height=table is None
        if need_height: table=rough  # provisional plane to aim at the handle stack
        front=self.front
        cab=v.cabinet(front,table)
        if cab is None:
            cab=v.cabinet(initial,table)
            front=initial
        if cab is None:
            # A shift out of the way can uncover the front of the cabinet.
            for sign in [-1,1]:
                self.move(self.home+[0,sign*.24,.13],down([1,0]))
                self.wait(2,1)
                front=self.front
                cab=v.cabinet(front,table)
                if cab is not None: break
        if cab is None:
            for front in (initial,self.front):
                cab=v.partial_stack(front,table)
                if cab is not None: break
        if cab is None: return False
        self.cab=cab
        self.transit(cab.pulls[0]+cab.out*.108-.057*cab.side+.143*Z,down(cab.side))
        self.wait(3,1)
        self.cab=v.refine(front,self.wrist,cab)
        if need_height:
            # The stack stands on the same support. Fit its top handle at
            # alternate heights if package triangulation was unavailable.
            if self.cab is cab:
                for shift in (-.05,.05):
                    candidate=v.cabinet(front,table+shift)
                    if candidate is None: continue
                    fitted=v.refine(front,self.wrist,candidate)
                    if fitted is not candidate:
                        self.cab=fitted
                        break
            if self.cab is not cab:
                table=self.cab.pulls[0,2]-.269
                self.cab.table=table
            else:
                self.mark('uncertain support',table)
        self.uncertain_support=need_height and self.cab is cab
        self.mark('cabinet',self.cab.pulls[0],self.cab.out,table)
        for kind in ['cookies','chocolate']:
            a=v.choose(front,kind,table,wrist=False)
            b=v.choose(wide,kind,table)
            self.source[kind]=max([x for x in [a,b] if x],key=lambda x:x.merit,default=None)
            if self.source[kind]:self.mark(kind,self.source[kind].center)
        return True

    def release(self,rpy):
        self.wait(11,1)
        if self.gap<.045:
            self.move(self.xyz+.012*Z,rpy,1,True)
            self.wait(7,1)
        self.held=None

    def handle_pose(self):
        tilt=Rotation.from_rotvec(self.cab.side*1.48)
        return (tilt*Rotation.from_euler('xyz',down(self.cab.side))).as_euler('xyz')

    def inspect_slide(self,i,guess):
        """Look down behind the predicted front lip, then behind its closed stop.

        A missing or inconsistent front rod observation can mean either a
        missed grasp or just glare. Measure the wooden face independently.
        """
        c=self.cab
        upright=down(c.side)
        # The second pose covers short travel even after a slip. Offset the
        # wrist laterally to uncover a different portion of the panel.
        poses=[(max(-.040,guess-.093),-.044 if guess>.09 else -.095),
               (-.047,-.070)]
        rod=None
        for depth,side in poses:
            if self.left<55: break
            view=c.pulls[0]+depth*c.out+side*c.side
            self.move(at(view,c.clear+.027),upright)
            self.wait(3,1)
            edge=v.rim_extension(self.wrist,c,i,guess)
            if edge is not None:
                self.mark('wrist rim',edge,guess)
                return edge
            seen=v.observed_pull(self.front,c,i,guess)
            if seen is not None: rod=seen
        return rod

    def open(self,i):
        c=self.cab
        self.extension=0.
        self.rest_panel=v.panel_profile(self.front,c,i)
        # Approach the pull horizontally, avoiding the drawer above it.
        for trial,adjust in enumerate([-.005,-.011,.001]):
            if self.left<150: break
            rpy=self.handle_pose()
            start=c.pulls[i]+c.out*(self.extension+adjust)
            # Rotate with a bent elbow, keeping away from the reach boundary.
            staging=start+c.out*.19-.085*c.side
            if i==0 or trial:
                self.move(at(staging,c.pulls[0,2]+.058),down(c.side))
                self.move(staging,rpy)
            else:
                self.move(start+c.out*.119,rpy)
            self.move(start+c.out*.052,rpy)
            if np.linalg.norm(self.xyz-(start+c.out*.052))>.035:
                self.move(staging+.065*c.out,down(c.side))
                continue
            self.move(start,rpy,1,True)
            self.wait(16,-1)
            before=self.xyz.copy()
            self.mark('grasp pull',before,self.gap)
            caught=self.gap>.008
            if caught:
                self.move(c.pulls[i]+c.out*.174,rpy,-1,True,58)
            travel=max(0.,(self.xyz-before)@c.out)
            engaged=caught and .008<self.gap<.035
            predicted=min(.185,self.extension+travel)
            self.release(rpy)
            self.move(self.xyz+c.out*.087,rpy)
            self.move(self.xyz+.15*Z,down(c.side))
            self.wait(3,1)
            distance=v.observed_pull(self.front,c,i,predicted)
            # Use the normal cavity inspection for a second measurement.
            # With glare, aim from travel under load rather than a stale rod.
            guess=predicted if distance is None or abs(distance-predicted)>.025 else distance
            rim=self.inspect_slide(i,guess)
            if rim is not None and (distance is None or abs(rim-distance)>.009):
                distance=rim
            if distance is not None:
                self.extension=distance
            elif engaged:
                # Both views obstructed. Keep the gripped displacement as
                # the best candidate and re-center for the vacancy survey.
                self.extension=predicted
                self.mark('travel estimate',predicted)
            self.mark('extension',self.extension,predicted)
            if self.extension>.119: break
        if self.extension<.085: return False
        self.pull=c.pulls[i]+c.out*self.extension
        upright=down(c.side)
        view=self.pull-c.out*.093-.044*c.side
        overhead=at(view,c.clear+.027)
        if np.linalg.norm(self.xyz-overhead)>.011:
            self.move(overhead,upright)
            self.wait(3,1)
        self.open_panel=v.panel_profile(self.front,c,i)
        self.slot,sweep=v.vacancy(self.wrist,c,self.pull,self.home)
        if sweep is not None and i==0:
            start,end=sweep
            self.mark('clear space',start,end)
            # Turn the broad palm parallel to the front to clear the cabinet lid.
            push=down(c.side)
            push[2]+=np.pi/2
            self.move(start+.096*Z,push,-1)
            self.move(start-.019*Z,push,-1,True)
            self.move(end-.019*Z,push,-1,True)
            self.move(self.xyz+.105*Z,push,-1)
            self.wait(8,1)
        self.mark('slot',self.slot)
        return True

    def close(self,i):
        c=self.cab
        rpy=self.handle_pose()
        base=c.pulls[i]
        # Push end-on with closed fingers. The wrist stays outside the
        # cabinet throughout, with clearance under the higher drawer.
        stage=base+c.out*(self.extension+.115)-c.side*.068
        self.move(at(stage,c.pulls[0,2]+.065),down(c.side))
        self.move(stage,rpy,-1)
        for trial in range(3):
            if self.left<85: break
            start=base+c.out*(self.extension+.065)
            self.move(start,rpy,-1)
            self.move(base+c.out*(.015-.004*trial),rpy,-1,True,66)
            offset=self.xyz-base
            # Project the actual finger endpoint, allowing for pad thickness.
            residual=max(0.,offset@c.out-.017)
            aligned=abs(offset@c.side)<.023 and abs(offset[2])<.014
            retreat=max(.146,self.extension+.05) if self.obs.joints[3]>-.14 else .146
            self.move(base+c.out*retreat,rpy,-1)
            if self.obs.joints[3]>-.14:
                # Unfolding at the edge can leave the elbow at its limit.
                # Return to the interior before reorienting for the next push.
                self.move(at(self.xyz+.07*c.out,c.clear),down(c.side))
                self.move(at(self.home,c.clear),down(c.side))
                self.move(at(stage,c.clear),down(c.side))
                self.move(stage,rpy,-1)
            self.wait(4,-1)
            d=v.observed_pull(self.front,c,i,residual)
            if d is None or abs(d-residual)>.018 or (d>=.015 and trial):
                # Compare the far wooden corner to its own pre-pull state.
                # An aligned push to the stop and restoration of the corner
                # confirm closure even if the arm hides the entire handle.
                reached=aligned and residual<.012
                panel=v.panel_profile(self.front,c,i)
                if reached and v.at_stop(self.rest_panel,self.open_panel,panel):
                    d=residual
                    self.mark('panel restored',d)
                else:
                    # Retreat before rotating. Inspect from above, then return
                    # outside the full slide range for a retry or lower grasp.
                    self.move(stage,rpy,-1)
                    self.move(at(stage,c.clear),down(c.side))
                    edge=self.inspect_slide(i,residual)
                    panel=v.panel_profile(self.front,c,i)
                    if edge is not None:
                        d=edge
                    elif reached and v.at_stop(self.rest_panel,self.open_panel,panel):
                        d=residual
                    self.move(at(stage,c.clear),down(c.side))
                    self.move(stage,rpy,-1)
            if d is not None:
                self.extension=d
                self.mark('closed',d)
                if d<.015 or (trial==2 and d<.03):
                    self.wait(11,1)
                    return True
        return False

    def approach(self,p,delta=0.):
        # Keep the wrist inward for long reaches. Rotate about the jaw
        # axis so that the two finger pads still arrive at equal height.
        reach=p.center-self.home
        along=p.along*np.sign(p.along@reach)
        amount=np.clip((np.linalg.norm(reach[:2])-.36)*2.8,0.,.205)
        if (p.center-self.home)@self.cab.side<0:amount=0.
        tilt=Rotation.from_rotvec(np.cross(along,Z)*amount)
        return (tilt*Rotation.from_euler('xyz',down(p.along,delta))).as_euler('xyz')

    def localize(self,kind,retry):
        c=self.cab
        p=self.source.get(kind)
        if p is None or retry:
            options=[v.choose(self.front,kind,c.table,wrist=False)]
            for side in [-1,1]:
                target=self.home+side*.19*c.out
                self.transit(at(target,c.clear),down(c.side))
                self.wait(2,1)
                options.append(v.choose(self.wrist,kind,c.table))
            p=max([o for o in options if o],key=lambda x:x.merit,default=p)
        if p is None: return None
        # At the outer edge, vertical poses at full cabinet clearance can
        # straighten the elbow. Change height over the interior instead.
        rpy=self.approach(p)
        via=at((self.home+2*p.center)/3,c.table+.235)
        self.move(at(self.xyz,c.clear),self.obs.tcp[3:])
        self.move(at(via,c.clear),rpy)
        self.move(via,rpy)
        self.move(at(p.center,via[2]),rpy)
        self.move(p.center+.158*Z,rpy)
        self.wait(3,1)
        if self.uncertain_support:
            height=v.table_height(self.front,self.wrist,c.table)
            if height is not None:
                c.table=height
                self.uncertain_support=False
                self.mark('local support',height)
        fresh=v.choose(self.wrist,kind,c.table,p.center)
        if fresh is not None and np.linalg.norm(fresh.center-p.center)<.085:
            p=fresh
        self.source[kind]=p
        return p

    def lifted(self,kind):
        return .021<self.gap<.079 and v.label(self.wrist,self.xyz+.011*Z,kind,self.cab.side)

    def transfer(self,i,kind):
        c=self.cab
        for trial,delta in enumerate([0,.095,-.095,0]):
            if self.left<115: break
            p=self.localize(kind,trial)
            if p is None: continue
            rpy=self.approach(p,delta)
            self.move(p.center+Z*.05,rpy)
            self.move(p.center,rpy,1,True)
            self.wait(12,-1)
            self.mark('pickup',p.center,self.xyz,self.gap)
            self.move(at(self.xyz,c.table+.235),rpy,-1)
            self.wait(2,-1)
            self.mark('lift',self.xyz,self.gap)
            if not self.lifted(kind):
                self.release(rpy)
                continue
            self.held=kind
            dest=down(c.side)
            self.move(at(.65*p.center+.35*self.home,c.table+.255),rpy,-1)
            self.move(at(self.home,c.clear),dest,-1)
            self.move(at(self.slot,c.clear-.020),dest,-1)
            if not self.lifted(kind) or np.linalg.norm((self.xyz-self.slot)[:2])>.03:
                self.release(dest)
                continue
            place=self.slot+.025*Z
            self.move(place+.045*Z,dest,-1)
            self.move(place,dest,-1,True)
            self.mark('place',self.xyz,self.gap)
            self.release(dest)
            self.move(self.xyz+.075*Z,dest,1,True)
            self.move(at(self.xyz,c.clear),dest)
            self.wait(4,1)
            if v.label(self.wrist,self.slot,kind,c.side): return True
            self.move(self.xyz+c.out*.06,dest)
            self.wait(2,1)
            if v.label(self.wrist,self.slot,kind,c.side,.10):return True
        return False

    def run(self):
        if not self.survey(): return
        for i,kind in enumerate(['cookies','chocolate']):
            if not self.open(i): break
            if not self.transfer(i,kind): break
            self.done.append((i,kind))
            if not self.close(i): break


def run_episode(sim,reset_packet):
    ctx=EpisodeContext.from_sandbox(sim,reset_packet)
    robot=Robot(ctx)
    from poliact.contracts import EpisodeEnded
    try:
        robot.run()
    except EpisodeEnded:
        return {'placements':robot.done}
    return {'summary':ctx.summary(),'placements':robot.done,'events':str(robot.events)}
