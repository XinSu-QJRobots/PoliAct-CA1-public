"""Inspect a chest in order and stow the butter in a remembered empty drawer."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from . import vision as vis
from .vision import UP

ACTION_SPACE = 'ee_pose'
MIN_OPEN = .090  # minimum observed travel for an interior view
# Allow one close and reopen (~260 ticks) plus pickup, seating and closure (~410).
RESELECT_RESERVE = 680


def frame(axis, forward=-UP):
    y = np.cross(forward, axis)
    y /= np.linalg.norm(y)
    return Rotation.from_matrix(np.column_stack((np.cross(y,forward),y,forward)))


def symmetric_pose(current, axis, forward=-UP):
    return min((frame(axis,forward),frame(-axis,forward)), key=lambda r:(r*current.inv()).magnitude())


class Task:
    def __init__(self, ctx):
        self.ctx = ctx
        self.steps = 0
        self.home = self.pos.copy()
        self.down = symmetric_pose(self.rot,self.rot.as_matrix()[:,0])
        self.box = None
        self.package = None
        self.package_view = None
        self.occupancy = {}
        self.notes = []
        self.deadline = min(2440, (ctx.current.max_steps or 2500)-10)

    @property
    def pos(self):
        return self.ctx.current.tcp[:3]

    @property
    def rot(self):
        return Rotation.from_euler('xyz', self.ctx.current.tcp[3:])

    @property
    def gap(self):
        return float(np.abs(self.ctx.current.fingers_m).sum())

    def view(self, name='wrist'):
        return self.ctx.current.cameras[name]

    def note(self, stage, *args):
        vals = np.round(np.concatenate([np.ravel(a) for a in args])*1000).astype(int) if args else []
        self.notes.append(f'{self.steps} {stage} ' + ' '.join(map(str,vals)))

    def move(self, p, r, grip=1, speed=.045, tol=.010, ticks=58, settle=0):
        """Bounded Cartesian servo with a progress check near physical stops."""
        history = []
        for k in range(min(ticks,self.deadline-self.steps)):
            d = p-self.pos
            dist = np.linalg.norm(d)
            rotation = (r*self.rot.inv()).as_rotvec()
            angle = np.linalg.norm(rotation)
            if dist < tol and angle < .055:
                break
            cost = dist + .11*angle
            if k >= 12 and cost > history[-10]-.001:
                break
            history.append(cost)
            dr = Rotation.from_rotvec(rotation * min(1,.26/max(angle,1e-6)))
            a = np.r_[self.pos + d*min(1,speed/max(dist,1e-6)), (dr*self.rot).as_euler('xyz'), grip]
            self.ctx.act(a)
            self.steps += 1
        self.hold(settle,grip)
        return np.linalg.norm(self.pos-p) < 1.7*tol

    def hold(self, ticks, grip):
        n = min(self.deadline-self.steps,ticks)
        if n > 0:
            self.ctx.hold(n,grip)
            self.steps += n

    def survey(self):
        table = None
        views = []
        for offset in ([0,0,0],[-.08,0,.085],[-.07,-.12,.065],[-.07,.12,.065]):
            if np.any(offset):
                self.move(self.home+offset,self.down,settle=2)
            front, wrist = self.view('front'), self.view()
            views.append((front, wrist, self.pos.copy()))
            if table is None:
                match = vis.triangulate_package(front,wrist)
                if match is not None and .18 < self.home[2]-match[0] < .35:
                    table, self.package = match
                    self.package_view = self.pos.copy()
                    # Refit earlier unobscured panels at the measured height.
                    for earlier, _, _ in views:
                        fitted = vis.locate(earlier,table+.300,self.home)
                        if fitted is not None:
                            self.box = fitted
                            break
            level = table+.300 if table is not None else self.home[2]+.038
            if self.box is None:
                self.box = vis.locate(front,level,self.home)
            if self.box is not None and table is not None:
                break
        if self.box is not None and self.package is None:
            for front, wrist, vantage in views:
                for camera in (wrist,front):
                    pose = vis.butter(camera,self.box)
                    if pose is not None and (self.package is None or pose[0]<self.package[0]):
                        self.package, self.package_view = pose, vantage
        if self.box is None:
            return False
        b = self.box
        self.high = b.roof[2]+.075
        # The Panda fingers close along tool X. Align X vertically to straddle
        # the horizontal bar and leave room under the palm at the bottom drawer.
        theta = .105
        self.pull_rot = frame(UP,-np.cos(theta)*b.out-np.sin(theta)*UP)
        self.move(self.home+.04*UP,self.down)
        self.move(b.handle(1)+.175*b.out+.018*UP,self.pull_rot,settle=3)
        offsets = vis.refine(self.view(), b)
        self.note('cabinet',b.roof,b.out,b.inset,self.pos,[s for i,s in offsets])
        return True

    def rise(self, r, grip=1):
        self.move(self.pos + UP*max(0,self.high-self.pos[2]),r,grip)

    def look(self, i):
        b = self.box
        p = b.inside(i,b.pull)
        # Center the wrist optical axis over the cavity instead of the TCP.
        p = p+UP*(self.high-p[2]) - .064*self.down.as_matrix()[:,1]
        self.move(p,self.down,settle=3)
        # No contact between these views. A lip from any one of them can
        # define the floor patch for all, even if another frame is cropped.
        views, lengths = [], []
        for offset in (None, .05*b.out-.035*b.side, .054*UP-.045*b.side):
            if offset is not None:
                if self.steps >= self.deadline-110:
                    break
                self.move(p+offset,self.down,settle=3)
            cam = self.view()
            views.append(cam)
            measured = vis.extension(cam,b,i)
            if measured is not None and measured>=MIN_OPEN:
                lengths.append(measured)
                score, coverage = vis.interior(cam,b,i,measured)
                if score is not None and coverage>.87:
                    break
        travel = float(np.median(lengths)) if lengths else 0.
        score, coverage = None, 0.
        if travel>=MIN_OPEN:
            patches = [vis.interior(c,b,i,travel) for c in views]
            score,coverage = max(patches,key=lambda pair:(pair[0] is not None,pair[1]))
        self.note(f'inspect{i}',travel,-1 if score is None else score,coverage,self.pos)
        return travel, score if coverage>.40 else None

    def open(self,i):
        b, r = self.box, self.pull_rot
        travel = 0.
        for attempt in range(2):
            h = b.handle(i,travel) + (.006-attempt*.007)*b.out
            entry = h + .081*b.out
            self.move(entry+.012*UP,r,tol=.007)
            self.move(h,r,speed=.018,tol=.0025,settle=2)
            self.hold(11,-1)
            start = self.pos.copy()
            gap = self.gap
            self.move(b.handle(i,b.pull),r,-1,speed=.019,tol=.004,settle=2)
            self.note(f'pull{i}',h,start,gap,self.gap,self.pos)
            self.hold(9,1)
            self.move(self.pos+.085*b.out,r)
            self.rise(r)
            observed,score = self.look(i)
            if observed is not None and observed>=MIN_OPEN:
                travel = observed
                if score is not None:
                    return travel, score
            if self.steps>self.deadline-500:
                break
        return travel,None

    def close(self,i,travel):
        b, r = self.box, self.pull_rot
        h = b.handle(i)
        p = h + (max(travel,b.pull)+.072)*b.out
        self.move(p + UP*(self.high-p[2]),r,-1)
        self.move(p,r,-1,tol=.007)
        self.move(h+.010*b.out,r,-1,speed=.024,tol=.004,settle=3)
        # A closed rod normally stops the fingertips within a few cm of h.
        if (self.pos-h)@b.out>.037 and self.steps<self.deadline-95:
            self.move(self.pos+.045*b.out,r,-1)
            vis.refine(self.view(),b)
            h = b.handle(i)
            self.move(h+.012*b.out,r,-1,speed=.016,tol=.004,settle=3)
        self.note(f'close{i}',self.pos)
        self.move(h+.108*b.out,r,-1)

    def find_package(self):
        b = self.box
        # Prefer current evidence. If the label disappears, revisit its last
        # clear view, then recenter over the remembered footprint in acquire.
        vantages = [None]
        if self.package_view is not None:
            vantages.append(self.package_view)
        vantages.extend(self.home + b.out*d for d in (0., .20, -.20))
        for vantage in vantages:
            if vantage is not None:
                if self.steps>self.deadline-250 and self.package is not None:
                    break
                self.move(vantage+UP*(self.high-vantage[2]),self.down,settle=2)
            candidates = [vis.butter(self.view(c),b) for c in ('front','wrist')]
            fresh = min((c for c in candidates if c is not None),key=lambda c:c[0],default=None)
            if fresh is not None:
                self.package, self.package_view = fresh, self.pos.copy()
                break
        return self.package

    def acquire(self, candidate, attempt):
        b = self.box
        _,p,axis = candidate
        self.move(p+UP*(self.high-p[2]),self.down,settle=2)
        for dz in (.24,.145):
            self.move(p+dz*UP,self.down,tol=.006,settle=2)
            found = vis.butter(self.view(),b,p)
            if found is not None and np.linalg.norm(found[1]-p)<.12:
                _,p,axis = found
                self.package, self.package_view = found, self.pos.copy()
        yaw = Rotation.from_rotvec(UP*(0,.14,-.14)[attempt])
        r = symmetric_pose(self.down,yaw.apply(np.cross(UP,axis)))
        self.move(p+.075*UP,r,tol=.004)
        self.move(p,r,speed=.013,tol=.003,settle=2)
        self.hold(13,-1)
        self.note('grasp',p,axis,self.pos,self.gap)
        self.rise(r,-1)
        visual = any(vis.printed_at(self.view(c),self.pos) for c in ('wrist','front'))
        self.note('lift',self.pos,self.gap,visual)
        if self.gap>.009 and visual:
            return r
        self.hold(10,1)
        return None

    def place(self,i,travel,r):
        b = self.box
        # Orient the long palm across the drawer to clear overhanging bars.
        # Place the box halfway between the front wall and the handle above.
        bias = np.clip((self.home-b.roof)@b.side,-.034,.034)
        dest = b.inside(i,travel) + bias*b.side
        if i:
            dest += .014*b.out
        release = dest + .015*UP
        # Face the wrist camera into the cabinet during withdrawal.
        r2 = frame(-b.side)
        self.move(dest+UP*(self.high-dest[2]),r2,-1,tol=.008)
        if self.gap<.008:
            self.hold(10,1)
            return False
        self.move(release+.044*UP,r2,-1,tol=.008)
        self.move(release,r2,-1,speed=.013,tol=.004,settle=2)
        self.hold(13,1)
        if self.gap < .058:
            self.move(self.pos+.012*UP,r2,1,speed=.009,tol=.003,settle=7)
        self.note('release',dest,self.pos,self.gap)
        self.rise(r2)
        self.hold(4,1)
        seated = any(vis.printed_at(self.view(c),dest,.064) for c in ('wrist','front'))
        self.note('seating',seated)
        return seated

    def inspect(self, i):
        for trial in range(2):
            if trial:
                # Reacquire the closed handles from straight ahead after a miss.
                b = self.box
                self.move(b.handle(1)+.17*b.out,self.pull_rot,settle=3)
                vis.refine(self.view(),b)
            travel,score = self.open(i)
            self.close(i,travel)
            if score is not None and travel>=MIN_OPEN:
                self.occupancy[i] = score
                return True
            if self.steps>self.deadline-850:
                break
        self.note(f'unverified drawer {i}')
        return False

    def run(self):
        if not self.survey():
            self.note('chest not located')
            return
        for i in range(3):
            if not self.inspect(i):
                return
        # Occupancy is a relative visual score. A bright patch can occur even
        # on an empty floor. Only repeated mechanical failures rule a drawer out.
        available = self.occupancy.copy()
        samples = dict.fromkeys(available, 1)
        misses = dict.fromkeys(available, 0)
        while available and self.steps < self.deadline-250:
            i = vis.choose(available)
            self.note(f'select{i}')
            travel, latest = self.open(i)
            if travel >= MIN_OPEN:
                if latest is not None:
                    samples[i] += 1
                    self.occupancy[i] += (latest - self.occupancy[i]) / samples[i]
                    available[i] = self.occupancy[i]
                # Keep the best open candidate even if all scores look high.
                # Switch only if a better alternative can still be serviced.
                if vis.choose(available) == i or self.deadline-self.steps < RESELECT_RESERVE:
                    break
            else:
                misses[i] += 1
                if misses[i] >= 2:
                    del available[i]
            self.close(i,travel)
        else:
            self.note('no accessible drawer within reserve')
            return
        for attempt in range(3):
            if self.steps>self.deadline-145:
                break
            candidate = self.find_package()
            if candidate is None:
                break
            r = self.acquire(candidate,attempt)
            if r is not None and self.place(i,max(.5*self.box.pull,travel),r):
                self.close(i,travel)
                return
            self.rise(self.down)


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    task = Task(ctx)
    task.run()
    return {'events':task.notes}
