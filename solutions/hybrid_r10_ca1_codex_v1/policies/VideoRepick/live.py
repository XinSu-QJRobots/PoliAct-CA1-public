"""Follow the population while the robot moves, including after opening."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


class Population:
    def __init__(self, scene, target, frame):
        self.scene = scene
        others = [p for p in scene.surfaces(frame) if np.linalg.norm(p.xy-target.xy)>.75*scene.scale]
        self.xy = np.array([p.xy for p in [target]+others])
        self.speed = np.zeros_like(self.xy)
        self.age = np.zeros(len(self.xy))
        self.cursor = 1
        self.current = target
        self.pending = []
        self.after_release = False
        self.recovering = False
        self.moving = False

    def release(self, frame):
        # A prior for association only. A new measurement is required
        # before this member can be acted upon again.
        self.xy[0] = frame.tcp[:2]
        self.speed[0] = 0
        self.age[0] = 0
        self.current = None
        self.pending = []
        self.after_release = True

    def update(self, ctx, carrying=False):
        frames = ctx.exec_frames
        for f in frames[self.cursor:]:
            self.step(f,carrying)
        self.cursor = len(frames)
        return self.current

    def step(self, frame, carrying=False):
        scene,scale = self.scene,self.scene.scale
        visible = scene.surfaces(frame)
        # Include tilted and rolling pieces even if no longer at top height.
        silhouettes = [p for p in scene.wrist(frame) if
                       .35*scene.height < p.xyz[2]-scene.floor < 1.65*scene.height]
        for q in silhouettes:
            nearest = min(visible,key=lambda p:np.linalg.norm(q.xy-p.xy),default=None)
            if nearest is None or np.linalg.norm(q.xy-nearest.xy)>.8*scale:
                visible.append(q)
            elif not (nearest.shared or q.shared):
                # A tilted piece can present opposite partial surfaces to
                # the two views. Use their midpoint for association only.
                nearest.xyz[:2] = .5*(nearest.xy+q.xy)
        self.current = None
        self.age += frame.control_dt
        if carrying:
            # Do not let bystanders attach to the held piece.
            visible = [p for p in visible if np.linalg.norm(p.xy-frame.tcp[:2])>scale]
        if not visible:
            return
        self.assign(visible,carrying)
        if self.current is not None:
            # Prefer a complete local wrist footprint for the grasp.
            close = [p for p in silhouettes if np.linalg.norm(p.xy-self.current.xy)<.55*scale]
            if len(close)==1:
                self.current = close[0]
            if self.current.shared or self.current.area<.38*scene.area:
                self.current = None
        return self.current

    def assign(self, visible, carrying=False):
        s = self.scene.scale
        ids = np.arange(int(carrying),len(self.xy))
        # Keep both physical possibilities through a gap. An object can
        # continue at the observed velocity or settle near its last site.
        # Evaluate both for the whole population before assigning identities.
        elapsed = self.age[ids,None]
        predicted = self.xy[ids] + self.speed[ids]*elapsed
        points = np.array([p.xy for p in visible])
        moving = cdist(predicted,points)
        stopped = cdist(self.xy[ids],points) + .8*s*np.exp(-elapsed/.6)
        dist = np.minimum(moving,stopped)
        gates = np.minimum(1.2*s,.5*s+.36*self.age[ids])
        if not carrying and self.recovering and self.age[0]>0:
            # Allow relocation on either approach, but only after fresh
            # observations and a change of viewpoint. Delay committing to
            # any newcomer while a closer target might be hidden.
            gates[0] = max(gates[0],s+.5*self.age[0])
        # Identical miss costs keep the wider gate from stealing a
        # bystander with a better continuity match.
        penalty = max(gates,default=s)
        cost = np.c_[np.where(dist<=gates[:,None],dist,np.inf),
                     np.full((len(ids),len(ids)),penalty)]
        rows,cols = linear_sum_assignment(cost)
        pairs = {ids[i]:j for i,j in zip(rows,cols) if j<len(visible)}
        if 0 in pairs:
            alternative = cost.copy()
            alternative[0,pairs[0]] = np.inf
            margin = alternative[linear_sum_assignment(alternative)].sum()-cost[rows,cols].sum()
            if margin < .12*s and not self.recovering:
                return
            # During recovery the best assignment (including equal MAP
            # solutions) still has to persist in the next observations.
            self.current = visible[pairs[0]]
        for i,j in pairs.items():
            velocity = (points[j]-self.xy[i])/self.age[i]
            self.speed[i] = .75*velocity+.25*self.speed[i]
            self.xy[i] = points[j]
            self.age[i] = 0
        # An unexplained measurement while the target is missing is a
        # recovery candidate, never evidence of an additional bystander.
        if self.after_release or carrying or 0 not in pairs:
            self.pending = []
            return
        # Admit newly visible bystanders after two consistent observations.
        new = []
        for j,q in enumerate(visible):
            if j in pairs.values() or q.shared or q.area < .6*s*s:
                continue
            if np.min(np.linalg.norm(self.xy-q.xy,axis=1)) < 1.3*s:
                continue
            if any(np.linalg.norm(x-q.xy) < .6*s for x in self.pending):
                self.xy = np.vstack((self.xy,q.xy))
                self.speed = np.vstack((self.speed,[0.,0.]))
                self.age = np.r_[self.age,0.]
            else:
                new.append(q.xy)
        self.pending = new

    def obstacles(self):
        result = [(p,.85*self.scene.scale) for p in self.xy[1:]]
        cap = self.scene.control
        if cap is not None:
            result.append((cap.xy,np.sqrt(cap.area)))
        return result
