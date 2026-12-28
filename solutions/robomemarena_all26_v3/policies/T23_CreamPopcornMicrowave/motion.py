"""Short closed-loop motions with explicit orientation and contact limits."""
import warnings
import numpy as np
from scipy.spatial.transform import Rotation
from vision import UP, unit


def frame(x, z):
    z = unit(z)
    y = unit(np.cross(z,x))
    return Rotation.from_matrix(np.column_stack([np.cross(y,z), y, z]))


def down(direction, reference, offset=0.):
    # The calibrated finger separation is along the local X axis.
    across = np.cross(UP,direction)
    a = frame(across,-UP)
    b = frame(-across,-UP)
    closest = min((a,b),key=lambda r:(r*reference.inv()).magnitude())
    return Rotation.from_rotvec(UP*offset)*closest


def euler(r):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        return r.as_euler('xyz')


class Reserve(Exception):
    pass


class Arm:
    def __init__(self, ctx):
        self.ctx = ctx
        self.limit = min(ctx.current.max_steps or 2500,2500)-20
        self.vertical = frame(self.rot.apply([1.,0,0]),-UP)

    @property
    def obs(self):
        return self.ctx.current

    @property
    def pos(self):
        return np.asarray(self.obs.tcp[:3]).copy()

    @property
    def rot(self):
        return Rotation.from_euler('xyz',self.obs.tcp[3:])

    @property
    def gap(self):
        return np.abs(self.obs.fingers_m).sum()

    @property
    def remaining(self):
        return self.limit-self.obs.ref.step

    def step(self, xyz, rot, g):
        if self.remaining <= 0:
            raise Reserve
        self.ctx.act(np.r_[xyz,euler(rot),g])

    def go(self, p, r=None, g=1, fine=False, ticks=66, speed=None):
        r = self.rot if r is None else r
        tol = .0035 if fine else .012
        speed = speed or (.014 if fine else .043)
        progress = []
        for _ in range(ticks):
            delta = p-self.pos
            error = (r*self.rot.inv()).as_rotvec()
            dist,angle = np.linalg.norm(delta),np.linalg.norm(error)
            if dist < tol and angle < (.045 if fine else .095):
                return True
            progress.append(dist+.09*angle)
            if len(progress)>10 and progress[-1] >= progress[-10]-.0015:
                break
            step = min(dist*1.35,speed)*unit(delta)
            drot = Rotation.from_rotvec(min(angle*1.25,.23)*unit(error))
            self.step(self.pos+step,drot*self.rot,g)
        return np.linalg.norm(p-self.pos)<2*tol

    def pause(self, n, g, p=None, r=None):
        p = self.pos if p is None else p
        r = self.rot if r is None else r
        for _ in range(n):
            self.step(p,r,g)

    def rise(self,z,g=1):
        if self.pos[2] < z-.006:
            return self.go(self.pos+UP*(z-self.pos[2]),g=g)
        return True

    def over(self,p,z,r,g=1):
        if not self.rise(z,g) and self.pos[2] < z-.026:
            return False
        self.go(p+UP*(z-p[2]),r,g)
        if np.linalg.norm((p-self.pos)[:2])>.036:
            return False
        return self.go(p,r,g)
