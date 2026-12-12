"""Joint-space servo with continuous Cartesian IK for the precision phases."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .scene import require, InsufficientEvidence

# Panda modified DH geometry. Lengths fitted to public (joints, TCP) observations.
# The first axis passes through the measured shoulder. The last link includes TCP.
X = np.array([0., 0., 0., .0825, -.0825, 0., .088])
Z = np.array([0., 0., .316, 0., .384, 0., .2104])
TWIST = Rotation.from_euler('x', np.array([0, -1, 1, 1, -1, 1, 1])[:, None]*np.pi/2).as_matrix()
TOOL = Rotation.from_euler('z', -np.pi/4).as_matrix()
# Inside the arm's joint stops
LO = np.array([-2.89, -1.75, -2.89, -3.065, -2.89, -.01, -2.89])
HI = np.array([2.89, 1.75, 2.89, -.08, 2.89, 3.74, 2.89])


def model(q):
    rotations = TWIST @ Rotation.from_euler('z', q[:, None]).as_matrix()
    matrices = np.empty_like(rotations)
    matrices[0] = rotations[0]
    for j in range(1, 7):
        matrices[j] = matrices[j - 1] @ rotations[j]
    axes = matrices[:, :, 2]
    offsets = np.roll(matrices[:, :, 0], 1, axis=0)*X[:, None] + axes*Z[:, None]
    joints = np.cumsum(offsets, axis=0)
    return joints[-1], matrices[-1] @ TOOL, joints, axes


class Arm:
    def __init__(self, ctx):
        self.ctx = ctx
        obs = ctx.current
        self.base = obs.tcp[:3] - model(obs.joints)[0]
        self.command = obs.joints.copy()
        self.grip = 1
        self.ticks = 0

    def ik(self, pos, rot, seed):
        # Damped minimum change on the local joint branch. The posture seed
        # selects redundancy only. All six physical constraints come from sensing.
        def residual(q, jacobian=False):
            x, r, joints, axes = model(q)
            if jacobian:
                return np.vstack((np.cross(axes, x - joints).T, .2 * axes.T, .001 * np.eye(7)))
            angle = Rotation.from_matrix(r @ rot.T).as_rotvec()
            return np.r_[x + self.base - pos, .2 * angle, .001 * (q - seed)]

        sol = least_squares(residual, np.clip(seed, LO, HI), jac=lambda q: residual(q, True),
                            bounds=(LO, HI), gtol=2e-10, max_nfev=70)
        require(np.linalg.norm(sol.fun[:6]) < .00025, 'unreachable pose')
        return sol.x

    def oriented(self, pos, rot, hint):
        # The same peg can be shown with the camera over the short end.
        # Rotate the last joint so the camera sees the protruding end instead.
        diff = model(hint)[1].T @ rot
        wrist = hint[-1] - np.arctan2(diff[1, 0], diff[0, 0])
        for angle in sorted([wrist, wrist + 2*np.pi, wrist - 2*np.pi], key=abs):
            if abs(angle) > np.pi + .8:
                continue
            try:
                return self.ik(pos, rot, np.r_[hint[:-1], angle])
            except InsufficientEvidence:
                pass
        raise InsufficientEvidence('unreachable wrist orientation')

    def line(self, start, end, rot, seed, spacing=.012):
        count = max(1, int(np.ceil(np.linalg.norm(end - start)/spacing)))
        path = [seed]
        for pos in np.linspace(start, end, count+1)[1:]:
            path.append(self.ik(pos, rot, path[-1]))
        return np.array(path)

    def tick(self, q):
        frame = self.ctx.current
        require(self.ticks < 600 and (not frame.max_steps or frame.ref.step < frame.max_steps), 'servo budget')
        require(not frame.terminal, 'terminal')
        self.command = q
        self.ctx.act(np.r_[q, self.grip], mode='joint_angle')
        self.ticks += 1
        if self.grip == -1:
            require(self.ctx.current.fingers_m.sum() > .003, 'lost peg')

    def settle(self, ticks=5):
        for _ in range(ticks):
            self.tick(self.command)

    def follow(self, path, speed=.055, step=.012, settle=4, observe=None):
        """Time-parameterize using both angular and Cartesian velocity bounds."""
        path = np.array(path)
        xyz = np.array([model(q)[0] for q in path])
        dq = abs(np.diff(path, axis=0)).max(axis=1) / speed
        dx = np.linalg.norm(np.diff(xyz, axis=0), axis=1) / step
        times = np.r_[0, np.cumsum(np.maximum(np.maximum(dq, dx), .01))]
        duration = times[-1]
        ramp = min(5, duration)
        ticks = int(np.ceil(duration + ramp))
        for i in range(ticks):
            t = (i + 1) * (duration + ramp) / ticks
            if t < ramp:
                d = .5 * t**2 / ramp
            elif t <= duration:
                d = t - .5 * ramp
            else:
                d = duration - .5 * (duration + ramp - t)**2 / ramp
            self.tick(np.array([np.interp(d, times, row) for row in path.T]))
            if observe is not None:
                observe(self.ctx.current)
        self.settle(settle)

    def transit(self, end, clearance, payload=None):
        self.follow(self.safe_path(end, clearance, payload), step=.017)

    def safe_path(self, end, clearance, payload):
        path = np.linspace(self.command, end, 41)
        for q in path:
            x, r, _, _ = model(q)
            low = self.base[2] + x[2]
            if payload is not None:
                tip, direction, size = payload
                tail = tip - direction * size[0] / np.linalg.norm(direction)
                # Sweep the two measured end centers, inflated by the half
                # diagonal of the cross section, through every arm posture.
                low += min(r[2] @ tip, r[2] @ tail) - .5 * np.linalg.norm(size[1:])
            require(low > clearance, 'transit clearance')
        return path
