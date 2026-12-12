"""Short axial cue stroke in native joint-angle control."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.contracts import NeedObservation


# Standard Panda modified DH geometry through the fingertip TCP (metres).
_A = (0., 0., 0., .0825, -.0825, 0., .088)
_D = (.333, 0., .316, 0., .384, 0., .2104)
_TWIST = (0, -1, 1, 1, -1, 1, 1)
_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -.0175, -2.8973])
_HI = np.array([2.8973, 1.7628, 2.8973, -.0698, 2.8973, 3.7525, 2.8973])


def kinematics(joints):
    rot, p = np.eye(3), np.zeros(3)
    origins, axes = [], []
    for angle, a, d, twist in zip(joints, _A, _D, _TWIST):
        p = p+a*rot[:, 0]
        rot = rot @ Rotation.from_euler('X', twist*np.pi/2).as_matrix()
        p = p+d*rot[:, 2]
        origins.append(p)
        axes.append(rot[:, 2])
        rot = rot @ Rotation.from_euler('Z', angle).as_matrix()
    tcp = rot @ Rotation.from_euler('Z', -np.pi/4).as_matrix()
    jac = np.c_[np.cross(axes, p-origins), axes].T
    return p, tcp, jac


def joint_target(frame, delta):
    # Infer base orientation from live proprioception. Only relative travel
    # along the visually measured cue is commanded.
    initial = frame.joints.astype(float)
    p, rot, _ = kinematics(initial)
    world = Rotation.from_euler('xyz', frame.tcp[3:]).as_matrix()
    goal = p+rot@world.T@np.r_[delta, 0.]
    q = initial.copy()
    for _ in range(4):
        x, r, jac = kinematics(q)
        residual = np.r_[goal-x, Rotation.from_matrix(rot@r.T).as_rotvec()]
        dq = np.linalg.lstsq(jac, residual, rcond=1.e-4)[0]
        q = np.clip(q+dq, _LO+.005, _HI-.005)
    if np.linalg.norm(kinematics(q)[0]-goal) > .005:
        raise NeedObservation('unreachable cue follow-through')
    return initial+(q-initial)/max(1., np.max(abs(q-initial))/.18)


def strike(arm, aim, gap, gain):
    scene = arm.scene
    distance = np.linalg.norm(scene.goal-scene.cube)
    # Sliding work scales with squared impact speed. Use the servo response
    # measured during acceleration to convert this to joint setpoint travel.
    speed = .60*np.sqrt(distance/.16)*gain
    drive = np.clip(speed*arm.frame.control_dt/.39, .035, .105)
    reach = max(0., gap)+drive*.9
    end = arm.xyz[:2]+aim*reach
    # Terminate by physical progress, including at reduced speed near the
    # limits of the arm. Leave enough steps to observe the outcome.
    cap = min(max(1, arm.remaining-5), 8+int(reach/.002))
    previous = np.inf
    for _ in range(cap):
        remaining = (end-arm.xyz[:2])@aim
        if remaining < .005:
            break
        if remaining > previous-.0003:
            raise NeedObservation('cue stopped before follow-through')
        previous = remaining
        arm.held()
        for factor in (1., .6, .3):
            try:
                q = joint_target(arm.frame, aim*min(remaining, drive*factor))
                break
            except NeedObservation:
                if factor == .3:
                    raise
        arm.command([*q, -1], mode='joint_angle')
        arm.attempted = True
    print('stroke', drive, 'gap', gap, 'end', end, 'tcp', arm.xyz)
