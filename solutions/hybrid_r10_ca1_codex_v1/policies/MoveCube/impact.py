"""Gravity and cue impacts. Re-estimate the scene at every native trial."""
import cv2
import numpy as np
from poliact.contracts import NeedObservation
from .tools import cube
from .motion import fresh
from .stroke import strike
from .vision import angle, axis, clusters, direction, left, measure, sphere, unit, wrap


def slope(points):
    if len(points) < 80:
        raise NeedObservation('ramp missing')
    xy1 = np.c_[points[:, :2], np.ones(len(points))]
    z = points[:, 2]
    # Trim the vertical sides, then fit the rolling surface.
    keep = np.ones(len(points), bool)
    for tol in (.02, .01, .004, .002, .002):
        if keep.sum() < 50:
            raise NeedObservation('no consistent ramp plane')
        plane = np.linalg.lstsq(xy1[keep], z[keep], rcond=None)[0]
        keep = abs(xy1@plane-z) < tol
    if keep.sum() < 50 or np.linalg.norm(plane[:2]) < .05:
        raise NeedObservation('uncertain ramp')
    return plane, points[keep]


def release(scene, t, gain):
    plane, surface = slope(scene.ramp)
    grad = plane[:2]
    downhill = -unit(grad)
    radius = t.radius
    # At first contact the sphere centre must be one radius off the cube face.
    hit = scene.cube - (.5*scene.height+radius)*scene.travel
    z0 = hit@grad+plane[2]+radius*np.sqrt(1+grad@grad)
    # Search supported contact points near the nominal line, keeping the
    # impact within the measured face. Prefer a centred hit and then speed.
    hull = cv2.convexHull(surface[:, :2].astype(np.float32))
    options = []
    for lateral in np.linspace(-.3, .3, 13)*scene.height:
        line = hit+lateral*left(downhill)
        nearby = surface[abs((surface[:, :2]-line)@left(downhill)) < radius]
        if len(nearby) < 10:
            continue
        rise = np.linalg.norm(scene.goal-scene.cube)*.28*gain
        upper = np.percentile(nearby[:, 2], 98)-.5*radius*np.linalg.norm(grad)
        for loss in (0., .2*radius, .5*radius):
            height = radius+min(rise, upper)-loss
            xy = line-downhill*(height-z0)/np.linalg.norm(grad)
            contact = xy+radius*grad/np.sqrt(1+grad@grad)
            if (cv2.pointPolygonTest(hull, tuple(contact), True) >= .25*radius
                    and np.min(np.linalg.norm(surface[:, :2]-contact, axis=1)) <= radius):
                options.append((2*abs(lateral)+abs(height-radius-rise), xy, height))
    if not options:
        raise NeedObservation('no supported release intersects cube')
    _, xy, height = min(options, key=lambda x: x[0])
    return xy, height, downhill


@fresh
def in_hand(arm, t):
    q = measure(arm.frame, 'ball')
    q = q[np.linalg.norm(q-arm.frame.tcp[:3], axis=1) < 1.6*t.radius]
    if len(q) < 8:
        raise NeedObservation('ball hidden in hand')
    center, radius = sphere(q)
    if abs(radius-t.radius) > .003:
        raise NeedObservation('ball fit inconsistent')
    center[2] -= arm.scene.table
    return center


def ball(arm, t, gain):
    xy, height, downhill = release(arm.scene, t, gain)
    yaw = wrap(angle(downhill), np.pi)
    hover = max(.225, height+.1)
    if arm.loaded:
        arm.go(arm.xyz[:2], hover, yaw, speed=.015)
        in_hand(arm, t)
    else:
        arm.grasp(t.grip, t.radius, yaw, hover, lift_speed=.012)
    arm.go(xy, hover)
    arm.go(xy, height+.027)
    arm.go(xy, height+.003, speed=.006, settle=5)
    # Correct the loaded wrist's static sag from the ball itself. Keep the
    # fingers transverse to the direction of rolling through release.
    target = np.r_[xy, height+.001]
    command = target.copy()
    for i in range(14):
        arm.held()
        center = in_hand(arm, t)
        error = target-center
        if np.linalg.norm(error) < .0007 and i > 3:
            break
        command += .42*error
        command = target+np.clip(command-target, -.01, .01)
        arm.tick(command[:2], command[2], yaw)
    print('release', target, center, arm.xyz)
    if np.linalg.norm(error) > .006:
        raise NeedObservation('release off line')
    arm.clamp(1)
    arm.attempted = True
    arm.go(xy, hover)


def shaft(frame, s, aim):
    p = measure(frame, 'wood')
    h = p[:, 2]-s.table
    rods = clusters(p[(h > .18*s.height) & (h < 2*s.height)], 18)
    if not rods:
        raise NeedObservation('cue hidden')
    pivot = s.tool('cue').pivot
    p = min(rods, key=lambda q: np.min(np.linalg.norm(q[:, :2]-pivot, axis=1)))
    u = axis(p)
    return u if u@aim > 0 else -u


@fresh
def observed_shaft(arm, aim):
    return shaft(arm.frame, arm.scene, aim)


def cue(arm, t, gain):
    s = arm.scene
    # Rotate about the measured guide first, then slide axially through it.
    aim = unit(s.cube-(.5*s.height+.007)*s.travel-t.pivot)
    delta = wrap(angle(aim)-angle(t.u))
    yaw = wrap(angle(t.u)+delta/2, np.pi)-delta/2
    z = .82*t.height
    if not arm.loaded:
        arm.go(t.grip, z+.11, yaw)
        arm.go(t.grip, z, speed=.007, settle=4)
        arm.clamp(-1)
    arm.held()
    radius = np.linalg.norm(t.pivot-t.grip)
    start = wrap(angle(observed_shaft(arm, aim))-angle(t.u))
    for a in np.linspace(start, delta, 1+int(np.ceil(abs(delta-start)/.012)))[1:]:
        xy = t.pivot-radius*direction(angle(t.u)+a)
        arm.tick(xy, z, yaw+a)
    target = t.pivot-radius*aim
    arm.go(target, z, yaw+delta, speed=.004, settle=4)
    for _ in range(5):
        u = observed_shaft(arm, aim)
        err = wrap(angle(aim)-angle(u))
        if abs(err) < .005:
            break
        delta += np.clip(err, -.05, .05)
        target = t.pivot-radius*direction(angle(t.u)+delta)
        arm.go(target, z, yaw+delta, speed=.003, settle=4)
    arm.held()
    gap = (s.cube-arm.xyz[:2])@aim-t.length-.5*s.height
    # Leave space to accelerate before first contact.
    draw = np.clip(.85*s.height-gap, 0., .35*s.height)
    if draw > .002:
        arm.go(target-aim*draw, z, speed=.004, settle=4)
    err = wrap(angle(aim)-angle(observed_shaft(arm, aim)))
    if abs(err)*t.length > .42*s.height:
        raise NeedObservation('cue alignment lost')
    # Never repeat a strike into the old target after impact or occlusion.
    pos, _ = cube(arm)
    if np.linalg.norm(pos-s.cube) > .12*s.height:
        arm.wait(2)
        pos, _ = cube(arm)
        if np.linalg.norm(pos-s.cube) > .12*s.height:
            if arm.attempted:
                return
            s.cube, s.travel = pos, unit(s.goal-pos)
            raise NeedObservation('retarget cue after cube shift')
    gap = (pos-arm.xyz[:2])@aim-t.length-.5*s.height
    print('cue', arm.xyz, 'angle error', err)
    strike(arm, aim, gap, gain)


def impact(arm, kind, memory):
    s = arm.scene
    tool = s.tool(kind)
    gain = memory.get('gain', 1.)
    try:
        if not arm.attempted or (kind == 'cue' and np.linalg.norm(cube(arm)[0]-s.cube) < .12*s.height):
            (ball if kind == 'ball' else cue)(arm, tool, gain)
    except NeedObservation:
        if not arm.attempted or np.linalg.norm(cube(arm)[0]-s.cube) < .2*s.height:
            raise
    if kind == 'cue':
        pos, _ = cube(arm)
        if np.linalg.norm(pos-s.cube) < .12*s.height and arm.remaining > 15:
            raise NeedObservation('no cue contact yet')
    # Observe coasting and any native trial transition. Only transfer an energy
    # correction to the next trial, never an object location.
    dt = arm.frame.control_dt
    samples = []
    window = max(3, round(.25/dt))
    budget = arm.frame.max_steps-arm.frame.ref.step if arm.frame.max_steps else round(10/dt)
    for i in range(budget):
        try:
            pos, _ = cube(arm)
            samples.append(pos)
        except NeedObservation:
            samples.clear()
        if len(samples) >= window:
            tail = np.array(samples[-window:])
            run = (tail.mean(0)-s.cube)@s.travel
            if run > .25*s.height and np.linalg.norm(np.ptp(tail, axis=0)) < .003:
                ratio = np.linalg.norm(s.goal-s.cube)/run
                power = 1. if kind == 'ball' else .5
                memory['gain'] = np.clip(ratio**power, .55, 1.7)
            elif run > .25*s.height:
                memory.pop('gain', None)
        if arm.trial and i*dt > 4 and 'gain' in memory:
            break
        arm.wait(1)
