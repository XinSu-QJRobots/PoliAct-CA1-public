"""Finger sweep and vertical placement checks."""
import numpy as np
from .vision import cloud


def axes(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s], [-s, c]])


def margin(xy, yaw, target, memory, horizon=0.):
    """Separating axes for pad sweeps and the cube, in either direction.

    For a time window, also test the convex sweep of each moving neighbor.
    Velocities only veto actions. They never supply a contact position.
    """
    hand = axes(yaw)
    inner, outer = .5*target.side - .004, .057
    pads = [(.5*(inner+outer)*sign, np.array([.014, .5*(outer-inner)])) for sign in (-1, 1)]
    boxes = pads + [(0., np.full(2, .5*target.side))]
    obstacles = []
    for s in memory.tracks:
        if s is target:
            continue
        travel = s.velocity * horizon if s.seen and np.linalg.norm(s.velocity) > .025 else np.zeros(2)
        obstacles.append((s.cube.xy, axes(s.cube.yaw), s.side/2, travel))
    table = memory.table
    if table.button is not None:
        cap = table.button[2] - table.base
        obstacles.append((table.button[:2], np.eye(2), cap*(1.2 if inner < .5*cap else .67), np.zeros(2)))
    gap = np.inf
    for pos, frame, radius, travel in obstacles:
        length = np.linalg.norm(travel)
        if np.linalg.norm(pos - xy) > outer + 2*radius + .025 + length:
            continue
        normals = np.vstack((hand, frame))
        if length:
            normals = np.vstack((normals, [travel[1]/length, -travel[0]/length]))
        extent = abs(normals @ frame.T).sum(axis=1)*radius + .5*abs(normals @ travel)
        for offset, half in boxes:
            delta = pos + travel/2 - xy - offset*hand[1]
            space = abs(normals @ delta) - extent - abs(normals @ hand.T) @ half
            gap = min(gap, np.max(space))
    return gap


def stance(target, memory, tcp):
    choices = []
    a = target.cube.yaw
    for yaw in (a, a - np.copysign(np.pi/2, a)):
        gap = margin(target.cube.xy, yaw, target, memory)
        if gap > .002:
            cost = max(0., .014-gap)/target.side + .12*abs(yaw - tcp[5]) + .12*abs(yaw)
            choices.append((cost, yaw))
    return min(choices) if choices else None


def free_support(obs, xy, memory, target, yaw=None, full=False):
    """Check measured floor inside the oriented footprint, below the hand."""
    base = memory.table.base
    h = target.side
    frame = axes(target.cube.yaw if yaw is None else yaw)
    ceiling = min(max(memory.table.heights) + .005, obs.tcp[2] - base - .78*h)
    floor = 0
    coverage = np.zeros((4, 4))
    for c in obs.cameras.values():
        p = cloud(c)
        z = p[..., 2] - base
        near = (z > -.005) & (z < ceiling)
        local = (p[near, :2] - xy) @ frame.T
        inside = np.max(abs(local), axis=1) < .5*h
        heights = z[near][inside]
        if np.count_nonzero(heights > .006) >= 4:
            return False
        supported = np.abs(heights) < .004
        floor += np.count_nonzero(supported)
        if full:
            coverage += np.histogram2d(*(local[inside][supported] / h).T, bins=4,
                                       range=[[-.5, .5], [-.5, .5]])[0]
    return floor >= 10 and (not full or bool(coverage.all()))


def nearby_support(obs, origin, memory, target, yaw, horizon):
    """Find a fully measured nearby patch if the original site stays occupied."""
    p = cloud(obs.cameras['front'])
    xy = p[abs(p[..., 2]-memory.table.base) < .003, :2]
    dist = np.linalg.norm(xy - origin, axis=1)
    samples = xy[(dist > target.side) & (dist < 3*target.side)][::8]
    for k in np.argsort(np.linalg.norm(samples - origin, axis=1)):
        site = samples[k]
        if margin(site, yaw, target, memory, horizon) > .01 and free_support(obs, site, memory, target, yaw, full=True):
            return site
    return None
