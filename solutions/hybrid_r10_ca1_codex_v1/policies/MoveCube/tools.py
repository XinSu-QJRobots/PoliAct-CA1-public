"""Plan free-space approaches; refine tip-to-hand transforms in live RGB-D."""
import numpy as np
from poliact.contracts import NeedObservation
from .motion import fresh
from .vision import angle, clusters, cube_points, cube_pose, direction, left, measure, middle, sphere, unit, wrap


def reach_cost(p, base, yaw):
    r = np.linalg.norm(p-base)
    twist = abs(yaw-angle(p-base))
    return (abs(r-.48) + 10*max(.21-r, r-.73, 0.) + .35*max(twist-2.1, 0.))


def poke_plan(s, t, base, obstacles):
    """Pivot gradually about the contacting tip when one yaw cannot clear the sweep."""
    from scipy.spatial import cKDTree
    tree = cKDTree(obstacles)
    n = 1+int(np.linalg.norm(s.goal-s.cube)/.011)
    path = np.linspace(s.cube-(.68*s.height+t.radius)*s.travel,
                       s.goal-(.5*s.height+t.radius)*s.travel, max(n, 5))
    options = []
    shaft = np.linspace(0., t.length, 32)
    margin = np.where(shaft < .045, .05, np.where(shaft > t.length-t.radius, t.radius, .009))
    for start in angle(s.travel)+np.linspace(-1.45, 1.45, 31):
        for turn in (0., .14, -.14, .28, -.28, .42, -.42):
            a = np.linspace(start, start+turn, len(path))
            u = np.stack([np.cos(a), np.sin(a)], axis=1)
            if (u@s.travel).min() < -.08:
                continue
            hands = path-t.length*u-t.side*np.stack([-u[:, 1], u[:, 0]], axis=1)
            samples = hands[:, None, :]+shaft[None, :, None]*u[:, None, :]
            gap = tree.query(samples, distance_upper_bound=.1)[0]-margin
            radial = np.linalg.norm(hands-base, axis=1)
            # Explicitly penalize penetration and wrist reach, even on a short
            # part of the approach. A single minimum can saturate in clutter.
            penalty = (90*max(.005-gap.min(), 0.) + 120*np.maximum(.01-gap, 0.).mean()
                       + 35*max(.275-radial.min(), radial.max()-.72, 0.))
            for sign in (1, -1):
                y0, y1 = wrap(angle(sign*t.u)), wrap(angle(sign*u[0]))
                cost = penalty+reach_cost(t.grip, base, y0)+reach_cost(hands[0], base, y1)
                cost += reach_cost(hands[-1], base, y1+turn)+.55*abs(turn)
                cost += .06*(abs(y0)+abs(y1-y0))+.1*(1-u[0]@s.travel)
                options.append((cost, y0, y1, sign, u[0], turn))
    return min(options, key=lambda x: x[0])[1:]


def plan(s, t, base):
    # Test the swept volume of the shaft and the wrist against raised props.
    raised = s.obstacles[:, 2] > .26*s.height
    p = s.obstacles[raised, :2]
    r = p-t.grip
    on_tool = (r@t.u > -.04) & (r@t.u < t.length+.04) & (abs(r@left(t.u)) < .046)
    if t.kind == 'hook':
        on_tool |= (abs(r@t.u-t.length) < abs(t.side)*1.25) & (abs(r@left(t.u)-t.side) < abs(t.side)*1.25)
    on_tool &= s.tool_surface[raised] & (s.obstacles[raised, 2] < max(.8*s.height, 2.2*t.radius))
    p = p[~on_tool]
    if t.kind == 'hook':
        angles = angle(-s.travel)+np.linspace(-.14, .14, 7)
    elif t.kind == 'poke':
        return poke_plan(s, t, base, p)
    else:
        angles = s.yaw+np.arange(4)*np.pi/2
    options = []
    for a in angles:
        u = direction(a)
        if t.kind == 'scoop':
            start = s.cube-u*(t.length+.055)
            finish = start+u*.205
        else:
            offset = (t.length*u+t.side*left(u))
            lead = .039
            start = s.cube-offset-lead*s.travel
            finish = s.goal-offset
        clearance = .1
        if len(p):
            for xy in np.linspace(start, finish, 2+int(np.linalg.norm(finish-start)/.012)):
                r = p-xy
                if t.kind == 'hook':
                    # The bent end occupies a rectangle extending back from
                    # the distal crossbar along both sides of the opening.
                    extent = abs(t.side)
                    longitudinal = np.maximum(abs(r@u-t.length+.5*extent)-.5*extent, 0.)
                    lateral = np.maximum(abs(r@left(u)-t.side)-extent, 0.)
                    clearance = min(clearance, np.hypot(longitudinal, lateral).min()-.007)
                along = np.clip(r@u, 0, t.length)
                wide = .045 if t.kind == 'scoop' else t.radius
                margin = np.where(along < .05, .048, np.where(along > t.length-.07, wide, .014))
                clearance = min(clearance, np.min(np.linalg.norm(r-along[:, None]*u, axis=1)-margin))
        for sign in (1, -1):
            y0 = wrap(angle(sign*t.u))
            y1 = wrap(angle(sign*u))
            cost = reach_cost(t.grip, base, y0)+reach_cost(start, base, y1)+reach_cost(finish, base, y1)
            cost += .06*(abs(y0)+abs(y1-y0)) + 12*max(.013-clearance, 0.)
            if t.kind == 'hook':
                cost += 1.2*abs(wrap(a-angle(-s.travel)))
            if t.kind == 'scoop':
                cost += reach_cost(s.goal-u*(t.length+.05), base, y1)
            options.append((cost, y0, y1, sign, u, 0.))
    return min(options, key=lambda x: x[0])[1:]


@fresh
def cube(arm, expected=None):
    s = arm.scene
    q = cube_points(arm.frame, s)
    q[:, 2] -= s.table
    q = q[(q[:, 2] > .002) & (q[:, 2] < max(2*s.height, arm.xyz[2]+.06))]
    if expected is None:
        expected = getattr(arm, 'last_cube', s.cube)
    candidates = []
    for part in clusters(q):
        center, _, top, side = cube_pose(part)
        if .58*s.height < side < 1.45*s.height:
            score = np.linalg.norm(center-expected)+abs(side-s.height)
            candidates.append((score, center, top))
    candidates.sort(key=lambda x: x[0])
    if not candidates:
        arm.pending_cubes = []
        raise NeedObservation('unclear cube surface')
    if len(candidates) > 1 and candidates[1][0]-candidates[0][0] < .12*s.height:
        # Re-observe close associations. Average the evidence of candidates
        # which persist spatially, and require the winner in the current view.
        before = getattr(arm, 'pending_cubes', [])
        arm.pending_cubes = candidates
        if not before:
            raise NeedObservation('confirm cube identity')
        def evidence(item):
            old = min(before, key=lambda x: np.linalg.norm(x[1]-item[1]))
            distance = np.linalg.norm(old[1]-item[1])
            return item[0]+old[0]+distance, item[0], np.linalg.norm(s.goal-item[1])
        candidates.sort(key=evidence)
    arm.pending_cubes = []
    _, center, top = candidates[0]
    arm.last_cube = center
    return center, top


@fresh
def head(arm, t, u):
    # Restrict the search in the measured hand frame. Fit the actual working
    # end, including any shift during closure or transport.
    q = measure(arm.frame, 'head')
    q[:, 2] -= arm.scene.table
    basis = np.stack([u, left(u)], axis=1)
    uv = (q[:, :2]-arm.xyz[:2])@basis
    width = .076 if t.kind == 'hook' else .049
    use = (abs(uv[:, 0]-t.length) < (.09 if t.kind == 'scoop' else .058)) & (abs(uv[:, 1]-t.side) < width)
    use &= (q[:, 2] > .0005) & (abs(q[:, 2]-arm.xyz[2]) < .075)
    q, uv = q[use], uv[use]
    if len(q) < 8:
        raise NeedObservation('tool end hidden')
    if t.kind == 'poke':
        pos, r = sphere(q)
        if abs(r-t.radius) > .006:
            raise NeedObservation('unclear stick tip')
        return pos[:2], pos[2]-r
    if np.ptp(uv[:, 1]) < arm.scene.height:
        raise NeedObservation('incomplete head')
    tip = uv[:, 0].max()
    side = middle(uv)[1]
    if t.kind == 'hook':
        tip -= .005
        side += np.sign(t.side)*.006
    return arm.xyz[:2]+basis@[tip, side], np.percentile(q[:, 2], 8)


def approach(arm, t, u, yaw, pitch, center):
    offset = t.length*u+t.side*left(u)
    arm.go(center-offset, arm.xyz[2], yaw, pitch, speed=.012, turn=.038)
    arm.go(center-offset, .089, speed=.009, settle=4)
    for _ in range(2):
        tip, low = head(arm, t, u)
        if np.linalg.norm(tip-center) < .002:
            break
        arm.go(arm.xyz[:2]+center-tip, arm.xyz[2], speed=.005, settle=3)
    arm.held()
    return arm.xyz[2]-head(arm, t, u)[1]


def slide(arm, t, u, yaw, turn):
    s = arm.scene
    d = s.travel
    hook = t.kind == 'hook'
    lead = .039 if hook else .68*s.height+t.radius
    center = s.cube-lead*d
    depth = approach(arm, t, u, yaw, 0., center)
    z = np.clip(depth+.007, .017, .038)
    # Set down with enough clearance for the square to enter the hook.
    arm.go(arm.xyz[:2], .054, speed=.006)
    tip, low = head(arm, t, u)
    arm.go(arm.xyz[:2]+center-tip, z, speed=.004, settle=3)
    print(t.kind, 'alignment', center, head(arm, t, u), arm.xyz)
    for _ in range(55):
        arm.held()
        pos, _ = cube(arm)
        remaining = s.goal-pos
        if np.linalg.norm(remaining) < .007 or remaining@d < .002:
            break
        tip, low = head(arm, t, u)
        advance = np.clip(remaining@d, .002, .009)
        if hook:
            transverse = np.clip((s.goal-pos)@left(d), -.002, .002)
        else:
            # Approach the face on the line through the measured centre to the goal.
            target = pos-unit(remaining)*(.5*s.height+t.radius)
            transverse = np.clip((target-tip)@left(d), -.004, .004)
        step = advance*d+transverse*left(d)
        if low > .011:
            z = max(.016, z-.002)
        aim = yaw
        if turn:
            progress = np.clip((tip+step-center)@d/(np.linalg.norm(s.goal-s.cube)+.18*s.height), 0., 1.)
            aim = yaw + progress*turn
            delta = wrap(aim-arm.frame.tcp[5])
            lever = tip-arm.xyz[:2]
            step += (1.-np.cos(delta))*lever-np.sin(delta)*left(lever)
            u = direction(aim)*np.sign(u@direction(aim))
        arm.go(arm.xyz[:2]+step, z, aim, speed=.003, tol=.0016, settle=1)
    if not hook:
        arm.go(arm.xyz[:2]-.045*d, z, speed=.005)
    arm.go(arm.xyz[:2], .105, speed=.006)
    arm.wait(24)


def scoop(arm, t, u, yaw, sign):
    s = arm.scene
    lip = s.cube-.046*u
    pitch = sign*.15
    depth = approach(arm, t, u, yaw, pitch, lip)
    z = np.clip(depth-.003, .03, .055)
    arm.go(arm.xyz[:2], z, speed=.005, settle=4)
    # Continue under the cube until its centre has crossed the leading edge.
    loaded = False
    for _ in range(28):
        arm.held()
        pos, top = cube(arm)
        edge, low = head(arm, t, u)
        sep = (pos-edge)@u
        if sep < -.009 and top > s.height+.001:
            loaded = True
            break
        correction = np.clip((pos-edge)@left(u), -.003, .003)
        if low > .004:
            z = max(z-.001, .029)
        step = .009*u+correction*left(u)
        arm.go(arm.xyz[:2]+step, z, speed=.010, settle=0)
    print('scoop', loaded, 'lip separation', sep, 'cube top', top, 'tcp', arm.xyz)
    if not loaded and sep > .004:
        raise NeedObservation('tray empty')
    # Level while lifting and retain a slight rearward tilt during transport.
    arm.go(arm.xyz[:2], z+.037, pitch=-sign*.045, speed=.003, turn=.012)
    pour(arm, t, u, sign)


def pour(arm, t, u, sign):
    s = arm.scene

    def payload():
        arm.held()
        expected = arm.xyz[:2]+t.length*u
        pos, top = cube(arm, expected)
        if (top < max(s.height+.018, arm.xyz[2]-.015)
                or np.linalg.norm(pos-expected) > 1.6*s.height):
            raise NeedObservation('cube no longer in tray')
        return pos
    payload()
    arm.go(arm.xyz[:2], .19, speed=.006)
    destination = s.goal-u*(t.length+.05)
    arm.go(destination, .19, speed=.007)
    payload()
    arm.go(destination, .094, speed=.005)
    pos = payload()
    target = arm.xyz[:2]+s.goal-pos-.057*u
    arm.go(target, .096, speed=.004)
    payload()
    arm.go(target, .104, pitch=sign*.40, speed=.003, turn=.012)
    arm.wait(16)
    # A perched cube may need a second tilt to clear the lip.
    pos, top = cube(arm, s.goal)
    if top > 1.55*s.height and np.linalg.norm(pos-arm.xyz[:2]-t.length*u) < 1.6*s.height:
        arm.held()
        arm.go(target, .13, pitch=sign*.57, speed=.003, turn=.012)
    arm.wait(14)


def manipulate(arm, kind):
    t = arm.scene.tool(kind)
    # Panda home configuration places the hand 55 cm forward of the base.
    s = arm.scene
    base = arm.home[:2]-np.array([.55, 0.])
    if arm.loaded:
        # Preserve attachment on a corrective pass. Reacquire the actual cube
        # after clearing the view instead of reusing the initial stroke.
        sign = arm.tool_sign
        current = sign*direction(arm.frame.tcp[5])
        if kind == 'scoop':
            pos, top = cube(arm)
            if top > s.height+.02 and np.linalg.norm(pos-arm.xyz[:2]-t.length*current) < 1.6*s.height:
                arm.go(arm.xyz[:2], .16, pitch=-sign*.045, speed=.004)
                pour(arm, t, current, sign)
                return
        arm.go(arm.xyz[:2], .235, pitch=0., speed=.008)
        arm.held()
        pos, top = cube(arm)
        if top > 1.5*s.height or np.linalg.norm(s.goal-pos) < .28*s.height:
            arm.wait(15)
            return
        s.cube = pos
        s.travel = unit(s.goal-pos)
        _, _, _, u, turn = plan(s, t, base)
        y1 = wrap(angle(sign*u))
        y0 = arm.yaw
    else:
        y0, y1, sign, u, turn = plan(s, t, base)
        arm.tool_sign = sign
        arm.grasp(t.grip, .019 if kind == 'scoop' else .016, y0, .245)
    print(kind, t.grip, 'length', t.length, 'yaw', y0, y1, 'sweep', turn)
    if abs(y1-y0) > np.pi:
        arm.go(arm.xyz[:2], arm.xyz[2], (y1+y0)/2, turn=.038)
    if kind == 'scoop':
        scoop(arm, t, u, y1, sign)
    else:
        slide(arm, t, u, y1, turn)
