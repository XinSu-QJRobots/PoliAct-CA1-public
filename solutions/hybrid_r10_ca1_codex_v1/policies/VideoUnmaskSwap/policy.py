"""Observe the shuffle, then lift each requested hood vertically in place."""
import numpy as np
from poliact.runtime import EpisodeContext
from poliact.perception.geometry import top_down
from poliact.contracts import EpisodeEnded, NeedObservation
from .memory import Memory
from .vision import Shape, angle_delta

ACTION_SPACE = 'joint_servo'
OPEN, CLOSE = 1, -1


def move(ctx, xy, z, yaw, grip=OPEN, step=.025):
    pose = np.r_[xy, z, top_down(yaw)]
    ctx.move(pose[:3], pose[3:], gripper=grip, max_step_m=step,
             tolerance_m=.004, rotation_tolerance_rad=.04, max_ticks=75)
    return pose


def maintain(ctx, pose, grip, ticks):
    for _ in range(ticks):
        ctx.act(np.r_[pose, grip])


def choose(mem, candidates, frame, tried, costs=None):
    ready = [t for t in candidates if mem.settled(frame.control_dt, t)]
    # Only rank equally eligible, currently observed hoods. A stale choice
    # made before the shuffle stopped can be occluded by the preceding lift.
    def rank(t):
        travel = np.linalg.norm(t.face.xy - frame.tcp[:2])
        return tried.count(t), (costs[t] if costs else 0.), travel + mem.shape.side*(1-t.face.quality)
    return min(ready, key=rank, default=None)


def wait_for_rest(ctx, mem, candidates, tried, seconds, costs):
    dt = ctx.current.control_dt
    limit = min(int(seconds/dt), (ctx.current.max_steps-ctx.current.ref.step)//3)
    for _ in range(limit):
        track = choose(mem, candidates, ctx.current, tried, costs)
        if track is not None:
            return track
        ctx.hold(1, gripper=OPEN)
    return None


def aligned(track, xy, tolerance):
    return (track.face is not None and track.face.quality > .45 and
            np.linalg.norm(track.face.xy-xy) < tolerance)


def clear_descent(mem, track, xy, yaw):
    """Check the swept open fingers against adjacent measured bosses."""
    s = mem.shape.side
    half = mem.shape.opening/2
    c, d = np.cos(yaw), np.sin(yaw)
    for t in mem.tracks:
        if t is track or not t.covered:
            continue
        delta = (t.face.xy if t.face else t.xy) - xy
        # Expand the gripper envelope by the other square's circumradius.
        # Include pad thickness, and allow for the wider skirt in motion.
        along, across = np.abs(np.array([[c, d], [-d, c]]) @ delta)
        extent = s/np.sqrt(2) + .015
        if along < extent and across < half + extent:
            return False
        if np.linalg.norm(delta) < half + 1.6*s and not t.stationary(5, .1*s, False):
            return False
    return True


def pinch_yaw(mem, track, retry):
    """Both pairs of opposing square edges can support the same pinch."""
    yaw = track.yaw
    perpendicular = yaw - np.copysign(np.pi/2, yaw)
    choices = [yaw, perpendicular] if not retry else [perpendicular, yaw]
    return next((a for a in choices if clear_descent(mem, track, track.face.xy, a)), None)


def descend(ctx, mem, track, xy, yaw, z):
    # Re-evaluate the swept volume on each tick of the final open approach.
    pose = np.r_[xy, z, top_down(yaw)]
    dwell = 0
    for _ in range(40):
        if not clear_descent(mem, track, xy, yaw):
            return None
        if not aligned(track, xy, .25*mem.shape.side):
            return None
        if dwell >= 3:
            return pose
        goal = pose.copy()
        goal[2] = max(z, ctx.current.tcp[2] - .009)
        ctx.act(np.r_[goal, OPEN])
        dwell = dwell + 1 if abs(ctx.current.tcp[2]-z) < .004 else 0
    return None


def pickup(ctx, mem, candidates, last, vantage, costs=None):
    shape = mem.shape
    s = shape.side
    hover = shape.top + 3*s
    tried, empty = [], []
    # Reserve a distinct try for each eligible hood plus two recoveries.
    for attempt in range(len(candidates) + 2):
        if attempt or all(t.face is None for t in candidates):
            # Retract vertically before a wider scan. The observer keeps
            # following other covers throughout this move and every lift.
            tcp = ctx.current.tcp
            if tcp[2] < hover - .005:
                move(ctx, tcp[:2], hover, tcp[-1], step=.018)
            move(ctx, vantage[:2], vantage[2], vantage[-1])
        track = wait_for_rest(ctx, mem, candidates, tried, 10 if attempt == 0 else 2, costs)
        if track is None:
            continue
        yaw = pinch_yaw(mem, track, tried.count(track) % 2)
        tried.append(track)
        if yaw is None:
            continue
        xy = track.face.xy
        ctx.log('approach', color=track.color, xy=xy.tolist(), yaw=float(yaw))
        move(ctx, xy, hover, yaw)
        if not aligned(track, xy, .4*s):
            continue
        face = track.face
        yaw += angle_delta(face.yaw, yaw)
        if not clear_descent(mem, track, face.xy, yaw):
            continue
        pose = move(ctx, face.xy, face.z + .85*s, yaw, step=.018)
        maintain(ctx, pose, OPEN, 2)
        if not aligned(track, face.xy, .16*s) or not track.stationary(4, .12*s, True):
            continue
        close = track.face
        yaw += angle_delta(close.yaw, yaw)
        xy = close.xy
        # Pinch the upper tier. Bound the insertion by a Panda pad length
        # so a wide boss cannot command a correspondingly deep descent.
        z = close.z - min(.010, (.22 + .04*empty.count(track))*s)
        pose = descend(ctx, mem, track, xy, yaw, z)
        if pose is None or not track.stationary(4, .14*s, True):
            continue
        mem.carried = track
        maintain(ctx, pose, CLOSE, 9)
        width = np.sum(ctx.current.fingers_m)
        if width < .55*s:
            maintain(ctx, pose, OPEN, 6)
            mem.carried = None
            empty.append(track)
            if empty.count(track) >= 2:
                candidates = [t for t in candidates if t is not track]
                if not candidates:
                    break
            continue
        if width > 1.3*s:
            maintain(ctx, pose, OPEN, 6)
            mem.carried = None
            track.history.clear()
            continue
        start = len(ctx.exec_frames)
        raised = move(ctx, xy, hover, yaw, CLOSE, step=.014)
        maintain(ctx, raised, CLOSE, 4)
        if np.sum(ctx.current.fingers_m) < .55*s:
            # Distinguish an immediate slip from a possibly completed reveal
            # using the measured rise while the fingers still held the boss.
            rise = max((f.tcp[2]-z for f in ctx.exec_frames[start:]
                        if np.sum(f.fingers_m) >= .55*s), default=0.)
            track.history.clear()
            mem.carried = None
            maintain(ctx, raised, OPEN, 6)
            if rise >= hover-z-.004 and not last:
                # The held traversal reached the commanded reveal height.
                return track
            # Incomplete traversal. Give other eligible covers priority and
            # require a new stationary face before trying this one again.
            if rise < shape.cube:
                empty.append(track)
            continue
        if not last:
            down = move(ctx, xy, z + .004, yaw, CLOSE, step=.013)
            maintain(ctx, down, CLOSE, 2)
            maintain(ctx, down, OPEN, 8)
            # Use measured opening instead of timing the release once.
            # Continue opening through transient stalls before retracting.
            for _ in range(max(8, int(1/ctx.current.control_dt))):
                if np.sum(ctx.current.fingers_m) >= .9*shape.opening:
                    break
                maintain(ctx, down, OPEN, 1)
            if np.sum(ctx.current.fingers_m) < .9*shape.opening:
                raise NeedObservation('Persistent release obstruction')
            track.history.clear()
            mem.carried = None
            move(ctx, xy, hover, yaw, step=.021)
        return track
    raise NeedObservation('No stable confirmed grasp')


def recover_role(ctx, mem, done, role, future, vantage):
    """Spend only spare control ticks on getting a better color census."""
    # Allow for approach, descent, pinch and reveal plus the longer
    # lift-return cycles ahead. This is a soft reserve for optional scans,
    # never a prerequisite for attempting a measured pickup.
    dt = ctx.current.control_dt
    reserve = int(np.ceil((6. + 8.*len(future))/dt))

    def spare():
        return max(0, ctx.current.max_steps - ctx.current.ref.step - reserve)

    def supported():
        return [t for t in mem.tracks if t not in done and t.color == role and t.covered]

    # Reuse the observations accumulated during preceding lifts. No view
    # change is needed if the whole population is already in sight.
    if done and spare() >= 75 and any(t.face is None for t in mem.tracks):
        move(ctx, vantage[:2], vantage[2], vantage[-1])
    limit = min(spare(), int(6/dt))
    for tick in range(limit+1):
        mem.by_elimination()
        known = supported()
        if known:
            return known, None
        if tick == limit or (mem.tracks and all(mem.settled(dt,t) for t in mem.tracks if t not in done)):
            break
        ctx.hold(1, gripper=OPEN)

    # Color uncertainty can remain even when separate covers are clear.
    # Reserve only the multiplicity required for later roles. Keep pending
    # tracks in the ranking in case they reappear during the settling wait.
    candidates = [t for t in mem.tracks if t not in done]
    if not candidates:
        raise NeedObservation('No remaining cover for the current role')
    costs = {}
    for t in candidates:
        supply = sum(u.color == t.color for u in candidates)
        costs[t] = mem.residual_cost(t, role) + (2. if supply <= future.count(t.color) else 0.)
    ctx.log('residual_color', requested=role, candidates=len(candidates))
    return candidates, costs


def execute(ctx):
    # Preserve any live motion while retrying a depth-degraded first view.
    frames = [ctx.current]
    for _ in range(max(1, int(1/ctx.current.control_dt))):
        try:
            shape = Shape.measure(ctx.current)
            break
        except NeedObservation:
            ctx.hold(1, gripper=OPEN)
            frames.append(ctx.current)
    else:
        raise NeedObservation('No supported boss plane')
    mem = Memory(ctx.demo_frames, frames[0], shape)
    for frame in frames[1:]:
        mem.advance(frame)
    ctx.log('binding', colors=mem.colors, labels=[t.color for t in mem.tracks])
    vantage = ctx.current.tcp.copy()
    unsubscribe = ctx.register_observer(mem.advance)
    try:
        done = set()
        roles = mem.roles()
        for index, role in enumerate(roles):
            costs = None
            candidates = [t for t in mem.tracks if t.color == role and t not in done and t.covered]
            if not candidates:
                candidates, costs = recover_role(ctx, mem, done, role, roles[index+1:], vantage)
            lifted = pickup(ctx, mem, candidates, index+1 == len(roles), vantage, costs)
            done.add(lifted)
    finally:
        unsubscribe()


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    try:
        with ctx.control_deadline(ctx.current.max_steps):
            execute(ctx)
    except EpisodeEnded:
        pass
    except NeedObservation as exc:
        ctx.log('stop', reason=str(exc))
    return {'summary': ctx.summary()}
