"""Continuous route imitation with a rigid drawing stick."""
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.runtime import EpisodeContext
from poliact.contracts import NeedObservation, EpisodeEnded
from .scene import observe, cloud
from .route import strokes
from .posture import plan

ACTION_SPACE = 'joint_servo'


def state(ctx):
    return ctx.current.tcp[[0, 1, 2, 5, 4]]


def wrap(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


def command(ctx, pose):
    x, y, z, yaw, pitch = pose
    ctx.act([x, y, z, -np.pi, pitch, wrap(yaw), 0])


def follow(ctx, poses, speed, turn, contact=None):
    """Rate limit translation and rotation together, slowing if the arm lags."""
    points = np.vstack((state(ctx), poses))
    points[:, 3] = np.unwrap(points[:, 3])
    delta = np.diff(points, axis=0)
    ticks = np.maximum(np.linalg.norm(delta[:, :3], axis=1) / speed,
                       np.linalg.norm(delta[:, 3:], axis=1) / turn)
    times = np.r_[0., np.cumsum(ticks)]
    duration = times[-1]
    progress = 0.
    target = points[0]
    settling = 0
    for _ in range(int(duration * 2) + 14):
        error = state(ctx) - target
        error[3] = wrap(error[3])
        distance = np.linalg.norm(error[:3])
        rotation = np.linalg.norm(error[3:])
        if progress == duration and rotation < .03:
            if distance < .002:
                return
            # Give the servo time to settle before accepting residual error.
            # A compliant contact can leave the TCP short of its setpoint
            # even after a measured activation.
            settling += 1
            if contact is not None and settling >= 4 and distance < contact.radius:
                anchor = tip_xy(contact, target[[0, 1, 3]])
                if active(ctx.current, anchor, contact):
                    return
        if max(distance / speed, rotation / turn) < 2.5:
            progress = min(progress + 1., duration)
            target = np.array([np.interp(progress, times, x) for x in points.T])
        command(ctx, target)
    raise NeedObservation('Unable to track a safe drawing pose')


def active(obs, anchor, row):
    for camera in obs.cameras.values():
        r, g, b = camera.rgb.astype(float).transpose(2, 0, 1)
        contrast = (r - np.maximum(g, b)) / np.maximum(r + g + b, 1.)
        p = cloud(camera)
        distance = np.linalg.norm(p[..., :2] - anchor, axis=2)
        elevation = p[..., 2] - row.floor
        near = distance < row.pitch * .16
        surface = abs(elevation) < row.pitch * .25
        # Wood can be strongly red under warm lighting. Estimate its
        # chromaticity locally, allowing red on raised markers regardless
        # of the green-blue balance of the illuminant.
        support = (distance < row.pitch * .45) & (abs(elevation) <= .002)
        baseline = np.median(contrast[support]) if support.any() else 0.
        red = (contrast > .13) & ((elevation > .002) | (contrast > baseline + .08))
        block = (red & near & surface).astype(int)
        if np.any(block[1:, 1:] + block[1:, :-1] + block[:-1, 1:] + block[:-1, :-1] >= 3):
            return True
    return False


def at_height(path, z):
    return np.insert(path, 2, z, axis=1)


def change_view(ctx, attempt):
    # A vertical retreat first when low. At clearance translate the wrist
    # by a camera baseline for parallax, keeping the measured orientation.
    obs = ctx.current
    support = ctx.perception.estimate_support(obs)
    wrist = obs.cameras['wrist'].camera_to_world[:3, 3]
    baseline = wrist - obs.tcp[:3]
    target = state(ctx)
    if support is None or target[2] - support['center'][2] < 2*np.linalg.norm(baseline):
        target[2] += np.linalg.norm(baseline)
    else:
        target[:2] -= baseline[:2] * (1 if attempt == 1 else -2)
    follow(ctx, target, .012, .05)


def register(ctx):
    demo = ctx.demo_frames
    if len(demo) < 3:
        raise NeedObservation('Insufficient route observations')
    # Favor overhead and temporally separated views first, then fill in
    # every intervening frame if visibility is intermittent. Cache geometry
    # so changing the live view does not repeat the whole video analysis.
    samples = np.linspace(0, len(demo)-1, 10, dtype=int)
    order = dict.fromkeys([0, 1, *samples, *range(len(demo))])
    sources = {}
    for attempt in range(3):
        if attempt:
            change_view(ctx, attempt)
        try:
            live = observe(ctx, ctx.current)
        except NeedObservation:
            continue
        for i in order:
            if i not in sources:
                try:
                    sources[i] = observe(ctx, demo[i])
                except NeedObservation:
                    sources[i] = None
            source = sources[i]
            if source is None:
                continue
            try:
                height, curves = strokes(demo, source)
                shift = live.match(source, [p.index for p in curves])
                for curve in curves:
                    curve.index += shift
                return live, (height, curves)
            except NeedObservation:
                continue
    raise NeedObservation('Could not establish the two measured frames')


def tip_xy(live, pose):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return pose[:2] + np.array([[c, -s], [s, c]]) @ live.tip[:2]


def begin(ctx, live, start, z, lower_limit):
    anchor = tip_xy(live, start[0])
    if np.linalg.norm(state(ctx)[:2] - anchor) > live.pitch * .15 or not active(ctx.current, anchor, live):
        hover = max(z, live.top - live.tip[2]) + .04
        follow(ctx, at_height(start, hover), .014, .065)
        follow(ctx, at_height(start, z), .006, .055, contact=live)
    # Only probe vertically at onset. Never lower through the calculated
    # camera clearance, even when activation feedback is delayed.
    contact = max(lower_limit, z - .003)
    for adjustment in range(5):
        if adjustment and z > lower_limit:
            z = max(lower_limit, z-.002)
            follow(ctx, at_height(start, z), .003, .055)
        for _ in range(max(1, round(.2 / ctx.current.control_dt))):
            if active(ctx.current, anchor, live):
                return z
            command(ctx, at_height(start, z)[0])
    if active(ctx.current, anchor, live):
        return z
    # A mark under the attachment can be invisible. Return to the measured
    # demonstration contact height and require pose convergence there.
    follow(ctx, at_height(start, contact), .003, .055)
    return contact


def settle(ctx, live, pose, z, reserve=0):
    # The tip can cover an active mark. Once drawing height is established,
    # conserve the contact pose and continue along the measured route even
    # when this particular color cue is unavailable.
    anchor = tip_xy(live, pose[0])
    for _ in range(max(1, round(.7 / ctx.current.control_dt))):
        obs = ctx.current
        if obs.max_steps and obs.max_steps - obs.ref.step <= reserve:
            return
        if active(obs, anchor, live):
            return
        command(ctx, at_height(pose, z)[0])


def marker_center(obs, live, anchor):
    # Use all elevated marker surface samples, independently of any red
    # fleck. Exclude the tool, the support and nearby pillars.
    centers = []
    tcp = obs.tcp
    end = tcp[:3] + Rotation.from_euler('z', tcp[5]).apply(live.tip)
    mount = tcp[:3] + Rotation.from_euler('xyz', tcp[3:]).apply([0., 0., -live.mount])
    shaft = mount - end
    for camera in obs.cameras.values():
        p = cloud(camera)
        height = p[..., 2] - live.floor
        near = np.linalg.norm(p[..., :2] - anchor, axis=2) < .24 * live.pitch
        points = p[near & (height > .003) & (height < .2*live.pitch)]
        u = np.clip((points-end) @ shaft / max(shaft @ shaft, 1e-9), 0., 1.)
        radial = np.linalg.norm(points-end-np.outer(u, shaft), axis=1)
        points = points[radial > live.radius + .002, :2]
        if len(points) >= 6:
            centers.append(np.median(points, axis=0))
    if centers:
        return np.median(centers, axis=0)


def finish(ctx, live, path, z):
    # The simulator alone certifies completion. If the last mark did not
    # end the episode, remeasure it after backing up a short way along the
    # same stroke, then approach the measured center at drawing height.
    anchor = tip_xy(live, path[-1])
    for attempt in range(2):
        if ctx.current.terminal:
            return
        dist = np.linalg.norm(path[:, :2] - path[-1, :2], axis=1)
        i = np.argmin(abs(dist - (attempt+1)*live.radius))
        follow(ctx, at_height(path[i:i+1], z), .003, .05)
        center = marker_center(ctx.current, live, anchor)
        target = path[-1:].copy()
        if center is not None:
            target[0, :2] += center - anchor
        follow(ctx, at_height(target, z), .003, .05)
        ctx.hold(max(1, round(.3 / ctx.current.control_dt)))


def execute(ctx):
    row, (height, curves) = register(ctx)
    # Vertical offsets are measured independently of row scale.
    live, paths, z, over, low_hand, gap = plan(ctx.current, row, curves, row.floor + height)
    lower_limit = z - np.clip(gap-.001, 0., .005)
    z = begin(ctx, live, paths[0][:1], z+.003, lower_limit)
    speed = .004 if low_hand else .005
    # Budget the remaining travel and turn time before waiting for cues.
    ticks = []
    last = paths[0][0, 2]
    for path in paths:
        delta = np.diff(path, axis=0)
        travel = np.maximum(np.linalg.norm(delta[:, :2], axis=1) / speed,
                            abs(delta[:, 2]) / .04).sum()
        unwind = abs(wrap(last - path[0, 2])) / .04
        ticks.append(travel + unwind)
        last = path[-1, 2]
    reserve = sum(ticks)
    for path, cost in zip(paths, ticks):
        # Unwind above the same dot, clearing the caps with the palm.
        # A direct reversal needs no lift or wrist reset.
        if abs(wrap(state(ctx)[3] - path[0, 2])) > .08:
            previous = state(ctx)
            previous[2] = max(z, over)
            follow(ctx, previous, .008, .075)
            follow(ctx, at_height(path[:1], previous[2]), .008, .075)
            follow(ctx, at_height(path[:1], z), .008, .075, contact=live)
            settle(ctx, live, path[:1], z, reserve)
        follow(ctx, at_height(path, z), speed, .04, contact=live)
        reserve -= cost
        settle(ctx, live, path[-1:], z, reserve)
    finish(ctx, live, paths[-1], z)


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    try:
        with ctx.control_deadline(ctx.current.max_steps or None):
            execute(ctx)
    except EpisodeEnded:
        pass
    except NeedObservation as exc:
        return {'summary': ctx.summary(), 'stopped': str(exc)}
    return {'summary': ctx.summary()}
