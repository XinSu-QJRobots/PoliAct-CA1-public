"""Press both measured controls, follow the hoods and uncover in request order."""
import math

import numpy as np
from poliact.contracts import EpisodeEnded
from poliact.control import press_contact
from poliact.perception.geometry import top_down
from poliact.runtime import EpisodeContext

from .motion import Scene, wrap
from .vision import cloud, reveal, colors_in_order, color_error
from scipy.optimize import linear_sum_assignment

ACTION_SPACE = 'joint_servo'
LAST_PRESS = 179


def merge_reveal(memory, current, floor, point):
    """Prefer fresh patches, keeping only disjoint initial measurements."""
    return current + [old for old in memory if all(
        math.dist(point(old)[:2], point(new)[:2]) > max(point(old)[2], point(new)[2]) - floor
        for new in current)]


def bind(ctx):
    """Preserve complementary views during the short, stationary reveal."""
    order = colors_in_order(ctx.current.goal)
    home = ctx.current.tcp[:3].copy()
    buttons, cubes = [], []
    support = None
    for attempt in range(7):
        if attempt:
            if attempt > 1 and (buttons or cubes):
                # Small lateral baseline for parallax while keeping clearance.
                lateral = ctx.current.cameras['wrist'].camera_to_world[:2, 0]
                ctx.act(np.r_[home[:2] + .035 * lateral, home[2], top_down(), 1.])
            else:
                ctx.hold(1, 1)
        floor, controls, visible = reveal(ctx.current)
        if floor is None:
            continue
        if len(controls) == 2:
            buttons = controls
        elif len(controls) < 2:
            buttons = merge_reveal(buttons, controls, floor, lambda p: p)
        support = floor
        cubes = merge_reveal(cubes, visible, floor, lambda c: c.xyz)
        # Plinth evidence supersedes any earlier cube interpretation of a cap.
        cubes = [c for c in cubes if all(math.dist(c.xyz[:2], b[:2]) >
                 max(c.xyz[2], b[2]) - floor for b in buttons)]
        if len(buttons) != 2 or not cubes or not order:
            continue
        scene = Scene(floor, cubes)
        targets = []
        for color in order:
            matches = [tr for tr in scene.tracks if tr.color == color and tr not in targets]
            if len(matches) != 1:
                break
            targets.append(matches[0])
        if len(targets) == len(order):
            return scene, buttons, targets
    if len(buttons) != 2 or not order or len(cubes) < len(order):
        return None
    # Coarse names can collide. Minimize color error one-to-one across
    # requested roles. For identical colors prefer a shorter reach, then
    # use the wrist's lateral axis for repeatable equal-distance ordering.
    lateral = ctx.current.cameras['wrist'].camera_to_world[:2, 0]
    cubes.sort(key=lambda c: (math.dist(c.xyz, home), float(c.xyz[:2] @ lateral)))
    cost = np.array([[color_error(c, name) for c in cubes] for name in order])
    _, cols = linear_sum_assignment(cost)
    scene = Scene(support, cubes)
    return scene, buttons, [scene.tracks[j] for j in cols]


def cap_sample(obs, button, reference=None):
    """Compare only the interior of the measured resting cap, excluding its base."""
    for cam in obs.cameras.values():
        x, y, z = cloud(cam)
        radius = np.hypot(x - button[0], y - button[1])
        if reference is None:
            # Estimate the inner footprint from the upper plateau itself.
            cap = (radius < .025) & (abs(z - button[2]) < .002)
            if cap.sum() < 6:
                continue
            interior = np.median(radius[cap])
            near = cap & (radius <= interior)
        else:
            height, material, interior = reference
            near = (radius <= interior) & (abs(z - height) < .015)
        rgb = cam.rgb[near].astype(float)
        zz = z[near]
        if reference is not None:
            mask = np.linalg.norm(rgb - material, axis=1) < .09 * np.linalg.norm(material)
            zz, rgb = zz[mask], rgb[mask]
        if len(zz) >= 4:
            return float(np.percentile(zz, 85)), np.median(rgb, axis=0), interior
    return None


def press(ctx, buttons):
    pending = list(range(len(buttons)))
    done = set()
    # A fixed button can be approached again only on a measured miss
    # with clear separation throughout. Preserve its original once latch.
    for turn in range(2 * len(buttons)):
        if not pending or ctx.current.ref.step >= LAST_PRESS:
            break
        index = pending.pop(0)
        button = buttons[index]
        start = len(ctx.exec_frames)
        result = press_contact(ctx, button, deadline_step=LAST_PRESS,
                               button_id=str(index), hover_m=.040,
                               retreat_m=.100, step_m=.04, descent_step_m=.007,
                               contact_hold_ticks=3, overtravel_m=.013)
        if result.status.value == 'terminal':
            return False
        frames = ctx.exec_frames[start:]
        contact = any(math.dist(f.tcp[:2], button[:2]) < .015 and
                      f.tcp[2] <= button[2] + .002 and sum(f.fingers_m) < .01
                      for f in frames)
        if result.status.value != 'verified' and not contact:
            # TCP height alone can miss a real depression. Look for the
            # measured cap material below its resting position in the trace.
            resting = cap_sample(ctx.exec_frames[0], button)
            if resting is not None:
                samples = (cap_sample(f, button, resting) for f in frames
                           if math.dist(f.tcp[:2], button[:2]) < .025
                           and f.tcp[2] < resting[0] + .010 and sum(f.fingers_m) < .01)
                contact = any(sample and sample[0] < resting[0] - .002 for sample in samples)
        if result.status.value == 'verified' or contact:
            done.add(index)
        elif turn < len(buttons) and all(
                f.tcp[2] > button[2] + .002 or math.dist(f.tcp[:2], button[:2]) > .05
                for f in frames):
            pending.append(index)
        if ctx.current.tcp[2] < button[2] + .06 and ctx.current.ref.step < LAST_PRESS:
            with ctx.control_deadline(LAST_PRESS):
                ctx.move(button + [0, 0, .10], top_down(), gripper=-1, max_ticks=20)
    return len(done) == 2


def view(ctx, home):
    ctx.move(home, top_down(), gripper=1, max_step_m=.04, max_ticks=85, tolerance_m=.009)


def close_enough(track, time, window=.20, follow=False):
    """Check spread relative to rest or smooth translation in physical time."""
    if track.ambiguous or track.now is None or track.now.confidence < .74:
        return False
    recent = [(t, s) for t, s in track.measures[-16:] if time - t < window + .03]
    if len(recent) < 3 or time - recent[0][0] < .75 * window:
        return False
    speed = track.velocity(window) if follow else np.zeros(2)
    return all(top.confidence > .62 and math.dist(top.xy + speed * (time - t), track.xy) < .0035
               for t, top in recent)


def advance(ctx, dp, yaw):
    tcp = ctx.current.tcp
    heading = tcp[5] + np.clip(yaw - tcp[5], -.1, .1)
    ctx.act(np.r_[tcp[:3] + dp, top_down(heading), 1.])


def approach(ctx, scene, track, alternate=False):
    """Follow current measurements into an open-jaw standoff before descending."""
    aligned = 0
    reference = None
    for _ in range(min(140, ctx.current.steps_left - 35)):
        if track.ambiguous or track.now is None or track.now.confidence < .55 or track.angle is None:
            return None
        tcp = ctx.current.tcp
        offset = track.xy - tcp[:2]
        distance = np.linalg.norm(offset)
        height = track.now.z + .047 + min(.20, 1.5 * max(0., distance - .024))
        yaw = float(tcp[5] + wrap(track.angle - tcp[5]))
        if alternate:
            if reference is None:
                reference = yaw - math.copysign(math.pi / 2, yaw)
            yaw = reference + wrap(track.angle - reference)
        if abs(yaw) > (1.45 if alternate else 1.14):
            yaw = float(wrap(yaw))
        aligned = aligned + 1 if distance < .007 and track.now.confidence > .75 else 0
        if (distance < .007 and abs(yaw - tcp[5]) < .06 and abs(tcp[2] - height) < .008
                and (aligned >= 5 or close_enough(track, scene.t, follow=True))):
            return yaw
        dp = np.r_[offset, height - tcp[2]]
        advance(ctx, dp * min(1., .038 / max(np.linalg.norm(dp), 1e-6)), yaw)
    return None


def descend(ctx, track, yaw, depth):
    # Re-center on live measurements throughout the descent. A partly
    # cropped edge at fingertip height is used only to verify alignment.
    for tick in range(24):
        s = track.now
        if s is None or track.ambiguous or s.confidence < .50:
            break
        if s.confidence >= .88 or tick == 0:
            contact = np.r_[s.xy, s.z - depth]
            yaw += wrap(s.angle - yaw)
        tcp = ctx.current.tcp
        if math.dist(tcp[:2], s.xy) > .014:
            break
        if abs(tcp[2] - contact[2]) < .003 and math.dist(tcp[:2], s.xy) < .009:
            return contact, yaw
        delta = contact - tcp[:3]
        delta[2] = np.clip(delta[2], -.016, .016)
        advance(ctx, delta, yaw)
    return None


def attached(obs, side, depth):
    gap = sum(obs.fingers_m)
    if not .55 * side < gap < 1.55 * side:
        return False
    x, y, z = cloud(obs.cameras['wrist'])
    near = (x - obs.tcp[0])**2 + (y - obs.tcp[1])**2 < (.30 * side)**2
    return np.count_nonzero(near & (abs(z - obs.tcp[2] - depth) < .009)) >= 12


def pickup(ctx, scene, track, yaw, final):
    side = track.now.side or scene.side
    depth = min(.011, .30 * side)
    grasp = descend(ctx, track, yaw, depth)
    if grasp is None:
        ctx.move(ctx.current.tcp[:3] + [0, 0, .10], top_down(yaw), gripper=1, max_ticks=28)
        return False
    contact, yaw = grasp
    rpy = top_down(yaw)
    ctx.hold(7, -1)
    if not .55 * side < sum(ctx.current.fingers_m) < 1.55 * side:
        ctx.hold(5, 1)
        ctx.move(contact + [0, 0, .1], rpy, gripper=1, max_ticks=28)
        return False
    scene.carrying = track
    lift_start = len(ctx.exec_frames)
    high = contact + [0., 0., .123]
    ctx.move(high, rpy, gripper=-1, max_step_m=.019, tolerance_m=.005, max_ticks=38)
    ctx.hold(4 if final else 2, -1)
    # Allow a fresh look if wrist depth was missing during the hold.
    for _ in range(3):
        if attached(ctx.current, side, depth):
            break
        ctx.hold(1, -1)
    # On a slip, distinguish a short lift from a completed one using
    # the height at which the surface actually moved with the fingers.
    lifted = any(f.tcp[2] >= contact[2] + .10 and attached(f, side, depth)
                 for f in reversed(ctx.exec_frames[lift_start:]))
    empty = sum(ctx.current.fingers_m) < .4 * side
    if not empty:
        ctx.move(contact + [0., 0., .004], rpy, gripper=-1, max_step_m=.018,
                 tolerance_m=.004, max_ticks=35)
    track.released(contact[:2], scene.t)
    scene.carrying = None
    ctx.hold(7, 1)
    ctx.move(high, rpy, gripper=1, max_step_m=.032, max_ticks=28)
    return lifted


def solve(ctx, log):
    home = ctx.current.tcp[:3].copy()
    binding = bind(ctx)
    if binding is None:
        return 'incomplete reveal'
    scene, buttons, targets = binding
    ctx.register_observer(scene.observe)
    if not press(ctx, buttons):
        return 'press incomplete'
    log.append(['pressed', ctx.current.ref.step])
    view(ctx, home)
    # Group stationarity shortens the wait but never locks the tracker.
    for _ in range(min(120, max(0, ctx.current.steps_left - 95 * len(targets)))):
        if all(close_enough(tr, scene.t, .35) for tr in scene.tracks):
            break
        ctx.hold(1, 1)
    for i, track in enumerate(targets):
        for attempt in range(4):
            if ctx.current.steps_left < 45:
                return 'insufficient lift budget'
            final_scan = attempt == 3
            if attempt or track.ambiguous or track.now is None or track.now.confidence < .65:
                vantage = home.copy()
                if attempt >= 2:
                    # Look from either side of the original high view.
                    lateral = ctx.exec_frames[0].cameras['wrist'].camera_to_world[:2, 0]
                    vantage[:2] += (.06 if final_scan else -.06) * lateral
                view(ctx, vantage)
                # Allow a full occlusion interval on the final scan, then
                # use the other equivalent jaw axis if kinematically suitable.
                window = (3. if final_scan else 1.) / ctx.current.control_dt
                for _ in range(min(int(window), ctx.current.steps_left - 40)):
                    ctx.hold(1, 1)
                    if not track.ambiguous and track.now and track.now.confidence > .7:
                        break
            log.append([track.color, ctx.current.ref.step, track.xy.round(3).tolist()])
            yaw = approach(ctx, scene, track, alternate=final_scan)
            if yaw is None:
                continue
            log.append(['grasp', ctx.current.ref.step, track.xy.round(3).tolist(), round(yaw, 3)])
            if pickup(ctx, scene, track, yaw, i == len(targets) - 1):
                break
        else:
            return 'no reliable capture'
    return 'sequence ended'


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    log = []
    try:
        result = solve(ctx, log)
    except EpisodeEnded:
        result = 'terminal'
    return {'result': result, 'events': str(log)}
