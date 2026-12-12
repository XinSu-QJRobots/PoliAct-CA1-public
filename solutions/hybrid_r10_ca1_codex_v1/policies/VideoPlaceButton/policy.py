"""Recall the named placement and execute a measured pick and place."""
import numpy as np
from poliact.runtime import EpisodeContext
from poliact.control import grasp, inspect_workspace, place, release_recovery
from poliact.contracts import EpisodeEnded, NeedObservation, SkillStatus
from poliact.perception.geometry import top_down

from .memory import instruction, resolve
from .vision import clearance_yaw, measure_cube, measure_layout

ACTION_SPACE = 'joint_servo'


def plan(ctx, request, detailed=False):
    obs = ctx.current
    plane = ctx.perception.estimate_support(obs)
    if plane is None:
        raise NeedObservation('No support plane')
    cube = measure_cube(obs, request[0], float(plane['center'][2]))
    layout = measure_layout(obs, cube)
    site, recall = resolve(ctx.demo_frames, cube, layout, request, detailed=detailed)
    target = np.r_[layout.positions[site], layout.support + layout.relief]
    yaw = clearance_yaw(obs, cube, target)
    ctx.log('recall', **recall, cube=cube.xy.tolist(), yaw=yaw, destination=target.tolist())
    return cube, target, yaw, recall, layout.radius


def in_grasp_band(obs, cube):
    return .35 * cube.side < obs.fingers_m.sum() < min(1.25 * cube.side, .075)


def recheck_delivery(ctx, cube, target, radius, lift):
    """Probe attachment by lifting under maintained closure. Reacquire the site."""
    ctx.hold(3, gripper=-1)
    if not in_grasp_band(ctx.current, cube):
        return None
    width = ctx.current.fingers_m.sum()
    xyz = ctx.current.tcp[:3].copy()
    rpy = top_down(ctx.current.tcp[5])
    xyz[2] = max(xyz[2] + cube.side / 2, cube.support + cube.side + lift)
    ctx.move(xyz, rpy, gripper=-1)
    # A short displacement gives an early match. Otherwise use the pickup
    # viewpoint for confirmation, returning to the first if visibility is lost.
    poses = [xyz, np.r_[cube.xy, xyz[2]], xyz]
    first_error = np.inf
    for view, pose in enumerate(poses):
        if view == 2 and not np.isfinite(first_error):
            break
        if view:
            ctx.move(pose, rpy, gripper=-1)
        gap = ctx.current.fingers_m.sum()
        if not in_grasp_band(ctx.current, cube) or abs(gap - width) > .25 * cube.side:
            return None
        try:
            fresh = measure_layout(ctx.current, cube)
        except ValueError:
            continue
        distance = np.linalg.norm(fresh.positions - target[:2], axis=1)
        if view == 0 and distance.min() >= radius / 2:
            first_error = distance.min()
            continue
        if view == 1 and distance.min() > first_error:
            # A different visible ring can survive partial occlusion of the
            # best candidate. Reacquire from the better viewpoint for contact.
            continue
        # With an isotropic displacement prior the nearest measured surface
        # is the most likely destination, even beyond the early-match radius.
        return np.r_[fresh.positions[distance.argmin()], fresh.support + fresh.relief]
    return None


def transfer(ctx, cube, target, yaw, radius):
    # Clear adjacent cubes with a full cube height to spare in transit.
    lift = max(.07, 2 * cube.side)
    try:
        result = grasp(ctx, cube.geometry, yaw=yaw, source_support_z=cube.support,
                       contact_depth_m=cube.side / 2, lift_m=lift)
        if result.status == SkillStatus.VERIFIED:
            result = place(ctx, target, hover_m=lift, retreat_m=max(.08, lift))
        reason = result.reason
    except NeedObservation as miss:
        reason = str(miss)
    if not in_grasp_band(ctx.current, cube):
        return reason
    # The grasp skill may have stopped before registering a held object. Use
    # the physical probe and a fresh target measurement in either failure phase.
    fresh = recheck_delivery(ctx, cube, target, radius, lift)
    if fresh is None:
        return reason
    rpy = top_down(ctx.current.tcp[5])
    release = fresh + np.array([0., 0., .65 * cube.side])
    ctx.move(release + [0., 0., lift], rpy, gripper=-1)
    if in_grasp_band(ctx.current, cube):
        ctx.move(release, rpy, gripper=-1, max_step_m=.006)
        release_recovery(ctx, retreat_m=.08)
    return reason


def run_episode(sim, reset_packet):
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    request = instruction(ctx.current.goal)
    report = {}
    try:
        with ctx.control_deadline(ctx.current.max_steps - 1):
            for attempt in range(2):
                # A new observation does not consume a manipulation attempt.
                for look in range(2):
                    try:
                        cube, target, yaw, recall, radius = plan(ctx, request, bool(attempt or look))
                        break
                    except (ValueError, NeedObservation) as miss:
                        if look:
                            return dict(report, reason=str(miss))
                        ctx.hold(3, gripper=1)
                report = dict(recall=recall, yaw=yaw, target=target.tolist())
                reason = transfer(ctx, cube, target, yaw, radius)
                # Native success interrupts the skill. On a nonterminal miss, clear
                # the empty hand, then reacquire both endpoints independently.
                if in_grasp_band(ctx.current, cube):
                    return dict(report, reason=reason)
                if ctx.held is not None:
                    release_recovery(ctx, retreat_m=.08)
                reserve = int(np.ceil(9.0 / ctx.current.control_dt))
                if attempt or ctx.current.steps_left <= reserve:
                    return dict(report, reason=reason)
                inspect_workspace(ctx, step_reserve=reserve)
    except (EpisodeEnded, NeedObservation) as end:
        return dict(report, reason=str(end))
    return report
