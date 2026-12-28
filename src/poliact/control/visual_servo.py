"""Wrist-camera feedback and bounded world-pose motions for an ee_pose context."""
from __future__ import annotations

from contextlib import suppress
from typing import Any, Callable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import Camera, NeedObservation, Observation, SkillResult, SkillStatus, vector
from ..perception.geometry import top_down, unit
from ..perception.rgb_geometry import triangulate_views_robust


def wrist_pixel_to_world_delta(camera: Camera, du_px: float, dv_px: float, depth_est_m: float) -> np.ndarray:
    """Map an image displacement at fixed optical depth to a world displacement."""
    if not np.isfinite(depth_est_m) or depth_est_m <= 0:
        raise ValueError("Estimated optical depth must be positive")
    optical = np.linalg.solve(camera.intrinsics, [du_px, dv_px, 0.0])
    return camera.camera_to_world[:3, :3] @ (depth_est_m * optical)


def _result(ctx: Any, start: int, status: SkillStatus, reason: str, **data: Any) -> SkillResult:
    return SkillResult(status, reason, steps_used=ctx.current.ref.step - start, data=data)


def _rise_to_clearance(
    ctx: Any, z: float, rpy: Any = None, *, gripper: int, max_step_m: float = 0.025, tolerance_m: float = 0.006,
) -> None:
    rise = z - ctx.current.tcp[2]
    if rise <= 1e-6:
        return
    # Split the rise evenly so a short final step isn't lost inside the tolerance.
    step = rise / np.ceil(rise / max_step_m)
    ctx.move([*ctx.current.tcp[:2], z], rpy, gripper=gripper, max_step_m=step, tolerance_m=tolerance_m)
    if ctx.current.tcp[2] < z - 1e-6:
        # A biased actuator can still stop low. Keep the entire tolerance band above clearance.
        ctx.move([*ctx.current.tcp[:2], z + tolerance_m], rpy, gripper=gripper,
                 max_step_m=max_step_m, tolerance_m=tolerance_m)


def safe_transit_move(
    ctx: Any,
    target_xyz: Any,
    rpy: Any = None,
    *,
    clearance_z_m: float | None = None,
    gripper: int = 0,
    max_step_m: float = 0.025,
    tolerance_m: float = 0.008,
) -> SkillResult:
    """Rise, translate at clearance, then lower. Report remaining distance to the target."""
    start = ctx.current.ref.step
    target = vector(target_xyz, 3)
    pose = ctx.current.tcp.copy()
    orientation = pose[3:] if rpy is None else vector(rpy, 3)
    if clearance_z_m is not None and not np.isfinite(clearance_z_m):
        raise ValueError("Clearance height must be finite")
    if not np.isfinite([max_step_m, tolerance_m]).all() or min(max_step_m, tolerance_m) <= 0:
        raise ValueError("Transit step and tolerance must be finite and positive")
    safe_z = max(pose[2], target[2], float(clearance_z_m) if clearance_z_m is not None else -np.inf)
    options = dict(gripper=gripper, max_step_m=max_step_m, tolerance_m=tolerance_m)
    try:
        if safe_z - pose[2] > tolerance_m:
            _rise_to_clearance(ctx, safe_z, orientation, **options)
            safe_z = max(safe_z, ctx.current.tcp[2])
        if np.linalg.norm(target[:2] - ctx.current.tcp[:2]) > tolerance_m:
            ctx.move([*target[:2], safe_z], orientation, **options)
        ctx.move(target, orientation, **options)
    except NeedObservation as exc:
        return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "transit_interrupted",
                       pose_delta_m=float(np.linalg.norm(ctx.current.tcp[:3] - target)), error=str(exc))
    return _result(ctx, start, SkillStatus.VERIFIED, "transit_completed",
                   pose_delta_m=float(np.linalg.norm(ctx.current.tcp[:3] - target)))


def wrist_parallax_localize(
    ctx: Any,
    detect_uv_fn: Callable[[Observation], tuple[float, float] | None],
    *,
    offsets_xy_m: Sequence[tuple[float, float]] = ((0.0, 0.0), (0.06, 0.0), (-0.06, 0.0)),
    rpy: Any = None,
    gripper: int = 1,
    include_front_uv: tuple[float, float] | None = None,
    max_reproj_px: float = 8.0,
    min_parallax_deg: float = 3.0,
    settle_ticks: int = 2,
) -> SkillResult:
    """Collect calibrated rays at offsets from one hover pose, skipping missed views."""
    if settle_ticks < 0 or len(offsets_xy_m) == 0:
        raise ValueError("Expected nonnegative settling time and at least one offset")
    start = ctx.current.ref.step
    anchor = ctx.current.tcp[:3].copy()
    orientation = ctx.current.tcp[3:].copy() if rpy is None else vector(rpy, 3)
    cams, uvs = [], []
    if include_front_uv is not None and "front" in ctx.current.cameras:
        cams.append(ctx.current.cameras["front"])
        uvs.append(include_front_uv)
    for dx, dy in offsets_xy_m:
        try:
            ctx.move(anchor + [dx, dy, 0.0], orientation, gripper=gripper)
            if settle_ticks:
                ctx.hold(settle_ticks, gripper)
        except NeedObservation:
            continue
        camera = ctx.current.cameras.get("wrist")
        if camera is None:
            continue
        uv = detect_uv_fn(ctx.current)
        if uv is None:
            continue
        try:
            pixel = vector(uv, 2)
        except (TypeError, ValueError):
            continue
        cams.append(camera)
        uvs.append(tuple(pixel))
    if len(cams) < 2:
        return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "insufficient_views", num_views=len(cams))
    try:
        xyz, rms, reproj, inliers = triangulate_views_robust(
            cams, uvs, max_reproj_px=max_reproj_px, min_parallax_deg=min_parallax_deg,
        )
    except ValueError as exc:
        return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "triangulation_rejected",
                       num_views=len(cams), detail=str(exc))
    return _result(ctx, start, SkillStatus.VERIFIED, "parallax_localized",
                   xyz=xyz.tolist(), rms_m=rms, reproj_px=reproj, inliers=inliers, num_views=len(cams))


def wrist_ibvs_align(
    ctx: Any,
    detect_uv_fn: Callable[[Observation], tuple[float, float] | None],
    *,
    target_uv: tuple[float, float] | None = None,
    depth_est_m: float = 0.22,
    gain: float = 0.65,
    tol_px: float = 10.0,
    max_iters: int = 14,
    max_step_xy_m: float = 0.035,
    gripper: int = 1,
    camera_name: str = "wrist",
) -> SkillResult:
    """Center a stationary target using fresh wrist feedback and fixed-height XY steps."""
    if gain <= 0 or tol_px < 0 or max_iters < 0 or max_step_xy_m <= 0:
        raise ValueError("Invalid visual servo limits")
    start = ctx.current.ref.step
    for iteration in range(max_iters + 1):
        obs = ctx.current
        camera = obs.cameras.get(camera_name)
        if camera is None:
            return _result(ctx, start, SkillStatus.NEEDS_OBSERVATION, "camera_unavailable")
        uv = detect_uv_fn(obs)
        if uv is None:
            return _result(ctx, start, SkillStatus.NEEDS_OBSERVATION, "target_not_visible")
        target = camera.intrinsics[:2, 2] if target_uv is None else target_uv
        error = vector(uv, 2) - target
        residual = float(np.linalg.norm(error))
        if residual <= tol_px:
            return _result(ctx, start, SkillStatus.VERIFIED, "aligned", error_px=residual)
        if iteration == max_iters:
            break
        # Move the camera toward the target. Its apparent motion has the opposite sign.
        xy = gain * wrist_pixel_to_world_delta(camera, *error, depth_est_m)[:2]
        scale = min(1.0, max_step_xy_m / max(np.linalg.norm(xy), 1e-12))
        ctx.act(np.r_[obs.tcp[:2] + scale * xy, obs.tcp[2:], gripper])
    return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "alignment_limit", error_px=residual)


def descend_until_contact(
    ctx: Any,
    z_floor_m: float,
    *,
    rpy: Any = None,
    gripper: int = 1,
    step_z_m: float = 0.012,
    stall_tol_m: float = 0.002,
    stall_count: int = 3,
    max_steps: int = 40,
) -> SkillResult:
    """Descend one command at a time, counting consecutive stalls in measured Z."""
    if step_z_m <= 0 or stall_tol_m < 0 or stall_count < 1 or max_steps < 0:
        raise ValueError("Invalid descent limits")
    start = ctx.current.ref.step
    xy = ctx.current.tcp[:2].copy()
    orientation = ctx.current.tcp[3:].copy() if rpy is None else vector(rpy, 3)
    stalled = 0
    z = float(ctx.current.tcp[2])
    for _ in range(max_steps):
        if z <= z_floor_m + 1e-6:
            break
        goal = max(z_floor_m, z - step_z_m)
        ctx.act(np.r_[xy, goal, orientation, gripper])
        if ctx.current.feedback.get("action_error"):
            raise NeedObservation("Motion error during guarded descent")
        measured = float(ctx.current.tcp[2])
        stalled = stalled + 1 if measured > goal + 1e-6 and z - measured <= stall_tol_m else 0
        z = measured
        if stalled >= stall_count and z > z_floor_m + 1e-6:
            return _result(ctx, start, SkillStatus.VERIFIED, "contact_stall", z_m=z)
    if z <= z_floor_m + 1e-6:
        return _result(ctx, start, SkillStatus.VERIFIED, "floor_reached", z_m=z)
    return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "descent_limit", z_m=z)


def _hover(
    ctx: Any,
    point: np.ndarray,
    hover_z_m: float,
    yaw: float | None,
    gripper: int,
    detect_uv_fn: Callable[[Observation], tuple[float, float] | None] | None,
    ibvs_kwargs: dict[str, Any] | None,
    transit_z_m: float | None = None,
) -> SkillResult | None:
    start = ctx.current.ref.step
    rpy = top_down(ctx.current.tcp[5] if yaw is None else yaw)
    height = point[2] + hover_z_m
    if transit_z_m is not None:
        if not np.isfinite(transit_z_m):
            raise ValueError("Clearance height must be finite")
        _rise_to_clearance(ctx, max(height, float(transit_z_m)), rpy, gripper=gripper)
        if ctx.current.tcp[2] > height:
            ctx.move([*point[:2], ctx.current.tcp[2]], rpy, gripper=gripper)
    elif ctx.current.tcp[2] < height:
        ctx.move([*ctx.current.tcp[:2], height], rpy, gripper=gripper)
    ctx.move([*point[:2], height], rpy, gripper=gripper, tolerance_m=0.006)
    if detect_uv_fn is not None:
        options = dict(ibvs_kwargs or {}, gripper=gripper)
        alignment = wrist_ibvs_align(ctx, detect_uv_fn, **options)
        if not alignment.verified:
            alignment.steps_used = ctx.current.ref.step - start
            return alignment
    return None


def grasp_rgb_target(
    ctx: Any,
    approx_xyz: Any,
    *,
    detect_uv_fn: Callable[[Observation], tuple[float, float] | None] | None = None,
    hover_z_m: float = 0.14,
    grasp_z_m: float | None = None,
    lift_z_m: float = 0.18,
    yaw: float | None = None,
    yaw_candidates: Sequence[float] | None = None,
    safe_transit_z_m: float | None = None,
    close_ticks: int = 15,
    ibvs_kwargs: dict[str, Any] | None = None,
) -> SkillResult:
    """Hover above the grasp height, align, descend and verify finger width after lifting."""
    if ctx.held is not None:
        raise NeedObservation("Hand already holds or may hold an object")
    start = ctx.current.ref.step
    point = vector(approx_xyz, 3)
    if grasp_z_m is not None:
        point[2] = grasp_z_m
    angles = [yaw] if yaw_candidates is None else [float(a) for a in yaw_candidates]
    if not angles:
        raise ValueError("Expected at least one candidate yaw")
    clearance = point[2] + hover_z_m
    if safe_transit_z_m is not None:
        clearance = max(clearance, safe_transit_z_m)
    for attempt, angle in enumerate(angles, 1):
        try:
            result = _hover(ctx, point, hover_z_m, angle, 1, detect_uv_fn, ibvs_kwargs, safe_transit_z_m)
            if result is None:
                result = descend_until_contact(ctx, point[2])
                if result.verified:
                    result = _close_and_lift(ctx, point, close_ticks, lift_z_m)
        except NeedObservation as exc:
            if yaw_candidates is None:
                raise
            result = _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "grasp_interrupted", error=str(exc))

        if result.verified or (yaw_candidates is None and result.reason != "grasp_not_proven"):
            break
        try:
            ctx.hold(6, 1)
        except NeedObservation as exc:
            result.data["open_error"] = str(exc)
        ctx.held = None
        if yaw_candidates is None:
            break
        result.status = SkillStatus.RECOVERABLE_FAILURE
        with suppress(NeedObservation):
            _rise_to_clearance(ctx, clearance, gripper=1)
    result.steps_used = ctx.current.ref.step - start
    if yaw_candidates is not None:
        result.data.update(attempts=attempt, tried_yaws=angles[:attempt])
    return result


def _close_and_lift(ctx: Any, point: np.ndarray, close_ticks: int, lift_z_m: float) -> SkillResult:
    start = ctx.current.ref.step
    ctx.hold(close_ticks, -1)
    contact = ctx.current.tcp[:3].copy()
    ctx.held = {"id": "rgb_target", "state": "uncertain"}
    ctx.move(contact + [0, 0, lift_z_m], gripper=-1, max_step_m=0.012)
    fingers = ctx.current.fingers_m
    width = float(np.mean(np.abs(fingers))) if len(fingers) else 0.0
    lift = float(ctx.current.tcp[2] - contact[2])
    cfg = ctx.judgment.config
    if not (cfg.finger_closed_m < width < cfg.finger_open_m and lift >= cfg.lift_m):
        return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "grasp_not_proven", finger_m=width, lift_m=lift)
    dz = float(point[2] - contact[2])
    ctx.held.update(state="verified", offset=[0.0, 0.0, dz], bottom_offset=dz, source_tcp_z=float(contact[2]))
    return _result(ctx, start, SkillStatus.VERIFIED, "finger_lift_verified", finger_m=width, lift_m=lift)


def place_rgb_target(
    ctx: Any,
    target_xyz: Any,
    *,
    detect_uv_fn: Callable[[Observation], tuple[float, float] | None] | None = None,
    hover_z_m: float = 0.16,
    place_z_m: float | None = None,
    retreat_z_m: float = 0.18,
    yaw: float | None = None,
    open_ticks: int = 12,
    ibvs_kwargs: dict[str, Any] | None = None,
    guarded_descent: bool = False,
    transit_z_m: float | None = None,
    descent_step_z_m: float = 0.012,
    stall_count: int = 3,
) -> SkillResult:
    """Align above the release height, lower vertically, open, then retreat vertically."""
    start = ctx.current.ref.step
    point = vector(target_xyz, 3)
    if place_z_m is not None:
        point[2] = place_z_m
    failure = _hover(ctx, point, hover_z_m, yaw, -1, detect_uv_fn, ibvs_kwargs, transit_z_m)
    if failure is not None:
        return failure
    if guarded_descent:
        rpy = top_down(ctx.current.tcp[5] if yaw is None else yaw)
        descent = descend_until_contact(ctx, point[2], rpy=rpy, gripper=-1,
                                        step_z_m=descent_step_z_m, stall_count=stall_count)
        if not descent.verified:
            descent.steps_used = ctx.current.ref.step - start
            return descent
    else:
        ctx.move([*ctx.current.tcp[:2], point[2]], gripper=-1, max_step_m=0.01, tolerance_m=0.006)
    release = ctx.current.tcp[:3].copy()
    if ctx.held is not None:
        ctx.held["state"] = "release_unverified"
    ctx.hold(open_ticks, 1)
    ctx.move(release + [0, 0, retreat_z_m], gripper=1, max_step_m=0.012)
    verdict = ctx.judgment.released(ctx.current, None, point[2], release_tcp_z=release[2])
    if not verdict.accepted:
        return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, verdict.reason, **verdict.measurements)
    ctx.held = None
    return _result(ctx, start, SkillStatus.VERIFIED, verdict.reason, **verdict.measurements)


def horizontal_insert_and_retreat(
    ctx: Any,
    entry_xyz: Any,
    insert_axis_world: Any,
    insert_dist_m: float,
    *,
    rpy: Any = None,
    gripper_insert: int = -1,
    open_ticks: int = 14,
    micro_lift_m: float = 0.015,
    retreat_dist_m: float | None = None,
    step_m: float = 0.014,
    stall_tol_m: float = 0.002,
    stall_count: int = 3,
) -> SkillResult:
    """Advance to distance or contact, verify release, then withdraw along the entry axis."""
    if (not np.isfinite([insert_dist_m, step_m, micro_lift_m, stall_tol_m]).all()
            or insert_dist_m <= 0 or step_m <= 0 or open_ticks < 0 or stall_count < 1
            or micro_lift_m < 0 or stall_tol_m < 0):
        raise ValueError("Invalid insertion limits")
    if retreat_dist_m is not None and (not np.isfinite(retreat_dist_m) or retreat_dist_m < 0):
        raise ValueError("Retreat distance must be finite and nonnegative")
    start = ctx.current.ref.step
    axis = unit(vector(insert_axis_world, 3))
    entry = vector(entry_xyz, 3)
    orientation = ctx.current.tcp[3:].copy() if rpy is None else vector(rpy, 3)

    def travel(origin: np.ndarray, direction: np.ndarray, distance: float, grip: int) -> float:
        progress = 0.0
        stalled = 0
        while distance - progress > 1e-6 and stalled < stall_count:
            goal = origin + min(distance, progress + step_m) * direction
            ctx.act(np.r_[goal, orientation, grip])
            if ctx.current.feedback.get("action_error"):
                raise NeedObservation("Motion error during axial move")
            measured = float((ctx.current.tcp[:3] - origin) @ direction)
            stalled = stalled + 1 if measured - progress <= stall_tol_m else 0
            progress = measured
        return max(0.0, progress)

    try:
        ctx.move(entry, orientation, gripper=gripper_insert)
    except NeedObservation as exc:
        return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "entry_unreachable", error=str(exc))
    try:
        advance = travel(ctx.current.tcp[:3].copy(), axis, insert_dist_m, gripper_insert)
        if open_ticks:
            ctx.hold(open_ticks, 1)
    except NeedObservation as exc:
        return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "insert_interrupted", error=str(exc))
    fingers = ctx.current.fingers_m
    width = float(np.mean(np.abs(fingers))) if len(fingers) else 0.0
    if len(fingers) and width <= ctx.judgment.config.finger_closed_m:
        return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "release_fingers_not_open",
                       finger_m=width, advance_m=advance)
    ctx.held = None
    if micro_lift_m > 0:
        with suppress(NeedObservation):
            ctx.move(ctx.current.tcp[:3] + [0, 0, micro_lift_m], orientation,
                     gripper=1, max_step_m=0.01, tolerance_m=0.006)
    retreat = float(retreat_dist_m) if retreat_dist_m is not None else advance + 0.04
    origin = ctx.current.tcp[:3].copy()
    try:
        withdrawn = travel(origin, -axis, retreat, 1)
    except NeedObservation as exc:
        withdrawn = max(0.0, float((origin - ctx.current.tcp[:3]) @ axis))
        return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "retreat_stalled",
                       advance_m=advance, retreat_m=withdrawn, finger_m=width, error=str(exc))
    if withdrawn < 0.5 * retreat:
        return _result(ctx, start, SkillStatus.RECOVERABLE_FAILURE, "retreat_stalled",
                       advance_m=advance, retreat_m=withdrawn, finger_m=width)
    return _result(ctx, start, SkillStatus.VERIFIED, "insert_and_retreat_completed",
                   advance_m=advance, retreat_m=withdrawn, finger_m=width)


def tilt_pour_cycle(
    ctx: Any,
    *,
    tilt_rad: float = 1.05,
    tilt_axis: str = "x",
    hold_tilt_ticks: int = 8,
    upright_hold_ticks: int = 10,
    num_pours: int = 2,
    max_rot_step_rad: float = 0.10,
    gripper: int = -1,
    pose_tol_rad: float = 0.12,
) -> SkillResult:
    """Retrace a local-axis SO(3) arc and verify both endpoints within the pose tolerance."""
    if tilt_axis not in ("x", "y", "z") or max_rot_step_rad <= 0 or num_pours < 1:
        raise ValueError("Invalid tilt axis, step or pour count")
    if min(hold_tilt_ticks, upright_hold_ticks) < 0:
        raise ValueError("Hold times must be nonnegative")
    if not np.isfinite(pose_tol_rad) or pose_tol_rad < 0:
        raise ValueError("Pose tolerance must be finite and nonnegative")
    start = ctx.current.ref.step
    pose = ctx.current.tcp.copy()
    upright = Rotation.from_euler("xyz", pose[3:])
    steps = max(1, int(np.ceil(abs(tilt_rad) / max_rot_step_rad)))
    angles = np.linspace(0.0, tilt_rad, steps + 1)[1:]
    rotations = upright * Rotation.from_euler(tilt_axis, angles[:, None])
    arc = rotations.as_euler("xyz")
    for _ in range(num_pours):
        for rpy in arc:
            ctx.act(np.r_[pose[:3], rpy, gripper])
        for _ in range(hold_tilt_ticks):
            ctx.act(np.r_[pose[:3], arc[-1], gripper])
        tilt_error = (rotations[-1].inv() * Rotation.from_euler("xyz", ctx.current.tcp[3:])).magnitude()
        for rpy in reversed(arc[:-1]):
            ctx.act(np.r_[pose[:3], rpy, gripper])
        ctx.act(np.r_[pose, gripper])
        for _ in range(upright_hold_ticks):
            ctx.act(np.r_[pose, gripper])
        return_error = (upright.inv() * Rotation.from_euler("xyz", ctx.current.tcp[3:])).magnitude()
        if max(tilt_error, return_error) > pose_tol_rad:
            return _result(
                ctx, start, SkillStatus.RECOVERABLE_FAILURE, "pour_pose_not_reached",
                tilt_error_rad=float(tilt_error), upright_error_rad=float(return_error),
            )
    return _result(ctx, start, SkillStatus.VERIFIED, "pour_cycle_completed", num_pours=num_pours)


def linear_pull_push(
    ctx: Any,
    start_xyz: Any,
    axis_world: Any,
    distance_m: float,
    *,
    rpy: Any = None,
    gripper: int = -1,
    step_m: float = 0.015,
    settle_ticks: int = 4,
    tolerance_m: float = 0.008,
) -> SkillResult:
    """Follow a signed segment along a normalized world axis within the waypoint tolerance."""
    if step_m <= 0 or settle_ticks < 0:
        raise ValueError("Invalid step or settling time")
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError("Position tolerance must be finite and positive")
    start = ctx.current.ref.step
    origin, axis = vector(start_xyz, 3), unit(vector(axis_world, 3))
    orientation = ctx.current.tcp[3:].copy() if rpy is None else vector(rpy, 3)
    steps = int(np.ceil(abs(distance_m) / step_m))
    for offset in np.linspace(0.0, distance_m, steps + 1):
        ctx.move(origin + offset * axis, orientation, gripper=gripper, max_step_m=step_m, tolerance_m=tolerance_m)
    if settle_ticks:
        ctx.hold(settle_ticks, gripper)
    return _result(ctx, start, SkillStatus.VERIFIED, "linear_motion_completed", distance_m=distance_m)
