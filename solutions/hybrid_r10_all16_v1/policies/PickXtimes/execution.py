"""Closed-loop manipulation primitives for PickXtimes (grasp, dynamic place-retreat, stop button)."""

from __future__ import annotations

from typing import Any

import numpy as np

from poliact.contracts import EpisodeEnded, NeedObservation, SkillResult, SkillStatus
from poliact.control import inspect_workspace, press_contact, release_recovery
from poliact.perception.geometry import top_down

from .motion import TargetMotionTracker
from .perception import CubeEstimate, SceneModel


def _finger_width(obs: Any) -> float:
    return float(np.mean(obs.fingers_m)) if len(obs.fingers_m) else 0.0


def is_physically_holding(ctx: Any) -> bool:
    """Check live proprioception to verify whether the gripper is still holding an object."""
    width = _finger_width(ctx.current)
    cfg = ctx.judgment.config
    max_held_width = max(cfg.finger_open_m + 0.006, 0.034)
    return bool(cfg.finger_closed_m < width < max_held_width)


def _move_fast(
    ctx: Any,
    xyz: np.ndarray,
    rpy: np.ndarray,
    *,
    gripper: int,
    max_step_m: float = 0.025,
    tolerance_m: float = 0.006,
    max_ticks: int = 120,
) -> None:
    ctx.move(
        xyz,
        rpy,
        gripper=gripper,
        max_step_m=max_step_m,
        tolerance_m=tolerance_m,
        max_ticks=max_ticks,
    )


def _open_gripper(ctx: Any, min_ticks: int = 5, max_ticks: int = 9, target_width: float = 0.035) -> None:
    for tick in range(max_ticks):
        ctx.hold(1, 1)
        if tick + 1 >= min_ticks and _finger_width(ctx.current) >= target_width:
            return


def _ensure_empty_hand(ctx: Any, scene: SceneModel) -> None:
    if ctx.held is not None:
        if is_physically_holding(ctx):
            # Lower gently before releasing if we ever must drop an uncertain grasp
            safe_drop_z = scene.support_z + max(0.035, 0.85 * scene.cube_height)
            cur = ctx.current.tcp[:3].copy()
            if cur[2] > safe_drop_z + 0.02:
                _move_fast(ctx, np.array([cur[0], cur[1], safe_drop_z]), top_down(float(ctx.current.tcp[5])), gripper=-1, max_step_m=0.018)
        release_recovery(ctx, retreat_m=0.08, release_ticks=7)
        ctx.held = None
    if _finger_width(ctx.current) < 0.032:
        _open_gripper(ctx, min_ticks=4, max_ticks=8)


def clear_view_while_holding(ctx: Any, scene: SceneModel) -> None:
    """Move up/slightly back while keeping a verified cube securely gripped to re-acquire an occluded ring."""
    rpy = top_down(float(ctx.held.get("yaw", ctx.current.tcp[5])) if ctx.held else float(ctx.current.tcp[5]))
    cur = ctx.current.tcp[:3].copy()
    vantage_z = max(cur[2] + 0.05, scene.support_z + scene.cube_height + 0.19)
    _move_fast(ctx, np.array([cur[0], cur[1], min(vantage_z, scene.support_z + 0.42)]), rpy, gripper=-1, max_step_m=0.025)
    ctx.hold(3, -1)


def pick_target_cube(
    ctx: Any,
    scene: SceneModel,
    *,
    hint_xy: np.ndarray | None = None,
    max_attempts: int = 3,
) -> SkillResult:
    """Detect, top-surface-anchor (with motion lead if moving), grasp, lift, and verify the target cube."""
    start_step = ctx.current.ref.step
    _ensure_empty_hand(ctx, scene)

    for attempt in range(max_attempts):
        cube: CubeEstimate | None = scene.detect_target_cube(ctx.current, hint_xy=hint_xy, allow_relaxed=False)
        if cube is None:
            # Non-destructive sightline recovery before considering any relaxed MAP fallback
            if attempt == 0:
                safe_z = max(float(ctx.current.tcp[2]), scene.support_z + scene.cube_height + 0.18)
                _move_fast(ctx, np.array([ctx.current.tcp[0], ctx.current.tcp[1], safe_z]), top_down(float(ctx.current.tcp[5])), gripper=1)
                ctx.hold(2, 1)
                cube = scene.detect_target_cube(ctx.current, hint_xy=None, allow_relaxed=False)
            else:
                try:
                    inspect_workspace(ctx, settle_ticks=3, step_reserve=35)
                except NeedObservation:
                    safe_z = max(float(ctx.current.tcp[2]), scene.support_z + scene.cube_height + 0.22)
                    _move_fast(ctx, np.array([ctx.current.tcp[0], ctx.current.tcp[1], safe_z]), top_down(float(ctx.current.tcp[5])), gripper=1)
                    ctx.hold(2, 1)
                cube = scene.detect_target_cube(ctx.current, hint_xy=None, allow_relaxed=False)
                if cube is None and attempt >= max_attempts - 1:
                    # Final post-recovery MAP fallback under extreme lighting/glare drift (never zero-EV abstain!)
                    cube = scene.detect_target_cube(ctx.current, hint_xy=None, allow_relaxed=True)
            if cube is None:
                continue

        t0 = float(ctx.current.ref.time_s)
        xy = cube.xyz[:2].copy()
        top_z = float(cube.top_z)
        yaw = float(cube.yaw) if cube.yaw is not None else float(ctx.current.tcp[5])
        rpy = top_down(yaw)

        hover_z = top_z + max(0.085, 2.0 * scene.cube_height)
        cur_z = float(ctx.current.tcp[2])

        # Safe lateral transit at clearance height
        if cur_z < hover_z - 0.015:
            _move_fast(ctx, np.array([ctx.current.tcp[0], ctx.current.tcp[1], hover_z]), rpy, gripper=1, max_step_m=0.025)
        _move_fast(ctx, np.array([xy[0], xy[1], hover_z]), rpy, gripper=1, max_step_m=0.025, tolerance_m=0.008)

        # Zero-step wrist re-anchoring right over the cube (+ velocity check in case cube is moving!)
        t1 = float(ctx.current.ref.time_s)
        refined = scene.detect_target_cube(ctx.current, hint_xy=xy)
        cube_vel_xy = np.zeros(2, dtype=float)
        if refined is not None:
            dt_obs = max(t1 - t0, 1e-3)
            disp = refined.xyz[:2] - xy
            dist_moved = float(np.linalg.norm(disp))
            if dist_moved <= max(0.06, 1.5 * scene.cube_width):
                if dt_obs >= 0.15 and dist_moved / dt_obs >= 0.018:
                    cube_vel_xy = disp / dt_obs
                xy = refined.xyz[:2].copy()
                top_z = float(refined.top_z)
                if refined.yaw is not None:
                    yaw = float(refined.yaw)
                    rpy = top_down(yaw)
                if float(np.linalg.norm(ctx.current.tcp[:2] - xy)) > 0.005:
                    _move_fast(ctx, np.array([xy[0], xy[1], hover_z]), rpy, gripper=1, max_step_m=0.022, tolerance_m=0.005)

        # Controlled vertical descent to cube mid-height (with predictive lead if cube is sliding)
        grasp_depth = min(0.54 * scene.cube_height, 0.024)
        contact_z = max(top_z - scene.cube_height + 0.008, top_z - grasp_depth)
        pre_contact_z = min(hover_z, contact_z + 0.028)
        lead_xy = xy + cube_vel_xy * 0.25 if np.linalg.norm(cube_vel_xy) > 0.015 else xy
        _move_fast(ctx, np.array([lead_xy[0], lead_xy[1], pre_contact_z]), rpy, gripper=1, max_step_m=0.018, tolerance_m=0.005)
        _move_fast(ctx, np.array([lead_xy[0], lead_xy[1], contact_z]), rpy, gripper=1, max_step_m=0.010, tolerance_m=0.003)

        before = ctx.current
        ctx.hold(9, -1)

        # Measure true cube bottom from live top_z and learned cube_height (invariant across elevated surfaces & scales!)
        cube_bottom_z = float(top_z - scene.cube_height)
        xy_off = np.clip(lead_xy - before.tcp[:2], -0.010, 0.010)
        offset = np.array([xy_off[0], xy_off[1], 0.0], dtype=float)
        bottom_offset = float(cube_bottom_z - before.tcp[2])

        # Lift straight upward to clear transit height
        lift_z = max(top_z + max(0.115, 2.2 * scene.cube_height), scene.support_z + scene.cube_height + 0.115)
        ctx.held = {"id": "target_cube", "state": "uncertain", "offset": offset.tolist()}
        _move_fast(ctx, np.array([before.tcp[0], before.tcp[1], lift_z]), rpy, gripper=-1, max_step_m=0.020, tolerance_m=0.008)
        ctx.hold(2, -1)

        width = _finger_width(ctx.current)
        lifted_dz = float(ctx.current.tcp[2] - before.tcp[2])
        cfg = ctx.judgment.config
        holding = bool(is_physically_holding(ctx) and lifted_dz >= max(cfg.lift_m, 0.06))

        if holding:
            ctx.held = {
                "id": "target_cube",
                "state": "verified",
                "offset": offset.tolist(),
                "bottom_offset": bottom_offset,
                "source_tcp_z": float(before.tcp[2]),
                "yaw": yaw,
            }
            ctx.log("pick_verified", attempt=attempt + 1, width_m=round(width, 4), lifted_dz=round(lifted_dz, 4))
            return SkillResult(
                SkillStatus.VERIFIED,
                "cube_grasp_verified",
                steps_used=max(0, ctx.current.ref.step - start_step),
                data={"attempt": attempt + 1, "finger_m": width},
            )

        ctx.log("pick_retry", attempt=attempt + 1, width_m=round(width, 4), lifted_dz=round(lifted_dz, 4))
        ctx.held = None
        _open_gripper(ctx, min_ticks=4, max_ticks=7)
        hint_xy = None

    return SkillResult(
        SkillStatus.RECOVERABLE_FAILURE,
        "cube_grasp_failed",
        steps_used=max(0, ctx.current.ref.step - start_step),
    )


def place_on_target_ring(
    ctx: Any,
    scene: SceneModel,
    tracker: TargetMotionTracker,
    *,
    max_servo_ticks: int = 160,
    relax_level: int = 0,
) -> SkillResult:
    """Closed-loop visual-servoed placement on a static or moving target ring, plus verified upward retreat."""
    if not ctx.held or ctx.held.get("state") != "verified":
        raise NeedObservation("Verified held cube required before placement")

    start_step = ctx.current.ref.step
    held = dict(ctx.held)
    offset = np.asarray(held.get("offset", [0.0, 0.0, 0.0]), dtype=float)
    bottom_offset = float(held.get("bottom_offset", -0.5 * scene.cube_height))
    rpy = top_down(float(held.get("yaw", ctx.current.tcp[5])))

    # Target surface clearance accounts for elevated solid discs AND scales with cube height (no hard 55mm cap!)
    target_surface_z = float(scene.support_z + (scene.ring_z_rel if scene.ring_mode == "elevated_disc" else 0.0))
    clearance_m = 0.005
    raw_release_z = target_surface_z - bottom_offset + clearance_m
    min_rel_z = target_surface_z + max(0.010, 0.25 * scene.cube_height)
    max_rel_z = target_surface_z + 1.5 * scene.cube_height + 0.035
    release_z = float(np.clip(raw_release_z, min_rel_z, max_rel_z))

    hover_z = max(release_z + 0.105, target_surface_z + scene.cube_height + 0.105)
    retreat_z = max(release_z + 0.125, target_surface_z + scene.cube_height + 0.125)
    dt = float(ctx.current.control_dt or 0.05)

    # Ensure live ring observation before starting transit
    if not tracker.times:
        meas0 = scene.measure_ring(ctx.current, occluder_xy=ctx.current.tcp[:2] + offset[:2])
        tracker.update(meas0)
    if not tracker.times:
        for _ in range(4):
            ctx.hold(1, -1)
            if tracker.times:
                break
    if not tracker.times:
        return SkillResult(SkillStatus.NEEDS_OBSERVATION, "ring_not_observed", steps_used=max(0, ctx.current.ref.step - start_step))

    stage = "approach"
    at_release_ticks = 0
    release_ring_xy: np.ndarray | None = None

    for _ in range(max_servo_ticks):
        obs = ctx.current
        t_now = float(obs.ref.time_s)
        cur_tcp = obs.tcp[:3].copy()
        cube_xy_now = cur_tcp[:2] + offset[:2]

        # Check we haven't dropped the cube mid-flight
        if not is_physically_holding(ctx):
            ctx.held = None
            ctx.log("cube_dropped_in_transit", width_m=round(_finger_width(obs), 4))
            return SkillResult(SkillStatus.RECOVERABLE_FAILURE, "cube_lost_before_release", steps_used=max(0, obs.ref.step - start_step))

        pred_now = tracker.predict(t_now)
        is_moving = pred_now.is_moving

        if stage == "approach":
            dist_xy_now = float(np.linalg.norm(cube_xy_now - pred_now.xyz[:2]))
            if is_moving:
                est_t = dist_xy_now / 0.42 + max(0.0, cur_tcp[2] - release_z) / 0.24
                max_lead = 0.52 if pred_now.model_kind == "periodic" else 0.28
                lead_s = float(np.clip(0.55 * est_t, 0.08, max_lead))
            else:
                lead_s = 0.0
            pred_aim = tracker.predict(t_now + lead_s)
            aim_xy = pred_aim.xyz[:2] - offset[:2]
            xy_err = float(np.linalg.norm(cur_tcp[:2] - aim_xy))

            desired = np.array([aim_xy[0], aim_xy[1], hover_z], dtype=float)
            step_vec = desired - cur_tcp
            dist = float(np.linalg.norm(step_vec))
            cmd_pos = cur_tcp + step_vec * min(1.0, 0.025 / max(dist, 1e-9))
            ctx.act(np.r_[cmd_pos, rpy, -1.0])

            enter_tol = 0.032 if is_moving else 0.015
            if xy_err <= enter_tol and abs(cur_tcp[2] - hover_z) <= 0.035:
                stage = "descend"
            continue

        # Stage == "descend": coupled closed-loop XY intercept + smooth Z descent
        rem_dz = max(0.0, cur_tcp[2] - release_z)
        dz_step = 0.015 if rem_dz > 0.030 else 0.009
        if is_moving:
            rem_descend_s = (rem_dz / (dz_step / dt)) if dz_step > 1e-6 else 0.0
            drop_lead_s = 0.12
            max_lead = 0.52 if pred_now.model_kind == "periodic" else 0.32
            lead_s = float(np.clip(rem_descend_s + drop_lead_s, 0.08, max_lead))
        else:
            lead_s = 0.0

        pred_aim = tracker.predict(t_now + lead_s)
        aim_xy = pred_aim.xyz[:2] - offset[:2]
        xy_vec = aim_xy - cur_tcp[:2]
        xy_err = float(np.linalg.norm(xy_vec))

        if rem_dz <= 0.008:
            at_release_ticks += 1
            drop_pred = tracker.predict(t_now + (0.12 if is_moving else 0.0))
            drop_err = float(np.linalg.norm(cube_xy_now - drop_pred.xyz[:2]))
            low_budget = ctx.current.steps_left is not None and ctx.current.steps_left <= 65
            tol_scale = 1.0 + 0.25 * max(0, int(relax_level)) + (0.20 if low_budget else 0.0)
            tight_tol = min(0.80 * scene.ring_radius, max(0.010, 0.36 * scene.ring_radius) * tol_scale) if is_moving else max(0.008, 0.28 * scene.ring_radius)
            relaxed_tol = min(0.95 * scene.ring_radius, max(0.016, 0.55 * scene.ring_radius) * tol_scale)
            if drop_err <= tight_tol or (at_release_ticks >= 8 and drop_err <= relaxed_tol):
                release_ring_xy = drop_pred.xyz[:2].copy()
                break
            if at_release_ticks >= 14 and drop_err > relaxed_tol:
                stage = "approach"
                at_release_ticks = 0
                continue

        xy_step = xy_vec * min(1.0, 0.025 / max(xy_err, 1e-9))
        track_cone = max(0.042, 1.15 * scene.ring_radius) if is_moving else 0.022
        if xy_err <= track_cone:
            new_z = max(release_z, cur_tcp[2] - dz_step)
        else:
            new_z = max(cur_tcp[2], release_z + 0.025) if cur_tcp[2] < release_z + 0.020 else cur_tcp[2]

        cmd_pos = np.array([cur_tcp[0] + xy_step[0], cur_tcp[1] + xy_step[1], new_z], dtype=float)
        d3 = cmd_pos - cur_tcp
        n3 = float(np.linalg.norm(d3))
        if n3 > 0.025:
            cmd_pos = cur_tcp + d3 * (0.025 / n3)
        ctx.act(np.r_[cmd_pos, rpy, -1.0])

    if release_ring_xy is None:
        # Still holding verified cube — return NEEDS_OBSERVATION so caller retains grasp without dropping!
        return SkillResult(
            SkillStatus.NEEDS_OBSERVATION,
            "place_intercept_timeout",
            steps_used=max(0, ctx.current.ref.step - start_step),
        )

    # Phase C: Clean release & explicit upward retreat (Official Public Rule)
    release_tcp_z = float(ctx.current.tcp[2])
    release_xy_tcp = ctx.current.tcp[:2].copy()
    ctx.held = {"id": "target_cube", "state": "release_unverified"}
    _open_gripper(ctx, min_ticks=5, max_ticks=9, target_width=0.036)

    _move_fast(
        ctx,
        np.array([release_xy_tcp[0], release_xy_tcp[1], retreat_z]),
        rpy,
        gripper=1,
        max_step_m=0.022,
        tolerance_m=0.008,
    )
    ctx.hold(2, 1)

    # Phase D: Physical verification of release, upward retreat, and cube-on-target
    obs_after = ctx.current
    width_after = _finger_width(obs_after)
    retreated_dz = float(obs_after.tcp[2] - release_tcp_z)
    open_ok = bool(width_after >= ctx.judgment.config.finger_open_m)
    retreat_ok = bool(retreated_dz >= 0.085)

    cube_after = scene.detect_target_cube(obs_after, hint_xy=release_ring_xy)
    if cube_after is None and open_ok and retreat_ok:
        # Clear gripper sightline laterally toward workspace support center (E(3)-equivariant & IK-safe!)
        to_center = scene.support_center_xy - release_xy_tcp
        n_tc = float(np.linalg.norm(to_center))
        shift_dir = (to_center / n_tc) if n_tc > 0.02 else np.array([1.0, 0.0])
        shift_xy = release_xy_tcp + shift_dir * 0.055
        shift_pos = np.array([shift_xy[0], shift_xy[1], retreat_z + 0.03], dtype=float)
        try:
            _move_fast(ctx, shift_pos, rpy, gripper=1, max_step_m=0.025, tolerance_m=0.010, max_ticks=20)
            ctx.hold(2, 1)
            obs_after = ctx.current
            cube_after = scene.detect_target_cube(obs_after, hint_xy=release_ring_xy)
        except NeedObservation:
            pass

    ring_after = scene.measure_ring(
        obs_after,
        hint_xy=release_ring_xy,
        occluder_xy=cube_after.xyz[:2] if cube_after is not None else release_ring_xy,
    )

    on_table_ok = False
    on_target_ok = False
    dist_release = float("inf")
    dist_current = float("inf")
    if cube_after is not None:
        cube_bottom_est = float(cube_after.top_z - scene.cube_height)
        on_table_ok = bool(scene.support_z - 0.018 <= cube_bottom_est <= target_surface_z + 0.020)
        dist_release = float(np.linalg.norm(cube_after.xyz[:2] - release_ring_xy))
        if ring_after is not None:
            dist_current = float(np.linalg.norm(cube_after.xyz[:2] - ring_after.xyz[:2]))
        tol_on_ring = max(0.018, 0.88 * scene.ring_radius)
        on_target_ok = bool(min(dist_release, dist_current) <= tol_on_ring)

    ctx.held = None
    verified = bool(open_ok and retreat_ok and on_table_ok and on_target_ok)
    ctx.log(
        "place_check",
        verified=verified,
        open_ok=open_ok,
        retreat_dz=round(retreated_dz, 4),
        on_table_ok=on_table_ok,
        on_target_ok=on_target_ok,
        dist_release_mm=round(dist_release * 1000.0, 1) if np.isfinite(dist_release) else None,
        dist_current_mm=round(dist_current * 1000.0, 1) if np.isfinite(dist_current) else None,
    )

    return SkillResult(
        SkillStatus.VERIFIED if verified else SkillStatus.RECOVERABLE_FAILURE,
        "placed_and_retreated" if verified else "placement_not_verified",
        steps_used=max(0, obs_after.ref.step - start_step),
        data={
            "verified": verified,
            "dist_release_m": dist_release,
            "dist_current_m": dist_current,
            "retreat_dz_m": retreated_dz,
            "cube_xy": cube_after.xyz[:2].tolist() if cube_after is not None else release_ring_xy.tolist(),
        },
    )


def press_stop_button(ctx: Any, scene: SceneModel, *, attempt_idx: int = 0) -> SkillResult:
    """Empty-hand bounded press of the stop button at its live-verified top-cap anchor."""
    start_step = ctx.current.ref.step
    _ensure_empty_hand(ctx, scene)

    safe_z = max(float(ctx.current.tcp[2]), scene.support_z + 0.16)
    if float(ctx.current.tcp[2]) < safe_z - 0.01:
        _move_fast(ctx, np.array([ctx.current.tcp[0], ctx.current.tcp[1], safe_z]), top_down(0.0), gripper=-1, max_step_m=0.025)

    # Re-observe button live; if occluded, perform non-destructive sightline recovery via
    # inspect_workspace before falling back to relaxed MAP live candidate selection (never zero-EV abstain!).
    try:
        btn = scene.refresh_button(ctx.current, allow_relaxed=False)
    except NeedObservation:
        try:
            inspect_workspace(ctx, settle_ticks=3, step_reserve=18)
        except NeedObservation:
            vantage_z = max(float(ctx.current.tcp[2]) + 0.08, scene.support_z + 0.28)
            _move_fast(ctx, np.array([ctx.current.tcp[0], ctx.current.tcp[1], vantage_z]), top_down(0.0), gripper=-1, max_step_m=0.025)
            ctx.hold(2, -1)
        try:
            btn = scene.refresh_button(ctx.current, allow_relaxed=False)
        except NeedObservation:
            btn = scene.refresh_button(ctx.current, allow_relaxed=True)

    target = {
        "id": "stop_button",
        "xyz": btn.xyz.copy(),
        "top_z": float(btn.top_z),
        "bottom_z": float(scene.support_z),
        "size": btn.base_size.copy(),
    }

    _move_fast(ctx, np.array([btn.xyz[0], btn.xyz[1], safe_z]), top_down(0.0), gripper=-1, max_step_m=0.025, tolerance_m=0.008)

    role_primary = f"stop_button_{attempt_idx}"
    role_retry = f"stop_button_{attempt_idx}_retry"
    btn_h = max(float(btn.top_z - scene.support_z), 0.015)
    overtravel_primary = float(np.clip(0.52 * btn_h, 0.012, 0.020))

    try:
        res = press_contact(
            ctx,
            target,
            hover_m=0.040,
            overtravel_m=overtravel_primary,
            retreat_m=0.075,
            step_m=0.022,
            descent_step_m=0.004,
            close_ticks=3,
            contact_hold_ticks=4,
            max_ticks=90,
            role=role_primary,
            button_id="stop_button",
        )
    except EpisodeEnded:
        return SkillResult(SkillStatus.VERIFIED, "episode_terminated_on_press", steps_used=max(0, ctx.current.ref.step - start_step))

    if ctx.current.terminal is None:
        try:
            ctx.hold(4, -1)
        except EpisodeEnded:
            return SkillResult(SkillStatus.VERIFIED, "episode_terminated_after_press", steps_used=max(0, ctx.current.ref.step - start_step))

    if ctx.current.terminal is None and (ctx.current.steps_left is None or ctx.current.steps_left > 25):
        try:
            btn2 = scene.refresh_button(ctx.current, allow_relaxed=False)
        except NeedObservation:
            try:
                inspect_workspace(ctx, settle_ticks=2, step_reserve=18)
            except NeedObservation:
                pass
            try:
                btn2 = scene.refresh_button(ctx.current, allow_relaxed=False)
            except NeedObservation:
                btn2 = scene.refresh_button(ctx.current, allow_relaxed=True)
        target2 = {
            "id": "stop_button",
            "xyz": btn2.xyz.copy(),
            "top_z": float(btn2.top_z),
            "bottom_z": float(scene.support_z),
            "size": btn2.base_size.copy(),
        }
        btn2_h = max(float(btn2.top_z - scene.support_z), 0.015)
        overtravel_retry = float(np.clip(0.68 * btn2_h, 0.016, 0.025))
        try:
            res = press_contact(
                ctx,
                target2,
                hover_m=0.035,
                overtravel_m=overtravel_retry,
                retreat_m=0.070,
                step_m=0.022,
                descent_step_m=0.004,
                close_ticks=2,
                contact_hold_ticks=5,
                max_ticks=90,
                role=role_retry,
                button_id="stop_button",
            )
            if ctx.current.terminal is None:
                ctx.hold(3, -1)
        except EpisodeEnded:
            return SkillResult(SkillStatus.VERIFIED, "episode_terminated_on_retry", steps_used=max(0, ctx.current.ref.step - start_step))
        return res

    return res
