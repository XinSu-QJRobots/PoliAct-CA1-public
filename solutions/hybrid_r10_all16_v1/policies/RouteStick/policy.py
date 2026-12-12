"""RouteStick task policy entrypoint (joint_servo Cartesian control with closed-loop touchdown & yaw avoidance)."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from poliact.contracts import ActionRejected, EpisodeEnded, NeedObservation
from poliact.runtime import EpisodeContext

from .route import (
    ExecutionPlan,
    detect_tabletop_contact_pixels,
    detect_wrist_dot_activation,
    extract_demo_route,
    pillar_box_signed_dist_and_grad,
    plan_execution_trajectory,
    reroute_local_segment,
)
from .scene import LivePillarTracker, SceneLayout, extract_best_scene, extract_scene, register_scenes
from .tool import HandCollisionModel, ToolModel, calibrate_tool, tcp_pose_for_endpoint

ACTION_SPACE = "joint_servo"


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _robot_base_xy_from_ctx(ctx: EpisodeContext) -> np.ndarray | None:
    calib = getattr(ctx.io, "robot_calibration", None)
    if isinstance(calib, dict):
        base = calib.get("robot_base_world")
        if base is not None:
            arr = np.asarray(base, float)
            if arr.shape == (4, 4) and np.isfinite(arr[:2, 3]).all():
                return arr[:2, 3].copy()
    return None


def _act_safe(ctx: EpisodeContext, pose6: np.ndarray, *, max_yaw_relax: int = 2) -> bool:
    """Send one 6-DoF joint_servo command; returns True only if action executed and episode continues."""
    if ctx.current is not None and ctx.current.terminal:
        return False
    try:
        ctx.act(np.r_[pose6, 0.0], mode="joint_servo")
        return not bool(ctx.current.terminal)
    except EpisodeEnded:
        return False
    except ActionRejected:
        cur = ctx.current.tcp.copy()
        for frac in (0.5, 0.25):
            mid_xyz = cur[:3] + frac * (pose6[:3] - cur[:3])
            r_cur = Rotation.from_euler("xyz", cur[3:6])
            r_tgt = Rotation.from_euler("xyz", pose6[3:6])
            rv = (r_tgt * r_cur.inv()).as_rotvec() * frac
            mid_rpy = (Rotation.from_rotvec(rv) * r_cur).as_euler("xyz")
            try:
                ctx.act(np.r_[mid_xyz, mid_rpy, 0.0], mode="joint_servo")
                return not bool(ctx.current.terminal)
            except EpisodeEnded:
                return False
            except ActionRejected:
                continue
        for dyaw in (0.08, -0.08, 0.16, -0.16)[: max_yaw_relax * 2]:
            r_adj = Rotation.from_euler("z", dyaw) * Rotation.from_euler("xyz", pose6[3:6])
            try:
                ctx.act(np.r_[pose6[:3], r_adj.as_euler("xyz"), 0.0], mode="joint_servo")
                return not bool(ctx.current.terminal)
            except EpisodeEnded:
                return False
            except ActionRejected:
                continue
        return False


def _move_pose_smooth(
    ctx: EpisodeContext,
    target_pose6: np.ndarray,
    *,
    max_step_m: float = 0.012,
    max_rot_rad: float = 0.12,
    tol_m: float = 0.004,
    tol_rad: float = 0.04,
    max_ticks: int = 80,
    stall_limit: int = 5,
    lock_z: bool = False,
) -> bool:
    """Smoothly interpolate 6D TCP pose with stall detection (never burns max_ticks stuck against a stop)."""
    r_tgt = Rotation.from_euler("xyz", target_pose6[3:6])
    prev_tcp = ctx.current.tcp.copy()
    stalls = 0
    for _ in range(max_ticks):
        if ctx.current.terminal:
            return False
        cur = ctx.current.tcp
        d = target_pose6[:3] - cur[:3]
        dist = float(np.linalg.norm(d))
        r_cur = Rotation.from_euler("xyz", cur[3:6])
        rv = (r_tgt * r_cur.inv()).as_rotvec()
        ang = float(np.linalg.norm(rv))
        if dist <= tol_m and ang <= tol_rad:
            return True
        step_xyz = cur[:3] + d * min(1.0, max_step_m / max(dist, 1e-9))
        if lock_z:
            step_xyz[2] = float(target_pose6[2])
        step_rpy = (Rotation.from_rotvec(rv * min(1.0, max_rot_rad / max(ang, 1e-9))) * r_cur).as_euler("xyz")
        if not _act_safe(ctx, np.r_[step_xyz, step_rpy]):
            return False
        moved_pos = float(np.linalg.norm(ctx.current.tcp[:3] - prev_tcp[:3]))
        moved_rot = float((Rotation.from_euler("xyz", ctx.current.tcp[3:6]) * Rotation.from_euler("xyz", prev_tcp[3:6]).inv()).magnitude())
        if moved_pos < 0.0004 and moved_rot < 0.005:
            stalls += 1
            if stalls >= stall_limit:
                return not bool(ctx.current.terminal)
        else:
            stalls = 0
        prev_tcp = ctx.current.tcp.copy()
    return not bool(ctx.current.terminal)


def _current_endpoint_xyz(obs: Any, exec_tool: ToolModel) -> np.ndarray:
    return obs.tcp[:3] + Rotation.from_euler("xyz", obs.tcp[3:6]).apply(exec_tool.endpoint_tcp)


def _current_yaw_rel_base(obs: Any, base_rot: Rotation) -> float:
    """Extract live world-Z yaw angle psi such that R_obs ≈ Rz(psi) * base_rot."""
    r_rel = Rotation.from_euler("xyz", obs.tcp[3:6]) * base_rot.inv()
    rv = r_rel.as_rotvec()
    # Project rotation onto world Z axis (exact when stick axis is vertical)
    return _wrap_angle(float(rv[2]))


def _execute_lift_turn(
    ctx: EpisodeContext,
    xy: np.ndarray,
    z_draw_ep: float,
    z_lift_ep: float,
    yaw_from: float,
    yaw_to: float,
    base_rot: Rotation,
    exec_tool: ToolModel,
    hand_model: HandCollisionModel,
    pillars: list[Any],
    *,
    preferred_delta: float | None = None,
) -> tuple[bool, bool]:
    """Lift strictly above pillars, spin CLOSED-LOOP until live yaw is verified collision-free to descend, then descend.

    Returns (continue_episode, did_spin).
    """
    j7 = float(ctx.current.joints[6]) if ctx.current.joints is not None and len(ctx.current.joints) >= 7 else 0.0
    live_yaw0 = _current_yaw_rel_base(ctx.current, base_rot)
    delta_short = _wrap_angle(yaw_to - live_yaw0)
    delta_alt = delta_short - 2.0 * np.pi if delta_short > 0 else delta_short + 2.0 * np.pi

    if preferred_delta is not None and abs(j7 - preferred_delta) < 2.75:
        if abs(delta_short) > np.radians(135.0):
            delta = delta_short if (delta_short * preferred_delta >= 0) else delta_alt
            if abs(j7 - delta) > 2.75:
                delta = delta_alt if abs(j7 - delta_alt) < abs(j7 - delta_short) else delta_short
        else:
            delta = float(preferred_delta)
    else:
        pred_short = abs(j7 - delta_short)
        pred_alt = abs(j7 - delta_alt)
        if pred_alt < 2.65 and (abs(delta_short) > np.radians(135.0) or pred_short > 2.65):
            delta = delta_alt if pred_alt < pred_short else delta_short
        else:
            delta = delta_short

    if abs(delta) < np.radians(20.0):
        return (not bool(ctx.current.terminal)), False

    # 1. Vertical lift at live initial yaw — verify actual endpoint Z cleared pillars before spinning!
    lift_start = tcp_pose_for_endpoint(np.r_[xy, z_lift_ep], live_yaw0, base_rot, exec_tool)
    if not _move_pose_smooth(ctx, lift_start, max_step_m=0.015, max_rot_rad=0.10, tol_m=0.006, tol_rad=0.06, max_ticks=25):
        return (not bool(ctx.current.terminal)), False
    actual_ep_z = float(_current_endpoint_xyz(ctx.current, exec_tool)[2])
    if actual_ep_z < z_lift_ep - 0.012:
        desc_abort = tcp_pose_for_endpoint(np.r_[xy, z_draw_ep], live_yaw0, base_rot, exec_tool)
        _move_pose_smooth(ctx, desc_abort, max_step_m=0.014, max_rot_rad=0.10, tol_m=0.004, tol_rad=0.06, max_ticks=20)
        return (not bool(ctx.current.terminal)), False

    # 2. CLOSED-LOOP spin at z_lift_ep: lead live yaw in chosen delta direction until either
    #    within 5 deg of yaw_to OR within 22 deg AND HandCollisionModel certifies safe descent clearance!
    spin_dir = 1.0 if delta >= 0.0 else -1.0
    remaining = abs(delta)
    prev_live_yaw = _current_yaw_rel_base(ctx.current, base_rot)
    stalls = 0
    for _ in range(95):
        if ctx.current.terminal:
            return False, True
        cur_live_yaw = _current_yaw_rel_base(ctx.current, base_rot)
        prog = spin_dir * _wrap_angle(cur_live_yaw - prev_live_yaw)
        if prog > 0.0:
            remaining = max(0.0, remaining - prog)
            stalls = 0
        else:
            stalls += 1
        prev_live_yaw = cur_live_yaw

        err_to_goal = abs(_wrap_angle(cur_live_yaw - yaw_to))
        if remaining <= 0.10 and err_to_goal <= 0.09:
            break
        # Overlap final ~18-22 deg of spin with descent ONLY once 3D hand-pillar clearance is certified >= 1.4cm!
        if remaining <= 0.42 and err_to_goal <= np.radians(22.0):
            clr_now = hand_model.min_clearance(np.r_[xy, z_draw_ep], cur_live_yaw, base_rot, exec_tool, pillars)
            if clr_now >= 0.014:
                break
        if stalls >= 10 and err_to_goal <= 0.20:
            break
        if stalls >= 14:
            break

        # Command a full 0.22 rad lead ahead of live yaw so host IK's max_joint_step=0.10 saturates cleanly every tick!
        step_ang = min(remaining, 0.22) if remaining > 0.06 else abs(_wrap_angle(yaw_to - cur_live_yaw))
        cmd_yaw = _wrap_angle(cur_live_yaw + spin_dir * step_ang) if remaining > 0.16 else yaw_to
        pose_k = tcp_pose_for_endpoint(np.r_[xy, z_lift_ep], cmd_yaw, base_rot, exec_tool)
        if not _act_safe(ctx, pose_k):
            if ctx.current.terminal:
                return False, True
            break

    # 3. Descend smoothly back into drawing contact while finishing any residual yaw alignment
    final_live_yaw = _current_yaw_rel_base(ctx.current, base_rot)
    did_spin = abs(_wrap_angle(final_live_yaw - yaw_to)) <= np.radians(28.0)
    use_yaw = yaw_to if did_spin else final_live_yaw
    desc_end = tcp_pose_for_endpoint(np.r_[xy, z_draw_ep], use_yaw, base_rot, exec_tool)
    _move_pose_smooth(ctx, desc_end, max_step_m=0.015, max_rot_rad=0.14, tol_m=0.004, tol_rad=0.06, max_ticks=25)
    return (not bool(ctx.current.terminal)), did_spin


def _visual_touchdown(
    ctx: EpisodeContext,
    exec_scene: SceneLayout,
    start_xy: np.ndarray,
    start_yaw: float,
    z_draw_ep_nom: float,
    base_rot: Rotation,
    exec_tool: ToolModel,
    *,
    prefer_high_band: bool = False,
) -> tuple[float, bool]:
    """Descend onto start_xy using shadow-immune dual-camera CIELAB contact confirmation vs pre-touchdown baseline."""
    z_start = z_draw_ep_nom + 0.036
    pose_pre = tcp_pose_for_endpoint(np.r_[start_xy, z_start], start_yaw, base_rot, exec_tool)
    if not _move_pose_smooth(ctx, pose_pre, max_step_m=0.014, max_rot_rad=0.12, tol_m=0.005, tol_rad=0.06, max_ticks=40):
        return z_draw_ep_nom, not bool(ctx.current.terminal)

    # Capture baseline AFTER hovering above start_xy so arm shadow is already present (shadow-immune!)
    pre_touch_obs = ctx.current
    z_cmd = z_start
    z_min_probe = max(exec_scene.plane_z + 0.002, z_draw_ep_nom - 0.014)
    first_contact_z: float | None = None
    locked_z = z_draw_ep_nom
    prev_actual_z = float(ctx.current.tcp[2])
    stalls = 0
    settle_at_nom = 0

    for _ in range(40):
        if ctx.current.terminal:
            return locked_z, False
        # Brief 4-tick confirmation hold at z_draw_ep_nom before probing deeper (handles visual dot-activation latency!)
        if first_contact_z is None and z_cmd <= z_draw_ep_nom + 0.0005 and settle_at_nom < 4:
            z_cmd = z_draw_ep_nom
            settle_at_nom += 1
        else:
            # Finer 2.5mm vertical probe inside the expected contact band so we lock right at the high contact ceiling
            step_z = 0.0025 if z_cmd <= z_draw_ep_nom + 0.020 else 0.0045
            z_cmd = max(z_min_probe, z_cmd - step_z)
        pose = tcp_pose_for_endpoint(np.r_[start_xy, z_cmd], start_yaw, base_rot, exec_tool)
        if not _act_safe(ctx, pose):
            if ctx.current.terminal:
                return locked_z, False
            stalls += 1
        actual_ep_z = float(_current_endpoint_xyz(ctx.current, exec_tool)[2])

        # Only accept visual surface contact inside plausible contact band (prevents midair false locks)
        has_contact = False
        if actual_ep_z <= z_draw_ep_nom + 0.020:
            n_front = detect_tabletop_contact_pixels(
                pre_touch_obs,
                ctx.current,
                plane_c=exec_scene.plane_c,
                plane_n=exec_scene.plane_n,
                focus_xy=start_xy,
                focus_radius_m=0.075,
            )
            n_wrist = detect_wrist_dot_activation(
                pre_touch_obs,
                ctx.current,
                plane_c=exec_scene.plane_c,
                plane_n=exec_scene.plane_n,
                focus_xy=start_xy,
                focus_radius_m=0.036,
                tool_endpoint_tcp=exec_tool.endpoint_tcp,
                tool_top_tcp=exec_tool.top_tcp,
                tool_radius_m=exec_tool.radius_m,
            )
            has_contact = (n_front >= 5) or (n_wrist >= 8)
            if has_contact and first_contact_z is None:
                first_contact_z = actual_ep_z
                ctx.log("touchdown_visual_contact", actual_ep_z=actual_ep_z, n_front=n_front, n_wrist=n_wrist, z_nom=z_draw_ep_nom)

        if abs(float(ctx.current.tcp[2]) - prev_actual_z) < 0.0012 and (float(ctx.current.tcp[2]) - pose[2]) > 0.003:
            stalls += 1
        else:
            stalls = 0
        prev_actual_z = float(ctx.current.tcp[2])

        if first_contact_z is not None:
            # When hand dips below pillars (short stick / tall pillars), lock right inside the TOP of the verified
            # contact band (first_contact_z - 1.5mm) so upper wrist hardware stays maximally clear above pillar tops!
            if prefer_high_band:
                target_lock = min(z_draw_ep_nom + 0.010, max(z_draw_ep_nom, first_contact_z - 0.0015))
            else:
                target_lock = min(z_draw_ep_nom + 0.004, max(z_draw_ep_nom - 0.001, first_contact_z - 0.0035))
            if actual_ep_z <= target_lock + 0.0010 or stalls >= 2:
                locked_z = actual_ep_z
                break
        elif stalls >= 2 or z_cmd <= z_min_probe + 1e-4:
            locked_z = actual_ep_z if stalls >= 2 else z_draw_ep_nom
            break

    ctx.log("touchdown_locked", locked_ep_z=locked_z, first_contact_z=first_contact_z, z_nom=z_draw_ep_nom)
    return locked_z, not bool(ctx.current.terminal)


def _step_budget_for_route(ctx: EpisodeContext, plan: ExecutionPlan, *, start_idx: int = 0) -> float:
    """Adapt Cartesian stride per tick so the remaining route fits comfortably inside remaining steps."""
    rem = max(50, int(ctx.current.steps_left) if ctx.current.steps_left > 0 else 800)
    rem_actions = plan.actions[start_idx:]
    rem_lifts = sum(1 for a in rem_actions if a.kind == "lift_turn")
    reserve = rem_lifts * 58 + 50
    avail = max(40, rem - reserve)
    draw_pts = [a.endpoint_xy for a in rem_actions if a.kind == "draw"]
    if len(draw_pts) >= 2:
        segs = np.linalg.norm(np.diff(np.asarray(draw_pts, float), axis=0), axis=1)
        total_len = float(np.sum(segs))
    else:
        total_len = 0.05
    needed_step = total_len / max(1.0, 0.72 * avail)
    return float(np.clip(max(0.0085, needed_step), 0.007, 0.015))


def _min_stick_clearance(xy: np.ndarray, pillars: list[Any], tool_radius_m: float) -> tuple[float, Any | None, np.ndarray]:
    """Return (min_stick_surface_clearance_m, closest_pillar, outward_unit_normal)."""
    best_clr = 1.0
    best_p: Any | None = None
    best_n = np.zeros(2, dtype=float)
    for p in pillars:
        sd, n_out = pillar_box_signed_dist_and_grad(xy, p)
        clr = sd - tool_radius_m
        if clr < best_clr:
            best_clr = clr
            best_p = p
            best_n = n_out
    return float(best_clr), best_p, best_n


def _lookahead_clearance(
    plan: ExecutionPlan,
    start_idx: int,
    z_draw_live: float,
    live_yaw_flip: float,
    exec_tool: ToolModel,
    hand_model: HandCollisionModel,
    pillars: list[Any],
    *,
    horizon: int = 16,
) -> tuple[float, float]:
    """Return (min_hand_3d_clearance_m, min_stick_clearance_m) across the next continuous draw horizon."""
    min_h = 1.0
    min_s = 1.0
    for a in plan.actions[start_idx : min(len(plan.actions), start_idx + horizon)]:
        if a.kind != "draw":
            break
        y_cand = _wrap_angle(a.yaw_world + live_yaw_flip)
        hc = hand_model.min_clearance(np.r_[a.endpoint_xy, z_draw_live], y_cand, plan.base_rot, exec_tool, pillars)
        sc, _, _ = _min_stick_clearance(a.endpoint_xy, pillars, exec_tool.radius_m)
        if hc < min_h:
            min_h = hc
        if sc < min_s:
            min_s = sc
    return float(min_h), float(min_s)


def _yield_for_dynamic_pillars(
    ctx: EpisodeContext,
    plan: ExecutionPlan,
    act_i: int,
    z_draw_live: float,
    cur_yaw: float,
    live_yaw_flip: float,
    exec_tool: ToolModel,
    hand_model: HandCollisionModel,
    pillar_tracker: LivePillarTracker,
    live_pillars: list[Any],
    shifts_m: list[float],
) -> tuple[bool, list[Any], list[float], int, bool]:
    """Pause safely ON THE TABLE (preserving continuous valid drawing) while a dynamic pillar blocks the lookahead.

    Budget-bounded against ctx.current.steps_left. Gently sidesteps outward along the tabletop if a moving
    pillar encroaches on the current pose, and reshapes the remaining local path (including act_i) if a pillar
    remains relocated past the dwell/budget window.
    Returns (continue_episode, live_pillars, shifts_m, wait_ticks, did_reroute).
    """
    moved = [p for p, s in zip(live_pillars, shifts_m) if s >= 0.008]
    if not moved:
        return (not bool(ctx.current.terminal)), live_pillars, shifts_m, 0, False

    lah_h, lah_s = _lookahead_clearance(plan, act_i, z_draw_live, live_yaw_flip, exec_tool, hand_model, moved)
    if lah_h >= 0.013 and lah_s >= 0.014:
        return (not bool(ctx.current.terminal)), live_pillars, shifts_m, 0, False

    # Bound wait duration against remaining step budget so we never starve the rest of the route
    rem_steps = int(ctx.current.steps_left) if ctx.current.steps_left > 0 else 600
    rem_actions = plan.actions[act_i:]
    rem_lifts = sum(1 for a in rem_actions if a.kind == "lift_turn")
    rem_draws = sum(1 for a in rem_actions if a.kind == "draw")
    min_needed = rem_lifts * 62 + int(0.85 * rem_draws) + 45
    max_wait_ticks = int(np.clip(rem_steps - min_needed, 12, 95))
    perm_wait_thresh = min(75, max(10, max_wait_ticks - 8))
    perm_still_thresh = min(45, max(10, max_wait_ticks // 2))

    ctx.log(
        "dynamic_pillar_yield_start",
        act_i=act_i,
        max_shift_m=max(shifts_m) if shifts_m else 0.0,
        lah_hand_clr_m=lah_h,
        lah_stick_clr_m=lah_s,
        max_wait_ticks=max_wait_ticks,
    )
    hold_xy = _current_endpoint_xyz(ctx.current, exec_tool)[:2].copy()
    prev_max_shift = max(shifts_m) if shifts_m else 0.0
    still_ticks = 0
    wait_ticks = 0

    for wait_k in range(max_wait_ticks):
        if ctx.current.terminal:
            return False, live_pillars, shifts_m, wait_ticks, False
        # Check whether the encroaching moving pillar is pushing into our current pose
        cur_h = hand_model.min_clearance(np.r_[hold_xy, z_draw_live], cur_yaw, plan.base_rot, exec_tool, moved)
        cur_s, _, n_out = _min_stick_clearance(hold_xy, moved, exec_tool.radius_m)
        if (cur_h < 0.015 or cur_s < 0.016) and float(np.linalg.norm(n_out)) > 0.5:
            cand_xy = hold_xy + 0.004 * n_out
            all_h_cur = hand_model.min_clearance(np.r_[hold_xy, z_draw_live], cur_yaw, plan.base_rot, exec_tool, live_pillars)
            all_h_cand = hand_model.min_clearance(np.r_[cand_xy, z_draw_live], cur_yaw, plan.base_rot, exec_tool, live_pillars)
            all_s_cand, _, _ = _min_stick_clearance(cand_xy, live_pillars, exec_tool.radius_m)
            if all_h_cand >= all_h_cur - 0.001 and all_s_cand >= 0.012:
                hold_xy = cand_xy

        hold_pose = tcp_pose_for_endpoint(np.r_[hold_xy, z_draw_live], cur_yaw, plan.base_rot, exec_tool)
        if not _act_safe(ctx, hold_pose):
            return (not bool(ctx.current.terminal)), live_pillars, shifts_m, wait_ticks, False
        wait_ticks = wait_k + 1

        live_pillars, shifts_m = pillar_tracker.update(ctx.current)
        moved = [p for p, s in zip(live_pillars, shifts_m) if s >= 0.008]
        if not moved:
            ctx.log("dynamic_pillar_yield_clear", wait_ticks=wait_ticks, reason="retracted")
            return True, live_pillars, shifts_m, wait_ticks, False

        lah_h, lah_s = _lookahead_clearance(plan, act_i, z_draw_live, live_yaw_flip, exec_tool, hand_model, moved)
        if lah_h >= 0.014 and lah_s >= 0.015:
            ctx.log("dynamic_pillar_yield_clear", wait_ticks=wait_ticks, reason="lookahead_clear")
            return True, live_pillars, shifts_m, wait_ticks, False

        cur_max_shift = max(shifts_m) if shifts_m else 0.0
        if abs(cur_max_shift - prev_max_shift) < 0.002:
            still_ticks += 1
        else:
            still_ticks = 0
        prev_max_shift = cur_max_shift

        # Permanently relocated obstacle OR wait-budget exhausted while still blocked: reroute around live pillars!
        if (wait_k >= perm_wait_thresh and still_ticks >= perm_still_thresh) or (wait_k == max_wait_ticks - 1):
            ctx.log(
                "dynamic_pillar_reroute",
                wait_ticks=wait_ticks,
                max_shift_m=cur_max_shift,
                reason="permanent" if still_ticks >= perm_still_thresh else "wait_budget_exhausted",
            )
            reroute_local_segment(
                plan.actions,
                act_i,
                live_pillars,
                z_draw_live,
                plan.base_rot,
                exec_tool,
                hand_model,
                plan.uses_yaw_avoidance,
                horizon=32,
                live_yaw_flip=live_yaw_flip,
            )
            return True, live_pillars, shifts_m, wait_ticks, True

    return (not bool(ctx.current.terminal)), live_pillars, shifts_m, wait_ticks, False


def _can_flip_downstream(
    plan: ExecutionPlan,
    start_action_idx: int,
    z_draw_live: float,
    live_yaw_flip: float,
    exec_tool: ToolModel,
    hand_model: HandCollisionModel,
    pillars: list[Any],
) -> bool:
    """Verify whether adding +pi to yaw preserves hand clearance across downstream waypoints."""
    if plan.is_symmetric_pi:
        return True
    next_flip = _wrap_angle(live_yaw_flip + np.pi)
    checked = 0
    for a in plan.actions[start_action_idx : start_action_idx + 40]:
        if a.kind != "draw":
            break
        y_cand = _wrap_angle(a.yaw_world + next_flip)
        if hand_model.min_clearance(np.r_[a.endpoint_xy, z_draw_live], y_cand, plan.base_rot, exec_tool, pillars) < 0.008:
            return False
        checked += 1
        if checked >= 15:
            break
    return True


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    ctx = EpisodeContext.from_sandbox(sim, reset_packet, default_action_mode="joint_servo")
    ctx.enable_motion_recovery(max_backoffs=3, min_translation_m=0.002, min_rotation_rad=0.01)

    if not ctx.demo_frames:
        raise NeedObservation("RouteStick requires demonstration frames")
    exec0 = ctx.current
    robot_base_xy = _robot_base_xy_from_ctx(ctx)

    # 1. Multi-frame-aware scene perception (with non-destructive vertical re-observation fallback if exec0 occluded)
    demo_scene = extract_best_scene(ctx.demo_frames, ctx.perception, robot_base_xy=robot_base_xy)
    try:
        exec_scene = extract_scene(exec0, ctx.perception, robot_base_xy=robot_base_xy)
    except NeedObservation:
        # Gentle non-destructive +5cm vertical lift to clear potential occlusion, then retry
        lift_obs_pose = exec0.tcp.copy()
        lift_obs_pose[2] = min(0.55, float(lift_obs_pose[2]) + 0.05)
        _move_pose_smooth(ctx, lift_obs_pose, max_step_m=0.012, max_rot_rad=0.08, tol_m=0.005, max_ticks=15)
        exec0 = ctx.current
        try:
            exec_scene = extract_scene(exec0, ctx.perception, robot_base_xy=robot_base_xy)
        except NeedObservation:
            exec_scene = demo_scene

    reg = register_scenes(demo_scene, exec_scene)

    # 2. TCP-frame stick calibration in both phases (prefer highest-vantage demo frame!)
    demo_calib_obs = max(ctx.demo_frames, key=lambda f: float(f.tcp[2]))
    demo_tool = calibrate_tool(
        demo_calib_obs,
        demo_scene.plane_z,
        pillars=demo_scene.all_pillars,
        sigma_depth_m=demo_scene.sigma_depth_m,
    )
    exec_tool = calibrate_tool(
        exec0,
        exec_scene.plane_z,
        pillars=exec_scene.all_pillars,
        sigma_depth_m=exec_scene.sigma_depth_m,
    )
    hand_model = HandCollisionModel(hand_bottom_tcp_z=float(min(-0.074, exec_tool.top_tcp[2])))
    pillar_tracker = LivePillarTracker(
        exec0,
        exec_scene,
        exec_tool.endpoint_tcp,
        exec_tool.top_tcp,
        exec_tool.radius_m,
        float(np.max(hand_model.hand_pts_tcp[:, 2])),
    )

    # 3. Extract demonstrated curved route & plan 6-DoF execution trajectory
    demo_route = extract_demo_route(ctx.demo_frames, demo_tool, demo_scene)
    init_j7 = float(exec0.joints[6]) if exec0.joints is not None and len(exec0.joints) >= 7 else 0.785
    plan = plan_execution_trajectory(
        demo_route,
        reg,
        demo_scene,
        exec_scene,
        demo_tool,
        exec_tool,
        hand_model,
        init_j7_rad=init_j7,
    )

    ctx.log(
        "routestick_plan",
        scale=reg.scale,
        reversed_order=reg.reversed_order,
        flip_margin=reg.flip_margin,
        reg_residual_m=reg.max_residual_m,
        demo_tool_len_m=demo_tool.length_m,
        exec_tool_len_m=exec_tool.length_m,
        z_draw_ep_nom=plan.z_draw_ep_nom,
        uses_yaw_avoidance=plan.uses_yaw_avoidance,
        is_symmetric_pi=plan.is_symmetric_pi,
        lift_turns=plan.lift_turn_count,
        min_3d_clearance_m=plan.min_3d_clearance_m,
        waypoints=len(plan.xy_path),
    )

    # 4. Approach & touchdown (vertical lift keeping live orientation if starting low away from start_xy!)
    first_act = plan.actions[0]
    cur_ep = _current_endpoint_xyz(exec0, exec_tool)
    already_in_contact = (
        float(np.linalg.norm(cur_ep[:2] - first_act.endpoint_xy)) < 0.025
        and abs(float(cur_ep[2]) - plan.z_draw_ep_nom) < 0.015
        and not plan.uses_yaw_avoidance
    )
    if already_in_contact:
        z_draw_live = float(cur_ep[2])
        ctx.log("already_in_contact_start", z_draw_live=z_draw_live, start_xy=first_act.endpoint_xy.tolist())
    else:
        safe_hover_z = max(
            hand_model.safe_lift_endpoint_z(first_act.endpoint_xy, plan.base_rot, exec_tool, exec_scene.all_pillars, z_margin_m=0.05),
            plan.z_draw_ep_nom + 0.14,
        )
        # Keep exact live initial orientation (exec0.tcp[3:6]) during vertical lift-out before lateral approach
        if float(cur_ep[2]) < safe_hover_z - 0.02:
            dz_lift = safe_hover_z - float(cur_ep[2])
            lift_first = np.r_[exec0.tcp[:2], float(exec0.tcp[2]) + dz_lift, exec0.tcp[3:6]]
            if not _move_pose_smooth(ctx, lift_first, max_step_m=0.016, max_rot_rad=0.12, tol_m=0.008, tol_rad=0.06, max_ticks=60):
                if ctx.current.terminal:
                    return {"summary": ctx.summary()}

        pose_hover = tcp_pose_for_endpoint(np.r_[first_act.endpoint_xy, safe_hover_z], first_act.yaw_world, plan.base_rot, exec_tool)
        if not _move_pose_smooth(ctx, pose_hover, max_step_m=0.018, max_rot_rad=0.14, tol_m=0.008, tol_rad=0.06, max_ticks=90):
            if ctx.current.terminal:
                return {"summary": ctx.summary()}

        z_draw_live, ok = _visual_touchdown(
            ctx,
            exec_scene,
            first_act.endpoint_xy,
            first_act.yaw_world,
            plan.z_draw_ep_nom,
            plan.base_rot,
            exec_tool,
            prefer_high_band=plan.uses_yaw_avoidance,
        )
        if not ok:
            return {"summary": ctx.summary()}

    # 5. Execute continuous curved drawing path + closed-loop lift-turns + live dynamic-pillar yielding
    draw_stride = _step_budget_for_route(ctx, plan, start_idx=1)
    cur_yaw = first_act.yaw_world
    live_yaw_flip = 0.0
    live_pillars = list(exec_scene.all_pillars)
    shifts_m = [0.0] * len(live_pillars)
    reroute_cooldown_until = -1

    for act_i, act in enumerate(plan.actions[1:], start=1):
        if ctx.current.terminal:
            break

        # Refresh live 3D dynamic pillar positions every 2 steps (or every step when any pillar is moving!)
        if act.kind == "lift_turn" or (act_i % 2 == 0) or (shifts_m and max(shifts_m) >= 0.006):
            live_pillars, shifts_m = pillar_tracker.update(ctx.current)

        tgt_yaw = _wrap_angle(act.yaw_world + live_yaw_flip)
        if act.kind == "lift_turn":
            z_lift = max(float(act.lift_z_ep or (z_draw_live + 0.04)), z_draw_live + 0.036)
            pref = act.delta_yaw if abs(live_yaw_flip) < 1e-3 else None
            cont, spun = _execute_lift_turn(
                ctx,
                act.endpoint_xy,
                z_draw_live,
                z_lift,
                cur_yaw,
                tgt_yaw,
                plan.base_rot,
                exec_tool,
                hand_model,
                live_pillars,
                preferred_delta=pref,
            )
            if not cont:
                break
            if spun:
                cur_yaw = tgt_yaw
            live_pillars, shifts_m = pillar_tracker.update(ctx.current)
            continue

        # Dynamic-pillar safety yield: pause calmly ON THE TABLE before entering any moving pillar's path!
        if shifts_m and max(shifts_m) >= 0.008 and act_i >= reroute_cooldown_until:
            cont, live_pillars, shifts_m, waited, did_reroute = _yield_for_dynamic_pillars(
                ctx,
                plan,
                act_i,
                z_draw_live,
                cur_yaw,
                live_yaw_flip,
                exec_tool,
                hand_model,
                pillar_tracker,
                live_pillars,
                shifts_m,
            )
            if not cont:
                break
            if waited >= 8:
                draw_stride = _step_budget_for_route(ctx, plan, start_idx=act_i)
            if did_reroute:
                reroute_cooldown_until = act_i + 12
            tgt_yaw = _wrap_angle(act.yaw_world + live_yaw_flip)

        # Live Panda joint-7 safety guard: unwind by ±pi ONLY if downstream horizon also clears pillars!
        if plan.uses_yaw_avoidance and ctx.current.joints is not None and len(ctx.current.joints) >= 7:
            j7 = float(ctx.current.joints[6])
            dy = _wrap_angle(tgt_yaw - cur_yaw)
            if abs(j7 - dy) > 2.62 and _can_flip_downstream(
                plan, act_i, z_draw_live, live_yaw_flip, exec_tool, hand_model, live_pillars
            ):
                flipped_yaw = _wrap_angle(tgt_yaw + np.pi)
                unwind_delta = np.pi if j7 > 0 else -np.pi
                z_lift = hand_model.safe_lift_endpoint_z(act.endpoint_xy, plan.base_rot, exec_tool, live_pillars, z_margin_m=0.014)
                z_lift = max(z_lift, z_draw_live + 0.036)
                cont, spun = _execute_lift_turn(
                    ctx,
                    act.endpoint_xy,
                    z_draw_live,
                    z_lift,
                    cur_yaw,
                    flipped_yaw,
                    plan.base_rot,
                    exec_tool,
                    hand_model,
                    live_pillars,
                    preferred_delta=unwind_delta,
                )
                if not cont:
                    break
                if spun:
                    live_yaw_flip = _wrap_angle(live_yaw_flip + np.pi)
                    cur_yaw = flipped_yaw
                live_pillars, shifts_m = pillar_tracker.update(ctx.current)
                continue

        # Continuous streaming servo: avoid stopping to settle on intermediate 5mm waypoints!
        pose_tgt = tcp_pose_for_endpoint(np.r_[act.endpoint_xy, z_draw_live], tgt_yaw, plan.base_rot, exec_tool)
        cur_tcp = ctx.current.tcp
        dist = float(np.linalg.norm(pose_tgt[:3] - cur_tcp[:3]))
        ang = float((Rotation.from_euler("xyz", pose_tgt[3:6]) * Rotation.from_euler("xyz", cur_tcp[3:6]).inv()).magnitude())
        # Skip redundant dense waypoint if already within 4.5mm & 0.05 rad (keeps brisk smooth drawing pace!)
        if dist < 0.0045 and ang < 0.05 and act_i < len(plan.actions) - 1:
            cur_yaw = tgt_yaw
            continue
        if dist <= draw_stride * 1.25 and ang <= 0.12:
            if not _act_safe(ctx, pose_tgt) and ctx.current.terminal:
                break
        else:
            if not _move_pose_smooth(
                ctx,
                pose_tgt,
                max_step_m=draw_stride,
                max_rot_rad=0.10,
                tol_m=0.0055,
                tol_rad=0.06,
                max_ticks=6,
                stall_limit=3,
                lock_z=True,
            ) and ctx.current.terminal:
                break
        cur_yaw = tgt_yaw

    # Final arrival settle + dwell in contact until native terminal success registers
    if not ctx.current.terminal:
        end_act = plan.actions[-1]
        end_pose = tcp_pose_for_endpoint(np.r_[end_act.endpoint_xy, z_draw_live], cur_yaw, plan.base_rot, exec_tool)
        _move_pose_smooth(ctx, end_pose, max_step_m=0.006, max_rot_rad=0.08, tol_m=0.002, tol_rad=0.03, max_ticks=18, lock_z=True)
        # Hold smoothly at end_pose (covers simulator dot-activation/evaluation latency of ~6-12 ticks)
        for _ in range(20):
            if ctx.current.terminal:
                break
            if not _act_safe(ctx, end_pose):
                break
        # If still not terminal (e.g. slight noisy-depth final-dot offset), trace a tiny safe 4mm tabletop micro-circle
        if not ctx.current.terminal:
            live_pillars, _ = pillar_tracker.update(ctx.current)
            for theta in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
                if ctx.current.terminal:
                    break
                cand_xy = end_act.endpoint_xy + 0.004 * np.array([np.cos(theta), np.sin(theta)])
                if hand_model.min_clearance(np.r_[cand_xy, z_draw_live], cur_yaw, plan.base_rot, exec_tool, live_pillars) < 0.008:
                    continue
                cand_pose = tcp_pose_for_endpoint(np.r_[cand_xy, z_draw_live], cur_yaw, plan.base_rot, exec_tool)
                if not _act_safe(ctx, cand_pose):
                    break

    return {"summary": ctx.summary()}
