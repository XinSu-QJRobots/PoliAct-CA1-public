"""Closed-loop vertical-stick execution controller with full-SO(2) axial-yaw IK recovery."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from poliact.contracts import ActionRejected, EpisodeEnded
from .board import BoardDot, BoardGrid
from .pattern import PatternPlan, estimate_board_l_shift, measure_dot_activation
from .tool import (
    rotate_about_normal,
    stick_axis_world,
    stick_endpoint_world,
    tcp_pose_for_endpoint,
    vertical_tcp_rotation,
)


def _step_to_pose(ctx: Any, pose_6d: np.ndarray, gripper: float = 0.0) -> bool:
    """Send one bounded 7D Cartesian joint-servo step; return True if executed."""
    if ctx.current is not None and ctx.current.terminal:
        return False
    ctx.act(np.r_[pose_6d[:6], float(gripper)])
    return True


def _try_axial_yaw_recovery(
    ctx: Any,
    cur_end: np.ndarray,
    d_pos: np.ndarray,
    frac_p: float,
    r_vertical_base: Rotation,
    cur_yaw: float,
    tool_model: dict[str, Any],
    table_normal: np.ndarray,
) -> tuple[bool, float]:
    """Recover from IK ActionRejected using distinct vertical-axis SO(2) rotations without duplicate clamping."""
    # Level 1: Direct distinct single-step vertical-axis yaw offsets (each strictly distinct in [-0.18, +0.18] rad)
    for dyaw in (0.05, -0.05, 0.10, -0.10, 0.16, -0.16):
        cand_yaw = cur_yaw + dyaw
        cand_rot = rotate_about_normal(r_vertical_base, cand_yaw, table_normal)
        for scale in (1.0, 0.5, 0.25):
            cand_end = cur_end + d_pos * (frac_p * scale)
            try:
                pose = tcp_pose_for_endpoint(cand_end, cand_rot, tool_model)
                _step_to_pose(ctx, pose)
                return True, cand_yaw
            except ActionRejected:
                continue

    # Level 2: Progressive multi-tick in-place re-yaw across full [-pi, pi] around vertical stick axis
    # Keeps physical stick strictly vertical and tip pinned while walking wrist joints away from limits.
    yaw_step = 0.12
    for direction in (1.0, -1.0):
        trial_yaw = cur_yaw
        moved_any = False
        for _ in range(14):  # up to ~96 deg per direction (~192 deg span total)
            if ctx.current.terminal:
                return True, trial_yaw
            next_yaw = trial_yaw + direction * yaw_step
            cand_rot = rotate_about_normal(r_vertical_base, next_yaw, table_normal)
            # First test if we can simultaneously advance toward target at this yaw
            try:
                pose_adv = tcp_pose_for_endpoint(cur_end + d_pos * (frac_p * 0.5), cand_rot, tool_model)
                _step_to_pose(ctx, pose_adv)
                return True, next_yaw
            except ActionRejected:
                pass
            # Otherwise step pure axial yaw in place (tip pinned) to unwind wrist joints
            try:
                pose_pin = tcp_pose_for_endpoint(cur_end, cand_rot, tool_model)
                _step_to_pose(ctx, pose_pin)
                trial_yaw = next_yaw
                moved_any = True
            except ActionRejected:
                break
        if moved_any:
            return True, trial_yaw

    return False, cur_yaw


def _move_endpoint_segment(
    ctx: Any,
    target_end_xyz: np.ndarray,
    r_vertical_base: Rotation,
    active_yaw: float,
    tool_model: dict[str, Any],
    table_normal: np.ndarray,
    *,
    max_step_m: float = 0.008,
    max_angle_rad: float = 0.08,
    pos_tol_m: float = 0.0035,
    rot_tol_rad: float = 0.03,
    max_ticks: int = 200,
) -> tuple[float, bool]:
    """Move stick distal endpoint smoothly along a straight 3D segment while keeping the shaft vertical."""
    cur_yaw = float(active_yaw)
    r_goal = rotate_about_normal(r_vertical_base, cur_yaw, table_normal)
    stalled = 0
    last_err = float("inf")
    re_yaw_attempts = 0

    for _ in range(int(max_ticks)):
        if ctx.current.terminal:
            return cur_yaw, True
        cur_tcp = ctx.current.tcp
        cur_end = stick_endpoint_world(cur_tcp, tool_model)
        cur_rot = Rotation.from_euler("xyz", cur_tcp[3:6])

        d_pos = target_end_xyz - cur_end
        dist = float(np.linalg.norm(d_pos))
        rotvec = (r_goal * cur_rot.inv()).as_rotvec()
        ang = float(np.linalg.norm(rotvec))

        if dist <= pos_tol_m and ang <= rot_tol_rad:
            return cur_yaw, True

        frac_p = min(1.0, max_step_m / max(dist, 1e-10))
        next_end = cur_end + d_pos * frac_p
        frac_r = min(1.0, max_angle_rad / max(ang, 1e-10))
        next_rot = Rotation.from_rotvec(rotvec * frac_r) * cur_rot

        try:
            pose = tcp_pose_for_endpoint(next_end, next_rot, tool_model)
            _step_to_pose(ctx, pose)
        except ActionRejected:
            ok, cur_yaw = _try_axial_yaw_recovery(
                ctx, cur_end, d_pos, frac_p, r_vertical_base, cur_yaw, tool_model, table_normal
            )
            r_goal = rotate_about_normal(r_vertical_base, cur_yaw, table_normal)
            if not ok:
                # Degrade gracefully instead of crashing the episode on an unreachable point
                return cur_yaw, False

        if ctx.current.terminal:
            return cur_yaw, True

        new_end = stick_endpoint_world(ctx.current.tcp, tool_model)
        new_rot = Rotation.from_euler("xyz", ctx.current.tcp[3:6])
        new_err = float(np.linalg.norm(target_end_xyz - new_end)) + 0.05 * float((r_goal * new_rot.inv()).magnitude())
        stalled = stalled + 1 if new_err >= last_err - 0.00015 else 0
        last_err = new_err
        if stalled >= 16:
            if float(np.linalg.norm(target_end_xyz - new_end)) <= pos_tol_m * 2.0:
                return cur_yaw, True
            if re_yaw_attempts >= 2:
                return cur_yaw, False
            re_yaw_attempts += 1
            stalled = 0
            ok, cur_yaw = _try_axial_yaw_recovery(
                ctx, new_end, target_end_xyz - new_end, min(1.0, 0.005 / max(float(np.linalg.norm(target_end_xyz - new_end)), 1e-10)),
                r_vertical_base, cur_yaw, tool_model, table_normal,
            )
            r_goal = rotate_about_normal(r_vertical_base, cur_yaw, table_normal)
            if not ok:
                return cur_yaw, False

    final_dist = float(np.linalg.norm(target_end_xyz - stick_endpoint_world(ctx.current.tcp, tool_model)))
    return cur_yaw, final_dist <= pos_tol_m * 2.5


def _dwell_on_vertex(
    ctx: Any,
    target_end_xyz: np.ndarray,
    r_vertical_base: Rotation,
    active_yaw: float,
    tool_model: dict[str, Any],
    table_normal: np.ndarray,
    dot: BoardDot | None,
    exec_grid: BoardGrid,
    *,
    base_dwell_ticks: int,
    max_dwell_ticks: int,
    was_already_active: bool,
    is_final: bool,
) -> tuple[bool, float]:
    """Hold stick tip steady on a vertex dot, counting dwell ticks strictly after tip settles on the dot."""
    cur_yaw = float(active_yaw)
    r_goal = rotate_about_normal(r_vertical_base, cur_yaw, table_normal)
    pose = tcp_pose_for_endpoint(target_end_xyz, r_goal, tool_model)

    confirmed = False
    streak = 0
    settled_ticks = 0
    required_settled = max_dwell_ticks if is_final else max(base_dwell_ticks, 8)
    # Allow extra settling headroom so travel/PD convergence ticks never cut short the required dwell
    total_cap = required_settled + 14

    for _ in range(int(total_cap)):
        if ctx.current.terminal:
            return True, cur_yaw
        try:
            _step_to_pose(ctx, pose)
        except ActionRejected:
            try:
                _step_to_pose(ctx, ctx.current.tcp)
            except ActionRejected:
                break
        if ctx.current.terminal:
            return True, cur_yaw

        cur_end = stick_endpoint_world(ctx.current.tcp, tool_model)
        if float(np.linalg.norm(cur_end[:2] - target_end_xyz[:2])) <= 0.006:
            settled_ticks += 1

        if dot is not None and not was_already_active:
            l_shift = estimate_board_l_shift(ctx.current, exec_grid)
            frac, n_act, n_unocc = measure_dot_activation(
                ctx.current, dot, exec_grid.inactive_lab_median, board_l_shift=l_shift
            )
            if n_unocc >= 4 and frac >= 0.10 and n_act >= 3:
                streak += 1
                confirmed = True
                # Early exit as soon as activation is visually observed and tip is settled
                if not is_final and streak >= 1 and settled_ticks >= 2:
                    return True, cur_yaw
            else:
                streak = 0

        if settled_ticks >= required_settled:
            break

    return confirmed, cur_yaw


def execute_pattern(
    ctx: Any,
    plan: PatternPlan,
    exec_grid: BoardGrid,
    exec_tool: dict[str, Any],
) -> dict[str, Any]:
    """Execute the planned pattern while keeping the physical drawing stick vertical."""
    ctx.enable_motion_recovery(max_backoffs=3, min_translation_m=0.002, min_rotation_rad=0.01)

    sup = exec_grid.support
    table_normal = sup.normal
    r_vertical = vertical_tcp_rotation(ctx.current.tcp[3:6], exec_tool, table_normal)
    active_yaw = 0.0

    # Pure support-relative contact height: directly preserve demonstrated offset without upward clamping
    contact_h = exec_grid.h_top_med + plan.dh_tip_to_dot_m
    probe_floor_h = max(0.002, min(contact_h, exec_grid.h_top_med) - 0.002)

    dt = float(ctx.current.control_dt or 0.05)
    base_dwell_ticks = int(np.clip(round(plan.demo_dwell_s / dt), 7, 11))
    # Compensate PD servo lag (~0.4x per-tick step gain) so actual physical transit speed tracks ~6-9mm/tick,
    # passing swiftly over intermediate non-target dots without triggering accidental dwell activations.
    draw_step_m = float(np.clip(max(plan.demo_draw_speed_m_s * dt * 2.6, 0.016), 0.015, 0.024))

    start_xy = plan.exec_waypoints_xy[0]
    hover_h = contact_h + 0.085  # strictly relative to contact_h (no absolute world-Z floor)

    cur_end_0 = stick_endpoint_world(ctx.current.tcp, exec_tool)
    cur_h_0 = float(sup.height(cur_end_0))
    cur_axis_0 = stick_axis_world(ctx.current.tcp, exec_tool)
    tilt_0 = float(np.arccos(np.clip(abs(float(cur_axis_0 @ table_normal)), 0.0, 1.0)))
    already_engaged = (
        cur_h_0 <= contact_h + 0.025
        and float(np.linalg.norm(cur_end_0[:2] - start_xy)) <= 0.35 * exec_grid.spacing_m
        and tilt_0 <= 0.18
    )

    if not already_engaged:
        # Phase 1: Pre-orient stick strictly vertical while moving to hover above vertex 0
        active_yaw, _ = _move_endpoint_segment(
            ctx,
            sup.point_at_height(start_xy, hover_h),
            r_vertical,
            active_yaw,
            exec_tool,
            table_normal,
            max_step_m=0.032,
            max_angle_rad=0.10,
            pos_tol_m=0.008,
            rot_tol_rad=0.025,
            max_ticks=90,
        )
        if ctx.current.terminal:
            return {"status": "terminal_during_approach", "vertices_done": 0}

    # Phase 2: Vertical descent / alignment onto vertex 0
    active_yaw, _ = _move_endpoint_segment(
        ctx,
        sup.point_at_height(start_xy, contact_h),
        r_vertical,
        active_yaw,
        exec_tool,
        table_normal,
        max_step_m=0.020,
        max_angle_rad=0.06,
        pos_tol_m=0.003,
        rot_tol_rad=0.025,
        max_ticks=60,
    )
    if ctx.current.terminal:
        return {"status": "terminal_at_start", "vertices_done": 1}

    # Closed-loop initial contact confirmation & bounded Z auto-calibration on vertex 0.
    # Only skip vertex-0 dwell if the robot actually STARTED engaged on vertex 0 and vertex 0 is pre-lit
    # (prevents a static chromatic landmark dot on vertex 0 from bypassing dwell when approaching from above).
    v0_rc = plan.waypoint_rc[0]
    v0_dot = exec_grid.dots.get(v0_rc) if v0_rc is not None else None
    v0_already_active = False
    if already_engaged and v0_dot is not None:
        l_shift = estimate_board_l_shift(ctx.current, exec_grid)
        f0, na0, nu0 = measure_dot_activation(
            ctx.current, v0_dot, exec_grid.inactive_lab_median, board_l_shift=l_shift, is_prelit_dot=True
        )
        v0_already_active = nu0 >= 4 and f0 >= 0.10 and na0 >= 3

    if v0_already_active:
        confirmed = True
    else:
        confirmed, active_yaw = _dwell_on_vertex(
            ctx,
            sup.point_at_height(start_xy, contact_h),
            r_vertical,
            active_yaw,
            exec_tool,
            table_normal,
            v0_dot,
            exec_grid,
            base_dwell_ticks=base_dwell_ticks,
            max_dwell_ticks=base_dwell_ticks + 2,
            was_already_active=False,
            is_final=(len(plan.exec_waypoints_xy) == 1),
        )

    h_adjust_m = 0.0
    # Only run bounded downward Z-probe if demo actually exhibited measurable visual dot activation,
    # vertex 0 is unoccluded, and probing stays above probe_floor_h without stalling drawing continuity.
    if not confirmed and not ctx.current.terminal and v0_dot is not None and plan.visual_confirmed_count >= 1:
        l_shift = estimate_board_l_shift(ctx.current, exec_grid)
        _, _, n_unocc = measure_dot_activation(
            ctx.current, v0_dot, exec_grid.inactive_lab_median, board_l_shift=l_shift
        )
        if n_unocc >= 6:
            cur_probe_h = contact_h
            for dh in (-0.004, -0.008):
                cand_h = max(contact_h + dh, probe_floor_h)
                if cand_h >= cur_probe_h - 0.001:
                    break
                cur_probe_h = cand_h
                active_yaw, _ = _move_endpoint_segment(
                    ctx,
                    sup.point_at_height(start_xy, cand_h),
                    r_vertical,
                    active_yaw,
                    exec_tool,
                    table_normal,
                    max_step_m=0.010,
                    pos_tol_m=0.0025,
                    max_ticks=15,
                )
                ok, active_yaw = _dwell_on_vertex(
                    ctx,
                    sup.point_at_height(start_xy, cand_h),
                    r_vertical,
                    active_yaw,
                    exec_tool,
                    table_normal,
                    v0_dot,
                    exec_grid,
                    base_dwell_ticks=7,
                    max_dwell_ticks=8,
                    was_already_active=False,
                    is_final=False,
                )
                if ok or ctx.current.terminal:
                    h_adjust_m = cand_h - contact_h
                    contact_h = cand_h
                    confirmed = True
                    break

    vertices_done = 1
    n_wps = len(plan.exec_waypoints_xy)

    # Phase 3: Continuous straight-line segment tracing & vertex activation
    for idx in range(1, n_wps):
        if ctx.current.terminal:
            break
        wp_xy = plan.exec_waypoints_xy[idx]
        is_vert = plan.waypoint_is_vertex[idx]
        rc = plan.waypoint_rc[idx]
        dot = exec_grid.dots.get(rc) if rc is not None else None
        is_final = idx == n_wps - 1

        was_active = False
        if dot is not None:
            l_shift = estimate_board_l_shift(ctx.current, exec_grid)
            frac_pre, n_act_pre, n_unocc_pre = measure_dot_activation(
                ctx.current, dot, exec_grid.inactive_lab_median, board_l_shift=l_shift
            )
            was_active = n_unocc_pre >= 4 and frac_pre >= 0.10 and n_act_pre >= 3

        target_xyz = sup.point_at_height(wp_xy, contact_h)
        cur_end = stick_endpoint_world(ctx.current.tcp, exec_tool)
        seg_len = float(np.linalg.norm(target_xyz[:2] - cur_end[:2]))
        # Generous tick budget accounting for PD gain (~0.35x) so segment travel never terminates short of vertex
        seg_ticks = max(45, int(np.ceil(seg_len / max(draw_step_m * 0.25, 0.003))) + 40)

        active_yaw, _ = _move_endpoint_segment(
            ctx,
            target_xyz,
            r_vertical,
            active_yaw,
            exec_tool,
            table_normal,
            max_step_m=draw_step_m,
            max_angle_rad=0.06,
            pos_tol_m=0.0035 if is_vert else 0.008,
            rot_tol_rad=0.03,
            max_ticks=seg_ticks,
        )
        if ctx.current.terminal:
            vertices_done += int(is_vert)
            break

        if is_vert:
            _, active_yaw = _dwell_on_vertex(
                ctx,
                target_xyz,
                r_vertical,
                active_yaw,
                exec_tool,
                table_normal,
                dot,
                exec_grid,
                base_dwell_ticks=base_dwell_ticks,
                max_dwell_ticks=18 if is_final else base_dwell_ticks + 2,
                was_already_active=was_active,
                is_final=is_final,
            )
            vertices_done += 1

    # Brief terminal hold at final vertex if simulator hasn't terminated yet
    if not ctx.current.terminal:
        final_xy = plan.exec_waypoints_xy[-1]
        r_goal = rotate_about_normal(r_vertical, active_yaw, table_normal)
        pose = tcp_pose_for_endpoint(sup.point_at_height(final_xy, contact_h), r_goal, exec_tool)
        for _ in range(10):
            if ctx.current.terminal:
                break
            try:
                _step_to_pose(ctx, pose)
            except (ActionRejected, EpisodeEnded):
                break

    return {
        "status": ctx.current.terminal or "completed_plan",
        "vertices_done": vertices_done,
        "vertices_total": len(plan.exec_vertices_rc),
        "contact_h_m": float(contact_h),
        "h_adjust_m": float(h_adjust_m),
        "final_yaw_offset_rad": float(active_yaw),
    }
