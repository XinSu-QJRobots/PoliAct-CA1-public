"""PatternLock policy entrypoint."""
from __future__ import annotations

from typing import Any

import numpy as np

from poliact.contracts import ActionRejected, EpisodeEnded, NeedObservation
from poliact.runtime import EpisodeContext

from .board import (
    SupportPlane,
    detect_board_grid,
    detect_board_grid_multiframe,
    estimate_support_plane,
    register_boards,
)
from .executor import execute_pattern
from .pattern import extract_pattern_plan
from .tool import calibrate_stick, calibrate_stick_from_front, calibrate_stick_multiframe

ACTION_SPACE = "joint_servo"


def _detect_exec_grid_with_recovery(ctx: EpisodeContext, support: SupportPlane) -> Any:
    """Detect execution board lattice, lifting smoothly to a clearer vantage if the arm occludes frame 0."""
    try:
        return detect_board_grid(ctx.current, ctx.perception, support)
    except NeedObservation as first_err:
        last_err: Exception = first_err

    # If the arm/stick occludes the board at frame 0, retreat upward along support normal to re-observe.
    ctx.enable_motion_recovery(max_backoffs=3)
    for dh in (0.12, 0.22):
        if ctx.current.terminal:
            break
        cur_tcp = ctx.current.tcp.copy()
        next_h = float(support.height(cur_tcp[:3])) + dh
        next_xyz = support.point_at_height(cur_tcp[:2], next_h)
        try:
            ctx.move(next_xyz, cur_tcp[3:6], max_step_m=0.028, tolerance_m=0.01, max_ticks=35)
        except (NeedObservation, ActionRejected):
            continue
        try:
            sup_new = estimate_support_plane(ctx.current, ctx.perception)
            return detect_board_grid(ctx.current, ctx.perception, sup_new)
        except NeedObservation as exc:
            last_err = exc
    raise last_err


def _calibrate_exec_stick_with_recovery(
    ctx: EpisodeContext,
    support: SupportPlane,
    *,
    dot_h_top: float,
    radius_hint_m: float | None = None,
) -> dict[str, Any]:
    """Calibrate execution stick from wrist/front camera with safe incremental lowering if initially clipped."""
    for fn in (calibrate_stick, calibrate_stick_from_front):
        try:
            return fn(ctx.current, support, dot_h_top=dot_h_top, radius_hint_m=radius_hint_m)
        except NeedObservation:
            pass

    # If stick is completely clipped above front FOV and inside wrist near-plane, lower incrementally
    # in small safe steps relative to the support plane (never descending below safe clearance before calibration).
    ctx.enable_motion_recovery(max_backoffs=3)
    min_uncalibrated_tcp_h = dot_h_top + 0.28
    for _ in range(4):
        cur_tcp = ctx.current.tcp.copy()
        cur_h = float(support.height(cur_tcp[:3]))
        if cur_h <= min_uncalibrated_tcp_h + 0.01:
            break
        next_h = max(min_uncalibrated_tcp_h, cur_h - 0.06)
        next_xyz = support.point_at_height(cur_tcp[:2], next_h)
        try:
            ctx.move(next_xyz, cur_tcp[3:6], max_step_m=0.025, tolerance_m=0.01, max_ticks=30)
        except (NeedObservation, ActionRejected):
            break
        for fn in (calibrate_stick_from_front, calibrate_stick):
            try:
                return fn(ctx.current, support, dot_h_top=dot_h_top, radius_hint_m=radius_hint_m)
            except NeedObservation:
                continue

    raise NeedObservation("Unable to calibrate execution drawing stick from wrist or front RGB-D")


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    try:
        demo_frames = ctx.demo_frames
        if not demo_frames:
            raise NeedObservation("Conditioning demonstration frames are required")

        # 1. Calibrate support planes & board dot lattices (with multi-frame demo & clear-vantage exec recovery)
        demo_support = estimate_support_plane(demo_frames[0], ctx.perception)
        exec_support = estimate_support_plane(ctx.current, ctx.perception)
        demo_grid, demo_board_idx = detect_board_grid_multiframe(demo_frames, ctx.perception, demo_support)
        exec_grid = _detect_exec_grid_with_recovery(ctx, exec_support)
        board_reg = register_boards(demo_grid, exec_grid)

        # 2. Calibrate rigid drawing sticks in both phases
        demo_tool = calibrate_stick_multiframe(demo_frames, demo_grid.support, dot_h_top=demo_grid.h_top_med)
        exec_tool = _calibrate_exec_stick_with_recovery(
            ctx,
            exec_grid.support,
            dot_h_top=exec_grid.h_top_med,
            radius_hint_m=demo_tool.get("radius_m"),
        )

        # 3. Extract demonstrated pattern & transfer onto execution board
        plan = extract_pattern_plan(demo_frames, demo_grid, exec_grid, demo_tool, board_reg)

        ctx.log(
            "pattern_plan",
            demo_board_frame=demo_board_idx,
            demo_grid=(demo_grid.n_rows, demo_grid.n_cols),
            exec_grid=(exec_grid.n_rows, exec_grid.n_cols),
            board_scale=round(float(board_reg["registration"]["scale"]), 4),
            board_angle_deg=round(float(np.degrees(board_reg["angle_rad"])), 2),
            n_vertices=len(plan.exec_vertices_rc),
            visual_confirmed=plan.visual_confirmed_count,
            kinematic_added=plan.kinematic_count,
            dh_tip_to_dot_m=round(plan.dh_tip_to_dot_m, 4),
            exec_tool_source=exec_tool.get("source"),
        )

        # 4. Execute transferred pattern with vertical stick & closed-loop contact verification
        exec_info = execute_pattern(ctx, plan, exec_grid, exec_tool)
        return {"summary": ctx.summary(), "execution": exec_info}
    except EpisodeEnded as exc:
        return {"summary": ctx.summary(), "terminal": str(exc)}
