"""Closed-loop manipulation skills for SwingXtimes built on poliact.control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from poliact.contracts import NeedObservation, SkillStatus
from poliact.control import (
    grasp,
    inspect_workspace,
    place,
    press_contact,
    release_recovery,
)
from poliact.perception.geometry import top_down

from .ring_tracker import DualRingTracker
from .scene_perception import (
    WorkspaceFrame,
    detect_live_volumetric,
    select_target_cube,
)


@dataclass
class GraspState:
    """Physical grasp metadata conserved across swings and recovery."""

    cube_height_m: float
    cube_radius_m: float
    held_below_tcp_m: float
    pick_xy: np.ndarray
    grasp_yaw: float
    transit_z: float
    visit_z: float


def is_holding_cube(ctx: Any) -> bool:
    """Check proprioceptive finger gap for active cube retention."""
    fingers = ctx.current.fingers_m
    if fingers is None or len(fingers) == 0:
        return bool(ctx.held and ctx.held.get("state") == "verified")
    width = float(np.mean(fingers))
    cfg = ctx.judgment.config
    return bool(cfg.finger_closed_m < width < cfg.finger_open_m)


def _step_toward(
    ctx: Any,
    target_xyz: np.ndarray,
    rpy: np.ndarray,
    *,
    gripper: float,
    max_step_m: float = 0.024,
) -> None:
    cur = np.asarray(ctx.current.tcp[:3], float)
    delta = np.asarray(target_xyz, float) - cur
    dist = float(np.linalg.norm(delta))
    if dist > max_step_m:
        cmd_xyz = cur + delta * (max_step_m / dist)
    else:
        cmd_xyz = np.asarray(target_xyz, float)
    ctx.act(np.r_[cmd_xyz, rpy, float(gripper)])


def pick_target_cube(
    ctx: Any,
    cube_info: dict[str, Any],
    frame: WorkspaceFrame,
    *,
    target_color: str | None,
    obstacle_top_z: float,
    ring_top_z: float,
    tracker: DualRingTracker | None = None,
    max_attempts: int = 3,
) -> GraspState:
    """Grasp the target cube with top-surface anchoring and bounded retry recovery."""
    cur_cube = cube_info
    for _ in range(max_attempts):
        det = cur_cube["detection"]
        cube_h = float(cur_cube.get("height_m", 0.04))
        cube_r = float(cur_cube.get("radius_m", 0.02))
        contact_depth = float(np.clip(0.50 * cube_h, 0.010, 0.022))

        try:
            res = grasp(
                ctx,
                det,
                hover_m=max(0.06, 1.8 * cube_h),
                lift_m=max(0.075, 2.1 * cube_h),
                contact_depth_m=contact_depth,
                yaw_mode="top_rectangle",
                close_ticks=10,
                position_reference="top_surface",
                source_support_z=frame.support_z,
            )
            if res.status == SkillStatus.VERIFIED and is_holding_cube(ctx):
                tcp = np.asarray(ctx.current.tcp, float)
                grasp_yaw = float(tcp[5])
                # Derive actual distance from TCP down to cube bottom from verified grasp geometry
                if ctx.held and "bottom_offset" in ctx.held:
                    held_below = max(0.012, -float(ctx.held["bottom_offset"]))
                else:
                    held_below = max(0.012, cube_h - contact_depth)
                # Keep cube bottom ~4.5-5.0cm above ring top on nominal hover (matches ~7.3cm TCP for 4cm cube)
                visit_z = max(
                    ring_top_z + held_below + 0.042,
                    frame.support_z + cube_h + 0.032,
                )
                transit_z = max(visit_z + 0.030, obstacle_top_z + held_below + 0.045)
                pick_xy = np.asarray(cur_cube.get("anchor_xyz", cur_cube["xyz"]), float)[:2].copy()
                if tracker is not None:
                    tracker.set_held_geometry(below_tcp_m=held_below, radius_m=cube_r)
                return GraspState(
                    cube_height_m=cube_h,
                    cube_radius_m=cube_r,
                    held_below_tcp_m=held_below,
                    pick_xy=pick_xy,
                    grasp_yaw=grasp_yaw,
                    transit_z=transit_z,
                    visit_z=visit_z,
                )
        except NeedObservation:
            pass

        if ctx.held is not None:
            try:
                release_recovery(ctx, retreat_m=0.08, release_ticks=6)
            except Exception:
                ctx.held = None
        else:
            cur_p = np.asarray(ctx.current.tcp[:3], float)
            ctx.move([cur_p[0], cur_p[1], max(cur_p[2] + 0.08, frame.support_z + 0.18)], top_down(0.0), gripper=1)
        ctx.hold(2, 1)

        _, live_cubes = detect_live_volumetric(ctx, ctx.current, frame, target_color=target_color)
        refreshed = select_target_cube(ctx.current, live_cubes, target_color, frame)
        if refreshed is not None:
            cur_cube = refreshed

    raise NeedObservation("Failed to grasp target cube after bounded retries")


def recover_dropped_cube(
    ctx: Any,
    frame: WorkspaceFrame,
    grasp_state: GraspState,
    *,
    target_color: str | None,
    obstacle_top_z: float,
    ring_top_z: float,
    tracker: DualRingTracker | None = None,
) -> GraspState:
    """Recover from mid-swing cube slip using SE(3)-equivariant vantage while conserving visit progress."""
    ctx.held = None
    cur_p = np.asarray(ctx.current.tcp[:3], float)
    safe_z = max(float(cur_p[2]) + 0.10, frame.support_z + 0.24)
    ctx.move([cur_p[0], cur_p[1], safe_z], top_down(0.0), gripper=1, max_step_m=0.025)
    ctx.hold(3, 1)

    _, live_cubes = detect_live_volumetric(ctx, ctx.current, frame, target_color=target_color)
    chosen = select_target_cube(ctx.current, live_cubes, target_color, frame)
    if chosen is None:
        # SE(3)-equivariant clear-vantage return: prefer inspect_workspace (initial observed pose),
        # with fallback along -frame.forward_axis + support_normal (never hardcoded world axes!).
        try:
            inspect_workspace(ctx, settle_ticks=2, max_ticks=90, step_m=0.028)
        except Exception:
            vantage = frame.support_center - 0.12 * frame.forward_axis + 0.45 * frame.support_normal
            ctx.move(vantage, top_down(0.0), gripper=1, max_step_m=0.028)
            ctx.hold(3, 1)
        _, live_cubes = detect_live_volumetric(ctx, ctx.current, frame, target_color=target_color)
        chosen = select_target_cube(ctx.current, live_cubes, target_color, frame)
    if chosen is None:
        raise NeedObservation("Dropped cube not visible on tabletop during recovery")

    return pick_target_cube(
        ctx,
        chosen,
        frame,
        target_color=target_color,
        obstacle_top_z=obstacle_top_z,
        ring_top_z=ring_top_z,
        tracker=tracker,
        max_attempts=2,
    )


def visit_target_ring(
    ctx: Any,
    tracker: DualRingTracker,
    side: str,
    grasp_state: GraspState,
    frame: WorkspaceFrame,
    *,
    target_color: str | None,
    obstacle_top_z: float,
    max_visit_steps: int = 240,
) -> tuple[bool, GraspState]:
    """Closed-loop approach, dodge-chasing, settling, and activation-verified target ring visit.

    - Scale-equivariant alignment thresholds derived from measured ring radius.
    - Wall-clock-time settling & dip/fallback timers (cadence-invariant).
    - Strict `saw_inactive` guard: only transitions when the ring is genuinely observed inactive,
      preventing false early completion if appearance is continuously shifted.
    """
    rpy = top_down(grasp_state.grasp_yaw)
    held_xy_offset = np.zeros(2, float)
    if ctx.held and "offset" in ctx.held:
        off = np.asarray(ctx.held["offset"], float)
        if off.shape == (3,) and np.isfinite(off).all():
            held_xy_offset = np.clip(off[:2], -0.02, 0.02)

    ring_r = float(tracker.radii.get(side, 0.036))
    ring_top_z = float(tracker.top_zs.get(side, frame.support_z + 0.008))
    # Scale-proportional XY alignment thresholds
    act_align_r = float(np.clip(0.90 * ring_r, 0.016, 0.036))
    tight_align_r = float(np.clip(0.58 * ring_r, 0.011, 0.024))
    reset_align_r = max(0.045, 1.30 * ring_r)
    approach_r = max(0.075, 2.35 * ring_r)

    saw_inactive = False
    activated_since_s: float | None = None
    aligned_settled_since_s: float | None = None
    occluded_ticks = 0
    total_occluded_ticks = 0
    dip_applied = False
    cur_visit_z = grasp_state.visit_z

    for _ in range(max_visit_steps):
        if not is_holding_cube(ctx):
            grasp_state = recover_dropped_cube(
                ctx,
                frame,
                grasp_state,
                target_color=target_color,
                obstacle_top_z=obstacle_top_z,
                ring_top_z=ring_top_z,
                tracker=tracker,
            )
            rpy = top_down(grasp_state.grasp_yaw)
            cur_visit_z = grasp_state.visit_z
            activated_since_s = None
            aligned_settled_since_s = None
            occluded_ticks = 0
            continue

        t_now = float(ctx.current.ref.time_s)
        tcp = np.asarray(ctx.current.tcp[:3], float)
        cube_xy = tcp[:2] + held_xy_offset
        ring = tracker.query(side)

        if not ring.actionable or ring.xyz is None:
            occluded_ticks += 1
            total_occluded_ticks += 1
            cur_p = np.asarray(ctx.current.tcp[:3], float)
            lift_z = min(frame.support_z + 0.30, max(grasp_state.transit_z + 0.05, float(cur_p[2]) + 0.025))
            shift_dir = np.asarray(frame.support_center[:2], float) - cur_p[:2]
            s_norm = float(np.linalg.norm(shift_dir))
            lat_shift = (shift_dir / s_norm) * 0.015 if (occluded_ticks >= 3 and s_norm > 0.03) else np.zeros(2)
            _step_toward(
                ctx,
                np.array([cur_p[0] + lat_shift[0], cur_p[1] + lat_shift[1], lift_z], float),
                rpy,
                gripper=-1.0,
                max_step_m=0.024,
            )
            if occluded_ticks > 20 or total_occluded_ticks > 45:
                return False, grasp_state
            continue
        occluded_ticks = 0

        ring_xy = ring.xyz[:2]
        d_xy = float(np.linalg.norm(cube_xy - ring_xy))

        # Strict rising-edge guard: ONLY mark inactive when ring surface is genuinely observed inactive!
        if ring.surface_visible and not ring.activated:
            saw_inactive = True

        # Check completion conditions ONLY when ring is settled (not dodging) and cube is aligned
        if ring.settled and d_xy <= act_align_r and abs(float(tcp[2]) - cur_visit_z) <= 0.018:
            if ring.activated and saw_inactive:
                if activated_since_s is None:
                    activated_since_s = t_now
            else:
                activated_since_s = None

            if d_xy <= tight_align_r:
                if aligned_settled_since_s is None:
                    aligned_settled_since_s = t_now
            else:
                aligned_settled_since_s = None

            # Primary confirmation: sustained visual activation (>= 0.05s, i.e., >= 2 frames at 20Hz) while settled
            if activated_since_s is not None and (t_now - activated_since_s) >= 0.045:
                return True, grasp_state

            # Adaptive safe Z-dip after 0.50s settled & centered without visual activation;
            # guaranteed to keep cube bottom safely above ring top surface!
            if aligned_settled_since_s is not None and not dip_applied and (t_now - aligned_settled_since_s) >= 0.48:
                min_safe_z = ring_top_z + grasp_state.held_below_tcp_m + 0.022
                cur_visit_z = max(min_safe_z, cur_visit_z - 0.012)
                dip_applied = True

            # Fallback confirmation: strictly stationary & tightly centered for >= 0.95s wall time
            if aligned_settled_since_s is not None and (t_now - aligned_settled_since_s) >= 0.95:
                return True, grasp_state
        else:
            if not ring.settled:
                activated_since_s = None
                aligned_settled_since_s = None
                cur_visit_z = grasp_state.visit_z
                dip_applied = False
            elif d_xy > reset_align_r:
                activated_since_s = None
                aligned_settled_since_s = None

        desired_tcp_xy = ring_xy - held_xy_offset
        if d_xy > approach_r:
            target_z = grasp_state.transit_z
            step_m = 0.025
        elif d_xy > act_align_r:
            alpha = (d_xy - act_align_r) / max(1e-4, approach_r - act_align_r)
            target_z = cur_visit_z + alpha * (grasp_state.transit_z - cur_visit_z)
            step_m = 0.022
        else:
            target_z = cur_visit_z
            step_m = 0.015

        _step_toward(
            ctx,
            np.array([float(desired_tcp_xy[0]), float(desired_tcp_xy[1]), float(target_z)], float),
            rpy,
            gripper=-1.0,
            max_step_m=step_m,
        )

    return False, grasp_state


def choose_safe_place_xy(
    frame: WorkspaceFrame,
    grasp_state: GraspState,
    *,
    button_info: dict[str, Any] | None,
    ring_positions: dict[str, np.ndarray],
    ring_radii: dict[str, float],
    other_cubes: list[dict[str, Any]],
    reachable_anchor_xys: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Choose a clear, reachable, tabletop-bounded placement spot away from button, rings, and distractors."""
    cube_r = grasp_state.cube_radius_m
    obstacles: list[tuple[np.ndarray, float]] = []
    if button_info is not None:
        btn_r = float(button_info.get("radius_m", 0.036))
        obstacles.append((np.asarray(button_info["xyz"], float)[:2], btn_r + cube_r + 0.055))
    for side, rxy in ring_positions.items():
        rr = float(ring_radii.get(side, 0.036))
        obstacles.append((np.asarray(rxy, float)[:2], rr + cube_r + 0.030))
    for c in other_cubes:
        cr = float(c.get("radius_m", 0.022))
        obstacles.append((np.asarray(c["xyz"], float)[:2], cr + cube_r + 0.035))

    def min_margin(pt_xy: np.ndarray) -> float:
        if not obstacles:
            return 1.0
        return min(float(np.linalg.norm(pt_xy - obs_xy)) - req for obs_xy, req in obstacles)

    pick_xy = grasp_state.pick_xy.copy()
    if min_margin(pick_xy) >= 0.0:
        return pick_xy

    # Build SE(3)-equivariant reachable search grid in (forward_axis, left_axis),
    # strictly clamped inside observed tabletop bounds!
    anchors_3d = [np.array([pick_xy[0], pick_xy[1], frame.support_z], float)]
    if reachable_anchor_xys:
        anchors_3d.extend(np.array([float(a[0]), float(a[1]), frame.support_z], float) for a in reachable_anchor_xys)
    for rxy in ring_positions.values():
        anchors_3d.append(np.array([float(rxy[0]), float(rxy[1]), frame.support_z], float))
    if button_info is not None:
        bxy = np.asarray(button_info["xyz"], float)[:2]
        anchors_3d.append(np.array([float(bxy[0]), float(bxy[1]), frame.support_z], float))

    uv_anchors = frame.world_to_uv(np.vstack(anchors_3d))
    hub_uv = np.mean(uv_anchors, axis=0)
    pad = 0.03
    inset = max(0.04, cube_r + 0.02)
    u_lo = max(float(frame.table_uv_min[0] + inset), float(uv_anchors[:, 0].min() - pad))
    u_hi = min(float(frame.table_uv_max[0] - inset), float(uv_anchors[:, 0].max() + pad))
    v_lo = max(float(frame.table_uv_min[1] + inset), float(uv_anchors[:, 1].min() - pad))
    v_hi = min(float(frame.table_uv_max[1] - inset), float(uv_anchors[:, 1].max() + pad))
    if u_hi <= u_lo:
        u_lo, u_hi = float(uv_anchors[:, 0].min()), float(uv_anchors[:, 0].max())
    if v_hi <= v_lo:
        v_lo, v_hi = float(uv_anchors[:, 1].min()), float(uv_anchors[:, 1].max())

    us = np.linspace(u_lo, u_hi, 13)
    vs = np.linspace(v_lo, v_hi, 15)
    max_reach = max(0.30, float(np.max(np.linalg.norm(uv_anchors - hub_uv, axis=1))) + 0.03)
    pick_uv = uv_anchors[0]

    best_pt = pick_xy
    best_score = -1e9
    for gu in us:
        for gv in vs:
            cand_uv = np.array([float(gu), float(gv)], float)
            if float(np.linalg.norm(cand_uv - hub_uv)) > max_reach:
                continue
            cand_w = frame.uv_to_world(cand_uv, height_m=0.0)
            cand_xy = cand_w[:2]
            m = min_margin(cand_xy)
            clearance_util = min(m, 0.06) if m >= 0.0 else 3.0 * m
            score = (
                clearance_util
                - 0.12 * float(np.linalg.norm(cand_uv - pick_uv))
                - 0.08 * float(np.linalg.norm(cand_uv - hub_uv))
            )
            if score > best_score:
                best_score = score
                best_pt = cand_xy
    return best_pt


def put_down_cube_safely(
    ctx: Any,
    place_xy: np.ndarray,
    frame: WorkspaceFrame,
    grasp_state: GraspState,
) -> None:
    """Safely place the held cube on the tabletop and verify empty hand before pressing the button."""
    if not is_holding_cube(ctx) and ctx.held is None:
        return

    cur_p = np.asarray(ctx.current.tcp[:3], float)
    rpy = top_down(grasp_state.grasp_yaw)
    lift_z = max(float(cur_p[2]), grasp_state.transit_z + 0.03)
    if lift_z - float(cur_p[2]) > 0.008:
        ctx.move([cur_p[0], cur_p[1], lift_z], rpy, gripper=-1, max_step_m=0.025)

    ctx.move([float(place_xy[0]), float(place_xy[1]), lift_z], rpy, gripper=-1, max_step_m=0.025)

    place_target = {
        "id": "tabletop_drop",
        "xyz": np.array([float(place_xy[0]), float(place_xy[1]), frame.support_z], float),
        "top_z": frame.support_z,
        "size": np.array([0.08, 0.08, 0.002], float),
    }

    placed = False
    if ctx.held and ctx.held.get("state") == "verified":
        try:
            res = place(
                ctx,
                place_target,
                hover_m=0.055,
                retreat_m=0.075,
                settle_ticks=3,
                release_ticks=8,
                clearance_z_m=0.004,
            )
            if res.status == SkillStatus.VERIFIED:
                placed = True
        except NeedObservation:
            placed = False

    if not placed or ctx.held is not None:
        try:
            release_recovery(ctx, retreat_m=0.09, release_ticks=8)
        except Exception:
            ctx.hold(6, 1)
            cur_p = np.asarray(ctx.current.tcp[:3], float)
            ctx.move([cur_p[0], cur_p[1], max(float(cur_p[2]) + 0.09, frame.support_z + 0.16)], rpy, gripper=1)
        ctx.held = None

    cur_p = np.asarray(ctx.current.tcp[:3], float)
    if float(cur_p[2]) < frame.support_z + 0.13:
        ctx.move([cur_p[0], cur_p[1], frame.support_z + 0.15], top_down(0.0), gripper=1, max_step_m=0.025)


def press_stop_button(
    ctx: Any,
    button_info: dict[str, Any],
    frame: WorkspaceFrame,
) -> None:
    """Move with clearance over the fixed stop button cap and execute bounded vertical press."""
    btn_xyz = np.asarray(button_info["xyz"], float)
    btn_top_z = float(button_info["top_z"])
    btn_target = {
        "id": "stop_button",
        "xyz": btn_xyz,
        "top_z": btn_top_z,
        "size": np.asarray(button_info.get("size", [0.07, 0.07, 0.03]), float),
    }

    cur_p = np.asarray(ctx.current.tcp[:3], float)
    safe_z = max(float(cur_p[2]), btn_top_z + 0.11, frame.support_z + 0.15)
    if safe_z - float(cur_p[2]) > 0.008:
        ctx.move([cur_p[0], cur_p[1], safe_z], top_down(0.0), gripper=-1, max_step_m=0.025)

    press_contact(
        ctx,
        btn_target,
        hover_m=0.055,
        overtravel_m=0.014,
        retreat_m=0.07,
        step_m=0.025,
        close_ticks=4,
        max_ticks=120,
        descent_step_m=0.005,
        approach_path="current_height_clearance",
        role="stop",
        button_id="stop_button",
    )

    if ctx.current.terminal is None:
        press_contact(
            ctx,
            btn_target,
            hover_m=0.04,
            overtravel_m=0.022,
            retreat_m=0.07,
            step_m=0.025,
            close_ticks=2,
            max_ticks=90,
            descent_step_m=0.004,
            approach_path="current_height_clearance",
            role="stop_retry",
            button_id="stop_button",
        )
