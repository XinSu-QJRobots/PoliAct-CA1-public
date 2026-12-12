"""Clearance-aware manipulation, overhead vantage return, and button pressing."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from poliact.contracts import ActionRejected, Detection, NeedObservation
from poliact.control import grasp, place, press_contact, release_recovery
from poliact.perception.geometry import top_down

from .scene import (
    ButtonRegion,
    analyze_scene,
    build_scene_perception,
    button_press_target,
    detection_top_z,
    find_stationary_button,
    match_nearest_detection,
)


def _segment_point_dist_xy(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def compute_transit_z(
    current_tcp: np.ndarray,
    target_xy: Sequence[float],
    support_z: float,
    occluders: Sequence[Detection],
    *,
    min_clearance_z: float | None = None,
) -> tuple[float, bool, float]:
    """
    Compute collision-free transit Z respecting tall static occluders along the path
    without inheriting unreachable high-Z home elevation at far workspace edges.
    Returns (transit_z, path_crosses_occluder, min_safe_z).
    """
    cur_xy = np.asarray(current_tcp[:2], dtype=float)
    dst_xy = np.asarray(target_xy[:2], dtype=float)
    base_z = support_z + 0.18 if min_clearance_z is None else float(min_clearance_z)
    transit_z = base_z
    crosses_occ = False
    occ_floor_z = support_z + 0.14

    for occ in occluders:
        occ_top = detection_top_z(occ)
        if occ_top <= support_z + 0.14:
            continue
        occ_rad = 0.5 * float(max(occ.size[0], occ.size[1])) + 0.09
        if _segment_point_dist_xy(cur_xy, dst_xy, occ.xyz[:2]) < occ_rad:
            req_z = occ_top + 0.06
            transit_z = max(transit_z, req_z)
            occ_floor_z = max(occ_floor_z, req_z)
            crosses_occ = True

    # Stay inside the arm's reachable upper envelope relative to support height
    upper_z = support_z + 0.42
    transit_z = min(transit_z, upper_z)
    occ_floor_z = min(occ_floor_z, transit_z)
    return transit_z, crosses_occ, occ_floor_z


def _safe_move(
    ctx: Any,
    xyz: Sequence[float],
    rpy: np.ndarray,
    *,
    min_z: float,
    gripper: int = 1,
    tolerance_m: float = 0.010,
    max_ticks: int = 90,
    max_step_m: float = 0.030,
) -> bool:
    """
    Execute ctx.move with rotation-equivariant wrist-yaw alternatives and bounded Z backoff
    that strictly respects min_z (so occluder clearance is never violated).
    Returns True if reached, False if all reachable alternatives were rejected by IK.
    """
    base_target = np.asarray(xyz, dtype=float).copy()
    base_yaw = float(rpy[2]) if len(rpy) >= 3 else float(ctx.current.tcp[5])
    # Try requested yaw first, then orthogonal wrist orientations (equivariant under workspace rotation)
    yaw_offsets = (0.0, 0.5 * np.pi, -0.5 * np.pi, np.pi)

    for z_step in range(3):
        z_cand = max(min_z, float(base_target[2]) - 0.06 * z_step)
        if z_step > 0 and z_cand >= float(base_target[2]) - 0.06 * (z_step - 1) - 1e-4:
            break
        cand_xyz = np.array([float(base_target[0]), float(base_target[1]), z_cand], dtype=float)
        for dyaw in yaw_offsets:
            cand_rpy = top_down(base_yaw + dyaw)
            try:
                ctx.move(
                    cand_xyz,
                    cand_rpy,
                    gripper=gripper,
                    tolerance_m=tolerance_m,
                    max_ticks=max_ticks,
                    max_step_m=max_step_m,
                )
                return True
            except ActionRejected:
                continue
    return False


def move_above_safely(
    ctx: Any,
    target_xy: Sequence[float],
    hover_z: float,
    support_z: float,
    occluders: Sequence[Detection],
    *,
    gripper: int = 1,
    rpy: np.ndarray | None = None,
) -> bool:
    """
    Move cleanly above target_xy, lifting over any obstacle along the path while preserving
    rotation equivariance and catching IK reachability limits safely.
    """
    pose_rpy = top_down(float(ctx.current.tcp[5])) if rpy is None else rpy
    cur_z = float(ctx.current.tcp[2])
    transit_z, crosses_occ, occ_floor_z = compute_transit_z(
        ctx.current.tcp,
        target_xy,
        support_z,
        occluders,
        min_clearance_z=max(hover_z, support_z + 0.18),
    )

    # Hover floor strictly stays above target top_z when approaching tall graspable objects
    hover_floor_z = max(support_z + 0.10, hover_z - 0.04)

    if crosses_occ:
        # Lift vertically first to clear occluder, translate horizontally at transit_z (never dropping below occ_floor_z)
        if cur_z < transit_z - 0.015:
            if not _safe_move(
                ctx,
                [float(ctx.current.tcp[0]), float(ctx.current.tcp[1]), transit_z],
                pose_rpy,
                min_z=occ_floor_z,
                gripper=gripper,
            ):
                return False
        if not _safe_move(
            ctx,
            [float(target_xy[0]), float(target_xy[1]), transit_z],
            pose_rpy,
            min_z=occ_floor_z,
            gripper=gripper,
        ):
            return False
        if abs(float(ctx.current.tcp[2]) - hover_z) > 0.012:
            return _safe_move(
                ctx,
                [float(target_xy[0]), float(target_xy[1]), hover_z],
                top_down(float(ctx.current.tcp[5])),
                min_z=hover_floor_z,
                gripper=gripper,
            )
        return True

    # No occluder along path: ensure tabletop clearance before horizontal travel,
    # descending smoothly along the diagonal if starting high
    if cur_z < hover_z - 0.015:
        _safe_move(
            ctx,
            [float(ctx.current.tcp[0]), float(ctx.current.tcp[1]), max(hover_z, support_z + 0.16)],
            pose_rpy,
            min_z=hover_floor_z,
            gripper=gripper,
        )
    return _safe_move(
        ctx,
        [float(target_xy[0]), float(target_xy[1]), hover_z],
        top_down(float(ctx.current.tcp[5])),
        min_z=hover_floor_z,
        gripper=gripper,
    )


def move_to_observation_vantage(
    ctx: Any,
    initial_tcp: np.ndarray,
    focus_xy: Sequence[float] | None,
    support_z: float,
    occluders: Sequence[Detection],
    *,
    wide: bool = False,
    lateral_offset_xy: Sequence[float] | None = None,
    settle_ticks: int = 2,
) -> bool:
    """
    Move to a crisp overhead observation vantage while preserving current wrist yaw (rotation-equivariant).
    - Local vantage (wide=False, no tall occluders): lifts straight up above focus_xy.
    - Wide vantage (wide=True or tall occluders present): returns toward initial overhead pose (with
      optional lateral offset for viewpoint diversity behind occluders).
    """
    has_tall_occ = any(detection_top_z(o) > support_z + 0.14 for o in occluders)
    if not wide and not has_tall_occ and focus_xy is not None:
        vantage_z = min(support_z + 0.32, max(support_z + 0.28, float(ctx.current.tcp[2]) + 0.12))
        pose_rpy = top_down(float(ctx.current.tcp[5]))
        ok = _safe_move(
            ctx,
            [float(focus_xy[0]), float(focus_xy[1]), vantage_z],
            pose_rpy,
            min_z=support_z + 0.16,
            gripper=1,
            tolerance_m=0.015,
        )
        if settle_ticks > 0:
            ctx.hold(settle_ticks, 1)
        return ok

    dst_xy = np.asarray(initial_tcp[:2], dtype=float).copy()
    if lateral_offset_xy is not None:
        dst_xy += np.asarray(lateral_offset_xy[:2], dtype=float)
    target_z = min(float(initial_tcp[2]), support_z + 0.44 if lateral_offset_xy is not None else support_z + 0.48)
    ok = move_above_safely(
        ctx,
        dst_xy,
        target_z,
        support_z,
        occluders,
        gripper=1,
        rpy=initial_tcp[3:] if lateral_offset_xy is None else top_down(float(ctx.current.tcp[5])),
    )
    if settle_ticks > 0:
        ctx.hold(settle_ticks, 1)
    return ok


def _choose_clear_return_xy(
    origin_xy: np.ndarray,
    obs: Any,
    support_z: float,
    button_region: ButtonRegion | None,
    perc: Any,
) -> np.ndarray:
    """Return origin_xy if unoccupied, else pick the nearest clear tabletop spot nearby."""
    snap = analyze_scene(
        obs,
        perc,
        support_z=support_z,
        button_region=button_region,
        exclude_button_like=(button_region is None),
    )
    # Exclude only the held object suspended near current TCP (keeping tall tabletop distractors)
    tcp_xyz = np.asarray(obs.tcp[:3], dtype=float)
    table_objs = [
        o
        for o in snap.objects
        if not (float(np.linalg.norm(o.xyz - tcp_xyz)) < 0.14 and float(o.xyz[2]) > support_z + 0.06)
    ]
    if not any(float(np.linalg.norm(o.xyz[:2] - origin_xy)) < 0.040 for o in table_objs):
        return origin_xy
    # Probe 8 directions at 5.5 cm radius for a clear placement spot
    for k in range(8):
        ang = k * (0.25 * np.pi)
        cand = origin_xy + 0.055 * np.array([np.cos(ang), np.sin(ang)])
        if button_region is not None and float(np.linalg.norm(cand - button_region.xy)) < 0.065:
            continue
        if not any(float(np.linalg.norm(o.xyz[:2] - cand)) < 0.045 for o in table_objs):
            return cand
    return origin_xy


def execute_pick_and_return(
    ctx: Any,
    target_det: Detection,
    support_z: float,
    occluders: Sequence[Detection],
    *,
    lift_m: float = 0.125,
    button_region: ButtonRegion | None = None,
    perc: Any | None = None,
) -> tuple[bool, str]:
    """
    Pick up the verified target object, lift cleanly, and gently set it back down on the table.
    Returns (verified_cycle_completed, reason). Never reports success on missed/slipped grasps.
    """
    p = perc or build_scene_perception()
    if ctx.held is not None:
        release_recovery(ctx, retreat_m=0.08)

    top_z = detection_top_z(target_det)
    hover_m = 0.055
    hover_z = top_z + hover_m + 0.025
    if not move_above_safely(ctx, target_det.xyz[:2], hover_z, support_z, occluders, gripper=1):
        return False, "approach_ik_rejected"

    # Re-measure target from close overhead hover for high-resolution center, height, and yaw
    snap_hover = analyze_scene(
        ctx.current,
        p,
        support_z=support_z,
        button_region=button_region,
        exclude_button_like=(button_region is None),
    )
    refreshed_det, _ = match_nearest_detection(target_det.xyz[:2], snap_hover.objects, max_dist_m=0.048)
    if refreshed_det is None:
        # Target moved away or is no longer observed at hover; abort cleanly instead of grasping stale space
        return False, "target_absent_at_hover"
    active_det = refreshed_det

    obj_top_z = detection_top_z(active_det)
    obj_height = max(0.012, obj_top_z - support_z)
    contact_depth = float(np.clip(0.45 * obj_height, 0.008, 0.022))

    try:
        g_res = grasp(
            ctx,
            active_det,
            hover_m=hover_m,
            lift_m=float(lift_m),
            contact_depth_m=contact_depth,
            yaw_mode="axis",
            close_ticks=8,
            source_support_z=support_z,
        )
    except (NeedObservation, ActionRejected) as exc:
        if ctx.held is not None:
            release_recovery(ctx, retreat_m=0.08)
        return False, f"grasp_err:{exc}"

    if not g_res.verified:
        if ctx.held is not None:
            release_recovery(ctx, retreat_m=0.08)
        return False, f"grasp_failed:{g_res.reason}"

    return_xy = _choose_clear_return_xy(active_det.xyz[:2], ctx.current, support_z, button_region, p)
    return_target = {
        "id": "origin_support",
        "xyz": np.array([float(return_xy[0]), float(return_xy[1]), support_z], dtype=float),
        "top_z": support_z,
        "size": np.asarray(active_det.size, dtype=float).copy(),
    }

    try:
        p_res = place(
            ctx,
            return_target,
            hover_m=0.05,
            retreat_m=0.06,
            settle_ticks=3,
            release_ticks=8,
            clearance_z_m=0.002,
        )
    except (NeedObservation, ActionRejected) as exc:
        if ctx.held is not None:
            release_recovery(ctx, retreat_m=0.08)
        return False, f"place_err:{exc}"

    if not p_res.verified:
        if ctx.held is not None:
            release_recovery(ctx, retreat_m=0.08)
        return False, f"place_failed:{p_res.reason}"

    return True, "pick_return_verified"


def press_stop_button(
    ctx: Any,
    button_region: ButtonRegion | None,
    support_z: float,
    occluders: Sequence[Detection],
    *,
    initial_tcp: np.ndarray | None = None,
    perc: Any | None = None,
) -> tuple[bool, str]:
    """
    Move safely above the stop button (preserving wrist yaw), freshly re-anchor its cap center,
    and execute a decisive press with wide-vantage recovery if initially occluded.
    """
    p = perc or build_scene_perception()
    if ctx.held is not None:
        release_recovery(ctx, retreat_m=0.08)

    if button_region is not None:
        move_above_safely(ctx, button_region.xy, support_z + 0.18, support_z, occluders, gripper=1)

    btn_det = find_stationary_button([ctx.current], p, support_z=support_z, button_region=button_region)
    if btn_det is None and initial_tcp is not None:
        # Widen vantage (and laterally probe) to uncover an occluded button
        for probe in (None, (0.0, 0.10), (0.0, -0.10)):
            move_to_observation_vantage(
                ctx, initial_tcp, None, support_z, occluders, wide=True, lateral_offset_xy=probe, settle_ticks=2
            )
            btn_det = find_stationary_button([ctx.current], p, support_z=support_z, button_region=button_region)
            if btn_det is not None:
                break
    if btn_det is None:
        # Last-resort live RGB-D scan over grounded tabletop candidates (excluding robot/occluders)
        snap_fb = analyze_scene(ctx.current, p, support_z=support_z, button_region=button_region)
        low_cands = [
            d
            for d in (list(snap_fb.buttons) + list(snap_fb.objects))
            if 0.008 <= (detection_top_z(d) - support_z) <= 0.095
        ]
        if low_cands:
            if button_region is not None:
                btn_det = min(low_cands, key=lambda d: float(np.linalg.norm(d.xyz[:2] - button_region.xy)))
            else:
                btn_det = max(low_cands, key=lambda d: (float(min(d.size[0], d.size[1])), d.points))
    if btn_det is None:
        return False, "button_not_observed"

    btn_target = button_press_target(ctx.current, btn_det, p)

    try:
        res = press_contact(
            ctx,
            btn_target,
            hover_m=0.035,
            overtravel_m=0.018,
            descent_step_m=0.004,
            contact_hold_ticks=4,
            retreat_m=0.06,
            close_ticks=3,
            max_ticks=90,
            approach_path="current_height_clearance",
            role="once",
            button_id="stop_button",
        )
    except (NeedObservation, ActionRejected) as exc:
        return False, f"press_err:{exc}"

    if not ctx.current.terminal:
        steps_left = getattr(ctx.current, "steps_left", None)
        if not isinstance(steps_left, int) or steps_left <= 0 or steps_left > 25:
            try:
                press_contact(
                    ctx,
                    btn_target,
                    hover_m=0.03,
                    overtravel_m=0.025,
                    descent_step_m=0.004,
                    contact_hold_ticks=6,
                    retreat_m=0.05,
                    close_ticks=2,
                    max_ticks=70,
                    approach_path="current_height_clearance",
                    role="retry",
                    button_id="stop_button",
                )
            except (NeedObservation, ActionRejected):
                pass

    return bool(res.verified), res.reason
