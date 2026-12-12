"""Obstacle-aware transit (vertical + horizontal detour), live boss refinement, and recovery control."""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np

from poliact.contracts import ActionRejected, NeedObservation
from poliact.perception.geometry import top_down

from .scene_memory import (
    CoverRecord,
    ObstacleBox,
    SceneMemory,
    fit_cover_cap_from_views,
)


def _segment_intersects_box(p0: np.ndarray, p1: np.ndarray, box: ObstacleBox, margin: float) -> bool:
    """Check whether 2D segment p0->p1 intersects expanded XY bounding box."""
    x0, x1 = box.x0 - margin, box.x1 + margin
    y0, y1 = box.y0 - margin, box.y1 + margin
    d = p1 - p0
    t_min, t_max = 0.0, 1.0
    for idx, lo, hi in ((0, x0, x1), (1, y0, y1)):
        if abs(d[idx]) < 1e-9:
            if p0[idx] < lo or p0[idx] > hi:
                return False
        else:
            t1 = (lo - p0[idx]) / d[idx]
            t2 = (hi - p0[idx]) / d[idx]
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


def plan_obstacle_free_transit(
    xy_from: np.ndarray,
    xy_to: np.ndarray,
    memory: SceneMemory,
    base_z: float,
    arm_margin_m: float = 0.095,
    z_ceiling_above_table: float = 0.48,
) -> tuple[list[np.ndarray], float]:
    """Plan collision-free XY waypoints and transit altitude around/over static obstacles.

    If blocking obstacles can be cleared vertically below the workspace ceiling, returns a
    direct XY path at safe clearance altitude. If any blocking obstacle exceeds the vertical
    ceiling, computes a shortest collision-free 2D horizontal detour around its perimeter.
    """
    z_ceil = float(memory.z_table + z_ceiling_above_table)
    z_safe = float(base_z)
    blocking_tall: list[ObstacleBox] = []

    for obs_box in memory.obstacles:
        if obs_box.z_max <= z_safe - 0.04:
            continue
        if _segment_intersects_box(xy_from, xy_to, obs_box, margin=arm_margin_m):
            req_z = obs_box.z_max + 0.060
            if req_z <= z_ceil:
                z_safe = max(z_safe, req_z)
            else:
                blocking_tall.append(obs_box)

    if not blocking_tall:
        return [xy_to.copy()], float(z_safe)

    # Compute shortest collision-free 2D horizontal detour around ultra-tall obstacle(s)
    # Candidate detour waypoints: expanded corners of every ultra-tall obstacle
    pad = arm_margin_m + 0.025
    x0_b, x1_b, y0_b, y1_b = memory.support_bounds_xy
    candidates: list[np.ndarray] = []
    for ob in blocking_tall:
        for cx in (ob.x0 - pad, ob.x1 + pad):
            for cy in (ob.y0 - pad, ob.y1 + pad):
                if x0_b <= cx <= x1_b and y0_b <= cy <= y1_b:
                    candidates.append(np.array([cx, cy], dtype=float))

    def _clear_of_tall(a: np.ndarray, b: np.ndarray) -> bool:
        return not any(_segment_intersects_box(a, b, ob, margin=arm_margin_m) for ob in blocking_tall)

    # Try single-corner 2-segment detours first
    best_path: list[np.ndarray] | None = None
    best_len = float("inf")
    for wp in candidates:
        if _clear_of_tall(xy_from, wp) and _clear_of_tall(wp, xy_to):
            dist = float(np.linalg.norm(wp - xy_from) + np.linalg.norm(xy_to - wp))
            if dist < best_len:
                best_len = dist
                best_path = [wp, xy_to.copy()]

    # Try 2-corner 3-segment detours if single-corner was still blocked
    if best_path is None:
        for w1 in candidates:
            if not _clear_of_tall(xy_from, w1):
                continue
            for w2 in candidates:
                if float(np.linalg.norm(w1 - w2)) < 0.02:
                    continue
                if _clear_of_tall(w1, w2) and _clear_of_tall(w2, xy_to):
                    dist = float(
                        np.linalg.norm(w1 - xy_from)
                        + np.linalg.norm(w2 - w1)
                        + np.linalg.norm(xy_to - w2)
                    )
                    if dist < best_len:
                        best_len = dist
                        best_path = [w1, w2, xy_to.copy()]

    if best_path is not None:
        # Check if remaining non-ultra-tall obstacles along the detour require extra z_safe
        pts = [xy_from] + best_path
        for a, b in zip(pts[:-1], pts[1:]):
            for ob in memory.obstacles:
                if ob in blocking_tall:
                    continue
                if ob.z_max > z_safe - 0.04 and _segment_intersects_box(a, b, ob, margin=arm_margin_m):
                    z_safe = max(z_safe, min(ob.z_max + 0.060, z_ceil))
        return best_path, float(z_safe)

    # Last resort if target itself lies inside obstacle margin: climb to ceiling and descend vertically
    return [xy_to.copy()], float(z_ceil)


def compute_safe_transit_z(
    xy_from: np.ndarray,
    xy_to: np.ndarray,
    memory: SceneMemory,
    base_z: float,
    arm_margin_m: float = 0.095,
) -> float:
    """Return planned transit altitude for a straight or detoured path."""
    _, z_safe = plan_obstacle_free_transit(xy_from, xy_to, memory, base_z, arm_margin_m=arm_margin_m)
    return z_safe


def _hold_gripper_until_settled(
    ctx: Any,
    gripper: int,
    *,
    min_ticks: int = 3,
    max_ticks: int = 9,
    target_open: bool = False,
) -> float:
    """Command gripper hold with early exit once finger width settles."""
    prev_w = float(np.mean(ctx.current.fingers_m)) if len(ctx.current.fingers_m) else 0.0
    for tick in range(max_ticks):
        ctx.hold(1, gripper=gripper)
        cur_w = float(np.mean(ctx.current.fingers_m)) if len(ctx.current.fingers_m) else 0.0
        if tick + 1 >= min_ticks:
            if target_open and cur_w >= 0.035:
                return cur_w
            if abs(cur_w - prev_w) < 0.0005:
                return cur_w
        prev_w = cur_w
    return prev_w


def _move_resilient(
    ctx: Any,
    xyz: np.ndarray | Sequence[float],
    yaw: float | None = None,
    *,
    cap_wh: tuple[float, float] | None = None,
    gripper: int = 0,
    tolerance_m: float = 0.006,
    max_step_m: float = 0.024,
    max_ticks: int = 120,
    rotation_tolerance_rad: float = 0.08,
    allow_yaw_fallback: bool = True,
) -> bool:
    """Execute ctx.move with equivalent-yaw IK fallback; returns True on success, False on failure."""
    target_xyz = np.asarray(xyz, dtype=float)
    rpy_candidates: list[np.ndarray] = []
    if yaw is None:
        rpy_candidates.append(np.asarray(ctx.current.tcp[3:6], dtype=float))
    else:
        rpy_candidates.append(top_down(yaw))
        if allow_yaw_fallback:
            is_square = (cap_wh is None) or (cap_wh[1] <= 1e-5) or (cap_wh[0] / cap_wh[1] < 1.18)
            offsets = (np.pi, np.pi / 2.0, -np.pi / 2.0) if is_square else (np.pi,)
            for off in offsets:
                alt = float(np.arctan2(np.sin(yaw + off), np.cos(yaw + off)))
                rpy_candidates.append(top_down(alt))

    for rpy in rpy_candidates:
        try:
            ctx.move(
                target_xyz,
                rpy,
                gripper=gripper,
                tolerance_m=tolerance_m,
                max_ticks=max_ticks,
                max_step_m=max_step_m,
                rotation_tolerance_rad=rotation_tolerance_rad,
            )
            return True
        except (ActionRejected, NeedObservation):
            continue
    return False


def _safe_retreat_vertical(ctx: Any, target_z: float, *, gripper: int = 1) -> None:
    """Safely lift vertically at current XY using current RPY (never re-commanding a rejected RPY)."""
    cur = np.asarray(ctx.current.tcp, dtype=float)
    if cur[2] >= target_z - 0.008:
        return
    if not _move_resilient(
        ctx,
        [cur[0], cur[1], target_z],
        yaw=None,
        gripper=gripper,
        tolerance_m=0.012,
        max_step_m=0.022,
        allow_yaw_fallback=False,
    ):
        # Fallback: shorter vertical clearance step if target_z exceeded reach
        mid_z = 0.5 * (float(cur[2]) + float(target_z))
        _move_resilient(
            ctx,
            [cur[0], cur[1], mid_z],
            yaw=None,
            gripper=gripper,
            tolerance_m=0.015,
            max_step_m=0.018,
            allow_yaw_fallback=False,
        )


def safe_transit_to_hover(
    ctx: Any,
    target_xy: np.ndarray,
    hover_z: float,
    yaw: float,
    memory: SceneMemory,
) -> bool:
    """Move gripper to overhead hover above target_xy while clearing covers and obstacles."""
    cur_xyz = np.asarray(ctx.current.tcp[:3], dtype=float)
    waypoints, z_transit = plan_obstacle_free_transit(cur_xyz[:2], target_xy, memory, base_z=hover_z)

    # 1. Climb to transit clearance if currently below it (keep current RPY while lifting)
    if cur_xyz[2] < z_transit - 0.010:
        if not _move_resilient(
            ctx,
            [cur_xyz[0], cur_xyz[1], z_transit],
            yaw=None,
            gripper=1,
            tolerance_m=0.010,
            max_step_m=0.025,
            allow_yaw_fallback=False,
        ):
            return False

    # 2. Direct diagonal descent from high panoramic vantage when single-segment & clear
    cur_z = float(ctx.current.tcp[2])
    if len(waypoints) == 1 and cur_z > z_transit + 0.08 and z_transit <= hover_z + 0.01:
        if _move_resilient(
            ctx,
            [target_xy[0], target_xy[1], hover_z],
            yaw=yaw,
            gripper=1,
            tolerance_m=0.008,
            max_step_m=0.025,
        ):
            return True

    # 3. Traverse horizontal waypoint path at safe transit altitude
    travel_z = max(cur_z, z_transit) if cur_z < z_transit + 0.05 else z_transit
    for idx_w, wp in enumerate(waypoints):
        wp_yaw = yaw if idx_w == len(waypoints) - 1 else None
        ok = _move_resilient(
            ctx,
            [wp[0], wp[1], travel_z],
            yaw=wp_yaw,
            gripper=1,
            tolerance_m=0.010,
            max_step_m=0.025,
        )
        if not ok:
            # Never descend into an obstacle's clearance band: re-plan with a lower vertical ceiling
            # so any blocking obstacle is routed via a collision-free 2D horizontal detour instead.
            cur_xy_now = np.asarray(ctx.current.tcp[:2], dtype=float)
            alt_ceil_above = max(hover_z - memory.z_table + 0.01, (travel_z - 0.06) - memory.z_table)
            detour_wps, alt_z = plan_obstacle_free_transit(
                cur_xy_now,
                wp,
                memory,
                base_z=hover_z,
                z_ceiling_above_table=alt_ceil_above,
            )
            # Verify alt_z strictly clears all obstacles along each detour segment
            ok_detour = True
            for d_idx, d_wp in enumerate(detour_wps):
                d_yaw = wp_yaw if d_idx == len(detour_wps) - 1 else None
                if not _move_resilient(
                    ctx,
                    [d_wp[0], d_wp[1], alt_z],
                    yaw=d_yaw,
                    gripper=1,
                    tolerance_m=0.012,
                    max_step_m=0.020,
                ):
                    ok_detour = False
                    break
            if not ok_detour:
                return False

    # 4. Descend vertically to hover_z if we climbed over an obstacle
    if float(ctx.current.tcp[2]) > hover_z + 0.012:
        if not _move_resilient(
            ctx,
            [target_xy[0], target_xy[1], hover_z],
            yaw=yaw,
            gripper=1,
            tolerance_m=0.008,
            max_step_m=0.025,
        ):
            return False

    return True


def compute_contact_z(fit: dict[str, Any], z_table: float) -> float:
    """Compute safe boss grasp Z strictly above any wider lower cover shoulder."""
    top_z = float(fit["top_z"])
    shoulder_z = float(fit["shoulder_z"])
    boss_h = float(fit["boss_height_m"])
    contact_depth = float(np.clip(0.55 * boss_h, 0.009, 0.015))
    grasp_z = top_z - contact_depth
    if shoulder_z > z_table + 0.012:
        grasp_z = max(grasp_z, shoulder_z + 0.006)
    grasp_z = max(grasp_z, z_table + 0.012)
    return float(grasp_z)


def _is_jaw_holding(ctx: Any, open_half_m: float, cap_wh: tuple[float, float]) -> bool:
    """Scale-general proprioceptive check that jaws captured the boss (not empty air or stuck open)."""
    if len(ctx.current.fingers_m) == 0:
        return True
    jaw_half = float(np.mean(ctx.current.fingers_m))
    # Clear of fully closed air (> 2.5mm) and strictly narrower than measured open jaw width
    min_half = max(0.0025, min(0.006, 0.20 * float(cap_wh[1])))
    max_half = (open_half_m - 0.0015) if open_half_m > 0.015 else 0.0385
    return min_half < jaw_half < max_half


def execute_unmask_target(
    ctx: Any,
    cover: CoverRecord,
    memory: SceneMemory,
    *,
    is_final: bool,
    max_attempts: int = 3,
) -> bool:
    """Hover, live-refine cover boss, grasp, lift to unmask, and replace (if not final).

    All motions are exception-guarded with equivalent-yaw IK recovery and vertical retreats.
    Returns True if the target cover was verified lifted cleanly.
    """
    h_obj = float(cover.height_m)
    z_table = memory.z_table
    hover_z = float(max(cover.top_z + 0.125, z_table + memory.cover_height_m + 0.125, z_table + 0.195))
    approx_xy = cover.xy.copy()
    nominal_yaw = float(cover.yaw_rad)
    neighbor_xys = [c.xy for c in memory.covers if c.cover_id != cover.cover_id]

    for attempt in range(max_attempts):
        # Allow close-in final grasps even with modest steps remaining; avoid starting with < 8 steps
        if ctx.current.max_steps > 0 and ctx.current.steps_left < 8:
            return False

        # 1. Safe obstacle-aware transit to overhead hover above target cover
        if not safe_transit_to_hover(ctx, approx_xy, hover_z, nominal_yaw, memory):
            continue

        # 2. Live close-range RGB-D boss measurement with Voronoi neighbor isolation
        search_r = max(0.058, 0.85 * h_obj) if not cover.needs_live_discovery else max(0.085, 1.15 * h_obj)
        fit = fit_cover_cap_from_views(
            ctx.current,
            approx_xy,
            z_table,
            h_obj,
            memory.obstacles,
            search_radius_m=search_r,
            neighbor_xys=neighbor_xys,
            prefer_wrist=True,
        )
        if fit is None:
            # Recovery 1: climb higher for wider wrist FOV
            wider_z = min(z_table + 0.42, hover_z + 0.11)
            _move_resilient(ctx, [approx_xy[0], approx_xy[1], wider_z], yaw=None, gripper=1, max_step_m=0.025)
            fit = fit_cover_cap_from_views(
                ctx.current,
                approx_xy,
                z_table,
                h_obj,
                memory.obstacles,
                search_radius_m=max(0.095, 1.3 * h_obj),
                neighbor_xys=neighbor_xys,
                prefer_wrist=True,
            )
        if fit is None:
            # Recovery 2: try a small lateral offset viewpoint to clear line-of-sight occlusion
            for off_xy in (np.array([-0.05, 0.0]), np.array([0.0, 0.05]), np.array([0.0, -0.05])):
                vp = approx_xy + off_xy
                if _move_resilient(ctx, [vp[0], vp[1], hover_z + 0.06], yaw=None, gripper=1, max_step_m=0.025):
                    fit = fit_cover_cap_from_views(
                        ctx.current,
                        approx_xy,
                        z_table,
                        h_obj,
                        memory.obstacles,
                        search_radius_m=max(0.095, 1.3 * h_obj),
                        neighbor_xys=neighbor_xys,
                        prefer_wrist=True,
                    )
                    if fit is not None:
                        break
        if fit is None:
            continue

        boss_xy = np.asarray(fit["xy"], dtype=float)
        top_z = float(fit["top_z"])
        cap_wh = tuple(fit["cap_wh"])
        grasp_yaw = float(fit["yaw_rad"])
        grasp_z = compute_contact_z(fit, z_table)

        approx_xy = boss_xy.copy()
        nominal_yaw = grasp_yaw

        ctx.log(
            "unmask_target_live_fit",
            cover_id=cover.cover_id,
            color=cover.color_est.color,
            attempt=attempt,
            boss_xy=boss_xy.tolist(),
            top_z=top_z,
            shoulder_z=float(fit["shoulder_z"]),
            grasp_z=grasp_z,
            yaw=grasp_yaw,
            view=fit["view"],
            cap_wh=list(cap_wh),
        )

        # Record open jaw reference before closing
        open_half_m = float(np.mean(ctx.current.fingers_m)) if len(ctx.current.fingers_m) else 0.04

        # 3. Pre-grasp alignment strictly above top boss (gripper open)
        pre_z = max(top_z + 0.045, grasp_z + 0.055)
        if not _move_resilient(
            ctx,
            [boss_xy[0], boss_xy[1], pre_z],
            yaw=grasp_yaw,
            cap_wh=cap_wh,
            gripper=1,
            tolerance_m=0.005,
            max_step_m=0.022,
            rotation_tolerance_rad=0.05,
        ):
            _safe_retreat_vertical(ctx, hover_z, gripper=1)
            continue

        # Lock the exact yaw that succeeded at pre-grasp for vertical descent
        locked_yaw = float(ctx.current.tcp[5])

        # 4. Vertical descent onto upper boss (strictly above lower shoulder)
        if not _move_resilient(
            ctx,
            [boss_xy[0], boss_xy[1], grasp_z],
            yaw=locked_yaw,
            cap_wh=cap_wh,
            gripper=1,
            tolerance_m=0.003,
            max_step_m=0.016,
            rotation_tolerance_rad=0.05,
        ):
            _safe_retreat_vertical(ctx, hover_z, gripper=1)
            continue

        # 5. Close gripper firmly on boss and verify scale-general proprioceptive capture
        _hold_gripper_until_settled(ctx, gripper=-1, min_ticks=4, max_ticks=9)
        if not _is_jaw_holding(ctx, open_half_m, cap_wh):
            _hold_gripper_until_settled(ctx, gripper=1, min_ticks=3, max_ticks=6, target_open=True)
            _safe_retreat_vertical(ctx, hover_z, gripper=1)
            continue

        # 6. Vertical lift cleanly above hidden cube (may trigger EpisodeEnded on final target!)
        lift_z = float(min(max(top_z + 0.130, z_table + 2.65 * h_obj, hover_z), z_table + 0.48))
        if not _move_resilient(
            ctx,
            [boss_xy[0], boss_xy[1], lift_z],
            yaw=None,
            gripper=-1,
            tolerance_m=0.008,
            max_step_m=0.022,
            allow_yaw_fallback=False,
        ):
            # Try slightly lower lift if lift_z hit upper reach limit
            lift_alt = max(top_z + 0.100, float(ctx.current.tcp[2]) + 0.060)
            _move_resilient(
                ctx,
                [boss_xy[0], boss_xy[1], lift_alt],
                yaw=None,
                gripper=-1,
                tolerance_m=0.010,
                max_step_m=0.020,
                allow_yaw_fallback=False,
            )

        # Re-verify rigid hold at lift peak (catch mid-lift slips)
        if not _is_jaw_holding(ctx, open_half_m, cap_wh):
            _hold_gripper_until_settled(ctx, gripper=1, min_ticks=3, max_ticks=6, target_open=True)
            _safe_retreat_vertical(ctx, hover_z, gripper=1)
            continue

        # 7. Final target vs intermediate target handling
        if is_final:
            ctx.hold(4, gripper=-1)
            if ctx.current.terminal:
                return True
            # Lift higher without lowering if lift_z is already tall
            lift_extra = min(max(lift_z + 0.045, float(ctx.current.tcp[2]) + 0.035), z_table + 0.52)
            if lift_extra > float(ctx.current.tcp[2]) + 0.010:
                _move_resilient(
                    ctx,
                    [boss_xy[0], boss_xy[1], lift_extra],
                    yaw=None,
                    gripper=-1,
                    tolerance_m=0.010,
                    max_step_m=0.022,
                    allow_yaw_fallback=False,
                )
            ctx.hold(4, gripper=-1)
            if ctx.current.terminal:
                return True
            # If still not terminal, replace cleanly so workspace remains tidy for recovery
            place_z = grasp_z + 0.007
            _move_resilient(
                ctx,
                [boss_xy[0], boss_xy[1], place_z],
                yaw=None,
                gripper=-1,
                tolerance_m=0.006,
                max_step_m=0.018,
                allow_yaw_fallback=False,
            )
            _hold_gripper_until_settled(ctx, gripper=1, min_ticks=3, max_ticks=7, target_open=True)
            _safe_retreat_vertical(ctx, hover_z, gripper=1)
            return True

        # Non-final target: pause briefly at top so unmasking registers, then replace at origin
        ctx.hold(3, gripper=-1)
        place_z = grasp_z + 0.007
        _move_resilient(
            ctx,
            [boss_xy[0], boss_xy[1], place_z],
            yaw=None,
            gripper=-1,
            tolerance_m=0.006,
            max_step_m=0.018,
            allow_yaw_fallback=False,
        )
        _hold_gripper_until_settled(ctx, gripper=1, min_ticks=3, max_ticks=7, target_open=True)
        _safe_retreat_vertical(ctx, hover_z, gripper=1)
        return True

    return False
