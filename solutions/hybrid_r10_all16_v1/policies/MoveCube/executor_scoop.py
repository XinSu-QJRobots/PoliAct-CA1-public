"""Closed-loop aerial scoop, carry, and pour executor for the walled tray scoop."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .motion import (
    HeldToolModel,
    TrialTracker,
    is_holding_object,
    obstacle_clearance_penalty,
    reachability_score,
    safe_hold,
    safe_move,
    steps_remaining,
    tcp_for_head_target,
    tool_rpy,
    wrap_angle,
)
from .perception import AppearancePrototypes, SceneState, find_target_cube


def _choose_scoop_approach(
    cube_xy: np.ndarray,
    ring_xy: np.ndarray,
    held: HeldToolModel,
    scene: SceneState,
) -> float:
    """Choose best 360-deg approach direction clearing ALL unused tabletop props and table edges."""
    best_score = -1e9
    best_yaw = 0.0
    from_base = cube_xy - held.base_xy
    base_ang = float(np.arctan2(from_base[1], from_base[0]))
    x0, x1, y0, y1 = held.table_bounds
    ig_xy = held.tool.handle_xyz[:2]

    for k in range(16):
        ang = wrap_angle(base_ang + k * (2.0 * np.pi / 16.0))
        u = np.array([np.cos(ang), np.sin(ang)], dtype=float)
        tip_start = cube_xy - 0.065 * u
        tip_end = cube_xy + 0.12 * u
        tcp_s, _ = tcp_for_head_target(tip_start, held.grasp_z + 0.02, ang, held.d_head_tip, 0.15, 0.0, held.tool_sign)
        tcp_e, _ = tcp_for_head_target(tip_end, held.grasp_z + 0.02, ang, held.d_head_tip, 0.15, 0.0, held.tool_sign)
        sc = min(
            reachability_score(tcp_s[:2], held.base_xy, held.table_bounds),
            reachability_score(tcp_e[:2], held.base_xy, held.table_bounds),
        )
        sc -= obstacle_clearance_penalty(tcp_s[:2], tip_end, scene, ignore_tool_xy=ig_xy)
        sc -= obstacle_clearance_penalty(tcp_e[:2], tip_end, scene, ignore_tool_xy=ig_xy)
        if tip_end[0] < x0 + 0.08 or tip_end[0] > x1 - 0.08 or tip_end[1] < y0 + 0.08 or tip_end[1] > y1 - 0.08:
            sc -= 3.0
        sc -= 0.15 * abs(wrap_angle(ang - base_ang))
        if sc > best_score:
            best_score = sc
            best_yaw = ang
    return best_yaw


def _choose_pour_yaw(
    ring_xy: np.ndarray,
    held: HeldToolModel,
    scene: SceneState,
    current_aim_yaw: float,
) -> float:
    """Choose best scoop yaw above target ring for pouring cleanly onto ring without bumping distractors."""
    best_score = -1e9
    best_yaw = current_aim_yaw
    ig_xy = held.tool.handle_xyz[:2]
    for deg in (0.0, 20.0, -20.0, 45.0, -45.0, 75.0, -75.0, 105.0, -105.0, 140.0, -140.0):
        ang = wrap_angle(current_aim_yaw + np.deg2rad(deg))
        tcp_p, _ = tcp_for_head_target(ring_xy, scene.plane_z + 0.11, ang, held.d_head_ctr, 0.0, 0.0, held.tool_sign)
        sc = reachability_score(tcp_p[:2], held.base_xy, held.table_bounds)
        sc -= 0.004 * abs(deg)
        sc -= 0.35 * obstacle_clearance_penalty(tcp_p[:2], ring_xy, scene, ignore_tool_xy=ig_xy)
        if sc > best_score:
            best_score = sc
            best_yaw = ang
    return best_yaw


def execute_scoop(
    ctx: Any,
    held: HeldToolModel,
    scene: SceneState,
    tracker: TrialTracker,
    proto: AppearancePrototypes | None = None,
) -> dict[str, Any]:
    """Execute closed-loop scoop-load, lift-verify, aerial carry, and tilt-pour with recovery cycle."""
    pz = scene.plane_z
    assert scene.cube is not None and scene.ring is not None
    ring_xy = scene.ring.center[:2].copy()
    cube_xy = scene.cube.center[:2].copy()
    cube_h = max(0.024, float(scene.cube.height_m))
    z_carry = max(pz + cube_h + 0.18, scene.max_obstacle_z + 0.065)

    pour_bias_xy = np.zeros(2, dtype=float)

    for cycle in range(3):
        if steps_remaining(ctx) < 70:
            break
        if not is_holding_object(ctx, min_w=0.003, max_w=0.037):
            return {"method": "scoop", "status": "dropped_tool", "cycle": cycle}
        scooped = False
        aim_yaw = 0.0
        cube_local_in_tcp = held.head_ctr_local.copy()

        for attempt in range(4):
            if steps_remaining(ctx) < 50:
                break
            live_c = find_target_cube(
                ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy, expected_xy=cube_xy
            )
            if live_c is not None:
                cube_xy = live_c.center[:2].copy()
                if cycle == 0 and float(np.linalg.norm(ring_xy - cube_xy)) < 0.008 and live_c.top_z < pz + cube_h + 0.015:
                    safe_hold(ctx, 18, -1, tracker)
                    return {"method": "scoop", "status": "already_on_ring"}

            aim_yaw = _choose_scoop_approach(cube_xy, ring_xy, held, scene)
            u = np.array([np.cos(aim_yaw), np.sin(aim_yaw)], dtype=float)

            scoop_pitch = min(0.21, 0.145 + 0.025 * attempt)
            z_scoop = max(pz + 0.022, held.grasp_z + held.d_head_tip * np.sin(scoop_pitch) - (0.002 if attempt > 0 else 0.0))

            tip_behind = cube_xy - 0.065 * u
            tcp_hi, rpy_scoop = tcp_for_head_target(tip_behind, z_carry, aim_yaw, held.d_head_tip, scoop_pitch, 0.0, held.tool_sign)
            tcp_lo, _ = tcp_for_head_target(tip_behind, z_scoop, aim_yaw, held.d_head_tip, scoop_pitch, 0.0, held.tool_sign)

            cur = ctx.current.tcp
            if cur[2] < z_carry - 0.03:
                safe_move(ctx, [cur[0], cur[1], z_carry], cur[3:], gripper=-1, max_step_m=0.028, tracker=tracker, plane_z=pz)
            safe_move(ctx, tcp_hi, rpy_scoop, gripper=-1, max_step_m=0.030, tolerance_m=0.008, tracker=tracker, plane_z=pz, yaw_safe=True)
            safe_move(ctx, [tcp_lo[0], tcp_lo[1], pz + cube_h + 0.055], rpy_scoop, gripper=-1, max_step_m=0.022, tolerance_m=0.006, tracker=tracker, plane_z=pz)
            safe_move(ctx, tcp_lo, rpy_scoop, gripper=-1, max_step_m=0.012, tolerance_m=0.004, tracker=tracker, plane_z=pz)

            drive1 = max(0.115, held.tool.head_length_m + 0.055)
            tcp_mid = tcp_lo + np.array([drive1 * u[0], drive1 * u[1], 0.0], dtype=float)
            safe_move(ctx, tcp_mid, rpy_scoop, gripper=-1, max_step_m=0.018, tolerance_m=0.005, max_ticks=90, tracker=tracker, plane_z=pz)

            mid_c = find_target_cube(
                ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy, expected_xy=cube_xy
            )
            if mid_c is not None:
                slid_fwd = float((mid_c.center[:2] - cube_xy) @ u)
                if slid_fwd > 0.022 and mid_c.top_z < pz + cube_h + 0.008:
                    steeper_p = min(0.22, scoop_pitch + 0.045)
                    rpy_steep = tool_rpy(aim_yaw, steeper_p, held.tool_sign)
                    z_steep = max(pz + 0.022, held.grasp_z + held.d_head_tip * np.sin(steeper_p) - 0.002)
                    extra = min(0.11, slid_fwd + 0.045)
                    cur_t = ctx.current.tcp
                    safe_move(ctx, [cur_t[0], cur_t[1], z_steep], rpy_steep, gripper=-1, max_step_m=0.012, tracker=tracker, plane_z=pz)
                    safe_move(
                        ctx,
                        [cur_t[0] + extra * u[0], cur_t[1] + extra * u[1], z_steep],
                        rpy_steep,
                        gripper=-1,
                        max_step_m=0.020,
                        tolerance_m=0.005,
                        max_ticks=80,
                        tracker=tracker,
                        plane_z=pz,
                    )

            rpy_cradle = tool_rpy(aim_yaw, -0.04, held.tool_sign)
            cur_t = ctx.current.tcp
            safe_move(ctx, [cur_t[0], cur_t[1], cur_t[2] + 0.035], rpy_cradle, gripper=-1, max_step_m=0.010, tolerance_m=0.005, tracker=tracker, plane_z=pz)
            safe_move(ctx, [cur_t[0], cur_t[1], pz + cube_h + 0.075], rpy_cradle, gripper=-1, max_step_m=0.012, tolerance_m=0.006, tracker=tracker, plane_z=pz)
            safe_hold(ctx, 3, -1, tracker)

            lift_c = find_target_cube(
                ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front", "wrist"), base_xy=scene.base_xy
            )
            if lift_c is not None and lift_c.top_z > pz + cube_h + 0.030:
                scooped = True
                r_now = Rotation.from_euler("xyz", ctx.current.tcp[3:]).as_matrix()
                cube_local_in_tcp = r_now.T @ (lift_c.center - ctx.current.tcp[:3])
                break

            cur_t = ctx.current.tcp
            safe_move(ctx, [cur_t[0], cur_t[1], z_carry], rpy_cradle, gripper=-1, max_step_m=0.025, tracker=tracker, plane_z=pz)

        if not scooped:
            return {"method": "scoop", "status": "scoop_failed"}

        rpy_carry = tool_rpy(aim_yaw, -0.03, held.tool_sign)
        cur = ctx.current.tcp
        safe_move(ctx, [cur[0], cur[1], z_carry], rpy_carry, gripper=-1, max_step_m=0.018, tracker=tracker, plane_z=pz)

        pour_yaw = _choose_pour_yaw(ring_xy, held, scene, aim_yaw)
        u_pour = np.array([np.cos(pour_yaw), np.sin(pour_yaw)], dtype=float)
        rpy_pour_level = tool_rpy(pour_yaw, -0.02, held.tool_sign)

        d_cube_axial = float(np.clip(held.tool_sign * cube_local_in_tcp[0], held.d_head_ctr - 0.04, held.d_head_tip + 0.02))
        d_cube_lat = float(np.clip(cube_local_in_tcp[1], -0.03, 0.03))
        target_drop_xy = ring_xy - 0.022 * u_pour - pour_bias_xy

        if abs(wrap_angle(pour_yaw - aim_yaw)) > 0.35:
            cur = ctx.current.tcp
            safe_move(ctx, [cur[0], cur[1], z_carry], rpy_pour_level, gripper=-1, max_step_m=0.020, tracker=tracker, plane_z=pz, yaw_safe=True)

        tcp_over_hi, _ = tcp_for_head_target(target_drop_xy, z_carry, pour_yaw, d_cube_axial, -0.02, d_cube_lat, held.tool_sign)
        safe_move(ctx, tcp_over_hi, rpy_pour_level, gripper=-1, max_step_m=0.022, tolerance_m=0.008, tracker=tracker, plane_z=pz)

        over_c = find_target_cube(
            ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front", "wrist"), base_xy=scene.base_xy
        )
        if over_c is not None and over_c.top_z > pz + cube_h + 0.06:
            xy_err = target_drop_xy - over_c.center[:2]
            if 0.006 < float(np.linalg.norm(xy_err)) < 0.08:
                cur = ctx.current.tcp
                safe_move(
                    ctx,
                    [cur[0] + xy_err[0], cur[1] + xy_err[1], z_carry],
                    rpy_pour_level,
                    gripper=-1,
                    max_step_m=0.015,
                    tolerance_m=0.005,
                    tracker=tracker,
                    plane_z=pz,
                )

        z_pour = pz + cube_h + 0.065
        cur = ctx.current.tcp
        safe_move(ctx, [cur[0], cur[1], z_pour], rpy_pour_level, gripper=-1, max_step_m=0.015, tolerance_m=0.005, tracker=tracker, plane_z=pz)

        def _do_pour_tilts(tilts: tuple[float, ...]) -> None:
            for tilt in tilts:
                if steps_remaining(ctx) < 10:
                    break
                # Exact geometric lip height (>= 4.2cm above table, zero scraping) + centered XY during tilt!
                z_t = max(z_pour, pz + 0.042 + held.d_head_tip * float(np.sin(tilt)))
                tcp_t, rpy_tilt = tcp_for_head_target(target_drop_xy, z_t, pour_yaw, d_cube_axial, tilt, d_cube_lat, held.tool_sign)
                safe_move(ctx, tcp_t, rpy_tilt, gripper=-1, max_step_m=0.016, tolerance_m=0.008, max_ticks=60, tracker=tracker, plane_z=pz)
                safe_hold(ctx, 4, -1, tracker)
                c_chk = find_target_cube(
                    ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy
                )
                if c_chk is not None and c_chk.top_z < pz + cube_h + 0.016:
                    break

        _do_pour_tilts((0.14, 0.26, 0.36, 0.46, 0.56))

        # Lift clear & retract slightly away from ring so front camera has unobstructed sightline + native settle runs!
        cur = ctx.current.tcp
        retract_xy = cur[:2] - 0.09 * u_pour
        safe_move(ctx, [retract_xy[0], retract_xy[1], z_carry], rpy_pour_level, gripper=-1, max_step_m=0.024, tracker=tracker, plane_z=pz)
        safe_hold(ctx, 18, -1, tracker)

        post_c = find_target_cube(
            ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front", "wrist"), base_xy=scene.base_xy
        )
        # If cube is still stuck inside lifted scoop tray, perform a steeper airborne shake-release!
        if post_c is not None and post_c.top_z > pz + cube_h + 0.025 and steps_remaining(ctx) > 45:
            _do_pour_tilts((0.64, 0.76))
            cur = ctx.current.tcp
            safe_move(ctx, [cur[0] - 0.09 * u_pour[0], cur[1] - 0.09 * u_pour[1], z_carry], rpy_pour_level, gripper=-1, max_step_m=0.024, tracker=tracker, plane_z=pz)
            safe_hold(ctx, 18, -1, tracker)
            post_c = find_target_cube(
                ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front", "wrist"), base_xy=scene.base_xy
            )

        # If still occluded, shift further toward base at higher Z to get an unobstructed view before deciding!
        if post_c is None and steps_remaining(ctx) > 45:
            cur = ctx.current.tcp
            to_base = scene.base_xy - cur[:2]
            bn = float(np.linalg.norm(to_base))
            shift = (0.10 * to_base / bn) if bn > 0.28 else np.zeros(2, dtype=float)
            safe_move(ctx, [cur[0] + shift[0], cur[1] + shift[1], z_carry + 0.05], rpy_pour_level, gripper=-1, max_step_m=0.028, tracker=tracker, plane_z=pz)
            safe_hold(ctx, 6, -1, tracker)
            post_c = find_target_cube(
                ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy
            )

        if steps_remaining(ctx) < 80:
            return {"method": "scoop", "status": "poured", "cycle": cycle}
        if post_c is not None:
            rem_dist = float(np.linalg.norm(ring_xy - post_c.center[:2]))
            if rem_dist <= 0.0065:
                safe_hold(ctx, 16, -1, tracker)
                return {"method": "scoop", "status": "poured", "cycle": cycle, "dist_m": rem_dist}
            # EpisodeEnded did not fire and cube is off-center: adapt pour bias & re-scoop!
            pour_bias_xy = np.clip(pour_bias_xy + 0.65 * (post_c.center[:2] - ring_xy), -0.045, 0.045)
            cube_xy = post_c.center[:2].copy()
            continue

    return {"method": "scoop", "status": "poured"}
