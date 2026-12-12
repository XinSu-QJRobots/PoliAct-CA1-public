"""Closed-loop tabletop sliding executors for U-frame hook and sphere-tipped push stick."""
from __future__ import annotations

from typing import Any

import numpy as np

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
    wrap_angle,
)
from .perception import AppearancePrototypes, CubeEstimate, SceneState, find_target_cube


def _retract_and_inspect_cube(
    ctx: Any,
    pz: float,
    z_retract: float,
    z_transit: float,
    ring_xy: np.ndarray,
    scene: SceneState,
    proto: AppearancePrototypes | None,
    tracker: TrialTracker,
) -> CubeEstimate | None:
    """Retract tool clear of cube, allow native settle, and lift/shift clear if occluded."""
    cur = ctx.current.tcp
    safe_move(ctx, [cur[0], cur[1], z_retract], cur[3:], gripper=-1, max_step_m=0.020, tracker=tracker, plane_z=pz)
    safe_hold(ctx, 16, -1, tracker)
    chk_c = find_target_cube(
        ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy, expected_xy=ring_xy
    )
    if chk_c is None and steps_remaining(ctx) > 40:
        cur = ctx.current.tcp
        to_base = scene.base_xy - cur[:2]
        bn = float(np.linalg.norm(to_base))
        shift = (0.08 * to_base / bn) if bn > 0.28 else np.zeros(2, dtype=float)
        z_clear = max(z_transit + 0.04, float(cur[2]) + 0.08)
        safe_move(
            ctx,
            [cur[0] + shift[0], cur[1] + shift[1], z_clear],
            cur[3:],
            gripper=-1,
            max_step_m=0.028,
            tracker=tracker,
            plane_z=pz,
        )
        safe_hold(ctx, 4, -1, tracker)
        chk_c = find_target_cube(
            ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy, expected_xy=ring_xy
        )
    return chk_c


def _hook_pocket_lat_y(held: HeldToolModel) -> float:
    """Live-measured gripper-local lateral offset of the hook pocket (with small shaft-clearance bias if asymmetric)."""
    lat_y = float(held.head_ctr_local[1])
    if abs(lat_y) > 0.015:
        lat_y += float(np.sign(lat_y)) * 0.006
    return lat_y


def _choose_hook_aim(
    cube_xy: np.ndarray,
    ring_xy: np.ndarray,
    held: HeldToolModel,
    scene: SceneState,
    cube_half: float,
) -> tuple[float, bool]:
    """Choose best hook orientation (aim_yaw, is_pull) clearing ALL unused props AND keeping shaft clear of cube."""
    cr = ring_xy - cube_xy
    cr_ang = float(np.arctan2(cr[1], cr[0]))
    pull_base = wrap_angle(cr_ang + np.pi)
    push_base = wrap_angle(cr_ang)
    ig_xy = held.tool.handle_xyz[:2]
    lat_y = _hook_pocket_lat_y(held)

    best_score = -1e9
    best_choice = (pull_base, True)

    # Search pulling angles smoothly up to +-55 deg so gripper palm & shaft clear unused props & keep shaft off cube!
    for deg in (0.0, 8.0, -8.0, 15.0, -15.0, 22.0, -22.0, 30.0, -30.0, 42.0, -42.0, 55.0, -55.0):
        aim = wrap_angle(pull_base + np.deg2rad(deg))
        tcp_s, _ = tcp_for_head_target(cube_xy, held.grasp_z, aim, held.d_head_ctr, 0.0, lat_y, held.tool_sign)
        tcp_e, _ = tcp_for_head_target(ring_xy, held.grasp_z, aim, held.d_head_ctr, 0.0, lat_y, held.tool_sign)
        sc = min(
            reachability_score(tcp_s[:2], held.base_xy, held.table_bounds),
            reachability_score(tcp_e[:2], held.base_xy, held.table_bounds),
        )
        sc -= 0.022 * abs(deg)
        # Check start, midpoint, and end poses along pull against ALL unused obstacles!
        tcp_m = 0.5 * (tcp_s[:2] + tcp_e[:2])
        head_m = 0.5 * (cube_xy + ring_xy)
        sc -= obstacle_clearance_penalty(tcp_s[:2], cube_xy, scene, ignore_tool_xy=ig_xy)
        sc -= obstacle_clearance_penalty(tcp_m, head_m, scene, ignore_tool_xy=ig_xy)
        sc -= obstacle_clearance_penalty(tcp_e[:2], ring_xy, scene, ignore_tool_xy=ig_xy)
        if sc > best_score:
            best_score = sc
            best_choice = (aim, True)

    # Fallback: push using outer back of U-crossbar if ALL pull angles collide or are unreachable
    if best_score < -3.0:
        u_cr = cr / max(float(np.linalg.norm(cr)), 1e-6)
        push_off = cube_half + 0.018
        for deg in (0.0, 18.0, -18.0, 36.0, -36.0, 54.0, -54.0):
            aim = wrap_angle(push_base + np.deg2rad(deg))
            tip_s = cube_xy - push_off * u_cr
            tip_e = ring_xy - push_off * u_cr
            tcp_s, _ = tcp_for_head_target(tip_s, held.grasp_z, aim, held.d_head_tip, 0.0, lat_y, held.tool_sign)
            tcp_e, _ = tcp_for_head_target(tip_e, held.grasp_z, aim, held.d_head_tip, 0.0, lat_y, held.tool_sign)
            sc = (
                min(
                    reachability_score(tcp_s[:2], held.base_xy, held.table_bounds),
                    reachability_score(tcp_e[:2], held.base_xy, held.table_bounds),
                )
                - 0.6
                - 0.018 * abs(deg)
            )
            sc -= obstacle_clearance_penalty(tcp_s[:2], tip_s, scene, ignore_tool_xy=ig_xy)
            sc -= obstacle_clearance_penalty(tcp_e[:2], tip_e, scene, ignore_tool_xy=ig_xy)
            if sc > best_score:
                best_score = sc
                best_choice = (aim, False)

    return best_choice


def execute_hook(
    ctx: Any,
    held: HeldToolModel,
    scene: SceneState,
    tracker: TrialTracker,
    proto: AppearancePrototypes | None = None,
) -> dict[str, Any]:
    """Execute closed-loop U-frame hook pulling (or fallback pushing) with obstacle avoidance & J7-safe rotation."""
    pz = scene.plane_z
    assert scene.cube is not None and scene.ring is not None
    ring_xy = scene.ring.center[:2].copy()
    cube_xy = scene.cube.center[:2].copy()
    cube_half = 0.5 * float(np.mean(scene.cube.size_xy))
    z_transit = max(pz + 0.24, scene.max_obstacle_z + 0.065)
    z_work = max(pz + 0.016, held.grasp_z + 0.006)
    z_retract = pz + max(0.11, scene.cube.height_m + 0.07)

    rehooks = 0
    engaged = False
    aim_yaw = 0.0
    is_pull = True
    converge_thresh = 0.013
    settle_checks = 0

    for it in range(30):
        if steps_remaining(ctx) < 25:
            break
        if not engaged and not is_holding_object(ctx, min_w=0.003, max_w=0.037):
            return {"method": "hook", "status": "dropped_tool", "iters": it}
        live_c = find_target_cube(
            ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy, expected_xy=cube_xy
        )
        if live_c is not None:
            cube_xy = live_c.center[:2].copy()

        err_vec = ring_xy - cube_xy
        dist = float(np.linalg.norm(err_vec))
        if dist < converge_thresh:
            chk_c = _retract_and_inspect_cube(ctx, pz, z_retract, z_transit, ring_xy, scene, proto, tracker)
            engaged = False
            settle_checks += 1
            if steps_remaining(ctx) < 50:
                return {"method": "hook", "status": "reached_ring", "dist_m": dist, "iters": it}
            if chk_c is not None:
                cube_xy = chk_c.center[:2].copy()
                rem_dist = float(np.linalg.norm(ring_xy - cube_xy))
                if rem_dist <= 0.0055:
                    safe_hold(ctx, 16, -1, tracker)
                    return {"method": "hook", "status": "reached_ring", "dist_m": rem_dist, "iters": it}
                if settle_checks <= 3:
                    converge_thresh = max(0.005, min(converge_thresh, rem_dist * 0.55))
                    continue
                return {"method": "hook", "status": "reached_ring", "dist_m": rem_dist, "iters": it}
            if settle_checks >= 2:
                safe_hold(ctx, 12, -1, tracker)
                return {"method": "hook", "status": "reached_ring", "dist_m": dist, "iters": it}
            continue

        u_cr = err_vec / max(dist, 1e-6)

        if not engaged:
            aim_yaw, is_pull = _choose_hook_aim(cube_xy, ring_xy, held, scene, cube_half)
            lat_y = _hook_pocket_lat_y(held)
            if is_pull:
                # Place exact 3D-measured interior U-pocket center directly over cube (keeps silver shaft clear!)
                target_head = cube_xy.copy()
                tcp_above, rpy = tcp_for_head_target(target_head, z_transit, aim_yaw, held.d_head_ctr, 0.0, lat_y, held.tool_sign)
                tcp_down, _ = tcp_for_head_target(target_head, z_work, aim_yaw, held.d_head_ctr, 0.0, lat_y, held.tool_sign)
            else:
                target_tip = cube_xy - (cube_half + 0.026) * u_cr
                tcp_above, rpy = tcp_for_head_target(target_tip, z_transit, aim_yaw, held.d_head_tip, 0.0, lat_y, held.tool_sign)
                tcp_down, _ = tcp_for_head_target(target_tip, z_work, aim_yaw, held.d_head_tip, 0.0, lat_y, held.tool_sign)

            cur = ctx.current.tcp
            if cur[2] < z_transit - 0.03:
                safe_move(ctx, [cur[0], cur[1], z_transit], cur[3:], gripper=-1, max_step_m=0.028, tracker=tracker, plane_z=pz)
            # Rotate using Joint-7-safe multi-step yaw at high clearance!
            safe_move(ctx, tcp_above, rpy, gripper=-1, max_step_m=0.030, tolerance_m=0.008, tracker=tracker, plane_z=pz, yaw_safe=True)
            safe_move(ctx, [tcp_down[0], tcp_down[1], pz + scene.cube.height_m + 0.045], rpy, gripper=-1, max_step_m=0.022, tolerance_m=0.006, tracker=tracker, plane_z=pz)
            safe_move(ctx, tcp_down, rpy, gripper=-1, max_step_m=0.012, tolerance_m=0.004, tracker=tracker, plane_z=pz)
            engaged = True

        step_dist = min(dist, 0.055 if dist > 0.06 else (0.028 if dist > 0.025 else (dist + 0.003 if dist > 0.015 else dist)))
        cur = ctx.current.tcp
        next_tcp = np.array([cur[0] + step_dist * u_cr[0], cur[1] + step_dist * u_cr[1], z_work], dtype=float)
        ok = safe_move(
            ctx,
            next_tcp,
            cur[3:],
            gripper=-1,
            max_step_m=0.012 if dist > 0.04 else (0.008 if dist > 0.018 else 0.006),
            tolerance_m=0.004,
            max_ticks=90,
            tracker=tracker,
            plane_z=pz,
        )
        safe_hold(ctx, 2, -1, tracker)

        after_c = find_target_cube(
            ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy, expected_xy=cube_xy
        )
        if after_c is not None:
            prog = float((after_c.center[:2] - cube_xy) @ u_cr)
            new_dist = float(np.linalg.norm(ring_xy - after_c.center[:2]))
            if (not ok or (step_dist >= 0.030 and prog < 0.008)) and new_dist > 0.022 and rehooks < 5:
                cur2 = ctx.current.tcp
                safe_move(ctx, [cur2[0], cur2[1], z_transit], cur2[3:], gripper=-1, max_step_m=0.024, tracker=tracker, plane_z=pz)
                engaged = False
                rehooks += 1

    cur = ctx.current.tcp
    safe_move(ctx, [cur[0], cur[1], z_retract], cur[3:], gripper=-1, max_step_m=0.020, tracker=tracker, plane_z=pz)
    safe_hold(ctx, 10, -1, tracker)
    return {"method": "hook", "status": "done", "rehooks": rehooks}


def _choose_poke_aim(
    cube_xy: np.ndarray,
    ring_xy: np.ndarray,
    held: HeldToolModel,
    scene: SceneState,
    stage_standoff: float,
    contact_standoff: float,
    prev_aim: float | None = None,
) -> float:
    """Choose best push-stick orientation (handle->tip) clearing ALL unused tabletop props."""
    cr = ring_xy - cube_xy
    cr_n = float(np.linalg.norm(cr))
    u_cr = cr / max(cr_n, 1e-6)
    cr_ang = float(np.arctan2(u_cr[1], u_cr[0]))
    ig_xy = held.tool.handle_xyz[:2]

    tip_s = cube_xy - stage_standoff * u_cr
    tip_e = ring_xy - contact_standoff * u_cr

    best_score = -1e9
    best_aim = cr_ang

    for deg in (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0, 75.0, -75.0):
        aim = wrap_angle(cr_ang + np.deg2rad(deg))
        tcp_s, _ = tcp_for_head_target(tip_s, held.grasp_z, aim, held.d_head_ctr, 0.0, 0.0, held.tool_sign)
        tcp_e, _ = tcp_for_head_target(tip_e, held.grasp_z, aim, held.d_head_ctr, 0.0, 0.0, held.tool_sign)
        sc = min(
            reachability_score(tcp_s[:2], held.base_xy, held.table_bounds),
            reachability_score(tcp_e[:2], held.base_xy, held.table_bounds),
        )
        sc -= 0.008 * abs(deg)
        if prev_aim is not None:
            sc -= 0.15 * abs(wrap_angle(aim - prev_aim))
        sc -= obstacle_clearance_penalty(tcp_s[:2], tip_s, scene, ignore_tool_xy=ig_xy)
        sc -= obstacle_clearance_penalty(tcp_e[:2], tip_e, scene, ignore_tool_xy=ig_xy)
        if sc > best_score:
            best_score = sc
            best_aim = aim
    return best_aim


def execute_poke(
    ctx: Any,
    held: HeldToolModel,
    scene: SceneState,
    tracker: TrialTracker,
    proto: AppearancePrototypes | None = None,
) -> dict[str, Any]:
    """Execute closed-loop segmented pushing with sphere-tipped push stick and post-retract verification."""
    pz = scene.plane_z
    assert scene.cube is not None and scene.ring is not None
    ring_xy = scene.ring.center[:2].copy()
    cube_xy = scene.cube.center[:2].copy()
    cube_half = 0.5 * float(np.mean(scene.cube.size_xy))
    z_transit = max(pz + 0.24, scene.max_obstacle_z + 0.065)
    z_work = max(pz + 0.016, held.grasp_z + 0.007)
    r_tip = max(0.010, min(0.028, 0.5 * held.tool.head_width_m))
    contact_standoff = cube_half + r_tip
    stage_standoff = contact_standoff + 0.032

    aim_yaw: float | None = None
    engaged = False
    last_push_dir = np.zeros(2, dtype=float)
    realigns = 0
    z_retract = pz + max(0.11, scene.cube.height_m + 0.07)
    converge_thresh = 0.013
    settle_checks = 0

    for it in range(36):
        if steps_remaining(ctx) < 25:
            break
        if not engaged and not is_holding_object(ctx, min_w=0.003, max_w=0.037):
            return {"method": "poke", "status": "dropped_tool", "iters": it, "realigns": realigns}
        live_c = find_target_cube(
            ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy, expected_xy=cube_xy
        )
        if live_c is not None:
            cube_xy = live_c.center[:2].copy()

        err_vec = ring_xy - cube_xy
        dist = float(np.linalg.norm(err_vec))
        if dist < converge_thresh:
            cur = ctx.current.tcp
            if float(np.linalg.norm(last_push_dir)) > 0.5:
                safe_move(
                    ctx,
                    [cur[0] - 0.05 * last_push_dir[0], cur[1] - 0.05 * last_push_dir[1], z_work + 0.012],
                    cur[3:],
                    gripper=-1,
                    max_step_m=0.018,
                    tracker=tracker,
                    plane_z=pz,
                )
            chk_c = _retract_and_inspect_cube(ctx, pz, z_retract, z_transit, ring_xy, scene, proto, tracker)
            engaged = False
            settle_checks += 1
            if steps_remaining(ctx) < 50:
                return {"method": "poke", "status": "reached_ring", "dist_m": dist, "iters": it, "realigns": realigns}
            if chk_c is not None:
                cube_xy = chk_c.center[:2].copy()
                rem_dist = float(np.linalg.norm(ring_xy - cube_xy))
                if rem_dist <= 0.0055:
                    safe_hold(ctx, 16, -1, tracker)
                    return {"method": "poke", "status": "reached_ring", "dist_m": rem_dist, "iters": it, "realigns": realigns}
                if settle_checks <= 3:
                    converge_thresh = max(0.005, min(converge_thresh, rem_dist * 0.55))
                    continue
                return {"method": "poke", "status": "reached_ring", "dist_m": rem_dist, "iters": it, "realigns": realigns}
            if settle_checks >= 2:
                safe_hold(ctx, 12, -1, tracker)
                return {"method": "poke", "status": "reached_ring", "dist_m": dist, "iters": it, "realigns": realigns}
            continue

        u_cr = err_vec / max(dist, 1e-6)
        lat_cr = np.array([-u_cr[1], u_cr[0]], dtype=float)

        need_stage = not engaged
        if engaged and aim_yaw is not None:
            cur = ctx.current.tcp
            u_ax = np.array([np.cos(aim_yaw), np.sin(aim_yaw)], dtype=float)
            cur_tip_xy = cur[:2] + held.d_head_ctr * u_ax
            rel_tip = cur_tip_xy - cube_xy
            along_tip = float(rel_tip @ u_cr)
            lat_tip = float(rel_tip @ lat_cr)
            if abs(lat_tip) > max(0.011, 0.55 * cube_half) or along_tip > -0.5 * cube_half or along_tip < -(stage_standoff + 0.05):
                need_stage = True

        if need_stage:
            new_aim = _choose_poke_aim(cube_xy, ring_xy, held, scene, stage_standoff, contact_standoff, prev_aim=aim_yaw)
            stage_tip = cube_xy - stage_standoff * u_cr
            tcp_stage_hi, rpy = tcp_for_head_target(stage_tip, z_transit, new_aim, held.d_head_ctr, 0.0, 0.0, held.tool_sign)
            tcp_stage_lo, _ = tcp_for_head_target(stage_tip, z_work, new_aim, held.d_head_ctr, 0.0, 0.0, held.tool_sign)

            cur = ctx.current.tcp
            big_yaw_change = (aim_yaw is None) or (abs(wrap_angle(new_aim - aim_yaw)) > 0.25)
            if not engaged or big_yaw_change:
                if cur[2] < z_transit - 0.03:
                    safe_move(ctx, [cur[0], cur[1], z_transit], cur[3:], gripper=-1, max_step_m=0.028, tracker=tracker, plane_z=pz)
                safe_move(ctx, tcp_stage_hi, rpy, gripper=-1, max_step_m=0.030, tolerance_m=0.008, tracker=tracker, plane_z=pz, yaw_safe=True)
                safe_move(ctx, [tcp_stage_lo[0], tcp_stage_lo[1], pz + scene.cube.height_m + 0.04], rpy, gripper=-1, max_step_m=0.022, tolerance_m=0.006, tracker=tracker, plane_z=pz)
                safe_move(ctx, tcp_stage_lo, rpy, gripper=-1, max_step_m=0.014, tolerance_m=0.004, tracker=tracker, plane_z=pz)
            else:
                realigns += 1
                z_hop = z_work + scene.cube.height_m + 0.025
                safe_move(
                    ctx,
                    [cur[0] - 0.035 * u_cr[0], cur[1] - 0.035 * u_cr[1], z_hop],
                    cur[3:],
                    gripper=-1,
                    max_step_m=0.022,
                    tracker=tracker,
                    plane_z=pz,
                )
                safe_move(ctx, [tcp_stage_lo[0], tcp_stage_lo[1], z_hop], rpy, gripper=-1, max_step_m=0.022, tracker=tracker, plane_z=pz)
                safe_move(ctx, tcp_stage_lo, rpy, gripper=-1, max_step_m=0.014, tolerance_m=0.004, tracker=tracker, plane_z=pz)

            aim_yaw = new_aim
            engaged = True
            last_push_dir = u_cr.copy()
            push_inc = min(dist, 0.042 if dist > 0.06 else (0.022 if dist > 0.025 else dist))
            travel = (stage_standoff - contact_standoff) + push_inc
        else:
            last_push_dir = u_cr.copy()
            push_inc = min(dist, 0.042 if dist > 0.06 else (0.022 if dist > 0.025 else dist))
            travel = push_inc

        cur = ctx.current.tcp
        next_tcp = np.array([cur[0] + travel * u_cr[0], cur[1] + travel * u_cr[1], z_work], dtype=float)
        ok = safe_move(
            ctx,
            next_tcp,
            cur[3:],
            gripper=-1,
            max_step_m=0.011 if dist > 0.04 else (0.007 if dist > 0.018 else 0.005),
            tolerance_m=0.004,
            max_ticks=90,
            tracker=tracker,
            plane_z=pz,
        )
        safe_hold(ctx, 2, -1, tracker)

        after_c = find_target_cube(
            ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy, expected_xy=cube_xy
        )
        if after_c is not None:
            prog = float((after_c.center[:2] - cube_xy) @ u_cr)
            if (not ok or (push_inc >= 0.025 and prog < 0.005)) and float(np.linalg.norm(ring_xy - after_c.center[:2])) > 0.020:
                engaged = False

    cur = ctx.current.tcp
    safe_move(ctx, [cur[0], cur[1], pz + max(0.11, scene.cube.height_m + 0.07)], cur[3:], gripper=-1, max_step_m=0.020, tracker=tracker, plane_z=pz)
    safe_hold(ctx, 10, -1, tracker)
    return {"method": "poke", "status": "done", "realigns": realigns}
