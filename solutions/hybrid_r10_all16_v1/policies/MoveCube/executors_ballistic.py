"""Physics-grounded 2-trial adaptive executors for Ramp+Ball and Rail-Guided Cue Stick."""
from __future__ import annotations

from typing import Any

import numpy as np

from poliact.perception.geometry import top_down

from .classifier import DemoAnalysis
from .motion import (
    TrialTracker,
    grasp_ball,
    grasp_cue_post,
    safe_act,
    safe_hold,
    safe_move,
    steps_remaining,
    wrap_angle,
)
from .perception import (
    AppearancePrototypes,
    SceneState,
    find_ball,
    find_target_cube,
    measure_live_cue_shaft_ray,
)


def _wait_cube_settle(
    ctx: Any,
    cube0_xy: np.ndarray,
    plane_z: float,
    scene: SceneState,
    proto: AppearancePrototypes | None,
    tracker: TrialTracker,
    gripper: int,
    max_wait_ticks: int = 95,
    track_ball: bool = False,
    ball0_xy: np.ndarray | None = None,
    r_ball: float = 0.022,
    on_update: Any = None,
) -> tuple[np.ndarray, list[np.ndarray], bool]:
    """Hold steady and observe live cube & ball until settled (also detecting visual Trial-2 teleports)."""
    last_xy = cube0_xy.copy()
    last_ball_xy: np.ndarray | None = None
    moved = False
    cube_was_away = False
    ball_was_away = ball0_xy is not None and float(np.linalg.norm(ctx.current.tcp[:2] - ball0_xy)) > 0.055
    still_count = 0
    ball_still_count = 0
    ball_trace: list[np.ndarray] = []

    for tick in range(max_wait_ticks):
        if steps_remaining(ctx) < 3:
            break
        safe_hold(ctx, 1, gripper, tracker, expect_stationary=True)
        c = find_target_cube(
            ctx.current, plane_z, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy, expected_xy=last_xy
        )
        ball_moving = False
        if track_ball:
            b = find_ball(
                ctx.current, plane_z, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy, exclude_cube=c
            )
            if b is not None:
                b_xy = b.center[:2]
                if ball0_xy is not None:
                    d_b0 = float(np.linalg.norm(b_xy - ball0_xy))
                    if d_b0 > 0.048:
                        ball_was_away = True
                    elif ball_was_away and d_b0 < 0.018 and b.center[2] < plane_z + 2.5 * r_ball:
                        b_jump = float(np.linalg.norm(b_xy - last_ball_xy)) if last_ball_xy is not None else 0.06
                        if b_jump > 0.040:
                            tracker.trigger_reset(ctx)
                ball_trace.append(b.center.copy())
                if last_ball_xy is not None and float(np.linalg.norm(b_xy - last_ball_xy)) > 0.003:
                    ball_moving = True
                    ball_still_count = 0
                else:
                    ball_still_count += 1
                last_ball_xy = b_xy.copy()

        if c is not None:
            c_xy = c.center[:2]
            d_c0 = float(np.linalg.norm(c_xy - cube0_xy))
            step_mv = float(np.linalg.norm(c_xy - last_xy))
            if d_c0 > 0.022:
                cube_was_away = True
            elif cube_was_away and step_mv > 0.020 and d_c0 < 0.016:
                tracker.trigger_reset(ctx)
            if d_c0 > 0.012:
                moved = True
            last_xy = c_xy.copy()
            if on_update is not None:
                on_update(last_xy, ball_trace)
            if moved and step_mv < 0.0025:
                still_count += 1
            else:
                still_count = 0
            if moved and still_count >= 8:
                break
        elif on_update is not None and ball_trace:
            on_update(last_xy, ball_trace)

        if (not moved) and tick >= 55 and (not ball_moving):
            if (not track_ball) or ball_still_count >= 10:
                break
    return last_xy, ball_trace, cube_was_away


def _wait_for_terminal_or_trial_reset(
    ctx: Any,
    tracker: TrialTracker,
    gripper: int,
    *,
    plane_z: float | None = None,
    scene: SceneState | None = None,
    proto: AppearancePrototypes | None = None,
    cube0_xy: np.ndarray | None = None,
    last_cube_xy: np.ndarray | None = None,
    cube_was_away: bool = False,
    ball0_xy: np.ndarray | None = None,
    last_ball_xy: np.ndarray | None = None,
    r_ball: float = 0.022,
    max_ticks_if_final_trial: int = 55,
) -> None:
    """Wait after ballistic shot settles for native EpisodeEnded OR multi-signal Trial-2 auto-reset."""
    if tracker.logical_trial == 0:
        cur_c_xy = last_cube_xy.copy() if last_cube_xy is not None else None
        cur_b_xy = last_ball_xy.copy() if last_ball_xy is not None else None
        ball_away = (
            ball0_xy is not None
            and (
                (cur_b_xy is not None and float(np.linalg.norm(cur_b_xy - ball0_xy)) > 0.048)
                or float(np.linalg.norm(ctx.current.tcp[:2] - ball0_xy)) > 0.055
            )
        )
        tick = 0
        while steps_remaining(ctx) > 0:
            safe_hold(ctx, 1, gripper, tracker, expect_stationary=True)
            tick += 1
            # Every 2 ticks, also check visual world-state teleport (works even if TCP parked right at home_tcp!)
            if tick % 2 == 0 and plane_z is not None and scene is not None:
                c = None
                if cube0_xy is not None:
                    c = find_target_cube(
                        ctx.current,
                        plane_z,
                        table_bounds=scene.table_bounds,
                        proto=proto,
                        views=("front",),
                        base_xy=scene.base_xy,
                    )
                    if c is not None:
                        c_xy = c.center[:2]
                        d_c0 = float(np.linalg.norm(c_xy - cube0_xy))
                        if d_c0 > 0.022:
                            cube_was_away = True
                        elif cube_was_away and d_c0 < 0.016:
                            c_jump = float(np.linalg.norm(c_xy - cur_c_xy)) if cur_c_xy is not None else 0.03
                            if c_jump > 0.020:
                                tracker.trigger_reset(ctx)
                        cur_c_xy = c_xy.copy()
                if ball0_xy is not None:
                    b = find_ball(
                        ctx.current,
                        plane_z,
                        table_bounds=scene.table_bounds,
                        proto=proto,
                        views=("front",),
                        base_xy=scene.base_xy,
                        exclude_cube=c,
                    )
                    if b is not None:
                        b_xy = b.center[:2]
                        d_b0 = float(np.linalg.norm(b_xy - ball0_xy))
                        if d_b0 > 0.048:
                            ball_away = True
                        elif ball_away and d_b0 < 0.018 and b.center[2] < plane_z + 2.5 * r_ball:
                            b_jump = float(np.linalg.norm(b_xy - cur_b_xy)) if cur_b_xy is not None else 0.06
                            if b_jump > 0.040:
                                tracker.trigger_reset(ctx)
                        cur_b_xy = b_xy.copy()
    else:
        safe_hold(
            ctx,
            min(max_ticks_if_final_trial, max(1, steps_remaining(ctx))),
            gripper,
            tracker,
            expect_stationary=True,
        )


def execute_ball(
    ctx: Any,
    scene: SceneState,
    demo_info: DemoAnalysis,
    trial_memory: dict[str, Any],
    tracker: TrialTracker,
) -> dict[str, Any]:
    """Execute ramp+ball release with Trial 1 -> Trial 2 live energy & lateral calibration."""
    pz = scene.plane_z
    proto = demo_info.prototypes
    assert scene.cube is not None and scene.ring is not None and scene.ball is not None and scene.ramp is not None
    cube0 = scene.cube.center[:2].copy()
    ring0 = scene.ring.center[:2].copy()
    ramp = scene.ramp

    cr = ring0 - cube0
    d_cr = float(np.linalg.norm(cr))
    u_cr = cr / max(d_cr, 1e-6)

    c_down, c_lat = ramp.to_local(cube0)
    r_down, r_lat = ramp.to_local(ring0)
    defl_ang = float(np.arctan2(r_lat - c_lat, max(0.02, r_down - c_down)))

    ok, r_ball = grasp_ball(ctx, scene.ball, scene, tracker, proto=proto)
    if not ok:
        _wait_for_terminal_or_trial_reset(ctx, tracker, gripper=1, max_ticks_if_final_trial=10)
        return {"method": "ball", "status": "grasp_failed"}

    s_down_min, s_down_max = ramp.s_down_bounds
    s_lat_min, s_lat_max = ramp.s_lat_bounds
    lat_margin = max(0.018, r_ball + 0.005)
    down_margin = 0.016
    s_d_lo = min(s_down_max - 0.01, s_down_min + down_margin)
    s_d_hi = max(s_d_lo + 0.005, s_down_max - down_margin)

    slope = float(np.tan(ramp.slope_rad))
    prev = trial_memory.get("ball_prev")
    if prev is None:
        # Rolling-resistance slope compensation (shallower ramps lose more energy per unit height than steep ramps)
        exec_eff = max(0.35, 1.0 - 0.08 / max(slope, 0.16))
        k_base = float(np.clip(0.270 * (0.843 / exec_eff), 0.22, 0.38))
        k_prior = k_base
        if demo_info.demo_ball_dh_ratio is not None:
            adj_ratio = float(demo_info.demo_ball_dh_ratio)
            if demo_info.demo_ramp_slope_rad is not None:
                demo_eff = max(0.35, 1.0 - 0.08 / max(float(np.tan(demo_info.demo_ramp_slope_rad)), 0.16))
                adj_ratio = float(np.clip(adj_ratio * (demo_eff / exec_eff), 0.14, 0.55))
            k_prior = 0.70 * k_base + 0.30 * adj_ratio
        dh_target = float(k_prior * d_cr)
        dl_target = float(np.clip(-0.048 * np.sin(defl_ang), -0.013, 0.013))
    else:
        dh_prev = float(prev["dh"])
        dl_prev = float(prev["dl"])
        d_act = float(prev["d_actual"])
        lat_err = float(prev["lat_err"])
        ball_pass_err = prev.get("ball_pass_lat_err")

        if d_act > 0.018:
            # Account for ramp rolling loss + cube linear velocity damping (empirical d ~ dh^0.65 -> invert with ^1.55)
            scale = float(np.clip((d_cr / max(d_act, 0.025)) ** 1.55, 0.38, 2.4))
            dh_target = dh_prev * scale
            # If cube landed +lat relative to ring (lat_err > 0), shift hit MORE +lat to deflect cube -lat
            dl_target = float(np.clip(dl_prev + 0.16 * lat_err, -0.016, 0.016))
        else:
            dh_target = dh_prev
            if ball_pass_err is not None:
                dl_target = float(np.clip(dl_prev - 0.85 * float(ball_pass_err), -0.025, 0.025))
            else:
                dl_target = 0.0

    s_lat_cmd = float(np.clip(c_lat + dl_target, s_lat_min + lat_margin, s_lat_max - lat_margin))
    z_at_center = ramp.surface_z(ramp.world_xy(0.0, s_lat_cmd))
    s_down_raw = (z_at_center - (pz + dh_target)) / max(slope, 0.10)
    s_down_cmd = float(np.clip(s_down_raw, s_d_lo, s_d_hi))

    rel_xy = ramp.world_xy(s_down_cmd, s_lat_cmd)
    z_surf = ramp.surface_z(rel_xy)
    dh_actual = max(0.012, z_surf - pz)
    z_rel_tcp = z_surf + (r_ball / max(float(np.cos(ramp.slope_rad)), 0.5)) + 0.003
    z_transit = max(pz + 0.24, ramp.z_max + 0.075)

    down_ang = float(np.arctan2(ramp.downhill[1], ramp.downhill[0]))
    rpy_rel = top_down(wrap_angle(down_ang))

    safe_move(ctx, [rel_xy[0], rel_xy[1], z_transit], rpy_rel, gripper=-1, max_step_m=0.032, tolerance_m=0.008, tracker=tracker, plane_z=pz, yaw_safe=True)
    safe_move(ctx, [rel_xy[0], rel_xy[1], z_rel_tcp + 0.05], rpy_rel, gripper=-1, max_step_m=0.020, tolerance_m=0.005, tracker=tracker, plane_z=pz)
    safe_move(ctx, [rel_xy[0], rel_xy[1], z_rel_tcp], rpy_rel, gripper=-1, max_step_m=0.010, tolerance_m=0.003, tracker=tracker, plane_z=pz)
    safe_hold(ctx, 4, -1, tracker)

    trial_memory["ball_prev"] = {
        "dh": dh_actual,
        "dl": float(s_lat_cmd - c_lat),
        "d_actual": 0.0,
        "lat_err": 0.0,
        "ball_pass_lat_err": None,
    }

    ball0 = scene.ball.center[:2].copy()

    safe_hold(ctx, 4, 1, tracker)
    # Park TCP clearly above the release point AND guaranteed >= 0.18m away from home_tcp for unambiguous reset detection!
    park_xy = rel_xy.copy()
    park_z = min(z_rel_tcp + 0.12, float(tracker.home_tcp[2]) - 0.18)
    park_z = max(park_z, max(z_rel_tcp + 0.055, pz + 0.12))
    park_xyz = np.array([park_xy[0], park_xy[1], park_z], dtype=float)
    if float(np.linalg.norm(park_xyz - tracker.home_tcp)) < 0.18:
        away_xy = park_xy - tracker.home_tcp[:2]
        an = float(np.linalg.norm(away_xy))
        u_away = away_xy / an if an > 1e-4 else -ramp.downhill
        x0, x1, y0, y1 = scene.table_bounds
        cand_xy = np.array(
            [
                float(np.clip(tracker.home_tcp[0] + 0.20 * u_away[0], x0 + 0.05, x1 - 0.05)),
                float(np.clip(tracker.home_tcp[1] + 0.20 * u_away[1], y0 + 0.05, y1 - 0.05)),
            ],
            dtype=float,
        )
        # Ensure lateral park shift clears the top crest of steep ramps too
        safe_lat_z = max(park_z, ramp.z_max + 0.045)
        park_xyz = np.array([cand_xy[0], cand_xy[1], safe_lat_z], dtype=float)
    safe_move(ctx, park_xyz, rpy_rel, gripper=1, max_step_m=0.026, tracker=tracker, plane_z=pz)

    def _update_ball_mem(cur_cube_xy: np.ndarray, b_trace: list[np.ndarray]) -> None:
        d_act = float((cur_cube_xy - cube0) @ u_cr)
        _, fc_lat = ramp.to_local(cur_cube_xy)
        l_err = float(fc_lat - r_lat)
        bp_err = None
        if b_trace:
            b_local = [ramp.to_local(b[:2]) for b in b_trace]
            best_b = min(b_local, key=lambda bl: abs(bl[0] - c_down))
            if abs(best_b[0] - c_down) < 0.08:
                bp_err = float(best_b[1] - c_lat)
        trial_memory["ball_prev"].update(
            {
                "d_actual": d_act,
                "lat_err": l_err,
                "ball_pass_lat_err": bp_err,
            }
        )

    final_cube, ball_trace, cube_was_away = _wait_cube_settle(
        ctx,
        cube0,
        pz,
        scene,
        proto,
        tracker,
        gripper=1,
        max_wait_ticks=95,
        track_ball=True,
        ball0_xy=ball0,
        r_ball=r_ball,
        on_update=_update_ball_mem,
    )
    _update_ball_mem(final_cube, ball_trace)

    _wait_for_terminal_or_trial_reset(
        ctx,
        tracker,
        gripper=1,
        plane_z=pz,
        scene=scene,
        proto=proto,
        cube0_xy=cube0,
        last_cube_xy=final_cube,
        cube_was_away=cube_was_away,
        ball0_xy=ball0,
        last_ball_xy=(ball_trace[-1][:2].copy() if ball_trace else None),
        r_ball=r_ball,
    )
    return {
        "method": "ball",
        "status": "shot_completed",
        "trial": tracker.logical_trial,
        "dh": dh_actual,
        "dl": float(s_lat_cmd - c_lat),
        "d_actual": float(trial_memory["ball_prev"]["d_actual"]),
        "lat_err": float(trial_memory["ball_prev"]["lat_err"]),
    }


def _pivot_arc_to_angle(
    ctx: Any,
    pivot_xy: np.ndarray,
    radius: float,
    z_grasp: float,
    start_ang: float,
    target_ang: float,
    tool_sign: float,
    tracker: TrialTracker,
    plane_z: float,
) -> None:
    """Smoothly pivot grasped cue post along circular arc around rail pivot center."""
    delta = wrap_angle(target_ang - start_ang)
    n_steps = max(2, int(np.ceil(abs(delta) / np.deg2rad(3.5))))
    for k in range(1, n_steps + 1):
        ang = wrap_angle(start_ang + delta * (k / n_steps))
        pos_xy = pivot_xy - radius * np.array([np.cos(ang), np.sin(ang)], dtype=float)
        yaw_cmd = wrap_angle(ang if tool_sign >= 0.0 else ang + np.pi)
        safe_move(
            ctx,
            [pos_xy[0], pos_xy[1], z_grasp],
            top_down(yaw_cmd),
            gripper=-1,
            max_step_m=0.015,
            tolerance_m=0.005,
            max_ticks=25,
            tracker=tracker,
            plane_z=plane_z,
        )


def execute_cue(
    ctx: Any,
    scene: SceneState,
    demo_info: DemoAnalysis,
    trial_memory: dict[str, Any],
    tracker: TrialTracker,
) -> dict[str, Any]:
    """Execute rail-guided cue with live shaft-ray aiming + full-stroke strike + 2-trial calibration."""
    pz = scene.plane_z
    proto = demo_info.prototypes
    assert scene.cube is not None and scene.ring is not None and scene.cue is not None
    cube0 = scene.cube.center[:2].copy()
    ring0 = scene.ring.center[:2].copy()
    cube_half = 0.5 * float(np.mean(scene.cube.size_xy))
    cue = scene.cue

    cr = ring0 - cube0
    d_cr = float(np.linalg.norm(cr))
    u_cr = cr / max(d_cr, 1e-6)
    ang_cr = float(np.arctan2(u_cr[1], u_cr[0]))

    ok, _post_xyz, _grasp_yaw, tool_sign = grasp_cue_post(ctx, cue, scene, tracker, proto=proto)
    if not ok:
        _wait_for_terminal_or_trial_reset(ctx, tracker, gripper=1, max_ticks_if_final_trial=10)
        return {"method": "cue", "status": "grasp_failed"}

    z_grasp = float(ctx.current.tcp[2])
    post_xy = ctx.current.tcp[:2].copy()
    pivot_xy = cue.pivot_xy.copy()
    piv_r = float(np.clip(np.linalg.norm(pivot_xy - post_xy), 0.035, 0.55 * cue.shaft_length_m))

    init_ang = float(np.arctan2(pivot_xy[1] - post_xy[1], pivot_xy[0] - post_xy[0]))
    ang_pc = float(np.arctan2(cube0[1] - pivot_xy[1], cube0[0] - pivot_xy[0]))

    # Compute target perpendicular offset of cube0 from cue shaft ray (+lat means shaft hits CW side -> cube goes CCW)
    prev = trial_memory.get("cue_prev")
    if prev is None:
        defl = wrap_angle(ang_cr - ang_pc)
        aim_ang = wrap_angle(ang_pc - float(np.clip(0.35 * defl, -0.045, 0.045)))
        # Desired perpendicular offset of cube center relative to cue shaft ray:
        # positive defl (ring is CCW of pc->cube) -> aim slightly CW -> cube lies on +lat side of ray!
        perp_target = float(np.clip(0.020 * np.sin(defl), -0.007, 0.007))
        # Direct PD-step strike velocity calibration (v_peak ~ 6.3 * step_amp, matching demo's ~1.50 * sqrt(d_cr))
        v_scale = 1.50
        if demo_info.demo_cue_v_scale is not None:
            v_scale = 0.65 * 1.50 + 0.35 * float(demo_info.demo_cue_v_scale)
        v_strike = float(np.clip(v_scale * np.sqrt(max(d_cr, 0.04)), 0.34, 1.02))
    else:
        v_prev = float(prev["v_strike"])
        ang_prev = float(prev["aim_ang"])
        perp_prev = float(prev["perp_target"])
        d_act = float(prev["d_actual"])
        ang_err = float(prev["ang_err"])
        if d_act > 0.018:
            # Slightly above sqrt (0.60) to compensate linear cube damping on Trial 2
            scale = float(np.clip((d_cr / max(d_act, 0.025)) ** 0.60, 0.55, 1.80))
            v_strike = float(np.clip(v_prev * scale, 0.30, 1.08))
            # If cube went CCW of ring (ang_err > 0), rotate aim MORE CCW (more negative perp_target) to push cube CW
            aim_ang = wrap_angle(ang_prev + float(np.clip(0.45 * ang_err, -0.06, 0.06)))
            perp_target = float(np.clip(perp_prev - 0.018 * np.sin(ang_err), -0.011, 0.011))
        else:
            v_strike = v_prev
            aim_ang = ang_pc
            perp_target = 0.0

    # Pivot cue smoothly toward initial aim_ang
    _pivot_arc_to_angle(ctx, pivot_xy, piv_r, z_grasp, init_ang, aim_ang, tool_sign, tracker, pz)
    safe_hold(ctx, 3, -1, tracker)

    # Closed-loop LIVE VISUAL SHAFT-RAY AIMING (up to 2 micro-adjustments, immune to pivot bias!)
    live_ang: float | None = None
    tip_from_piv: float | None = None
    for _trim in range(2):
        la, tfp, shaft_pt = measure_live_cue_shaft_ray(
            ctx.current,
            pivot_xy,
            ctx.current.tcp[:2],
            pz,
            shaft_z=cue.shaft_z,
            shaft_len_hint=cue.shaft_length_m,
            approx_ang=aim_ang,
        )
        if la is None or shaft_pt is None:
            break
        live_ang = la
        if tfp is not None:
            tip_from_piv = tfp
        # Exact perpendicular distance from live shaft ray to cube0
        u_la = np.array([np.cos(la), np.sin(la)], dtype=float)
        lat_la = np.array([-u_la[1], u_la[0]], dtype=float)
        rel_c = cube0 - shaft_pt
        along_c = max(0.10, float(rel_c @ u_la))
        perp_cur = float(rel_c @ lat_la)
        # Positive (perp_cur - perp_target) means cube is TOO FAR +lat (CCW) of ray -> rotate shaft CCW!
        d_ang = float(np.arctan2(perp_cur - perp_target, along_c))
        if abs(d_ang) < 0.010 or abs(d_ang) > 0.25:
            break
        cur_post_ang = float(np.arctan2(pivot_xy[1] - ctx.current.tcp[1], pivot_xy[0] - ctx.current.tcp[0]))
        cur_r = float(np.linalg.norm(pivot_xy - ctx.current.tcp[:2]))
        _pivot_arc_to_angle(
            ctx,
            pivot_xy,
            cur_r,
            z_grasp,
            cur_post_ang,
            wrap_angle(cur_post_ang + d_ang),
            tool_sign,
            tracker,
            pz,
        )
        safe_hold(ctx, 3, -1, tracker)

    strike_ang = live_ang if live_ang is not None else aim_ang
    u_strike = np.array([np.cos(strike_ang), np.sin(strike_ang)], dtype=float)
    yaw_cmd = wrap_angle(strike_ang if tool_sign >= 0.0 else strike_ang + np.pi)
    rpy_strike = top_down(yaw_cmd)

    pre_tcp = ctx.current.tcp.copy()
    cur_r = float(np.linalg.norm(pivot_xy - pre_tcp[:2]))
    dist_piv_to_cube = float(np.linalg.norm(cube0 - pivot_xy))
    tip_reach = tip_from_piv if tip_from_piv is not None else max(0.12, cue.shaft_length_m - cue.pivot_radius_m)
    gap_to_cube = max(0.01, dist_piv_to_cube - tip_reach - cube_half)

    # Under joint_servo PD step response, peak strike velocity is linear in single-step amplitude (v_peak ~ 6.3 * step_amp)
    step_amp = float(np.clip(v_strike / 6.3, 0.045, 0.165))
    max_fwd_from_cur = cur_r + 0.028

    # If desired step_amp exceeds available forward rail clearance, slowly pull post back along -u_strike first!
    if step_amp > max_fwd_from_cur:
        pullback = float(min(0.065, step_amp - max_fwd_from_cur + 0.008))
        pb_xy = pre_tcp[:2] - pullback * u_strike
        safe_move(ctx, [pb_xy[0], pb_xy[1], z_grasp], rpy_strike, gripper=-1, max_step_m=0.012, tolerance_m=0.004, tracker=tracker, plane_z=pz)
        safe_hold(ctx, 3, -1, tracker)
        pre_tcp = ctx.current.tcp.copy()
        cur_r = float(np.linalg.norm(pivot_xy - pre_tcp[:2]))
        gap_to_cube += pullback
    # Conversely, if cube is farther than step_amp allows, close excess gap gently before firing so step_amp stays exact
    elif gap_to_cube + 0.026 > step_amp and gap_to_cube > 0.028:
        pre_adv = float(min(gap_to_cube - 0.022, cur_r - 0.025))
        if pre_adv > 0.008:
            adv_xy = pre_tcp[:2] + pre_adv * u_strike
            safe_move(ctx, [adv_xy[0], adv_xy[1], z_grasp], rpy_strike, gripper=-1, max_step_m=0.010, tolerance_m=0.004, tracker=tracker, plane_z=pz)
            safe_hold(ctx, 3, -1, tracker)
            pre_tcp = ctx.current.tcp.copy()
            cur_r = float(np.linalg.norm(pivot_xy - pre_tcp[:2]))
            gap_to_cube = max(0.01, gap_to_cube - pre_adv)

    stroke_m = float(np.clip(max(step_amp, gap_to_cube + 0.024), 0.045, cur_r + 0.032))

    trial_memory["cue_prev"] = {
        "v_strike": v_strike,
        "aim_ang": strike_ang,
        "perp_target": perp_target,
        "d_actual": 0.0,
        "ang_err": 0.0,
    }

    # Execute direct PD-step strike (7 ticks holding tgt_final -> full smooth follow-through, zero mid-swing braking!)
    tgt_final = np.array([pre_tcp[0] + stroke_m * u_strike[0], pre_tcp[1] + stroke_m * u_strike[1], z_grasp], dtype=float)
    for _ in range(7):
        if steps_remaining(ctx) < 2:
            break
        if not safe_act(ctx, np.r_[tgt_final, rpy_strike, -1.0], tracker):
            break

    def _update_cue_mem(cur_cube_xy: np.ndarray, _b_trace: list[np.ndarray]) -> None:
        disp = cur_cube_xy - cube0
        d_act = float(disp @ u_cr)
        a_err = 0.0
        if float(np.linalg.norm(disp)) > 0.025:
            ang_act = float(np.arctan2(disp[1], disp[0]))
            a_err = wrap_angle(ang_act - ang_cr)
        trial_memory["cue_prev"].update({"d_actual": d_act, "ang_err": a_err})

    final_cube, _, cube_was_away = _wait_cube_settle(
        ctx,
        cube0,
        pz,
        scene,
        proto,
        tracker,
        gripper=-1,
        max_wait_ticks=65,
        track_ball=False,
        on_update=_update_cue_mem,
    )
    _update_cue_mem(final_cube, [])

    _wait_for_terminal_or_trial_reset(
        ctx,
        tracker,
        gripper=-1,
        plane_z=pz,
        scene=scene,
        proto=proto,
        cube0_xy=cube0,
        last_cube_xy=final_cube,
        cube_was_away=cube_was_away,
    )
    return {
        "method": "cue",
        "status": "strike_completed",
        "trial": tracker.logical_trial,
        "v_strike": v_strike,
        "aim_ang_deg": float(np.degrees(strike_ang)),
        "d_actual": float(trial_memory["cue_prev"]["d_actual"]),
        "ang_err_deg": float(np.degrees(float(trial_memory["cue_prev"]["ang_err"]))),
    }
