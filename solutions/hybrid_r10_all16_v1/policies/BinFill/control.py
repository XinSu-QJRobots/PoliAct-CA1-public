"""Closed-loop velocity-matched capture, clearance-aligned bin placement, and button pressing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from poliact.contracts import EpisodeEnded, NeedObservation
from poliact.control import press_contact
from poliact.perception.geometry import project, top_down

from .perception import (
    CubeObs,
    SceneModel,
    check_drop_bounce,
    inspect_held_cube,
    refine_bin_overhead,
    refine_button_overhead,
)
from .tracker import CubeStreamTracker, CubeTrack

# Panda wrist flange joint (J6) physical limit is +-2.897 rad; stay comfortably inside +-2.15 rad.
_J6_SAFE_LIMIT = 2.15


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _azimuth_delta(cur_xy: np.ndarray, tgt_xy: np.ndarray, base_xy: np.ndarray | None) -> float:
    """Estimate base shoulder azimuth change when moving from cur_xy to tgt_xy."""
    if base_xy is None:
        return 0.0
    v0 = cur_xy - base_xy
    v1 = tgt_xy - base_xy
    if float(np.linalg.norm(v0)) < 0.08 or float(np.linalg.norm(v1)) < 0.08:
        return 0.0
    a0 = float(np.arctan2(v0[1], v0[0]))
    a1 = float(np.arctan2(v1[1], v1[0]))
    return _wrap_angle(a1 - a0)


def _nearest_equivalent_yaw(
    base_yaw: float,
    ref_yaw: float,
    period: float = np.pi,
    *,
    current_j6: float | None = None,
    delta_azimuth: float = 0.0,
) -> float:
    """Choose equivalent yaw (mod period) minimizing wrist travel while respecting J6 joint limits."""
    best = _wrap_angle(base_yaw)
    best_cost = float("inf")
    seen: list[float] = []
    for k in range(-4, 5):
        cand = _wrap_angle(base_yaw + k * period)
        if any(abs(_wrap_angle(cand - prev)) < 1e-4 for prev in seen):
            continue
        seen.append(cand)
        d_yaw = _wrap_angle(cand - ref_yaw)
        cost = abs(d_yaw)
        if current_j6 is not None:
            # For top-down Panda kinematics, flange angle shifts as j6_pred ~= j6_cur + d_az - d_yaw
            j6_pred = float(current_j6) + float(delta_azimuth) - d_yaw
            excess = max(0.0, abs(j6_pred) - _J6_SAFE_LIMIT)
            cost += 12.0 * excess + 0.12 * abs(j6_pred)
        if cost < best_cost:
            best_cost = cost
            best = cand
    return best


def _current_j6(ctx) -> float | None:
    joints = ctx.current.joints
    if joints is not None and len(joints) >= 7:
        return float(joints[6])
    return None


def _is_holding(ctx, scene: SceneModel) -> bool:
    """Scale-invariant proprioceptive grasp verification relative to measured open finger width."""
    if not len(ctx.current.fingers_m):
        return False
    width = float(np.mean(ctx.current.fingers_m))
    open_ref = max(0.032, float(scene.open_finger_m))
    return 0.004 < width < (open_ref - 0.0025)


def _safe_transit_z(scene: SceneModel, extra_m: float = 0.13) -> float:
    """Compute E(3) support-relative safe lateral transit height (zero hardcoded world-Z bounds!)."""
    plat_z = scene.platform.surface_z if scene.platform is not None else scene.support_z
    base_top = max(scene.support_z, plat_z, scene.bin.rim_z, scene.button.top_z)
    return float(base_top + extra_m)


def _is_reachable(xy: np.ndarray, scene: SceneModel) -> bool:
    """E(3)-equivariant reachability check anchored to measured robot base or initial TCP."""
    if scene.robot_base_xy is not None:
        r = float(np.linalg.norm(xy - scene.robot_base_xy))
        return 0.18 <= r <= 0.78
    return float(np.linalg.norm(xy - scene.initial_tcp[:2])) <= 0.72


def _in_front_fov(obs, xyz: np.ndarray, margin_px: float = 10.0) -> bool:
    """Check whether a 3D world point projects cleanly inside the front camera FOV."""
    cam = obs.cameras.get("front")
    if cam is None:
        return True
    h, w = cam.depth_m.shape
    uv, depth = project(cam, np.asarray(xyz, float).reshape(1, 3))
    if len(depth) == 0 or depth[0] <= 0.08:
        return False
    u, v = float(uv[0, 0]), float(uv[0, 1])
    return margin_px <= u <= (w - 1.0 - margin_px) and margin_px <= v <= (h - 1.0 - margin_px)


def _choose_grasp_yaw(
    target: CubeObs,
    neighbors: list[CubeObs],
    current_yaw: float,
    stream_vel: np.ndarray,
    scene: SceneModel | None = None,
    *,
    current_j6: float | None = None,
    cur_tcp_xy: np.ndarray | None = None,
) -> tuple[float, float]:
    """Select flat-face grasp yaw in {theta, theta + pi/2} maximizing finger clearance & J6 headroom."""
    d_az = (
        _azimuth_delta(cur_tcp_xy, target.xyz[:2], scene.robot_base_xy)
        if (scene is not None and cur_tcp_xy is not None)
        else 0.0
    )
    cands = [
        _nearest_equivalent_yaw(
            target.yaw_rad, current_yaw, np.pi, current_j6=current_j6, delta_azimuth=d_az
        ),
        _nearest_equivalent_yaw(
            target.yaw_rad + np.pi / 2.0, current_yaw, np.pi, current_j6=current_j6, delta_azimuth=d_az
        ),
    ]
    best_yaw = cands[0]
    best_score = -1e9
    best_clearance = 1.0

    vel_norm = float(np.linalg.norm(stream_vel))
    vel_unit = stream_vel / vel_norm if vel_norm > 0.008 else None
    open_span = max(0.042, (scene.open_finger_m if scene is not None else 0.040) + 0.008)

    for yaw in cands:
        jaw_axis = np.array([-np.sin(yaw), np.cos(yaw)], dtype=float)
        orth_axis = np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
        pad_a = target.xyz[:2] + open_span * jaw_axis
        pad_b = target.xyz[:2] - open_span * jaw_axis
        min_clear = 0.25
        for nb in neighbors:
            if nb is target:
                continue
            d_self = float(np.linalg.norm(nb.xyz[:2] - target.xyz[:2]))
            if d_self < 0.015:
                continue
            d_pad = min(
                float(np.linalg.norm(nb.xyz[:2] - pad_a)),
                float(np.linalg.norm(nb.xyz[:2] - pad_b)),
            )
            rel = nb.xyz[:2] - target.xyz[:2]
            along_jaw = abs(float(rel @ jaw_axis))
            along_orth = abs(float(rel @ orth_axis))
            nb_half = max(0.015, 0.5 * float(nb.size_xy.max()))
            if along_jaw < open_span + nb_half and along_orth < 0.018 + nb_half:
                d_pad = min(d_pad, max(0.0, along_jaw - (open_span - 0.012)))
            min_clear = min(min_clear, d_pad)

        if scene is not None:
            for pad in (pad_a, pad_b):
                if bool(scene.bin.contains_xy(pad, margin_m=0.016)):
                    min_clear = min(min_clear, 0.005)
                if bool(scene.button.contains_xy(pad, margin_m=0.014)):
                    min_clear = min(min_clear, 0.012)

        j6_pen = 0.0
        if current_j6 is not None:
            j6_pred = float(current_j6) + d_az - _wrap_angle(yaw - current_yaw)
            j6_pen = 0.15 * max(0.0, abs(j6_pred) - _J6_SAFE_LIMIT)

        vel_bonus = 0.004 * abs(float(jaw_axis @ vel_unit)) if vel_unit is not None else 0.0
        turn_cost = 0.008 * abs(_wrap_angle(yaw - current_yaw))
        score = min(min_clear, 0.065) + vel_bonus - turn_cost - j6_pen
        if score > best_score:
            best_score = score
            best_yaw = yaw
            best_clearance = min_clear

    return best_yaw, best_clearance


@dataclass
class TargetChoice:
    track: CubeTrack
    grasp_yaw: float
    clearance_m: float
    score: float
    allow_bin_rim: bool = False


def select_target_cube(
    ctx,
    scene: SceneModel,
    tracker: CubeStreamTracker,
    remaining: dict[str, int],
    *,
    blacklist_ids: set[int] | None = None,
    relaxed: bool = False,
) -> TargetChoice | None:
    """Rank live visible tracks via Earliest-Deadline-First (EDF) urgency, reachability, and clearance."""
    needed_colors = {c for c, n in remaining.items() if n > 0}
    if not needed_colors:
        return None

    live_tracks = [tr for tr in tracker.tracks.values() if tr.seen_now]
    all_cubes = [tr.last_obs for tr in live_tracks]
    tcp_xy = ctx.current.tcp[:2]
    cur_yaw = float(ctx.current.tcp[5])
    cur_j6 = _current_j6(ctx)
    blocked = blacklist_ids or set()

    best: TargetChoice | None = None
    for tr in live_tracks:
        if tr.track_id in blocked or tr.color not in needed_colors:
            continue
        obs = tr.last_obs
        if not _is_reachable(obs.xyz[:2], scene):
            continue
        if (not relaxed) and obs.edge_clipped and obs.points < 35:
            continue

        vel = tr.effective_velocity(tracker.stream_velocity, tracker.stream_coherent)
        v_sp = float(np.linalg.norm(vel))

        # Realistic intercept time at step_m=0.030m @ 20Hz (~0.50 m/s lateral + 0.45s descent/align)
        dist_xy = float(np.linalg.norm(obs.xyz[:2] - tcp_xy))
        est_reach_s = dist_xy / 0.50 + 0.45

        pred_xy = obs.xyz[:2] + vel * est_reach_s
        if not _is_reachable(pred_xy, scene):
            continue

        urgency_score = 0.0
        if v_sp >= 0.008:
            u_track = vel / v_sp
            future_xy = obs.xyz[:2] + vel * (est_reach_s + (0.15 if relaxed else 0.35))
            future_xyz = np.array([future_xy[0], future_xy[1], obs.xyz[2]], dtype=float)
            if not _is_reachable(future_xy, scene):
                continue
            # Relax front-FOV border gate when relaxed=True so last-chance reachable cubes are attempted
            if (not relaxed) and not _in_front_fov(ctx.current, future_xyz, margin_px=6.0):
                continue

            bounds = tracker.platform_stream_bounds(scene, axis_unit=u_track) if obs.on_platform else None
            if bounds is not None:
                s_up, s_dn = bounds
                s_now = float(obs.xyz[:2] @ u_track)
                s_rem = s_dn - s_now - (0.020 if relaxed else 0.035)
                t_exit = s_rem / max(v_sp, 1e-4)
                slack = t_exit - est_reach_s
                if slack < (0.10 if relaxed else 0.30):
                    continue
                if (not relaxed) and (s_now - s_up) < 0.015 and obs.edge_clipped:
                    continue
                # Earliest-Deadline-First (EDF): strongly prioritize safely-capturable cubes closest to exit
                # so required cubes never sail off the conveyor while upstream cubes still have abundant time!
                urgency_score = min(6.0, 3.2 / max(slack, 0.35))
            else:
                # Flush-table moving cube: estimate remaining travel within reachability radius along u_track
                anchor = scene.robot_base_xy if scene.robot_base_xy is not None else scene.initial_tcp[:2]
                r_lim = 0.76 if scene.robot_base_xy is not None else 0.70
                rel = obs.xyz[:2] - anchor
                proj = float(rel @ u_track)
                perp2 = float(np.dot(rel, rel) - proj * proj)
                s_max_reach = float(np.sqrt(max(0.0, r_lim * r_lim - perp2))) - proj
                slack = s_max_reach / max(v_sp, 1e-4) - est_reach_s
                if slack < (0.10 if relaxed else 0.30):
                    continue
                urgency_score = min(6.0, 3.2 / max(slack, 0.35))

        yaw, clearance = _choose_grasp_yaw(
            obs, all_cubes, cur_yaw, vel, scene=scene, current_j6=cur_j6, cur_tcp_xy=tcp_xy
        )
        clear_score = min(clearance, 0.08) * 16.0
        if clearance < 0.026:
            clear_score -= 0.4 if relaxed else 1.3
        dist_score = -dist_xy * 1.8
        quota_bonus = 0.05 * min(remaining.get(tr.color, 0), 3)
        age_bonus = 0.10 if tr.age >= 2 else 0.0
        score = urgency_score + clear_score + dist_score + quota_bonus + age_bonus

        if best is None or score > best.score:
            best = TargetChoice(track=tr, grasp_yaw=yaw, clearance_m=clearance, score=score)

    return best


def _step_toward(
    ctx,
    target_xyz: np.ndarray,
    target_rpy: np.ndarray,
    *,
    gripper: float,
    step_m: float = 0.030,
    rot_step_rad: float = 0.11,
) -> None:
    """Issue a single smooth bounded-velocity Cartesian servo command."""
    actual = ctx.current.tcp
    d = np.asarray(target_xyz, float) - actual[:3]
    dist = float(np.linalg.norm(d))
    cmd_pos = actual[:3] + d * min(1.0, float(step_m) / max(dist, 1e-10))
    r_cur = Rotation.from_euler("xyz", actual[3:])
    r_goal = Rotation.from_euler("xyz", target_rpy)
    rotvec = (r_goal * r_cur.inv()).as_rotvec()
    ang = float(np.linalg.norm(rotvec))
    cmd_rpy = (
        Rotation.from_rotvec(rotvec * min(1.0, float(rot_step_rad) / max(ang, 1e-10))) * r_cur
    ).as_euler("xyz")
    ctx.act(np.r_[cmd_pos, cmd_rpy, float(gripper)])


def move_smooth(
    ctx,
    target_xyz: np.ndarray,
    target_rpy: np.ndarray | None = None,
    *,
    gripper: float = 1.0,
    step_m: float = 0.030,
    rot_step_rad: float = 0.11,
    tolerance_m: float = 0.008,
    rot_tol_rad: float = 0.10,
    max_ticks: int = 80,
    on_tick: Callable[[int], None] | None = None,
) -> bool:
    """Move TCP smoothly to target_xyz with stall guard and optional per-tick observer callback."""
    goal_xyz = np.asarray(target_xyz, float)
    goal_rpy = ctx.current.tcp[3:].copy() if target_rpy is None else np.asarray(target_rpy, float)
    stalled = 0
    last_err = float("inf")
    for tick in range(int(max_ticks)):
        actual = ctx.current.tcp
        pos_err = float(np.linalg.norm(goal_xyz - actual[:3]))
        rot_err = float(
            (Rotation.from_euler("xyz", goal_rpy) * Rotation.from_euler("xyz", actual[3:]).inv()).magnitude()
        )
        if pos_err <= tolerance_m and rot_err <= rot_tol_rad:
            return True
        _step_toward(ctx, goal_xyz, goal_rpy, gripper=gripper, step_m=step_m, rot_step_rad=rot_step_rad)
        if on_tick is not None:
            on_tick(tick)
        new_pos_err = float(np.linalg.norm(goal_xyz - ctx.current.tcp[:3]))
        new_rot_err = float(
            (Rotation.from_euler("xyz", goal_rpy) * Rotation.from_euler("xyz", ctx.current.tcp[3:]).inv()).magnitude()
        )
        err = new_pos_err + 0.05 * new_rot_err
        stalled = stalled + 1 if err >= last_err - 0.0003 else 0
        last_err = err
        if stalled >= 12:
            return pos_err <= max(tolerance_m * 2.5, 0.018)
    return float(np.linalg.norm(goal_xyz - ctx.current.tcp[:3])) <= max(tolerance_m * 2.5, 0.018)


def move_to_vantage(
    ctx,
    scene: SceneModel,
    tracker: CubeStreamTracker | None = None,
    *,
    lateral_offset: np.ndarray | None = None,
) -> None:
    """Move empty open hand to a support-relative non-occluding vantage while unwinding J6 safely."""
    base_vantage = max(scene.support_z + 0.28, _safe_transit_z(scene, 0.20))
    init_z = float(scene.initial_tcp[2])
    vantage_z = max(base_vantage, min(init_z, max(base_vantage, init_z - 0.10)))
    vantage_xy = scene.initial_tcp[:2].copy()
    if lateral_offset is not None:
        cand = vantage_xy + np.asarray(lateral_offset, float)
        if _is_reachable(cand, scene):
            vantage_xy = cand
    # Choose a J6-centered yaw for vantage transit so wrist never winds into joint limits!
    d_az = _azimuth_delta(ctx.current.tcp[:2], vantage_xy, scene.robot_base_xy)
    safe_yaw = _nearest_equivalent_yaw(
        0.0, float(ctx.current.tcp[5]), np.pi / 2.0, current_j6=_current_j6(ctx), delta_azimuth=d_az
    )
    rpy = top_down(safe_yaw)
    for _ in range(25):
        target = np.r_[vantage_xy, vantage_z]
        if float(np.linalg.norm(ctx.current.tcp[:3] - target)) < 0.025:
            break
        _step_toward(ctx, target, rpy, gripper=1.0, step_m=0.030, rot_step_rad=0.11)
        if tracker is not None:
            tracker.update(ctx.current, scene)


def _find_target_track(
    tracker: CubeStreamTracker,
    track_id: int,
    color: str,
    expected_xy: np.ndarray,
    gate_m: float = 0.042,
) -> CubeTrack | None:
    """Locate target track by ID, or nearest live same-color track within tight gate if ID split."""
    tr = tracker.get_track(track_id)
    if tr is not None and tr.seen_now:
        return tr
    best: CubeTrack | None = None
    best_d = gate_m
    for cand in tracker.tracks.values():
        if not cand.seen_now or cand.color != color:
            continue
        d = float(np.linalg.norm(cand.last_obs.xyz[:2] - expected_xy))
        if d < best_d:
            best_d = d
            best = cand
    return best


def capture_cube(
    ctx,
    scene: SceneModel,
    tracker: CubeStreamTracker,
    choice: TargetChoice,
) -> tuple[bool, str | None]:
    """Closed-loop velocity-matched capture of a static, moving, or rim-bounced cube with visual verification."""
    track_id = choice.track.track_id
    color = choice.track.color
    grasp_yaw = choice.grasp_yaw
    rpy = top_down(grasp_yaw)
    allow_rim = bool(choice.allow_bin_rim)

    ref_xy = choice.track.last_obs.xyz[:2].copy()
    ref_t = float(choice.track.last_time_s)
    top_z = float(choice.track.last_obs.top_z)
    bottom_z = float(choice.track.last_obs.bottom_z)
    cube_h = max(0.016, top_z - bottom_z)
    vel = choice.track.effective_velocity(tracker.stream_velocity, tracker.stream_coherent).copy()

    hover_m = max(0.050, min(0.080, 1.35 * cube_h))
    lift_m = max(0.080, 2.0 * cube_h)
    stage = "approach"
    missed = 0
    descend_stalls = 0
    last_descend_z: float | None = None
    dt_tick = float(ctx.current.control_dt or 0.05)

    if float(np.mean(ctx.current.fingers_m)) < scene.open_finger_m - 0.008:
        ctx.hold(3, 1)
    safe_approach_z = max(top_z + hover_m, _safe_transit_z(scene, 0.085))
    if float(ctx.current.tcp[2]) < safe_approach_z - 0.01:
        move_smooth(
            ctx,
            np.r_[ctx.current.tcp[:2], safe_approach_z],
            None,
            gripper=1.0,
            step_m=0.030,
            tolerance_m=0.015,
            max_ticks=20,
        )

    for _ in range(95):
        t_now = float(ctx.current.ref.time_s)
        expected_xy = ref_xy + vel * max(0.0, t_now - ref_t)

        tracker.update(ctx.current, scene, views=("front", "wrist"), allow_bin_rim=allow_rim)
        tr = _find_target_track(tracker, track_id, color, expected_xy, gate_m=max(0.038, 1.05 * cube_h))

        if tr is not None:
            track_id = tr.track_id
            ref_xy = tr.last_obs.xyz[:2].copy()
            ref_t = float(tr.last_time_s)
            top_z = 0.65 * top_z + 0.35 * float(tr.last_obs.top_z)
            bottom_z = float(tr.last_obs.bottom_z)
            cube_h = max(0.016, top_z - bottom_z)
            vel = tr.effective_velocity(tracker.stream_velocity, tracker.stream_coherent).copy()
            missed = 0
            v_sp = float(np.linalg.norm(vel))
            if stage == "approach" and v_sp >= 0.008:
                u_track = vel / v_sp
                bounds = tracker.platform_stream_bounds(scene, axis_unit=u_track) if tr.last_obs.on_platform else None
                if bounds is not None and (bounds[1] - float(ref_xy @ u_track)) < 0.025:
                    return False, None
                future_xy = ref_xy + vel * 0.30
                if not _is_reachable(future_xy, scene):
                    return False, None
        else:
            missed += 1
            if stage == "approach" and missed > 5:
                return False, None
            if stage == "descend" and missed > 2:
                move_smooth(
                    ctx,
                    np.r_[ctx.current.tcp[:2], max(top_z + 0.10, _safe_transit_z(scene, 0.095))],
                    rpy,
                    gripper=1.0,
                    step_m=0.028,
                    max_ticks=15,
                )
                return False, None

        t_now = float(ctx.current.ref.time_s)
        cur_tcp = ctx.current.tcp[:3]
        v_sp = float(np.linalg.norm(vel))

        if stage == "approach":
            est_xy = ref_xy + vel * max(0.0, t_now - ref_t)
            dist_lat = float(np.linalg.norm(est_xy - cur_tcp[:2]))
            lead_s = min(0.28, max(0.06, dist_lat / 0.48)) if v_sp >= 0.008 else 0.0
            aim_xy = ref_xy + vel * (max(0.0, t_now - ref_t) + lead_s)
            if not _is_reachable(aim_xy, scene):
                return False, None
            target_z = safe_approach_z if dist_lat > 0.065 else (top_z + hover_m)
            desired = np.r_[aim_xy, target_z]
            xy_err = float(np.linalg.norm(cur_tcp[:2] - (ref_xy + vel * (max(0.0, t_now - ref_t) + dt_tick))))
            rot_err = abs(_wrap_angle(float(ctx.current.tcp[5]) - grasp_yaw))
            if xy_err <= 0.016 and abs(cur_tcp[2] - (top_z + hover_m)) <= 0.020 and rot_err <= 0.18:
                stage = "descend"
            else:
                _step_toward(ctx, desired, rpy, gripper=1.0, step_m=0.030, rot_step_rad=0.11)
                continue

        aim_xy = ref_xy + vel * (max(0.0, t_now - ref_t) + dt_tick)
        contact_depth_m = max(0.008, 0.50 * cube_h)
        min_z_floor = (scene.bin.rim_z if allow_rim else scene.local_support_z(aim_xy)) + max(0.010, 0.35 * cube_h)
        grasp_z = max(min_z_floor, top_z - contact_depth_m)
        desired = np.r_[aim_xy, grasp_z]
        xy_err = float(np.linalg.norm(cur_tcp[:2] - aim_xy))
        z_err = abs(cur_tcp[2] - grasp_z)

        if last_descend_z is not None and abs(cur_tcp[2] - last_descend_z) < 0.0012 and z_err > 0.009:
            descend_stalls += 1
        else:
            descend_stalls = 0
        last_descend_z = float(cur_tcp[2])

        ready_to_close = (missed == 0) and (
            (xy_err <= 0.014 and z_err <= 0.009)
            or (descend_stalls >= 5 and xy_err <= 0.020 and cur_tcp[2] <= top_z - 0.15 * cube_h)
        )
        if descend_stalls >= 7 and not ready_to_close:
            move_smooth(
                ctx,
                np.r_[cur_tcp[:2], max(top_z + 0.10, _safe_transit_z(scene, 0.095))],
                rpy,
                gripper=1.0,
                step_m=0.028,
                max_ticks=15,
            )
            return False, None

        if ready_to_close:
            for k in range(5):
                clamp_xy = ref_xy + vel * (max(0.0, float(ctx.current.ref.time_s) - ref_t) + dt_tick)
                _step_toward(ctx, np.r_[clamp_xy, grasp_z], rpy, gripper=-1.0, step_m=0.025)
                if k >= 2 and _is_holding(ctx, scene):
                    clamp_xy = ref_xy + vel * (max(0.0, float(ctx.current.ref.time_s) - ref_t) + dt_tick)
                    _step_toward(ctx, np.r_[clamp_xy, grasp_z], rpy, gripper=-1.0, step_m=0.025)
                    break

            # Lift straight to bin transit height keeping current yaw (all yaw alignment overlaps transit!)
            lift_target = np.r_[ctx.current.tcp[:2], max(grasp_z + lift_m, _safe_transit_z(scene, 0.105))]
            move_smooth(ctx, lift_target, None, gripper=-1.0, step_m=0.030, tolerance_m=0.015, max_ticks=20)
            ctx.hold(1, -1)

            if not _is_holding(ctx, scene):
                ctx.hold(3, 1)
                return False, None

            vis_color, vis_score = inspect_held_cube(ctx.current, scene)
            verified_color = vis_color if (vis_color is not None and vis_score >= 35) else color
            return True, verified_color

        dz = desired[2] - cur_tcp[2]
        step_z = float(np.clip(dz, -0.024, 0.024))
        dxy = desired[:2] - cur_tcp[:2]
        dxy_norm = float(np.linalg.norm(dxy))
        step_xy = dxy * min(1.0, 0.028 / max(dxy_norm, 1e-10))
        ctx.act(np.r_[cur_tcp[0] + step_xy[0], cur_tcp[1] + step_xy[1], cur_tcp[2] + step_z, rpy, 1.0])

    move_smooth(
        ctx,
        np.r_[ctx.current.tcp[:2], max(top_z + 0.10, _safe_transit_z(scene, 0.095))],
        rpy,
        gripper=1.0,
        step_m=0.028,
        max_ticks=15,
    )
    return False, None


def drop_in_bin(
    ctx,
    scene: SceneModel,
    held_color: str,
    *,
    tracker: CubeStreamTracker | None = None,
) -> tuple[str, CubeObs | None]:
    """Transport held cube to bin center with J6-safe aperture alignment while keeping tracker warm."""
    bm = scene.bin
    cur_yaw = float(ctx.current.tcp[5])
    bin_axis_yaw = float(np.arctan2(bm.opening_axes_xy[0, 1], bm.opening_axes_xy[0, 0]))
    d_az = _azimuth_delta(ctx.current.tcp[:2], bm.center_xy, scene.robot_base_xy)
    drop_yaw = _nearest_equivalent_yaw(
        bin_axis_yaw, cur_yaw, np.pi / 2.0, current_j6=_current_j6(ctx), delta_azimuth=d_az
    )
    rpy = top_down(drop_yaw)

    def _keep_warm(tick: int) -> None:
        if tracker is not None and (tick % 3 == 0):
            tracker.update(ctx.current, scene, views=("front",))

    transit_z = max(_safe_transit_z(scene, 0.105), float(ctx.current.tcp[2]))
    if float(ctx.current.tcp[2]) < transit_z - 0.015:
        move_smooth(
            ctx,
            np.r_[ctx.current.tcp[:2], transit_z],
            None,
            gripper=-1.0,
            step_m=0.030,
            tolerance_m=0.015,
            max_ticks=20,
            on_tick=_keep_warm,
        )

    move_smooth(
        ctx,
        np.r_[bm.center_xy, transit_z],
        rpy,
        gripper=-1.0,
        step_m=0.030,
        rot_step_rad=0.11,
        tolerance_m=0.008,
        rot_tol_rad=0.10,
        max_ticks=60,
        on_tick=_keep_warm,
    )

    if not _is_holding(ctx, scene):
        ctx.hold(3, 1)
        return "slipped", None

    # Overhead parallax-free bin refinement right before lowering
    scene.bin = refine_bin_overhead(ctx.current, scene)
    bm = scene.bin
    bin_axis_yaw = float(np.arctan2(bm.opening_axes_xy[0, 1], bm.opening_axes_xy[0, 0]))
    drop_yaw = _nearest_equivalent_yaw(
        bin_axis_yaw, float(ctx.current.tcp[5]), np.pi / 2.0, current_j6=_current_j6(ctx), delta_azimuth=0.0
    )
    rpy = top_down(drop_yaw)

    held_half = max(0.018, float(np.mean(ctx.current.fingers_m)))
    drop_z = bm.rim_z + max(0.058, held_half + 0.038)
    move_smooth(
        ctx,
        np.r_[bm.center_xy, drop_z],
        rpy,
        gripper=-1.0,
        step_m=0.028,
        rot_step_rad=0.11,
        tolerance_m=0.006,
        rot_tol_rad=0.08,
        max_ticks=25,
        on_tick=_keep_warm,
    )

    if not _is_holding(ctx, scene):
        ctx.hold(3, 1)
        move_smooth(ctx, np.r_[bm.center_xy, transit_z], None, gripper=1.0, step_m=0.030, max_ticks=20)
        return "slipped", None

    ctx.hold(4, 1)
    retreat_z = max(transit_z, bm.rim_z + 0.115)
    move_smooth(
        ctx,
        np.r_[bm.center_xy, retreat_z],
        None,
        gripper=1.0,
        step_m=0.030,
        tolerance_m=0.015,
        max_ticks=20,
        on_tick=_keep_warm,
    )
    ctx.hold(1, 1)
    if tracker is not None:
        tracker.update(ctx.current, scene, views=("front",))

    if float(np.mean(ctx.current.fingers_m)) < scene.open_finger_m - 0.012:
        return "release_failed", None

    bounced = check_drop_bounce(ctx.current, scene, held_color)
    if bounced is not None:
        return "bounced", bounced

    return "dropped", None


def discard_wrong_cube(ctx, scene: SceneModel, tracker: CubeStreamTracker) -> None:
    """Safely discard an accidentally grasped wrong-color cube at a verified reachable clear spot."""
    candidates: list[np.ndarray] = []
    u = tracker.stream_unit_axis()
    if scene.platform is not None and u is not None:
        p = scene.platform
        proj = (p.corners_xy() - p.center_xy) @ u
        candidates.append(p.center_xy + u * (float(proj.max()) * 0.65))
        candidates.append(p.center_xy + u * (float(proj.max()) * 0.45))

    for r in (0.14, 0.22, 0.08):
        for ang in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
            candidates.append(scene.initial_tcp[:2] + r * np.array([np.cos(ang), np.sin(ang)]))
    candidates.append(scene.initial_tcp[:2].copy())

    best_xy: np.ndarray | None = None
    best_score = -1e9
    for xy in candidates:
        if not _is_reachable(xy, scene):
            continue
        if bool(scene.bin.contains_xy(xy, margin_m=0.095)):
            continue
        if bool(scene.button.contains_xy(xy, margin_m=0.085)):
            continue
        d_bin = float(np.linalg.norm(xy - scene.bin.center_xy))
        d_btn = float(np.linalg.norm(xy - scene.button.center_xy))
        score = min(d_bin, 0.35) + min(d_btn, 0.30)
        if score > best_score:
            best_score = score
            best_xy = xy

    discard_xy = best_xy if best_xy is not None else scene.initial_tcp[:2].copy()
    d_az = _azimuth_delta(ctx.current.tcp[:2], discard_xy, scene.robot_base_xy)
    safe_yaw = _nearest_equivalent_yaw(
        float(ctx.current.tcp[5]), float(ctx.current.tcp[5]), np.pi, current_j6=_current_j6(ctx), delta_azimuth=d_az
    )
    rpy = top_down(safe_yaw)
    transit_z = _safe_transit_z(scene, 0.13)
    move_smooth(ctx, np.r_[ctx.current.tcp[:2], transit_z], rpy, gripper=-1.0, step_m=0.030, max_ticks=20)
    move_smooth(ctx, np.r_[discard_xy, transit_z], rpy, gripper=-1.0, step_m=0.030, max_ticks=40)
    drop_z = scene.local_support_z(discard_xy) + 0.06
    move_smooth(ctx, np.r_[discard_xy, drop_z], rpy, gripper=-1.0, step_m=0.024, max_ticks=20)
    ctx.hold(6, 1)
    move_smooth(ctx, np.r_[discard_xy, transit_z], rpy, gripper=1.0, step_m=0.030, max_ticks=20)


def press_stop_button(ctx, scene: SceneModel) -> bool:
    """Move overhead above button, re-anchor cap center from wrist camera, and execute bounded press."""
    btn = scene.button
    rpy = top_down(0.0)
    transit_z = _safe_transit_z(scene, 0.14)

    move_smooth(ctx, np.r_[ctx.current.tcp[:2], transit_z], rpy, gripper=1.0, step_m=0.030, max_ticks=25)
    move_smooth(ctx, np.r_[btn.center_xy, transit_z], rpy, gripper=1.0, step_m=0.030, tolerance_m=0.008, max_ticks=55)
    ctx.hold(2, 1)

    scene.button = refine_button_overhead(ctx.current, scene)

    for attempt in range(2):
        btn_h = max(0.012, float(scene.button.top_z - scene.button.base_z))
        target = {
            "id": "stop_button",
            "xyz": np.array(
                [scene.button.center_xy[0], scene.button.center_xy[1], scene.button.top_z - 0.35 * btn_h]
            ),
            "top_z": float(scene.button.top_z),
            "bottom_z": float(scene.button.base_z),
        }
        overtravel = 0.012 if attempt == 0 else 0.020
        try:
            press_contact(
                ctx,
                target,
                hover_m=0.045,
                overtravel_m=overtravel,
                tcp_offset_m=0.0,
                retreat_m=0.06,
                step_m=0.025,
                close_ticks=4,
                descent_step_m=0.003,
                contact_hold_ticks=3,
                max_ticks=85,
                approach_path="direct",
                role=f"stop_button_{attempt}",
                button_id="stop_button",
            )
        except EpisodeEnded:
            return True
        except NeedObservation:
            pass
        if ctx.current.terminal is not None:
            return True
        move_smooth(ctx, np.r_[scene.button.center_xy, transit_z], rpy, gripper=1.0, step_m=0.028, max_ticks=25)
        ctx.hold(2, 1)
        scene.button = refine_button_overhead(ctx.current, scene)

    return ctx.current.terminal is not None
