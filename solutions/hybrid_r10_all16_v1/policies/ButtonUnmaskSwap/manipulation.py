"""Active-perception dual-button pressing and stepped-cover manipulation primitives."""

from __future__ import annotations

from typing import Any

import numpy as np

from poliact.contracts import ActionRejected, NeedObservation
from poliact.control import inspect_workspace, press_contact
from poliact.perception import top_down

from .scene_init import ButtonTarget
from .tracker import TopBossClosedTracker, estimate_boss_pose_and_yaw

PRESS_DEADLINE_STEP = 179


def _clamp_away_from_obstacles(
    xy: np.ndarray,
    z: float,
    tracker: TopBossClosedTracker,
    margin_m: float = 0.045,
) -> tuple[np.ndarray, bool]:
    """Push low-altitude XY smoothly outward along local obstacle normal (full E(3)/SO(2) equivariance).

    Returns (clamped_xy, was_clamped).
    """
    obs_pts = tracker.obstacle_points
    out = np.asarray(xy, float).copy()
    if len(obs_pts) == 0:
        return out, False
    # Only consider tall obstacle points that reach near or above current altitude z
    blocking = obs_pts[obs_pts[:, 2] >= z - 0.035]
    if len(blocking) == 0:
        return out, False
    diffs = out[None, :] - blocking[:, :2]
    dists = np.linalg.norm(diffs, axis=1)
    idx_min = int(np.argmin(dists))
    d_min = float(dists[idx_min])
    if d_min >= margin_m:
        return out, False
    # Push strictly along the local outward normal from the nearest obstacle surface point(s)
    near_m = dists < margin_m + 0.015
    normal = np.mean(diffs[near_m], axis=0)
    n_norm = float(np.linalg.norm(normal))
    if n_norm < 1e-5:
        # Degenerate (point lies directly inside wall): push toward workspace centroid
        ws_c, _ = tracker._workspace_center_and_radius()
        normal = ws_c - out
        n_norm = float(np.linalg.norm(normal))
    if n_norm > 1e-5:
        out = blocking[idx_min, :2] + (normal / n_norm) * margin_m
    return out, True


def _segment_clearance_z(
    p0_xy: np.ndarray,
    p1_xy: np.ndarray,
    base_z: float,
    tracker: TopBossClosedTracker,
    margin_m: float = 0.055,
) -> float:
    """Return required transit Z to clear any tall obstacle intersecting the XY segment p0 -> p1."""
    obs_pts = tracker.obstacle_points
    if len(obs_pts) == 0:
        return base_z
    v = p1_xy - p0_xy
    L2 = float(np.dot(v, v))
    if L2 < 1e-6:
        return base_z
    t = np.clip(((obs_pts[:, :2] - p0_xy[None, :]) @ v) / L2, 0.0, 1.0)
    closest = p0_xy[None, :] + t[:, None] * v[None, :]
    dists = np.linalg.norm(obs_pts[:, :2] - closest, axis=1)
    hit = dists < margin_m
    if not hit.any():
        return base_z
    max_obs_z = float(np.max(obs_pts[hit, 2]))
    return max(base_z, max_obs_z + 0.045)


def _safe_move(
    ctx: Any,
    xyz: np.ndarray,
    rpy: np.ndarray,
    *,
    min_z: float,
    gripper: int = 1,
    tolerance_m: float = 0.010,
    max_step_m: float = 0.025,
    max_ticks: int = 110,
) -> bool:
    """Move with support-relative min_z guard, IK height-backoff recovery, and bounded tick protection."""
    target = np.asarray(xyz, float).copy()
    for z_drop in (0.0, 0.04, 0.08):
        cand = target.copy()
        cand[2] = max(float(min_z), float(cand[2]) - z_drop)
        try:
            ctx.move(cand, rpy, gripper=gripper, tolerance_m=tolerance_m, max_step_m=max_step_m, max_ticks=max_ticks)
            return True
        except ActionRejected:
            continue
        except NeedObservation:
            return float(np.linalg.norm(ctx.current.tcp[:3] - cand)) <= max(0.018, tolerance_m * 2.5)
    return False


def _return_to_vantage(ctx: Any, initial_tcp: np.ndarray, tracker: TopBossClosedTracker, gripper: int = 1) -> None:
    """Return to guaranteed-reachable initial high vantage pose to restore full bird's-eye view."""
    cur = np.asarray(ctx.current.tcp[:3], float)
    clear_z = max(float(cur[2]), tracker.sup_z + tracker.cover_top_h + max(0.11, 1.5 * tracker.cover_top_h))
    rpy = top_down(0.0)
    if cur[2] < clear_z - 0.015:
        _safe_move(ctx, np.array([cur[0], cur[1], clear_z]), rpy, min_z=clear_z - 0.02, gripper=gripper, max_ticks=50)
    try:
        inspect_workspace(ctx, settle_ticks=1, step_m=0.028, max_ticks=90)
    except (NeedObservation, ActionRejected):
        _safe_move(
            ctx,
            initial_tcp[:3],
            rpy,
            min_z=clear_z,
            gripper=gripper,
            max_ticks=90,
        )
    if gripper > 0:
        ctx.hold(1, 1)


def _active_viewpoint_shift(
    ctx: Any,
    target_xy: np.ndarray,
    initial_tcp: np.ndarray,
    tracker: TopBossClosedTracker,
    shift_idx: int,
) -> None:
    """Actively shift high-vantage viewpoint relative to target ray (strictly SO(2)-equivariant)."""
    clear_z = tracker.sup_z + tracker.cover_top_h + max(0.15, 2.0 * tracker.cover_top_h)
    vantage_z = float(min(initial_tcp[2] - 0.06, max(clear_z + 0.10, tracker.sup_z + 0.34)))
    ray = np.asarray(target_xy, float) - np.asarray(initial_tcp[:2], float)
    ray_norm = float(np.linalg.norm(ray))
    if ray_norm > 0.02:
        fwd = ray / ray_norm
    else:
        ws_c, _ = tracker._workspace_center_and_radius()
        d_ws = ws_c - np.asarray(initial_tcp[:2], float)
        dn = float(np.linalg.norm(d_ws))
        fwd = d_ws / dn if dn > 1e-3 else np.array([1.0, 0.0], float)
    perp = np.array([-fwd[1], fwd[0]], float)
    offsets = [
        0.55 * ray,
        0.14 * perp,
        -0.14 * perp,
        -0.08 * fwd,
    ]
    off = offsets[shift_idx % len(offsets)]
    cand_xy = initial_tcp[:2] + off
    _safe_move(
        ctx,
        np.array([cand_xy[0], cand_xy[1], vantage_z]),
        top_down(0.0),
        min_z=clear_z,
        gripper=1,
        tolerance_m=0.014,
        max_step_m=0.028,
        max_ticks=50,
    )
    ctx.hold(3, 1)


def _transit_above_target(
    ctx: Any,
    target_xy: np.ndarray,
    tracker: TopBossClosedTracker,
    initial_z: float,
    yaw: float = 0.0,
    gripper: int = 1,
) -> None:
    """Safely transit at support-relative, kinematically reachable clearance above covers & obstacles."""
    cur = np.asarray(ctx.current.tcp[:3], float)
    cover_clear_z = tracker.sup_z + tracker.cover_top_h + max(0.14, 2.0 * tracker.cover_top_h)
    base_transit_z = float(min(initial_z - 0.08, max(cover_clear_z, tracker.sup_z + 0.25)))
    des_xy, _ = _clamp_away_from_obstacles(target_xy, base_transit_z, tracker)
    transit_z = float(min(initial_z - 0.04, _segment_clearance_z(cur[:2], des_xy, base_transit_z, tracker)))
    rpy = top_down(yaw)
    if cur[2] < transit_z - 0.02:
        _safe_move(ctx, np.array([cur[0], cur[1], transit_z]), rpy, min_z=cover_clear_z, gripper=gripper, max_ticks=50)
    _safe_move(ctx, np.array([des_xy[0], des_xy[1], transit_z]), rpy, min_z=cover_clear_z, gripper=gripper, max_ticks=70)


def press_required_buttons(
    ctx: Any,
    buttons: list[ButtonTarget],
    required_count: int,
    tracker: TopBossClosedTracker,
    initial_tcp: np.ndarray,
) -> int:
    """Press required buttons once each well before step 179, clearing any tall obstacles between them."""
    if required_count <= 0 or not buttons:
        return 0

    cur_xy = np.asarray(ctx.current.tcp[:2], float)
    ordered = sorted(buttons, key=lambda b: float(np.linalg.norm(b.anchor_xyz[:2] - cur_xy)))
    to_press = ordered[: min(required_count, len(ordered))]

    pressed = 0
    # Support-relative clearance above covers between Button 1 and Button 2
    inter_btn_clear_z = tracker.sup_z + max(tracker.cover_top_h + 0.09, 0.16)

    for idx, btn in enumerate(to_press):
        if ctx.current.ref.step >= PRESS_DEADLINE_STEP - 6:
            break

        if idx > 0:
            cur = np.asarray(ctx.current.tcp[:3], float)
            # When step budget permits (>= 90 steps before deadline), glance higher over any baffle between buttons
            # to break long continuous low-altitude occlusion windows in half!
            steps_to_dl = PRESS_DEADLINE_STEP - ctx.current.ref.step
            glance_z = (
                min(float(initial_tcp[2]) - 0.14, tracker.sup_z + max(tracker.cover_top_h + 0.23, 0.30))
                if steps_to_dl >= 100
                else inter_btn_clear_z
            )
            z_tr = float(
                min(
                    float(initial_tcp[2]) - 0.04,
                    _segment_clearance_z(cur[:2], btn.anchor_xyz[:2], max(float(cur[2]), glance_z), tracker),
                )
            )
            if cur[2] < z_tr - 0.02:
                _safe_move(
                    ctx,
                    np.array([cur[0], cur[1], z_tr]),
                    top_down(0.0),
                    min_z=inter_btn_clear_z,
                    gripper=-1,
                    tolerance_m=0.014,
                    max_step_m=0.032,
                    max_ticks=40,
                )
            _safe_move(
                ctx,
                np.array([float(btn.anchor_xyz[0]), float(btn.anchor_xyz[1]), z_tr]),
                top_down(0.0),
                min_z=inter_btn_clear_z,
                gripper=-1,
                tolerance_m=0.012,
                max_step_m=0.032,
                max_ticks=45,
            )

        target_dict = {
            "id": btn.button_id,
            "xyz": btn.anchor_xyz.copy(),
            "top_z": float(btn.anchor_xyz[2]),
            "bottom_z": float(tracker.sup_z),
            "size": btn.size.copy(),
            "detection": btn.detection,
        }

        success_btn = False
        for attempt in range(2):
            bid = btn.button_id if attempt == 0 else f"{btn.button_id}_retry"
            if ctx.current.ref.step >= PRESS_DEADLINE_STEP - 5:
                break
            try:
                res = press_contact(
                    ctx,
                    target_dict,
                    deadline_step=PRESS_DEADLINE_STEP,
                    hover_m=0.032,
                    overtravel_m=0.013 if attempt == 0 else 0.017,
                    retreat_m=0.14,
                    step_m=0.035,
                    close_ticks=2 if idx == 0 and attempt == 0 else 1,
                    max_ticks=130,
                    descent_step_m=0.004,
                    contact_hold_ticks=1,
                    approach_path="direct",
                    role="once",
                    button_id=bid,
                )
                # Trust press_contact verification directly (never double-press a verified shallower-stroke button!)
                if res.verified:
                    success_btn = True
                    break
            except (NeedObservation, ActionRejected):
                if float(ctx.current.tcp[2]) <= float(btn.anchor_xyz[2]) - 0.004:
                    success_btn = True
                break

        if success_btn:
            pressed += 1

    # Return cleanly to initial high vantage with open jaws to restore full bird's-eye tracking
    _return_to_vantage(ctx, initial_tcp, tracker, gripper=1)
    ctx.hold(2, 1)
    return pressed


def _wait_for_target_ready(
    ctx: Any,
    tracker: TopBossClosedTracker,
    target_idx: int,
    remaining_targets: int,
    *,
    allow_settle_wait: bool = True,
) -> bool:
    """Wait (bounded) at high vantage for settled cover drop, target visibility, and optional settling."""
    if not tracker.covers_dropped:
        for _ in range(60):
            if tracker.covers_dropped:
                break
            ctx.hold(1, 1)

    for _ in range(30):
        st = tracker.query(target_idx)
        if st.actionable:
            break
        ctx.hold(1, 1)

    if not allow_settle_wait:
        return tracker.query(target_idx).is_stationary

    steps_left = int(ctx.current.steps_left) if ctx.current.steps_left > 0 else 450
    reserve_per_target = 145
    avail_wait = max(0, min(145, steps_left - reserve_per_target * remaining_targets))
    if avail_wait <= 5:
        return tracker.query(target_idx).is_stationary

    still_streak = 0
    moving_ticks = 0
    for _ in range(avail_wait):
        st = tracker.query(target_idx)
        if st.actionable and st.speed_m_s < 0.016:
            still_streak += 1
            if still_streak >= 4:
                return True
        else:
            still_streak = 0
            moving_ticks += 1
            if moving_ticks >= 120:
                return False
        ctx.hold(1, 1)
    return tracker.query(target_idx).is_stationary


def lift_target_cover(
    ctx: Any,
    tracker: TopBossClosedTracker,
    target_idx: int,
    *,
    is_final: bool,
    initial_tcp: np.ndarray,
    remaining_targets: int,
    allow_settle_wait: bool = True,
    completed_indices: set[int] | None = None,
) -> tuple[bool, bool, int]:
    """Track, yaw-align, grasp the stepped top boss, lift, and (if earlier target) gently replace.

    Returns (success, settled_stationary, lifted_track_idx).
    """
    initial_z = float(initial_tcp[2])
    contact_depth = tracker.recommended_contact_depth_m()
    hover_m = max(0.085, tracker.cover_top_h * 1.20)
    lift_m = max(0.145, tracker.cover_top_h * 2.05)
    min_contact_z = tracker.sup_z + 0.010

    settled = _wait_for_target_ready(
        ctx,
        tracker,
        target_idx,
        remaining_targets,
        allow_settle_wait=allow_settle_wait,
    )

    active_idx = target_idx

    for attempt in range(3):
        st = tracker.query(active_idx)
        if not st.actionable:
            # Active viewpoint recovery: wait briefly then shift viewpoint laterally to look around static baffles
            for shift_i in range(3):
                for _ in range(12):
                    ctx.hold(1, 1)
                    st = tracker.query(active_idx)
                    if st.actionable:
                        break
                if st.actionable:
                    break
                _active_viewpoint_shift(ctx, st.xyz[:2], initial_tcp, tracker, shift_i)
                st = tracker.query(active_idx)
                if st.actionable:
                    break

            # Last-resort MAP fallback (eliminates zero-EV silent abstention while preserving live RGB-D grounding!)
            if not st.actionable:
                fallback = tracker.map_visible_candidate(active_idx, exclude_indices=completed_indices)
                if fallback is not None:
                    active_idx = fallback
                    st = tracker.query(active_idx)
                else:
                    _return_to_vantage(ctx, initial_tcp, tracker, gripper=1)
                    continue

        boss_xyz, target_yaw, _, _ = estimate_boss_pose_and_yaw(
            ctx.current,
            st.xyz[:2],
            tracker.sup_z,
            tracker.cover_top_h,
            tracker.boss_w,
            float(ctx.current.tcp[5]),
            tracker.robot_base_xy,
        )

        _transit_above_target(ctx, st.xyz[:2], tracker, initial_z, yaw=target_yaw, gripper=1)

        # Closed-loop hover tracking + decoupled XY/Z visual servo descent (zero hard speed cap!)
        stage = "hover"
        aligned_ticks = 0
        missed_ticks = 0
        grasp_xy = boss_xyz[:2].copy()
        grasp_top_z = float(boss_xyz[2])
        grasp_yaw = float(target_yaw)
        max_servo_ticks = 145

        for _ in range(max_servo_ticks):
            st = tracker.query(active_idx)
            probe_xy = st.xyz[:2] if st.actionable else grasp_xy
            b_xyz, b_yaw, _, n_pts = estimate_boss_pose_and_yaw(
                ctx.current,
                probe_xy,
                tracker.sup_z,
                tracker.cover_top_h,
                tracker.boss_w,
                grasp_yaw,
                tracker.robot_base_xy,
            )

            live_seen = st.actionable or (n_pts >= 40 and float(np.linalg.norm(b_xyz[:2] - grasp_xy)) < 0.028)
            if not live_seen:
                missed_ticks += 1
                if missed_ticks > 12:
                    break
                ctx.hold(1, 1)
                continue
            missed_ticks = 0

            if n_pts >= 20:
                grasp_xy = b_xyz[:2]
                grasp_top_z = float(b_xyz[2])
                if float(ctx.current.tcp[2]) > grasp_top_z + 0.032:
                    dy = float(np.arctan2(np.sin(b_yaw - grasp_yaw), np.cos(b_yaw - grasp_yaw)))
                    grasp_yaw = float(grasp_yaw + 0.65 * dy)
            else:
                grasp_xy = st.xyz[:2].copy()
                grasp_top_z = float(st.xyz[2])

            lead_s = 0.10 if stage == "hover" else 0.06
            vel_xy = st.velocity_xy if (st.actionable and st.speed_m_s > 0.015) else np.zeros(2, dtype=float)
            aim_xy = grasp_xy + vel_xy * lead_s
            cur_tcp = np.asarray(ctx.current.tcp[:3], float)

            if stage == "hover":
                des_z = grasp_top_z + hover_m
                des_xy, _ = _clamp_away_from_obstacles(aim_xy, des_z, tracker)
                desired = np.array([des_xy[0], des_xy[1], des_z], float)
                xy_err = float(np.linalg.norm(cur_tcp[:2] - des_xy))
                max_xy_step, max_z_step = 0.025, 0.022
                # Transition to descend purely on tracking convergence (no hard target speed cap!)
                if xy_err <= 0.010 and abs(cur_tcp[2] - des_z) <= 0.016:
                    aligned_ticks += 1
                    if aligned_ticks >= 2:
                        stage = "descend"
                else:
                    aligned_ticks = 0
            else:
                des_z = max(min_contact_z, grasp_top_z - contact_depth)
                des_xy, _ = _clamp_away_from_obstacles(aim_xy, des_z, tracker)
                desired = np.array([des_xy[0], des_xy[1], des_z], float)
                xy_err = float(np.linalg.norm(cur_tcp[:2] - des_xy))
                if xy_err > 0.026 and cur_tcp[2] > grasp_top_z + 0.015:
                    stage = "hover"
                    aligned_ticks = 0
                    continue
                max_xy_step = 0.024
                max_z_step = 0.014 if cur_tcp[2] > grasp_top_z + 0.02 else 0.008
                if xy_err <= 0.008 and abs(cur_tcp[2] - des_z) <= 0.005:
                    break

            d_xy = desired[:2] - cur_tcp[:2]
            n_xy = float(np.linalg.norm(d_xy))
            step_xy = d_xy * min(1.0, max_xy_step / max(n_xy, 1e-9))
            d_z = float(desired[2] - cur_tcp[2])
            step_z = float(np.clip(d_z, -max_z_step, max_z_step))
            step_vec = np.array([step_xy[0], step_xy[1], step_z], float)
            n_tot = float(np.linalg.norm(step_vec))
            if n_tot > 0.026:
                step_vec *= 0.026 / n_tot
            cmd_pos = cur_tcp + step_vec
            try:
                ctx.act(np.r_[cmd_pos, top_down(grasp_yaw), 1.0])
            except ActionRejected:
                break

        cur_tcp = np.asarray(ctx.current.tcp[:3], float)
        if abs(cur_tcp[2] - max(min_contact_z, grasp_top_z - contact_depth)) > 0.018:
            _return_to_vantage(ctx, initial_tcp, tracker, gripper=1)
            continue

        # Close jaws onto square/rectangular top boss while actively tracking XY if cover is still moving!
        close_z = float(cur_tcp[2])
        for _ in range(10):
            st_c = tracker.query(active_idx)
            cur_c = np.asarray(ctx.current.tcp[:3], float)
            if st_c.actionable and st_c.speed_m_s > 0.015:
                track_xy = st_c.xyz[:2] + st_c.velocity_xy * 0.04
                track_xy, _ = _clamp_away_from_obstacles(track_xy, close_z, tracker)
                d_xy = track_xy - cur_c[:2]
                n_xy = float(np.linalg.norm(d_xy))
                step_xy = d_xy * min(1.0, 0.018 / max(n_xy, 1e-9))
                cmd = np.array([cur_c[0] + step_xy[0], cur_c[1] + step_xy[1], close_z], float)
                try:
                    ctx.act(np.r_[cmd, top_down(grasp_yaw), -1.0])
                    continue
                except ActionRejected:
                    pass
            ctx.hold(1, -1)

        pickup_tcp = np.asarray(ctx.current.tcp[:3], float).copy()
        tracker.set_held(active_idx, ctx.current)
        lift_target = np.array([pickup_tcp[0], pickup_tcp[1], pickup_tcp[2] + lift_m], float)
        _safe_move(
            ctx,
            lift_target,
            top_down(grasp_yaw),
            min_z=pickup_tcp[2] + 0.05,
            gripper=-1,
            tolerance_m=0.008,
            max_step_m=0.016,
            max_ticks=80,
        )
        ctx.hold(3, -1)

        mean_finger = float(np.mean(ctx.current.fingers_m)) if len(ctx.current.fingers_m) else 0.0
        cfg = ctx.judgment.config
        lifted_dz = float(ctx.current.tcp[2] - pickup_tcp[2])
        grasp_ok = bool(cfg.finger_closed_m < mean_finger < cfg.finger_open_m and lifted_dz >= cfg.lift_m)

        if not grasp_ok:
            tracker.set_held(None, ctx.current)
            ctx.hold(4, 1)
            _return_to_vantage(ctx, initial_tcp, tracker, gripper=1)
            continue

        if is_final:
            if ctx.current.terminal is None:
                top_extra = min(initial_z - 0.10, pickup_tcp[2] + lift_m + 0.04)
                _safe_move(
                    ctx,
                    np.array([pickup_tcp[0], pickup_tcp[1], top_extra]),
                    top_down(grasp_yaw),
                    min_z=pickup_tcp[2] + lift_m,
                    gripper=-1,
                    tolerance_m=0.008,
                    max_step_m=0.016,
                    max_ticks=50,
                )
                ctx.hold(5, -1)
            return True, settled, active_idx

        # Earlier target (k < K): gently replace straight down over pickup XY using support-relative min_z!
        replace_z = max(min_contact_z, float(pickup_tcp[2]) + 0.003)
        _safe_move(
            ctx,
            np.array([pickup_tcp[0], pickup_tcp[1], replace_z + 0.038]),
            top_down(grasp_yaw),
            min_z=replace_z + 0.018,
            gripper=-1,
            tolerance_m=0.008,
            max_step_m=0.020,
            max_ticks=60,
        )
        _safe_move(
            ctx,
            np.array([pickup_tcp[0], pickup_tcp[1], replace_z]),
            top_down(grasp_yaw),
            min_z=min_contact_z,
            gripper=-1,
            tolerance_m=0.005,
            max_step_m=0.010,
            max_ticks=50,
        )
        ctx.hold(7, 1)
        tracker.set_held(None, ctx.current)

        retreat_clear_z = max(grasp_top_z + hover_m, float(ctx.current.tcp[2]) + 0.10)
        _safe_move(
            ctx,
            np.array([pickup_tcp[0], pickup_tcp[1], retreat_clear_z]),
            top_down(grasp_yaw),
            min_z=grasp_top_z + 0.05,
            gripper=1,
            tolerance_m=0.009,
            max_step_m=0.020,
            max_ticks=50,
        )
        _return_to_vantage(ctx, initial_tcp, tracker, gripper=1)
        ctx.hold(2, 1)
        return True, settled, active_idx

    return False, settled, active_idx
