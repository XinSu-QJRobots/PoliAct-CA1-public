"""Closed-loop manipulation, quiet-window target selection, and collision-safe return."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

from poliact.contracts import ActionRejected, EpisodeEnded, NeedObservation, Observation
from poliact.control import grasp, inspect_workspace, place, press_contact, release_recovery, servo_intercept
from poliact.perception import top_down, top_rectangle_yaw

from .scene import (
    InitialScene,
    backproject_grid,
    extract_live_block_centroids,
    max_centroid_displacement_m,
    measure_tabletop_motion_m,
    oriented_xy_extents,
)
from .spec import PolicyConfig


class TrackerQueryCache:
    """Per-episode frame-indexed cache preventing redundant tracker solves on the same observation."""

    def __init__(self) -> None:
        self._last_key: tuple[str, int] | None = None
        self._last_entities: list[Any] = []

    def query_seeded_blocks(self, ctx: Any, scene: InitialScene) -> list[Any]:
        ref = ctx.current.ref
        key = (str(ref.phase), int(ref.index))
        if self._last_key == key:
            return self._last_entities
        qres = ctx.trackers.query("blocks").data["result"]
        ents = [e for e in qres.entities if _is_tabletop_block_entity(e, scene)]
        self._last_key = key
        self._last_entities = ents
        return ents


def _steps_remaining(ctx: Any) -> int | None:
    obs = ctx.current
    if obs is None or not obs.max_steps:
        return None
    return int(obs.steps_left)


def _is_seeded_block_label(label: str | None) -> bool:
    return bool(label) and (label.startswith("target_") or label.startswith("distractor_"))


def lift_to_transit_clearance(ctx: Any, scene: InitialScene, cfg: PolicyConfig) -> None:
    """Quickly lift an empty open hand to compact collision-free transit altitude."""
    if ctx.held is not None:
        release_recovery(ctx)
    cur = np.asarray(ctx.current.tcp, dtype=np.float64)
    target_z = max(float(cur[2]), scene.support.z0 + scene.median_block_height_m + cfg.transit_clearance_m)
    if float(cur[2]) < target_z - 0.012:
        try:
            ctx.move([cur[0], cur[1], target_z], gripper=1, max_ticks=40, max_step_m=0.035)
        except (NeedObservation, ActionRejected):
            pass


def return_to_vantage(
    ctx: Any,
    home_tcp: np.ndarray,
    scene: InitialScene,
    cfg: PolicyConfig,
    *,
    step_reserve: int | None = None,
) -> None:
    """Safely return an empty open hand to high clear vantage to resolve arm occlusion."""
    if ctx.held is not None:
        release_recovery(ctx)
    try:
        res = inspect_workspace(
            ctx,
            settle_ticks=1,
            max_ticks=95,
            step_m=0.035,
            step_reserve=step_reserve,
        )
        if res.verified:
            return
    except (NeedObservation, ActionRejected):
        pass

    cur = np.asarray(ctx.current.tcp, dtype=np.float64)
    high_z = max(float(cur[2]), float(home_tcp[2]), scene.support.z0 + cfg.vantage_min_height_m)
    try:
        ctx.move([cur[0], cur[1], high_z], gripper=1, max_ticks=55, max_step_m=0.035)
        ctx.move([home_tcp[0], home_tcp[1], high_z], home_tcp[3:], gripper=1, max_ticks=70, max_step_m=0.035)
    except (NeedObservation, ActionRejected):
        pass


def press_button(ctx: Any, button_target: dict[str, Any], scene: InitialScene, *, role: str) -> bool:
    """Execute one bounded high-clearance vertical button press with latch separation by role."""
    if ctx.held is not None:
        release_recovery(ctx)

    bxy = np.asarray(button_target["xyz"][:2], dtype=np.float64)
    top_z = float(button_target["top_z"])
    stage_z = max(top_z + 0.15, scene.support.z0 + 0.19)
    cur = np.asarray(ctx.current.tcp, dtype=np.float64)
    try:
        if float(cur[2]) < stage_z - 0.015:
            ctx.move([cur[0], cur[1], stage_z], top_down(float(cur[5])), gripper=-1, max_ticks=40, max_step_m=0.035)
        ctx.move([bxy[0], bxy[1], stage_z], top_down(0.0), gripper=-1, max_ticks=65, max_step_m=0.035)
    except EpisodeEnded:
        raise
    except (NeedObservation, ActionRejected):
        pass

    cur_role = role
    for attempt in range(2):
        try:
            res = press_contact(
                ctx,
                button_target,
                hover_m=0.030,
                overtravel_m=0.013,
                retreat_m=0.075,
                step_m=0.030,
                close_ticks=2,
                max_ticks=100,
                descent_step_m=0.004,
                contact_hold_ticks=1,
                approach_path="current_height_clearance",
                role=cur_role,
                button_id=str(button_target.get("id", "task_button")),
            )
            if res.verified:
                return True
        except EpisodeEnded:
            raise
        except (NeedObservation, ActionRejected) as exc:
            msg = str(exc).lower()
            if "already attempted" in msg:
                return True
            if attempt == 0 and float(ctx.current.tcp[2]) > top_z + 0.035:
                cur_now = np.asarray(ctx.current.tcp, dtype=np.float64)
                try:
                    ctx.move(
                        [cur_now[0], cur_now[1], max(float(cur_now[2]), scene.support.z0 + 0.24)],
                        gripper=-1,
                        max_ticks=40,
                        max_step_m=0.035,
                    )
                except (NeedObservation, ActionRejected):
                    pass
                cur_role = f"{role}_retry"
                continue
            return False
    return False


def _is_tabletop_block_entity(entity: Any, scene: InitialScene) -> bool:
    """Check whether a seeded tracked entity lies on the tabletop at block height."""
    if not _is_seeded_block_label(getattr(entity, "label", None)):
        return False
    if entity.xyz is None:
        return False
    xyz = np.asarray(entity.xyz, dtype=np.float64)
    if not np.isfinite(xyz).all():
        return False
    h = scene.support.height_point(xyz)
    if h < 0.004 or h > max(0.11, 2.4 * scene.median_block_height_m):
        return False
    if not bool(scene.support.in_workspace_mask(xyz.reshape(1, 1, 3), margin_m=0.06)[0, 0]):
        return False
    return True


def _is_entity_stationary(
    ctx: Any,
    entity: Any,
    scene: InitialScene,
    stationary_speed_m_s: float,
    lookback_frames: int = 5,
) -> bool:
    """Verify cadence- and scale-relative stationarity using cached history (0ms re-solve cost)."""
    if entity.visibility != "observed" or not entity.actionable or entity.xyz is None:
        return False
    if entity.is_stationary is False:
        return False

    cur_idx = int(ctx.current.ref.index)
    dt = max(float(ctx.current.control_dt), 0.01)
    s_block = max(scene.median_block_size_m, 0.020)

    try:
        hout = ctx.trackers.history(
            "blocks",
            target=entity.track_id,
            since_index=max(0, cur_idx - lookback_frames),
            phase=ctx.current.ref.phase,
            stationary_speed_m_s=stationary_speed_m_s,
        )
        kh = hout.data.get("history") if isinstance(hout.data, dict) else None
    except Exception:
        kh = None

    if kh is not None:
        if kh.currently_stationary is False:
            return False
        obs_smps = [
            (float(s.time_s), np.asarray(s.xyz[:2], dtype=np.float64))
            for s in kh.samples
            if s.xyz is not None and s.visibility == "observed"
        ]
        if len(obs_smps) >= 2:
            t_span = max(dt, obs_smps[-1][0] - obs_smps[0][0])
            arr = np.asarray([p for _, p in obs_smps], dtype=np.float64)
            net_disp = float(np.linalg.norm(arr[-1] - arr[0]))
            steps = np.linalg.norm(np.diff(arr, axis=0), axis=1)
            med_step = float(np.median(steps))
            net_tol = max(0.008, 0.18 * s_block, stationary_speed_m_s * t_span)
            step_tol = max(0.005, 0.11 * s_block, 1.35 * stationary_speed_m_s * dt)
            if net_disp > net_tol or med_step > step_tol:
                return False
        if kh.peak_speed_m_s > 1.50 * stationary_speed_m_s:
            return False

    if entity.velocity_m_s is not None:
        v = float(np.linalg.norm(np.asarray(entity.velocity_m_s[:2], dtype=np.float64)))
        if v > stationary_speed_m_s:
            return False
    return True


def _wait_rgbd_quiet_window(
    ctx: Any,
    scene: InitialScene,
    max_ticks: int,
    *,
    confirm_polls: int = 2,
) -> int:
    """Wait for tabletop block rearrangement bursts to settle using fast (~3ms) RGB-D centroid tracking."""
    if max_ticks <= 0:
        return 0
    s_block = max(scene.median_block_size_m, 0.020)
    move_thr = max(0.0045, 0.10 * s_block)
    waited = 0
    quiet_polls = 0
    prev_obs = ctx.current

    while waited < max_ticks:
        step = min(2, max_ticks - waited)
        ctx.hold(step, 1)
        waited += step
        mv_m = measure_tabletop_motion_m(prev_obs, ctx.current, scene)
        prev_obs = ctx.current
        if mv_m >= move_thr:
            quiet_polls = 0
        else:
            quiet_polls += 1
            if quiet_polls >= confirm_polls:
                break
    return waited


def wait_and_select_target(
    ctx: Any,
    scene: InitialScene,
    remaining_labels: list[str],
    attempt_counts: dict[str, int],
    stationary_speed_m_s: float,
    cfg: PolicyConfig,
    *,
    home_tcp: np.ndarray,
    qcache: TrackerQueryCache,
    last_failed_label: str | None = None,
    allow_tight_neighbor: bool = False,
    allow_moving_intercept: bool = False,
    allow_any_observed_fallback: bool = False,
) -> tuple[Any | None, str, list[np.ndarray]]:
    """Wait for a quiet RGB-D window, solve tracker once, and select the safest unpicked target.

    Returns (entity, mode, other_seeded_block_xys).
    """
    if not remaining_labels:
        return None, "none", []

    rem_set = set(remaining_labels)
    s_block = max(scene.median_block_size_m, 0.020)
    conflict_r = (cfg.tight_neighbor_fallback_scale if allow_tight_neighbor else cfg.neighbor_conflict_scale) * s_block
    btn_xy = np.asarray(scene.button_target["xyz"][:2], dtype=np.float64) if scene.button_target is not None else None
    vantage_rel_z = max(float(home_tcp[2]) - 0.08, scene.support.z0 + cfg.vantage_min_height_m - 0.05)

    rem_steps = _steps_remaining(ctx)
    max_wait = cfg.max_wait_quiet_ticks
    if rem_steps is not None:
        avail = max(0, rem_steps - cfg.step_reserve_final_button)
        max_wait = min(cfg.max_wait_quiet_ticks, max(16, avail // 3)) if avail >= 48 else min(12, avail // 2)

    # Calibrated stationary-camera optical axis in XY (E(3)-equivariant back-to-front pick ordering:
    # picking targets farther from the fixed camera first avoids casting arm occlusion shadows over
    # remaining unpicked targets behind the robot arm!).
    cam_pos_xy: np.ndarray | None = None
    cam_fwd_xy: np.ndarray | None = None
    fixed_cam_name = "front" if "front" in ctx.current.cameras else next(
        (k for k in ctx.current.cameras if k != "wrist"),
        None,
    )
    if fixed_cam_name is not None:
        t_wc = np.asarray(ctx.current.cameras[fixed_cam_name].camera_to_world, dtype=np.float64)
        cam_pos_xy = t_wc[:2, 3].copy()
        fwd = t_wc[:2, 2].copy()  # OpenCV camera +Z optical axis projected onto support plane
        fnrm = float(np.linalg.norm(fwd))
        if fnrm > 1e-6:
            cam_fwd_xy = fwd / fnrm

    # Pre-wait with 3ms live RGB-D before paying a tracker solve so we query right after any active burst settles!
    waited = _wait_rgbd_quiet_window(ctx, scene, max_wait, confirm_polls=2)

    lifted_for_occlusion = False
    for solve_round in range(2):
        all_ents = qcache.query_seeded_blocks(ctx, scene)
        eligible_static: list[tuple[float, Any]] = []
        eligible_moving: list[tuple[float, Any]] = []
        observed_map_candidates: list[tuple[bool, float, Any]] = []
        any_rem_observed = False

        for e in all_ents:
            if e.label not in rem_set:
                continue
            if e.visibility != "observed" or not e.actionable or e.xyz is None:
                continue
            any_rem_observed = True
            exy = np.asarray(e.xyz[:2], dtype=np.float64)

            min_neighbor_d = 1.0
            for other in all_ents:
                if other.track_id == e.track_id or other.xyz is None:
                    continue
                d_o = float(np.linalg.norm(np.asarray(other.xyz[:2], dtype=np.float64) - exy))
                if d_o < min_neighbor_d:
                    min_neighbor_d = d_o

            min_btn_d = float(np.linalg.norm(btn_xy - exy)) if btn_xy is not None else 1.0
            clearance = min(min_neighbor_d, min_btn_d, 3.2 * s_block)
            tcp_d = float(np.linalg.norm(np.asarray(ctx.current.tcp[:2], dtype=np.float64) - exy))
            cam_depth = (
                float(np.dot(exy - cam_pos_xy, cam_fwd_xy))
                if (cam_pos_xy is not None and cam_fwd_xy is not None)
                else 0.0
            )
            tries = attempt_counts.get(e.label, 0)
            repeat_pen = 1.5 if (last_failed_label == e.label and len(remaining_labels) > 1) else 0.0
            score = -2.0 * tries - repeat_pen + 3.5 * clearance + 1.4 * cam_depth - 0.5 * tcp_d

            is_stat = _is_entity_stationary(ctx, e, scene, stationary_speed_m_s)
            observed_map_candidates.append((is_stat, score, e))
            if is_stat:
                if min_neighbor_d >= conflict_r:
                    eligible_static.append((score, e))
            elif allow_moving_intercept and min_neighbor_d >= conflict_r:
                eligible_moving.append((score, e))

        if eligible_static:
            eligible_static.sort(key=lambda item: item[0], reverse=True)
            chosen = eligible_static[0][1]
            other_xys = [
                np.asarray(o.xyz[:2], dtype=np.float64)
                for o in all_ents
                if o.track_id != chosen.track_id and o.xyz is not None
            ]
            mode = "tight_static" if allow_tight_neighbor else "static"
            return chosen, mode, other_xys

        if solve_round == 0:
            # If targets were occluded behind the arm, climb to high vantage before second query;
            # otherwise wait cleanly via 3ms RGB-D for any ongoing burst to finish!
            if not any_rem_observed and not lifted_for_occlusion and float(ctx.current.tcp[2]) < vantage_rel_z:
                return_to_vantage(ctx, home_tcp, scene, cfg)
                lifted_for_occlusion = True
                waited += _wait_rgbd_quiet_window(ctx, scene, max(6, max_wait - waited), confirm_polls=2)
                continue
            rem_wait = max(6, max_wait - waited)
            waited += _wait_rgbd_quiet_window(ctx, scene, rem_wait, confirm_polls=2)
            continue

        if allow_moving_intercept and eligible_moving:
            eligible_moving.sort(key=lambda item: item[0], reverse=True)
            chosen = eligible_moving[0][1]
            other_xys = [
                np.asarray(o.xyz[:2], dtype=np.float64)
                for o in all_ents
                if o.track_id != chosen.track_id and o.xyz is not None
            ]
            return chosen, "moving_intercept", other_xys

        # Last-resort non-abstaining MAP fallback: never abandon a legal freshly-observed target
        # after non-destructive recovery loops (prefers stationary over moving, highest clearance first).
        if allow_any_observed_fallback and observed_map_candidates:
            observed_map_candidates.sort(key=lambda item: (1 if item[0] else 0, item[1]), reverse=True)
            is_stat, _, chosen = observed_map_candidates[0]
            other_xys = [
                np.asarray(o.xyz[:2], dtype=np.float64)
                for o in all_ents
                if o.track_id != chosen.track_id and o.xyz is not None
            ]
            return chosen, ("map_static" if is_stat else "map_intercept"), other_xys

    return None, "none", []


def _select_neighbor_clear_c4_yaw(
    base_yaw: float,
    ref_yaw: float,
    target_xy: np.ndarray,
    nearest_neighbor_xy: np.ndarray | None,
) -> float:
    """Choose the C4-equivalent yaw whose jaw-opening axis avoids a tightly adjacent neighbor."""
    c4_choices = [base_yaw + k * (0.5 * math.pi) for k in range(-4, 5)]
    if nearest_neighbor_xy is None:
        return float(min(c4_choices, key=lambda a: abs(math.atan2(math.sin(a - ref_yaw), math.cos(a - ref_yaw)))))

    nvec = nearest_neighbor_xy - target_xy
    nrm = float(np.linalg.norm(nvec))
    if nrm < 1e-6:
        return float(base_yaw)
    ndir = nvec / nrm

    def _cost(yaw: float) -> float:
        finger_axis = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)
        overlap = abs(float(np.dot(ndir, finger_axis)))
        rot_cost = 0.08 * abs(math.atan2(math.sin(yaw - ref_yaw), math.cos(yaw - ref_yaw)))
        return overlap + rot_cost

    best = min(c4_choices, key=_cost)
    return float(ref_yaw + math.atan2(math.sin(best - ref_yaw), math.cos(best - ref_yaw)))


def _measure_unclipped_block(
    obs: Observation,
    scene: InitialScene,
    expected_xy: np.ndarray,
    other_block_xys: list[np.ndarray],
) -> dict[str, Any] | None:
    """Measure Voronoi-isolated, connected-component top surface and SO(2)-invariant extent & C4 yaw."""
    s_block = max(scene.median_block_size_m, 0.020)
    search_r = max(0.028, 0.78 * s_block)
    h_min = max(0.012, 0.48 * scene.median_block_height_m)
    h_max = max(0.095, 2.20 * scene.median_block_height_m)
    border_px = 5
    max_shift = max(0.015, 0.48 * s_block)

    view_order = [v for v in ("wrist", "front") if v in obs.cameras] + [
        v for v in obs.cameras if v not in ("wrist", "front")
    ]
    fallback_result: dict[str, Any] | None = None

    for vname in view_order:
        cam = obs.cameras[vname]
        H, W = cam.depth_m.shape
        pts_w, valid = backproject_grid(cam)
        heights = scene.support.height_grid(pts_w)
        dist_target = np.hypot(pts_w[..., 0] - expected_xy[0], pts_w[..., 1] - expected_xy[1])
        m = valid & (dist_target <= search_r) & (heights >= h_min) & (heights <= h_max)

        # Strict Voronoi neighbor exclusion prevents point-cloud bleed from closely packed blocks!
        for oxy in other_block_xys:
            if float(np.linalg.norm(oxy - expected_xy)) < 2.2 * s_block:
                dist_other = np.hypot(pts_w[..., 0] - oxy[0], pts_w[..., 1] - oxy[1])
                m = m & (dist_target < dist_other - 0.003)

        m = ndimage.binary_opening(m)
        if int(m.sum()) < 14:
            continue

        lbl, n_c = ndimage.label(m)
        best_cm = None
        best_cd = float("inf")
        for cid in range(1, n_c + 1):
            cm = lbl == cid
            if int(cm.sum()) < 12:
                continue
            cpts = pts_w[cm & valid]
            if len(cpts) < 10:
                continue
            cd = float(np.linalg.norm(np.median(cpts[:, :2], axis=0) - expected_xy))
            if cd < best_cd:
                best_cd = cd
                best_cm = cm
        if best_cm is None or best_cd > max_shift:
            continue

        vs, us = np.where(best_cm)
        touches_border = (
            int(vs.min()) < border_px
            or int(vs.max()) >= H - border_px
            or int(us.min()) < border_px
            or int(us.max()) >= W - border_px
        )
        pts = pts_w[best_cm & valid]
        hs = heights[best_cm & valid]
        h_cut = float(np.percentile(hs, 50))
        top_pts = pts[hs >= h_cut]
        if len(top_pts) < 10:
            top_pts = pts

        # Rotation-invariant SO(2) extent verification (allows close-up wrist apparent span up to 1.58x s_block).
        short_s, long_s = oriented_xy_extents(top_pts[:, :2])
        is_full_span = (short_s >= 0.65 * s_block) and (long_s <= 1.58 * s_block)

        center_xy = np.median(top_pts[:, :2], axis=0)
        top_z = float(np.percentile(top_pts[:, 2], 90))
        block_h = max(0.015, top_z - scene.support.z0)

        try:
            yaw = float(top_rectangle_yaw(obs, {"points_world_m": top_pts}, float(obs.tcp[5])))
        except Exception:
            yaw = float(obs.tcp[5])

        result = {
            "xy": center_xy,
            "top_z": top_z,
            "height_m": block_h,
            "size": np.array([max(long_s, 0.020), max(short_s, 0.020), block_h], dtype=np.float64),
            "yaw": yaw,
            "view": vname,
            "unclipped": (not touches_border) and is_full_span,
            "touches_border": touches_border,
            "n_pts": int(len(top_pts)),
        }
        if result["unclipped"] and float(np.linalg.norm(center_xy - expected_xy)) <= max_shift:
            return result
        if fallback_result is None and (not touches_border) and float(np.linalg.norm(center_xy - expected_xy)) <= max_shift:
            fallback_result = result

    return fallback_result


def _is_spot_clear_rgbd(
    obs: Observation,
    scene: InitialScene,
    xy: np.ndarray,
    clearance_r_m: float,
) -> bool:
    """Verify across all available calibrated RGB-D views that no tabletop block occupies xy."""
    h_min = max(0.012, 0.42 * scene.median_block_height_m)
    h_max = max(0.090, 1.90 * scene.median_block_height_m)
    for cam in obs.cameras.values():
        pts_w, valid = backproject_grid(cam)
        heights = scene.support.height_grid(pts_w)
        dist_xy = np.hypot(pts_w[..., 0] - xy[0], pts_w[..., 1] - xy[1])
        occ = valid & (dist_xy <= clearance_r_m) & (heights >= h_min) & (heights <= h_max)
        if int(occ.sum()) >= 12:
            return False
    return True


def find_safe_return_xy(
    ctx: Any,
    scene: InitialScene,
    origin_xy: np.ndarray,
    cfg: PolicyConfig,
) -> np.ndarray:
    """Return origin_xy if still free; otherwise pick nearest scale-relative free spot via fast live RGB-D."""
    s_block = max(scene.median_block_size_m, 0.020)
    block_clear = cfg.return_clearance_scale * s_block
    btn_clear = cfg.button_clearance_scale * s_block
    btn_xy = np.asarray(scene.button_target["xyz"][:2], dtype=np.float64) if scene.button_target is not None else None

    # Fast (~3ms) live multi-view RGB-D tabletop occupancy (zero redundant tracker re-solve!).
    other_ctrs = extract_live_block_centroids(ctx.current, scene)
    other_xys = [c for c in other_ctrs]

    def _in_ws(cand_xy: np.ndarray) -> bool:
        return bool(scene.support.in_workspace_mask(np.array([[[cand_xy[0], cand_xy[1], scene.support.z0]]]), margin_m=-0.03)[0, 0])

    def _min_margin(cand_xy: np.ndarray) -> float:
        dists = [float(np.linalg.norm(cand_xy - oxy)) for oxy in other_xys]
        if btn_xy is not None:
            dists.append(float(np.linalg.norm(cand_xy - btn_xy)))
        return min(dists) if dists else 1.0

    def _clear(cand_xy: np.ndarray, check_rgbd: bool) -> bool:
        if not _in_ws(cand_xy):
            return False
        if btn_xy is not None and float(np.linalg.norm(cand_xy - btn_xy)) < btn_clear:
            return False
        for oxy in other_xys:
            if float(np.linalg.norm(cand_xy - oxy)) < block_clear:
                return False
        if check_rgbd and not _is_spot_clear_rgbd(ctx.current, scene, cand_xy, 0.85 * s_block):
            return False
        return True

    if _clear(origin_xy, check_rgbd=True):
        return origin_xy.copy()

    best_any_cand = origin_xy.copy()
    best_any_margin = _min_margin(origin_xy)
    for r_mult in (1.05, 1.50, 2.00, 2.60, 3.30, 4.10):
        radius = r_mult * s_block
        best_ring_cand = None
        best_ring_margin = -1.0
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            cand = origin_xy + np.array([radius * math.cos(ang), radius * math.sin(ang)], dtype=np.float64)
            if not _in_ws(cand):
                continue
            margin = _min_margin(cand)
            if margin > best_any_margin:
                best_any_margin = margin
                best_any_cand = cand
            if not _clear(cand, check_rgbd=True):
                continue
            if margin > best_ring_margin:
                best_ring_margin = margin
                best_ring_cand = cand
        if best_ring_cand is not None:
            return best_ring_cand

    return best_any_cand


def _place_held_safely(
    ctx: Any,
    scene: InitialScene,
    grasp_xy: np.ndarray,
    grasp_size: np.ndarray,
    cfg: PolicyConfig,
) -> None:
    """Hold briefly for native pickup registration, then execute collision-safe placement."""
    if cfg.hold_top_ticks > 0:
        ctx.hold(cfg.hold_top_ticks, -1)

    return_xy = find_safe_return_xy(ctx, scene, grasp_xy, cfg)
    return_target = {
        "id": "origin_support",
        "xyz": np.array([return_xy[0], return_xy[1], scene.support.z0], dtype=np.float64),
        "top_z": scene.support.z0,
        "bottom_z": scene.support.z0,
        "size": grasp_size,
    }
    try:
        place(
            ctx,
            return_target,
            hover_m=cfg.place_hover_m,
            retreat_m=cfg.place_retreat_m,
            settle_ticks=cfg.place_settle_ticks,
            release_ticks=cfg.place_release_ticks,
            clearance_z_m=0.003,
        )
    except EpisodeEnded:
        raise
    except (NeedObservation, ActionRejected):
        if ctx.held is not None:
            release_recovery(ctx)

    if ctx.held is not None:
        release_recovery(ctx)


def intercept_and_return_target(
    ctx: Any,
    scene: InitialScene,
    target_entity: Any,
    cfg: PolicyConfig,
    *,
    qcache: TrackerQueryCache,
    allow_tight_neighbor: bool = False,
    enforce_neighbor_conflict: bool = True,
) -> tuple[str, str]:
    """Closed-loop moving-target interception fallback using poliact.control.servo_intercept."""
    if ctx.held is not None:
        release_recovery(ctx)

    s_block = max(scene.median_block_size_m, 0.020)
    conflict_r = (cfg.tight_neighbor_fallback_scale if allow_tight_neighbor else cfg.neighbor_conflict_scale) * s_block
    target_tid = str(target_entity.track_id)
    target_lbl = str(target_entity.label)
    last_xy = np.asarray(target_entity.xyz[:2], dtype=np.float64).copy()

    def _live_measure(_obs: Observation) -> Any:
        ents = qcache.query_seeded_blocks(ctx, scene)
        live = next((e for e in ents if e.track_id == target_tid or e.label == target_lbl), None)
        if live is None or live.visibility != "observed" or not live.actionable or live.xyz is None:
            raise NeedObservation("Intercept target not freshly observed")
        lxy = np.asarray(live.xyz[:2], dtype=np.float64)
        if enforce_neighbor_conflict:
            for other in ents:
                if other.track_id == live.track_id or other.xyz is None:
                    continue
                if float(np.linalg.norm(np.asarray(other.xyz[:2], dtype=np.float64) - lxy)) < conflict_r:
                    raise NeedObservation("Neighbor too close during moving intercept")
        last_xy[:] = lxy
        return live

    contact_depth = float(np.clip(cfg.grasp_contact_depth_ratio * scene.median_block_height_m, 0.012, 0.020))
    try:
        res = servo_intercept(
            ctx,
            _live_measure,
            hover_m=cfg.grasp_hover_m,
            contact_depth_m=contact_depth,
            lift_m=cfg.grasp_lift_m,
            close_ticks=cfg.grasp_close_ticks,
            max_ticks=140,
        )
    except EpisodeEnded:
        raise
    except (NeedObservation, ActionRejected) as exc:
        if ctx.held is not None:
            release_recovery(ctx)
        return "retry", f"intercept_exception:{exc}"

    if not res.verified:
        if ctx.held is not None:
            release_recovery(ctx)
        return "retry", f"intercept_unverified:{res.reason}"

    grasp_size = np.array([s_block, s_block, scene.median_block_height_m], dtype=np.float64)
    _place_held_safely(ctx, scene, last_xy, grasp_size, cfg)
    return "picked", "verified_intercept"


def _frames_between(
    ctx: Any,
    start_index: int,
    end_index: int,
    *,
    phase: str = "execution",
    stride: int = 2,
) -> list[Observation]:
    """Return buffered observations across [start_index, end_index] sampled every `stride` ticks."""
    obs_map = getattr(ctx, "observations", None)
    if not isinstance(obs_map, dict) or not obs_map:
        return [ctx.current] if ctx.current is not None else []
    frames = [
        o
        for o in obs_map.values()
        if str(o.ref.phase) == phase and start_index <= int(o.ref.index) <= end_index
    ]
    frames.sort(key=lambda o: int(o.ref.index))
    if len(frames) <= 2 or stride <= 1:
        return frames
    sampled = frames[::stride]
    if sampled[-1].ref.index != frames[-1].ref.index:
        sampled.append(frames[-1])
    return sampled


def _merge_neighbor_xys(
    seeded_xys: list[np.ndarray],
    live_xys: list[np.ndarray],
    target_xy: np.ndarray,
    s_block: float,
) -> list[np.ndarray]:
    """Preserve authoritative seeded neighbors while folding in any additional live neighbors."""
    target_excl = 0.50 * s_block
    dedup_r = 0.65 * s_block
    merged: list[np.ndarray] = [
        np.asarray(xy, dtype=np.float64).copy()
        for xy in seeded_xys
        if float(np.linalg.norm(np.asarray(xy, dtype=np.float64) - target_xy)) >= target_excl
    ]
    for lxy in live_xys:
        arr = np.asarray(lxy, dtype=np.float64)
        if float(np.linalg.norm(arr - target_xy)) < target_excl:
            continue
        if not any(float(np.linalg.norm(arr - ex)) < dedup_r for ex in merged):
            merged.append(arr.copy())
    return merged


def _verify_transit_static(
    frames: list[Observation],
    scene: InitialScene,
    center_xy: np.ndarray,
    radius_m: float,
    shift_tol_m: float,
    max_match_m: float,
    wide_cam: str | None,
    *,
    target_locate_tol_m: float,
) -> tuple[bool, bool, list[np.ndarray]]:
    """Verify uninterrupted target & neighborhood stationarity across intermediate transit frames.

    Inspects sampled intermediate frames (stride ~0.10s) rather than unordered endpoints alone,
    so in-transit swaps or permutations of visually identical blocks are caught mid-flight and
    escalated to the authoritative multi-hypothesis tracker.
    """
    if wide_cam is None or len(frames) < 2:
        return False, False, []
    if any(wide_cam not in f.cameras for f in frames):
        return False, False, []

    ref_ctrs = extract_live_block_centroids(frames[0], scene, cameras=(wide_cam,))
    if len(ref_ctrs) == 0:
        return False, False, []
    d_ref = np.linalg.norm(ref_ctrs - center_xy, axis=1)
    ref_bi = int(np.argmin(d_ref))
    if float(d_ref[ref_bi]) > target_locate_tol_m:
        return False, False, []

    ref_tgt = ref_ctrs[ref_bi].copy()
    ref_local = ref_ctrs[d_ref <= radius_m]
    if len(ref_local) == 0:
        return False, False, []

    prev_tgt = ref_tgt
    prev_local = ref_local
    final_other: list[np.ndarray] = []

    for obs_k in frames[1:]:
        cur_ctrs = extract_live_block_centroids(obs_k, scene, cameras=(wide_cam,))
        if len(cur_ctrs) == 0:
            return False, False, []
        # Target must continuously stay at ref_tgt without leaving/swapping at any intermediate tick!
        d_to_ref = np.linalg.norm(cur_ctrs - ref_tgt, axis=1)
        cur_bi = int(np.argmin(d_to_ref))
        cur_tgt = cur_ctrs[cur_bi]
        if float(d_to_ref[cur_bi]) > shift_tol_m or float(np.linalg.norm(cur_tgt - prev_tgt)) > shift_tol_m:
            return False, False, [c for c in cur_ctrs]

        d_cur = np.linalg.norm(cur_ctrs - center_xy, axis=1)
        cur_local = cur_ctrs[d_cur <= radius_m]
        if len(cur_local) != len(ref_local):
            return True, False, [cur_ctrs[i] for i in range(len(cur_ctrs)) if i != cur_bi]
        step_disp = max_centroid_displacement_m(prev_local, cur_local, max_match_m)
        net_disp = max_centroid_displacement_m(ref_local, cur_local, max_match_m)
        if step_disp > shift_tol_m or net_disp > shift_tol_m:
            return True, False, [cur_ctrs[i] for i in range(len(cur_ctrs)) if i != cur_bi]

        prev_tgt = cur_tgt
        prev_local = cur_local
        final_other = [cur_ctrs[i] for i in range(len(cur_ctrs)) if i != cur_bi]

    return True, True, final_other


def _arm_occludes_xy_in_cam(cam: Any, scene: InitialScene, xy: np.ndarray, s_block: float) -> bool:
    """Detect whether elevated robot-arm depth pixels directly occlude xy in a wide camera."""
    pts_w, valid = backproject_grid(cam)
    h = scene.support.height_grid(pts_w)
    d = np.hypot(pts_w[..., 0] - xy[0], pts_w[..., 1] - xy[1])
    h_arm_min = max(0.085, 1.80 * scene.median_block_height_m)
    arm_mask = valid & (d <= 0.70 * s_block) & (h >= h_arm_min)
    return int(arm_mask.sum()) >= 15


def _verify_hover_static(
    pre_obs: Observation,
    hov_obs: Observation,
    scene: InitialScene,
    grasp_xy: np.ndarray,
    conflict_r: float,
    *,
    hover_frames: list[Observation] | None = None,
    enforce_neighbor_conflict: bool = True,
) -> tuple[bool, str]:
    """Verify uninterrupted target stability & neighbor clearance across pre-hover -> hover.

    Compares each camera strictly against itself across all intermediate descent frames:
    - Close-range wrist camera verifies uninterrupted target presence, stationarity (<= shift_tol),
      and close neighbor clearance (< conflict_r when enforced) on every sampled intermediate tick.
    - Wide stationary camera(s) verify surrounding non-target neighbors did not encroach or shift,
      while tolerating robot-arm self-occlusion directly over the target footprint.
    - When wrist camera is unavailable, verifies wide-camera target continuity up to descent and
      distinguishes live elevated arm self-occlusion from an empty tabletop.
    """
    frames = list(hover_frames) if (hover_frames and len(hover_frames) >= 2) else [pre_obs, hov_obs]
    s_block = max(scene.median_block_size_m, 0.020)
    shift_tol = max(0.008, 0.20 * s_block)
    wrist_locate_tol = max(0.016, 0.50 * s_block)
    wide_locate_tol = max(0.022, 0.65 * s_block)
    tgt_excl_r = max(0.028, 0.80 * s_block)

    wrist_verified = False
    if all("wrist" in f.cameras for f in frames):
        pre_w = extract_live_block_centroids(frames[0], scene, cameras=("wrist",))
        pre_d = np.linalg.norm(pre_w - grasp_xy, axis=1) if len(pre_w) else np.zeros((0,), dtype=np.float64)
        if len(pre_d) > 0 and float(np.min(pre_d)) <= wrist_locate_tol:
            ref_w = pre_w[int(np.argmin(pre_d))].copy()
            prev_w = ref_w
            for obs_k in frames[1:]:
                cur_w = extract_live_block_centroids(obs_k, scene, cameras=("wrist",))
                if len(cur_w) == 0:
                    return False, "target_missing_wrist_at_hover"
                cur_d = np.linalg.norm(cur_w - grasp_xy, axis=1)
                cur_bi = int(np.argmin(cur_d))
                if float(cur_d[cur_bi]) > wrist_locate_tol:
                    return False, "target_shifted_wrist_at_hover"
                cur_tgt = cur_w[cur_bi]
                if float(np.linalg.norm(cur_tgt - ref_w)) > shift_tol or float(np.linalg.norm(cur_tgt - prev_w)) > shift_tol:
                    return False, "target_moved_wrist_at_hover"
                if enforce_neighbor_conflict:
                    for i in range(len(cur_w)):
                        if i != cur_bi and float(cur_d[i]) < conflict_r:
                            return False, "neighbor_encroached_hover"
                prev_w = cur_tgt
            wrist_verified = True

    wide_cams = [k for k in frames[0].cameras if k != "wrist" and all(k in f.cameras for f in frames)]
    wide_verified = False
    nb_shift_tol = max(0.010, 0.25 * s_block)
    for vname in wide_cams:
        pre_f = extract_live_block_centroids(frames[0], scene, cameras=(vname,))
        pre_fd = np.linalg.norm(pre_f - grasp_xy, axis=1) if len(pre_f) else np.zeros((0,), dtype=np.float64)
        has_pre_ref = len(pre_fd) > 0 and float(np.min(pre_fd)) <= wide_locate_tol
        wide_tgt_ref = pre_f[int(np.argmin(pre_fd))].copy() if has_pre_ref else grasp_xy.copy()
        prev_wide_tgt = wide_tgt_ref
        cam_ok_all_steps = has_pre_ref

        for obs_k in frames[1:]:
            cur_f = extract_live_block_centroids(obs_k, scene, cameras=(vname,))
            cur_fd = np.linalg.norm(cur_f - grasp_xy, axis=1) if len(cur_f) else np.zeros((0,), dtype=np.float64)

            if not wrist_verified and cam_ok_all_steps:
                if len(cur_fd) > 0 and float(np.min(cur_fd)) <= wide_locate_tol:
                    cur_bi = int(np.argmin(cur_fd))
                    cur_tgt = cur_f[cur_bi]
                    if (
                        float(np.linalg.norm(cur_tgt - wide_tgt_ref)) > shift_tol
                        or float(np.linalg.norm(cur_tgt - prev_wide_tgt)) > shift_tol
                    ):
                        return False, "local_motion_detected_at_hover"
                    prev_wide_tgt = cur_tgt
                elif _arm_occludes_xy_in_cam(obs_k.cameras[vname], scene, grasp_xy, s_block):
                    # Arm descended into wide-camera line-of-sight over target; continue checking neighbors.
                    pass
                else:
                    cam_ok_all_steps = False

            # Check all visible non-target neighbors in wide view for encroachment or sudden motion.
            for i in range(len(cur_f)):
                c = cur_f[i]
                if float(np.linalg.norm(c - grasp_xy)) <= tgt_excl_r:
                    continue
                if float(np.linalg.norm(c - wide_tgt_ref)) <= tgt_excl_r:
                    continue
                d_g = float(np.linalg.norm(c - grasp_xy))
                if enforce_neighbor_conflict and d_g < conflict_r:
                    return False, "neighbor_encroached_hover"
                if d_g <= 2.2 * s_block and len(pre_f):
                    min_prev = float(np.min(np.linalg.norm(pre_f - c, axis=1)))
                    if min_prev > nb_shift_tol:
                        return False, "local_motion_detected_at_hover"

        if not wrist_verified and cam_ok_all_steps:
            wide_verified = True

    if wrist_verified or wide_verified:
        return True, "ok"
    return False, "local_motion_detected_at_hover"


def pick_and_return_target(
    ctx: Any,
    scene: InitialScene,
    target_entity: Any,
    other_seeded_xys: list[np.ndarray],
    stationary_speed_m_s: float,
    cfg: PolicyConfig,
    *,
    qcache: TrackerQueryCache,
    allow_tight_neighbor: bool = False,
    enforce_neighbor_conflict: bool = True,
) -> tuple[str, str]:
    """Execute RGB-D-verified pre-hover measurement, live-gated grasp, lift, and safe return.

    Verifies uninterrupted local stationarity across intermediate transit frames (~0.10s stride),
    escalating to an authoritative multi-hypothesis tracker query on ANY in-transit motion, swap,
    or occlusion, and always preserving seeded neighbors for Voronoi isolation and C4 yaw alignment.
    """
    if ctx.held is not None:
        release_recovery(ctx)

    s_block = max(scene.median_block_size_m, 0.020)
    max_shift = max(0.015, cfg.max_hover_shift_scale * s_block)
    conflict_r = (cfg.tight_neighbor_fallback_scale if allow_tight_neighbor else cfg.neighbor_conflict_scale) * s_block
    planned_xy = np.asarray(target_entity.xyz[:2], dtype=np.float64).copy()
    est_top_z = scene.support.z0 + scene.median_block_height_m
    if target_entity.raw_detection is not None:
        est_top_z = float(target_entity.raw_detection.features.get("top_z", est_top_z))

    wide_cam = "front" if "front" in ctx.current.cameras else next(
        (k for k in ctx.current.cameras if k != "wrist"),
        None,
    )
    select_idx = int(ctx.current.ref.index)
    select_phase = str(ctx.current.ref.phase)

    # Step 1: Compact clearance transit to unclipped pre-hover vantage directly above target.
    cur_tcp = np.asarray(ctx.current.tcp, dtype=np.float64)
    prehover_z = est_top_z + cfg.prehover_measure_m
    rpy_init = top_down(float(cur_tcp[5]))

    try:
        if float(cur_tcp[2]) < prehover_z - 0.015:
            ctx.move([cur_tcp[0], cur_tcp[1], prehover_z], rpy_init, gripper=1, max_ticks=40, max_step_m=0.035)
        ctx.move([planned_xy[0], planned_xy[1], prehover_z], rpy_init, gripper=1, max_ticks=65, max_step_m=0.035)
    except EpisodeEnded:
        raise
    except (NeedObservation, ActionRejected) as exc:
        return "retry", f"prehover_transit_failed:{exc}"

    # Step 2: Intermediate-frame live RGB-D integrity check across the entire transit;
    # any in-transit motion, swap, or occlusion escalates to the authoritative MHT tracker!
    prehover_idx = int(ctx.current.ref.index)
    transit_frames = _frames_between(ctx, select_idx, prehover_idx, phase=select_phase, stride=2)
    tgt_ok, local_static, live_other_xys = _verify_transit_static(
        transit_frames,
        scene,
        planned_xy,
        radius_m=2.6 * s_block,
        shift_tol_m=max(0.008, 0.20 * s_block),
        max_match_m=max(0.030, 0.85 * s_block),
        wide_cam=wide_cam,
        target_locate_tol_m=max(0.022, 0.65 * s_block),
    )

    live_xy = planned_xy.copy()
    track_id = str(target_entity.track_id)
    # Never drop authoritative seeded neighbors (critical for tight-cluster Voronoi & C4 yaw)!
    active_other_xys = _merge_neighbor_xys(other_seeded_xys, live_other_xys, live_xy, s_block)

    if not (tgt_ok and local_static):
        # Local scene changed or occluded during transit -> run authoritative tracker query!
        all_ents = qcache.query_seeded_blocks(ctx, scene)
        live_ent = next((e for e in all_ents if e.track_id == target_entity.track_id or e.label == target_entity.label), None)
        if live_ent is None or live_ent.xyz is None:
            return "retry", "target_lost_at_prehover"
        if not _is_entity_stationary(ctx, live_ent, scene, stationary_speed_m_s, lookback_frames=4):
            return "retry", "target_moved_or_not_observed_at_prehover"
        live_xy = np.asarray(live_ent.xyz[:2], dtype=np.float64)
        if float(np.linalg.norm(live_xy - planned_xy)) > max_shift:
            return "retry", "target_shifted_during_approach"
        track_id = str(live_ent.track_id)
        active_other_xys = [
            np.asarray(o.xyz[:2], dtype=np.float64)
            for o in all_ents
            if o.track_id != live_ent.track_id and o.xyz is not None
        ]

    # Verify neighbor clearance against authoritative + live block positions.
    nearest_neighbor_xy: np.ndarray | None = None
    nearest_d = float("inf")
    for oxy in active_other_xys:
        d_o = float(np.linalg.norm(oxy - live_xy))
        if d_o < nearest_d:
            nearest_d = d_o
            nearest_neighbor_xy = oxy
        if enforce_neighbor_conflict and d_o < conflict_r:
            return "retry", "neighbor_encroached_prehover"

    # Measure Voronoi-isolated exact top surface & C4 yaw at unclipped pre-hover altitude!
    prehover_obs = ctx.current
    measured = _measure_unclipped_block(prehover_obs, scene, live_xy, active_other_xys)
    if measured is not None and not measured["touches_border"]:
        grasp_xy = measured["xy"].copy()
        top_z = float(measured["top_z"])
        block_h = float(measured["height_m"])
        grasp_size = measured["size"]
        base_yaw = float(measured["yaw"])
    else:
        grasp_xy = live_xy.copy()
        top_z = float(measured["top_z"]) if measured is not None else est_top_z
        block_h = max(0.015, top_z - scene.support.z0)
        grasp_size = np.array([s_block, s_block, block_h], dtype=np.float64)
        base_yaw = float(measured["yaw"]) if measured is not None else float(ctx.current.tcp[5])

    close_nb = nearest_neighbor_xy if nearest_d < 1.85 * s_block else None
    chosen_yaw = _select_neighbor_clear_c4_yaw(base_yaw, float(ctx.current.tcp[5]), grasp_xy, close_nb)

    # Step 3: Descend to hover with aligned yaw, then verify uninterrupted stability across descent frames!
    hover_start_idx = int(ctx.current.ref.index)
    hover_phase = str(ctx.current.ref.phase)
    hover_z = top_z + cfg.grasp_hover_m
    try:
        ctx.move([grasp_xy[0], grasp_xy[1], hover_z], top_down(chosen_yaw), gripper=1, max_ticks=40, max_step_m=0.028)
    except EpisodeEnded:
        raise
    except (NeedObservation, ActionRejected) as exc:
        return "retry", f"hover_align_failed:{exc}"

    hover_frames = _frames_between(ctx, hover_start_idx, int(ctx.current.ref.index), phase=hover_phase, stride=2)
    hover_ok, hover_reason = _verify_hover_static(
        prehover_obs,
        ctx.current,
        scene,
        grasp_xy,
        conflict_r,
        hover_frames=hover_frames,
        enforce_neighbor_conflict=enforce_neighbor_conflict,
    )
    if not hover_ok:
        return "retry", hover_reason

    # Step 4: Verified grasp & lift!
    contact_depth = float(np.clip(cfg.grasp_contact_depth_ratio * block_h, 0.010, 0.022))
    grasp_target = {
        "id": track_id,
        "xyz": np.array([grasp_xy[0], grasp_xy[1], scene.support.z0 + 0.5 * block_h], dtype=np.float64),
        "top_z": top_z,
        "bottom_z": scene.support.z0,
        "size": grasp_size,
        "detection": None,
    }

    try:
        g_res = grasp(
            ctx,
            grasp_target,
            hover_m=cfg.grasp_hover_m,
            lift_m=cfg.grasp_lift_m,
            contact_depth_m=contact_depth,
            yaw=chosen_yaw,
            close_ticks=cfg.grasp_close_ticks,
            position_reference="centroid",
            source_support_z=scene.support.z0,
            measure_fn=None,
        )
    except EpisodeEnded:
        raise
    except (NeedObservation, ActionRejected) as exc:
        if ctx.held is not None:
            release_recovery(ctx)
        return "retry", f"grasp_exception:{exc}"

    if not g_res.verified:
        if ctx.held is not None:
            release_recovery(ctx)
        return "retry", f"grasp_unverified:{g_res.reason}"

    # Step 5: Brief top hold + fast live RGB-D collision-safe return placement!
    _place_held_safely(ctx, scene, grasp_xy, grasp_size, cfg)
    return "picked", "verified"
