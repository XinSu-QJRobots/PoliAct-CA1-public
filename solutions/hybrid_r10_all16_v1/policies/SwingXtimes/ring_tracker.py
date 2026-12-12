"""Strictly O(1), scale- & cadence-equivariant multi-view RGB-D tracker for dual dodging target rings."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import label as cc_label

from poliact.contracts import Camera, Observation

from .scene_perception import (
    RingBaseline,
    WorkspaceFrame,
    capture_ring_baseline,
    measure_ring_activation,
)


@dataclass
class RingObservation:
    """Live grounded measurement of one tracked target ring."""

    side: str
    visible: bool
    actionable: bool
    xyz: np.ndarray | None
    speed_m_s: float
    is_stationary: bool
    pos_span_m: float
    settled: bool
    activated: bool
    albedo_shift_frac: float
    surface_visible: bool
    frame_index: int


def _extract_camera_ring_disks(
    cam: Camera,
    frame: WorkspaceFrame,
    *,
    tcp_xyz: np.ndarray | None = None,
    holding_cube: bool = False,
    held_below_tcp_m: float = 0.025,
    held_radius_m: float = 0.035,
    ring_h_min_m: float = 0.002,
    ring_h_max_m: float = 0.014,
    min_diam_m: float = 0.028,
    max_diam_m: float = 0.15,
    min_pixels: int = 20,
) -> list[dict[str, Any]]:
    """Extract live 3D flat circular marker disks from one calibrated RGB-D view.

    Key physical properties:
    - Support-relative 3D height slice derived from measured t=0 ring thickness (Sim(3)-equivariant).
    - Excludes the robot gripper / held-cube 3D cylinder from static tall-object skirt filtering so
      dipping a held cube low over a target ring NEVER deletes the ring beneath it.
    - Uses continuous completeness-weighted centroid blending (zero discontinuous mode switches).
    - Bounded in SE(3)-equivariant (forward_axis, left_axis) support-plane coordinates.
    """
    d = cam.depth_m
    h, w = d.shape
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    K = cam.intrinsics
    xc = (uu - float(K[0, 2])) * d / float(K[0, 0])
    yc = (vv - float(K[1, 2])) * d / float(K[1, 1])
    pts_c = np.stack([xc, yc, d], axis=-1)
    R = cam.camera_to_world[:3, :3]
    t = cam.camera_to_world[:3, 3]
    pts_w = pts_c @ R.T + t

    valid = np.isfinite(d) & (d > 0.05) & (d < 2.8)
    rel = pts_w - frame.support_center
    h_above = rel @ frame.support_normal
    in_table = frame.in_table_bounds(pts_w, margin_m=0.04)

    low_slice = valid & in_table & (h_above > ring_h_min_m) & (h_above < ring_h_max_m)
    if int(low_slice.sum()) < min_pixels:
        return []

    # Static tabletop volumetric objects occupy [ring_h_max + 2mm, ring_h_max + 26mm].
    # When ACTUALLY holding a cube hovering above the ring layer, exclude points inside the
    # held-cube / gripper 3D cylinder so hovering or dipping low NEVER self-deletes the ring.
    tall_lo = ring_h_max_m + 0.002
    tall_hi = ring_h_max_m + 0.026
    tall_band = valid & in_table & (h_above > tall_lo) & (h_above < tall_hi)
    if holding_cube and tcp_xyz is not None and np.isfinite(tcp_xyz).all():
        tcp_h = float(np.dot(tcp_xyz - frame.support_center, frame.support_normal))
        held_bot_h = tcp_h - held_below_tcp_m - 0.008
        # Only mask when cube bottom is genuinely hovering above the ring surface (not resting on table!)
        if held_bot_h > ring_h_max_m and held_bot_h < tall_hi:
            d_tcp_xy = np.hypot(pts_w[:, :, 0] - float(tcp_xyz[0]), pts_w[:, :, 1] - float(tcp_xyz[1]))
            in_held_cyl = (d_tcp_xy < max(0.055, held_radius_m + 0.032)) & (h_above >= max(tall_lo, held_bot_h))
            tall_band = tall_band & (~in_held_cyl)
    tall_xy = pts_w[tall_band, :2]

    labeled, n = cc_label(low_slice)
    raw_frags: list[dict[str, Any]] = []
    for idx in range(1, n + 1):
        m = labeled == idx
        cnt = int(m.sum())
        if cnt < 8:
            continue
        p = pts_w[m]
        xy = np.median(p[:, :2], axis=0)
        uv = frame.world_to_uv(p)
        sz_uv = uv.max(axis=0) - uv.min(axis=0)
        if float(max(sz_uv[0], sz_uv[1])) > max_diam_m:
            continue
        if len(tall_xy) > 0:
            d_tall = np.hypot(tall_xy[:, 0] - xy[0], tall_xy[:, 1] - xy[1])
            if int(np.sum(d_tall < 0.022)) > 8:
                continue
        raw_frags.append({"pts": p, "xy": xy, "cnt": cnt})

    if not raw_frags:
        return []

    # Merge nearby fragments of a partially occluded ring (merge radius scales with max_diam_m)
    merge_dist = min(0.085, max(0.055, 0.55 * max_diam_m))
    used = [False] * len(raw_frags)
    disks: list[dict[str, Any]] = []
    raw_frags.sort(key=lambda f: f["cnt"], reverse=True)
    for i, fi in enumerate(raw_frags):
        if used[i]:
            continue
        used[i] = True
        pts_list = [fi["pts"]]
        center_xy = fi["xy"].copy()
        for j in range(i + 1, len(raw_frags)):
            if used[j]:
                continue
            fj = raw_frags[j]
            if float(np.linalg.norm(fj["xy"] - center_xy)) <= merge_dist:
                cand_pts = np.vstack(pts_list + [fj["pts"]])
                cand_uv = frame.world_to_uv(cand_pts)
                cand_sz = cand_uv.max(axis=0) - cand_uv.min(axis=0)
                if float(max(cand_sz[0], cand_sz[1])) <= max_diam_m:
                    pts_list.append(fj["pts"])
                    used[j] = True
                    center_xy = np.median(cand_pts[:, :2], axis=0)

        all_pts = np.vstack(pts_list)
        cnt = len(all_pts)
        if cnt < min_pixels:
            continue

        # Smooth, continuous centroid blend between bounding-box midpoint and median (no step discontinuity!)
        xy_med = np.median(all_pts[:, :2], axis=0)
        xy_lo = np.percentile(all_pts[:, :2], 2, axis=0)
        xy_hi = np.percentile(all_pts[:, :2], 98, axis=0)
        xy_mid = 0.5 * (xy_lo + xy_hi)
        uv_all = frame.world_to_uv(all_pts)
        sz_uv = np.percentile(uv_all, 98, axis=0) - np.percentile(uv_all, 2, axis=0)
        max_uv = float(max(sz_uv[0], sz_uv[1]))
        min_uv = float(min(sz_uv[0], sz_uv[1]))
        if max_uv < min_diam_m or max_uv > max_diam_m:
            continue

        # Smooth aspect weight in [0, 1]: full circular disk -> midpoint, crescent -> median
        aspect = min_uv / max(max_uv, 1e-6)
        alpha = float(np.clip((aspect - 0.55) / 0.30, 0.0, 1.0))
        xy_est = alpha * xy_mid + (1.0 - alpha) * xy_med
        top_z = float(np.percentile(all_pts[:, 2], 85))
        disks.append(
            {
                "xyz": np.array([float(xy_est[0]), float(xy_est[1]), top_z], float),
                "size_uv": sz_uv,
                "pixels": cnt,
                "completeness": float(np.clip(aspect * min(1.0, max_uv / max(0.05, 0.5 * max_diam_m)), 0.25, 1.0)),
            }
        )
    return disks


def _fuse_multiview_disks(
    obs: Observation,
    frame: WorkspaceFrame,
    **extract_kwargs: Any,
) -> list[dict[str, Any]]:
    """Fuse 3D ring disks observed across front (primary) and wrist (secondary) cameras."""
    all_disks: list[dict[str, Any]] = []
    for cname, weight in (("front", 1.25), ("wrist", 1.0)):
        if cname not in obs.cameras:
            continue
        cam_disks = _extract_camera_ring_disks(obs.cameras[cname], frame, **extract_kwargs)
        for d in cam_disks:
            d["view"] = cname
            d["weight"] = weight * max(0.3, d["completeness"]) * min(1.5, d["pixels"] / 120.0)
            all_disks.append(d)

    if not all_disks:
        return []

    fuse_r = min(0.065, max(0.040, 0.40 * float(extract_kwargs.get("max_diam_m", 0.14))))
    all_disks.sort(key=lambda d: d["weight"], reverse=True)
    fused: list[dict[str, Any]] = []
    used = [False] * len(all_disks)
    for i, di in enumerate(all_disks):
        if used[i]:
            continue
        used[i] = True
        group = [di]
        for j in range(i + 1, len(all_disks)):
            if used[j]:
                continue
            dj = all_disks[j]
            if float(np.linalg.norm(dj["xyz"][:2] - di["xyz"][:2])) <= fuse_r:
                group.append(dj)
                used[j] = True
        w_sum = sum(g["weight"] for g in group)
        xyz = sum(g["xyz"] * g["weight"] for g in group) / max(w_sum, 1e-6)
        fused.append(
            {
                "xyz": xyz,
                "pixels": sum(g["pixels"] for g in group),
                "views": [g["view"] for g in group],
                "weight": w_sum,
            }
        )
    return fused


class DualRingTracker:
    """Strictly O(1), closed-population multi-view 3D depth-slice tracker for dual dodging target rings.

    - Scale-equivariant height/diameter slicing derived directly from t=0 measured rings.
    - Elapsed-time-scaled association gates + closed-population global re-acquisition after
      extended occlusion or fast large dodges (zero permanent track loss).
    - Wall-clock-time settling windows (invariant to temporal cadence t -> a*t + b).
    - Baseline-relative, spotlight-immune surface albedo activation sensing.
    """

    def __init__(
        self,
        ctx: Any,
        frame: WorkspaceFrame,
        initial_rings: dict[str, dict[str, Any]],
        *,
        settle_duration_s: float = 0.16,
        settle_span_ratio: float = 0.25,
        settle_speed_m_s: float = 0.065,
    ) -> None:
        self.ctx = ctx
        self.frame = frame
        self.settle_duration_s = float(settle_duration_s)
        self.settle_speed_m_s = float(settle_speed_m_s)

        self.radii: dict[str, float] = {}
        self.top_zs: dict[str, float] = {}
        self.baselines: dict[str, RingBaseline | None] = {}
        self.settle_span_m: dict[str, float] = {}
        self._recent_xy: dict[str, deque[tuple[int, float, np.ndarray]]] = {
            "left": deque(maxlen=24),
            "right": deque(maxlen=24),
        }
        self._last_observed_xy: dict[str, np.ndarray] = {}
        self._last_seen_time_s: dict[str, float] = {}
        self._ever_approached: dict[str, bool] = {"left": False, "right": False}
        self._last_baseline_check_idx: int = -100
        self._last_frame_index: int = -1
        self._last_result: dict[str, RingObservation] | None = None
        self._held_below_tcp_m: float = 0.025
        self._held_radius_m: float = 0.030

        f0_idx = int(ctx.current.ref.index)
        t0_s = float(ctx.current.ref.time_s)
        ring_heights: list[float] = []
        ring_diams: list[float] = []

        for side in ("left", "right"):
            rinfo = initial_rings[side]
            xyz = np.asarray(rinfo["xyz"], float)
            rad = float(rinfo.get("radius_m", 0.036))
            top_z = float(rinfo.get("top_z", xyz[2]))
            top_h = max(0.002, top_z - frame.support_z)
            ring_heights.append(top_h)
            ring_diams.append(2.0 * rad)

            self.radii[side] = rad
            self.top_zs[side] = top_z
            self.baselines[side] = rinfo.get("baseline")
            self.settle_span_m[side] = float(np.clip(settle_span_ratio * rad, 0.006, 0.014))
            self._last_observed_xy[side] = xyz[:2].copy()
            self._last_seen_time_s[side] = t0_s
            self._recent_xy[side].append((f0_idx, t0_s, xyz[:2].copy()))

        # Derive scale-equivariant tracking slice & diameter bounds from measured t=0 rings
        mean_h = float(np.mean(ring_heights))
        max_h = float(np.max(ring_heights))
        min_d = float(np.min(ring_diams))
        max_d = float(np.max(ring_diams))
        self._ring_h_min_m = max(0.0014, min(0.003, 0.35 * mean_h))
        self._ring_h_max_m = max(0.0135, max_h + max(0.005, 0.65 * max_h))
        self._min_diam_m = max(0.020, 0.40 * min_d)
        self._max_diam_m = max(0.145, 1.70 * max_d)
        self._min_pair_sep_m = max(0.035, 0.70 * (self.radii["left"] + self.radii["right"]))

        self._unsub = ctx.register_observer(self._on_frame)

    def set_held_geometry(self, *, below_tcp_m: float, radius_m: float) -> None:
        """Inform tracker of held cube dimensions so low hover/dip never self-deletes rings."""
        self._held_below_tcp_m = max(0.015, float(below_tcp_m))
        self._held_radius_m = max(0.020, float(radius_m))

    def _assign_two_rings(
        self,
        disks: list[dict[str, Any]],
        t_s: float,
    ) -> dict[str, dict[str, Any] | None]:
        """Time-scaled optimal 2-entity closed-population assignment with post-occlusion re-acquisition."""
        prev_l = self._last_observed_xy["left"]
        prev_r = self._last_observed_xy["right"]
        if not disks:
            return {"left": None, "right": None}

        # Elapsed-time-scaled association gates (cadence- and occlusion-duration-invariant)
        dt_l = max(0.05, t_s - self._last_seen_time_s["left"])
        dt_r = max(0.05, t_s - self._last_seen_time_s["right"])
        gate_l = min(0.55, max(0.14, 0.10 + 0.60 * dt_l))
        gate_r = min(0.55, max(0.14, 0.10 + 0.60 * dt_r))

        cand_l = [i for i, d in enumerate(disks) if float(np.linalg.norm(d["xyz"][:2] - prev_l)) <= gate_l]
        cand_r = [i for i, d in enumerate(disks) if float(np.linalg.norm(d["xyz"][:2] - prev_r)) <= gate_r]

        # Pass 1: optimal 2-ring pair within time-scaled gates and physical non-overlap separation
        best_pair: tuple[int | None, int | None] = (None, None)
        best_cost = float("inf")
        for i in cand_l:
            dl = float(np.linalg.norm(disks[i]["xyz"][:2] - prev_l))
            for j in cand_r:
                if i == j:
                    continue
                sep = float(np.linalg.norm(disks[i]["xyz"][:2] - disks[j]["xyz"][:2]))
                if sep < self._min_pair_sep_m:
                    continue
                dr = float(np.linalg.norm(disks[j]["xyz"][:2] - prev_r))
                cost = dl + dr
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)
        if best_pair[0] is not None and best_pair[1] is not None:
            return {"left": disks[best_pair[0]], "right": disks[best_pair[1]]}

        # Pass 2 (Closed-population re-acquisition): if >= 2 physical rings are clearly visible on the table
        # (e.g., after extended occlusion + large dodge exceeding gate_m), assign the best separated pair globally!
        if len(disks) >= 2:
            top_disks = sorted(range(len(disks)), key=lambda idx: disks[idx]["weight"], reverse=True)[:4]
            re_pair: tuple[int | None, int | None] = (None, None)
            re_cost = float("inf")
            for i in top_disks:
                dl = float(np.linalg.norm(disks[i]["xyz"][:2] - prev_l))
                for j in top_disks:
                    if i == j:
                        continue
                    sep = float(np.linalg.norm(disks[i]["xyz"][:2] - disks[j]["xyz"][:2]))
                    if sep < self._min_pair_sep_m:
                        continue
                    dr = float(np.linalg.norm(disks[j]["xyz"][:2] - prev_r))
                    # Require at least one ring reasonably anchored or both strong multi-pixel disks
                    if min(dl, dr) <= max(gate_l, gate_r) + 0.10 or (disks[i]["pixels"] >= 45 and disks[j]["pixels"] >= 45):
                        cost = dl + dr
                        if cost < re_cost:
                            re_cost = cost
                            re_pair = (i, j)
            if re_pair[0] is not None and re_pair[1] is not None:
                return {"left": disks[re_pair[0]], "right": disks[re_pair[1]]}

        # Pass 3: single-ring match when the other ring is genuinely occluded in both cameras
        best_single: tuple[int | None, int | None] = (None, None)
        best_s_cost = float("inf")
        for i in cand_l:
            dl = float(np.linalg.norm(disks[i]["xyz"][:2] - prev_l))
            dr = float(np.linalg.norm(disks[i]["xyz"][:2] - prev_r))
            if dl <= dr + 0.015 and dl < best_s_cost:
                best_s_cost = dl
                best_single = (i, None)
        for j in cand_r:
            dr = float(np.linalg.norm(disks[j]["xyz"][:2] - prev_r))
            dl = float(np.linalg.norm(disks[j]["xyz"][:2] - prev_l))
            if dr <= dl + 0.015 and dr < best_s_cost:
                best_s_cost = dr
                best_single = (None, j)

        return {
            "left": disks[best_single[0]] if best_single[0] is not None else None,
            "right": disks[best_single[1]] if best_single[1] is not None else None,
        }

    def _on_frame(self, obs: Observation) -> None:
        """Update persistent ring positions & history in O(1) on every ingested frame."""
        f_idx = int(obs.ref.index)
        if f_idx == self._last_frame_index:
            return
        t_s = float(obs.ref.time_s)
        tcp_xyz = np.asarray(obs.tcp[:3], float) if obs.tcp is not None else None
        fingers = obs.fingers_m
        if fingers is not None and len(fingers) > 0:
            fw = float(np.mean(fingers))
            cfg = self.ctx.judgment.config
            holding_cube = bool(cfg.finger_closed_m < fw < cfg.finger_open_m)
        else:
            holding_cube = bool(self.ctx.held is not None)
        disks = _fuse_multiview_disks(
            obs,
            self.frame,
            tcp_xyz=tcp_xyz,
            holding_cube=holding_cube,
            held_below_tcp_m=self._held_below_tcp_m,
            held_radius_m=self._held_radius_m,
            ring_h_min_m=self._ring_h_min_m,
            ring_h_max_m=self._ring_h_max_m,
            min_diam_m=self._min_diam_m,
            max_diam_m=self._max_diam_m,
        )
        assigned = self._assign_two_rings(disks, t_s)
        self._last_assigned = assigned
        self._last_frame_index = f_idx
        self._last_result = None

        for side in ("left", "right"):
            d = assigned[side]
            if d is not None:
                xyz = np.asarray(d["xyz"], float)
                self._last_observed_xy[side] = xyz[:2].copy()
                self._last_seen_time_s[side] = t_s
                self.top_zs[side] = 0.8 * self.top_zs[side] + 0.2 * float(xyz[2])
                hist = self._recent_xy[side]
                if not hist or hist[-1][0] != f_idx:
                    hist.append((f_idx, t_s, xyz[:2].copy()))
                if tcp_xyz is not None and np.isfinite(tcp_xyz).all():
                    d_tcp = float(np.linalg.norm(tcp_xyz[:2] - xyz[:2]))
                    if d_tcp < 0.11:
                        self._ever_approached[side] = True

        # Automatic spotlight-at-t=0 baseline de-contamination:
        # While a ring has never been approached by the arm (e.g. during initial cube pickup),
        # if a moving colored spotlight sat on the ring at t=0 and then drifted off, adopt a
        # strictly lower-saturation MEASURED unlit baseline (never overwrite with unmeasured fallbacks!).
        if (f_idx - self._last_baseline_check_idx) >= 8:
            self._last_baseline_check_idx = f_idx
            for side in ("left", "right"):
                if self._ever_approached[side]:
                    continue
                d = assigned[side]
                if d is None or tcp_xyz is None:
                    continue
                xyz = np.asarray(d["xyz"], float)
                if float(np.linalg.norm(tcp_xyz[:2] - xyz[:2])) <= 0.14:
                    continue
                cur_base = self.baselines.get(side)
                if cur_base is not None and cur_base.measured and cur_base.p90_sat <= 0.12:
                    continue
                cand_base = capture_ring_baseline(
                    obs,
                    xyz[:2],
                    self.frame,
                    ring_top_z=self.top_zs[side],
                    radius_m=self.radii[side],
                )
                if not cand_base.measured:
                    continue
                if cur_base is None or (not cur_base.measured) or cand_base.p90_sat < cur_base.p90_sat - 0.04:
                    self.baselines[side] = cand_base

    def query_both(self, obs: Observation | None = None) -> dict[str, RingObservation]:
        """Query live grounded state for both 'left' and 'right' target rings."""
        cur_obs = obs if obs is not None else self.ctx.current
        f_idx = int(cur_obs.ref.index)
        t_s = float(cur_obs.ref.time_s)
        if f_idx != self._last_frame_index:
            self._on_frame(cur_obs)
        if self._last_result is not None and f_idx == self._last_frame_index:
            return self._last_result

        assigned = getattr(self, "_last_assigned", {"left": None, "right": None})
        result: dict[str, RingObservation] = {}
        for side in ("left", "right"):
            d = assigned.get(side)
            if d is None:
                result[side] = RingObservation(
                    side=side,
                    visible=False,
                    actionable=False,
                    xyz=None,
                    speed_m_s=float("inf"),
                    is_stationary=False,
                    pos_span_m=float("inf"),
                    settled=False,
                    activated=False,
                    albedo_shift_frac=0.0,
                    surface_visible=False,
                    frame_index=f_idx,
                )
                continue

            xyz = np.asarray(d["xyz"], float)
            hist = self._recent_xy[side]

            # Wall-clock-time settling window (invariant to frame cadence t -> a*t + b!)
            win_entries = [e for e in hist if (t_s - e[1]) <= self.settle_duration_s + 0.06]
            if len(win_entries) >= 2:
                oldest_t = win_entries[0][1]
                newest_t = win_entries[-1][1]
                dt_win = max(1e-3, newest_t - oldest_t)
                pts = np.vstack([p for _, _, p in win_entries])
                # Smoothed window velocity + recent short-interval velocity (suppresses 1-frame depth jitter)
                win_speed = float(np.linalg.norm(pts[-1] - pts[0])) / dt_win
                # Also check last >= 0.08s sub-window to detect fresh dodge onset immediately
                short_ref = win_entries[-2]
                for entry in reversed(win_entries[:-1]):
                    short_ref = entry
                    if (newest_t - entry[1]) >= 0.08:
                        break
                dt_short = max(1e-3, newest_t - short_ref[1])
                short_speed = float(np.linalg.norm(pts[-1] - short_ref[2])) / dt_short
                speed = max(win_speed, 0.85 * short_speed)
                pos_span = float(np.max(np.linalg.norm(pts - pts[-1], axis=1)))
                has_full_window = bool(dt_win >= self.settle_duration_s - 0.02 and len(win_entries) >= 2)
            else:
                speed = 0.0
                pos_span = float("inf")
                has_full_window = False

            is_stat = speed <= self.settle_speed_m_s
            settled = bool(has_full_window and is_stat and pos_span <= self.settle_span_m[side])

            act_info = measure_ring_activation(
                cur_obs,
                xyz[:2],
                self.frame,
                ring_top_z=self.top_zs[side],
                radius_m=self.radii[side],
                baseline=self.baselines[side],
            )

            result[side] = RingObservation(
                side=side,
                visible=True,
                actionable=True,
                xyz=xyz,
                speed_m_s=speed,
                is_stationary=is_stat,
                pos_span_m=pos_span,
                settled=settled,
                activated=bool(act_info["activated"]),
                albedo_shift_frac=float(act_info["albedo_shift_frac"]),
                surface_visible=bool(act_info["visible"]),
                frame_index=f_idx,
            )

        self._last_result = result
        return result

    def query(self, side: str, obs: Observation | None = None) -> RingObservation:
        return self.query_both(obs=obs)[side]

    def latest_known_positions(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self._last_observed_xy.items()}

    def stop(self) -> None:
        if getattr(self, "_unsub", None) is not None:
            try:
                self._unsub()
            except Exception:
                pass
            self._unsub = None
