"""Temporal pattern reconstruction from hue-agnostic visual activations and scale/cadence-invariant kinematics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from poliact.contracts import NeedObservation, Observation
from .board import BoardDot, BoardGrid, rgb_pixels_to_lab, transform_xy
from .tool import stick_endpoint_world


@dataclass
class PatternPlan:
    demo_vertices_rc: list[tuple[int, int]]
    exec_vertices_rc: list[tuple[int, int]]
    exec_waypoints_xy: list[np.ndarray]
    waypoint_is_vertex: list[bool]
    waypoint_rc: list[tuple[int, int] | None]
    dh_tip_to_dot_m: float
    demo_contact_h_m: float
    demo_dwell_s: float
    demo_draw_speed_m_s: float
    visual_confirmed_count: int
    kinematic_count: int


def _dot_inactive_lab_ref(
    dot: BoardDot,
    board_inactive_lab: np.ndarray,
    *,
    is_prelit_dot: bool = False,
) -> np.ndarray:
    """Return per-pixel inactive Lab reference for a dot.

    Uses the dot's own frame-0 Lab by default (preserving static colored landmark dots),
    switching to the board-wide inactive median only when the dot is confirmed pre-lit.
    """
    if len(dot.base_lab) == 0:
        return np.empty((0, 3), dtype=float)
    if is_prelit_dot:
        return np.broadcast_to(board_inactive_lab[None, :], dot.base_lab.shape).copy()
    return dot.base_lab


def measure_dot_activation(
    obs: Observation,
    dot: BoardDot,
    board_inactive_lab: np.ndarray,
    *,
    board_l_shift: float = 0.0,
    is_prelit_dot: bool = False,
) -> tuple[float, int, int]:
    """Hue-agnostic, glare-resilient, occlusion-gated visual dot activation detector in CIE Lab."""
    cam = obs.cameras.get("front")
    if cam is None or len(dot.top_px) == 0:
        return 0.0, 0, 0
    px = dot.top_px
    cur_d = cam.depth_m[px[:, 1], px[:, 0]]
    # Tight depth occlusion gate (-18mm): keeps activated markers (~5-8mm raised) unoccluded
    # while rejecting any stick shaft or arm passing >18mm above the dot.
    unocc = np.isfinite(cur_d) & np.isfinite(dot.base_depth) & (cur_d >= dot.base_depth - 0.018)
    n_unocc = int(unocc.sum())
    if n_unocc < 4:
        return 0.0, 0, n_unocc

    rgb = cam.rgb[px[unocc, 1], px[unocc, 0]].astype(float)
    cur_lab = rgb_pixels_to_lab(rgb)
    ref_lab = _dot_inactive_lab_ref(dot, board_inactive_lab, is_prelit_dot=is_prelit_dot)[unocc]

    # Chromatic shift in CIE Lab (a, b): invariant to hue (red/green/blue/yellow/cyan) and robust to
    # exposure shifts and additive achromatic specular glare (which shifts L while preserving a, b).
    d_ab = np.linalg.norm(cur_lab[:, 1:] - ref_lab[:, 1:], axis=1)
    # Illumination-compensated luminance shift for potential achromatic (white/black) highlight cues
    d_l = np.abs((cur_lab[:, 0] - ref_lab[:, 0]) - float(board_l_shift))
    # Require strong hue/chroma jump OR extreme localized luminance contrast accompanied by slight chroma shift
    is_active = (d_ab > 20.0) | ((d_l > 42.0) & (d_ab > 6.0))
    n_act = int(is_active.sum())
    return float(n_act / n_unocc), n_act, n_unocc


def _detect_prelit_demo_dots(
    demo_frames: list[Observation],
    demo_grid: BoardGrid,
    end_pts: np.ndarray,
) -> set[tuple[int, int]]:
    """Identify dots already active at demo[0] (distinct from static colored landmarks).

    A frame-0 chromatic outlier is treated as pre-lit only if the stick starts directly on it
    (or its color fades back toward the board's inactive median later in the demonstration).
    """
    prelit: set[tuple[int, int]] = set()
    if not demo_frames:
        return prelit
    start_xy = end_pts[0, :2]
    sample_indices = np.unique(np.linspace(0, len(demo_frames) - 1, min(12, len(demo_frames))).astype(int))
    for rc, dot in demo_grid.dots.items():
        if not dot.observed or len(dot.base_lab) < 4:
            continue
        dev0 = float(np.linalg.norm(dot.lab_median[1:] - demo_grid.inactive_lab_median[1:]))
        if dev0 <= 20.0:
            continue
        # Pre-lit if stick starts right on this dot at frame 0, or if it later fades back toward board median
        if float(np.linalg.norm(start_xy - dot.fitted_xy)) < 0.35 * demo_grid.spacing_m:
            prelit.add(rc)
            continue
        for si in sample_indices[1:]:
            cam = demo_frames[int(si)].cameras.get("front")
            if cam is None:
                continue
            px = dot.top_px
            cur_d = cam.depth_m[px[:, 1], px[:, 0]]
            unocc = np.isfinite(cur_d) & np.isfinite(dot.base_depth) & (cur_d >= dot.base_depth - 0.018)
            if int(unocc.sum()) < 4:
                continue
            cur_med = np.median(rgb_pixels_to_lab(cam.rgb[px[unocc, 1], px[unocc, 0]].astype(float)), axis=0)
            if float(np.linalg.norm(cur_med[1:] - demo_grid.inactive_lab_median[1:])) < 0.5 * dev0:
                prelit.add(rc)
                break
    return prelit


def estimate_board_l_shift(obs: Observation, grid: BoardGrid) -> float:
    """Estimate frame-wide median luminance drift across unoccluded board dots."""
    cam = obs.cameras.get("front")
    if cam is None:
        return 0.0
    shifts = []
    for dot in grid.dots.values():
        if not dot.observed or len(dot.top_px) < 4:
            continue
        px = dot.top_px
        cur_d = cam.depth_m[px[:, 1], px[:, 0]]
        unocc = np.isfinite(cur_d) & np.isfinite(dot.base_depth) & (cur_d >= dot.base_depth - 0.018)
        if int(unocc.sum()) < 4:
            continue
        cur_lab = rgb_pixels_to_lab(cam.rgb[px[unocc, 1], px[unocc, 0]].astype(float))
        shifts.append(float(np.median(cur_lab[:, 0] - dot.base_lab[unocc, 0])))
    return float(np.median(shifts)) if len(shifts) >= 3 else 0.0


def _rdp_indices(pts: np.ndarray, eps: float) -> list[int]:
    if len(pts) <= 2:
        return list(range(len(pts)))
    a, b = pts[0], pts[-1]
    ab = b - a
    norm = float(np.linalg.norm(ab))
    if norm < 1e-9:
        ds = np.linalg.norm(pts - a, axis=1)
    else:
        diff = pts - a
        ds = np.abs(ab[0] * diff[:, 1] - ab[1] * diff[:, 0]) / norm
    idx = int(np.argmax(ds))
    if float(ds[idx]) > eps:
        left = _rdp_indices(pts[: idx + 1], eps)
        right = _rdp_indices(pts[idx:], eps)
        return left[:-1] + [idx + r for r in right]
    return [0, len(pts) - 1]


def _extract_visual_events(
    demo_frames: list[Observation],
    demo_grid: BoardGrid,
    end_pts: np.ndarray,
    times: np.ndarray,
    contact_mask: np.ndarray,
    t_grid_step: float,
) -> list[dict[str, Any]]:
    """Extract ordered dot activations from hue-agnostic Lab contrast with cadence-invariant occlusion lookback."""
    events: list[dict[str, Any]] = []
    active_state = {rc: False for rc in demo_grid.dots}
    spacing = demo_grid.spacing_m
    lookback_s = max(3.5 * t_grid_step, 1.0)

    prelit_dots = _detect_prelit_demo_dots(demo_frames, demo_grid, end_pts)
    for k, obs in enumerate(demo_frames):
        l_shift = estimate_board_l_shift(obs, demo_grid)
        for rc, dot in demo_grid.dots.items():
            frac, n_act, n_unocc = measure_dot_activation(
                obs,
                dot,
                demo_grid.inactive_lab_median,
                board_l_shift=l_shift,
                is_prelit_dot=(rc in prelit_dots),
            )
            if n_unocc < 4:
                continue
            if not active_state[rc] and frac >= 0.10 and n_act >= 3:
                active_state[rc] = True
                # Cadence-invariant lookback for the exact contact frame when stick visited this dot
                lo = max(0, int(np.searchsorted(times, times[k] - lookback_s)))
                window_idx = np.arange(lo, k + 1)
                c_win = window_idx[contact_mask[window_idx]]
                if len(c_win) == 0:
                    c_win = window_idx
                dists = np.linalg.norm(end_pts[c_win, :2] - dot.fitted_xy, axis=1)
                best_j = int(c_win[int(np.argmin(dists))])
                min_dist = float(np.min(dists))
                if min_dist < 0.50 * spacing:
                    events.append(
                        {
                            "rc": rc,
                            "frame": best_j,
                            "time_s": float(times[best_j]),
                            "vis_frame": k,
                            "min_dist_m": min_dist,
                            "source": "visual",
                        }
                    )
            elif active_state[rc] and frac < 0.04:
                active_state[rc] = False

    events.sort(key=lambda e: (e["frame"], e["vis_frame"]))
    return events


def _extract_kinematic_events(
    demo_grid: BoardGrid,
    end_pts: np.ndarray,
    times: np.ndarray,
    contact_mask: np.ndarray,
) -> tuple[list[dict[str, Any]], float, float, float]:
    """Extract vertex dwells and sharp turning corners using purely relative scale- and cadence-invariant thresholds."""
    c_idx = np.where(contact_mask)[0]
    if len(c_idx) < 3:
        raise NeedObservation("Demonstration contains no planar drawing phase")

    pts = end_pts[c_idx, :2]
    ts = times[c_idx]
    dts = np.maximum(np.diff(ts), 1e-4)
    step_d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    speeds = step_d / dts

    # Purely relative drawing transit speed (works identically across 0.005 m/s to 1.0 m/s cadences!)
    pos_speeds = speeds[speeds > 1e-5]
    if len(pos_speeds) >= 3:
        draw_speed = float(np.quantile(pos_speeds, 0.80))
    else:
        total_t = max(float(ts[-1] - ts[0]), 1e-3)
        draw_speed = max(float(np.sum(step_d)) / total_t, 1e-3)

    spacing = demo_grid.spacing_m
    t_grid_step = spacing / max(draw_speed, 1e-4)
    dwell_speed_thresh = 0.30 * draw_speed
    min_dwell_s = 0.14 * t_grid_step

    rc_keys = sorted(demo_grid.dots.keys())
    dot_xy = np.array([demo_grid.dots[rc].fitted_xy for rc in rc_keys], dtype=float)
    dot_r = np.array([demo_grid.dots[rc].radius_m for rc in rc_keys], dtype=float)

    events: list[dict[str, Any]] = []
    dwell_durations: list[float] = []

    # 1. Cadence-invariant dwell clusters closely centered on a dot
    low_spd = speeds < dwell_speed_thresh
    i = 0
    while i < len(low_spd):
        if low_spd[i]:
            j = i
            while j < len(low_spd) and low_spd[j]:
                j += 1
            dur = float(ts[min(j, len(ts) - 1)] - ts[i])
            mid_k = (i + j) // 2
            mid_xy = pts[mid_k]
            dists = np.linalg.norm(dot_xy - mid_xy, axis=1)
            best = int(np.argmin(dists))
            min_dist = float(dists[best])
            # Dimensionless scale-equivariant capture radius
            capture_r = max(0.24 * spacing, 1.15 * float(dot_r[best]))
            if dur >= min_dwell_s and min_dist < capture_r:
                events.append(
                    {
                        "rc": rc_keys[best],
                        "frame": int(c_idx[mid_k]),
                        "time_s": float(ts[mid_k]),
                        "dur_s": dur,
                        "min_dist_m": min_dist,
                        "source": "dwell",
                    }
                )
                dwell_durations.append(dur)
            i = j
        else:
            i += 1

    # 2. Geometric turning corners & start/end points (catches fast non-dwelling vertices, retraces, and occlusions!)
    simp = _rdp_indices(pts, eps=0.14 * spacing)
    for pos_in_simp, si in enumerate(simp):
        xy = pts[si]
        dists = np.linalg.norm(dot_xy - xy, axis=1)
        best = int(np.argmin(dists))
        min_dist = float(dists[best])
        capture_r = max(0.28 * spacing, 1.25 * float(dot_r[best]))
        if min_dist >= capture_r:
            continue
        is_endpoint = pos_in_simp == 0 or pos_in_simp == len(simp) - 1
        sharp_turn = False
        if not is_endpoint:
            v_in = pts[si] - pts[simp[pos_in_simp - 1]]
            v_out = pts[simp[pos_in_simp + 1]] - pts[si]
            n_in, n_out = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
            if n_in > 0.25 * spacing and n_out > 0.25 * spacing:
                cos_ang = float(np.clip((v_in @ v_out) / (n_in * n_out), -1.0, 1.0))
                turn_deg = float(np.degrees(np.arccos(cos_ang)))
                sharp_turn = turn_deg >= 25.0
        if is_endpoint or sharp_turn:
            events.append(
                {
                    "rc": rc_keys[best],
                    "frame": int(c_idx[si]),
                    "time_s": float(ts[si]),
                    "dur_s": 0.0,
                    "min_dist_m": min_dist,
                    "source": "corner",
                }
            )

    events.sort(key=lambda e: e["frame"])
    med_dwell = float(np.median(dwell_durations)) if dwell_durations else min(0.25, 0.25 * t_grid_step)
    return events, med_dwell, draw_speed, t_grid_step


def _same_dot_visit(
    frame_a: int,
    frame_b: int,
    dot_xy: np.ndarray,
    end_pts: np.ndarray,
    spacing: float,
) -> bool:
    """Two events on the same dot belong to the same visit iff the stick never left the dot in between."""
    f0, f1 = min(frame_a, frame_b), max(frame_a, frame_b)
    excursion = float(np.max(np.linalg.norm(end_pts[f0 : f1 + 1, :2] - dot_xy, axis=1)))
    return excursion < 0.45 * spacing


def _merge_vertex_events(
    vis_events: list[dict[str, Any]],
    kin_events: list[dict[str, Any]],
    demo_grid: BoardGrid,
    end_pts: np.ndarray,
) -> tuple[list[dict[str, Any]], int, int]:
    """Fuse visual activations and kinematic dwells/corners using spatial visit topology (cadence-invariant)."""
    spacing = demo_grid.spacing_m
    fused: list[dict[str, Any]] = [dict(ev) for ev in vis_events]

    # Add every kinematic dwell or genuine turning corner/endpoint not already covered by the SAME dot visit
    for kev in kin_events:
        dot_xy = demo_grid.dots[kev["rc"]].fitted_xy
        matched = False
        for fev in fused:
            if fev["rc"] == kev["rc"] and _same_dot_visit(fev["frame"], kev["frame"], dot_xy, end_pts, spacing):
                matched = True
                break
        if not matched:
            fused.append(dict(kev))

    fused.sort(key=lambda e: e["frame"])

    # Collapse duplicate detections within the same visit while preserving genuine retraces (A -> B -> A)
    cleaned: list[dict[str, Any]] = []
    for ev in fused:
        if not cleaned:
            cleaned.append(ev)
            continue
        prev = cleaned[-1]
        if prev["rc"] == ev["rc"]:
            dot_xy = demo_grid.dots[ev["rc"]].fitted_xy
            if _same_dot_visit(prev["frame"], ev["frame"], dot_xy, end_pts, spacing):
                if ev["source"] == "visual" and prev["source"] != "visual":
                    cleaned[-1] = ev
                continue
        cleaned.append(ev)

    n_vis = sum(1 for e in cleaned if e["source"] == "visual")
    n_kin = len(cleaned) - n_vis
    return cleaned, n_vis, n_kin


def extract_pattern_plan(
    demo_frames: list[Observation],
    demo_grid: BoardGrid,
    exec_grid: BoardGrid,
    demo_tool: dict[str, Any],
    board_reg: dict[str, Any],
) -> PatternPlan:
    """Reconstruct the demonstrated drawing pattern and map it onto the execution board."""
    if len(demo_frames) < 5:
        raise NeedObservation("Demonstration too short for pattern extraction")

    end_pts = np.array([stick_endpoint_world(f.tcp, demo_tool) for f in demo_frames], dtype=float)
    times = np.array([float(f.ref.time_s) for f in demo_frames], dtype=float)
    if np.any(np.diff(times) <= 0):
        dt = float(demo_frames[0].control_dt or 0.05)
        times = np.arange(len(demo_frames), dtype=float) * dt

    # Robustly estimate planar drawing height along support normal (works even if contact < 15% of frames!)
    hs = demo_grid.support.height(end_pts)
    all_dot_xy = np.array([d.fitted_xy for d in demo_grid.dots.values()], dtype=float)
    min_xy = all_dot_xy.min(axis=0) - 0.8 * demo_grid.spacing_m
    max_xy = all_dot_xy.max(axis=0) + 0.8 * demo_grid.spacing_m
    over_board = (
        (end_pts[:, 0] >= min_xy[0])
        & (end_pts[:, 0] <= max_xy[0])
        & (end_pts[:, 1] >= min_xy[1])
        & (end_pts[:, 1] <= max_xy[1])
    )
    board_hs = hs[over_board] if int(over_board.sum()) >= 3 else hs
    h_floor = float(np.quantile(board_hs, 0.03))
    low_mask = over_board & (hs <= h_floor + 0.014)
    if int(low_mask.sum()) < 3:
        low_mask = hs <= float(np.quantile(hs, 0.10)) + 0.014
    contact_h = float(np.median(hs[low_mask]))
    contact_mask = np.abs(hs - contact_h) <= 0.012

    kin_events, med_dwell_s, draw_speed, t_grid_step = _extract_kinematic_events(
        demo_grid, end_pts, times, contact_mask
    )
    vis_events = _extract_visual_events(demo_frames, demo_grid, end_pts, times, contact_mask, t_grid_step)
    vertices, n_vis, n_kin = _merge_vertex_events(vis_events, kin_events, demo_grid, end_pts)

    if len(vertices) < 2:
        raise NeedObservation(f"Pattern extraction found too few vertices ({len(vertices)})")

    rc_map: dict[tuple[int, int], tuple[int, int]] = board_reg["rc_map"]
    reg = board_reg["registration"]

    demo_rcs: list[tuple[int, int]] = []
    exec_rcs: list[tuple[int, int]] = []
    waypoints_xy: list[np.ndarray] = []
    is_vertex: list[bool] = []
    wp_rc: list[tuple[int, int] | None] = []

    for idx, ev in enumerate(vertices):
        rc_d = ev["rc"]
        rc_e = rc_map.get(rc_d)
        if rc_e is not None and rc_e in exec_grid.dots:
            target_xy = exec_grid.dots[rc_e].fitted_xy.copy()
        else:
            target_xy = transform_xy(demo_grid.dots[rc_d].fitted_xy, reg)

        # Preserve genuine curved or obstacle-avoidance detours (>= 0.28 * spacing off chord)
        if idx > 0:
            prev_ev = vertices[idx - 1]
            f0, f1 = prev_ev["frame"], ev["frame"]
            if f1 > f0 + 3:
                seg_demo = end_pts[f0 : f1 + 1, :2]
                a = demo_grid.dots[prev_ev["rc"]].fitted_xy
                b = demo_grid.dots[rc_d].fitted_xy
                ab = b - a
                norm = float(np.linalg.norm(ab))
                if norm > 1e-6:
                    diff = seg_demo - a
                    perp = np.abs(ab[0] * diff[:, 1] - ab[1] * diff[:, 0]) / norm
                    if float(perp.max()) > 0.28 * demo_grid.spacing_m:
                        sub_idx = _rdp_indices(seg_demo, eps=0.14 * demo_grid.spacing_m)
                        for si in sub_idx[1:-1]:
                            waypoints_xy.append(transform_xy(seg_demo[si], reg))
                            is_vertex.append(False)
                            wp_rc.append(None)

        demo_rcs.append(rc_d)
        exec_rcs.append(rc_e if rc_e is not None else rc_d)
        waypoints_xy.append(target_xy)
        is_vertex.append(True)
        wp_rc.append(rc_e)

    dh_tip_to_dot = contact_h - demo_grid.h_top_med
    return PatternPlan(
        demo_vertices_rc=demo_rcs,
        exec_vertices_rc=exec_rcs,
        exec_waypoints_xy=waypoints_xy,
        waypoint_is_vertex=is_vertex,
        waypoint_rc=wp_rc,
        dh_tip_to_dot_m=float(dh_tip_to_dot),
        demo_contact_h_m=contact_h,
        demo_dwell_s=med_dwell_s,
        demo_draw_speed_m_s=draw_speed,
        visual_confirmed_count=n_vis,
        kinematic_count=n_kin,
    )
