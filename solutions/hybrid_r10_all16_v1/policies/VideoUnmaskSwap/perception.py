"""Calibrated dual-view RGB-D perception for cubes, static occluders, and stepped covers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from poliact.contracts import Observation
from poliact.perception.color import color_name, hsv
from poliact.perception.geometry import backproject, depth_components
from poliact.perception.robot_model import mask_robot_points


# Canonical HSV prototypes (hue in [0, 1), sat, val) for continuous chromatic drift fallback
_COLOR_HSV_PROTOTYPES: dict[str, tuple[float | None, float, float]] = {
    "red": (0.0, 0.85, 0.70),
    "orange": (0.07, 0.85, 0.75),
    "yellow": (0.15, 0.85, 0.80),
    "green": (0.33, 0.80, 0.65),
    "cyan": (0.50, 0.80, 0.75),
    "blue": (0.64, 0.85, 0.65),
    "purple": (0.82, 0.75, 0.65),
    "black": (None, 0.05, 0.12),
    "gray": (None, 0.05, 0.50),
    "white": (None, 0.05, 0.90),
}


@dataclass
class StaticOccluder:
    """A stationary environmental occluder on or above the tabletop."""

    xyz: np.ndarray
    lo: np.ndarray
    hi: np.ndarray


@dataclass
class RevealedCube:
    """A revealed colored object grounded from dual-view RGB-D prior to covering."""

    cube_id: str
    color: str
    xyz: np.ndarray
    size: np.ndarray
    rgb: np.ndarray
    pixels: int
    views: tuple[str, ...]


@dataclass
class RevealAnalysis:
    """Result of dynamic demonstration timeline segmentation and cube grounding."""

    support_z: float
    table_xy_bounds: tuple[np.ndarray, np.ndarray]
    table_center_xy: np.ndarray
    occluders: list[StaticOccluder]
    reveal_indices: list[int]
    drop_index: int
    cubes: list[RevealedCube]
    cube_height_m: float
    cover_height_m: float
    cover_width_m: float


@dataclass
class CoverDetection:
    """A live measured tabletop cover."""

    xyz: np.ndarray
    top_z: float
    size: np.ndarray
    pixels: int
    views: tuple[str, ...]


@dataclass
class BossGeometry:
    """Close-range live top-boss measurement of a stepped (or flat) cover."""

    center_xy: np.ndarray
    top_z: float
    shoulder_z: float | None
    grasp_z: float
    boss_spans: tuple[float, float]
    yaw_rad: float
    is_stepped: bool
    points_count: int


def rgb_to_hsv_scalar(rgb: Sequence[float]) -> tuple[float, float, float]:
    """Convert a single 0..255 RGB triplet into (h, s, v) in [0, 1]."""
    arr = np.asarray(rgb, dtype=float).reshape(1, 3)
    out = hsv(arr)
    if isinstance(out, tuple):
        return float(np.asarray(out[0]).ravel()[0]), float(np.asarray(out[1]).ravel()[0]), float(np.asarray(out[2]).ravel()[0])
    v = np.asarray(out).reshape(3)
    return float(v[0]), float(v[1]), float(v[2])


def continuous_color_distance(rgb: Sequence[float], target_color: str) -> float:
    """Perceptual HSV distance between an observed RGB and a canonical color name."""
    h, s, v = rgb_to_hsv_scalar(rgb)
    proto = _COLOR_HSV_PROTOTYPES.get(target_color)
    if proto is None:
        return 1.0
    ph, ps, pv = proto
    if ph is None:
        # Achromatic target (black / gray / white): penalize saturation and luminance mismatch
        return float(1.4 * s + 1.2 * abs(v - pv))
    # Chromatic target: circular hue distance + low-saturation penalty + mild luminance weighting
    dh = abs(h - ph)
    dh = min(dh, 1.0 - dh)
    sat_pen = max(0.0, 0.35 - s) * 1.5
    val_pen = 0.25 * abs(v - pv)
    return float(3.0 * dh + sat_pen + val_pen)


def get_robot_model(ctx: Any) -> dict[str, Any] | None:
    """Retrieve calibrated robot collision model from EpisodeContext if exposed."""
    perc = getattr(ctx, "perception", None)
    if perc is None:
        return None
    for attr in ("robot_model", "_robot_model"):
        model = getattr(perc, attr, None)
        if isinstance(model, dict) and "boxes" in model:
            return model
    return None


def estimate_support_and_bounds(
    ctx: Any,
    obs: Observation,
) -> tuple[float, tuple[np.ndarray, np.ndarray]]:
    """Estimate tabletop support plane height and E(3)-equivariant XY workspace bounds."""
    support_z = 0.0
    inlier_xy: list[np.ndarray] = []

    perc = getattr(ctx, "perception", None)
    if perc is not None:
        try:
            sup = perc.estimate_support(obs)
            if isinstance(sup, dict) and "center" in sup:
                support_z = float(sup["center"][2])
        except Exception:
            pass

    for cam in obs.cameras.values():
        pts, _ = backproject(cam, stride=2)
        if len(pts) == 0:
            continue
        valid = np.isfinite(pts).all(axis=1) & (pts[:, 2] > -0.5) & (pts[:, 2] < 2.0)
        pts_v = pts[valid]
        if len(pts_v) == 0:
            continue
        if perc is None:
            support_z = float(np.percentile(pts_v[:, 2], 5))
        near_plane = np.abs(pts_v[:, 2] - support_z) <= 0.012
        if near_plane.sum() >= 20:
            inlier_xy.append(pts_v[near_plane, :2])

    if inlier_xy:
        all_xy = np.concatenate(inlier_xy, axis=0)
        lo = np.percentile(all_xy, 1, axis=0) - 0.03
        hi = np.percentile(all_xy, 99, axis=0) + 0.03
        med = np.median(all_xy, axis=0)
        lo = np.maximum(lo, med - 0.50)
        hi = np.minimum(hi, med + 0.50)
        return support_z, (lo, hi)

    tcp_xy = np.asarray(obs.tcp[:2], float)
    return support_z, (tcp_xy - 0.45, tcp_xy + 0.45)


def _tabletop_mask_for_camera(
    obs: Observation,
    camera_name: str,
    support_z: float,
    z_min_above: float,
    z_max_above: float,
    table_xy_bounds: tuple[np.ndarray, np.ndarray],
    robot_model: dict[str, Any] | None = None,
    exclude_tcp_radius_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (valid_mask_2d, points_3d, uv) for non-robot tabletop pixels in height band."""
    cam = obs.cameras[camera_name]
    pts, uv = backproject(cam)
    mask = np.zeros(cam.depth_m.shape, dtype=bool)
    if len(pts) == 0:
        return mask, pts, uv

    lo_xy, hi_xy = table_xy_bounds
    dz = pts[:, 2] - support_z
    valid = (
        np.isfinite(pts).all(axis=1)
        & (dz >= z_min_above)
        & (dz <= z_max_above)
        & (pts[:, 0] >= lo_xy[0])
        & (pts[:, 0] <= hi_xy[0])
        & (pts[:, 1] >= lo_xy[1])
        & (pts[:, 1] <= hi_xy[1])
    )
    if exclude_tcp_radius_m > 0.0:
        tcp = np.asarray(obs.tcp[:3], float)
        dist_tcp = np.linalg.norm(pts[:, :2] - tcp[:2], axis=1)
        near_arm = (dist_tcp < exclude_tcp_radius_m) & (pts[:, 2] > tcp[2] - 0.08)
        valid &= ~near_arm

    if valid.any() and robot_model is not None:
        try:
            idx = np.flatnonzero(valid)
            is_rob = mask_robot_points(pts[idx], obs, robot_model)
            valid[idx[is_rob]] = False
        except Exception:
            pass

    if valid.any():
        u = uv[valid, 0].astype(int)
        v = uv[valid, 1].astype(int)
        mask[v, u] = True
    return mask, pts, uv


def point_in_occluders(
    pts: np.ndarray,
    occluders: Sequence[StaticOccluder],
    pad_m: float = 0.012,
) -> np.ndarray:
    """Boolean mask of points inside any static occluder's expanded 3D bounding box."""
    if not occluders or len(pts) == 0:
        return np.zeros(len(pts), dtype=bool)
    hit = np.zeros(len(pts), dtype=bool)
    for occ in occluders:
        lo = occ.lo - pad_m
        hi = occ.hi + pad_m
        hit |= ((pts >= lo) & (pts <= hi)).all(axis=1)
    return hit


def _boxes_overlap_xy(lo1: np.ndarray, hi1: np.ndarray, lo2: np.ndarray, hi2: np.ndarray, pad: float = 0.035) -> bool:
    """True if two 2D XY bounding boxes overlap or come within `pad` meters."""
    return bool(
        (lo1[0] - pad <= hi2[0])
        and (hi1[0] + pad >= lo2[0])
        and (lo1[1] - pad <= hi2[1])
        and (hi1[1] + pad >= lo2[1])
    )


def detect_static_occluders(
    demo_frames: Sequence[Observation],
    support_z: float,
    table_xy_bounds: tuple[np.ndarray, np.ndarray],
    robot_model: dict[str, Any] | None = None,
    *,
    reveal_indices: Sequence[int] = (),
    cube_height_m: float = 0.035,
    cover_height_m: float = 0.072,
) -> list[StaticOccluder]:
    """Detect stationary environmental occluders (screens, pillars, arches) without confusing stationary covers.

    A persistent static structure (>= 50% of sampled demo frames by XY bbox overlap) is confirmed as an
    environmental occluder iff:
      (A) it is already present during the uncovered reveal window strictly taller than revealed cubes
          (top_above > max(0.065, 1.55 * cube_height_m)), OR
      (B) it is strictly taller than the covers themselves (top_above > max(0.11, 1.55 * cover_height_m)).
    This prevents any stationary or late-swapping cover of arbitrary Sim(3) height from being misclassified.
    """
    if not demo_frames:
        return []
    n = len(demo_frames)
    n_samples = min(7, n)
    sample_ids = sorted({int(round(i * (n - 1) / max(1, n_samples - 1))) for i in range(n_samples)})
    rev_check_ids = sorted({reveal_indices[0], reveal_indices[-1]}) if reveal_indices else []

    reveal_min_h = max(0.065, 1.55 * cube_height_m)
    post_drop_min_h = max(0.11, 1.55 * cover_height_m)
    scan_min_h = min(reveal_min_h, post_drop_min_h)

    def _scan_structures(obs: Observation) -> list[StaticOccluder]:
        found: list[StaticOccluder] = []
        tcp = np.asarray(obs.tcp[:3], float)
        for cname, cam in obs.cameras.items():
            mask, _, _ = _tabletop_mask_for_camera(
                obs,
                cname,
                support_z,
                z_min_above=0.008,
                z_max_above=0.55,
                table_xy_bounds=table_xy_bounds,
                robot_model=robot_model,
                exclude_tcp_radius_m=0.11,
            )
            if not mask.any():
                continue
            for cm in depth_components(cam, mask, jump_m=0.020):
                if int(cm.sum()) < 25:
                    continue
                cpts, _ = backproject(cam, cm)
                if len(cpts) < 25:
                    continue
                lo, hi = cpts.min(axis=0), cpts.max(axis=0)
                top_above = float(hi[2] - support_z)
                bot_above = float(lo[2] - support_z)
                height = float(hi[2] - lo[2])
                if top_above < scan_min_h or height < 0.040 or bot_above > 0.25:
                    continue
                cen = 0.5 * (lo + hi)
                if np.linalg.norm(cen[:2] - tcp[:2]) < 0.11 and bot_above > 0.06:
                    continue
                found.append(StaticOccluder(xyz=cen, lo=lo, hi=hi))

        fused: list[StaticOccluder] = []
        for item in found:
            merged = False
            for f in fused:
                if _boxes_overlap_xy(item.lo, item.hi, f.lo, f.hi, pad=0.04):
                    f.lo = np.minimum(f.lo, item.lo)
                    f.hi = np.maximum(f.hi, item.hi)
                    f.xyz = 0.5 * (f.lo + f.hi)
                    merged = True
                    break
            if not merged:
                fused.append(item)
        return fused

    scans = [_scan_structures(demo_frames[i]) for i in sample_ids]
    rev_scans = [_scan_structures(demo_frames[i]) for i in rev_check_ids]

    clusters: list[dict[str, Any]] = []
    for f_idx, scan in enumerate(scans):
        for item in scan:
            matched = None
            for cl in clusters:
                if _boxes_overlap_xy(item.lo, item.hi, cl["lo"], cl["hi"], pad=0.035):
                    if abs(float(item.hi[2]) - float(cl["hi"][2])) < 0.08:
                        matched = cl
                        break
            if matched is None:
                clusters.append({"lo": item.lo.copy(), "hi": item.hi.copy(), "frames": {f_idx}, "los": [item.lo], "his": [item.hi]})
            else:
                matched["lo"] = np.minimum(matched["lo"], item.lo)
                matched["hi"] = np.maximum(matched["hi"], item.hi)
                matched["frames"].add(f_idx)
                matched["los"].append(item.lo)
                matched["his"].append(item.hi)

    min_hits = max(1, (len(sample_ids) + 1) // 2)
    confirmed: list[StaticOccluder] = []
    for cl in clusters:
        if len(cl["frames"]) < min_hits:
            continue
        lo_env = np.min(np.asarray(cl["los"], float), axis=0)
        hi_env = np.max(np.asarray(cl["his"], float), axis=0)
        top_above = float(hi_env[2] - support_z)

        # Criterion (B): strictly taller than the measured covers
        taller_than_covers = top_above >= post_drop_min_h

        # Criterion (A): already present during uncovered reveal frames strictly taller than revealed cubes
        present_during_reveal = False
        if top_above >= reveal_min_h and rev_scans:
            for rscan in rev_scans:
                for ro in rscan:
                    if (
                        float(ro.hi[2] - support_z) >= reveal_min_h
                        and _boxes_overlap_xy(ro.lo, ro.hi, lo_env, hi_env, pad=0.035)
                    ):
                        present_during_reveal = True
                        break
                if present_during_reveal:
                    break

        if taller_than_covers or present_during_reveal:
            confirmed.append(StaticOccluder(xyz=0.5 * (lo_env + hi_env), lo=lo_env, hi=hi_env))
    return confirmed


def _frame_tabletop_profile(
    obs: Observation,
    support_z: float,
    table_xy_bounds: tuple[np.ndarray, np.ndarray],
    occluders: Sequence[StaticOccluder],
    robot_model: dict[str, Any] | None = None,
) -> tuple[int, float, float, list[np.ndarray]]:
    """Return (object_count, p75_height_above_support, median_xy_width, xy_centroids)."""
    heights: list[float] = []
    widths: list[float] = []
    xy_seen: list[np.ndarray] = []

    for cname, cam in obs.cameras.items():
        mask, _, _ = _tabletop_mask_for_camera(
            obs,
            cname,
            support_z,
            z_min_above=0.005,
            z_max_above=0.25,
            table_xy_bounds=table_xy_bounds,
            robot_model=robot_model,
            exclude_tcp_radius_m=0.08,
        )
        if not mask.any():
            continue
        for cm in depth_components(cam, mask, jump_m=0.014):
            if int(cm.sum()) < 14:
                continue
            cpts, _ = backproject(cam, cm)
            if len(cpts) < 14:
                continue
            if occluders and point_in_occluders(cpts[::2], occluders).mean() > 0.45:
                continue
            lo, hi = cpts.min(axis=0), cpts.max(axis=0)
            sz = hi - lo
            if max(sz[0], sz[1]) > 0.22:
                continue
            cen_xy = 0.5 * (lo[:2] + hi[:2])
            h = float(np.percentile(cpts[:, 2], 96) - support_z)
            if h < 0.006:
                continue
            if not any(np.linalg.norm(cen_xy - prev) < 0.040 for prev in xy_seen):
                xy_seen.append(cen_xy)
                heights.append(h)
                widths.append(float(max(sz[0], sz[1])))

    if not heights:
        return 0, 0.0, 0.0, []
    return len(heights), float(np.median(heights)), float(np.median(widths)), xy_seen


def _classify_cube_color(rgbs: np.ndarray) -> tuple[str, np.ndarray]:
    """Classify cube color robustly from median RGB + HSV chroma check."""
    if len(rgbs) == 0:
        return "gray", np.zeros(3, dtype=float)
    med_rgb = np.median(rgbs.astype(float), axis=0)
    col = str(color_name(med_rgb))
    hsv_vals = hsv(rgbs)
    if isinstance(hsv_vals, tuple):
        _, sat, val = hsv_vals
    else:
        sat = hsv_vals[:, 1]
        val = hsv_vals[:, 2]
    sat_mask = (np.asarray(sat) >= 0.28) & (np.asarray(val) >= 0.16)
    if col in ("gray", "black", "white") and sat_mask.mean() >= 0.45:
        med_sat_rgb = np.median(rgbs[sat_mask].astype(float), axis=0)
        col = str(color_name(med_sat_rgb))
        med_rgb = med_sat_rgb
    return col, med_rgb


def _detect_cubes_in_frame(
    obs: Observation,
    support_z: float,
    table_xy_bounds: tuple[np.ndarray, np.ndarray],
    occluders: Sequence[StaticOccluder],
    cube_height_ref: float,
    robot_model: dict[str, Any] | None = None,
    empty_baseline_pts: np.ndarray | None = None,
    min_pixels: int = 10,
) -> list[dict[str, Any]]:
    """Detect uncovered cubes across all cameras in a single reveal frame (scale-adaptive)."""
    z_max_cube = max(0.065, 1.65 * cube_height_ref, cube_height_ref + 0.022)
    max_cube_xy = max(0.095, 3.2 * cube_height_ref)
    dets: list[dict[str, Any]] = []

    for cname, cam in obs.cameras.items():
        mask, _, _ = _tabletop_mask_for_camera(
            obs,
            cname,
            support_z,
            z_min_above=0.005,
            z_max_above=z_max_cube,
            table_xy_bounds=table_xy_bounds,
            robot_model=robot_model,
            exclude_tcp_radius_m=0.08,
        )
        if not mask.any():
            continue
        for cm in depth_components(cam, mask, jump_m=0.012):
            npx = int(cm.sum())
            if npx < min_pixels:
                continue
            cpts, cuv = backproject(cam, cm)
            if len(cpts) < min_pixels:
                continue
            if occluders and point_in_occluders(cpts[::2], occluders).mean() > 0.45:
                continue
            if empty_baseline_pts is not None and len(empty_baseline_pts) > 0:
                sp = empty_baseline_pts[::8]
                dmin = np.linalg.norm(cpts[::2, None, :] - sp[None, :, :], axis=2).min(axis=1)
                if (dmin < 0.015).mean() > 0.5:
                    continue
            lo, hi = cpts.min(axis=0), cpts.max(axis=0)
            sz = hi - lo
            if (hi[2] - support_z) > z_max_cube or max(sz[0], sz[1]) > max_cube_xy:
                continue
            eroded = ndimage.binary_erosion(cm) if npx >= 36 else cm
            color_mask = eroded if int(eroded.sum()) >= 8 else cm
            _, col_uv = backproject(cam, color_mask)
            if len(col_uv) >= 6:
                rgbs = cam.rgb[col_uv[:, 1].astype(int), col_uv[:, 0].astype(int)]
            else:
                rgbs = cam.rgb[cuv[:, 1].astype(int), cuv[:, 0].astype(int)]
            col, med_rgb = _classify_cube_color(rgbs)
            cen = 0.5 * (lo + hi)
            dets.append(
                {
                    "camera": cname,
                    "xyz": cen,
                    "size": sz,
                    "color": col,
                    "rgb": med_rgb,
                    "pixels": npx,
                }
            )
    return dets


def analyze_demonstration(
    ctx: Any,
    demo_frames: Sequence[Observation],
    fallback_obs: Observation,
) -> RevealAnalysis:
    """Dynamically locate reveal window, cover-drop frame, static occluders, and cube colors (Sim(3)-adaptive)."""
    ref_obs = demo_frames[0] if demo_frames else fallback_obs
    support_z, table_xy_bounds = estimate_support_and_bounds(ctx, ref_obs)
    table_center_xy = 0.5 * (table_xy_bounds[0] + table_xy_bounds[1])
    robot_model = get_robot_model(ctx)

    n_demo = len(demo_frames)
    if n_demo == 0:
        return RevealAnalysis(
            support_z=support_z,
            table_xy_bounds=table_xy_bounds,
            table_center_xy=table_center_xy,
            occluders=[],
            reveal_indices=[],
            drop_index=0,
            cubes=[],
            cube_height_m=0.035,
            cover_height_m=0.072,
            cover_width_m=0.066,
        )

    # Pass 1: Coarse-to-fine timeline scan using median tabletop height (naturally robust to 1-2 static occluders)
    profile_cache: dict[int, tuple[int, float, float, list[np.ndarray]]] = {}

    def _get_prof(t: int) -> tuple[int, float, float, list[np.ndarray]]:
        if t not in profile_cache:
            profile_cache[t] = _frame_tabletop_profile(
                demo_frames[t], support_z, table_xy_bounds, (), robot_model
            )
        return profile_cache[t]

    # Build coarse timeline covering full demo: stride 1 for first 60 frames, stride 4 across the rest
    coarse_ts = list(range(0, min(60, n_demo))) + list(range(60, n_demo, 4))
    if coarse_ts[-1] != n_demo - 1:
        coarse_ts.append(n_demo - 1)

    non_empty_hs: list[tuple[int, int, float, float]] = []
    for t in coarse_ts:
        cnt, h75, w_med, _ = _get_prof(t)
        if cnt >= 1 and h75 > 0.008:
            non_empty_hs.append((t, cnt, h75, w_med))

    # Identify the relative low-height reveal plateau vs higher covered plateau
    cube_height_m = 0.035
    cover_height_m = 0.072
    cover_width_m = 0.066
    reveal_indices: list[int] = []
    drop_index: int | None = None

    if non_empty_hs:
        hs_arr = np.array([x[2] for x in non_empty_hs], float)
        h_low = float(np.percentile(hs_arr, 5))
        # Reveal frames are the first contiguous run near the low-height plateau (within max(1.30*h_low, h_low+0.012))
        rev_hi_thresh = max(1.30 * h_low, h_low + 0.012)
        first_rev_pos = next((i for i, (_, _, h, _) in enumerate(non_empty_hs) if h <= rev_hi_thresh), 0)
        t_rev_start = non_empty_hs[first_rev_pos][0]
        # Refine exact reveal start backward if coarse stride > 1
        while t_rev_start > 0:
            pcnt, ph, _, _ = _get_prof(t_rev_start - 1)
            if pcnt >= 1 and 0.008 < ph <= rev_hi_thresh:
                t_rev_start -= 1
            else:
                break

        # Advance through reveal frames until height rises by >= max(25%, 10mm) indicating covers appearing
        cube_hs: list[float] = []
        t_cover_onset: int | None = None
        # Walk coarse from t_rev_start to find transition, then refine at stride 1
        prev_t = t_rev_start
        for t_scan in [x[0] for x in non_empty_hs if x[0] >= t_rev_start]:
            _, h_s, _, _ = _get_prof(t_scan)
            if h_s <= rev_hi_thresh:
                cube_hs.append(h_s)
                prev_t = t_scan
            else:
                # Refine exact frame between prev_t and t_scan at stride 1
                for tf in range(prev_t + 1, t_scan + 1):
                    fcnt, fh, _, _ = _get_prof(tf)
                    if fcnt >= 1 and fh > rev_hi_thresh:
                        t_cover_onset = tf
                        break
                    if fcnt >= 1 and fh > 0.008:
                        cube_hs.append(fh)
                        prev_t = tf
                break

        t_rev_end = prev_t
        cube_height_m = float(np.median(cube_hs)) if cube_hs else h_low
        reveal_indices = list(range(t_rev_start, t_rev_end + 1))

        # Locate exact cover-drop completion frame (handles BOTH instant drop AND smooth slow descent from above!)
        if t_cover_onset is not None:
            drop_index = t_cover_onset
            max_settle_scan = min(n_demo - 1, t_cover_onset + 120)
            for td in range(t_cover_onset, max_settle_scan + 1):
                c0, h0, w0, _ = _get_prof(td)
                if c0 == 0:
                    continue
                win_end = min(n_demo - 1, td + 3)
                hs_win = [h0]
                for tk in range(td + 1, win_end + 1):
                    ck, hk, _, _ = _get_prof(tk)
                    if ck > 0:
                        hs_win.append(hk)
                if len(hs_win) >= 3:
                    # Settled on tabletop iff height is flat and non-decreasing across the multi-frame window
                    h_span = max(hs_win) - min(hs_win)
                    net_drop = hs_win[0] - hs_win[-1]
                    if h_span <= 0.0035 and net_drop <= 0.002:
                        drop_index = td
                        cover_height_m = h0
                        cover_width_m = max(w0, 0.03)
                        break
            else:
                _, h_end, w_end, _ = _get_prof(drop_index)
                cover_height_m = max(h_end, cube_height_m * 1.4)
                cover_width_m = max(w_end, 0.03)
        else:
            drop_index = min(t_rev_end + 1, n_demo - 1)
            _, h_d, w_d, _ = _get_prof(drop_index)
            cover_height_m = max(h_d, cube_height_m * 1.4)
            cover_width_m = max(w_d, 0.03)

    if not reveal_indices:
        reveal_indices = [min(1, n_demo - 1)]
    if drop_index is None:
        drop_index = min(reveal_indices[-1] + 1, n_demo - 1)

    # Pass 2: Confirm static occluders using measured reveal window, cube_height_m, and cover_height_m
    # so stationary or late-swapping covers of any Sim(3) height are never misclassified as occluders
    occluders = detect_static_occluders(
        demo_frames,
        support_z,
        table_xy_bounds,
        robot_model,
        reveal_indices=reveal_indices,
        cube_height_m=cube_height_m,
        cover_height_m=cover_height_m,
    )

    # ONLY build empty-baseline subtraction if frame 0 is VERIFIED empty once confirmed occluders are excluded
    empty_baseline_pts: np.ndarray | None = None
    cnt0, _, _, _ = _frame_tabletop_profile(
        demo_frames[0], support_z, table_xy_bounds, occluders, robot_model
    )
    if reveal_indices[0] > 0 and cnt0 == 0:
        base_chunks: list[np.ndarray] = []
        obs0 = demo_frames[0]
        for cname in obs0.cameras:
            mask0, _, _ = _tabletop_mask_for_camera(
                obs0,
                cname,
                support_z,
                z_min_above=0.005,
                z_max_above=0.45,
                table_xy_bounds=table_xy_bounds,
                robot_model=robot_model,
            )
            if mask0.any():
                pts0, _ = backproject(obs0.cameras[cname], mask0)
                if len(pts0) > 0:
                    base_chunks.append(pts0)
        if base_chunks:
            empty_baseline_pts = np.concatenate(base_chunks, axis=0)

    # Sample up to 3 representative frames across the reveal window for noise/depth-hole robustness
    if len(reveal_indices) >= 3:
        sample_rev = [
            reveal_indices[0],
            reveal_indices[len(reveal_indices) // 2],
            reveal_indices[-1],
        ]
    else:
        sample_rev = list(reveal_indices)

    raw_dets: list[dict[str, Any]] = []
    for t_rev in sample_rev:
        raw_dets.extend(
            _detect_cubes_in_frame(
                demo_frames[t_rev],
                support_z,
                table_xy_bounds,
                occluders,
                cube_height_ref=cube_height_m,
                robot_model=robot_model,
                empty_baseline_pts=empty_baseline_pts,
            )
        )

    # Fallback scan across additional reveal frames with relaxed pixel threshold if initial 3 frames suffered
    # transient occlusion, severe depth holes, or noise
    if not raw_dets and reveal_indices:
        extra_n = min(12, len(reveal_indices))
        extra_idxs = sorted(
            {reveal_indices[int(round(i * (len(reveal_indices) - 1) / max(1, extra_n - 1)))] for i in range(extra_n)}
        )
        for t_rev in extra_idxs:
            raw_dets.extend(
                _detect_cubes_in_frame(
                    demo_frames[t_rev],
                    support_z,
                    table_xy_bounds,
                    occluders,
                    cube_height_ref=cube_height_m,
                    robot_model=robot_model,
                    empty_baseline_pts=None,
                    min_pixels=6,
                )
            )

    # Fuse multi-view and multi-frame cube detections in 3D XY (fusion radius scales with cube size)
    fusion_r = max(0.038, 1.15 * cube_height_m)
    raw_dets.sort(key=lambda d: -d["pixels"])
    clusters: list[dict[str, Any]] = []
    for d in raw_dets:
        match = None
        best_dist = fusion_r
        for c in clusters:
            dist = float(np.linalg.norm(d["xyz"][:2] - c["xyz"][:2]))
            if dist < best_dist:
                best_dist = dist
                match = c
        if match is None:
            clusters.append(
                {
                    "xyz": d["xyz"].copy(),
                    "size": d["size"].copy(),
                    "pixels": d["pixels"],
                    "views": {d["camera"]},
                    "obs": [d],
                }
            )
        else:
            match["views"].add(d["camera"])
            match["obs"].append(d)
            w1, w2 = match["pixels"], d["pixels"]
            match["xyz"] = (match["xyz"] * w1 + d["xyz"] * w2) / (w1 + w2)
            match["size"] = np.maximum(match["size"], d["size"])
            match["pixels"] = w1 + w2

    cubes: list[RevealedCube] = []
    for idx, c in enumerate(clusters):
        obs_list = c["obs"]
        color_weights: dict[str, float] = {}
        for o in obs_list:
            color_weights[o["color"]] = color_weights.get(o["color"], 0.0) + float(o["pixels"])
        best_color = max(color_weights.items(), key=lambda kv: kv[1])[0]
        matching_rgbs = [o["rgb"] for o in obs_list if o["color"] == best_color]
        med_rgb = np.median(np.asarray(matching_rgbs, float), axis=0)
        cubes.append(
            RevealedCube(
                cube_id=f"cube_{idx}",
                color=best_color,
                xyz=c["xyz"],
                size=c["size"],
                rgb=med_rgb,
                pixels=int(c["pixels"]),
                views=tuple(sorted(c["views"])),
            )
        )

    return RevealAnalysis(
        support_z=support_z,
        table_xy_bounds=table_xy_bounds,
        table_center_xy=table_center_xy,
        occluders=occluders,
        reveal_indices=reveal_indices,
        drop_index=int(drop_index),
        cubes=cubes,
        cube_height_m=float(cube_height_m),
        cover_height_m=float(cover_height_m),
        cover_width_m=float(cover_width_m),
    )


def detect_live_covers(
    obs: Observation,
    support_z: float,
    table_xy_bounds: tuple[np.ndarray, np.ndarray],
    occluders: Sequence[StaticOccluder],
    robot_model: dict[str, Any] | None = None,
    cover_height_m: float = 0.072,
    cover_width_m: float = 0.066,
) -> list[CoverDetection]:
    """Detect all currently visible tabletop covers by fusing front + wrist RGB-D (scale-adaptive)."""
    z_lo = max(0.015, 0.50 * cover_height_m)
    z_hi = max(0.11, 1.65 * cover_height_m, cover_height_m + 0.045)
    split_width = max(0.095, 1.55 * cover_width_m)
    max_single_width = max(0.15, 2.25 * cover_width_m)
    raw: list[dict[str, Any]] = []

    for cname, cam in obs.cameras.items():
        mask, _, _ = _tabletop_mask_for_camera(
            obs,
            cname,
            support_z,
            z_min_above=0.006,
            z_max_above=z_hi,
            table_xy_bounds=table_xy_bounds,
            robot_model=robot_model,
            exclude_tcp_radius_m=0.06,
        )
        if not mask.any():
            continue
        for cm in depth_components(cam, mask, jump_m=0.012):
            npx = int(cm.sum())
            if npx < 18:
                continue
            cpts, _ = backproject(cam, cm)
            if len(cpts) < 18:
                continue
            if occluders and point_in_occluders(cpts[::2], occluders).mean() > 0.45:
                continue
            lo, hi = cpts.min(axis=0), cpts.max(axis=0)
            sz = hi - lo
            top_z = float(np.percentile(cpts[:, 2], 97))
            h_above = top_z - support_z
            if h_above < z_lo or h_above > z_hi:
                continue
            # If two tightly touching covers merged into one wide blob, attempt top-boss split
            if max(sz[0], sz[1]) > split_width:
                split_added = 0
                top_band = cpts[:, 2] >= (top_z - max(0.014, 0.25 * h_above))
                if top_band.sum() >= 20:
                    _, cuv = backproject(cam, cm)
                    tmask = np.zeros(cam.depth_m.shape, dtype=bool)
                    tuv = cuv[top_band]
                    tmask[tuv[:, 1].astype(int), tuv[:, 0].astype(int)] = True
                    for tcm in depth_components(cam, tmask, jump_m=0.010):
                        if int(tcm.sum()) < 14:
                            continue
                        tpts, _ = backproject(cam, tcm)
                        tlo, thi = tpts.min(axis=0), tpts.max(axis=0)
                        tsz = thi - tlo
                        if max(tsz[0], tsz[1]) <= split_width:
                            raw.append(
                                {
                                    "camera": cname,
                                    "xyz": np.array(
                                        [0.5 * (tlo[0] + thi[0]), 0.5 * (tlo[1] + thi[1]), 0.5 * (support_z + thi[2])]
                                    ),
                                    "top_z": float(np.percentile(tpts[:, 2], 97)),
                                    "size": np.array([tsz[0], tsz[1], float(thi[2] - support_z)]),
                                    "pixels": int(tcm.sum()),
                                }
                            )
                            split_added += 1
                if split_added > 0:
                    continue
                # If split didn't break it (e.g., genuinely wide single flat-topped cover), keep if plausible
                if max(sz[0], sz[1]) > max_single_width:
                    continue
            raw.append(
                {
                    "camera": cname,
                    "xyz": 0.5 * (lo + hi),
                    "top_z": top_z,
                    "size": sz,
                    "pixels": npx,
                }
            )

    fuse_r = max(0.042, 0.72 * cover_width_m)
    raw.sort(key=lambda d: -d["pixels"])
    fused: list[dict[str, Any]] = []
    for d in raw:
        match = None
        best_dist = fuse_r
        for f in fused:
            dist = float(np.linalg.norm(d["xyz"][:2] - f["xyz"][:2]))
            if dist < best_dist:
                best_dist = dist
                match = f
        if match is None:
            fused.append(
                {
                    "xyz": d["xyz"].copy(),
                    "top_z": d["top_z"],
                    "size": d["size"].copy(),
                    "pixels": d["pixels"],
                    "views": {d["camera"]},
                }
            )
        else:
            match["views"].add(d["camera"])
            w1, w2 = match["pixels"], d["pixels"]
            match["xyz"] = (match["xyz"] * w1 + d["xyz"] * w2) / (w1 + w2)
            match["top_z"] = max(match["top_z"], d["top_z"])
            match["size"] = np.maximum(match["size"], d["size"])
            match["pixels"] = w1 + w2

    return [
        CoverDetection(
            xyz=f["xyz"],
            top_z=float(f["top_z"]),
            size=f["size"],
            pixels=int(f["pixels"]),
            views=tuple(sorted(f["views"])),
        )
        for f in fused
    ]


def _min_area_rect_xy(xy: np.ndarray) -> tuple[np.ndarray, tuple[float, float], float]:
    """Compute robust 2D minimum-area bounding rectangle of an XY point cloud.

    Returns (center_xy, (w0, w1), base_angle) where:
      - w0 is the extent along [cos(base_angle), sin(base_angle)]
      - w1 is the extent along [-sin(base_angle), cos(base_angle)] (base_angle + pi/2).
    """
    if len(xy) < 8:
        cen = np.mean(xy, axis=0)
        span = np.ptp(xy, axis=0)
        return cen, (float(span[0]), float(span[1])), 0.0
    try:
        hull_pts = xy[ConvexHull(xy).vertices]
    except QhullError:
        cen = np.mean(xy, axis=0)
        span = np.ptp(xy, axis=0)
        return cen, (float(span[0]), float(span[1])), 0.0

    edges = np.roll(hull_pts, -1, axis=0) - hull_pts
    best: tuple[float, float, np.ndarray, np.ndarray, np.ndarray] | None = None
    for edge in edges:
        if float(np.linalg.norm(edge)) < 1e-6:
            continue
        angle = float(np.arctan2(edge[1], edge[0]))
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s], [s, c]])
        rotated = xy @ rot
        lo, hi = np.quantile(rotated, [0.02, 0.98], axis=0)
        spans = hi - lo
        if float(np.min(spans)) < 0.006:
            continue
        area = float(spans[0] * spans[1])
        if best is None or area < best[0]:
            best = (area, angle, spans, 0.5 * (lo + hi), rot)

    if best is None:
        cen = np.median(xy, axis=0)
        span = np.quantile(xy, 0.98, axis=0) - np.quantile(xy, 0.02, axis=0)
        return cen, (float(span[0]), float(span[1])), 0.0

    _, angle, spans, mid_rot, rot = best
    center_xy = mid_rot @ rot.T
    return center_xy, (float(spans[0]), float(spans[1])), float(angle)


def canonical_grasp_yaw(angle: float) -> float:
    """Wrap any parallel-jaw gripper yaw modulo pi strictly into (-pi/2, +pi/2].

    A two-finger symmetric gripper is C2-invariant (yaw == yaw +/- pi), so bounding
    every grasp yaw inside (-pi/2, +pi/2] prevents multi-pick Panda wrist joint-7 windup.
    """
    return float(((angle + 0.5 * np.pi) % np.pi) - 0.5 * np.pi)


def _choose_c4_yaw(
    base_angle: float,
    spans: tuple[float, float],
    center_xy: np.ndarray,
    current_yaw: float,
    neighbor_xys: Sequence[np.ndarray],
    occluders: Sequence[StaticOccluder],
    jaw_open_half_m: float = 0.044,
) -> float:
    """Select optimal bounded grasp yaw aligning Panda jaws across the narrow boss axis and clear of obstacles.

    Under Panda top_down(yaw), local_Y (finger opening axis) lies along [sin(yaw), -cos(yaw)]
    (undirected line angle = yaw + pi/2). All returned candidates lie in (-pi/2, +pi/2].
    """
    w0, w1 = spans
    cur_canon = canonical_grasp_yaw(current_yaw)
    if max(w0, w1) > 1.25 * min(w0, w1):
        # Align jaw opening axis (yaw + pi/2) with the NARROW span axis:
        #   - if w0 <= w1 (narrow axis is base_angle): yaw = base_angle + pi/2 (mod pi)
        #   - if w1 < w0  (narrow axis is base_angle + pi/2): yaw = base_angle (mod pi)
        target_yaw_base = (base_angle + np.pi / 2.0) if (w0 <= w1) else base_angle
        cands = [canonical_grasp_yaw(target_yaw_base)]
    else:
        cands = [
            canonical_grasp_yaw(base_angle),
            canonical_grasp_yaw(base_angle + np.pi / 2.0),
        ]

    obstacles = [np.asarray(p[:2], float) for p in neighbor_xys]
    obstacles.extend(np.asarray(o.xyz[:2], float) for o in occluders)

    def _rot_cost(yaw: float) -> float:
        # Prefer minimal rotation from current yaw while mildly favoring central wrist posture (|yaw| small)
        return abs(yaw - cur_canon) + 0.15 * abs(yaw)

    if not obstacles:
        return float(min(cands, key=_rot_cost))

    obs_arr = np.asarray(obstacles, float)

    def _clearance_and_cost(yaw: float) -> tuple[float, float]:
        jaw_dir = np.array([np.sin(yaw), -np.cos(yaw)], float)
        p_plus = center_xy + jaw_open_half_m * jaw_dir
        p_minus = center_xy - jaw_open_half_m * jaw_dir
        d_plus = float(np.linalg.norm(obs_arr - p_plus, axis=1).min())
        d_minus = float(np.linalg.norm(obs_arr - p_minus, axis=1).min())
        return min(d_plus, d_minus), _rot_cost(yaw)

    scored = [(yaw, *_clearance_and_cost(yaw)) for yaw in cands]
    best_clear = max(s[1] for s in scored)
    safe = [s for s in scored if s[1] >= best_clear - 0.008 or s[1] >= 0.068]
    chosen = min(safe, key=lambda s: s[2])
    return float(chosen[0])


def measure_top_boss(
    obs: Observation,
    approx_xy: np.ndarray,
    support_z: float,
    robot_model: dict[str, Any] | None = None,
    neighbor_xys: Sequence[np.ndarray] = (),
    occluders: Sequence[StaticOccluder] = (),
    cover_height_m: float = 0.072,
    cover_width_m: float = 0.066,
) -> BossGeometry | None:
    """Measure live top-boss center, height, shoulder height, grasp Z, and C4/C2 yaw (Sim(3)-adaptive)."""
    approx_xy = np.asarray(approx_xy[:2], float)
    base_search_r = float(np.clip(0.76 * cover_width_m, 0.032, 0.085))
    search_r = base_search_r
    if neighbor_xys:
        min_nb = min(float(np.linalg.norm(np.asarray(n[:2], float) - approx_xy)) for n in neighbor_xys)
        search_r = float(np.clip(0.55 * min_nb, 0.024, base_search_r))

    cam_order = [c for c in ("wrist", "front") if c in obs.cameras]
    local_pts: np.ndarray | None = None
    best_cam_name: str | None = None
    best_cam_uv: np.ndarray | None = None

    z_upper = min(support_z + max(0.14, 1.85 * cover_height_m), float(obs.tcp[2]) - 0.030)
    z_min_cover = max(0.010, 0.25 * cover_height_m)
    if z_upper <= support_z + z_min_cover + 0.005:
        return None

    for cname in cam_order:
        cam = obs.cameras[cname]
        pts, uv = backproject(cam)
        if len(pts) == 0:
            continue
        dz = pts[:, 2] - support_z
        r_xy = np.linalg.norm(pts[:, :2] - approx_xy, axis=1)
        valid = np.isfinite(pts).all(axis=1) & (dz >= 0.010) & (pts[:, 2] <= z_upper) & (r_xy <= search_r)
        if valid.any() and robot_model is not None:
            try:
                idx = np.flatnonzero(valid)
                is_rob = mask_robot_points(pts[idx], obs, robot_model)
                valid[idx[is_rob]] = False
            except Exception:
                pass
        if int(valid.sum()) >= 20:
            local_pts = pts[valid]
            best_cam_name = cname
            best_cam_uv = uv[valid]
            break

    if local_pts is None or best_cam_name is None or best_cam_uv is None:
        return None

    z_top = float(np.percentile(local_pts[:, 2], 97))
    if (z_top - support_z) < z_min_cover:
        return None

    top_sel = (local_pts[:, 2] >= z_top - 0.0045) & (local_pts[:, 2] <= z_top + 0.004)
    if int(top_sel.sum()) < 10:
        top_sel = local_pts[:, 2] >= z_top - 0.008
    if int(top_sel.sum()) < 8:
        return None

    cam = obs.cameras[best_cam_name]
    tmask = np.zeros(cam.depth_m.shape, dtype=bool)
    tuv = best_cam_uv[top_sel]
    tmask[tuv[:, 1].astype(int), tuv[:, 0].astype(int)] = True
    labels, n_comp = ndimage.label(tmask)
    top_pts = local_pts[top_sel]
    if n_comp > 1:
        best_cpts = None
        best_cdist = float("inf")
        for lab in range(1, n_comp + 1):
            cm = labels == lab
            if int(cm.sum()) < 8:
                continue
            cpts, _ = backproject(cam, cm)
            if len(cpts) < 8:
                continue
            d = float(np.linalg.norm(cpts[:, :2].mean(axis=0) - approx_xy))
            if d < best_cdist:
                best_cdist = d
                best_cpts = cpts
        if best_cpts is not None:
            top_pts = best_cpts

    center_xy, spans, base_angle = _min_area_rect_xy(top_pts[:, :2])
    min_allowed_span = max(0.012, 0.22 * cover_width_m)
    max_allowed_span = max(0.095, 1.55 * cover_width_m)
    if min(spans) < min_allowed_span or max(spans) > max_allowed_span:
        return None
    z_top_refined = float(np.median(top_pts[:, 2]))

    boss_r = 0.5 * float(np.hypot(spans[0], spans[1])) + 0.003
    r_from_boss = np.linalg.norm(local_pts[:, :2] - center_xy, axis=1)
    shoulder_band = (
        (local_pts[:, 2] <= z_top_refined - 0.008)
        & (local_pts[:, 2] >= support_z + 0.012)
        & (r_from_boss >= max(0.016, 0.72 * boss_r))
    )

    shoulder_z: float | None = None
    is_stepped = False
    if int(shoulder_band.sum()) >= 20:
        cand_sh = float(np.percentile(local_pts[shoulder_band, 2], 85))
        step_drop = z_top_refined - cand_sh
        if 0.009 <= step_drop <= max(0.045, 0.60 * (z_top_refined - support_z)):
            shoulder_z = cand_sh
            is_stepped = True

    if is_stepped and shoulder_z is not None:
        grasp_z = 0.5 * (z_top_refined + shoulder_z)
        grasp_z = float(np.clip(grasp_z, shoulder_z + 0.005, z_top_refined - 0.007))
    else:
        grasp_z = float(z_top_refined - np.clip(0.22 * (z_top_refined - support_z), 0.009, 0.016))

    yaw = _choose_c4_yaw(
        base_angle=base_angle,
        spans=spans,
        center_xy=center_xy,
        current_yaw=float(obs.tcp[5]),
        neighbor_xys=neighbor_xys,
        occluders=occluders,
    )

    return BossGeometry(
        center_xy=center_xy,
        top_z=z_top_refined,
        shoulder_z=shoulder_z,
        grasp_z=grasp_z,
        boss_spans=spans,
        yaw_rad=yaw,
        is_stepped=is_stepped,
        points_count=int(len(top_pts)),
    )
