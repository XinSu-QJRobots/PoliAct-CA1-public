"""Support-plane estimation, 3D/2D grid dot detection, lattice fitting, and cross-phase registration."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from poliact.contracts import NeedObservation, Observation
from poliact.perception.geometry import backproject, depth_components, plane, project, unit
from poliact.perception.tool_frame import planar_similarity


@dataclass
class SupportPlane:
    center: np.ndarray
    normal: np.ndarray

    @property
    def z_m(self) -> float:
        return float(self.center[2])

    def height(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1:
            return float((pts - self.center) @ self.normal)
        return (pts - self.center) @ self.normal

    def point_at_height(self, xy: np.ndarray, h_m: float) -> np.ndarray:
        """Compute the 3D world point with horizontal (x, y) sitting at height h_m along support normal."""
        xy_arr = np.asarray(xy, dtype=float)
        n = self.normal
        nz = float(n[2]) if abs(float(n[2])) > 1e-6 else 1.0
        # Solve ( [x, y, z] - center ) . n = h_m  =>  z = center_z + (h_m - (x-cx)*nx - (y-cy)*ny) / nz
        z = float(self.center[2]) + (float(h_m) - (xy_arr[0] - self.center[0]) * n[0] - (xy_arr[1] - self.center[1]) * n[1]) / nz
        return np.array([xy_arr[0], xy_arr[1], z], dtype=float)


@dataclass
class BoardDot:
    rc: tuple[int, int]
    raw_center: np.ndarray
    fitted_xy: np.ndarray
    h_top: float
    z_top: float
    radius_m: float
    observed: bool = True
    top_px: np.ndarray = field(default_factory=lambda: np.empty((0, 2), dtype=int))
    base_rgb: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=float))
    base_lab: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=float))
    base_depth: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=float))
    rgb_median: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    lab_median: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))


@dataclass
class BoardGrid:
    support: SupportPlane
    dots: dict[tuple[int, int], BoardDot]
    n_rows: int
    n_cols: int
    spacing_m: float
    spacing_r_m: float
    spacing_c_m: float
    theta_rad: float
    origin_xy: np.ndarray
    R_grid: np.ndarray
    h_top_med: float
    z_top_med: float
    max_fit_residual_m: float
    inactive_lab_median: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    from_initial_frame: bool = True

    @property
    def dot_list(self) -> list[BoardDot]:
        return [self.dots[k] for k in sorted(self.dots.keys())]


def rgb_pixels_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert (N, 3) RGB uint8/float array to CIE Lab float array (L in [0,100], a/b centered at 0)."""
    arr = np.asarray(rgb, dtype=np.float32).reshape(-1, 3)
    if len(arr) == 0:
        return np.empty((0, 3), dtype=float)
    u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8).reshape(1, -1, 3)
    lab_u8 = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    # Rescale OpenCV 8-bit Lab ([0..255]) to standard CIE Lab scales: L in [0,100], a,b in [-128,127]
    return np.c_[lab_u8[:, 0] * (100.0 / 255.0), lab_u8[:, 1] - 128.0, lab_u8[:, 2] - 128.0]


def estimate_support_plane(obs: Observation, perception: Any = None) -> SupportPlane:
    """Estimate tabletop support plane using Perception with RANSAC fallback."""
    if perception is not None:
        try:
            sup = perception.estimate_support(obs)
            if sup is not None and "center" in sup and "normal" in sup:
                n = unit(np.asarray(sup["normal"], float))
                if n[2] < 0:
                    n = -n
                return SupportPlane(center=np.asarray(sup["center"], float), normal=n)
        except Exception:
            pass

    cam = obs.cameras.get("front") or next(iter(obs.cameras.values()))
    pts, _ = backproject(cam, stride=2)
    pts = pts[np.isfinite(pts).all(1)]
    if len(pts) < 50:
        raise NeedObservation("Insufficient depth points for support plane")
    z_lo, z_hi = np.quantile(pts[:, 2], [0.02, 0.55])
    low = pts[(pts[:, 2] >= z_lo - 0.01) & (pts[:, 2] <= z_hi + 0.02)]
    fit = plane(low if len(low) >= 40 else pts, tolerance=0.005, normal=[0.0, 0.0, 1.0])
    n = unit(np.asarray(fit["normal"], float))
    if n[2] < 0:
        n = -n
    return SupportPlane(center=np.asarray(fit["center"], float), normal=n)


def _extract_raised_candidates(obs: Observation, support: SupportPlane, camera_name: str) -> list[dict[str, Any]]:
    cam = obs.cameras.get(camera_name)
    if cam is None:
        return []
    pts, px = backproject(cam)
    if len(pts) == 0:
        return []
    h = support.height(pts)
    # Adaptive SNR-based raised threshold: ~3mm on clean depth, scales above table noise automatically
    table_band = h[np.isfinite(h) & (np.abs(h) < 0.012)]
    table_sigma = float(1.4826 * np.median(np.abs(table_band))) if len(table_band) >= 100 else 0.0005
    h_min = max(0.003, min(0.010, 3.2 * table_sigma))
    m = (h > h_min) & (h < 0.048) & np.isfinite(pts).all(1)
    if int(m.sum()) < 20:
        return []

    px_m = px[m]
    pts_m = pts[m]
    h_m = h[m]

    mask_img = np.zeros(cam.depth_m.shape, dtype=bool)
    mask_img[px_m[:, 1], px_m[:, 0]] = True

    idx_map = np.full(cam.depth_m.shape, -1, dtype=np.int32)
    idx_map[px_m[:, 1], px_m[:, 0]] = np.arange(len(pts_m), dtype=np.int32)

    comps = depth_components(cam, mask_img, jump_m=0.008)
    candidates: list[dict[str, Any]] = []
    for comp_mask in comps:
        ys, xs = np.where(comp_mask)
        if len(xs) < 10:
            continue
        idxs = idx_map[ys, xs]
        idxs = idxs[idxs >= 0]
        if len(idxs) < 10:
            continue
        cpts = pts_m[idxs]
        ch = h_m[idxs]
        cpx = px_m[idxs]

        h_top = float(np.quantile(ch, 0.92))
        top_mask = ch >= h_top - 0.003
        if int(top_mask.sum()) < 5:
            top_mask = np.ones(len(cpts), dtype=bool)
        tpts = cpts[top_mask]
        tpx = cpx[top_mask]

        span = tpts[:, :2].max(0) - tpts[:, :2].min(0)
        diam_max = float(max(span[0], span[1]))
        diam_min = float(min(span[0], span[1]))
        if diam_max > 0.11 or diam_min < 0.006 or diam_max / max(diam_min, 1e-6) > 2.5:
            continue

        xy_mid = 0.5 * (tpts[:, :2].min(0) + tpts[:, :2].max(0))
        z_top = float(np.median(tpts[:, 2]))
        rgb = cam.rgb[tpx[:, 1], tpx[:, 0]].astype(float)
        lab = rgb_pixels_to_lab(rgb)
        dep = cam.depth_m[tpx[:, 1], tpx[:, 0]].astype(float)
        candidates.append(
            {
                "center": np.array([xy_mid[0], xy_mid[1], z_top], dtype=float),
                "h_top": float(np.median(ch[top_mask])),
                "radius_m": 0.25 * (span[0] + span[1]),
                "n_px": int(len(tpx)),
                "top_px": tpx if camera_name == "front" else np.empty((0, 2), dtype=int),
                "base_rgb": rgb if camera_name == "front" else np.empty((0, 3), dtype=float),
                "base_lab": lab if camera_name == "front" else np.empty((0, 3), dtype=float),
                "base_depth": dep if camera_name == "front" else np.empty((0,), dtype=float),
                "rgb_median": np.median(rgb, axis=0) if len(rgb) else np.zeros(3, dtype=float),
                "lab_median": np.median(lab, axis=0) if len(lab) else np.zeros(3, dtype=float),
                "camera": camera_name,
            }
        )
    return candidates


def _extract_flat_candidates(obs: Observation, support: SupportPlane, camera_name: str = "front") -> list[dict[str, Any]]:
    """Fallback detector for flush/flat circular markers on the table surface."""
    cam = obs.cameras.get(camera_name)
    if cam is None:
        return []
    pts, px = backproject(cam)
    if len(pts) == 0:
        return []
    h = support.height(pts)
    on_table = (np.abs(h) < 0.008) & np.isfinite(pts).all(1)
    if int(on_table.sum()) < 200:
        return []

    H, W = cam.depth_m.shape
    table_mask = np.zeros((H, W), dtype=np.uint8)
    px_t = px[on_table]
    table_mask[px_t[:, 1], px_t[:, 0]] = 255

    lab_img = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    blur = cv2.GaussianBlur(lab_img, (21, 21), 0)
    diff = np.linalg.norm(lab_img - blur, axis=2)
    diff[table_mask == 0] = 0.0
    vals = diff[table_mask > 0]
    thresh = max(12.0, float(np.quantile(vals, 0.90)))
    blob_mask = ((diff > thresh) & (table_mask > 0)).astype(np.uint8) * 255
    blob_mask = cv2.morphologyEx(blob_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    idx_map = np.full((H, W), -1, dtype=np.int32)
    idx_map[px_t[:, 1], px_t[:, 0]] = np.arange(len(px_t), dtype=np.int32)
    pts_t = pts[on_table]

    n_labels, labels = cv2.connectedComponents(blob_mask)
    candidates: list[dict[str, Any]] = []
    for lbl in range(1, n_labels):
        ys, xs = np.where(labels == lbl)
        if len(xs) < 10:
            continue
        idxs = idx_map[ys, xs]
        idxs = idxs[idxs >= 0]
        if len(idxs) < 10:
            continue
        cpts = pts_t[idxs]
        span = cpts[:, :2].max(0) - cpts[:, :2].min(0)
        diam_max = float(max(span[0], span[1]))
        diam_min = float(min(span[0], span[1]))
        if diam_max > 0.09 or diam_min < 0.008 or diam_max / max(diam_min, 1e-6) > 2.2:
            continue
        xy_mid = 0.5 * (cpts[:, :2].min(0) + cpts[:, :2].max(0))
        z_top = float(np.median(cpts[:, 2]))
        cpx = np.c_[xs, ys]
        rgb = cam.rgb[ys, xs].astype(float)
        lab = rgb_pixels_to_lab(rgb)
        dep = cam.depth_m[ys, xs].astype(float)
        candidates.append(
            {
                "center": np.array([xy_mid[0], xy_mid[1], z_top], dtype=float),
                "h_top": float(np.median(support.height(cpts))),
                "radius_m": 0.25 * (span[0] + span[1]),
                "n_px": int(len(xs)),
                "top_px": cpx if camera_name == "front" else np.empty((0, 2), dtype=int),
                "base_rgb": rgb if camera_name == "front" else np.empty((0, 3), dtype=float),
                "base_lab": lab if camera_name == "front" else np.empty((0, 3), dtype=float),
                "base_depth": dep if camera_name == "front" else np.empty((0,), dtype=float),
                "rgb_median": np.median(rgb, axis=0),
                "lab_median": np.median(lab, axis=0),
                "camera": camera_name,
            }
        )
    return candidates


def _filter_dominant_dot_population(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the largest geometrically consistent population of equal-height, equal-radius dots."""
    if len(candidates) <= 4:
        return candidates
    hs = np.array([c["h_top"] for c in candidates], dtype=float)
    rs = np.array([c["radius_m"] for c in candidates], dtype=float)

    best_inliers = np.ones(len(candidates), dtype=bool)
    best_count = 0
    for i in range(len(candidates)):
        inliers = (np.abs(hs - hs[i]) <= 0.007) & (rs >= 0.55 * rs[i]) & (rs <= 1.75 * rs[i])
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers
    filtered = [c for c, ok in zip(candidates, best_inliers) if ok]
    return filtered if len(filtered) >= 4 else candidates


def _attach_front_mask(
    obs: Observation, center_xyz: np.ndarray, radius_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project a 3D dot center into front camera to get a clean pixel patch if observed via wrist or completed."""
    cam = obs.cameras.get("front")
    empty_i = np.empty((0, 2), dtype=int)
    empty_3 = np.empty((0, 3), dtype=float)
    empty_1 = np.empty((0,), dtype=float)
    if cam is None:
        return empty_i, empty_3, empty_3, empty_1
    uv, valid = project(cam, center_xyz[None, :])
    if not valid[0]:
        return empty_i, empty_3, empty_3, empty_1
    u0, v0 = int(round(uv[0, 0])), int(round(uv[0, 1]))
    H, W = cam.depth_m.shape
    if not (2 <= u0 < W - 2 and 2 <= v0 < H - 2):
        return empty_i, empty_3, empty_3, empty_1
    pt_cam = np.linalg.inv(cam.camera_to_world) @ np.r_[center_xyz, 1.0]
    r_px = int(np.clip(round(0.65 * radius_m * cam.intrinsics[0, 0] / max(pt_cam[2], 0.1)), 2, 6))
    xs, ys = np.meshgrid(
        np.arange(max(0, u0 - r_px), min(W, u0 + r_px + 1)),
        np.arange(max(0, v0 - r_px), min(H, v0 + r_px + 1)),
    )
    xs, ys = xs.ravel(), ys.ravel()
    keep = (xs - u0) ** 2 + (ys - v0) ** 2 <= r_px ** 2
    px = np.c_[xs[keep], ys[keep]].astype(int)
    rgb = cam.rgb[px[:, 1], px[:, 0]].astype(float)
    lab = rgb_pixels_to_lab(rgb)
    dep = cam.depth_m[px[:, 1], px[:, 0]].astype(float)
    return px, rgb, lab, dep


def _circular_phase(coords: np.ndarray, period: float) -> float:
    phi = 2.0 * np.pi * (coords / max(period, 1e-6))
    return (float(np.arctan2(np.mean(np.sin(phi)), np.mean(np.cos(phi)))) / (2.0 * np.pi)) * period


def _fit_orthogonal_lattice(
    rc_arr: np.ndarray, xy_arr: np.ndarray, spacing_r: float, spacing_c: float
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Fit 2D rigid+scale lattice (isotropic via planar_similarity, or orthogonal-anisotropic if dx != dy)."""
    ratio = spacing_r / max(spacing_c, 1e-6)
    if 0.90 <= ratio <= 1.11:
        s_nom = 0.5 * (spacing_r + spacing_c)
        reg = planar_similarity(rc_arr * s_nom, xy_arr, max_residual_m=max(0.035, 0.45 * s_nom))
        R_grid = np.asarray(reg["rotation_xy"], dtype=float)
        s_fit = float(reg["scale"]) * s_nom
        origin = np.asarray(reg["translation_xy_m"], dtype=float)
        fitted = s_fit * (rc_arr @ R_grid) + origin
        return R_grid, s_fit, s_fit, origin, fitted

    # Anisotropic rectangular lattice: normalize by (spacing_r, spacing_c) to fit rotation, then solve exact per-axis scales
    scaled = np.c_[rc_arr[:, 0] * spacing_r, rc_arr[:, 1] * spacing_c]
    reg = planar_similarity(scaled, xy_arr, max_residual_m=max(0.04, 0.45 * max(spacing_r, spacing_c)))
    R_grid = np.asarray(reg["rotation_xy"], dtype=float)
    # Project xy_arr onto basis rows R_grid[0], R_grid[1] and solve 1D linear least squares per axis
    proj = xy_arr @ R_grid.T
    sr_fit = float(np.polyfit(rc_arr[:, 0], proj[:, 0], 1)[0]) if np.ptp(rc_arr[:, 0]) > 0 else spacing_r
    sc_fit = float(np.polyfit(rc_arr[:, 1], proj[:, 1], 1)[0]) if np.ptp(rc_arr[:, 1]) > 0 else spacing_c
    sr_fit = abs(sr_fit) if abs(sr_fit) > 1e-4 else spacing_r
    sc_fit = abs(sc_fit) if abs(sc_fit) > 1e-4 else spacing_c
    pred_no_t = np.c_[rc_arr[:, 0] * sr_fit, rc_arr[:, 1] * sc_fit] @ R_grid
    origin = np.mean(xy_arr - pred_no_t, axis=0)
    fitted = pred_no_t + origin
    return R_grid, sr_fit, sc_fit, origin, fitted


def detect_board_grid(obs: Observation, perception: Any = None, support: SupportPlane | None = None) -> BoardGrid:
    """Detect the dot grid in calibrated 3D and fit an exact 2D regular lattice (isotropic or anisotropic)."""
    sup = support or estimate_support_plane(obs, perception)

    cands = _extract_raised_candidates(obs, sup, "front")
    cands = _filter_dominant_dot_population(cands)

    # Augment from wrist camera if wrist sees any additional dots near board height (e.g. front edge truncation)
    if "wrist" in obs.cameras and len(cands) >= 3:
        wcands = _extract_raised_candidates(obs, sup, "wrist")
        if wcands:
            med_h = float(np.median([c["h_top"] for c in cands]))
            med_r = float(np.median([c["radius_m"] for c in cands]))
            f_xy = np.array([c["center"][:2] for c in cands], dtype=float)
            dmat = np.linalg.norm(f_xy[:, None, :] - f_xy[None, :, :], axis=-1)
            np.fill_diagonal(dmat, np.inf)
            nn = float(np.median(dmat.min(axis=1))) if len(f_xy) >= 2 else 0.06
            for wc in wcands:
                if abs(wc["h_top"] - med_h) > 0.008 or not (0.5 * med_r <= wc["radius_m"] <= 1.8 * med_r):
                    continue
                if float(np.min(np.linalg.norm(f_xy - wc["center"][:2], axis=1))) > 0.45 * nn:
                    px, rgb, lab, dep = _attach_front_mask(obs, wc["center"], wc["radius_m"])
                    wc["top_px"] = px
                    wc["base_rgb"] = rgb
                    wc["base_lab"] = lab
                    wc["base_depth"] = dep
                    cands.append(wc)
                    f_xy = np.vstack([f_xy, wc["center"][:2]])

    if len(cands) < 4:
        flat_cands = _extract_flat_candidates(obs, sup, "front")
        flat_cands = _filter_dominant_dot_population(flat_cands)
        if len(flat_cands) >= 4:
            cands = flat_cands

    if len(cands) < 4:
        raise NeedObservation(f"Insufficient board dots detected ({len(cands)})")

    xy = np.array([c["center"][:2] for c in cands], dtype=float)
    dmat = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)
    nn_dists = dmat.min(axis=1)
    nn_med = float(np.median(nn_dists))

    valid_member = nn_dists <= 1.55 * nn_med
    if int(valid_member.sum()) >= 4:
        cands = [c for c, ok in zip(cands, valid_member) if ok]
        xy = xy[valid_member]
        dmat = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
        np.fill_diagonal(dmat, np.inf)
        nn_med = float(np.median(dmat.min(axis=1)))

    # Collect local neighbor vectors (generous upper bound 1.65*nn_med supports moderate anisotropic dx != dy)
    vecs = []
    for i in range(len(xy)):
        # Take up to 4 closest neighbors within [0.72*nn_med, 1.65*nn_med]
        order = np.argsort(dmat[i])
        for j in order[:4]:
            if 0.72 * nn_med <= dmat[i, j] <= 1.65 * nn_med:
                vecs.append(xy[j] - xy[i])
    if len(vecs) < 4:
        raise NeedObservation("Detected dots do not form a coherent 2D lattice")
    vecs_arr = np.asarray(vecs, dtype=float)
    # Keep axial neighbors (reject diagonal vectors near 45 deg when anisotropic range extends > 1.35*nn_med)
    # First get principal angle from shortest neighbors [0.72, 1.28]*nn_med
    short_m = np.linalg.norm(vecs_arr, axis=1) <= 1.28 * nn_med
    ang_vecs = vecs_arr[short_m] if int(short_m.sum()) >= 4 else vecs_arr
    angles = np.arctan2(ang_vecs[:, 1], ang_vecs[:, 0])
    theta = 0.25 * float(np.arctan2(np.mean(np.sin(4.0 * angles)), np.mean(np.cos(4.0 * angles))))

    e1 = np.array([np.cos(theta), np.sin(theta)], dtype=float)
    e2 = np.array([-np.sin(theta), np.cos(theta)], dtype=float)

    # Separate row-axis and col-axis spacings (handles both isotropic dx==dy and anisotropic dx!=dy)
    proj1 = np.abs(vecs_arr @ e1)
    proj2 = np.abs(vecs_arr @ e2)
    lens = np.linalg.norm(vecs_arr, axis=1)
    along_1 = (proj1 > 0.85 * lens) & (proj2 < 0.30 * lens)
    along_2 = (proj2 > 0.85 * lens) & (proj1 < 0.30 * lens)
    spacing_r = float(np.median(lens[along_1])) if int(along_1.sum()) >= 2 else nn_med
    spacing_c = float(np.median(lens[along_2])) if int(along_2.sum()) >= 2 else nn_med
    if abs(spacing_r - spacing_c) / max(spacing_r, spacing_c) < 0.08:
        s_avg = 0.5 * (spacing_r + spacing_c)
        spacing_r = spacing_c = s_avg

    u = xy @ e1
    v = xy @ e2
    u_phase = _circular_phase(u, spacing_r)
    v_phase = _circular_phase(v, spacing_c)
    r_raw = np.round((u - u_phase) / spacing_r).astype(int)
    c_raw = np.round((v - v_phase) / spacing_c).astype(int)
    r_idx = r_raw - int(r_raw.min())
    c_idx = c_raw - int(c_raw.min())

    best_by_rc: dict[tuple[int, int], tuple[dict[str, Any], np.ndarray]] = {}
    for i, cand in enumerate(cands):
        key = (int(r_idx[i]), int(c_idx[i]))
        if key not in best_by_rc or cand["n_px"] > best_by_rc[key][0]["n_px"]:
            best_by_rc[key] = (cand, xy[i])

    rc_keys = sorted(best_by_rc.keys())
    rc_arr = np.array(rc_keys, dtype=float)
    xy_arr = np.array([best_by_rc[k][1] for k in rc_keys], dtype=float)

    R_grid, sr_fit, sc_fit, origin_xy, fitted_all = _fit_orthogonal_lattice(rc_arr, xy_arr, spacing_r, spacing_c)
    fit_errs = np.linalg.norm(fitted_all - xy_arr, axis=1)
    spacing_min = min(sr_fit, sc_fit)

    # Reject gross lattice outliers and refit cleanly
    inlier_mask = fit_errs <= max(0.010, 0.22 * spacing_min)
    if int(inlier_mask.sum()) >= 4 and not bool(inlier_mask.all()):
        rc_keys = [k for k, ok in zip(rc_keys, inlier_mask) if ok]
        rc_arr = rc_arr[inlier_mask]
        xy_arr = xy_arr[inlier_mask]
        R_grid, sr_fit, sc_fit, origin_xy, fitted_all = _fit_orthogonal_lattice(rc_arr, xy_arr, sr_fit, sc_fit)
        fit_errs = np.linalg.norm(fitted_all - xy_arr, axis=1)
        spacing_min = min(sr_fit, sc_fit)

    if len(fit_errs) == 0 or float(fit_errs.max()) > max(0.014, 0.22 * spacing_min):
        raise NeedObservation(f"Lattice residual too large ({float(fit_errs.max()):.4f}m)")

    r_min = min(k[0] for k in rc_keys)
    c_min = min(k[1] for k in rc_keys)
    if r_min != 0 or c_min != 0:
        origin_xy = origin_xy + np.array([r_min * sr_fit, c_min * sc_fit], dtype=float) @ R_grid
        rc_keys = [(r - r_min, c - c_min) for r, c in rc_keys]
        best_by_rc = {(r - r_min, c - c_min): v for (r, c), v in best_by_rc.items()}

    n_rows = max(k[0] for k in rc_keys) + 1
    n_cols = max(k[1] for k in rc_keys) + 1
    h_top_med = float(np.median([best_by_rc[k][0]["h_top"] for k in rc_keys]))
    z_top_med = float(np.median([best_by_rc[k][0]["center"][2] for k in rc_keys]))
    r_med = float(np.median([best_by_rc[k][0]["radius_m"] for k in rc_keys]))

    dots: dict[tuple[int, int], BoardDot] = {}
    for idx, rc in enumerate(rc_keys):
        cand = best_by_rc[rc][0]
        dots[rc] = BoardDot(
            rc=rc,
            raw_center=cand["center"].copy(),
            fitted_xy=fitted_all[idx].copy(),
            h_top=float(cand["h_top"]),
            z_top=float(cand["center"][2]),
            radius_m=float(cand["radius_m"]),
            observed=True,
            top_px=cand["top_px"],
            base_rgb=cand["base_rgb"],
            base_lab=cand["base_lab"],
            base_depth=cand["base_depth"],
            rgb_median=cand["rgb_median"],
            lab_median=cand["lab_median"],
        )

    # Complete missing/occluded lattice nodes if at least 70% of grid is directly observed
    if len(dots) >= max(4, int(0.70 * n_rows * n_cols)):
        for r in range(n_rows):
            for c in range(n_cols):
                if (r, c) not in dots:
                    fxy = np.array([r * sr_fit, c * sc_fit], dtype=float) @ R_grid + origin_xy
                    center = sup.point_at_height(fxy, h_top_med)
                    px, rgb, lab, dep = _attach_front_mask(obs, center, r_med)
                    dots[(r, c)] = BoardDot(
                        rc=(r, c),
                        raw_center=center,
                        fitted_xy=fxy,
                        h_top=h_top_med,
                        z_top=float(center[2]),
                        radius_m=r_med,
                        observed=False,
                        top_px=px,
                        base_rgb=rgb,
                        base_lab=lab,
                        base_depth=dep,
                        rgb_median=np.median(rgb, axis=0) if len(rgb) else np.zeros(3, dtype=float),
                        lab_median=np.median(lab, axis=0) if len(lab) else np.zeros(3, dtype=float),
                    )

    obs_labs = np.array([d.lab_median for d in dots.values() if d.observed and len(d.base_lab)], dtype=float)
    inactive_lab_med = np.median(obs_labs, axis=0) if len(obs_labs) else np.zeros(3, dtype=float)

    theta_fit = float(np.arctan2(R_grid[0, 1], R_grid[0, 0]))
    return BoardGrid(
        support=sup,
        dots=dots,
        n_rows=n_rows,
        n_cols=n_cols,
        spacing_m=0.5 * (sr_fit + sc_fit),
        spacing_r_m=sr_fit,
        spacing_c_m=sc_fit,
        theta_rad=theta_fit,
        origin_xy=origin_xy,
        R_grid=R_grid,
        h_top_med=h_top_med,
        z_top_med=z_top_med,
        max_fit_residual_m=float(fit_errs.max()) if len(fit_errs) else 0.0,
        inactive_lab_median=inactive_lab_med,
    )


def detect_board_grid_multiframe(
    frames: list[Observation], perception: Any = None, support: SupportPlane | None = None
) -> tuple[BoardGrid, int]:
    """Try frame 0 first, falling back to additional frames if frame 0 is occluded/incomplete."""
    if not frames:
        raise NeedObservation("No observations available for board detection")
    n = len(frames)
    probe_indices = [0]
    for frac in (0.15, 0.5, 0.85, 1.0):
        idx = min(n - 1, int(round(frac * (n - 1))))
        if idx not in probe_indices:
            probe_indices.append(idx)

    best_grid: BoardGrid | None = None
    best_idx = 0
    best_obs_count = -1
    last_err: Exception | None = None
    for idx in probe_indices:
        try:
            sup = support if idx == 0 else estimate_support_plane(frames[idx], perception)
            grid = detect_board_grid(frames[idx], perception, sup)
            grid.from_initial_frame = idx == 0
            obs_cnt = sum(1 for d in grid.dots.values() if d.observed)
            # Prefer frame 0 whenever it observes >=75% of the lattice (clean pre-drawing color baseline;
            # later frames contain dynamically activated trail dots that must not overwrite baseline RGB/Lab).
            if idx == 0 and obs_cnt >= max(4, int(0.75 * grid.n_rows * grid.n_cols)):
                return grid, 0
            if obs_cnt > best_obs_count:
                best_grid = grid
                best_idx = idx
                best_obs_count = obs_cnt
        except NeedObservation as exc:
            last_err = exc
    if best_grid is None:
        raise last_err or NeedObservation("Board grid detection failed across candidate frames")
    return best_grid, best_idx


def _rotate_rc(rc: tuple[int, int], k: int, n_rows: int, n_cols: int) -> tuple[int, int]:
    r, c = rc
    nr, nc = n_rows, n_cols
    for _ in range(k % 4):
        r, c = c, nr - 1 - r
        nr, nc = nc, nr
    return (r, c)


def _wrap_angle(rad: float) -> float:
    return float((rad + np.pi) % (2.0 * np.pi) - np.pi)


def _eval_registration_candidate(
    demo_grid: BoardGrid,
    exec_grid: BoardGrid,
    k: int,
    dr: int,
    dc: int,
) -> dict[str, Any] | None:
    src_pts = []
    dst_pts = []
    rc_map: dict[tuple[int, int], tuple[int, int]] = {}
    chroma_diffs = []
    for rc_d, dot_d in demo_grid.dots.items():
        r_rot, c_rot = _rotate_rc(rc_d, k, demo_grid.n_rows, demo_grid.n_cols)
        rc_e = (r_rot + dr, c_rot + dc)
        if rc_e in exec_grid.dots:
            dot_e = exec_grid.dots[rc_e]
            rc_map[rc_d] = rc_e
            if dot_d.observed and dot_e.observed:
                src_pts.append(dot_d.fitted_xy)
                dst_pts.append(dot_e.fitted_xy)
                if len(dot_d.base_lab) and len(dot_e.base_lab):
                    # Compare Lab (a, b) chroma channels only (immune to specular glare / brightness)
                    chroma_diffs.append(float(np.linalg.norm(dot_d.lab_median[1:] - dot_e.lab_median[1:])))
    if len(src_pts) < 3:
        return None
    try:
        reg = planar_similarity(
            np.asarray(src_pts, dtype=float),
            np.asarray(dst_pts, dtype=float),
            max_residual_m=max(0.012, 0.20 * exec_grid.spacing_m),
        )
    except NeedObservation:
        return None
    rot = np.asarray(reg["rotation_xy"], dtype=float)
    angle_rad = _wrap_angle(float(np.arctan2(rot[0, 1], rot[0, 0])))
    return {
        "k": k,
        "offset_rc": (dr, dc),
        "registration": reg,
        "rc_map": rc_map,
        "angle_rad": angle_rad,
        "abs_angle_rad": abs(angle_rad),
        "mean_chroma_diff": float(np.mean(chroma_diffs)) if chroma_diffs else 0.0,
        "n_matched": len(src_pts),
    }


def register_boards(demo_grid: BoardGrid, exec_grid: BoardGrid) -> dict[str, Any]:
    """Register demonstration and execution boards via 2D similarity, supporting C4 symmetry and partial occlusion."""
    candidates: list[dict[str, Any]] = []

    # 1. Exact lattice shape matches first
    for k in range(4):
        rot_rows, rot_cols = (demo_grid.n_rows, demo_grid.n_cols) if (k % 2 == 0) else (demo_grid.n_cols, demo_grid.n_rows)
        if (rot_rows, rot_cols) == (exec_grid.n_rows, exec_grid.n_cols):
            cand = _eval_registration_candidate(demo_grid, exec_grid, k, 0, 0)
            if cand is not None:
                candidates.append(cand)

    # 2. Partial/sub-grid fallback if an outer row or column was truncated/occluded in one phase
    if not candidates:
        for k in range(4):
            rot_rows, rot_cols = (demo_grid.n_rows, demo_grid.n_cols) if (k % 2 == 0) else (demo_grid.n_cols, demo_grid.n_rows)
            if abs(rot_rows - exec_grid.n_rows) > 2 or abs(rot_cols - exec_grid.n_cols) > 2:
                continue
            r_lo, r_hi = min(0, exec_grid.n_rows - rot_rows), max(0, exec_grid.n_rows - rot_rows)
            c_lo, c_hi = min(0, exec_grid.n_cols - rot_cols), max(0, exec_grid.n_cols - rot_cols)
            for dr in range(r_lo, r_hi + 1):
                for dc in range(c_lo, c_hi + 1):
                    cand = _eval_registration_candidate(demo_grid, exec_grid, k, dr, dc)
                    if cand is not None:
                        candidates.append(cand)

    if not candidates:
        raise NeedObservation(
            f"Unable to register demo grid ({demo_grid.n_rows}x{demo_grid.n_cols}) to exec grid ({exec_grid.n_rows}x{exec_grid.n_cols})"
        )

    # Prefer maximum overlap count first
    max_matched = max(c["n_matched"] for c in candidates)
    top_cands = [c for c in candidates if c["n_matched"] >= max_matched - 1]

    # Cardinality-invariant chromatic landmark check: max chroma outlier from board median (O(1) in N)
    demo_ab = np.array([d.lab_median[1:] for d in demo_grid.dots.values() if d.observed and len(d.base_lab)], dtype=float)
    exec_ab = np.array([d.lab_median[1:] for d in exec_grid.dots.values() if d.observed and len(d.base_lab)], dtype=float)
    demo_dev = float(np.max(np.linalg.norm(demo_ab - np.median(demo_ab, axis=0), axis=1))) if len(demo_ab) >= 4 else 0.0
    exec_dev = float(np.max(np.linalg.norm(exec_ab - np.median(exec_ab, axis=0), axis=1))) if len(exec_ab) >= 4 else 0.0

    # Only use chromatic cue to break C4 symmetry when BOTH grids come from initial pre-drawing frames
    # and BOTH contain genuine chromatic landmark outliers (never align mid-drawing trail colors!).
    if demo_grid.from_initial_frame and exec_grid.from_initial_frame and demo_dev > 24.0 and exec_dev > 24.0:
        best = min(top_cands, key=lambda c: (-c["n_matched"], c["mean_chroma_diff"], c["abs_angle_rad"]))
    else:
        best = min(top_cands, key=lambda c: (-c["n_matched"], c["abs_angle_rad"], c["registration"]["max_residual_m"]))

    return best


def transform_xy(xy: np.ndarray, registration: dict[str, Any]) -> np.ndarray:
    """Apply planar_similarity registration to 2D point(s)."""
    pts = np.asarray(xy, dtype=float)
    rot = np.asarray(registration["rotation_xy"], dtype=float)
    scale = float(registration["scale"])
    shift = np.asarray(registration["translation_xy_m"], dtype=float)
    if pts.ndim == 1:
        return scale * (pts[:2] @ rot) + shift
    return scale * (pts[:, :2] @ rot) + shift
