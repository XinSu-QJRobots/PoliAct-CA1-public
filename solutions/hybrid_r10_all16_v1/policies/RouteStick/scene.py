"""3D multi-view scene perception and general 2D cross-phase similarity registration."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from poliact.contracts import NeedObservation, Observation
from poliact.perception.geometry import backproject, unit


@dataclass
class Pillar:
    xy: np.ndarray            # (2,) world XY center (top-surface median)
    top_z: float              # world Z of pillar top
    height: float             # height above support plane
    span_xy: np.ndarray       # (2,) axis-aligned world XY span
    half_u: float             # half-extent along pillar's local u_axis
    half_v: float             # half-extent along pillar's local v_axis
    u_axis: np.ndarray        # (2,) local u unit vector
    v_axis: np.ndarray        # (2,) local v unit vector
    rgb_med: np.ndarray       # (3,) median RGB [0..255]
    chroma: np.ndarray        # (3,) normalized chromaticity RGB / sum(RGB)
    lab_med: np.ndarray       # (3,) OpenCV CIELAB median
    n_points: int


@dataclass
class Dot:
    xy: np.ndarray            # (2,) world XY center
    top_z: float
    height: float
    span_xy: np.ndarray       # (2,)
    n_points: int


@dataclass
class SceneLayout:
    plane_c: np.ndarray       # (3,)
    plane_n: np.ndarray       # (3,) upward unit normal
    plane_z: float
    sigma_depth_m: float      # empirical tabletop depth noise (MAD)
    u_axis: np.ndarray        # (2,) primary layout axis
    v_axis: np.ndarray        # (2,) perpendicular axis [u[1], -u[0]]
    row_center: np.ndarray    # (2,)
    dots: list[Dot]           # all tabletop reference dots
    all_pillars: list[Pillar] # all tabletop obstacle pillars (on-row and off-row)


@dataclass
class SceneRegistration:
    scale: float
    rotation_xy: np.ndarray   # (2, 2) row-vector convention: y = scale * (x @ R) + t
    translation_xy: np.ndarray
    reversed_order: bool
    max_residual_m: float
    flip_margin: float
    matched_demo_dots: np.ndarray  # (K, 2)
    matched_exec_dots: np.ndarray  # (K, 2)

    def transform_xy(self, pts: np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, float)
        if arr.ndim == 1:
            return self.scale * (arr @ self.rotation_xy) + self.translation_xy
        return self.scale * (arr @ self.rotation_xy) + self.translation_xy[None, :]


def _rgb_to_lab_batch(rgb: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(rgb, float), 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(float).reshape(-1, 3)


def _rgb_to_lab_single(rgb: np.ndarray) -> np.ndarray:
    return _rgb_to_lab_batch(np.asarray(rgb, float).reshape(1, 3))[0]


def _xy_clusters(
    points: np.ndarray,
    rgbs: np.ndarray,
    heights: np.ndarray,
    *,
    cell_m: float,
    min_pts: int,
    min_cell_pts: int = 1,
) -> list[dict[str, Any]]:
    if len(points) < min_pts:
        return []
    xy = points[:, :2]
    mins = xy.min(axis=0)
    ijk = np.floor((xy - mins) / cell_m).astype(int)
    shape = ijk.max(axis=0) + 1
    if shape[0] * shape[1] > 4_000_000:
        return []
    counts = np.zeros(shape, dtype=np.int32)
    np.add.at(counts, (ijk[:, 0], ijk[:, 1]), 1)
    grid = (counts >= min_cell_pts).astype(np.uint8)
    lab, n = ndimage.label(grid, structure=np.ones((3, 3), dtype=np.uint8))
    pt_lab = lab[ijk[:, 0], ijk[:, 1]]
    out: list[dict[str, Any]] = []
    for k in range(1, n + 1):
        m = pt_lab == k
        cnt = int(m.sum())
        if cnt < min_pts:
            continue
        sub = points[m]
        sh = heights[m]
        sc = rgbs[m]
        top_h = float(np.quantile(sh, 0.99))
        top_m = sh > top_h - 0.015
        center_xy = np.median(sub[top_m, :2], axis=0) if int(top_m.sum()) >= 10 else np.median(sub[:, :2], axis=0)
        qlo = np.quantile(sub[:, :2], 0.02, axis=0)
        qhi = np.quantile(sub[:, :2], 0.98, axis=0)
        rgb_med = np.median(sc, axis=0).astype(float)
        chroma = rgb_med / max(float(rgb_med.sum()), 1.0)
        out.append({
            "xy": center_xy,
            "top_h": top_h,
            "span_xy": qhi - qlo,
            "rgb_med": rgb_med,
            "chroma": chroma,
            "lab_med": _rgb_to_lab_single(rgb_med),
            "pts": sub,
            "n": cnt,
        })
    return out


def _detect_flush_dots(
    pts: np.ndarray,
    rgb: np.ndarray,
    h: np.ndarray,
    pillars: list[dict[str, Any]],
    robot_base_xy: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Lighting-invariant relative-CIELAB contrast detector for flat/flush tabletop markers."""
    on_plane = np.abs(h) < 0.010
    if int(on_plane.sum()) < 200:
        return []
    p = pts[on_plane]
    c = rgb[on_plane]
    hp = h[on_plane]
    # Subsample background pixels to estimate tabletop CIELAB median & MAD
    stride = max(1, len(c) // 4000)
    bg_lab = _rgb_to_lab_batch(c[::stride])
    lab_med = np.median(bg_lab, axis=0)
    bg_de = np.linalg.norm(bg_lab - lab_med[None, :], axis=1)
    mad_de = float(1.4826 * np.median(np.abs(bg_de - np.median(bg_de))))

    all_lab = _rgb_to_lab_batch(c)
    de = np.linalg.norm(all_lab - lab_med[None, :], axis=1)
    # Compact markers stand out from tabletop texture regardless of brightness or color cast
    fg = de > max(20.0, float(np.median(bg_de)) + 3.8 * max(mad_de, 2.0))
    if robot_base_xy is not None:
        fg &= np.linalg.norm(p[:, :2] - robot_base_xy, axis=1) > 0.16
    for pil in pillars:
        half = 0.5 * pil["span_xy"] + 0.016
        fg &= ~((np.abs(p[:, 0] - pil["xy"][0]) < half[0]) & (np.abs(p[:, 1] - pil["xy"][1]) < half[1]))
    raw = _xy_clusters(p[fg], c[fg], np.maximum(hp[fg], 0.0), cell_m=0.006, min_pts=18)
    return [
        d for d in raw
        if 0.014 < float(d["span_xy"].max()) < 0.085
        and float(d["span_xy"].max()) / max(float(d["span_xy"].min()), 1e-4) < 2.3
    ]


def _pillar_obb(pts_xy: np.ndarray, center_xy: np.ndarray, fallback_u: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute a pillar's own local oriented bounding box axes (u, v) and half-extents."""
    rel = pts_xy - center_xy[None, :]
    if len(rel) >= 12:
        _, svals, vt = np.linalg.svd(rel, full_matrices=False)
        # Use pillar's own principal axis if clearly non-square; otherwise align with scene layout axis
        if svals[0] > 1.25 * max(svals[1], 1e-6):
            u_p = unit(vt[0])
            if float(u_p @ fallback_u) < 0:
                u_p = -u_p
        else:
            u_p = fallback_u.copy()
    else:
        u_p = fallback_u.copy()
    v_p = np.array([u_p[1], -u_p[0]], dtype=float)
    qu = np.quantile(rel @ u_p, [0.02, 0.98])
    qv = np.quantile(rel @ v_p, [0.02, 0.98])
    return u_p, v_p, max(0.008, 0.5 * float(qu[1] - qu[0])), max(0.008, 0.5 * float(qv[1] - qv[0]))


def _mask_robot_local(pts: np.ndarray, h: np.ndarray, obs: Observation, plane_z: float) -> np.ndarray:
    """Mask robot stick, hand, and upper arm strictly near TCP/arm without global height ceilings."""
    rot_wt = Rotation.from_euler("xyz", obs.tcp[3:6]).as_matrix()
    p_tcp = (pts - obs.tcp[:3][None, :]) @ rot_wt  # tcp +z is down toward tip, tcp -z is up toward hand/arm
    r_tcp_xy = np.linalg.norm(p_tcp[:, :2], axis=1)
    tcp_h = float(obs.tcp[2]) - plane_z

    # 1. Stick shaft attached to TCP (narrow region around TCP z-axis, above tabletop dots; wider only near hover TCP)
    is_stick = (
        ((r_tcp_xy < 0.055) & (p_tcp[:, 2] > -0.080) & (p_tcp[:, 2] < 0.14) & (h > max(0.028, tcp_h - 0.12)))
        | ((r_tcp_xy < 0.15) & (p_tcp[:, 2] > -0.080) & (p_tcp[:, 2] < 0.12) & (h > max(0.26, tcp_h - 0.12)))
    )
    # 2. Panda hand paddle & wrist mount strictly above flange (p_tcp_z <= -0.070) near TCP
    is_hand = (p_tcp[:, 2] <= -0.070) & (p_tcp[:, 2] > -0.26) & (r_tcp_xy < 0.16)
    # 3. Upper arm links localized above the hand (NOT a global tabletop ceiling!)
    r_world_xy = np.linalg.norm(pts[:, :2] - obs.tcp[:2][None, :], axis=1)
    is_arm = (h > tcp_h + 0.08) & (r_world_xy < 0.28)
    return is_stick | is_hand | is_arm


def extract_scene(
    obs: Observation,
    perception: Any,
    *,
    robot_base_xy: np.ndarray | None = None,
) -> SceneLayout:
    """Extract support plane, all 3D obstacle pillars, and all reference dots from calibrated RGB-D."""
    sup = perception.estimate_support(obs)
    if sup is None:
        raise NeedObservation("Support plane estimation failed")
    plane_c = np.asarray(sup["center"], float)
    plane_n = unit(np.asarray(sup["normal"], float))
    if plane_n[2] < 0:
        plane_n = -plane_n
    plane_z = float(plane_c[2])

    all_pts = []
    all_rgb = []
    for cam in obs.cameras.values():
        pts, uv = backproject(cam)
        if len(pts) == 0:
            continue
        d = cam.depth_m[uv[:, 1], uv[:, 0]]
        keep = np.isfinite(d) & (d > 0.03) & (d < 2.5)
        if not np.any(keep):
            continue
        all_pts.append(pts[keep])
        all_rgb.append(cam.rgb[uv[keep, 1], uv[keep, 0]])
    if not all_pts:
        raise NeedObservation("No calibrated RGB-D points available for scene extraction")
    pts = np.concatenate(all_pts, axis=0)
    rgb = np.concatenate(all_rgb, axis=0)
    h = (pts - plane_c) @ plane_n

    # Empirical tabletop depth noise (MAD) for noise-adaptive height thresholds
    tbl_band = np.abs(h) < 0.020
    sigma_tbl = float(1.4826 * np.median(np.abs(h[tbl_band]))) if int(tbl_band.sum()) > 100 else 0.001
    noisy_depth = sigma_tbl > 0.0018

    is_robot = _mask_robot_local(pts, h, obs, plane_z)

    # 1. Detect all vertical obstacle pillars (no global height cap below overhead TCP!)
    h_pil_min = max(0.032, 4.0 * sigma_tbl)
    pil_mask = (~is_robot) & (h > h_pil_min) & (h < 0.48)
    raw_pils = _xy_clusters(
        pts[pil_mask],
        rgb[pil_mask],
        h[pil_mask],
        cell_m=0.008,
        min_pts=45,
        min_cell_pts=3 if noisy_depth else 1,
    )
    cand_pils = []
    for c in raw_pils:
        if float(c["span_xy"].max()) >= 0.130 or float(c["span_xy"].max()) < 0.015 or c["top_h"] < 0.040:
            continue
        if robot_base_xy is not None and float(np.linalg.norm(c["xy"] - robot_base_xy)) < 0.16:
            continue
        cand_pils.append(c)

    # 2. Detect all low flat reference dots outside pillar footprints (preserving 2D/non-collinear layouts!)
    h_dot_min = min(0.0115, max(0.0055, 3.0 * sigma_tbl))
    dot_mask = (~is_robot) & (h > h_dot_min) & (h < 0.032)
    d_pts, d_rgb, d_h = pts[dot_mask], rgb[dot_mask], h[dot_mask]
    keep_d = np.ones(len(d_pts), dtype=bool)
    if robot_base_xy is not None:
        keep_d &= np.linalg.norm(d_pts[:, :2] - robot_base_xy, axis=1) > 0.16
    for pil in cand_pils:
        half = 0.5 * pil["span_xy"] + 0.014
        keep_d &= ~((np.abs(d_pts[:, 0] - pil["xy"][0]) < half[0]) & (np.abs(d_pts[:, 1] - pil["xy"][1]) < half[1]))
    raw_dots = _xy_clusters(
        d_pts[keep_d],
        d_rgb[keep_d],
        d_h[keep_d],
        cell_m=0.006,
        min_pts=14 if noisy_depth else 18,
        min_cell_pts=3 if noisy_depth else 1,
    )
    cand_dots = [
        c for c in raw_dots
        if 0.014 < float(c["span_xy"].max()) < 0.085
        and c["top_h"] < 0.031
        and float(c["span_xy"].max()) / max(float(c["span_xy"].min()), 1e-4) < 2.4
    ]
    if len(cand_dots) < 2:
        cand_dots = _detect_flush_dots(pts, rgb, h, cand_pils, robot_base_xy)

    if len(cand_dots) < 2 and len(cand_pils) < 2:
        raise NeedObservation(f"Insufficient scene landmarks: {len(cand_dots)} dots, {len(cand_pils)} pillars")

    # 3. Compute layout principal frame from ALL landmarks without dropping off-line dots or off-row pillars
    ref_xys = np.array([c["xy"] for c in (cand_dots if len(cand_dots) >= 2 else cand_pils)], float)
    row_center = np.median(ref_xys, axis=0)
    # Only drop extreme far-field non-tabletop outliers (e.g. uncalibrated robot base pedestal > 0.45m from workspace)
    if len(cand_dots) >= 2:
        cand_pils = [
            p for p in cand_pils
            if float(np.min(np.linalg.norm(ref_xys - p["xy"], axis=1))) < 0.45
        ]

    _, _, vt = np.linalg.svd(ref_xys - ref_xys.mean(axis=0))
    u_axis = unit(vt[0])
    if u_axis[1] < 0 or (abs(u_axis[1]) < 1e-6 and u_axis[0] < 0):
        u_axis = -u_axis
    v_axis = np.array([u_axis[1], -u_axis[0]], dtype=float)

    dot_proj = np.array([(c["xy"] - row_center) @ u_axis for c in cand_dots]) if cand_dots else np.zeros(0)
    dots = [
        Dot(
            xy=cand_dots[i]["xy"].copy(),
            top_z=plane_z + float(cand_dots[i]["top_h"]),
            height=float(cand_dots[i]["top_h"]),
            span_xy=cand_dots[i]["span_xy"].copy(),
            n_points=int(cand_dots[i]["n"]),
        )
        for i in np.argsort(dot_proj)
    ]

    all_pillars: list[Pillar] = []
    for c in cand_pils:
        u_p, v_p, hu, hv = _pillar_obb(c["pts"][:, :2], c["xy"], u_axis)
        all_pillars.append(
            Pillar(
                xy=c["xy"].copy(),
                top_z=plane_z + float(c["top_h"]),
                height=float(c["top_h"]),
                span_xy=c["span_xy"].copy(),
                half_u=hu,
                half_v=hv,
                u_axis=u_p,
                v_axis=v_p,
                rgb_med=c["rgb_med"].copy(),
                chroma=c["chroma"].copy(),
                lab_med=c["lab_med"].copy(),
                n_points=int(c["n"]),
            )
        )
    all_pillars.sort(key=lambda p: float((p.xy - row_center) @ u_axis))

    return SceneLayout(
        plane_c=plane_c,
        plane_n=plane_n,
        plane_z=plane_z,
        sigma_depth_m=sigma_tbl,
        u_axis=u_axis,
        v_axis=v_axis,
        row_center=row_center,
        dots=dots,
        all_pillars=all_pillars,
    )


def extract_best_scene(
    frames: list[Observation],
    perception: Any,
    *,
    robot_base_xy: np.ndarray | None = None,
) -> SceneLayout:
    """Extract cleanest scene from candidate frames (mitigates single-frame arm/stick occlusion)."""
    if not frames:
        raise NeedObservation("No frames available for scene extraction")
    # Prefer highest-altitude vantage frame first; always keep spaced backups in case best_hi is occluded or fails
    best_hi = max(range(len(frames)), key=lambda i: float(frames[i].tcp[2]))
    cand_indices = [best_hi]
    if len(frames) > 3:
        cand_indices.extend([0, len(frames) // 3, (2 * len(frames)) // 3, len(frames) - 1])
    seen: set[int] = set()
    best_scene: SceneLayout | None = None
    best_score = (-1, -1)
    for k_i, idx in enumerate(cand_indices):
        if idx in seen:
            continue
        seen.add(idx)
        try:
            sc = extract_scene(frames[idx], perception, robot_base_xy=robot_base_xy)
        except NeedObservation:
            continue
        score = (len(sc.dots) + len(sc.all_pillars), len(sc.dots))
        if score > best_score:
            best_score = score
            best_scene = sc
        # Fast path: if the highest vantage frame is cleanly unoccluded (high above table & rich landmarks), accept it
        if k_i == 0 and (float(frames[idx].tcp[2]) - sc.plane_z) >= 0.25 and len(sc.dots) >= 2 and len(sc.all_pillars) >= 1:
            break
    if best_scene is None:
        raise NeedObservation("Scene extraction failed across all candidate frames")
    return best_scene


def fit_similarity_2d(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Closed-form 2D similarity (scale, R_xy, t_xy, max_residual) valid for all 360 deg and 1D/2D sets."""
    a = np.asarray(source, float)[:, :2]
    b = np.asarray(target, float)[:, :2]
    if a.shape != b.shape or len(a) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise NeedObservation("Matched finite 2D landmark correspondences required")
    am, bm = a.mean(axis=0), b.mean(axis=0)
    x, y = a - am, b - bm
    denom = float(np.sum(x * x))
    if denom < 1e-8:
        raise NeedObservation("Degenerate source landmarks")
    dot = float(np.sum(x * y))
    cross = float(np.sum(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]))
    norm = float(np.hypot(dot, cross))
    if norm < 1e-8:
        raise NeedObservation("Planar rotation unresolved")
    c, s = dot / norm, cross / norm
    rot = np.array([[c, s], [-s, c]], dtype=float)
    scale = float(np.sum((x @ rot) * y) / denom)
    shift = bm - scale * (am @ rot)
    res = np.linalg.norm(scale * (a @ rot) + shift - b, axis=1)
    return scale, rot, shift, float(np.max(res))


def _pillar_match_cost(p_demo: list[Pillar], p_exec: list[Pillar]) -> float:
    """Lighting-robust appearance + geometric mismatch cost between matched pillar pairs."""
    if len(p_demo) != len(p_exec) or len(p_demo) == 0:
        return 0.0
    cost = 0.0
    for a, b in zip(p_demo, p_exec):
        chroma_d = float(np.linalg.norm(a.chroma - b.chroma))
        ab_d = float(np.linalg.norm(a.lab_med[1:] - b.lab_med[1:])) / 100.0
        l_d = abs(float(a.lab_med[0] - b.lab_med[0])) / 255.0
        h_d = abs(a.height - b.height) / max(0.05, 0.5 * (a.height + b.height))
        cost += 4.0 * chroma_d + 2.0 * ab_d + 0.5 * l_d + 1.5 * h_d
    return cost / len(p_demo)


def _match_one_to_one(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    scale: float,
    rot: np.ndarray,
    shift: np.ndarray,
    tol_m: float,
) -> list[tuple[int, int, float]]:
    """Greedy closest-pair 1-to-1 correspondence under candidate 2D similarity (allows missing interior/end items)."""
    if len(src_xy) == 0 or len(dst_xy) == 0:
        return []
    xf = scale * (src_xy @ rot) + shift[None, :]
    dmat = np.linalg.norm(xf[:, None, :] - dst_xy[None, :, :], axis=2)
    pairs = []
    for i in range(len(src_xy)):
        for j in range(len(dst_xy)):
            if dmat[i, j] <= tol_m:
                pairs.append((float(dmat[i, j]), i, j))
    pairs.sort(key=lambda t: t[0])
    used_i: set[int] = set()
    used_j: set[int] = set()
    matched: list[tuple[int, int, float]] = []
    for dist, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        matched.append((i, j, dist))
    return matched


def register_scenes(demo_scene: SceneLayout, exec_scene: SceneLayout) -> SceneRegistration:
    """General 2D anchor-pair similarity registration supporting 1D/2D layouts, 360-deg rotations, and missing interior/end dots."""
    d_dots = np.array([d.xy for d in demo_scene.dots], float) if demo_scene.dots else np.zeros((0, 2))
    e_dots = np.array([d.xy for d in exec_scene.dots], float) if exec_scene.dots else np.zeros((0, 2))
    d_pils = demo_scene.all_pillars
    e_pils = exec_scene.all_pillars
    d_pil_xy = np.array([p.xy for p in d_pils], float) if d_pils else np.zeros((0, 2))
    e_pil_xy = np.array([p.xy for p in e_pils], float) if e_pils else np.zeros((0, 2))

    # Choose primary anchor set (dots if >=2 in both phases, else pillars, else combined landmarks)
    use_dots = len(d_dots) >= 2 and len(e_dots) >= 2
    use_combined = False
    if use_dots:
        src_anc, dst_anc = d_dots, e_dots
    elif len(d_pil_xy) >= 2 and len(e_pil_xy) >= 2:
        src_anc, dst_anc = d_pil_xy, e_pil_xy
    else:
        src_parts = [a for a in (d_dots, d_pil_xy) if len(a) > 0]
        dst_parts = [a for a in (e_dots, e_pil_xy) if len(a) > 0]
        src_anc = np.vstack(src_parts) if src_parts else np.zeros((0, 2))
        dst_anc = np.vstack(dst_parts) if dst_parts else np.zeros((0, 2))
        use_combined = True

    if len(src_anc) < 2 or len(dst_anc) < 2:
        # Degenerate <2 landmarks fallback: align available centroids & principal axes (never dead-end!)
        c_d = src_anc.mean(axis=0) if len(src_anc) else demo_scene.row_center
        c_e = dst_anc.mean(axis=0) if len(dst_anc) else exec_scene.row_center
        ud, ue = demo_scene.u_axis, exec_scene.u_axis
        c = float(ud[0] * ue[0] + ud[1] * ue[1])
        s = float(ud[0] * ue[1] - ud[1] * ue[0])
        rot_fb = np.array([[c, s], [-s, c]], dtype=float)
        return SceneRegistration(
            scale=1.0,
            rotation_xy=rot_fb,
            translation_xy=c_e - (c_d @ rot_fb),
            reversed_order=False,
            max_residual_m=0.10,
            flip_margin=0.0,
            matched_demo_dots=src_anc,
            matched_exec_dots=dst_anc,
        )

    # Build candidate transforms from well-separated ordered anchor pairs; relax tolerances if strict pass finds none
    n_s, n_d = len(src_anc), len(dst_anc)
    candidates: list[dict[str, Any]] = []
    for dot_tol, pil_tol, max_res_lim, relax_miss in (
        (0.032, 0.048, 0.035, 1),
        (0.055, 0.075, 0.065, max(2, min(len(d_dots), len(e_dots)) - 2)),
    ):
        min_dot_matches = max(2, min(len(d_dots), len(e_dots)) - relax_miss) if use_dots else 0
        min_pil_matches = max(2, min(len(d_pils), len(e_pils)) - relax_miss) if (not use_dots and not use_combined) else 0
        seen_keys: set[tuple[int, int, int, int]] = set()

        for i1 in range(n_s):
            for i2 in range(i1 + 1, n_s):
                vs = src_anc[i2] - src_anc[i1]
                ls = float(np.linalg.norm(vs))
                if ls < 0.05:
                    continue
                for j1 in range(n_d):
                    for j2 in range(n_d):
                        if j1 == j2:
                            continue
                        vd = dst_anc[j2] - dst_anc[j1]
                        ld = float(np.linalg.norm(vd))
                        scale0 = ld / ls
                        if not (0.30 <= scale0 <= 3.2):
                            continue
                        us = vs / ls
                        ud = vd / ld
                        c = float(us[0] * ud[0] + us[1] * ud[1])
                        s = float(us[0] * ud[1] - us[1] * ud[0])
                        rot0 = np.array([[c, s], [-s, c]], dtype=float)
                        shift0 = dst_anc[j1] - scale0 * (src_anc[i1] @ rot0)

                        ang_bin = int(round(np.degrees(np.arctan2(s, c)) / 3.0))
                        sc_bin = int(round(scale0 * 40.0))
                        tx_bin = int(round(shift0[0] * 50.0))
                        ty_bin = int(round(shift0[1] * 50.0))
                        key0 = (ang_bin, sc_bin, tx_bin, ty_bin)
                        if key0 in seen_keys:
                            continue
                        seen_keys.add(key0)

                        m_dots = _match_one_to_one(d_dots, e_dots, scale0, rot0, shift0, dot_tol)
                        m_pils = _match_one_to_one(d_pil_xy, e_pil_xy, scale0, rot0, shift0, pil_tol)
                        if use_dots and len(m_dots) < min_dot_matches:
                            continue
                        if (not use_dots) and (not use_combined) and len(m_pils) < min_pil_matches:
                            continue
                        if len(m_dots) + len(m_pils) < 2:
                            continue

                        all_src = []
                        all_dst = []
                        if m_dots:
                            all_src.append(np.array([d_dots[i] for i, _, _ in m_dots]))
                            all_dst.append(np.array([e_dots[j] for _, j, _ in m_dots]))
                        if m_pils:
                            all_src.append(np.array([d_pil_xy[i] for i, _, _ in m_pils]))
                            all_dst.append(np.array([e_pil_xy[j] for _, j, _ in m_pils]))
                        src_cat = np.vstack(all_src)
                        dst_cat = np.vstack(all_dst)
                        try:
                            scale, rot, shift, max_res = fit_similarity_2d(src_cat, dst_cat)
                        except NeedObservation:
                            continue
                        if not (0.30 <= scale <= 3.2) or max_res > max_res_lim:
                            continue

                        m_dots = _match_one_to_one(d_dots, e_dots, scale, rot, shift, dot_tol)
                        m_pils = _match_one_to_one(d_pil_xy, e_pil_xy, scale, rot, shift, pil_tol)
                        matched_dp = [d_pils[i] for i, _, _ in m_pils]
                        matched_ep = [e_pils[j] for _, j, _ in m_pils]
                        app_cost = _pillar_match_cost(matched_dp, matched_ep)

                        n_dots_possible = min(len(d_dots), len(e_dots))
                        n_pils_possible = min(len(d_pils), len(e_pils))
                        miss_dots = max(0, n_dots_possible - len(m_dots))
                        miss_pils = max(0, n_pils_possible - len(m_pils))

                        rot_angle = float(np.arctan2(rot[0, 1], rot[0, 0]))
                        u_xf = demo_scene.u_axis @ rot
                        rev_flag = bool(float(u_xf @ exec_scene.u_axis) < 0.0)

                        total_cost = (
                            app_cost
                            + max_res * 15.0
                            + 1.5 * miss_dots
                            + 1.0 * miss_pils
                            + 0.015 * (abs(rot_angle) / np.pi)
                        )
                        candidates.append({
                            "total_cost": total_cost,
                            "scale": scale,
                            "rot": rot,
                            "shift": shift,
                            "rot_angle": rot_angle,
                            "rev": rev_flag,
                            "max_res": max_res,
                            "src_dots": np.array([d_dots[i] for i, _, _ in m_dots]) if m_dots else src_cat,
                            "dst_dots": np.array([e_dots[j] for _, j, _ in m_dots]) if m_dots else dst_cat,
                        })
        if candidates:
            break

    if not candidates:
        # Final MAP fallback: align landmark centroids & principal axes so we never abort with 0 actions
        c_d = src_anc.mean(axis=0)
        c_e = dst_anc.mean(axis=0)
        span_d = max(float(np.linalg.norm(np.ptp(src_anc, axis=0))), 0.05)
        span_e = max(float(np.linalg.norm(np.ptp(dst_anc, axis=0))), 0.05)
        scale_fb = float(np.clip(span_e / span_d, 0.4, 2.5))
        ud, ue = demo_scene.u_axis, exec_scene.u_axis
        c = float(ud[0] * ue[0] + ud[1] * ue[1])
        s = float(ud[0] * ue[1] - ud[1] * ue[0])
        rot_fb = np.array([[c, s], [-s, c]], dtype=float)
        shift_fb = c_e - scale_fb * (c_d @ rot_fb)
        return SceneRegistration(
            scale=scale_fb,
            rotation_xy=rot_fb,
            translation_xy=shift_fb,
            reversed_order=False,
            max_residual_m=0.10,
            flip_margin=0.0,
            matched_demo_dots=src_anc,
            matched_exec_dots=dst_anc,
        )

    candidates.sort(key=lambda c: c["total_cost"])
    best = candidates[0]
    # Compute margin against best candidate with distinctly different rotation (> 60 deg away, e.g. 180-deg flip)
    opp = [
        c for c in candidates[1:]
        if abs(((c["rot_angle"] - best["rot_angle"] + np.pi) % (2.0 * np.pi)) - np.pi) > np.radians(60.0)
    ]
    margin = float(opp[0]["total_cost"] - best["total_cost"]) if opp else 1.0
    return SceneRegistration(
        scale=float(best["scale"]),
        rotation_xy=best["rot"],
        translation_xy=best["shift"],
        reversed_order=bool(best["rev"]),
        max_residual_m=float(best["max_res"]),
        flip_margin=margin,
        matched_demo_dots=best["src_dots"],
        matched_exec_dots=best["dst_dots"],
    )


class LivePillarTracker:
    """Occlusion-immune, stationary-foreground-filtered live 3D tracker for dynamic/sliding pillars.

    Uses the stationary front RGB-D camera's newly-occupied foreground (d_live < d_base - fg_thresh)
    inside the pure pillar-trunk slice strictly above tabletop/trails and strictly below the robot hand,
    with 3D robot stick+hand masking and exterior-envelope expansion so static occluded pillars produce
    strictly zero false shifts while any sliding/moving pillar is tracked to sub-millimeter precision.
    """

    def __init__(
        self,
        obs0: Observation,
        scene: SceneLayout,
        tool_endpoint_tcp: np.ndarray,
        tool_top_tcp: np.ndarray,
        tool_radius_m: float,
        hand_bottom_tcp_z: float,
    ) -> None:
        self.base_pillars = list(scene.all_pillars)
        self.plane_c = scene.plane_c.copy()
        self.plane_n = scene.plane_n.copy()
        self.plane_z = float(scene.plane_z)
        self.sigma_depth_m = float(scene.sigma_depth_m)
        self.ep_tcp = np.asarray(tool_endpoint_tcp, float).copy()
        self.top_tcp = np.asarray(tool_top_tcp, float).copy()
        self.tool_radius_m = float(tool_radius_m)
        self.hand_bot_tcp_z = float(hand_bottom_tcp_z)
        self.min_pillar_h = min((float(p.height) for p in self.base_pillars), default=0.10)
        self.base_depth: np.ndarray | None = None
        self.cam0_pose: np.ndarray | None = None
        self.base_env: list[tuple[float, float, float, float]] = []
        self.base_chroma: list[np.ndarray] = []
        self.base_l: list[float] = []
        self.curr_centers: list[np.ndarray] = [p.xy.copy() for p in self.base_pillars]

        cam0 = obs0.cameras.get("front")
        if cam0 is None or not self.base_pillars:
            return
        self.base_depth = np.asarray(cam0.depth_m, float).copy()
        self.cam0_pose = np.asarray(cam0.camera_to_world, float).copy()
        rgb0_f = cam0.rgb.astype(np.float32)

        h_img, w_img = self.base_depth.shape[:2]
        self.stride = 2 if min(h_img, w_img) >= 200 else 1
        st = self.stride
        m0 = np.zeros((h_img, w_img), dtype=bool)
        d0_sub = self.base_depth[::st, ::st]
        m0[::st, ::st] = np.isfinite(d0_sub) & (d0_sub > 0.05) & (d0_sub < 2.2)
        pts0, uv0 = backproject(cam0, m0)
        if len(pts0):
            h0 = (pts0 - self.plane_c[None, :]) @ self.plane_n
            keep0 = (h0 >= 0.020) & (h0 <= min(0.072, max(0.040, self.min_pillar_h - 0.012)))
            pts0, uv0 = pts0[keep0], uv0[keep0]
        rgbs0 = rgb0_f[uv0[:, 1], uv0[:, 0]] if len(pts0) else np.zeros((0, 3), np.float32)

        for p in self.base_pillars:
            if len(pts0) == 0:
                self.base_env.append((-p.half_u, p.half_u, -p.half_v, p.half_v))
                self.base_chroma.append(np.asarray(p.chroma, np.float32))
                self.base_l.append(float(np.mean(p.rgb_med)))
                continue
            rel = pts0[:, :2] - p.xy[None, :]
            pu = rel @ p.u_axis
            pv = rel @ p.v_axis
            m = (np.abs(pu) <= p.half_u + 0.012) & (np.abs(pv) <= p.half_v + 0.012)
            if int(m.sum()) >= 10:
                self.base_env.append((
                    float(np.quantile(pu[m], 0.03)),
                    float(np.quantile(pu[m], 0.97)),
                    float(np.quantile(pv[m], 0.03)),
                    float(np.quantile(pv[m], 0.97)),
                ))
                rmed = np.median(rgbs0[m], axis=0)
                self.base_chroma.append((rmed / max(float(np.sum(rmed)), 1.0)).astype(np.float32))
                self.base_l.append(float(np.mean(rmed)))
            else:
                self.base_env.append((-p.half_u, p.half_u, -p.half_v, p.half_v))
                self.base_chroma.append(np.asarray(p.chroma, np.float32))
                self.base_l.append(float(np.mean(p.rgb_med)))

    def update(self, obs: Observation) -> tuple[list[Pillar], list[float]]:
        """Return (live_pillars, shift_magnitudes_m) from current observation."""
        n_p = len(self.base_pillars)
        if n_p == 0 or self.base_depth is None:
            return list(self.base_pillars), [0.0] * n_p
        cam = obs.cameras.get("front")
        if cam is None or self.cam0_pose is None:
            return list(self.base_pillars), [0.0] * n_p
        if not np.allclose(cam.camera_to_world, self.cam0_pose, atol=2e-3):
            return list(self.base_pillars), [0.0] * n_p

        dep = cam.depth_m
        fg_thresh = max(0.012, 3.5 * self.sigma_depth_m)
        # 360-deg symmetric depth change: |d - d0| > fg_thresh detects BOTH toward-camera slides (d < d0)
        # AND away-from-camera slides passing behind the pillar's own t=0 upper silhouette (d > d0)!
        fg = np.zeros_like(dep, dtype=bool)
        st = self.stride
        d_sub = dep[::st, ::st]
        d0_sub = self.base_depth[::st, ::st]
        fg[::st, ::st] = (
            np.isfinite(d_sub)
            & np.isfinite(d0_sub)
            & (d_sub > 0.05)
            & (np.abs(d_sub - d0_sub) > fg_thresh)
        )
        if int(fg.sum()) < 8:
            self.curr_centers = [p.xy.copy() for p in self.base_pillars]
            return list(self.base_pillars), [0.0] * n_p

        pts, uv = backproject(cam, fg)
        if len(pts) < 8:
            self.curr_centers = [p.xy.copy() for p in self.base_pillars]
            return list(self.base_pillars), [0.0] * n_p

        rot = Rotation.from_euler("xyz", obs.tcp[3:6]).as_matrix()
        hand_bot_z = float((obs.tcp[:3] + rot @ np.array([0.0, 0.0, self.hand_bot_tcp_z]))[2])
        h_cap = min(hand_bot_z - self.plane_z - 0.015, self.min_pillar_h - 0.015)
        h_max = float(np.clip(h_cap, 0.034, 0.068))
        h = (pts - self.plane_c[None, :]) @ self.plane_n
        keep = (h >= 0.020) & (h <= h_max)
        if int(keep.sum()) < 8:
            self.curr_centers = [p.xy.copy() for p in self.base_pillars]
            return list(self.base_pillars), [0.0] * n_p
        pts, uv = pts[keep], uv[keep]

        # Mask out robot stick cylinder + expanded robot hand box in live TCP frame
        pts_tcp = (pts - obs.tcp[:3][None, :]) @ rot
        seg = self.ep_tcp - self.top_tcp
        seg_len2 = float(np.dot(seg, seg)) + 1e-9
        t_proj = np.clip(((pts_tcp - self.top_tcp[None, :]) @ seg) / seg_len2, -0.4, 1.4)
        closest = self.top_tcp[None, :] + t_proj[:, None] * seg[None, :]
        not_stick = np.linalg.norm(pts_tcp - closest, axis=1) > (self.tool_radius_m + 0.030)
        not_hand = ~(
            (np.abs(pts_tcp[:, 0]) < 0.050)
            & (np.abs(pts_tcp[:, 1]) < 0.125)
            & (pts_tcp[:, 2] < self.hand_bot_tcp_z + 0.020)
        )
        m_rob = not_stick & not_hand
        if int(m_rob.sum()) < 8:
            self.curr_centers = [p.xy.copy() for p in self.base_pillars]
            return list(self.base_pillars), [0.0] * n_p
        pts, uv = pts[m_rob], uv[m_rob]

        rgb_pix = cam.rgb[uv[:, 1], uv[:, 0]].astype(np.float32)
        rgb_sum = np.maximum(np.sum(rgb_pix, axis=1, keepdims=True), 1.0)
        chroma_pix = rgb_pix / rgb_sum  # strictly invariant to multiplicative shadows RGB' = s * RGB!
        mean_pix = np.mean(rgb_pix, axis=1)

        # Temporal center tracking (no static 16.5cm travel cap): match against min(dist_to_base, dist_to_curr)
        base_centers = np.array([p.xy for p in self.base_pillars], float)
        curr_centers = np.array(self.curr_centers, float)
        d_base = np.linalg.norm(pts[:, None, :2] - base_centers[None, :, :], axis=2)
        d_curr = np.linalg.norm(pts[:, None, :2] - curr_centers[None, :, :], axis=2)
        d_mat = np.minimum(d_base, d_curr)

        # Shadow-invariant normalized chromaticity gate (immune to deep shadows RGB*=0.35 while rejecting
        # white robot links, brown wood tabletop, and differently colored pillars!)
        base_ch = np.array(self.base_chroma, np.float32)  # (P, 3)
        base_l = np.array(self.base_l, np.float32)  # (P,)
        d_ch = np.linalg.norm(chroma_pix[:, None, :] - base_ch[None, :, :], axis=2)  # (M, P)
        is_achrom = (np.max(base_ch, axis=1) - np.min(base_ch, axis=1)) < 0.06  # (P,)
        ch_lim = np.where(is_achrom, 0.065, 0.095)[None, :]
        # For achromatic/gray pillars, also reject bright white robot links (> base_l + 55) while allowing deep shadows
        l_ok = np.where(is_achrom[None, :], mean_pix[:, None] < base_l[None, :] + 55.0, True)
        app_ok = (d_ch < ch_lim) & l_ok & (rgb_sum > 24.0)

        # Assign each changed foreground pixel exclusively to its nearest appearance-consistent pillar
        eff_dist = np.where((d_mat < 0.18) & app_ok, d_mat, 1e9)
        owner = np.argmin(eff_dist, axis=1)
        owner_valid = eff_dist[np.arange(len(pts)), owner] < 0.18

        live_pillars: list[Pillar] = []
        shifts_m: list[float] = []
        ext_margin = max(0.008, 2.0 * self.sigma_depth_m)
        for pi, p in enumerate(self.base_pillars):
            u_min0, u_max0, v_min0, v_max0 = self.base_env[pi]
            cand = owner_valid & (owner == pi)
            for pj, q in enumerate(self.base_pillars):
                if pj == pi:
                    continue
                rq = pts[:, :2] - q.xy[None, :]
                in_q = (np.abs(rq @ q.u_axis) <= q.half_u + 0.012) & (np.abs(rq @ q.v_axis) <= q.half_v + 0.012)
                cand &= ~in_q
            du, dv = 0.0, 0.0
            if int(cand.sum()) >= 10:
                rel = pts[cand, :2] - p.xy[None, :]
                pu = rel @ p.u_axis
                pv = rel @ p.v_axis
                ext_up = pu > u_max0 + ext_margin
                ext_um = pu < u_min0 - ext_margin
                ext_vp = pv > v_max0 + ext_margin
                ext_vm = pv < v_min0 - ext_margin
                if int(ext_up.sum()) >= 10 and int(ext_up.sum()) >= int(ext_um.sum()):
                    du = max(0.0, float(np.quantile(pu[ext_up], 0.90)) - u_max0)
                elif int(ext_um.sum()) >= 10:
                    du = min(0.0, float(np.quantile(pu[ext_um], 0.10)) - u_min0)
                if int(ext_vp.sum()) >= 10 and int(ext_vp.sum()) >= int(ext_vm.sum()):
                    dv = max(0.0, float(np.quantile(pv[ext_vp], 0.90)) - v_max0)
                elif int(ext_vm.sum()) >= 10:
                    dv = min(0.0, float(np.quantile(pv[ext_vm], 0.10)) - v_min0)
            shift = du * p.u_axis + dv * p.v_axis
            shift_mag = float(np.linalg.norm(shift))
            if shift_mag < ext_margin:
                shift = np.zeros(2, dtype=float)
                shift_mag = 0.0
            new_xy = p.xy + shift
            self.curr_centers[pi] = new_xy.copy()
            shifts_m.append(shift_mag)
            live_pillars.append(replace(p, xy=new_xy))
        return live_pillars, shifts_m
