"""Calibrated RGB-D perception for tabletop pegs, box geometry, in-hand peg pose, and aperture alignment."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from poliact.contracts import NeedObservation, Observation
from poliact.perception import Perception
from poliact.perception.geometry import backproject, unit


@dataclass
class BoxEstimate:
    center_xy: np.ndarray
    z_top: float
    height: float
    axes_xy: np.ndarray  # shape (2, 2): rows are unit long axis, unit short axis
    half_extents: np.ndarray  # shape (2,): half-length, half-width
    face_labs: np.ndarray  # shape (4, 3): Lab (L_s, a, b) on [+e0, -e0, +e1, -e1] outer sides
    face_lab_valid: np.ndarray  # shape (4,) bool: whether each side had enough non-clipped pixels
    points: np.ndarray


@dataclass
class PegEstimate:
    center: np.ndarray
    z_top: float
    height: float
    length: float
    width: float
    major_xy: np.ndarray  # unit 2D vector
    lab_pos: np.ndarray  # shape (3,) median scaled CIE-Lab (0.5*L, a, b) on +major half
    lab_neg: np.ndarray  # shape (3,) median scaled CIE-Lab (0.5*L, a, b) on -major half
    chroma_quality: float  # min non-clipped pixel fraction across halves
    points: np.ndarray
    q_pos: float = 1.0  # non-clipped pixel fraction on +major half
    q_neg: float = 1.0  # non-clipped pixel fraction on -major half


@dataclass
class HeldPegFrame:
    axis_tcp: np.ndarray  # unit 3D longitudinal axis pointing toward distal tip in TCP frame
    x_tip: float
    y_at_0: float
    y_at_tip: float
    z_top_at_0: float
    z_top_at_tip: float
    z_center_at_tip: float
    width_m: float
    height_m: float
    n_points: int


@dataclass
class ApertureEstimate:
    face_point: np.ndarray  # point on outer front face plane
    inward_normal: np.ndarray  # horizontal unit vector pointing into the box
    u_axis: np.ndarray  # horizontal tangent unit vector: inward_normal x +z
    hole_center: np.ndarray  # 3D world center of the opening on the front face plane
    width_m: float
    height_m: float
    z_top: float
    z_floor: float
    face_ax_from_origin: float
    pixels: int


def estimate_table_z(obs: Observation) -> float:
    """Estimate tabletop support elevation via framework Perception.estimate_support + wrist refinement."""
    sup = Perception().estimate_support(obs)
    if sup is not None and "center" in sup:
        tz = float(sup["center"][2])
        cam = obs.cameras.get("wrist")
        if cam is not None:
            pts, _ = backproject(cam)
            near = pts[np.abs(pts[:, 2] - tz) < 0.012, 2]
            if len(near) >= 100:
                return float(np.median(near))
        return tz

    for cname in ("wrist", "front"):
        cam = obs.cameras.get(cname)
        if cam is None:
            continue
        pts, _ = backproject(cam)
        if len(pts) < 100:
            continue
        z_hi = float(obs.tcp[2]) - 0.08
        z_lo = float(obs.tcp[2]) - 0.85
        cand = pts[(pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi), 2]
        if len(cand) < 80:
            continue
        lo_b = float(np.quantile(cand, 0.02))
        hi_b = float(np.quantile(cand, 0.98))
        if hi_b <= lo_b + 0.002:
            return float(np.median(cand))
        bins = np.arange(lo_b, hi_b + 0.002, 0.002)
        hist, edges = np.histogram(cand, bins=bins)
        pk = float(edges[int(np.argmax(hist))])
        inliers = cand[np.abs(cand - pk) < 0.005]
        if len(inliers) >= 50:
            return float(np.median(inliers))
    raise NeedObservation("Unable to estimate tabletop support plane")


def _rgb_to_lab3(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert Nx3 uint8 RGB to scaled CIE-Lab (0.5*L, a-128, b-128) preserving luminance & chroma."""
    arr = np.asarray(rgb_u8, dtype=np.uint8).reshape(-1, 1, 3)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    return np.c_[0.5 * lab[:, 0], lab[:, 1] - 128.0, lab[:, 2] - 128.0]


def robust_region_lab(rgb_arr: np.ndarray) -> tuple[np.ndarray, float]:
    """Extract median 3D Lab (0.5*L, a, b), rejecting sensor-clipped spotlight glare (any channel >= 252).

    Catches both full whiteout (255,255,255) and single-channel spotlight clipping (e.g. blue -> cyan (158,255,255)),
    while retaining dark/black, gray, matte-white (<250), and normal colored surfaces at quality=1.0.
    """
    if len(rgb_arr) == 0:
        return np.zeros(3, dtype=float), 0.0
    clipped = (rgb_arr >= 252).any(axis=1)
    good = ~clipped
    quality = float(good.mean())
    sel = rgb_arr[good] if int(good.sum()) >= 6 else rgb_arr
    lab = _rgb_to_lab3(sel)
    return np.median(lab, axis=0), quality


def _voxel_downsample(pts: np.ndarray, rgb: np.ndarray, voxel_m: float = 0.002) -> tuple[np.ndarray, np.ndarray]:
    if len(pts) == 0:
        return pts, rgb
    vox = np.floor(pts / voxel_m).astype(np.int64)
    _, idx = np.unique(vox, axis=0, return_index=True)
    return pts[idx], rgb[idx]


def _connected_components_3d(pts: np.ndarray, radius_m: float = 0.008) -> list[np.ndarray]:
    if len(pts) == 0:
        return []
    tree = cKDTree(pts)
    adj = tree.query_ball_tree(tree, r=radius_m)
    visited = np.zeros(len(pts), dtype=bool)
    comps: list[np.ndarray] = []
    for i in range(len(pts)):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        members: list[int] = []
        while stack:
            cur = stack.pop()
            members.append(cur)
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        comps.append(np.asarray(members, dtype=np.int64))
    return comps


def _robot_arm_mask(pts: np.ndarray, obs: Observation, table_z: float) -> np.ndarray:
    """Return True for points near the lowered end-effector relative to support height table_z."""
    tcp_rel_z = float(obs.tcp[2]) - table_z
    if tcp_rel_z < 0.28:
        return np.linalg.norm(pts - obs.tcp[:3], axis=1) < 0.11
    return np.zeros(len(pts), dtype=bool)


def _inside_box_footprint(box: BoxEstimate, xy: np.ndarray, pad: float = 0.0045) -> np.ndarray:
    rel = xy - box.center_xy
    p0 = np.abs(rel @ box.axes_xy[0])
    p1 = np.abs(rel @ box.axes_xy[1])
    return (p0 <= box.half_extents[0] + pad) & (p1 <= box.half_extents[1] + pad)


def _dominant_flat_top_z(z_vals: np.ndarray, z_min: float) -> float:
    """Find the dominant flat horizontal top surface elevation, ignoring small top bumps/buttons."""
    cand = z_vals[z_vals >= z_min]
    if len(cand) < 20:
        return float(np.quantile(z_vals, 0.90))
    lo = float(np.quantile(cand, 0.02))
    hi = float(np.quantile(cand, 0.99))
    if hi <= lo + 0.002:
        return float(np.median(cand))
    bins = np.arange(lo, hi + 0.0015, 0.0015)
    hist, edges = np.histogram(cand, bins=bins)
    max_c = int(hist.max())
    prominent = np.where(hist >= max(20, int(0.25 * max_c)))[0]
    pk_idx = int(prominent[-1]) if len(prominent) > 0 else int(np.argmax(hist))
    pk_z = float(edges[pk_idx] + 0.00075)
    inliers = cand[np.abs(cand - pk_z) < 0.003]
    return float(np.median(inliers)) if len(inliers) >= 15 else pk_z


def _is_robot_pedestal(
    cp: np.ndarray,
    ctr_xy: np.ndarray,
    z_top: float,
    all_raw_pts: np.ndarray,
    obs: Observation,
    table_z: float,
) -> bool:
    """Detect whether a component is the robot base pedestal (continuous upper arm column or top border),
    without rejecting laterally placed tabletop boxes or pegs resting beside the box.
    """
    # Check 1: Does geometry continue vertically into the robot arm column directly above this component's
    # tight footprint (< 4cm laterally) well above tabletop box heights?
    tcp_rel_z = float(obs.tcp[2]) - table_z
    z_col_lo = max(z_top + 0.025, table_z + 0.105)
    z_col_hi = table_z + min(0.45, max(0.24, tcp_rel_z - 0.10))
    if z_col_hi > z_col_lo + 0.02:
        above = all_raw_pts[
            (all_raw_pts[:, 2] > z_col_lo)
            & (all_raw_pts[:, 2] < z_col_hi)
            & (np.linalg.norm(all_raw_pts[:, :2] - ctr_xy, axis=1) < 0.045)
        ]
        if len(above) >= 35:
            return True

    # Check 2: In front camera (looking toward robot base), does this component touch the very top border (v <= 3)?
    fcam = obs.cameras.get("front")
    if fcam is not None:
        R_cw = fcam.camera_to_world[:3, :3].T
        t_cw = -R_cw @ fcam.camera_to_world[:3, 3]
        p_cam = cp @ R_cw.T + t_cw
        valid = p_cam[:, 2] > 0.05
        if int(valid.sum()) >= 10:
            uv = p_cam[valid] @ fcam.intrinsics.T
            v_px = uv[:, 1] / np.maximum(uv[:, 2], 1e-6)
            if float((v_px <= 3.0).mean()) > 0.05:
                return True
    return False


def _measure_box_face_labs(
    all_pts: np.ndarray,
    all_rgb: np.ndarray,
    ctr_xy: np.ndarray,
    axes_xy: np.ndarray,
    half_ext: np.ndarray,
    table_z: float,
    z_top: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure Lab (L_s, a, b) appearance on each of the 4 outer box sides [+e0, -e0, +e1, -e1]."""
    rel = all_pts[:, :2] - ctr_xy
    p0 = rel @ axes_xy[0]
    p1 = rel @ axes_xy[1]
    z_band = (all_pts[:, 2] > table_z + 0.005) & (all_pts[:, 2] < z_top - 0.003)
    labs = np.zeros((4, 3), dtype=float)
    valid = np.zeros(4, dtype=bool)
    side_specs = [
        (p0, p1, +1.0, half_ext[0], half_ext[1]),
        (p0, p1, -1.0, half_ext[0], half_ext[1]),
        (p1, p0, +1.0, half_ext[1], half_ext[0]),
        (p1, p0, -1.0, half_ext[1], half_ext[0]),
    ]
    for k, (pa, pb, sgn, ha, hb) in enumerate(side_specs):
        sel = z_band & (np.abs(pa - sgn * ha) < 0.010) & (np.abs(pb) < hb + 0.005)
        if int(sel.sum()) >= 20:
            lab_k, q_k = robust_region_lab(all_rgb[sel])
            labs[k] = lab_k
            valid[k] = q_k >= 0.25
    return labs, valid


def _split_touching_pegs(cp: np.ndarray, cr: np.ndarray, table_z: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a wide low-band cluster into individual pegs when two pegs rest closer than 7.5 mm."""
    z_hi = float(np.quantile(cp[:, 2], 0.99))
    top_m = cp[:, 2] > z_hi - 0.005
    top_pts = cp[top_m] if int(top_m.sum()) >= 20 else cp
    xy_mm = (top_pts[:, :2] * 1000.0).astype(np.float32)
    _, (w_mm, h_mm), _ = cv2.minAreaRect(xy_mm)
    L_m, W_m = max(w_mm, h_mm) / 1000.0, min(w_mm, h_mm) / 1000.0

    # Normal single peg: no split needed
    if W_m <= 0.036 or L_m / max(W_m, 1e-4) >= 2.2:
        return [(cp, cr)]

    # Try tighter 3D radius clustering first
    sub_comps = _connected_components_3d(cp, radius_m=0.0038)
    valid_subs = [idx for idx in sub_comps if len(idx) >= 25]
    if len(valid_subs) >= 2:
        return [(cp[idx], cr[idx]) for idx in valid_subs]

    # Fallback: 2D raster distance-transform erosion on top points to split touching bars
    xy = cp[:, :2]
    lo = xy.min(axis=0) - 0.006
    hi = xy.max(axis=0) + 0.006
    res = 0.002
    gx = np.rint((xy[:, 0] - lo[0]) / res).astype(int)
    gy = np.rint((xy[:, 1] - lo[1]) / res).astype(int)
    w_img = int(np.ceil((hi[0] - lo[0]) / res)) + 2
    h_img = int(np.ceil((hi[1] - lo[1]) / res)) + 2
    if w_img > 300 or h_img > 300:
        return [(cp, cr)]
    grid = np.zeros((h_img, w_img), dtype=np.uint8)
    grid[gy, gx] = 1
    eroded = cv2.erode(grid, np.ones((3, 3), dtype=np.uint8), iterations=1)
    n_lbl, lbl_img = cv2.connectedComponents(eroded)
    if n_lbl <= 2:
        return [(cp, cr)]
    # Assign each original point to nearest eroded component seed
    seeds_xy, seeds_id = [], []
    for k in range(1, n_lbl):
        ys, xs = np.where(lbl_img == k)
        if len(ys) < 6:
            continue
        seeds_xy.append(np.c_[lo[0] + xs * res, lo[1] + ys * res])
        seeds_id.append(np.full(len(ys), k, dtype=int))
    if len(seeds_xy) < 2:
        return [(cp, cr)]
    s_xy = np.concatenate(seeds_xy, axis=0)
    s_id = np.concatenate(seeds_id, axis=0)
    _, nn = cKDTree(s_xy).query(xy)
    assign = s_id[nn]
    out = []
    for k in np.unique(assign):
        sel = assign == k
        if int(sel.sum()) >= 25:
            out.append((cp[sel], cr[sel]))
    return out if len(out) >= 2 else [(cp, cr)]


def segment_tabletop_scene(
    obs: Observation,
    table_z: float | None = None,
    *,
    cameras: tuple[str, ...] = ("front", "wrist"),
) -> tuple[float, BoxEstimate, list[PegEstimate]]:
    """Scale-adaptive pure-3D-depth segmentation of receptacle box and tabletop pegs."""
    tz = estimate_table_z(obs) if table_z is None else float(table_z)
    tcp_rel_z = float(obs.tcp[2]) - tz

    raw_pts_list: list[np.ndarray] = []
    pts_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    z_upper_band = tz + min(0.32, max(0.18, tcp_rel_z - 0.08))

    for cname in cameras:
        cam = obs.cameras.get(cname)
        if cam is None:
            continue
        pts, uv = backproject(cam)
        if len(pts) == 0:
            continue
        rgb = cam.rgb[uv[:, 1], uv[:, 0]]
        above = (pts[:, 2] > tz + 0.003) & (pts[:, 2] < tz + 0.48)
        above &= ~_robot_arm_mask(pts, obs, tz)
        if int(above.sum()) > 0:
            raw_pts_list.append(pts[above])
        keep = (pts[:, 2] > tz + 0.003) & (pts[:, 2] < z_upper_band)
        keep &= ~_robot_arm_mask(pts, obs, tz)
        if int(keep.sum()) > 0:
            pts_list.append(pts[keep])
            rgb_list.append(rgb[keep])

    if not pts_list:
        raise NeedObservation("No tabletop 3D geometry observed above support plane")

    all_raw = np.concatenate(raw_pts_list, axis=0)
    all_pts = np.concatenate(pts_list, axis=0)
    all_rgb = np.concatenate(rgb_list, axis=0)
    u_pts, u_rgb = _voxel_downsample(all_pts, all_rgb, voxel_m=0.002)

    # Estimate dynamic tabletop object height scale; include pedestal-proof low cuts down to 15mm
    # so even if a tall robot pedestal inflates h_ref, compact 3-6cm boxes are never skipped!
    h_vals = u_pts[:, 2] - tz
    h_ref = float(np.quantile(h_vals, 0.96)) if len(h_vals) > 50 else 0.08
    raw_cuts = [frac * h_ref for frac in (0.62, 0.48, 0.34)] + [0.055, 0.036, 0.022, 0.015]
    cut_candidates = sorted(
        {round(float(c), 4) for c in raw_cuts if 0.014 <= c <= min(0.18, max(0.06, 0.85 * h_ref))},
        reverse=True,
    )

    box_candidates: list[tuple[float, BoxEstimate]] = []
    for z_cut in cut_candidates:
        upper_mask = (u_pts[:, 2] > tz + z_cut) & (u_pts[:, 2] < z_upper_band)
        upper_pts = u_pts[upper_mask]
        if len(upper_pts) < 80:
            continue
        upper_comps = _connected_components_3d(upper_pts, radius_m=0.008)
        for idx in upper_comps:
            if len(idx) < 80:
                continue
            cp = upper_pts[idx]
            z_top = _dominant_flat_top_z(cp[:, 2], tz + z_cut + 0.002)
            h = z_top - tz
            if h < 0.025:
                continue
            top_m = np.abs(cp[:, 2] - z_top) < 0.0045
            top_pts = cp[top_m] if int(top_m.sum()) >= 35 else cp
            xy_mm = (top_pts[:, :2] * 1000.0).astype(np.float32)
            (cx_mm, cy_mm), (w_mm, h_mm), ang_deg = cv2.minAreaRect(xy_mm)
            ctr_xy = np.array([cx_mm / 1000.0, cy_mm / 1000.0], dtype=float)
            dim_a, dim_b = w_mm / 1000.0, h_mm / 1000.0
            L_top, W_top = max(dim_a, dim_b), min(dim_a, dim_b)

            # Receptacle box is bulky (not slender elongated peg: aspect < 2.4, width >= 0.035)
            if W_top < 0.035 or L_top > 0.35 or (L_top / max(W_top, 1e-4) > 2.4):
                continue
            if _is_robot_pedestal(cp, ctr_xy, z_top, all_raw, obs, tz):
                continue

            box_corners = cv2.boxPoints(((cx_mm, cy_mm), (w_mm, h_mm), ang_deg)) / 1000.0
            e0 = box_corners[1] - box_corners[0]
            e1 = box_corners[2] - box_corners[1]
            l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
            if l0 >= l1:
                long_ax = unit(e0)
                short_ax = unit(e1)
                half_ext = np.array([0.5 * l0, 0.5 * l1], dtype=float)
            else:
                long_ax = unit(e1)
                short_ax = unit(e0)
                half_ext = np.array([0.5 * l1, 0.5 * l0], dtype=float)

            axes_xy = np.vstack([long_ax, short_ax])
            face_labs, face_valid = _measure_box_face_labs(
                all_pts, all_rgb, ctr_xy, axes_xy, half_ext, tz, z_top
            )
            # Prefer bulky flat-topped block with largest area * height
            score = float(len(top_pts)) * h
            box_candidates.append(
                (
                    score,
                    BoxEstimate(
                        center_xy=ctr_xy,
                        z_top=float(z_top),
                        height=float(h),
                        axes_xy=axes_xy,
                        half_extents=half_ext,
                        face_labs=face_labs,
                        face_lab_valid=face_valid,
                        points=cp,
                    ),
                )
            )
        if box_candidates:
            break

    if not box_candidates:
        raise NeedObservation("Unable to locate receptacle box on tabletop")
    box_candidates.sort(key=lambda item: -item[0])
    box = box_candidates[0][1]

    # Stage B: Segment tabletop pegs outside the tight box footprint (scale-adaptive height bound!)
    max_peg_h = max(0.068, min(0.085, box.height * 0.92))
    peg_band = (
        (u_pts[:, 2] > tz + 0.003)
        & (u_pts[:, 2] < tz + max_peg_h)
        & ~_inside_box_footprint(box, u_pts[:, :2], pad=0.0045)
    )
    p_pts = u_pts[peg_band]
    p_rgb = u_rgb[peg_band]
    raw_peg_comps = _connected_components_3d(p_pts, radius_m=0.0075)

    pegs: list[PegEstimate] = []
    for idx in raw_peg_comps:
        if len(idx) < 25:
            continue
        cp_raw = p_pts[idx]
        cr_raw = p_rgb[idx]
        # Reject robot pedestal base points outside the box footprint
        z_hi_raw = float(np.quantile(cp_raw[:, 2], 0.99))
        if _is_robot_pedestal(cp_raw, cp_raw.mean(axis=0)[:2], z_hi_raw, all_raw, obs, tz):
            continue

        # Split closely resting/touching pegs if wide cluster detected
        for cp, cr in _split_touching_pegs(cp_raw, cr_raw, tz):
            if len(cp) < 25:
                continue
            z_hi = float(np.quantile(cp[:, 2], 0.99))
            h = z_hi - tz
            if h < 0.004 or h > 0.075:
                continue

            top_m = cp[:, 2] > z_hi - min(0.0045, 0.35 * h)
            top_pts = cp[top_m] if int(top_m.sum()) >= 12 else cp
            xy_mm = (top_pts[:, :2] * 1000.0).astype(np.float32)
            (cx_mm, cy_mm), (w_mm, h_mm), ang_deg = cv2.minAreaRect(xy_mm)
            corners = cv2.boxPoints(((cx_mm, cy_mm), (w_mm, h_mm), ang_deg)) / 1000.0
            e0 = corners[1] - corners[0]
            e1 = corners[2] - corners[1]
            l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
            if l0 >= l1:
                major = unit(e0)
                length, width = l0, l1
            else:
                major = unit(e1)
                length, width = l1, l0

            # Scale-general elongated peg filter (covers short/long, slender/thick within 8cm gripper span)
            if length < 0.025 or length > 0.32 or width < 0.004 or width > 0.075:
                continue
            if length / max(width, 1e-4) < 1.6:
                continue

            # Canonicalize major_xy deterministically
            if major[0] < -1e-6 or (abs(major[0]) <= 1e-6 and major[1] < 0):
                major = -major

            ctr_xy = np.array([cx_mm / 1000.0, cy_mm / 1000.0], dtype=float)
            z_top_peg = float(np.median(top_pts[:, 2]))
            ctr_3d = np.array([ctr_xy[0], ctr_xy[1], tz + 0.5 * (z_top_peg - tz)], dtype=float)

            proj = (cp[:, :2] - ctr_xy) @ major
            pos_rgb = cr[proj > 0.12 * length]
            neg_rgb = cr[proj < -0.12 * length]
            lab_pos, q_pos = robust_region_lab(pos_rgb)
            lab_neg, q_neg = robust_region_lab(neg_rgb)

            pegs.append(
                PegEstimate(
                    center=ctr_3d,
                    z_top=z_top_peg,
                    height=float(z_top_peg - tz),
                    length=float(length),
                    width=float(width),
                    major_xy=major,
                    lab_pos=lab_pos,
                    lab_neg=lab_neg,
                    chroma_quality=min(q_pos, q_neg),
                    points=cp,
                    q_pos=q_pos,
                    q_neg=q_neg,
                )
            )

    return tz, box, pegs


def refine_peg_closeup(
    obs: Observation,
    approx_center_xy: np.ndarray,
    approx_major_xy: np.ndarray,
    table_z: float,
    approx_length: float,
    approx_height: float = 0.025,
    box: BoxEstimate | None = None,
) -> PegEstimate:
    """High-precision peg centerline, dimensions, and 3D Lab measurement from close-up wrist RGB-D."""
    cam = obs.cameras.get("wrist")
    if cam is None:
        raise NeedObservation("Close-up peg refinement requires wrist RGB-D")
    pts, uv = backproject(cam)
    rgb = cam.rgb[uv[:, 1], uv[:, 0]]
    radius = max(0.085, 0.65 * approx_length + 0.03)
    max_z = table_z + max(0.075, 1.8 * approx_height)
    mask = (
        (pts[:, 2] > table_z + 0.003)
        & (pts[:, 2] < max_z)
        & (np.linalg.norm(pts[:, :2] - approx_center_xy, axis=1) < radius)
    )
    if box is not None:
        mask &= ~_inside_box_footprint(box, pts[:, :2], pad=0.004)
    if int(mask.sum()) < 60:
        raise NeedObservation("Insufficient close-up wrist points on target peg")
    lp = pts[mask]
    lr = rgb[mask]

    up, ur = _voxel_downsample(lp, lr, voxel_m=0.0015)
    comps = _connected_components_3d(up, radius_m=0.006)
    best_comp = None
    best_dist = float("inf")
    for idx in comps:
        if len(idx) < 30:
            continue
        c_pts = up[idx]
        d = float(np.linalg.norm(c_pts[:, :2].mean(axis=0) - approx_center_xy))
        if d < best_dist:
            best_dist = d
            best_comp = idx
    if best_comp is None or best_dist > max(0.045, 0.45 * approx_length):
        raise NeedObservation("Target peg component lost in close-up view")

    cp = up[best_comp]
    tree = cKDTree(cp)
    dists, _ = tree.query(lp)
    full_sel = dists < 0.004
    fp = lp[full_sel]
    fr = lr[full_sel]

    z_hi = float(np.quantile(fp[:, 2], 0.99))
    h_est = max(0.004, z_hi - table_z)
    top_pts = fp[fp[:, 2] > z_hi - min(0.0035, 0.30 * h_est)]
    if len(top_pts) < 25:
        top_pts = fp

    xy_mm = (top_pts[:, :2] * 1000.0).astype(np.float32)
    (cx_mm, cy_mm), (w_mm, h_mm), ang_deg = cv2.minAreaRect(xy_mm)
    corners = cv2.boxPoints(((cx_mm, cy_mm), (w_mm, h_mm), ang_deg)) / 1000.0
    e0 = corners[1] - corners[0]
    e1 = corners[2] - corners[1]
    l0, l1 = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    if l0 >= l1:
        major = unit(e0)
        length, width = l0, l1
    else:
        major = unit(e1)
        length, width = l1, l0

    if float(major @ approx_major_xy) < 0:
        major = -major

    ctr_xy = np.array([cx_mm / 1000.0, cy_mm / 1000.0], dtype=float)
    z_top = float(np.median(top_pts[:, 2]))
    height = float(z_top - table_z)
    ctr_3d = np.array([ctr_xy[0], ctr_xy[1], table_z + 0.5 * height], dtype=float)

    proj = (fp[:, :2] - ctr_xy) @ major
    lab_pos, q_pos = robust_region_lab(fr[proj > 0.12 * length])
    lab_neg, q_neg = robust_region_lab(fr[proj < -0.12 * length])

    # Spotlight fallback: if wrist view is clipped by glare, fuse non-clipped pixels from front view
    if min(q_pos, q_neg) < 0.40 and "front" in obs.cameras:
        fcam = obs.cameras["front"]
        f_pts, f_uv = backproject(fcam)
        f_rgb = fcam.rgb[f_uv[:, 1], f_uv[:, 0]]
        f_mask = (
            (f_pts[:, 2] > table_z + 0.003)
            & (f_pts[:, 2] < max_z)
            & (np.linalg.norm(f_pts[:, :2] - ctr_xy, axis=1) < 0.65 * length)
        )
        if int(f_mask.sum()) >= 20:
            fp_f = f_pts[f_mask]
            fr_f = f_rgb[f_mask]
            fd, _ = tree.query(fp_f)
            near_f = fd < 0.006
            if int(near_f.sum()) >= 16:
                proj_f = (fp_f[near_f, :2] - ctr_xy) @ major
                lp_f, qp_f = robust_region_lab(fr_f[near_f][proj_f > 0.12 * length])
                ln_f, qn_f = robust_region_lab(fr_f[near_f][proj_f < -0.12 * length])
                if qp_f > q_pos:
                    lab_pos, q_pos = lp_f, qp_f
                if qn_f > q_neg:
                    lab_neg, q_neg = ln_f, qn_f

    return PegEstimate(
        center=ctr_3d,
        z_top=z_top,
        height=height,
        length=float(length),
        width=float(width),
        major_xy=major,
        lab_pos=lab_pos,
        lab_neg=lab_neg,
        chroma_quality=min(q_pos, q_neg),
        points=cp,
        q_pos=q_pos,
        q_neg=q_neg,
    )


def measure_held_peg_in_tcp(
    obs: Observation,
    peg_height_m: float,
    table_z: float,
    *,
    peg_length_m: float = 0.12,
    peg_width_m: float = 0.025,
) -> HeldPegFrame:
    """Measure the held protruding peg's exact 3D axis and centerline in TCP-local coordinates via pure wrist depth."""
    cam = obs.cameras.get("wrist")
    if cam is None:
        raise NeedObservation("Held peg calibration requires wrist RGB-D")
    pts, _ = backproject(cam)
    R_tcp = Rotation.from_euler("xyz", obs.tcp[3:]).as_matrix()
    loc = (pts - obs.tcp[:3]) @ R_tcp

    # Scale-proportional protrusion crop: clears parallel fingers (+0.021m) up to full peg length + margin
    x_hi_crop = max(0.14, float(peg_length_m) + 0.04)
    y_lim = max(0.040, 1.5 * float(peg_width_m) + 0.015)
    z_lim = max(0.040, 1.5 * float(peg_height_m) + 0.015)
    min_world_z = max(table_z + 0.045, float(obs.tcp[2]) - z_lim - 0.01)

    mask = (
        (pts[:, 2] > min_world_z)
        & (loc[:, 0] > 0.021)
        & (loc[:, 0] < x_hi_crop)
        & (np.abs(loc[:, 1]) < y_lim)
        & (np.abs(loc[:, 2]) < z_lim)
    )
    lp = loc[mask]
    if len(lp) < 80:
        raise NeedObservation(f"Insufficient protruding held-peg depth points ({len(lp)})")

    x_min, x_max = np.quantile(lp[:, 0], [0.02, 0.985])
    if x_max - x_min < 0.014:
        raise NeedObservation("Protruding peg span too short for reliable axis calibration")

    n_bins = max(5, min(14, int((x_max - x_min) / 0.0045)))
    edges = np.linspace(x_min + 0.002, x_max - 0.002, n_bins + 1)
    cx_list, cy_list, cz_list, w_list = [], [], [], []
    for i in range(n_bins):
        sl = lp[(lp[:, 0] >= edges[i]) & (lp[:, 0] < edges[i + 1])]
        if len(sl) < 14:
            continue
        zt = float(np.quantile(sl[:, 2], 0.05))
        top_sl = sl[sl[:, 2] <= zt + 0.0025]
        if len(top_sl) < 10:
            continue
        y0, y1 = np.quantile(top_sl[:, 1], [0.02, 0.98])
        if y1 - y0 < 0.003:
            continue
        cx_list.append(0.5 * (edges[i] + edges[i + 1]))
        cy_list.append(0.5 * (y0 + y1))
        cz_list.append(float(np.median(top_sl[:, 2])))
        w_list.append(y1 - y0)

    if len(cx_list) < 4:
        raise NeedObservation("Unable to fit protruding peg slices in TCP frame")

    cx = np.asarray(cx_list, dtype=float)
    cy = np.asarray(cy_list, dtype=float)
    cz = np.asarray(cz_list, dtype=float)

    ky, by = np.polyfit(cx, cy, 1)
    kz, bz = np.polyfit(cx, cz, 1)
    res_y = np.abs(cy - (ky * cx + by))
    res_z = np.abs(cz - (kz * cx + bz))
    inliers = (res_y < 0.003) & (res_z < 0.003)
    if int(inliers.sum()) >= 4:
        ky, by = np.polyfit(cx[inliers], cy[inliers], 1)
        kz, bz = np.polyfit(cx[inliers], cz[inliers], 1)

    axis_tcp = unit(np.array([1.0, ky, kz], dtype=float))
    y_at_tip = float(ky * x_max + by)
    z_top_at_tip = float(kz * x_max + bz)
    z_center_at_tip = float(z_top_at_tip + 0.5 * peg_height_m)

    return HeldPegFrame(
        axis_tcp=axis_tcp,
        x_tip=float(x_max),
        y_at_0=float(by),
        y_at_tip=y_at_tip,
        z_top_at_0=float(bz),
        z_top_at_tip=z_top_at_tip,
        z_center_at_tip=z_center_at_tip,
        width_m=float(np.median(w_list)),
        height_m=float(peg_height_m),
        n_points=int(len(lp)),
    )


def measure_box_aperture(
    obs: Observation,
    box_center_xy: np.ndarray,
    approx_inward_xy: np.ndarray,
    box_z_top: float,
    table_z: float,
    box_half_depth: float,
    box_half_width: float,
    *,
    camera_name: str = "wrist",
) -> ApertureEstimate:
    """Measure the exact vertical box face normal and 3D rectangular hole center/size purely from depth."""
    cam = obs.cameras.get(camera_name)
    if cam is None:
        raise NeedObservation(f"Aperture measurement requires {camera_name!r} RGB-D")
    cloud, uv = backproject(cam)
    if len(cloud) < 200:
        raise NeedObservation("Empty depth cloud for box aperture")

    approx_in = unit(np.asarray(approx_inward_xy, dtype=float)[:2])
    approx_u = np.array([approx_in[1], -approx_in[0]], dtype=float)
    origin_xy = np.asarray(box_center_xy, dtype=float)[:2]

    rel_xy = cloud[:, :2] - origin_xy
    c_in = rel_xy @ approx_in
    c_u_r = rel_xy @ approx_u
    c_z = cloud[:, 2]

    in_lo = -box_half_depth - 0.040
    in_hi = -box_half_depth + 0.035
    u_lim = max(0.024, box_half_width - 0.003)
    z_lo_face = table_z + 0.0025
    z_hi_face = box_z_top - 0.0025

    fmask = (
        (c_in > in_lo)
        & (c_in < in_hi)
        & (np.abs(c_u_r) < u_lim)
        & (c_z > z_lo_face)
        & (c_z < z_hi_face)
    )
    if int(fmask.sum()) < 70:
        raise NeedObservation(f"Insufficient box front-face support ({int(fmask.sum())} pts)")

    bins = np.arange(in_lo, in_hi + 0.001, 0.001)
    hist, edges = np.histogram(c_in[fmask], bins=bins)
    pk_idx = int(np.argmax(hist))
    if int(hist[pk_idx]) < 35:
        raise NeedObservation("No dominant vertical box front-face plane")
    pk_val = float(edges[pk_idx])
    face_pts = cloud[fmask][np.abs(c_in[fmask] - pk_val) < 0.004]
    if len(face_pts) < 50:
        raise NeedObservation("Too few front-face plane inliers")

    mean_xy = face_pts[:, :2].mean(axis=0)
    _, _, vt = np.linalg.svd(face_pts[:, :2] - mean_xy, full_matrices=False)
    n_in_2d = unit(vt[-1])
    if float(n_in_2d @ approx_in) < 0:
        n_in_2d = -n_in_2d
    if float(n_in_2d @ approx_in) < np.cos(np.radians(22.0)):
        n_in_2d = approx_in.copy()

    ax = np.array([n_in_2d[0], n_in_2d[1], 0.0], dtype=float)
    u = np.array([n_in_2d[1], -n_in_2d[0], 0.0], dtype=float)
    origin = np.array([origin_xy[0], origin_xy[1], 0.0], dtype=float)

    rel = cloud - origin
    ax_coord = rel @ ax
    u_coord = rel @ u

    face_ax_est = float(np.median((face_pts[:, :2] - origin_xy) @ n_in_2d))
    on_face = (
        (np.abs(ax_coord - face_ax_est) < 0.0025)
        & (np.abs(u_coord) < box_half_width + 0.015)
        & (c_z > z_lo_face)
        & (c_z < z_hi_face)
    )
    if int(on_face.sum()) < 50:
        raise NeedObservation("Refined box face plane lost support")
    face_ax = float(np.median(ax_coord[on_face]))
    fu0, fu1 = np.quantile(u_coord[on_face], [0.01, 0.99])
    fz0, fz1 = np.quantile(c_z[on_face], [0.01, 0.99])

    cam_pos = cam.camera_to_world[:3, 3]
    cam_ax = float((cam_pos - origin) @ ax)
    cam_u = float((cam_pos - origin) @ u)
    if cam_ax >= face_ax - 0.015:
        raise NeedObservation("Camera is not on the approach side of the box face")

    ray = cloud - cam_pos
    den = ray @ ax
    scale = np.divide(
        face_ax - cam_ax,
        den,
        out=np.full(len(den), np.nan, dtype=float),
        where=np.abs(den) > 1e-5,
    )
    hit = cam_pos + scale[:, None] * ray
    hu = (hit - origin) @ u
    hz = hit[:, 2]

    # Support openings all the way down to table-level (hz > table_z - 0.001) and near box roof
    gap = (
        (ax_coord > face_ax + 0.0025)
        & (scale > 0.0)
        & (hu > fu0 + 0.002)
        & (hu < fu1 - 0.002)
        & (hz > table_z - 0.001)
        & (hz < min(box_z_top - 0.002, fz1 + 0.001))
    )
    if int(gap.sum()) < 20:
        raise NeedObservation("No recessed aperture detected on box front face")

    img_mask = np.zeros(cam.depth_m.shape, dtype=np.uint8)
    img_mask[uv[gap, 1], uv[gap, 0]] = 1
    cnt, labels, stats, _ = cv2.connectedComponentsWithStats(img_mask)

    # Scale-proportional valid opening bounds relative to box face dimensions
    max_du = max(0.065, 0.94 * (2.0 * box_half_width))
    max_dz = max(0.065, 0.94 * max(0.03, box_z_top - table_z))

    candidates = []
    for k in range(1, cnt):
        area = int(stats[k, 4])
        if area < 20:
            continue
        sel = labels[uv[:, 1], uv[:, 0]] == k
        u_lo_ray, u_hi_ray = np.quantile(hu[sel], [0.01, 0.99])
        z_lo_ray, z_top_ray = np.quantile(hz[sel], [0.01, 0.99])
        du = u_hi_ray - u_lo_ray
        dz = z_top_ray - z_lo_ray
        if not (0.004 <= du <= max_du and 0.003 <= dz <= max_dz):
            continue
        candidates.append((area, sel, u_lo_ray, u_hi_ray, z_lo_ray, z_top_ray))

    if not candidates:
        raise NeedObservation("No valid aperture component found on box face")
    candidates.sort(key=lambda item: -item[0])
    area, sel, u_lo_ray, u_hi_ray, z_lo_ray, z_top = candidates[0]

    # Measure exact 3D tunnel floor z_floor (allowing table-level floors!) & 3D inner side wall.
    # Restrict ax_coord inside the box interior (< face_ax + 2.0 * box_half_depth) so rays exiting the
    # back of the box onto the rear table never contaminate the floor estimate.
    inner = (
        sel
        & (c_z >= table_z - 0.002)
        & (ax_coord < face_ax + max(0.05, 2.0 * box_half_depth))
    )
    d_face = max(0.02, face_ax - cam_ax)
    tan_pitch = max(0.0, (float(cam_pos[2]) - z_lo_ray) / d_face)
    z_obliq = max(table_z, float(z_lo_ray - 0.0025 * tan_pitch))

    if int(inner.sum()) >= 15:
        tz = c_z[inner]
        tu = u_coord[inner]

        # Restrict tunnel-floor search strictly to the LOWER band (at or below z_lo_ray + 3mm)
        # so depth noise, mid-height side walls, or beveled upper surfaces can never win!
        lower_cap = min(z_top - 0.003, z_lo_ray + 0.003)
        tz_low = tz[tz <= lower_cap]
        if len(tz_low) >= 10:
            lo_bin = max(table_z - 0.002, float(np.quantile(tz_low, 0.02)) - 0.001)
            hi_bin = float(lower_cap) + 0.0015
            if hi_bin > lo_bin + 0.002:
                # Noise-robust 1.5mm bins + pick lowest prominent flat-floor peak
                z_bins = np.arange(lo_bin, hi_bin + 0.0015, 0.0015)
                zh, zb = np.histogram(tz_low, bins=z_bins)
                # Smooth adjacent bins [1, 2, 1] for stability under 1.5-2mm depth noise
                if len(zh) >= 3:
                    zh_s = np.convolve(zh, [0.25, 0.5, 0.25], mode="same")
                else:
                    zh_s = zh.astype(float)
                pk_max = float(zh_s.max())
                prom = np.where(zh_s >= max(4.0, 0.45 * pk_max))[0]
                if len(prom) > 0 and pk_max >= max(5.0, 0.15 * len(tz_low)):
                    zj = int(prom[0])  # lowest prominent flat-floor peak
                    pk_val_z = float(zb[zj] + 0.00075)
                    fl_in = tz_low[np.abs(tz_low - pk_val_z) < 0.0025]
                    z_floor = float(np.median(fl_in)) if len(fl_in) >= 6 else pk_val_z
                else:
                    # Non-flat / circular / beveled floor: use lower quantile near obliquity bound
                    z_floor = float(np.quantile(tz_low, 0.08))
            else:
                z_floor = float(np.median(tz_low))
        else:
            z_floor = z_obliq

        # Correct lateral obliquity on far vertical side wall using direct 3D inner-wall points
        u_lo_3d, u_hi_3d = np.quantile(tu, [0.01, 0.99])
        u_mid_ray = 0.5 * (u_lo_ray + u_hi_ray)
        if cam_u < u_mid_ray - 0.003:
            u_left = float(u_lo_ray)
            u_right = float(max(u_hi_ray, u_hi_3d))
        elif cam_u > u_mid_ray + 0.003:
            u_left = float(min(u_lo_ray, u_lo_3d))
            u_right = float(u_hi_ray)
        else:
            u_left = float(min(u_lo_ray, u_lo_3d))
            u_right = float(max(u_hi_ray, u_hi_3d))
    else:
        z_floor = z_obliq
        u_left, u_right = float(u_lo_ray), float(u_hi_ray)

    width_m = float(u_right - u_left)
    height_m = float(z_top - z_floor)
    if width_m < 0.004 or height_m < 0.004:
        raise NeedObservation(f"Measured aperture too small ({width_m:.4f} x {height_m:.4f} m)")

    u_center = 0.5 * (u_left + u_right)
    z_center = 0.5 * (z_top + z_floor)
    face_point = origin + face_ax * ax
    hole_center = face_point + u_center * u + np.array([0.0, 0.0, z_center], dtype=float)

    return ApertureEstimate(
        face_point=face_point,
        inward_normal=ax,
        u_axis=u,
        hole_center=hole_center,
        width_m=width_m,
        height_m=height_m,
        z_top=float(z_top),
        z_floor=float(z_floor),
        face_ax_from_origin=float(face_ax),
        pixels=int(area),
    )


def measure_box_face_position(
    obs: Observation,
    aperture: ApertureEstimate,
    table_z: float,
    box_z_top: float,
    box_half_width: float = 0.045,
    *,
    camera_name: str = "wrist",
) -> float | None:
    """Track solid box front-face wall axial coordinate (excluding hole interior) to detect box push."""
    cam = obs.cameras.get(camera_name)
    if cam is None:
        return None
    cloud, _ = backproject(cam)
    if len(cloud) < 100:
        return None
    rel = cloud - aperture.face_point
    c_ax = rel @ aperture.inward_normal
    c_u = rel @ aperture.u_axis
    c_z = cloud[:, 2]

    # Exclude interior hole rectangle (proportional to measured aperture) and bound to actual box width!
    hole_u = float((aperture.hole_center - aperture.face_point) @ aperture.u_axis)
    hole_z = float(aperture.hole_center[2])
    in_hole = (
        (np.abs(c_u - hole_u) < 0.5 * aperture.width_m + 0.002)
        & (np.abs(c_z - hole_z) < 0.5 * aperture.height_m + 0.002)
    )
    u_lim = max(box_half_width + 0.008, abs(hole_u) + 0.5 * aperture.width_m + 0.015)

    mask = (
        (c_ax > -0.015)
        & (c_ax < 0.035)
        & (np.abs(c_u) < u_lim)
        & (c_z > table_z + 0.004)
        & (c_z < box_z_top - 0.003)
        & ~in_hole
    )
    if int(mask.sum()) < 50:
        return None
    vals = c_ax[mask]
    hist, edges = np.histogram(vals, bins=np.arange(-0.015, 0.036, 0.001))
    pk = float(edges[int(np.argmax(hist))])
    inliers = vals[np.abs(vals - pk) < 0.003]
    if len(inliers) < 35:
        return None
    return float(np.median(inliers))


def measure_tip_vs_hole_error(
    obs: Observation,
    aperture: ApertureEstimate,
    peg_height_m: float,
    *,
    peg_length_m: float = 0.12,
    peg_width_m: float = 0.025,
    camera_name: str = "wrist",
) -> tuple[float, float, float] | None:
    """Measure live (err_u_m, err_z_m, err_yaw_rad) from held peg distal tip to aperture center in the same frame.

    Moving TCP by (err_u_m * aperture.u_axis + [0, 0, err_z_m]) and rotating world yaw by +err_yaw_rad
    aligns the live protruding peg tip coaxially onto the measured aperture centerline.
    """
    cam = obs.cameras.get(camera_name)
    if cam is None:
        return None
    pts, _ = backproject(cam)
    if len(pts) < 100:
        return None
    R_tcp = Rotation.from_euler("xyz", obs.tcp[3:]).as_matrix()
    loc = (pts - obs.tcp[:3]) @ R_tcp
    rel_h = pts - aperture.hole_center
    ax_p = rel_h @ aperture.inward_normal
    u_p = rel_h @ aperture.u_axis

    x_hi_crop = max(0.14, float(peg_length_m) + 0.04)
    y_lim = max(0.035, 1.4 * float(peg_width_m) + 0.012)
    z_lim = max(0.035, 1.4 * float(peg_height_m) + 0.012)

    mask = (
        (loc[:, 0] > 0.021)
        & (loc[:, 0] < x_hi_crop)
        & (np.abs(loc[:, 1]) < y_lim)
        & (np.abs(loc[:, 2]) < z_lim)
        & (ax_p < -0.003)
    )
    if int(mask.sum()) < 50:
        return None
    pp = pts[mask]
    ax_m = ax_p[mask]
    u_m = u_p[mask]

    z_top_peg = float(np.quantile(pp[:, 2], 0.96))
    top_sel = pp[:, 2] >= z_top_peg - 0.0025
    if int(top_sel.sum()) < 25:
        return None
    ax_t = ax_m[top_sel]
    u_t = u_m[top_sel]
    z_t = pp[top_sel, 2]

    ax_hi = float(np.quantile(ax_t, 0.985))
    ax_lo = float(np.quantile(ax_t, 0.05))
    tip_window = min(0.016, max(0.008, 0.25 * max(0.02, ax_hi - ax_lo)))
    tip_sel = ax_t >= ax_hi - tip_window
    if int(tip_sel.sum()) < 14:
        return None

    tu0, tu1 = np.quantile(u_t[tip_sel], [0.02, 0.98])
    tip_u_ctr = 0.5 * (tu0 + tu1)
    tip_z_top = float(np.median(z_t[tip_sel]))
    tip_z_ctr = tip_z_top - 0.5 * float(peg_height_m)

    # Fit live longitudinal slope du/dax along protruding peg shaft to measure exact live yaw misalignment
    err_yaw_rad = 0.0
    if ax_hi - ax_lo > 0.024:
        edges = np.linspace(ax_lo + 0.002, ax_hi - 0.002, 8)
        xs, us = [], []
        for i in range(len(edges) - 1):
            sl = (ax_t >= edges[i]) & (ax_t < edges[i + 1])
            if int(sl.sum()) >= 10:
                a0, a1 = np.quantile(u_t[sl], [0.02, 0.98])
                xs.append(0.5 * (edges[i] + edges[i + 1]))
                us.append(0.5 * (a0 + a1))
        if len(xs) >= 4:
            slope_u = float(np.polyfit(xs, us, 1)[0])
            err_yaw_rad = float(np.clip(np.arctan(slope_u), -np.radians(4.0), np.radians(4.0)))

    err_u = float(-tip_u_ctr)
    err_z = float(aperture.hole_center[2]) - tip_z_ctr
    if abs(err_u) > 0.020 or abs(err_z) > 0.020:
        return None
    return err_u, err_z, err_yaw_rad
