"""E(3)/Sim(3)-equivariant tabletop perception, non-exclusive classification, and baseline-relative activation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import label as cc_label

from poliact.contracts import Camera, Detection, Observation
from poliact.perception.color import color_name, hsv as rgb_to_hsv
from poliact.perception.geometry import backproject, project, unit


@dataclass(frozen=True)
class WorkspaceFrame:
    """Rigid-equivariant support-plane coordinate frame derived from calibrated cameras."""

    support_center: np.ndarray  # (3,)
    support_normal: np.ndarray  # (3,) unit upward normal
    support_z: float
    left_axis: np.ndarray  # (3,) unit horizontal vector toward robot's left
    forward_axis: np.ndarray  # (3,) unit horizontal vector from robot toward front camera
    table_uv_min: np.ndarray  # (2,) support bounds in (forward_axis, left_axis) plane coords
    table_uv_max: np.ndarray  # (2,)

    def world_to_uv(self, pts: np.ndarray) -> np.ndarray:
        """Project world 3D points (..., 3) onto support-plane (forward, left) coordinates."""
        rel = np.asarray(pts, float) - self.support_center
        u = rel @ self.forward_axis
        v = rel @ self.left_axis
        return np.stack([u, v], axis=-1)

    def uv_to_world(self, uv: np.ndarray, height_m: float = 0.0) -> np.ndarray:
        """Map support-plane (u, v) + height above support to world 3D coordinates."""
        uv_a = np.asarray(uv, float)
        return (
            self.support_center
            + uv_a[..., 0:1] * self.forward_axis
            + uv_a[..., 1:2] * self.left_axis
            + float(height_m) * self.support_normal
        )

    def in_table_bounds(self, pts: np.ndarray, margin_m: float = 0.04) -> np.ndarray:
        """SE(3)-equivariant check whether world points lie within the observed tabletop extent."""
        uv = self.world_to_uv(pts)
        return (
            (uv[..., 0] >= self.table_uv_min[0] - margin_m)
            & (uv[..., 0] <= self.table_uv_max[0] + margin_m)
            & (uv[..., 1] >= self.table_uv_min[1] - margin_m)
            & (uv[..., 1] <= self.table_uv_max[1] + margin_m)
        )


@dataclass(frozen=True)
class RingBaseline:
    """Inactive appearance baseline measured for a specific ring at initialization."""

    mean_chroma: np.ndarray  # (3,) normalized RGB chroma vector
    p90_sat: float
    median_min_ch: float
    bg_min_ch: float
    bg_mean_chroma: np.ndarray  # (3,)
    measured: bool = True


@dataclass
class InitialScene:
    """Classified initial tabletop entities grounded at start of episode."""

    frame: WorkspaceFrame
    rings: dict[str, dict[str, Any]]  # {"left": ..., "right": ...}
    button: dict[str, Any] | None
    cubes: list[dict[str, Any]]
    target_cube: dict[str, Any] | None
    ring_candidates: list[dict[str, Any]] | None = None


def _project_onto_plane(vec: np.ndarray, normal: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, float)
    n = unit(normal)
    return v - float(np.dot(v, n)) * n


def build_workspace_frame(obs: Observation, support: dict[str, Any]) -> WorkspaceFrame:
    """Construct an SE(3)-equivariant tabletop frame from support plane & camera extrinsics."""
    center = np.asarray(support["center"], float)
    normal = unit(np.asarray(support["normal"], float))
    if normal[2] < 0.0:
        normal = -normal
    sup_z = float(center[2])

    left_vec = None
    fwd_vec = None
    if "front" in obs.cameras:
        front_cam = obs.cameras["front"]
        front_right = _project_onto_plane(front_cam.camera_to_world[:3, 0], normal)
        if np.linalg.norm(front_right) > 1e-4:
            left_vec = unit(front_right)
        front_origin = front_cam.camera_to_world[:3, 3]
        to_front = _project_onto_plane(front_origin - np.asarray(obs.tcp[:3], float), normal)
        if np.linalg.norm(to_front) > 1e-4:
            fwd_vec = unit(to_front)
            if left_vec is None:
                left_vec = unit(np.cross(normal, fwd_vec))
    if left_vec is None and "wrist" in obs.cameras:
        wrist_cam = obs.cameras["wrist"]
        wrist_left = _project_onto_plane(-wrist_cam.camera_to_world[:3, 0], normal)
        if np.linalg.norm(wrist_left) > 1e-4:
            left_vec = unit(wrist_left)
    if left_vec is None:
        left_vec = np.array([0.0, 1.0, 0.0], float)
    if fwd_vec is None:
        fwd_vec = unit(np.cross(left_vec, normal))
    # Ensure exact orthonormal right-handed planar basis (fwd, left, normal)
    fwd_vec = unit(_project_onto_plane(np.cross(left_vec, normal), normal))
    left_vec = unit(np.cross(normal, fwd_vec))

    # Measure observed support tabletop bounds directly in (forward_axis, left_axis) plane coords
    table_uvs: list[np.ndarray] = []
    for cname in ("front", "wrist"):
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        pts, _ = backproject(cam, stride=4)
        if len(pts) == 0:
            continue
        rel = pts - center
        plane_d = np.abs(rel @ normal)
        on_table = plane_d < 0.006
        if np.any(on_table):
            rel_t = rel[on_table]
            table_uvs.append(np.stack([rel_t @ fwd_vec, rel_t @ left_vec], axis=-1))
    if table_uvs:
        all_uv = np.vstack(table_uvs)
        uv_min = np.percentile(all_uv, 1, axis=0)
        uv_max = np.percentile(all_uv, 99, axis=0)
    else:
        uv_min = np.array([-0.45, -0.45], float)
        uv_max = np.array([0.45, 0.45], float)

    return WorkspaceFrame(
        support_center=center,
        support_normal=normal,
        support_z=sup_z,
        left_axis=left_vec,
        forward_axis=fwd_vec,
        table_uv_min=uv_min,
        table_uv_max=uv_max,
    )


def _rotation_invariant_xy_span(
    obs: Observation,
    det: Detection,
    frame: WorkspaceFrame,
) -> tuple[float, float]:
    """Estimate rotation-invariant (major, minor) horizontal footprint via 2D PCA on object points."""
    pts_list: list[np.ndarray] = []
    top_z = float(det.features.get("top_z", det.xyz[2] + det.size[2] / 2.0))
    top_h = top_z - frame.support_z
    h_lo = max(0.002, min(0.006, 0.25 * top_h))
    for cname, bbox in det.views.items():
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        H, W = cam.depth_m.shape
        x0, y0, x1, y1 = [int(v) for v in bbox]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        mask = np.zeros((H, W), dtype=bool)
        mask[y0:y1, x0:x1] = True
        pts, _ = backproject(cam, mask)
        if len(pts) == 0:
            continue
        h_above = (pts - frame.support_center) @ frame.support_normal
        on_obj = (h_above >= h_lo) & (h_above <= top_h + 0.012)
        if int(np.sum(on_obj)) >= 8:
            pts_list.append(frame.world_to_uv(pts[on_obj]))

    if not pts_list:
        sz = np.asarray(det.size, float)
        return float(max(sz[0], sz[1])), float(min(sz[0], sz[1]))

    uv = np.vstack(pts_list)
    if len(uv) < 8:
        sz = np.asarray(det.size, float)
        return float(max(sz[0], sz[1])), float(min(sz[0], sz[1]))

    centered = uv - np.median(uv, axis=0)
    cov = np.cov(centered.T)
    if cov.shape != (2, 2) or not np.isfinite(cov).all():
        sz = np.asarray(det.size, float)
        return float(max(sz[0], sz[1])), float(min(sz[0], sz[1]))
    _, eigvecs = np.linalg.eigh(cov)
    proj = centered @ eigvecs
    spans = np.percentile(proj, 97, axis=0) - np.percentile(proj, 3, axis=0)
    major = float(max(spans[0], spans[1]))
    minor = float(min(spans[0], spans[1]))
    if major < 1e-4:
        sz = np.asarray(det.size, float)
        return float(max(sz[0], sz[1])), float(min(sz[0], sz[1]))
    return major, minor


def _is_on_tabletop(det: Detection, obs: Observation, frame: WorkspaceFrame) -> bool:
    """Filter out gripper self-detections and far robot base using SE(3)-equivariant geometry."""
    xyz = np.asarray(det.xyz, float)
    top_z = float(det.features.get("top_z", xyz[2] + det.size[2] / 2.0))
    bot_z = float(det.features.get("bottom_z", xyz[2] - det.size[2] / 2.0))
    top_h = top_z - frame.support_z
    bot_h = bot_z - frame.support_z

    if float(np.linalg.norm(xyz - np.asarray(obs.tcp[:3], float))) < 0.085:
        return False
    if top_h <= 0.0015 or top_h > 0.16 or bot_h > 0.040:
        return False
    if not bool(frame.in_table_bounds(xyz, margin_m=0.04)):
        return False
    if float(max(det.size[0], det.size[1])) > 0.16 and top_h > 0.065:
        return False
    return True


def _backproject_grid(cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Backproject full camera grid to (H, W, 3) world coordinates and valid mask."""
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
    valid = np.isfinite(d) & (d > 0.05) & (d < 3.0)
    return pts_w, valid


def _detect_rings_depth_slice_multiview(
    obs: Observation,
    frame: WorkspaceFrame,
    *,
    h_min_m: float = 0.0018,
    h_max_m: float = 0.022,
    min_diam_m: float = 0.032,
    max_diam_m: float = 0.16,
) -> list[dict[str, Any]]:
    """Multi-view geometry-only detector for flat circular markers in the low depth slice."""
    raw_cands: list[dict[str, Any]] = []
    for cname in ("front", "wrist"):
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        pts_w, valid = _backproject_grid(cam)
        h_above = (pts_w - frame.support_center) @ frame.support_normal
        in_bounds = frame.in_table_bounds(pts_w, margin_m=0.03)

        low_slice = valid & in_bounds & (h_above > h_min_m) & (h_above < h_max_m)
        tall_pts = pts_w[valid & in_bounds & (h_above > h_max_m + 0.002) & (h_above < 0.14)]

        labeled, n = cc_label(low_slice)
        for idx in range(1, n + 1):
            m = labeled == idx
            cnt = int(m.sum())
            if cnt < 25:
                continue
            p = pts_w[m]
            uv = frame.world_to_uv(p)
            uv_med = np.median(uv, axis=0)
            sz_uv = np.percentile(uv, 97, axis=0) - np.percentile(uv, 3, axis=0)
            max_uv = float(max(sz_uv[0], sz_uv[1]))
            min_uv = float(min(sz_uv[0], sz_uv[1]))
            if not (min_diam_m <= max_uv <= max_diam_m and min_uv / max(max_uv, 1e-6) >= 0.55):
                continue
            xy = np.median(p[:, :2], axis=0)
            # Exclude skirts of tall volumetric tabletop objects
            if len(tall_pts) > 0:
                d_tall = np.hypot(tall_pts[:, 0] - xy[0], tall_pts[:, 1] - xy[1])
                if int(np.sum(d_tall < max(0.020, 0.35 * max_uv))) > 10:
                    continue
            top_z = float(np.percentile(p[:, 2], 90))
            top_h = top_z - frame.support_z
            if top_h / max(max_uv, 1e-6) > 0.38:
                continue
            raw_cands.append(
                {
                    "xyz": np.array([float(xy[0]), float(xy[1]), top_z], float),
                    "size": np.array([float(sz_uv[0]), float(sz_uv[1]), max(0.002, top_h)], float),
                    "top_z": top_z,
                    "top_h": top_h,
                    "radius_m": 0.5 * max_uv,
                    "score": float(cnt) * (min_uv / max(max_uv, 1e-6)),
                    "detection": None,
                }
            )

    # Fuse multi-view candidates within 5cm
    raw_cands.sort(key=lambda c: c["score"], reverse=True)
    fused: list[dict[str, Any]] = []
    for c in raw_cands:
        if all(float(np.linalg.norm(c["xyz"][:2] - f["xyz"][:2])) > 0.05 for f in fused):
            fused.append(c)
    return fused


def _measure_ring_surface_pixels(
    obs: Observation,
    center_xy: np.ndarray,
    frame: WorkspaceFrame,
    *,
    ring_top_z: float | None = None,
    radius_m: float = 0.036,
    cameras: tuple[str, ...] = ("front", "wrist"),
) -> tuple[np.ndarray, np.ndarray]:
    """Extract unoccluded RGB pixels on a ring's calibrated 3D surface and on the surrounding tabletop."""
    ring_rgbs: list[np.ndarray] = []
    bg_rgbs: list[np.ndarray] = []

    span = max(radius_m * 2.15, 0.075)
    grid = np.linspace(-span, span, 33, dtype=np.float32)
    gx, gy = np.meshgrid(grid + float(center_xy[0]), grid + float(center_xy[1]))
    dist = np.hypot(gx - float(center_xy[0]), gy - float(center_xy[1]))

    r_mask = dist <= radius_m * 0.96
    b_mask = (dist >= radius_m * 1.35) & (dist <= radius_m * 2.05)

    ring_z = float(ring_top_z) if ring_top_z is not None else float(frame.support_z + 0.008)
    ring_h = max(0.002, ring_z - frame.support_z)
    z_tol_ring = max(0.007, min(0.014, 0.85 * ring_h + 0.003))
    bg_z = frame.support_z
    pts_ring = np.stack([gx[r_mask], gy[r_mask], np.full(int(r_mask.sum()), ring_z, dtype=np.float32)], axis=-1)
    pts_bg = np.stack([gx[b_mask], gy[b_mask], np.full(int(b_mask.sum()), bg_z, dtype=np.float32)], axis=-1)

    for cname in cameras:
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        H, W = cam.depth_m.shape
        K = cam.intrinsics
        R = cam.camera_to_world[:3, :3]
        t = cam.camera_to_world[:3, 3]

        for pts_target, expected_z, z_tol, bucket in (
            (pts_ring, ring_z, z_tol_ring, ring_rgbs),
            (pts_bg, bg_z, 0.0065, bg_rgbs),
        ):
            uv, cam_z = project(cam, pts_target)
            z_arr = np.asarray(cam_z, float)
            valid = np.isfinite(z_arr) & (z_arr > 0.05) & np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
            if not np.any(valid):
                continue
            uv_v = uv[valid]
            u = np.round(uv_v[:, 0]).astype(int)
            v = np.round(uv_v[:, 1]).astype(int)
            ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if not np.any(ok):
                continue
            u_ok, v_ok = u[ok], v[ok]
            lin = v_ok * W + u_ok
            _, uniq_idx = np.unique(lin, return_index=True)
            u_ok, v_ok = u_ok[uniq_idx], v_ok[uniq_idx]

            d = cam.depth_m[v_ok, u_ok]
            finite = np.isfinite(d) & (d > 0.05)
            if not np.any(finite):
                continue
            u_ok, v_ok, d = u_ok[finite], v_ok[finite], d[finite]
            xc = (u_ok - float(K[0, 2])) * d / float(K[0, 0])
            yc = (v_ok - float(K[1, 2])) * d / float(K[1, 1])
            p_w = np.stack([xc, yc, d], axis=-1) @ R.T + t
            unocc = np.abs(p_w[:, 2] - expected_z) <= z_tol
            if int(np.sum(unocc)) >= 8:
                bucket.append(cam.rgb[v_ok[unocc], u_ok[unocc]].astype(np.float32))
        if ring_rgbs and sum(len(a) for a in ring_rgbs) >= 40:
            break

    ring_arr = np.vstack(ring_rgbs) if ring_rgbs else np.zeros((0, 3), np.float32)
    bg_arr = np.vstack(bg_rgbs) if bg_rgbs else np.zeros((0, 3), np.float32)
    return ring_arr, bg_arr


def capture_ring_baseline(
    obs: Observation,
    center_xy: np.ndarray,
    frame: WorkspaceFrame,
    *,
    ring_top_z: float,
    radius_m: float,
) -> RingBaseline:
    """Capture the inactive appearance distribution of a ring and its surrounding tabletop."""
    ring_rgb, bg_rgb = _measure_ring_surface_pixels(
        obs, center_xy, frame, ring_top_z=ring_top_z, radius_m=radius_m
    )
    has_ring = len(ring_rgb) >= 24
    has_bg = len(bg_rgb) >= 24
    if len(ring_rgb) >= 12:
        mx = np.maximum(np.max(ring_rgb, axis=1), 1.0)
        mn = np.min(ring_rgb, axis=1)
        sat = (mx - mn) / mx
        chroma = ring_rgb / np.maximum(ring_rgb.sum(axis=1, keepdims=True), 1.0)
        mean_chroma = np.median(chroma, axis=0)
        p90_sat = float(np.percentile(sat, 90))
        med_min = float(np.median(mn))
    else:
        mean_chroma = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], float)
        p90_sat = 0.05
        med_min = 120.0

    if len(bg_rgb) >= 12:
        bg_min = float(np.median(np.min(bg_rgb, axis=1)))
        bg_chroma = np.median(bg_rgb / np.maximum(bg_rgb.sum(axis=1, keepdims=True), 1.0), axis=0)
    else:
        bg_min = 60.0
        bg_chroma = np.array([0.45, 0.30, 0.25], float)

    return RingBaseline(
        mean_chroma=mean_chroma,
        p90_sat=p90_sat,
        median_min_ch=med_min,
        bg_min_ch=max(1.0, bg_min),
        bg_mean_chroma=bg_chroma,
        measured=bool(has_ring and has_bg),
    )


def measure_ring_activation(
    obs: Observation,
    center_xy: np.ndarray,
    frame: WorkspaceFrame,
    *,
    ring_top_z: float | None = None,
    radius_m: float = 0.036,
    baseline: RingBaseline | None = None,
) -> dict[str, Any]:
    """Baseline-relative, spotlight-immune surface albedo activation detector for a target ring.

    Physical invariant (works for ANY 1-channel or 2-channel activation pigment, e.g. red, green,
    blue, yellow, orange, cyan, magenta, while remaining immune to additive colored spotlights,
    global brightness scaling, global colored ambient tint, and pre-colored inactive rings):
    - An additive spotlight increases 1-2 RGB channels on BOTH ring and tabletop without crushing
      the unlit channel below the ambient-scaled baseline minimum channel.
    - A global colored ambient tint scales the surrounding tabletop's minimum channel proportionally
      to the ring's minimum channel.
    - True surface albedo activation shifts pixel chromaticity strongly away from the ring's own
      t=0 baseline chromaticity (accounting for any live tabletop chromaticity shift) AND crushes
      at least one RGB channel far below both pixel brightness and the ambient-scaled baseline.
    """
    ring_rgb, bg_rgb = _measure_ring_surface_pixels(
        obs, center_xy, frame, ring_top_z=ring_top_z, radius_m=radius_m
    )
    n_px = int(len(ring_rgb))
    if n_px < 12:
        return {
            "visible": False,
            "n_pixels": n_px,
            "activated": False,
            "albedo_shift_frac": 0.0,
        }

    mx = np.maximum(np.max(ring_rgb, axis=1), 1.0)
    mn = np.min(ring_rgb, axis=1)
    sat = (mx - mn) / mx
    chroma = ring_rgb / np.maximum(ring_rgb.sum(axis=1, keepdims=True), 1.0)

    if baseline is None:
        base_chroma = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], float)
        base_p90_sat = 0.10
        base_min_ch = 110.0
        base_bg_min = 60.0
        base_bg_chroma = np.array([0.45, 0.30, 0.25], float)
    else:
        base_chroma = baseline.mean_chroma
        base_p90_sat = baseline.p90_sat
        base_min_ch = baseline.median_min_ch
        base_bg_min = baseline.bg_min_ch
        base_bg_chroma = baseline.bg_mean_chroma

    # Estimate live ambient minimum-channel scaling and chromaticity shift from surrounding tabletop
    if len(bg_rgb) >= 12:
        live_bg_min = float(np.median(np.min(bg_rgb, axis=1)))
        min_light_scale = float(np.clip(live_bg_min / max(base_bg_min, 1.0), 0.15, 4.0))
        live_bg_chroma = np.median(bg_rgb / np.maximum(bg_rgb.sum(axis=1, keepdims=True), 1.0), axis=0)
        bg_chroma_shift = live_bg_chroma - base_bg_chroma
    else:
        min_light_scale = 1.0
        bg_chroma_shift = np.zeros(3, float)

    # Subtract tabletop lighting chromaticity drift so a global colored lamp/spotlight doesn't mimic albedo shift
    ring_chroma_adj = chroma - 0.5 * bg_chroma_shift
    chroma_dist = np.linalg.norm(ring_chroma_adj - base_chroma, axis=1)
    raw_chroma_dist = np.linalg.norm(chroma - base_chroma, axis=1)
    eff_chroma_dist = np.minimum(chroma_dist, raw_chroma_dist)

    if base_p90_sat < 0.35:
        # Inactive ring is achromatic (gray/white): require high saturation, strong chromaticity shift
        # away from baseline, AND strong suppression of minimum channel relative to ambient-scaled baseline!
        # Works uniformly for 1-channel (red/green/blue) AND 2-channel (yellow/orange/cyan/magenta) activation.
        expected_min_ch = max(12.0, base_min_ch * min_light_scale)
        albedo_shifted = (
            (mx > 30.0)
            & (sat >= 0.58)
            & (eff_chroma_dist >= 0.24)
            & (mn <= 0.42 * expected_min_ch)
            & (mn <= 0.42 * mx)
        )
    else:
        # Inactive ring already carries saturated colored bands: require genuine hue/chromaticity transition
        # away from the ring's own t=0 baseline (prevents permanently-True false activations!).
        albedo_shifted = (mx > 30.0) & (eff_chroma_dist >= 0.28)

    albedo_shift_frac = float(np.mean(albedo_shifted))
    activated = bool(albedo_shift_frac >= 0.20)

    return {
        "visible": True,
        "n_pixels": n_px,
        "activated": activated,
        "albedo_shift_frac": round(albedo_shift_frac, 4),
    }


def _cube_color_score(obs: Observation, det: Detection, target_color: str, frame: WorkspaceFrame) -> float:
    """Compute lighting- and spotlight-robust target-color match score for a 3D cube detection."""
    base_bonus = 0.35 if str(det.color or "").lower() == target_color else 0.0

    rgb_samples: list[np.ndarray] = []
    top_z = float(det.features.get("top_z", det.xyz[2] + det.size[2] / 2.0))
    for cname, bbox in det.views.items():
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        H, W = cam.depth_m.shape
        x0, y0, x1, y1 = [int(v) for v in bbox]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        mask = np.zeros((H, W), dtype=bool)
        mask[y0:y1, x0:x1] = True
        pts, uv = backproject(cam, mask)
        if len(pts) == 0:
            continue
        h_above = (pts - frame.support_center) @ frame.support_normal
        on_obj = (h_above > 0.010) & (h_above <= (top_z - frame.support_z) + 0.010)
        if int(np.sum(on_obj)) >= 6:
            rgb_samples.append(cam.rgb[uv[on_obj, 1], uv[on_obj, 0]].astype(np.float32))

    if not rgb_samples:
        return base_bonus

    rgb = np.vstack(rgb_samples)
    h_norm, s, v = rgb_to_hsv(rgb)
    h = h_norm * 360.0
    med_rgb = np.median(rgb, axis=0)

    if target_color == "red":
        m = ((h <= 18.0) | (h >= 340.0)) & (s >= 0.35) & (v >= 0.12)
        r_dom = (rgb[:, 0] > 1.35 * np.maximum(rgb[:, 1], rgb[:, 2])) & (rgb[:, 0] > 30.0)
        score = 0.65 * float(np.mean(m & r_dom)) + 0.35 * float(np.mean(rgb[:, 0] / np.maximum(rgb.sum(axis=1), 1.0)))
    elif target_color == "green":
        m = (h >= 75.0) & (h <= 165.0) & (s >= 0.30) & (v >= 0.12)
        g_dom = (rgb[:, 1] > 1.25 * np.maximum(rgb[:, 0], rgb[:, 2])) & (rgb[:, 1] > 30.0)
        score = 0.65 * float(np.mean(m & g_dom)) + 0.35 * float(np.mean(rgb[:, 1] / np.maximum(rgb.sum(axis=1), 1.0)))
    elif target_color == "blue":
        m = (h >= 195.0) & (h <= 265.0) & (s >= 0.30) & (v >= 0.12)
        b_dom = (rgb[:, 2] > 1.25 * np.maximum(rgb[:, 0], rgb[:, 1])) & (rgb[:, 2] > 30.0)
        score = 0.65 * float(np.mean(m & b_dom)) + 0.35 * float(np.mean(rgb[:, 2] / np.maximum(rgb.sum(axis=1), 1.0)))
    elif target_color == "yellow":
        m = (h >= 40.0) & (h <= 75.0) & (s >= 0.35) & (v >= 0.15)
        score = float(np.mean(m))
    elif target_color == "orange":
        m = (h >= 15.0) & (h <= 42.0) & (s >= 0.35) & (v >= 0.15)
        score = float(np.mean(m))
    elif target_color == "purple":
        m = (h >= 265.0) & (h <= 335.0) & (s >= 0.25) & (v >= 0.12)
        score = float(np.mean(m))
    elif target_color == "cyan":
        m = (h >= 165.0) & (h <= 205.0) & (s >= 0.30) & (v >= 0.12)
        score = float(np.mean(m))
    elif target_color == "pink":
        m = ((h >= 315.0) | (h <= 15.0)) & (s >= 0.15) & (s <= 0.70) & (v >= 0.45)
        score = float(np.mean(m))
    elif target_color == "white":
        m = (s <= 0.22) & (v >= 0.65)
        score = float(np.mean(m))
    elif target_color == "black":
        m = v <= 0.22
        score = float(np.mean(m))
    elif target_color == "gray":
        m = (s <= 0.22) & (v > 0.22) & (v < 0.70)
        score = float(np.mean(m))
    else:
        cname = color_name(med_rgb)
        score = 1.0 if cname == target_color else 0.0

    if color_name(med_rgb) == target_color:
        score += 0.35
    return float(score + base_bonus)


def _safe_top_anchor(ctx: Any, obs: Observation, det: Detection) -> dict[str, Any] | None:
    try:
        anc = ctx.perception.top_surface_anchor(obs, det)
        if isinstance(anc, dict) and "xyz_m" in anc:
            return anc
    except Exception:
        pass
    return None


def _build_volumetric_candidates(
    ctx: Any,
    obs: Observation,
    table_dets: list[Detection],
    frame: WorkspaceFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate flat planar rings from volumetric tabletop entities using rotation- & scale-invariant geometry."""
    ring_cands: list[dict[str, Any]] = []
    vol_cands: list[dict[str, Any]] = []

    for det in table_dets:
        xyz = np.asarray(det.xyz, float)
        sz = np.asarray(det.size, float)
        top_z = float(det.features.get("top_z", xyz[2] + sz[2] / 2.0))
        top_h = top_z - frame.support_z
        major_xy, minor_xy = _rotation_invariant_xy_span(obs, det, frame)
        aspect_xy = minor_xy / max(major_xy, 1e-6)
        anc = _safe_top_anchor(ctx, obs, det)
        anc_xyz = np.asarray(anc["xyz_m"], float) if anc is not None else xyz.copy()
        anc_span = np.asarray(anc["span_xy_m"], float) if (anc is not None and "span_xy_m" in anc) else np.array([major_xy, minor_xy])
        cap_span = float(max(anc_span))
        cap_ratio = cap_span / max(major_xy, 1e-6)
        height_ratio = top_h / max(major_xy, 1e-6)

        # Flat planar target marker: low height-to-diameter ratio, thin vertical profile, nearly circular
        if (
            0.0015 < top_h < 0.026
            and sz[2] < 0.018
            and height_ratio < 0.36
            and 0.032 <= major_xy <= 0.16
            and aspect_xy >= 0.58
        ):
            ring_cands.append(
                {
                    "xyz": np.array([float(anc_xyz[0]), float(anc_xyz[1]), top_z], float),
                    "size": sz,
                    "top_z": top_z,
                    "top_h": top_h,
                    "radius_m": 0.5 * major_xy,
                    "score": aspect_xy * (1.0 if len(det.views) >= 2 else 0.7),
                    "detection": det,
                }
            )
            continue

        # Volumetric tabletop object (either button OR cube — NEVER discard prematurely!)
        if top_h >= 0.014 and 0.015 <= major_xy <= 0.13:
            is_achromatic = str(det.color or "").lower() in ("gray", "grey", "white", "black", "silver")
            # Structural button likelihood: stepped cap (cap_ratio < 0.78), wider-than-tall profile
            # (height_ratio < 0.68), square/round base, achromatic housing bonus.
            stepped_bonus = max(0.0, 0.82 - cap_ratio) * 2.2 if cap_ratio < 0.80 else 0.0
            flat_vol_bonus = max(0.0, 0.72 - height_ratio) * 1.6 if height_ratio < 0.72 else 0.0
            achrom_bonus = 0.30 if is_achromatic else 0.0
            view_bonus = 0.10 if len(det.views) >= 2 else 0.0
            button_score = stepped_bonus + flat_vol_bonus + achrom_bonus + view_bonus
            # Penalize cube-like objects (height_ratio ~ 0.9-1.1 AND cap_ratio ~ 0.85-1.05)
            if height_ratio > 0.76 and cap_ratio > 0.78:
                button_score -= 0.50

            vol_cands.append(
                {
                    "xyz": xyz,
                    "anchor_xyz": anc_xyz,
                    "top_z": float(anc_xyz[2]) if anc is not None else top_z,
                    "height_m": top_h,
                    "size": sz,
                    "major_xy": major_xy,
                    "minor_xy": minor_xy,
                    "cap_ratio": cap_ratio,
                    "height_ratio": height_ratio,
                    "radius_m": 0.5 * major_xy,
                    "color": str(det.color or "").lower(),
                    "button_score": float(button_score),
                    "detection": det,
                }
            )
    return ring_cands, vol_cands


def _split_button_and_cubes(
    obs: Observation,
    vol_cands: list[dict[str, Any]],
    target_color: str | None,
    frame: WorkspaceFrame,
    *,
    allow_sole_button: bool = False,
    min_button_score: float = 0.45,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Select at most one structural stop button from the volumetric pool; keep all others as cubes."""
    if not vol_cands:
        return None, []

    widths = [v["major_xy"] for v in vol_cands]
    med_w = float(np.median(widths)) if widths else 0.04

    scored_btn: list[tuple[float, int]] = []
    for i, v in enumerate(vol_cands):
        rel_w_bonus = 0.25 if (len(vol_cands) >= 2 and v["major_xy"] > 1.25 * med_w) else 0.0
        target_penalty = 0.0
        if target_color and target_color not in ("gray", "grey", "white", "black", "silver"):
            cscore = _cube_color_score(obs, v["detection"], target_color, frame)
            if cscore > 0.85 and v["cap_ratio"] > 0.72:
                target_penalty = -0.60
        total_b = v["button_score"] + rel_w_bonus + target_penalty
        scored_btn.append((total_b, i))

    scored_btn.sort(key=lambda item: item[0], reverse=True)
    best_b_score, best_b_idx = scored_btn[0]

    # When only 1 volumetric object is visible during initial grounding (allow_sole_button=False),
    # never strip a physically graspable object into a button and leave cubes=[].
    best_v = vol_cands[best_b_idx]
    sole_is_graspable = (
        len(vol_cands) == 1
        and not allow_sole_button
        and best_v["minor_xy"] <= 0.078
        and best_v["major_xy"] <= 0.098
        and best_v["height_ratio"] >= 0.45
    )

    button = None
    if best_b_score >= min_button_score and not sole_is_graspable:
        b = best_v
        button = {
            "xyz": b["anchor_xyz"].copy(),
            "top_z": b["top_z"],
            "size": b["size"].copy(),
            "radius_m": b["radius_m"],
            "score": best_b_score,
            "detection": b["detection"],
        }
        remaining = [v for idx, v in enumerate(vol_cands) if idx != best_b_idx]
    else:
        remaining = list(vol_cands)

    graspable = [
        v for v in remaining
        if v["minor_xy"] <= 0.078 and v["major_xy"] <= 0.098 and v["height_ratio"] >= 0.45
    ]
    cubes = graspable if graspable else remaining

    return button, cubes


def classify_initial_scene(
    ctx: Any,
    obs: Observation,
    target_color: str | None,
) -> InitialScene:
    """Detect and structurally classify target rings, stop button, and cubes."""
    support = ctx.perception.estimate_support(obs)
    if support is None:
        raise RuntimeError("Failed to estimate tabletop support plane")
    frame = build_workspace_frame(obs, support)

    dets = ctx.perception.detect(obs)
    table_dets = [d for d in dets if _is_on_tabletop(d, obs, frame)]

    ring_cands, vol_cands = _build_volumetric_candidates(ctx, obs, table_dets, frame)

    # Multi-view depth-slice fallback if Perception.detect found fewer than 2 target rings
    if len(ring_cands) < 2:
        slice_rings = _detect_rings_depth_slice_multiview(obs, frame)
        for sr in slice_rings:
            min_dedup = max(0.035, 0.75 * sr["radius_m"] * 2.0)
            if all(float(np.hypot(sr["xyz"][0] - rc["xyz"][0], sr["xyz"][1] - rc["xyz"][1])) > min_dedup for rc in ring_cands):
                ring_cands.append(sr)

    # Select the 2 best physically distinct rings (scale-adaptive minimum separation)
    ring_cands.sort(key=lambda r: r["score"], reverse=True)
    chosen_rings: list[dict[str, Any]] = []
    for rc in ring_cands:
        if all(
            float(np.hypot(rc["xyz"][0] - x["xyz"][0], rc["xyz"][1] - x["xyz"][1]))
            > max(0.045, 0.85 * (rc["radius_m"] + x["radius_m"]))
            for x in chosen_rings
        ):
            chosen_rings.append(rc)
        if len(chosen_rings) == 2:
            break

    rings_map: dict[str, dict[str, Any]] = {}
    if len(chosen_rings) == 2:
        proj0 = float(np.dot(chosen_rings[0]["xyz"] - frame.support_center, frame.left_axis))
        proj1 = float(np.dot(chosen_rings[1]["xyz"] - frame.support_center, frame.left_axis))
        if proj0 >= proj1:
            left_ring, right_ring = chosen_rings[0], chosen_rings[1]
        else:
            left_ring, right_ring = chosen_rings[1], chosen_rings[0]

        for side, rdict in (("left", left_ring), ("right", right_ring)):
            rdict["baseline"] = capture_ring_baseline(
                obs,
                rdict["xyz"][:2],
                frame,
                ring_top_z=float(rdict["top_z"]),
                radius_m=float(rdict["radius_m"]),
            )
            rings_map[side] = rdict

    button, cubes = _split_button_and_cubes(obs, vol_cands, target_color, frame)
    target_cube = select_target_cube(obs, cubes, target_color, frame)

    return InitialScene(
        frame=frame,
        rings=rings_map,
        button=button,
        cubes=cubes,
        target_cube=target_cube,
        ring_candidates=chosen_rings,
    )


def select_target_cube(
    obs: Observation,
    cubes: list[dict[str, Any]],
    target_color: str | None,
    frame: WorkspaceFrame,
) -> dict[str, Any] | None:
    """Pick the cube matching target_color robustly across lighting & spotlights, annotating match_score."""
    if not cubes:
        return None
    if not target_color:
        chosen = cubes[0]
        chosen["color_match_score"] = 0.5
        return chosen
    scored = [
        (_cube_color_score(obs, c["detection"], target_color, frame), idx, c)
        for idx, c in enumerate(cubes)
    ]
    for s, _, c in scored:
        c["color_match_score"] = float(s)
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][2]


def detect_live_volumetric(
    ctx: Any,
    obs: Observation,
    frame: WorkspaceFrame,
    target_color: str | None = None,
    *,
    allow_sole_button: bool = False,
    min_button_score: float = 0.45,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Detect live stop button and tabletop cubes cleanly using non-exclusive structural separation."""
    dets = ctx.perception.detect(obs)
    table_dets = [d for d in dets if _is_on_tabletop(d, obs, frame)]
    _, vol_cands = _build_volumetric_candidates(ctx, obs, table_dets, frame)
    return _split_button_and_cubes(
        obs,
        vol_cands,
        target_color,
        frame,
        allow_sole_button=allow_sole_button,
        min_button_score=min_button_score,
    )


def detect_map_button_candidate(
    ctx: Any,
    obs: Observation,
    frame: WorkspaceFrame,
    *,
    exclude_xys: list[np.ndarray] | None = None,
    target_color: str | None = None,
) -> dict[str, Any] | None:
    """Select the highest-posterior (MAP) stop-button candidate on the tabletop without fixed cutoff abstention.

    Used after completing swings and placing the cube down when no object exceeded the nominal
    button threshold (e.g. colored flush-capped/cylindrical stop button), excluding the known
    cube placement location first so we never press the placed cube when another candidate exists.
    """
    dets = ctx.perception.detect(obs)
    table_dets = [d for d in dets if _is_on_tabletop(d, obs, frame)]
    _, vol_cands = _build_volumetric_candidates(ctx, obs, table_dets, frame)
    if not vol_cands:
        return None
    excl = [np.asarray(p, float)[:2] for p in (exclude_xys or [])]
    filtered = [
        v for v in vol_cands
        if all(float(np.linalg.norm(np.asarray(v["anchor_xyz"], float)[:2] - p)) > 0.055 for p in excl)
    ]
    pool = filtered if filtered else vol_cands
    btn, _ = _split_button_and_cubes(
        obs,
        pool,
        target_color,
        frame,
        allow_sole_button=True,
        min_button_score=-1e9,
    )
    return btn
