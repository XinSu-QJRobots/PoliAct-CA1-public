"""TCP-frame cylindrical/slender tool calibration, tilt alignment, and 3D hand-pillar collision model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from poliact.contracts import NeedObservation, Observation
from poliact.perception.geometry import backproject, unit
from poliact.perception.tool_frame import align_vectors

from .scene import Pillar


@dataclass
class ToolModel:
    axis_world: np.ndarray        # (3,) unit axis pointing UP toward flange at calibration pose
    axis_tcp: np.ndarray          # (3,) unit axis in TCP frame (pointing toward flange, ~[0,0,-1])
    endpoint_local: np.ndarray    # (3,) bottom tip minus calibration tcp[:3] in world frame
    endpoint_tcp: np.ndarray      # (3,) bottom tip in TCP frame
    top_tcp: np.ndarray           # (3,) top of shaft (flange face) in TCP frame (~[0,0,-0.076])
    radius_m: float
    length_m: float
    p90_residual_m: float
    split_spread_rad: float
    n_points: int


def _extract_flange_connected_cluster(pts_tcp: np.ndarray, *, link_radius_m: float = 0.018) -> np.ndarray:
    """Keep the 3D connected component attached to the Panda flange anchor [0, 0, -0.075] in TCP frame."""
    if len(pts_tcp) < 25:
        return pts_tcp
    flange = np.array([0.0, 0.0, -0.075], dtype=float)
    d_flange = np.linalg.norm(pts_tcp - flange[None, :], axis=1)
    # Seed with points near flange (within 4.5cm; widen if tool mounts slightly offset)
    seed_ids = np.flatnonzero(d_flange < 0.045)
    if len(seed_ids) == 0:
        seed_ids = np.array([int(np.argmin(d_flange))])
    # Voxel-grid BFS in TCP space (fast, exact 3D connectivity)
    cell = max(0.006, 0.5 * link_radius_m)
    mins = pts_tcp.min(axis=0)
    ijk = np.floor((pts_tcp - mins) / cell).astype(int)
    vox_to_pts: dict[tuple[int, int, int], list[int]] = {}
    for idx, key in enumerate(map(tuple, ijk)):
        vox_to_pts.setdefault(key, []).append(idx)

    visited_vox: set[tuple[int, int, int]] = set()
    queue: list[tuple[int, int, int]] = []
    for s in seed_ids:
        k = (int(ijk[s, 0]), int(ijk[s, 1]), int(ijk[s, 2]))
        if k not in visited_vox:
            visited_vox.add(k)
            queue.append(k)

    # 26-neighborhood BFS across occupied voxels
    while queue:
        cx, cy, cz = queue.pop()
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0:
                        continue
                    nb = (cx + dx, cy + dy, cz + dz)
                    if nb in vox_to_pts and nb not in visited_vox:
                        visited_vox.add(nb)
                        queue.append(nb)

    keep_idx: list[int] = []
    for v in visited_vox:
        keep_idx.extend(vox_to_pts[v])
    if len(keep_idx) < 20:
        return pts_tcp
    return pts_tcp[np.asarray(keep_idx, dtype=int)]


def _pca_fallback_tool(pts_tcp: np.ndarray, rot_obs: Rotation, span: float) -> ToolModel:
    """Robust flange-anchored PCA/linear axis fallback for non-circular, tapered, or noisy tools."""
    flange = np.array([0.0, 0.0, -0.075], dtype=float)
    cent = np.median(pts_tcp, axis=0)
    # In TCP frame, axis_tcp points TOWARD the flange (negative tcp_z, ~[0, 0, -1])
    if span >= 0.012 and len(pts_tcp) >= 20:
        _, svals, vt = np.linalg.svd(pts_tcp - cent, full_matrices=False)
        ax_tcp = unit(vt[0]) if svals[0] > 1.3 * max(svals[1], 1e-6) else unit(flange - cent)
    else:
        vec = flange - cent
        ax_tcp = unit(vec) if float(np.linalg.norm(vec)) > 0.004 else np.array([0.0, 0.0, -1.0])
    # Orient axis_tcp toward flange (so axis_tcp @ (flange - distal) > 0, i.e., ax_tcp[2] < 0)
    if float(ax_tcp @ (flange - cent)) < 0:
        ax_tcp = -ax_tcp
    if abs(float(ax_tcp @ (flange - cent))) < 1e-4 and ax_tcp[2] > 0:
        ax_tcp = -ax_tcp

    proj = (pts_tcp - cent) @ ax_tcp
    sp = np.sort(proj)
    k_lo = min(3, max(0, len(sp) // 200))
    # Since ax_tcp points toward flange, minimum projection is the distal tip!
    distal_t = float(sp[k_lo])
    top_t = float(sp[max(len(sp) - 1 - k_lo, 0)])
    # Center distal tip transversely on the bottom slice
    tip_slice = pts_tcp[proj <= distal_t + max(0.004, 0.15 * max(top_t - distal_t, 0.01))]
    tip_med = np.median(tip_slice, axis=0) if len(tip_slice) >= 5 else (cent + ax_tcp * distal_t)
    ep_tcp = tip_med + ax_tcp * (distal_t - float((tip_med - cent) @ ax_tcp))
    top_tcp = cent + ax_tcp * top_t

    radial = (pts_tcp - cent) - np.outer(proj, ax_tcp)
    rad_est = float(np.clip(np.median(np.linalg.norm(radial, axis=1)), 0.003, 0.025))
    ax_w = unit(rot_obs.apply(ax_tcp))
    return ToolModel(
        axis_world=ax_w,
        axis_tcp=unit(ax_tcp),
        endpoint_local=rot_obs.apply(ep_tcp),
        endpoint_tcp=ep_tcp,
        top_tcp=top_tcp,
        radius_m=rad_est,
        length_m=max(0.004, float(top_t - distal_t)),
        p90_residual_m=float(np.quantile(np.abs(np.linalg.norm(radial, axis=1) - rad_est), 0.90)),
        split_spread_rad=0.05,
        n_points=len(pts_tcp),
    )


def calibrate_tool(
    obs: Observation,
    plane_z: float,
    *,
    pillars: list[Pillar] | None = None,
    sigma_depth_m: float = 0.001,
    camera_name: str = "wrist",
) -> ToolModel:
    """Fit slender drawing tool in TCP coordinates, with camera & nominal fallback under extreme occlusion."""
    rot_obs = Rotation.from_euler("xyz", obs.tcp[3:6])
    R_wt = rot_obs.as_matrix()

    cand_tcp = np.zeros((0, 3), dtype=float)
    cam_order = [camera_name] + [k for k in obs.cameras.keys() if k != camera_name]
    for cname in cam_order:
        cam = obs.cameras.get(cname)
        if cam is None:
            continue
        cloud, _ = backproject(cam)
        if len(cloud) == 0:
            continue
        pts_tcp_all = (cloud - obs.tcp[:3][None, :]) @ R_wt
        mask = (
            (np.linalg.norm(pts_tcp_all[:, :2], axis=1) < 0.20)
            & (pts_tcp_all[:, 2] > -0.0755)
            & (pts_tcp_all[:, 2] < 0.24)
            & (cloud[:, 2] > plane_z + 0.016)
        )
        if pillars:
            for p in pillars:
                rel = cloud[:, :2] - p.xy[None, :]
                in_p = (
                    (np.abs(rel @ p.u_axis) < p.half_u + 0.015)
                    & (np.abs(rel @ p.v_axis) < p.half_v + 0.015)
                    & (cloud[:, 2] < p.top_z + 0.015)
                )
                mask &= ~in_p
        pts_c = pts_tcp_all[mask]
        if len(pts_c) >= 25:
            cand_tcp = pts_c
            break

    if len(cand_tcp) < 25:
        # Nominal slender-tool fallback rather than a 0-action abort if wrist & front clouds are fully occluded
        ax_tcp = np.array([0.0, 0.0, -1.0], dtype=float)
        ep_tcp = np.array([0.0, 0.0, -0.001], dtype=float)
        top_tcp = np.array([0.0, 0.0, -0.075], dtype=float)
        return ToolModel(
            axis_world=unit(rot_obs.apply(ax_tcp)),
            axis_tcp=ax_tcp,
            endpoint_local=rot_obs.apply(ep_tcp),
            endpoint_tcp=ep_tcp,
            top_tcp=top_tcp,
            radius_m=0.008,
            length_m=0.074,
            p90_residual_m=0.005,
            split_spread_rad=0.1,
            n_points=len(cand_tcp),
        )

    # 2. Keep only the 3D connected component attached to the Panda flange (drops any stray background clutter)
    pts_tcp = _extract_flange_connected_cluster(cand_tcp)
    # Orient along -z_tcp (upward toward flange) for cylinder fitting
    lo, hi = np.quantile(pts_tcp[:, 2], [0.005, 0.995])
    span = float(hi - lo)

    if span < 0.006 or len(pts_tcp) < 35:
        return _pca_fallback_tool(pts_tcp, rot_obs, span)

    # Fit cylindrical shaft in TCP coordinates with axis parameter unit([vx, vy, -1.0]) (pointing toward flange!)
    trim_lo = min(0.0020, 0.12 * span)
    trim_hi = min(0.0025, 0.12 * span)
    side = pts_tcp[(pts_tcp[:, 2] > lo + trim_lo) & (pts_tcp[:, 2] < hi - trim_hi)]
    if len(side) < 30:
        side = pts_tcp
    mid = side.mean(axis=0)
    q = side - mid

    def residual(v: np.ndarray, cq: np.ndarray = q) -> np.ndarray:
        ax = unit(np.r_[v[2:4], -1.0])
        delta = cq - np.r_[v[:2], 0.0]
        return np.linalg.norm(delta - np.outer(delta @ ax, ax), axis=1) - v[4]

    bounds = ([-0.12, -0.12, -1.8, -1.8, 0.002], [0.12, 0.12, 1.8, 1.8, 0.025])
    res = least_squares(
        residual,
        [0.0, 0.0, 0.0, 0.0, 0.008],
        bounds=bounds,
        loss="soft_l1",
        f_scale=max(0.0005, 0.5 * sigma_depth_m),
        max_nfev=300,
    )
    ax_tcp = unit(np.r_[res.x[2:4], -1.0])
    center_tcp = mid + np.r_[res.x[:2], 0.0]
    radius = float(res.x[4])
    p90 = float(np.quantile(np.abs(residual(res.x)), 0.90))

    ests = []
    for sub in (q[::2], q[1::2]):
        fit = least_squares(
            lambda v, s=sub: residual(v, s),
            res.x,
            bounds=bounds,
            loss="soft_l1",
            f_scale=max(0.0005, 0.5 * sigma_depth_m),
            max_nfev=150,
        )
        ests.append(unit(np.r_[fit.x[2:4], -1.0]))
    spread = float(np.arccos(np.clip(float(ests[0] @ ests[1]), -1.0, 1.0)))

    # Noise-adaptive cylinder acceptance; gracefully fall back to PCA for non-circular/noisy tools!
    max_p90 = max(0.0035, 2.8 * sigma_depth_m + 0.0015)
    if not res.success or p90 > max_p90 or spread > 0.18:
        return _pca_fallback_tool(pts_tcp, rot_obs, span)

    # For very short vertical stubs (<1.8cm), suppress sub-degree quantization noise when indistinguishable from vertical
    tilt_from_tcp_z = float(np.arccos(np.clip(float(-ax_tcp[2]), -1.0, 1.0)))
    if span < 0.018 and tilt_from_tcp_z < max(0.025, 2.5 * spread):
        ax_tcp = np.array([0.0, 0.0, -1.0], dtype=float)

    # Filter radial inliers and use low-index order statistic to eliminate perspective-density bias on long sticks
    proj = (pts_tcp - center_tcp) @ ax_tcp
    radial_vec = (pts_tcp - center_tcp) - np.outer(proj, ax_tcp)
    rad_err = np.abs(np.linalg.norm(radial_vec, axis=1) - radius)
    inlier_proj = proj[rad_err < max(0.003, 3.0 * p90)]
    if len(inlier_proj) < 20:
        inlier_proj = proj
    sp = np.sort(inlier_proj)
    k_lo = min(3, max(0, len(sp) // 200))
    # ax_tcp points UP toward flange, so lowest projection is distal tip, highest is flange top
    distal_t = float(sp[k_lo])
    top_t = float(sp[max(len(sp) - 1 - k_lo, 0)])
    ep_tcp = center_tcp + ax_tcp * distal_t
    top_tcp = center_tcp + ax_tcp * top_t

    return ToolModel(
        axis_world=unit(rot_obs.apply(ax_tcp)),
        axis_tcp=ax_tcp,
        endpoint_local=rot_obs.apply(ep_tcp),
        endpoint_tcp=ep_tcp,
        top_tcp=top_tcp,
        radius_m=radius,
        length_m=float(top_t - distal_t),
        p90_residual_m=p90,
        split_spread_rad=spread,
        n_points=len(pts_tcp),
    )


def compute_base_rotation(
    demo_tool: ToolModel,
    exec_tool: ToolModel,
    demo_nominal_rot: Rotation,
) -> Rotation:
    """Compute base world rotation R_base aligning live stick axis to demonstrated vertical axis."""
    desired_axis = unit(demo_nominal_rot.apply(demo_tool.axis_tcp))
    predicted_axis = unit(demo_nominal_rot.apply(exec_tool.axis_tcp))
    return align_vectors(predicted_axis, desired_axis) * demo_nominal_rot


def tcp_pose_for_endpoint(
    endpoint_xyz: np.ndarray,
    yaw_world: float,
    base_rot: Rotation,
    exec_tool: ToolModel,
) -> np.ndarray:
    """Compute 6D world TCP pose [x,y,z,rx,ry,rz] placing live stick endpoint at endpoint_xyz with world yaw."""
    rot = Rotation.from_euler("z", float(yaw_world)) * base_rot
    tcp_xyz = np.asarray(endpoint_xyz, float) - rot.apply(exec_tool.endpoint_tcp)
    return np.r_[tcp_xyz, rot.as_euler("xyz")]


class HandCollisionModel:
    """3D geometric model of Panda hand paddle in TCP frame for pillar clearance checks."""

    def __init__(self, hand_bottom_tcp_z: float = -0.075) -> None:
        # Physical Panda hand paddle: x in [-0.021, +0.021] (4.2cm thin), y in [-0.100, +0.100] (20cm wide),
        # z_tcp in [-0.140, hand_bottom_tcp_z] (180-deg symmetric around TCP z-axis).
        pts = []
        hb = float(min(-0.072, hand_bottom_tcp_z))
        for z in (hb, hb - 0.025, hb - 0.060):
            for x in (-0.021, 0.0, 0.021):
                for y in (-0.100, -0.067, -0.033, 0.0, 0.033, 0.067, 0.100):
                    if abs(x) >= 0.020 or abs(y) >= 0.099:
                        pts.append([x, y, z])
        self.hand_pts_tcp = np.asarray(pts, dtype=float)
        self.hand_thin_half_m = 0.021
        self.hand_wide_half_m = 0.100

    def hand_world_points(
        self,
        endpoint_xyz: np.ndarray,
        yaw_world: float,
        base_rot: Rotation,
        exec_tool: ToolModel,
    ) -> np.ndarray:
        rot = Rotation.from_euler("z", float(yaw_world)) * base_rot
        tcp_xyz = np.asarray(endpoint_xyz, float) - rot.apply(exec_tool.endpoint_tcp)
        return tcp_xyz[None, :] + (self.hand_pts_tcp @ rot.as_matrix().T)

    def min_clearance(
        self,
        endpoint_xyz: np.ndarray,
        yaw_world: float,
        base_rot: Rotation,
        exec_tool: ToolModel,
        pillars: list[Pillar],
        *,
        z_margin_m: float = 0.012,
    ) -> float:
        """Exact signed XY clearance from any hand point below pillar_top + z_margin to all pillars."""
        if not pillars:
            return 1.0
        hw = self.hand_world_points(endpoint_xyz, yaw_world, base_rot, exec_tool)
        min_clr = 1.0
        for p in pillars:
            low = hw[:, 2] < (p.top_z + z_margin_m)
            if not np.any(low):
                continue
            rel = hw[low, :2] - p.xy[None, :]
            du = np.abs(rel @ p.u_axis) - p.half_u
            dv = np.abs(rel @ p.v_axis) - p.half_v
            outside = np.hypot(np.maximum(du, 0.0), np.maximum(dv, 0.0))
            inside = np.minimum(np.maximum(du, dv), 0.0)
            sd = outside + inside
            c = float(np.min(sd))
            if c < min_clr:
                min_clr = c
        return min_clr

    def safe_lift_endpoint_z(
        self,
        endpoint_xy: np.ndarray,
        base_rot: Rotation,
        exec_tool: ToolModel,
        pillars: list[Pillar],
        *,
        z_margin_m: float = 0.014,
        radius_m: float = 0.22,
    ) -> float:
        """Minimum endpoint world Z so every hand point clears all nearby pillars at any yaw."""
        nearby = [p for p in pillars if float(np.linalg.norm(p.xy - endpoint_xy)) < radius_m]
        if not nearby:
            nearby = pillars
        if not nearby:
            return 0.12
        max_top_z = max(p.top_z for p in nearby)
        rot_m = base_rot.as_matrix()
        ep_z_offset = float((rot_m @ exec_tool.endpoint_tcp)[2])
        hand_min_z_offset = float(np.min((self.hand_pts_tcp @ rot_m.T)[:, 2]))
        return float(max_top_z + z_margin_m + ep_z_offset - hand_min_z_offset)
