"""Physical cylindrical drawing-stick calibration and vertical-axis orientation utilities."""
from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from poliact.contracts import NeedObservation, Observation
from poliact.perception.geometry import backproject, unit
from poliact.perception.tool_frame import align_vectors, cylinder_frame, observe_tool_frame
from .board import SupportPlane


def _largest_tcp_connected_cluster(points_local: np.ndarray, link_radius_m: float = 0.016) -> np.ndarray:
    """Isolate the coherent 3D connected component nearest the TCP shaft without truncating tilted tips."""
    p = np.asarray(points_local, dtype=float)
    if len(p) <= 40:
        return p
    # Seed from the points closest to the TCP/wrist mount region (origin in local coords)
    dists_origin = np.linalg.norm(p, axis=1)
    tree = cKDTree(p)
    visited = np.zeros(len(p), dtype=bool)

    best_comp: list[int] = []
    # Grow components starting from the closest unvisited points to TCP
    order = np.argsort(dists_origin)
    for start in order[: min(12, len(order))]:
        if visited[start]:
            continue
        comp: list[int] = []
        q: deque[int] = deque([int(start)])
        visited[start] = True
        while q:
            u = q.popleft()
            comp.append(u)
            for nb in tree.query_ball_point(p[u], link_radius_m):
                if not visited[nb]:
                    visited[nb] = True
                    q.append(int(nb))
        if len(comp) >= 30:
            # First coherent component nearest TCP is the mounted tool shaft
            best_comp = comp
            break
        if len(comp) > len(best_comp):
            best_comp = comp

    return p[best_comp] if len(best_comp) >= 25 else p


def _fit_general_cylinder(points_local: np.ndarray, radius_hint_m: float | None = None) -> dict[str, Any]:
    """Fit a cylindrical shaft in local world-aligned TCP coordinates without tilt or length truncation."""
    p = np.asarray(points_local, dtype=float).reshape(-1, 3)
    p = p[np.isfinite(p).all(1)]
    if len(p) < 30:
        raise NeedObservation("Insufficient points for shaft calibration")

    # Try standard cylinder_frame with relaxed span/residual first
    for min_span, max_res in [(0.008, 0.0014), (0.005, 0.0022)]:
        try:
            return cylinder_frame(p, min_span_m=min_span, max_residual_m=max_res)
        except NeedObservation:
            pass

    # PCA-initialized cylinder fit along principal axis (works at any tilt angle up to ~70 deg!)
    mid = p.mean(axis=0)
    q_all = p - mid
    _, eigvecs = np.linalg.eigh(np.cov(q_all.T))
    axis_init = eigvecs[:, -1]
    if axis_init[2] < 0:
        axis_init = -axis_init
    if abs(axis_init[2]) < 0.20:
        axis_init = unit(np.array([0.0, 0.0, 1.0]))

    # Trim extreme distal/proximal ends along the shaft axis (not world Z!) so tilted shafts keep full side support
    proj_init = q_all @ axis_init
    lo_a, hi_a = np.quantile(proj_init, [0.02, 0.98])
    span_axis = float(hi_a - lo_a)
    margin = min(0.0025, 0.12 * span_axis)
    side = p[(proj_init >= lo_a + margin) & (proj_init <= hi_a - margin)]
    if len(side) < 25:
        side = p

    mid_s = side.mean(axis=0)
    q = side - mid_s
    r_prior = float(np.clip(radius_hint_m if radius_hint_m is not None else 0.008, 0.003, 0.018))
    reg_weight = float(np.sqrt(len(q)) * 0.35) if span_axis < 0.024 else 0.0

    def residual(v: np.ndarray) -> np.ndarray:
        ax = unit(np.r_[v[2:4], 1.0])
        delta = q - np.r_[v[:2], 0.0]
        geom_res = np.linalg.norm(delta - np.outer(delta @ ax, ax), axis=1) - v[4]
        if reg_weight > 0.0:
            return np.r_[geom_res, reg_weight * (v[4] - r_prior)]
        return geom_res

    ax0 = axis_init[:2] / max(axis_init[2], 1e-6)
    res = least_squares(
        residual,
        [0.0, 0.0, float(np.clip(ax0[0], -2.8, 2.8)), float(np.clip(ax0[1], -2.8, 2.8)), r_prior],
        bounds=([-0.15, -0.15, -3.5, -3.5, 0.003], [0.15, 0.15, 3.5, 3.5, 0.022]),
        loss="soft_l1",
        f_scale=0.0008,
        max_nfev=250,
    )
    axis = unit(np.r_[res.x[2:4], 1.0])
    center = mid_s + np.r_[res.x[:2], 0.0]
    bottom = float(np.quantile((p - center) @ axis, 0.01))
    endpoint = center + axis * bottom
    geom_errs = np.abs(residual(res.x)[: len(q)])
    return {
        "axis": axis.tolist(),
        "visible_endpoint": endpoint.tolist(),
        "radius_m": float(res.x[4]),
        "span_z_m": float(np.ptp(p[:, 2])),
        "span_axis_m": span_axis,
        "p90_residual_m": float(np.quantile(geom_errs, 0.9)),
        "split_axis_spread_rad": 0.0,
        "points": int(len(p)),
    }


def _surface_clearance_height(support: SupportPlane, dot_h_top: float | None) -> float:
    """Minimum height above support plane that cleanly excludes table and dots without clipping low sticks."""
    if dot_h_top is not None:
        return max(0.010, float(dot_h_top) + 0.010)
    return 0.028


def calibrate_stick(
    obs: Observation,
    support: SupportPlane,
    *,
    camera_name: str = "wrist",
    dot_h_top: float | None = None,
    radius_hint_m: float | None = None,
) -> dict[str, Any]:
    """Calibrate rigid drawing stick axis and distal endpoint in TCP coordinates."""
    # Primary: platform calibrated tool_frame skill
    try:
        model = observe_tool_frame(obs, support.z_m, camera_name=camera_name)
        model["source"] = f"observe_tool_frame:{camera_name}"
        return model
    except NeedObservation:
        pass

    # Fallback: TCP-frame & 3D-connected-component extraction (handles long, short, heavily tilted, or low sticks)
    cam = obs.cameras.get(camera_name)
    if cam is None:
        raise NeedObservation(f"Camera {camera_name!r} missing for stick calibration")
    cloud, _ = backproject(cam)
    if len(cloud) == 0:
        raise NeedObservation("Empty point cloud for stick calibration")

    rot = Rotation.from_euler("xyz", obs.tcp[3:6])
    local_world = cloud - obs.tcp[:3]
    # Express in TCP frame so wrist-flange cut is invariant to wrist orientation (flange lies at z_tcp < -0.074)
    local_tcp = rot.inv().apply(local_world)
    h_cloud = support.height(cloud)
    min_h = _surface_clearance_height(support, dot_h_top)

    dist_3d = np.linalg.norm(local_world, axis=1)
    mask = (
        (dist_3d < 0.35)
        & (local_tcp[:, 2] > -0.074)
        & (h_cloud > min_h)
        & np.isfinite(cloud).all(1)
    )
    pts = local_world[mask]
    if len(pts) < 30:
        raise NeedObservation(f"Insufficient stick points in {camera_name} camera ({len(pts)})")

    # 3D connected component starting near TCP preserves full tilted/long shafts while dropping clutter
    pts = _largest_tcp_connected_cluster(pts, link_radius_m=0.016)
    result = _fit_general_cylinder(pts, radius_hint_m=radius_hint_m)
    result.update(
        axis_tcp=rot.inv().apply(result["axis"]).tolist(),
        endpoint_tcp_m=rot.inv().apply(result["visible_endpoint"]).tolist(),
        source=f"wide_fallback:{camera_name}",
    )
    return result


def calibrate_stick_from_front(
    obs: Observation,
    support: SupportPlane,
    *,
    dot_h_top: float | None = None,
    radius_hint_m: float | None = None,
) -> dict[str, Any]:
    """Calibrate stick from front camera using TCP-frame hand exclusion and 3D shaft clustering."""
    cam = obs.cameras.get("front")
    if cam is None:
        raise NeedObservation("Front camera missing for stick calibration")
    cloud, _ = backproject(cam)
    if len(cloud) == 0:
        raise NeedObservation("Empty front point cloud")

    rot = Rotation.from_euler("xyz", obs.tcp[3:6])
    local_world = cloud - obs.tcp[:3]
    local_tcp = rot.inv().apply(local_world)
    h_cloud = support.height(cloud)
    min_h = _surface_clearance_height(support, dot_h_top)

    # Full 3D spherical neighborhood below hand flange (never crops tilted 20-35cm shafts laterally)
    dist_3d = np.linalg.norm(local_world, axis=1)
    mask = (
        (dist_3d < 0.35)
        & (local_tcp[:, 2] > -0.070)
        & (h_cloud > min_h)
        & np.isfinite(cloud).all(1)
    )
    pts = local_world[mask]
    if len(pts) < 35:
        raise NeedObservation(f"Insufficient front-camera stick points ({len(pts)})")

    pts = _largest_tcp_connected_cluster(pts, link_radius_m=0.018)
    result = _fit_general_cylinder(pts, radius_hint_m=radius_hint_m)
    result.update(
        axis_tcp=rot.inv().apply(result["axis"]).tolist(),
        endpoint_tcp_m=rot.inv().apply(result["visible_endpoint"]).tolist(),
        source="front_fallback",
    )
    return result


def calibrate_stick_multiframe(
    frames: list[Observation],
    support: SupportPlane,
    *,
    dot_h_top: float | None = None,
    radius_hint_m: float | None = None,
) -> dict[str, Any]:
    """Calibrate stick across candidate demo frames, trying wrist first then front camera."""
    if not frames:
        raise NeedObservation("No frames for stick calibration")
    n = len(frames)
    probe_indices = [0]
    for frac in (0.15, 0.35, 0.65, 0.90):
        idx = min(n - 1, int(round(frac * (n - 1))))
        if idx not in probe_indices:
            probe_indices.append(idx)

    last_err: Exception | None = None
    for idx in probe_indices:
        for fn in (calibrate_stick, calibrate_stick_from_front):
            try:
                return fn(frames[idx], support, dot_h_top=dot_h_top, radius_hint_m=radius_hint_m)
            except NeedObservation as exc:
                last_err = exc
    raise last_err or NeedObservation("Stick calibration failed across candidate frames")


def stick_endpoint_world(tcp_pose: np.ndarray, tool_model: dict[str, Any]) -> np.ndarray:
    """Compute world 3D coordinates of the calibrated stick distal endpoint."""
    tcp = np.asarray(tcp_pose, dtype=float)
    rot = Rotation.from_euler("xyz", tcp[3:6])
    return tcp[:3] + rot.apply(np.asarray(tool_model["endpoint_tcp_m"], dtype=float))


def stick_axis_world(tcp_pose: np.ndarray, tool_model: dict[str, Any]) -> np.ndarray:
    """Compute world unit shaft axis pointing upward from tip toward wrist."""
    tcp = np.asarray(tcp_pose, dtype=float)
    rot = Rotation.from_euler("xyz", tcp[3:6])
    return unit(rot.apply(np.asarray(tool_model["axis_tcp"], dtype=float)))


def vertical_tcp_rotation(
    reference_tcp_rpy: np.ndarray,
    tool_model: dict[str, Any],
    table_normal: np.ndarray,
) -> Rotation:
    """Compute the minimum-angle geodesic TCP rotation aligning the physical stick axis with table_normal."""
    r_ref = Rotation.from_euler("xyz", np.asarray(reference_tcp_rpy, dtype=float))
    n_up = unit(np.asarray(table_normal, dtype=float))
    if n_up[2] < 0:
        n_up = -n_up
    axis_ref = unit(r_ref.apply(np.asarray(tool_model["axis_tcp"], dtype=float)))
    if float(axis_ref @ n_up) < 0:
        axis_ref = -axis_ref
    return align_vectors(axis_ref, n_up) * r_ref


def rotate_about_normal(r_base: Rotation, delta_yaw_rad: float, table_normal: np.ndarray) -> Rotation:
    """Rotate TCP around the vertical axis while keeping the cylindrical stick axis strictly vertical."""
    n_up = unit(np.asarray(table_normal, dtype=float))
    return Rotation.from_rotvec(float(delta_yaw_rad) * n_up) * r_base


def tcp_pose_for_endpoint(
    target_endpoint_world: np.ndarray,
    r_tcp: Rotation,
    tool_model: dict[str, Any],
) -> np.ndarray:
    """Solve 6-DoF TCP pose placing the stick's distal endpoint at target_endpoint_world."""
    end_tcp = np.asarray(tool_model["endpoint_tcp_m"], dtype=float)
    tcp_xyz = np.asarray(target_endpoint_world, dtype=float) - r_tcp.apply(end_tcp)
    return np.r_[tcp_xyz, r_tcp.as_euler("xyz")]
