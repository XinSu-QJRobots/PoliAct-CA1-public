"""Calibrated RGB-D slender-tool framing, planar landmark transfer, and local insertion geometry."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..contracts import NeedObservation, Observation, plain
from .geometry import backproject, unit


def pose_matrix(pose: Any) -> np.ndarray:
    t = np.eye(4)
    p = np.asarray(pose, float)
    t[:3, :3] = Rotation.from_euler("xyz", p[3:6]).as_matrix()
    t[:3, 3] = p[:3]
    return t


def matrix_pose(t: Any) -> np.ndarray:
    m = np.asarray(t, float)
    return np.r_[m[:3, 3], Rotation.from_matrix(m[:3, :3]).as_euler("xyz")]


def planar_similarity(
    source: Any,
    target: Any,
    *,
    max_residual_m: float = 0.004,
    ordered_chain: bool = False,
) -> dict[str, Any]:
    """Fit a 2D similarity transform (scale + rotation + translation) between matched planar landmarks."""
    a = np.asarray(source, float)[:, :2]
    b = np.asarray(target, float)[:, :2]
    if a.shape != b.shape or len(a) < 3 or not np.isfinite(np.r_[a, b]).all():
        raise NeedObservation("Matched finite planar landmarks required")
    x = a - a.mean(0)
    y = b - b.mean(0)
    if ordered_chain:
        for pts in (a, b):
            delta = np.diff(pts, axis=0)
            if np.any(delta[:, 1] <= 0.005) or np.linalg.norm(pts[-1] - pts[0]) < 0.02:
                raise NeedObservation("Ordered chain requires separated monotone correspondences")
        dot = float(np.sum(x * y))
        cross = float(np.sum(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]))
        norm = float(np.hypot(dot, cross))
        if norm < 1e-8:
            raise NeedObservation("Ordered chain orientation unresolved")
        c, d = dot / norm, cross / norm
        rot = np.array([[c, d], [-d, c]])
    else:
        if np.linalg.svd(x, compute_uv=False)[-1] < 0.01:
            raise NeedObservation("Planar landmarks are degenerate")
        u, _, vt = np.linalg.svd(x.T @ y)
        rot = u @ vt
        if np.linalg.det(rot) < 0:
            raise NeedObservation("Landmark correspondence implies a reflection")
    scale = float(np.sum((x @ rot) * y) / np.sum(x * x))
    shift = b.mean(0) - scale * a.mean(0) @ rot
    residual = np.linalg.norm(scale * a @ rot + shift - b, axis=1)
    if not 0.25 < scale < 4.0 or float(np.max(residual)) > max_residual_m:
        raise NeedObservation("Landmarks do not support a planar similarity transform")
    return {
        "rotation_xy": rot.tolist(),
        "scale": scale,
        "translation_xy_m": shift.tolist(),
        "max_residual_m": float(np.max(residual)),
    }


def cylinder_frame(points: Any, *, min_span_m: float = 0.009, max_residual_m: float = 0.001) -> dict[str, Any]:
    """Fit a cylindrical shaft from calibrated 3D points and return axis, radius, and distal tip."""
    p = np.asarray(points, float).reshape(-1, 3)
    p = p[np.isfinite(p).all(1)]
    if len(p) < 60:
        raise NeedObservation("Insufficient visible cylindrical tool surface")
    lo, hi = np.quantile(p[:, 2], [0.005, 0.99])
    if hi - lo < min_span_m:
        raise NeedObservation("Visible shaft span insufficient for orientation")
    side = p[(p[:, 2] > lo + 0.003) & (p[:, 2] < hi - 0.002)]
    if len(side) < 40:
        raise NeedObservation("Insufficient shaft side support")
    mid = side.mean(0)
    q = side - mid

    def residual(v: np.ndarray, cloud: np.ndarray = q) -> np.ndarray:
        axis = unit(np.r_[v[2:4], 1.0])
        delta = cloud - np.r_[v[:2], 0.0]
        return np.linalg.norm(delta - np.outer(delta @ axis, axis), axis=1) - v[4]

    result = least_squares(
        residual,
        [0, 0, 0, 0, 0.008],
        bounds=([-0.04, -0.04, -2, -2, 0.002], [0.04, 0.04, 2, 2, 0.02]),
        loss="soft_l1",
        f_scale=0.0005,
        max_nfev=200,
    )
    axis = unit(np.r_[result.x[2:4], 1.0])
    center = mid + np.r_[result.x[:2], 0.0]
    errors = np.abs(residual(result.x))
    radius = float(result.x[4])
    estimates = []
    for subset in (q[::2], q[1::2]):
        fit = least_squares(
            lambda v, s=subset: residual(v, s),
            result.x,
            bounds=([-0.04, -0.04, -2, -2, 0.002], [0.04, 0.04, 2, 2, 0.02]),
            loss="soft_l1",
            f_scale=0.0005,
            max_nfev=100,
        )
        estimates.append(unit(np.r_[fit.x[2:4], 1.0]))
    spread = float(np.arccos(np.clip(estimates[0] @ estimates[1], -1.0, 1.0)))
    radial = p - center - np.outer((p - center) @ axis, axis)
    radial_norm = np.linalg.norm(radial, axis=1)
    visible = radial_norm > radius * 0.6
    directions = radial[visible] / np.maximum(radial_norm[visible, None], 1e-12)
    angular_coverage = float(np.max(np.linalg.norm(directions - directions.mean(0), axis=1))) if len(directions) else 0.0
    if not result.success or float(np.quantile(errors, 0.9)) > max_residual_m or spread > 0.035 or angular_coverage < 0.35:
        raise NeedObservation("Visible shaft fit is ambiguous or inconsistent")
    bottom = float(np.quantile((p - center) @ axis, 0.005))
    endpoint = center + axis * bottom
    return {
        "axis": axis.tolist(),
        "visible_endpoint": endpoint.tolist(),
        "radius_m": radius,
        "span_z_m": float(hi - lo),
        "p90_residual_m": float(np.quantile(errors, 0.9)),
        "split_axis_spread_rad": spread,
        "points": len(p),
    }


def observe_tool_frame(observation: Observation, plane_z: float, *, camera_name: str = "wrist") -> dict[str, Any]:
    """Estimate a held cylindrical tool frame in TCP coordinates from calibrated RGB-D."""
    cam = observation.cameras.get(camera_name)
    if cam is None:
        raise NeedObservation(f"Calibrated {camera_name!r} RGB-D required for tool frame")
    cloud, _ = backproject(cam)
    local = cloud - observation.tcp[:3]
    mask = (np.linalg.norm(local[:, :2], axis=1) < 0.045) & (local[:, 2] > -0.10) & (local[:, 2] < 0.073) & (cloud[:, 2] > plane_z + 0.035)
    result = cylinder_frame(local[mask])
    rot = Rotation.from_euler("xyz", observation.tcp[3:])
    result.update(
        axis_tcp=rot.inv().apply(result["axis"]).tolist(),
        endpoint_tcp_m=rot.inv().apply(result["visible_endpoint"]).tolist(),
        ref=plain(observation.ref),
    )
    return result


def align_vectors(source: Any, target: Any) -> Rotation:
    a = unit(source)
    b = unit(target)
    cross = np.cross(a, b)
    angle = float(np.arctan2(np.linalg.norm(cross), float(a @ b)))
    if angle > np.pi / 2.0:
        raise NeedObservation("Tool orientation correction exceeds 90 degrees")
    return Rotation.from_rotvec(cross / max(float(np.linalg.norm(cross)), 1e-12) * angle)


def transfer_contact_frame(
    source_model: dict[str, Any],
    live_model: dict[str, Any],
    source_contact_pose: Any,
    source_marker: Any,
    target_marker: Any,
    registration: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Transfer a demonstrated tool-to-marker contact pose under planar scene similarity."""
    pose = np.asarray(source_contact_pose, float)
    a = np.asarray(source_marker, float)
    b = np.asarray(target_marker, float)
    scene = np.eye(3)
    scene[:2, :2] = np.asarray(registration["rotation_xy"], float).T
    old = Rotation.from_euler("xyz", pose[3:6])
    nominal = Rotation.from_matrix(scene) * old
    desired_axis = nominal.apply(source_model["axis_tcp"])
    predicted_axis = nominal.apply(live_model["axis_tcp"])
    rotation = align_vectors(predicted_axis, desired_axis) * nominal
    relation = pose[:3] + old.apply(source_model["endpoint_tcp_m"]) - a
    relation[:2] = float(registration["scale"]) * relation[:2] @ np.asarray(registration["rotation_xy"], float)
    tcp = b + relation - rotation.apply(live_model["endpoint_tcp_m"])
    return np.r_[tcp, rotation.as_euler("xyz")], {
        "desired_axis": desired_axis.tolist(),
        "predicted_axis_after_correction": rotation.apply(live_model["axis_tcp"]).tolist(),
        "visible_endpoint_marker_relation_m": relation.tolist(),
    }


def held_surface(observation: Observation, *, radius_m: float = 0.14, min_z_m: float = 0.10) -> np.ndarray:
    """Extract saturated raised surface points attached near the TCP in TCP-local coordinates."""
    clouds = []
    for camera in observation.cameras.values():
        rgb = camera.rgb.astype(float)
        sat = (rgb.max(2) - rgb.min(2)) / np.maximum(rgb.max(2), 1.0)
        cloud, _ = backproject(camera, (sat > 0.22) & (rgb.max(2) > 40))
        cloud = cloud[(cloud[:, 2] > min_z_m) & (np.linalg.norm(cloud - observation.tcp[:3], axis=1) < radius_m)]
        if len(cloud) < 16:
            continue
        cloud = cloud[np.linspace(0, len(cloud) - 1, min(384, len(cloud))).astype(int)]
        clouds.append((cloud - observation.tcp[:3]) @ Rotation.from_euler("xyz", observation.tcp[3:]).as_matrix())
    if not clouds:
        raise NeedObservation("No raised visible held surface at inspection pose")
    merged = np.concatenate(clouds)
    if np.linalg.norm(np.ptp(merged, axis=0)) < 0.035:
        raise NeedObservation("Held surface has insufficient extent for registration")
    return merged


def fit_attachment(source: Any, current: Any) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute a small-displacement rigid ICP alignment between TCP-local held surfaces."""
    a = np.asarray(source, float)
    b = np.asarray(current, float)
    tree = cKDTree(b)
    best: tuple[np.ndarray, dict[str, Any]] | None = None
    for shift in (np.zeros(3), np.median(b, axis=0) - np.median(a, axis=0)):
        t = np.eye(4)
        t[:3, 3] = shift
        for _ in range(20):
            q = a @ t[:3, :3].T + t[:3, 3]
            dist, ids = tree.query(q)
            good = dist < 0.012
            if good.sum() < 24:
                break
            x = q[good]
            y = b[ids[good]]
            xc = x.mean(0)
            yc = y.mean(0)
            u, _, v = np.linalg.svd((x - xc).T @ (y - yc))
            rot = v.T @ u.T
            if np.linalg.det(rot) < 0:
                v[-1] *= -1
                rot = v.T @ u.T
            delta = np.eye(4)
            delta[:3, :3] = rot
            delta[:3, 3] = yc - rot @ xc
            t = delta @ t
        q = a @ t[:3, :3].T + t[:3, 3]
        f, _ = tree.query(q)
        back, _ = cKDTree(q).query(b)
        p80 = max(float(np.quantile(f, 0.8)), float(np.quantile(back, 0.8)))
        angle = float(Rotation.from_matrix(t[:3, :3]).magnitude())
        score = {
            "p80_m": p80,
            "translation_m": float(np.linalg.norm(t[:3, 3])),
            "angle_rad": angle,
            "source_points": len(a),
            "current_points": len(b),
        }
        if p80 < 0.0045 and score["translation_m"] < 0.018 and angle < 0.15:
            if best is None or p80 < best[1]["p80_m"]:
                best = (t, score)
    if best is None:
        raise NeedObservation("Held surface registration is ambiguous or outside calibration")
    return best


def insertion_frame(trajectory: list[dict[str, Any]], stand_off_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract the final straight insertion pose, standoff pose, and unit approach axis from a demo trajectory."""
    poses = np.array([r["tcp_m_rad"] for r in trajectory], float)
    end = poses[-1]
    before = next((p for p in poses[::-1] if np.linalg.norm(p[:3] - end[:3]) > 0.04), None)
    if before is None:
        raise NeedObservation("Demonstration has no measurable final approach")
    axis = unit(end[:3] - before[:3])
    stage = end.copy()
    stage[:3] -= axis * stand_off_m
    return end, stage, axis


def observe_aperture_relation(
    observation: Observation,
    end_pose: Any,
    axis: Any,
    *,
    camera_name: str = "wrist",
    face_range: tuple[float, float] = (0.02, 0.08),
) -> dict[str, Any]:
    """Measure the local recess and distal colored tool tip offset in an axial RGB-D view."""
    ax = unit(axis)
    u = unit(np.cross(ax, [0, 0, 1]) if abs(ax[2]) < 0.8 else np.cross(ax, [1, 0, 0]))
    v = np.cross(ax, u)
    origin = np.asarray(end_pose, float)[:3]
    cam = observation.cameras.get(camera_name)
    if cam is None:
        raise NeedObservation(f"Local aperture requires calibrated {camera_name!r} RGB-D")
    cloud, uv = backproject(cam)
    coords = np.c_[(cloud - origin) @ ax, (cloud - origin) @ u, (cloud - origin) @ v]
    region = (np.abs(coords[:, 1]) < 0.045) & (np.abs(coords[:, 2]) < 0.045) & (coords[:, 0] > face_range[0]) & (coords[:, 0] < face_range[1])
    if region.sum() < 100:
        raise NeedObservation("Insufficient observed front-face support")
    hist, bins = np.histogram(coords[region, 0], np.arange(face_range[0], face_range[1] + 0.0005, 0.0005))
    j = int(np.argmax(hist))
    face_values = coords[region, 0]
    face_plane = float(np.median(face_values[np.abs(face_values - bins[j]) < 0.001]))
    if hist[j] < 50:
        raise NeedObservation("No dominant locally observed face plane")
    cam_pos = cam.camera_to_world[:3, 3]
    ray = cloud - cam_pos
    den = ray @ ax
    scale = np.divide(face_plane - (cam_pos - origin) @ ax, den, out=np.full(len(den), np.nan), where=np.abs(den) > 1e-6)
    hit = cam_pos + scale[:, None] * ray
    hu = (hit - origin) @ u
    hv = (hit - origin) @ v
    gap = (coords[:, 0] > face_plane + 0.008) & (np.abs(hu) < 0.04) & (np.abs(hv) < 0.04) & (scale > 0)
    mask = np.zeros(cam.depth_m.shape, "uint8")
    mask[uv[gap, 1], uv[gap, 0]] = 1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for k in range(1, count):
        if stats[k, 4] < 20:
            continue
        sel = labels[uv[:, 1], uv[:, 0]] == k
        cross = np.c_[hu[sel], hv[sel]]
        bounds = np.quantile(cross, [0.01, 0.99], axis=0)
        extent = bounds[1] - bounds[0]
        center = bounds.mean(0)
        if np.max(np.abs(cross)) > 0.038 or np.linalg.norm(center) > 0.025 or not (0.005 < extent[0] < 0.032 and 0.002 < extent[1] < 0.03):
            continue
        candidates.append({"center_uv_m": center.tolist(), "bounds_uv_m": bounds.tolist(), "pixels": int(sel.sum()), "extent_m": extent.tolist()})
    if len(candidates) != 1:
        raise NeedObservation("Local recess absent or ambiguous")
    rgb = cam.rgb.astype(float)
    sat = (rgb.max(2) - rgb.min(2)) / np.maximum(rgb.max(2), 1.0)
    tool = (sat[uv[:, 1], uv[:, 0]] > 0.25) & (np.linalg.norm(cloud - observation.tcp[:3], axis=1) < 0.14) & (cloud[:, 2] > 0.025) & (coords[:, 0] < face_plane - 0.005)
    tc = coords[tool]
    if len(tc) < 30:
        raise NeedObservation("Distal visible tool feature unavailable")
    distal = float(np.quantile(tc[:, 0], 0.99))
    tip = tc[tc[:, 0] > distal - 0.008]
    tip_uv = np.quantile(tip[:, 1:], [0.05, 0.95], axis=0).mean(0)
    return {
        "ref": plain(observation.ref),
        "camera": camera_name,
        "face_axis_m": face_plane,
        "aperture": candidates[0],
        "tip_uv_m": tip_uv.tolist(),
        "relation_uv_m": (np.array(candidates[0]["center_uv_m"]) - tip_uv).tolist(),
    }


def observed_tool_axis(observation: Observation, approach_axis: Any, *, camera_name: str = "wrist") -> np.ndarray:
    """Estimate the longitudinal axis of an elongated colored tool near the TCP."""
    cam = observation.cameras.get(camera_name)
    if cam is None:
        raise NeedObservation(f"Tool axis requires {camera_name!r} RGB-D")
    rgb = cam.rgb.astype(float)
    sat = (rgb.max(2) - rgb.min(2)) / np.maximum(rgb.max(2), 1.0)
    cloud, _ = backproject(cam, sat > 0.25)
    cloud = cloud[(np.linalg.norm(cloud - observation.tcp[:3], axis=1) < 0.14) & (cloud[:, 2] > 0.025)]
    if len(cloud) < 50:
        raise NeedObservation("Insufficient colored tool-axis support")
    eigenvalues, vectors = np.linalg.eigh(np.cov(cloud.T))
    axis = vectors[:, -1]
    axis *= np.sign(float(axis @ np.asarray(approach_axis, float))) or 1.0
    if eigenvalues[-1] < 3.0 * eigenvalues[-2] or float(np.ptp(cloud @ axis)) < 0.035:
        raise NeedObservation("Visible tool is not sufficiently elongated")
    return unit(axis)


def timed_path_targets(xy: Any, times: Any, control_dt: float) -> np.ndarray:
    """Resample a timed 2D path onto uniform control ticks."""
    points = np.asarray(xy, float)
    t = np.asarray(times, float)
    if points.ndim != 2 or points.shape[1] != 2 or t.shape != (len(points),) or len(t) < 2 or not np.isfinite(points).all() or not np.isfinite(t).all():
        raise NeedObservation("Matched finite path and demonstration times required")
    if not np.isfinite(control_dt) or control_dt <= 0 or abs(t[0]) > 1e-8 or np.any(np.diff(t) <= 0):
        raise NeedObservation("Positive control rate and monotone relative timing required")
    ticks = np.minimum(np.arange(1, int(np.ceil(t[-1] / control_dt)) + 1) * control_dt, t[-1])
    return np.c_[np.interp(ticks, t, points[:, 0]), np.interp(ticks, t, points[:, 1])]
