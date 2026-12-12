"""Calibrated RGB-D projection, backprojection, plane fitting, and pose geometry."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterator

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from ..contracts import Camera, Detection, NeedObservation, Observation


def unit(x: Any) -> np.ndarray:
    a = np.asarray(x, float)
    n = np.linalg.norm(a)
    if n < 1e-10 or not np.isfinite(a).all():
        raise ValueError("Degenerate axis")
    return a / n


@lru_cache(maxsize=64)
def _inv_intrinsics_t(shape: tuple[int, ...], dtype_str: str, raw: bytes) -> np.ndarray:
    k = np.frombuffer(raw, dtype=np.dtype(dtype_str)).reshape(shape)
    return np.linalg.inv(k).T


def backproject(camera: Camera, mask: Any = None, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("Positive integer stride required")
    d = camera.depth_m
    valid = np.isfinite(d) & (d > 0)
    if mask is not None:
        if np.asarray(mask).shape != d.shape:
            raise ValueError("Mask shape mismatch")
        valid &= np.asarray(mask, bool)
    if stride == 1:
        v, u = np.nonzero(valid)
    else:
        vs, us = np.nonzero(valid[::stride, ::stride])
        v = vs * stride
        u = us * stride
    intr = np.ascontiguousarray(camera.intrinsics, dtype=float)
    inv_kt = _inv_intrinsics_t(intr.shape, intr.dtype.str, intr.tobytes())
    rays = np.c_[u, v, np.ones(len(u))] @ inv_kt
    points = rays * d[v, u, None]
    t = camera.camera_to_world
    return points @ t[:3, :3].T + t[:3, 3], np.c_[u, v]


def project(camera: Camera, points: Any) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(points, float).reshape(-1, 3)
    t = camera.camera_to_world
    q = (p - t[:3, 3]) @ t[:3, :3]
    z = q[:, 2]
    uvw = q @ camera.intrinsics.T
    uv = np.full((len(q), 2), np.nan)
    ok = z > 1e-6
    uv[ok] = uvw[ok, :2] / uvw[ok, 2, None]
    return uv, z


def bbox_mask(camera: Camera, bbox: Any) -> np.ndarray:
    a = np.asarray(bbox, float)
    if a.shape != (4,) or not np.isfinite(a).all():
        raise ValueError("Expected pixel xyxy bbox")
    h, w = camera.depth_m.shape
    x0, y0, x1, y1 = np.rint(a).astype(int)
    if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
        raise ValueError("BBox outside image")
    mask = np.zeros((h, w), bool)
    mask[y0:y1, x0:x1] = True
    return mask


@lru_cache()
def _plane_triples(point_count: int, trials: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.asarray(
        [rng.choice(point_count, 3, replace=False) for _ in range(trials)],
        dtype=np.intp,
    ).reshape(-1, 3)


def plane(
    points: Any,
    tolerance: float = 0.004,
    trials: int = 80,
    *,
    normal: Any = None,
    min_alignment: float = 0.95,
) -> dict[str, Any]:
    """Fit a measured 3D plane, optionally constraining its normal orientation."""
    p = np.asarray(points, float).reshape(-1, 3)
    p = p[np.isfinite(p).all(1)]
    reference = unit(normal) if normal is not None else None
    if reference is not None and not 0 < min_alignment <= 1:
        raise ValueError("Plane normal alignment must be in (0, 1]")
    if len(p) < 12:
        raise ValueError("Insufficient plane points")
    triples = p[_plane_triples(len(p), trials)]
    normals = np.cross(triples[:, 1] - triples[:, 0], triples[:, 2] - triples[:, 0])
    best = None
    best_count = -1
    for origin, n in zip(triples[:, 0], normals):
        length = np.linalg.norm(n)
        if length < 1e-8:
            continue
        n = n / length
        if reference is not None and abs(float(n @ reference)) < min_alignment:
            continue
        inside = np.abs((p - origin) @ n) < tolerance
        count = int(np.count_nonzero(inside))
        if count > best_count:
            best, best_count = inside, count
            if count == len(p):
                break
    if best is None or best.sum() < 10:
        raise ValueError("Plane unresolved")
    q = p[best]
    center = np.median(q, axis=0)
    _, _, vh = np.linalg.svd(q - center, full_matrices=False)
    n = vh[-1]
    if n[2] < 0:
        n = -n
    if reference is not None and abs(float(n @ reference)) < min_alignment:
        raise ValueError("Refined plane violates required orientation")
    return {
        "center": center,
        "normal": n,
        "inliers": best,
        "rms": float(np.sqrt(np.mean(((q - center) @ n) ** 2))),
    }


def summarize(points: Any) -> dict[str, Any]:
    p = np.asarray(points, float).reshape(-1, 3)
    if len(p) < 6 or not np.isfinite(p).all():
        raise ValueError("Insufficient finite geometry")
    lo, hi = np.quantile(p, [0.03, 0.97], axis=0)
    vals, axes = np.linalg.eigh(np.cov(p.T))
    return {
        "center": np.median(p, axis=0),
        "size": hi - lo,
        "top_z": float(hi[2]),
        "bottom_z": float(lo[2]),
        "axis": axes[:, -1],
        "covariance": np.cov(p.T) / len(p),
        "axis_reliable": bool(vals[-1] > 1.5 * max(vals[-2], 1e-10)),
    }


def top_down(yaw: float = 0.0) -> np.ndarray:
    return np.array([np.pi, 0.0, float(yaw)])


def tool_tcp_target(contact: Any, tool_point: Any, tcp: Any, target_rpy: Any) -> np.ndarray:
    """Preserve a measured tool working point while rotating the TCP."""
    tcp_arr = np.asarray(tcp, float)
    local = Rotation.from_euler("xyz", tcp_arr[3:]).inv().apply(np.asarray(tool_point) - tcp_arr[:3])
    return np.asarray(contact) - Rotation.from_euler("xyz", target_rpy).apply(local)


def interpolate_pose(
    start: Any,
    goal: Any,
    max_translation: float = 0.01,
    max_angle: float = 0.08,
) -> Iterator[np.ndarray]:
    a, b = np.asarray(start, float), np.asarray(goal, float)
    r0, r1 = Rotation.from_euler("xyz", a[3:]), Rotation.from_euler("xyz", b[3:])
    rv = (r1 * r0.inv()).as_rotvec()
    count = max(
        1,
        int(np.ceil(np.linalg.norm(b[:3] - a[:3]) / max_translation)),
        int(np.ceil(np.linalg.norm(rv) / max_angle)),
    )
    for t in np.linspace(0, 1, count + 1)[1:]:
        yield np.r_[a[:3] + t * (b[:3] - a[:3]), (Rotation.from_rotvec(t * rv) * r0).as_euler("xyz")]


def depth_components(camera: Camera, mask: Any, jump_m: float = 0.012) -> list[np.ndarray]:
    """Split touching image regions at calibrated depth discontinuities."""
    m = np.asarray(mask, bool) & np.isfinite(camera.depth_m) & (camera.depth_m > 0)
    y, x = np.nonzero(m)
    count = len(y)
    if not count:
        return []
    ids = np.full(m.shape, -1, int)
    ids[y, x] = np.arange(count)
    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    depth = camera.depth_m
    for dy, dx in ((0, 1), (1, 0)):
        ny, nx = y + dy, x + dx
        inside = (ny < m.shape[0]) & (nx < m.shape[1])
        source = np.flatnonzero(inside)
        ny, nx = ny[inside], nx[inside]
        targets = ids[ny, nx]
        keep = (targets >= 0) & (np.abs(depth[y[source], x[source]] - depth[ny, nx]) < jump_m)
        rows.append(source[keep])
        cols.append(targets[keep])
    row_arr = np.concatenate(rows) if rows else np.empty(0, int)
    col_arr = np.concatenate(cols) if cols else np.empty(0, int)
    graph = coo_matrix((np.ones(len(row_arr)), (row_arr, col_arr)), shape=(count, count))
    _, labels = connected_components(graph, directed=False)
    result: list[np.ndarray] = []
    for label in np.argsort(np.bincount(labels))[::-1]:
        selected = labels == label
        comp = np.zeros(m.shape, bool)
        comp[y[selected], x[selected]] = True
        result.append(comp)
    return result


def grasp_yaw(detection: Detection, current_yaw: float) -> float:
    """Select the nearest grasp yaw orthogonal to a reliable principal axis."""
    if not detection.features.get("axis_reliable") or np.linalg.norm(detection.axis[:2]) < 0.5:
        return float(current_yaw)
    nominal = float(np.arctan2(detection.axis[1], detection.axis[0]) + np.pi / 2)
    alternatives = [nominal + k * np.pi for k in range(-3, 4)]
    return min(alternatives, key=lambda yaw: abs(np.arctan2(np.sin(yaw - current_yaw), np.cos(yaw - current_yaw))))


def top_rectangle_yaw(
    observation: Observation,
    surface: dict[str, Any],
    current_yaw: float,
) -> float:
    """Estimate grasp yaw from the minimum-area bounding box of a measured top surface."""
    if "points_world_m" in surface:
        cloud = np.asarray(surface["points_world_m"], float)
    else:
        cam = observation.cameras[surface["camera"]]
        points, uv = backproject(cam, bbox_mask(cam, surface["bbox"]))
        keep = np.abs(points[:, 2] - surface["xyz_m"][2]) <= 0.002
        mask = np.zeros(cam.depth_m.shape, bool)
        mask[uv[keep, 1], uv[keep, 0]] = True
        labels, n = ndimage.label(mask)
        if not n:
            raise NeedObservation("Top rectangle has no coherent observed pixels")
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        cloud, _ = backproject(cam, labels == int(np.argmax(sizes)))
    xy = cloud[:, :2]
    if len(xy) < 12:
        raise NeedObservation("Top rectangle has insufficient measured corners")
    try:
        hull = xy[ConvexHull(xy).vertices]
    except QhullError as exc:
        raise NeedObservation("Top rectangle boundary is degenerate") from exc
    edges = np.roll(hull, -1, axis=0) - hull
    candidates = []
    for edge in edges:
        angle = float(np.arctan2(edge[1], edge[0]))
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, -s], [s, c]])
        rotated = xy @ rot
        lo, hi = np.quantile(rotated, [0.02, 0.98], axis=0)
        spans = hi - lo
        if min(spans) < 0.012:
            continue
        candidates.append((float(np.prod(spans)), angle, spans))
    if not candidates:
        raise NeedObservation("Measured top boundary is too narrow for rectangle orientation")
    _, angle, _ = min(candidates, key=lambda r: r[0])
    choices = [angle + k * np.pi / 2 for k in range(-8, 9)]
    selected = min(choices, key=lambda yaw: abs(np.arctan2(np.sin(yaw - current_yaw), np.cos(yaw - current_yaw))))
    return float(current_yaw + np.arctan2(np.sin(selected - current_yaw), np.cos(selected - current_yaw)))
