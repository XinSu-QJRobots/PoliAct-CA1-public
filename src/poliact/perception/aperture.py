"""Open-receptacle rim geometry, aperture projection, and rectangular clearance."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ..contracts import Camera, NeedObservation
from .geometry import backproject, bbox_mask, plane, unit


def aperture(camera: Camera, bbox: Any) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Measure a planar aperture center, normal, RMS fit error, and world rim corners."""
    x0, y0, x1, y1 = np.rint(bbox).astype(int)
    h, w = camera.depth_m.shape
    pad = max(4, int(max(x1 - x0, y1 - y0) * 0.5))
    outer = [max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)]
    rim = bbox_mask(camera, outer) & ~bbox_mask(camera, bbox)
    cloud, _ = backproject(camera, rim)
    fit = plane(cloud, tolerance=0.002)
    if fit["rms"] > 0.002 or fit["inliers"].mean() < 0.65:
        raise NeedObservation("Visible aperture rim is not a coherent plane")
    ray = camera.camera_to_world[:3, :3] @ np.linalg.solve(camera.intrinsics, [(x0 + x1 - 1) / 2.0, (y0 + y1 - 1) / 2.0, 1.0])
    origin = camera.camera_to_world[:3, 3]
    normal = fit["normal"]
    den = float(ray @ normal)
    if abs(den) < 0.15:
        raise NeedObservation("Aperture view is too tangential")
    distance = float((fit["center"] - origin) @ normal / den)
    if distance <= 0:
        raise NeedObservation("Invalid rim intersection")
    corners = []
    for u, v in ((x0, y0), (x1 - 1, y0), (x1 - 1, y1 - 1), (x0, y1 - 1)):
        axis = camera.camera_to_world[:3, :3] @ np.linalg.solve(camera.intrinsics, [u, v, 1.0])
        scale = float((fit["center"] - origin) @ normal / (axis @ normal))
        corners.append(origin + axis * scale)
    return origin + ray * distance, unit(normal), float(fit["rms"]), np.asarray(corners)


def rim_geometry(points: Any, band_m: float = 0.004) -> dict[str, Any]:
    """Fit a rectangular open-receptacle rim from a calibrated 3D point cloud."""
    p = np.asarray(points, float)
    p = p[np.isfinite(p).all(1)]
    if len(p) < 40:
        raise NeedObservation("Insufficient receptacle depth")
    top = float(np.quantile(p[:, 2], 0.95))
    rim = p[np.abs(p[:, 2] - top) < band_m]
    if len(rim) < 24:
        raise NeedObservation("Receptacle rim unresolved")
    rect = cv2.minAreaRect(rim[:, :2].astype(np.float32))
    center = np.array(rect[0], float)
    width = np.array(rect[1], float)
    if min(width) < 0.045 or max(width) > 0.5:
        raise NeedObservation("Receptacle rim has invalid measured extent")
    angle = np.deg2rad(rect[2])
    axes = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    local = (rim[:, :2] - center) @ axes.T
    sides = [
        int(np.sum((np.abs(local[:, i] - sign * width[i] / 2.0) < band_m) & (np.abs(local[:, 1 - i]) < width[1 - i] * 0.35)))
        for i in range(2)
        for sign in (-1, 1)
    ]
    if min(sides) < 3:
        raise NeedObservation("Four measured rim sides required")
    radius = float(np.min(np.linalg.norm(local, axis=1))) - 0.003
    if radius < 0.015:
        raise NeedObservation("No safe measured aperture clearance")
    interior = (np.linalg.norm(p[:, :2] - center, axis=1) < radius * 0.7) & (p[:, 2] < top - 0.008)
    if interior.sum() < 4:
        raise NeedObservation("Opening lacks independently visible lower interior depth")
    assignment = np.argmax(np.abs(local) / (width / 2.0), axis=1)
    bounds: list[list[float]] = []
    for i in range(2):
        negative = local[(assignment == i) & (local[:, i] < 0), i]
        positive = local[(assignment == i) & (local[:, i] > 0), i]
        if not len(negative) or not len(positive):
            raise NeedObservation("Inner opening bounds unresolved")
        bounds.append([float(negative.max() + 0.003), float(positive.min() - 0.003)])
    return {
        "center_xy_m": center.tolist(),
        "rim_z_m": top,
        "safe_radius_m": radius,
        "outer_size_m": width.tolist(),
        "rim_points": len(rim),
        "side_points": sides,
        "interior_points": int(interior.sum()),
        "interior_z_m": float(np.median(p[interior, 2])),
        "opening_axes_xy": axes.tolist(),
        "inner_bounds_m": bounds,
    }


def rectangular_clearance(geometry: dict[str, Any], template: Any, margin_m: float = 0.003) -> dict[str, Any]:
    """Check whether a 3D footprint fits inside a measured rectangular opening with margin."""
    axes = np.asarray(geometry["opening_axes_xy"], float).reshape(2, 2)
    bounds = np.asarray(geometry["inner_bounds_m"], float).reshape(2, 2)
    points = np.asarray(template, float).reshape(-1, 3)
    if len(points) < 12 or not np.isfinite(points).all():
        raise NeedObservation("Measured body footprint required for rectangular clearance")
    if not np.allclose(axes @ axes.T, np.eye(2), atol=1e-5):
        raise NeedObservation("Invalid measured opening frame")
    if not np.isfinite(bounds).all() or (bounds[:, 0] >= bounds[:, 1]).any():
        raise NeedObservation("Invalid measured inner opening bounds")
    footprint = points[:, :2] @ axes.T
    low = footprint.min(0)
    high = footprint.max(0)
    margins = np.r_[low - bounds[:, 0], bounds[:, 1] - high] - margin_m
    return {
        "accepted": bool(np.min(margins) >= 0),
        "minimum_margin_m": float(min(margins)),
        "footprint_bounds_m": np.c_[low, high].tolist(),
        "inner_bounds_m": bounds.tolist(),
        "measurement_margin_m": float(margin_m),
    }
