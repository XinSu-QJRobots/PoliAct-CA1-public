"""Calibrated optical rays and RGB measurements. Pixel boxes are half-open xyxy."""
from __future__ import annotations

from itertools import combinations
from typing import Any, Sequence

import cv2
import numpy as np
from scipy.optimize import nnls

from ..contracts import Camera, vector
from .geometry import project, unit


def pixel_ray(camera: Camera, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the optical center and unit world ray through a pixel."""
    origin, directions = pixel_rays(camera, [(u, v)])
    return origin, directions[0]


def pixel_rays(camera: Camera, uv: Any) -> tuple[np.ndarray, np.ndarray]:
    """Backproject N pixels to a shared (3,) origin and (N, 3) unit directions."""
    pixels = np.asarray(uv, float).reshape(-1, 2)
    optical = np.linalg.solve(camera.intrinsics, np.c_[pixels, np.ones(len(pixels))].T)
    t = camera.camera_to_world
    directions = optical.T @ t[:3, :3].T
    return t[:3, 3].copy(), directions / np.linalg.norm(directions, axis=1, keepdims=True)


def intersect_plane(origin: Any, direction: Any, plane_point: Any, plane_normal: Any) -> np.ndarray | None:
    """Intersect a forward ray with a plane, ignoring parallel and near-zero hits."""
    o, d, p = (vector(x, 3) for x in (origin, direction, plane_point))
    n = unit(plane_normal)
    denom = n @ d
    if abs(denom) < 1e-12:
        return None
    t = (n @ (p - o)) / denom
    return o + t * d if t > 1e-6 else None


def intersect_horizontal_plane(camera: Camera, u: float, v: float, z_world: float) -> np.ndarray | None:
    return intersect_plane(*pixel_ray(camera, u, v), (0, 0, z_world), (0, 0, 1))


def project_points(camera: Camera, points_world: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel coordinates and optical z, with NaN pixels behind the camera."""
    return project(camera, points_world)


def triangulate_rays(origins: Any, directions: Any) -> tuple[np.ndarray, float]:
    """Fit the point minimizing the sum of squared distances to forward rays."""
    o, d = np.asarray(origins, float), np.asarray(directions, float)
    if o.ndim != 2 or o.shape[1] != 3 or d.shape != o.shape or len(o) < 2:
        raise ValueError("Expected at least two matching 3D origins and directions")
    lengths = np.linalg.norm(d, axis=1, keepdims=True)
    if not np.isfinite(o).all() or not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("Expected finite origins and nonzero finite directions")
    d = d / lengths
    # Each projector removes distance along the ray. Stack them to avoid
    # squaring the condition number in the normal equations.
    projectors = np.eye(3) - d[:, :, None] * d[:, None, :]
    a = projectors.reshape(-1, 3)
    b = (projectors @ o[..., None]).ravel()
    xyz, _, rank, _ = np.linalg.lstsq(a, b, rcond=1e-4)
    if rank < 3:
        raise ValueError("Parallel or poorly conditioned rays")
    if np.any(np.sum((xyz - o) * d, axis=1) < 0):
        # Behind an origin, the closest point on that ray is its endpoint.
        # Eliminate xyz as the mean of the closest points and fit nonnegative depths.
        center = np.eye(len(o)) - 1.0 / len(o)
        basis = (center[:, None, :] * d.T).reshape(-1, len(o))
        depths, residual = nnls(basis, (o.mean(axis=0) - o).ravel())
        xyz = (o + depths[:, None] * d).mean(axis=0)
    else:
        residual = np.linalg.norm(a @ xyz - b)
    return xyz, float(residual / np.sqrt(len(o)))


def reprojection_error(camera: Camera, xyz_world: Any, uv: Any) -> float:
    pixels, depth = project_points(camera, xyz_world)
    if depth[0] <= 1e-6:
        return float("inf")
    return float(np.linalg.norm(pixels[0] - np.asarray(uv, float)))


def triangulate_point(
    cameras: Sequence[Camera], uvs: Sequence[tuple[float, float]]
) -> tuple[np.ndarray, float, float]:
    """Return a world point, RMS ray distance in metres and mean pixel error."""
    if len(cameras) != len(uvs) or len(cameras) < 2:
        raise ValueError("Expected at least two cameras with one pixel per camera")
    rays = [pixel_ray(cam, *uv) for cam, uv in zip(cameras, uvs)]
    xyz, rms = triangulate_rays(*zip(*rays))
    errors = [reprojection_error(cam, xyz, uv) for cam, uv in zip(cameras, uvs)]
    return xyz, rms, float(np.mean(errors))


def triangulate_views_robust(
    cameras: Sequence[Camera],
    uvs: Sequence[tuple[float, float]],
    *,
    max_reproj_px: float = 8.0,
    min_parallax_deg: float = 3.0,
) -> tuple[np.ndarray, float, float, list[int]]:
    """Fit the largest forward-facing pixel consensus, then verify its joint fit."""
    n = len(cameras)
    if n != len(uvs) or n < 2:
        raise ValueError("Expected at least two cameras with one pixel per camera")
    if not np.isfinite(max_reproj_px) or max_reproj_px <= 0:
        raise ValueError("Reprojection limit must be finite and positive")
    if not np.isfinite(min_parallax_deg) or min_parallax_deg < 0:
        raise ValueError("Minimum parallax must be finite and nonnegative")
    rays = [pixel_ray(cam, *uv) for cam, uv in zip(cameras, uvs)]
    min_angle = np.deg2rad(min_parallax_deg)

    def separated(i: int, j: int) -> bool:
        cosine = abs(rays[i][1] @ rays[j][1])
        return np.arccos(np.clip(cosine, 0.0, 1.0)) >= min_angle

    def error(k: int, xyz: np.ndarray) -> float:
        origin, direction = rays[k]
        if (xyz - origin) @ direction > 1e-6:
            return reprojection_error(cameras[k], xyz, uvs[k])
        return float("inf")

    inliers = [0, 1]
    if n > 2:
        best = (0, -np.inf)
        for i, j in combinations(range(n), 2):
            if not separated(i, j):
                continue
            try:
                point, _, _ = triangulate_point([cameras[i], cameras[j]], [uvs[i], uvs[j]])
            except ValueError:
                continue  # The pair can still be rank deficient at a low angle threshold.
            errors = [error(k, point) for k in range(n)]
            support = [k for k, err in enumerate(errors) if err <= max_reproj_px]
            if i not in support or j not in support:
                continue
            score = (len(support), -float(np.mean([errors[k] for k in support])))
            if score > best:
                best, inliers = score, support
        if best[0] < 2:
            raise ValueError("No valid triangulation consensus")

    if not any(separated(i, j) for i, j in combinations(inliers, 2)):
        raise ValueError("Insufficient ray parallax")
    xyz, rms, mean = triangulate_point([cameras[k] for k in inliers], [uvs[k] for k in inliers])
    if not (mean <= max_reproj_px and all(error(k, xyz) <= max_reproj_px for k in inliers)):
        raise ValueError("Point behind camera or excessive reprojection error")
    return xyz, float(rms), float(mean), inliers


def _crop(rgb: np.ndarray, roi: tuple[int, int, int, int] | None) -> tuple[slice, slice]:
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = roi if roi is not None else (0, 0, w, h)
    if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
        raise ValueError("ROI must be a non-empty xyxy box inside the image")
    return slice(y0, y1), slice(x0, x1)


def segment_hsv_mask(
    rgb: np.ndarray,
    h_range: tuple[float, float],
    s_range: tuple[float, float],
    v_range: tuple[float, float],
    *,
    roi: tuple[int, int, int, int] | None = None,
    morph_kernel: int = 3,
) -> np.ndarray:
    """Threshold OpenCV HSV, allowing a hue interval to cross zero."""
    crop = _crop(rgb, roi)
    h, s, v = cv2.split(cv2.cvtColor(rgb[crop], cv2.COLOR_RGB2HSV))
    lo, hi = h_range
    hue = (h >= lo) & (h <= hi) if lo <= hi else (h >= lo) | (h <= hi)
    selected = hue & (s >= s_range[0]) & (s <= s_range[1]) & (v >= v_range[0]) & (v <= v_range[1])
    if morph_kernel > 1:
        kernel = np.ones((morph_kernel, morph_kernel), np.uint8)
        opened = cv2.morphologyEx(selected.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        selected = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[crop] = selected
    return mask


def connected_color_blobs(
    mask: np.ndarray, *, min_area_px: int = 25, max_blobs: int = 16
) -> list[dict[str, Any]]:
    """Measure the largest connected foreground regions in image coordinates."""
    _, labels, stats, centers = cv2.connectedComponentsWithStats(np.asarray(mask, np.uint8))
    areas = stats[:, cv2.CC_STAT_AREA]
    order = np.argsort(-areas[1:]) + 1  # Label zero is background.
    blobs = []
    for i in order[:max_blobs]:
        x, y, w, h, area = map(int, stats[i])
        if area < min_area_px:
            break
        blobs.append({
            "area_px": area,
            "centroid_uv": tuple(centers[i].tolist()),
            "bbox_xyxy": (x, y, x + w, y + h),
            "mask": labels == i,
        })
    return blobs


def diff_change_mask(
    rgb_before: np.ndarray,
    rgb_after: np.ndarray,
    *,
    threshold: float = 22.0,
    roi: tuple[int, int, int, int] | None = None,
    blur_ksize: int = 5,
) -> np.ndarray:
    """Threshold Euclidean CIE Lab distance in native L*, a*, b* units."""
    if rgb_before.shape != rgb_after.shape:
        raise ValueError("Image dimensions disagree")
    crop = _crop(rgb_before, roi)

    def lab(rgb: np.ndarray) -> np.ndarray:
        image = rgb[crop].astype(np.float32) / 255.0
        if blur_ksize > 1:
            image = cv2.GaussianBlur(image, (blur_ksize, blur_ksize), 0)
        return cv2.cvtColor(image, cv2.COLOR_RGB2Lab)

    mask = np.zeros(rgb_before.shape[:2], bool)
    mask[crop] = np.linalg.norm(lab(rgb_after) - lab(rgb_before), axis=2) > threshold
    return mask


def match_patch_ncc(
    rgb: np.ndarray,
    template_rgb: np.ndarray,
    *,
    roi: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Search a region by normalized cross-correlation and report full-image coordinates."""
    ys, xs = _crop(rgb, roi)
    search = rgb[ys, xs]
    h, w = template_rgb.shape[:2]
    if not 0 < h <= search.shape[0] or not 0 < w <= search.shape[1]:
        raise ValueError("Template must fit inside the search region")
    scores = cv2.matchTemplate(search, template_rgb, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    x, y = u + xs.start, v + ys.start
    return {"score": score, "center_uv": (x + w / 2, y + h / 2), "bbox_xyxy": (x, y, x + w, y + h)}
