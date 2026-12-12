"""Lighting- and chromaticity-robust color measurement and matching."""

from __future__ import annotations

import colorsys
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from poliact.contracts import Detection, Observation
from poliact.perception import backproject, project

# Canonical hue angles in [0, 1) for saturated perceptual colors.
CANONICAL_HUES: dict[str, float] = {
    "red": 0.0,
    "orange": 0.095,   # ~34 deg (distinct from yellow at 60 deg)
    "yellow": 0.167,   # 60 deg
    "green": 0.333,    # 120 deg
    "cyan": 0.500,     # 180 deg
    "blue": 0.667,     # 240 deg
    "purple": 0.800,   # 288 deg
}

ACHROMATIC_VALUES: dict[str, float] = {
    "black": 0.10,
    "gray": 0.45,
    "white": 0.90,
}


def estimate_white_balance(obs: Observation, sup_z: float) -> np.ndarray:
    """Estimate mild per-channel gain from low-saturation support-plane pixels (adaptive to dim/tinted light)."""
    gains = np.ones(3, dtype=float)
    cam = obs.cameras.get("wrist") or next(iter(obs.cameras.values()))
    pts, uv = backproject(cam, stride=2)
    valid = np.isfinite(pts[:, 2]) & (np.abs(pts[:, 2] - sup_z) < 0.008)
    if int(np.sum(valid)) < 40:
        return gains
    u = uv[valid, 0]
    v = uv[valid, 1]
    rgb = cam.rgb[v, u].astype(float)
    mx = rgb.max(axis=1)
    mn = rgb.min(axis=1)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    # Adaptive brightness & saturation bounds so dim exposure or strong color casts still produce valid neutral pixels
    lum_floor = max(20.0, float(np.percentile(mx, 25)) * 0.6)
    sat_ceil = min(0.45, max(0.28, float(np.percentile(sat, 35)) + 0.08))
    neutral = (mx > lum_floor) & (mx < 248.0) & (sat < sat_ceil)
    if int(np.sum(neutral)) < 25:
        return gains
    med = np.median(rgb[neutral], axis=0)
    mean_lum = float(np.mean(med))
    if mean_lum < 15.0:
        return gains
    raw_gains = mean_lum / np.maximum(med, 1.0)
    # Mild bounded correction preserves true hue while compensating color-temperature cast
    return np.clip(raw_gains, 0.78, 1.28)


def measure_cube_rgb(
    obs: Observation,
    det: Detection,
    sup_z: float,
    wb_gains: np.ndarray | None = None,
) -> np.ndarray:
    """Measure unshadowed top-surface RGB of a cube, preferring top-down wrist view."""
    best_rgb: np.ndarray | None = None
    best_score = -1.0
    top_z = float(det.xyz[2] + det.size[2] / 2.0)
    r_xy = max(0.012, 0.42 * min(float(det.size[0]), float(det.size[1])))

    for cname in ("wrist", "front"):
        cam = obs.cameras.get(cname)
        if cam is None:
            continue
        uv, depth = project(cam, np.asarray(det.xyz, float).reshape(1, 3))
        u0, v0, z0 = float(uv[0, 0]), float(uv[0, 1]), float(depth[0])
        H, W = cam.depth_m.shape
        if z0 <= 0.05 or not (2 <= u0 < W - 2 and 2 <= v0 < H - 2):
            continue
        rad_px = 18
        x0, x1 = max(0, int(u0) - rad_px), min(W, int(u0) + rad_px + 1)
        y0, y1 = max(0, int(v0) - rad_px), min(H, int(v0) + rad_px + 1)
        mask = np.zeros((H, W), dtype=bool)
        mask[y0:y1, x0:x1] = True
        pts, puv = backproject(cam, mask=mask, stride=1)
        if len(pts) == 0:
            continue
        dxy = np.linalg.norm(pts[:, :2] - det.xyz[:2], axis=1)
        in_cube = (dxy <= r_xy) & (pts[:, 2] >= sup_z + 0.008) & (pts[:, 2] <= top_z + 0.012)
        if int(np.sum(in_cube)) < 6:
            continue
        c_pts = pts[in_cube]
        c_uv = puv[in_cube]
        z_cut = float(np.percentile(c_pts[:, 2], 40))
        top_m = c_pts[:, 2] >= z_cut - 0.002
        rgb_vals = cam.rgb[c_uv[top_m, 1], c_uv[top_m, 0]].astype(float)
        if len(rgb_vals) < 6:
            rgb_vals = cam.rgb[c_uv[:, 1], c_uv[:, 0]].astype(float)
        lum = rgb_vals.mean(axis=1)
        bright_m = lum >= np.percentile(lum, 35)
        rgb_est = np.median(rgb_vals[bright_m], axis=0)
        score = float(len(rgb_vals)) * (2.5 if cname == "wrist" else 1.0)
        if score > best_score:
            best_score = score
            best_rgb = rgb_est

    if best_rgb is None:
        best_rgb = np.asarray(det.rgb, float)
    if wb_gains is not None:
        best_rgb = np.clip(best_rgb * wb_gains, 0.0, 255.0)
    return best_rgb


def rgb_to_hsv_norm(rgb: Sequence[float]) -> tuple[float, float, float]:
    r, g, b = np.clip(np.asarray(rgb, float) / 255.0, 0.0, 1.0)
    return colorsys.rgb_to_hsv(float(r), float(g), float(b))


def classify_color(rgb: Sequence[float]) -> str:
    """Classify an RGB triplet into canonical color name, separating orange/yellow and pink/purple."""
    h, s, v = rgb_to_hsv_norm(rgb)
    if v < 0.16:
        return "black"
    if s < 0.18:
        if v > 0.72:
            return "white"
        if v < 0.25:
            return "black"
        return "gray"
    # Pink: bright, moderate saturation near red/rose hue
    dh_pink = min(abs(h - 0.94), 1.0 - abs(h - 0.94))
    dh_red = min(h, 1.0 - h)
    if v > 0.65 and 0.18 <= s <= 0.62 and (dh_pink < 0.08 or dh_red < 0.05):
        return "pink"
    best_name = "red"
    best_dist = 1.0
    for name, h0 in CANONICAL_HUES.items():
        d = abs(h - h0)
        d = min(d, 1.0 - d)
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


def color_match_cost(rgb: Sequence[float], target_color: str) -> float:
    """Continuous perceptual distance between measured RGB and a requested canonical color."""
    h, s, v = rgb_to_hsv_norm(rgb)
    t = target_color.lower()
    if t == "pink":
        # Pink sits near red/rose hue (0.94..0.02) with moderate saturation (~0.35-0.55) and high brightness
        dh = min(abs(h - 0.95), 1.0 - abs(h - 0.95), abs(h - 0.0), 1.0 - abs(h - 0.0))
        sat_err = abs(s - 0.42) * 1.6
        val_pen = max(0.0, 0.60 - v) * 2.5
        return float(dh * 5.0 + sat_err + val_pen)
    if t in CANONICAL_HUES:
        h0 = CANONICAL_HUES[t]
        dh = abs(h - h0)
        dh = min(dh, 1.0 - dh)
        sat_pen = max(0.0, 0.35 - s) * 2.5
        val_pen = max(0.0, 0.20 - v) * 2.0
        return float(dh * 6.0 + sat_pen + val_pen)
    if t in ACHROMATIC_VALUES:
        v0 = ACHROMATIC_VALUES[t]
        return float(s * 3.0 + abs(v - v0) * 1.8)
    return 1.0


def match_targets_to_cubes(
    target_colors: Sequence[str],
    cube_rgbs: Sequence[np.ndarray],
) -> list[int]:
    """Globally assign each requested target color to a distinct cube index via Hungarian matching."""
    if not target_colors or not cube_rgbs:
        return []
    K = len(target_colors)
    N = len(cube_rgbs)
    if K <= N:
        cost = np.zeros((K, N), dtype=float)
        for i, col in enumerate(target_colors):
            for j, rgb in enumerate(cube_rgbs):
                cost[i, j] = color_match_cost(rgb, col)
        ri, ci = linear_sum_assignment(cost)
        assignment = [-1] * K
        for r, c in zip(ri, ci):
            assignment[int(r)] = int(c)
        return assignment
    out = []
    for col in target_colors:
        costs = [color_match_cost(rgb, col) for rgb in cube_rgbs]
        out.append(int(np.argmin(costs)))
    return out
