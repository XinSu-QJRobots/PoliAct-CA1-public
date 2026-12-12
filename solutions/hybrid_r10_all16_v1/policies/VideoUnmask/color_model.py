"""Illumination-, white-balance-, and transient-exposure-robust cube color classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from poliact.perception.color import hsv


# Perceptual hue centers (in [0, 1)) and half-widths
_CHROMATIC_CENTERS: dict[str, tuple[float, float]] = {
    "red": (0.000, 0.055),
    "orange": (0.105, 0.036),
    "yellow": (0.167, 0.042),
    "green": (0.333, 0.115),
    "cyan": (0.500, 0.060),
    "blue": (0.667, 0.072),
    "purple": (0.805, 0.088),
    "pink": (0.925, 0.035),
}


@dataclass(frozen=True)
class FrameColorSample:
    """RGB pixels collected from one (frame, view) for a single cube."""

    frame_index: int
    view: str
    rgb: np.ndarray  # (N, 3) uint8 or float in [0, 255]
    v_ref: float  # scene white-point luminance reference in (0, 1]
    wb_gain: tuple[float, float, float] = (1.0, 1.0, 1.0)  # multiplicative RGB white-balance gain


@dataclass(frozen=True)
class ColorEstimate:
    """Robust color classification with per-color confidence scores."""

    color: str
    confidence: float
    scores: dict[str, float]
    hsv_median: tuple[float, float, float]
    v_norm: float
    n_frames: int
    n_pixels: int
    views: tuple[str, ...]


def _circular_hue_dist(h1: float, h2: float) -> float:
    d = abs(float(h1) - float(h2)) % 1.0
    return min(d, 1.0 - d)


def _circular_median_hue(hues: np.ndarray, weights: np.ndarray | None = None) -> float:
    ang = 2.0 * np.pi * hues
    if weights is None:
        s = float(np.mean(np.sin(ang)))
        c = float(np.mean(np.cos(ang)))
    else:
        w = np.asarray(weights, float)
        wsum = float(np.sum(w))
        if wsum <= 0:
            return 0.0
        s = float(np.sum(w * np.sin(ang)) / wsum)
        c = float(np.sum(w * np.cos(ang)) / wsum)
    return float((np.arctan2(s, c) / (2.0 * np.pi)) % 1.0)


def _clean_frame_pixels(rgb: np.ndarray, *, allow_glare: bool) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        return np.empty((0, 3), dtype=np.float32)
    _, s, v = hsv(arr.reshape(-1, 1, 3))
    s = s[:, 0]
    v = v[:, 0]

    keep = np.ones(len(arr), dtype=bool)
    # Trim dark shadow rim pixels when brighter interior pixels exist
    v75 = float(np.percentile(v, 75))
    if v75 > 0.15:
        non_shadow = v >= 0.25 * v75
        if int(non_shadow.sum()) >= max(5, len(arr) // 4):
            keep &= non_shadow

    # Reject specular / light-ring whiteout pixels when non-glare evidence exists
    if not allow_glare:
        non_glare = ~((v > 0.96) & (s < 0.16))
        if int(non_glare.sum()) >= max(5, len(arr) // 5):
            keep &= non_glare

    return arr[keep]


def classify_cube_observations(samples: Sequence[FrameColorSample]) -> ColorEstimate:
    """Classify cube color robustly across frames, dual views, white balance, and exposure transients."""
    if not samples:
        return ColorEstimate(
            color="empty",
            confidence=1.0,
            scores={"empty": 1.0},
            hsv_median=(0.0, 0.0, 0.0),
            v_norm=0.0,
            n_frames=0,
            n_pixels=0,
            views=(),
        )

    # Check if non-glare pixels exist globally across all observations
    total_px = 0
    non_glare_px = 0
    for smp in samples:
        arr = np.asarray(smp.rgb, dtype=np.float32)
        if len(arr) == 0:
            continue
        _, s, v = hsv(arr.reshape(-1, 1, 3))
        total_px += len(arr)
        non_glare_px += int((~((v[:, 0] > 0.96) & (s[:, 0] < 0.16))).sum())
    allow_glare = (total_px == 0) or (non_glare_px < max(8, int(0.15 * total_px)))

    # Summarize each (frame, view) observation with white-balance & luminance normalization
    per_obs: list[tuple[int, str, float, float, float, float, int]] = []
    for smp in samples:
        clean = _clean_frame_pixels(smp.rgb, allow_glare=allow_glare)
        if len(clean) < 4:
            continue
        med_rgb = np.median(clean, axis=0)
        gain = np.asarray(smp.wb_gain, dtype=np.float32)
        bal_rgb = np.clip(med_rgb * gain, 0.0, 255.0)
        h_m, s_m, v_m = hsv(bal_rgb.reshape(1, 1, 3))
        h_val = float(h_m[0, 0])
        s_val = float(s_m[0, 0])
        # Compute relative luminance against scene white point (invariant down to dim ~0.08 lighting)
        v_raw = float(np.max(med_rgb) / 255.0)
        v_ref = max(float(smp.v_ref), 0.08)
        v_norm = float(np.clip(v_raw / v_ref, 0.0, 1.5))
        per_obs.append((smp.frame_index, smp.view, h_val, s_val, float(v_m[0, 0]), v_norm, len(clean)))

    if not per_obs:
        return ColorEstimate(
            color="unknown",
            confidence=0.0,
            scores={"unknown": 1.0},
            hsv_median=(0.0, 0.0, 0.0),
            v_norm=0.0,
            n_frames=0,
            n_pixels=0,
            views=(),
        )

    views = tuple(sorted({row[1] for row in per_obs}))
    n_frames = len({row[0] for row in per_obs})
    n_pixels = int(sum(row[6] for row in per_obs))

    # Two-sided transient exposure rejection (handles BOTH bright light-ring spikes AND dark shadows):
    # keep observations within the central ambient exposure band around median v_norm.
    vn_all = np.array([row[5] for row in per_obs], dtype=float)
    if len(per_obs) >= 5 and float(vn_all.max() - vn_all.min()) > 0.22:
        med_vn = float(np.median(vn_all))
        mad_vn = float(np.median(np.abs(vn_all - med_vn)))
        tol = max(0.14, 2.2 * mad_vn)
        inliers = [row for row in per_obs if abs(row[5] - med_vn) <= tol]
        if len(inliers) >= 2:
            per_obs = inliers

    h_arr = np.array([row[2] for row in per_obs], dtype=float)
    s_arr = np.array([row[3] for row in per_obs], dtype=float)
    v_arr = np.array([row[4] for row in per_obs], dtype=float)
    vn_arr = np.array([row[5] for row in per_obs], dtype=float)
    w_arr = np.sqrt(np.array([row[6] for row in per_obs], dtype=float))

    s_med = float(np.median(s_arr))
    v_med = float(np.median(v_arr))
    vn_med = float(np.median(vn_arr))

    sat_mask = s_arr >= 0.18
    if sat_mask.any():
        h_med = _circular_median_hue(h_arr[sat_mask], w_arr[sat_mask] * s_arr[sat_mask])
    else:
        h_med = _circular_median_hue(h_arr, w_arr)

    # Unified continuous scoring across all chromatic and achromatic colors (no hard dead-code gates,
    # strictly luminance-normalized via vn_med so dim lighting preserves chromaticity).
    scores: dict[str, float] = {}
    lum_vis = float(np.clip((vn_med - 0.10) / 0.16, 0.0, 1.0))
    sat_factor = float(np.clip((s_med - 0.14) / 0.22, 0.0, 1.0)) * lum_vis

    for cname, (center, half_w) in _CHROMATIC_CENTERS.items():
        d = _circular_hue_dist(h_med, center)
        hue_score = float(np.exp(-0.5 * (d / max(half_w * 0.72, 1e-4)) ** 2))
        sc = sat_factor * hue_score
        if cname == "orange" and vn_med < 0.48 and s_med < 0.75:
            sc *= 0.6
        if cname == "pink":
            # Pastel pink (red-ish hue, moderate saturation 0.18..0.55, high normalized luminance)
            if _circular_hue_dist(h_med, 0.0) < 0.06 and 0.18 <= s_med <= 0.55 and vn_med > 0.65:
                pastel = float(np.exp(-0.5 * ((s_med - 0.34) / 0.18) ** 2)) * lum_vis
                sc = max(sc, 0.90 * pastel)
            elif s_med > 0.65 and _circular_hue_dist(h_med, 0.925) > 0.04:
                sc *= 0.3
        scores[cname] = sc

    # Brown: dark orange-red chromatic surface
    d_brown = _circular_hue_dist(h_med, 0.085)
    if sat_factor > 0.15 and vn_med < 0.52 and d_brown < 0.075:
        scores["brown"] = sat_factor * float(np.exp(-0.5 * (d_brown / 0.045) ** 2)) * float(
            np.clip((0.54 - vn_med) / 0.22, 0.0, 1.0)
        )
    else:
        scores["brown"] = 0.0

    # Achromatic scores (black / gray / white) driven purely by saturation and normalized luminance
    achrom_factor = float(np.clip((0.28 - s_med) / 0.16, 0.0, 1.0))
    if vn_med < 0.16:
        achrom_factor = max(achrom_factor, float(np.clip((0.20 - vn_med) / 0.10, 0.0, 1.0)))

    scores["black"] = achrom_factor * float(np.clip((0.46 - vn_med) / 0.18, 0.0, 1.0))
    scores["white"] = achrom_factor * float(np.clip((vn_med - 0.74) / 0.16, 0.0, 1.0))
    scores["gray"] = achrom_factor * float(np.exp(-0.5 * ((vn_med - 0.58) / 0.18) ** 2))

    best_color = max(scores.keys(), key=lambda c: scores[c])
    best_score = float(scores[best_color])
    sorted_vals = sorted(scores.values(), reverse=True)
    second = float(sorted_vals[1]) if len(sorted_vals) > 1 else 0.0
    confidence = float(np.clip(best_score - 0.5 * second, 0.0, 1.0))

    return ColorEstimate(
        color=best_color,
        confidence=confidence,
        scores=scores,
        hsv_median=(h_med, s_med, v_med),
        v_norm=vn_med,
        n_frames=n_frames,
        n_pixels=n_pixels,
        views=views,
    )
