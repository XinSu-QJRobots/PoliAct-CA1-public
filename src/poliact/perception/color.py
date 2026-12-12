"""Canonical RGB-to-HSV conversion and color-bucket helpers.

Single source of truth shared across perception and tracking modules.
"""
from __future__ import annotations

import colorsys
from functools import lru_cache
from typing import Any

import numpy as np

HUE_BIN_EDGES: tuple[float, ...] = (0.035, 0.095, 0.19, 0.46, 0.56, 0.74, 0.96)
SATURATED_COLORS: tuple[str, ...] = ("red", "orange", "yellow", "green", "cyan", "blue", "purple")
ACHROMATIC_COLORS: tuple[str, ...] = ("black", "gray", "white")


def _uncached_hsv(rgb: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.asarray(rgb)
    if raw.dtype == np.uint8 and raw.ndim >= 1 and raw.shape[-1] == 3:
        hi_u = raw.max(-1)
        lo_u = raw.min(-1)
        delta_u = hi_u - lo_u
        h = np.zeros(hi_u.shape, dtype=float)
        nonzero = delta_u > 0
        if nonzero.any():
            argmax_c = raw.argmax(-1)
            r = raw[..., 0]
            g = raw[..., 1]
            b = raw[..., 2]
            m0 = nonzero & (argmax_c == 0)
            if m0.any():
                h[m0] = ((g[m0].astype(float) - b[m0].astype(float)) / delta_u[m0]) / 6.0
            m1 = nonzero & (argmax_c == 1)
            if m1.any():
                h[m1] = ((b[m1].astype(float) - r[m1].astype(float)) / delta_u[m1] + 2.0) / 6.0
            m2 = nonzero & (argmax_c == 2)
            if m2.any():
                h[m2] = ((r[m2].astype(float) - g[m2].astype(float)) / delta_u[m2] + 4.0) / 6.0
        hi_f = hi_u.astype(float)
        s = np.divide(delta_u.astype(float), np.maximum(hi_f, 1e-8))
        return h % 1.0, s, hi_f / 255.0
    a = np.asarray(raw, float) / 255.0
    hi, lo = a.max(-1), a.min(-1)
    delta = hi - lo
    h = np.zeros_like(hi)
    nonzero = delta > 1e-8
    argmax_c = a.argmax(-1)
    for i in range(3):
        m = nonzero & (argmax_c == i)
        h[m] = ((a[..., (i + 1) % 3][m] - a[..., (i + 2) % 3][m]) / delta[m] + 2 * i) / 6.0
    return h % 1.0, delta / np.maximum(hi, 1e-8), hi


@lru_cache(maxsize=16)
def _hsv_bytes(shape: tuple[int, ...], rgb_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _uncached_hsv(np.frombuffer(rgb_bytes, dtype=np.uint8).reshape(shape))


def hsv(rgb: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert an RGB array in [0, 255] to (H, S, V) arrays in [0, 1]."""
    a = np.asarray(rgb)
    if (
        a.dtype != np.uint8
        or a.ndim != 3
        or a.shape[-1] != 3
        or not 4096 <= a.shape[0] * a.shape[1] <= 262144
    ):
        return _uncached_hsv(rgb)
    return tuple(part.copy() for part in _hsv_bytes(a.shape, a.tobytes()))  # type: ignore[return-value]


def color_name(rgb: Any) -> str:
    """Map an RGB triplet in [0, 255] to a coarse perceptual color name."""
    h, s, v = colorsys.rgb_to_hsv(*(np.asarray(rgb, float) / 255.0))
    if v < 0.17:
        return "black"
    if s < 0.18:
        return "white" if v > 0.75 else "gray"
    if h < 0.035 or h >= 0.96:
        return "red"
    if h < 0.095:
        return "orange"
    if h < 0.19:
        return "yellow"
    if h < 0.46:
        return "green"
    if h < 0.56:
        return "cyan"
    if h < 0.74:
        return "blue"
    return "purple"


def color_mask(
    rgb: Any,
    color: str,
    *,
    min_saturation: float = 0.20,
    min_value: float = 0.15,
) -> np.ndarray:
    """Return a boolean mask selecting pixels matching a named color bucket."""
    h, s, v = hsv(rgb)
    if color in SATURATED_COLORS:
        bins = np.digitize(h, HUE_BIN_EDGES) % len(SATURATED_COLORS)
        idx = SATURATED_COLORS.index(color)
        return (bins == idx) & (s > min_saturation) & (v > min_value)
    if color == "black":
        return v < 0.17
    if color == "white":
        return (s <= 0.28) & (v > 0.65)
    if color == "gray":
        return (s <= 0.28) & (v >= 0.17)
    raise ValueError(f"Unknown color bucket: {color!r}")
