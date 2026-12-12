"""Scale- and appearance-robust tabletop RGB-D perception utilities."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

import numpy as np

from poliact.contracts import Detection, Observation
from poliact.perception.color import ACHROMATIC_COLORS, color_name, hsv
from poliact.perception.scene import Perception
from poliact.runtime import EpisodeContext
import poliact.tracker as trk

# Canonical HSV prototypes: (hue_deg_or_None, min_sat, target_val)
COLOR_PROTOTYPES: dict[str, tuple[float | None, float, float]] = {
    "red": (0.0, 0.45, 0.65),
    "orange": (26.0, 0.50, 0.75),
    "yellow": (58.0, 0.45, 0.85),
    "green": (120.0, 0.45, 0.65),
    "cyan": (180.0, 0.45, 0.75),
    "blue": (235.0, 0.45, 0.65),
    "purple": (278.0, 0.35, 0.65),
    "magenta": (305.0, 0.45, 0.75),
    "pink": (335.0, 0.25, 0.85),
    "brown": (28.0, 0.35, 0.38),
    "white": (None, 0.0, 0.90),
    "gray": (None, 0.0, 0.55),
    "black": (None, 0.0, 0.12),
}


@dataclass(frozen=True)
class SupportPlane:
    center: np.ndarray
    normal: np.ndarray

    @property
    def z(self) -> float:
        return float(self.center[2])

    def height_above(self, xyz: Any) -> float:
        p = np.asarray(xyz, dtype=float)
        return float(np.dot(p - self.center, self.normal))


def front_view_obs(obs: Observation) -> Observation:
    """Return a view-filtered Observation containing the static workspace camera when present."""
    if "front" in obs.cameras:
        return replace(obs, cameras={"front": obs.cameras["front"]})
    first_key = next(iter(obs.cameras))
    return replace(obs, cameras={first_key: obs.cameras[first_key]})


def estimate_support_plane(perception: Perception, obs: Observation) -> SupportPlane:
    """Estimate tabletop support plane (center and upward unit normal) for tilt-invariant height queries."""
    sup = perception.estimate_support(obs)
    if sup is not None and "center" in sup and "normal" in sup:
        normal = np.asarray(sup["normal"], dtype=float)
        norm = float(np.linalg.norm(normal))
        if norm > 1e-6:
            normal = normal / norm
            if normal[2] < 0.0:
                normal = -normal
            return SupportPlane(center=np.asarray(sup["center"], dtype=float), normal=normal)
    return SupportPlane(center=np.zeros(3, dtype=float), normal=np.array([0.0, 0.0, 1.0], dtype=float))


def _plane_height(support: SupportPlane | float, xyz: Any) -> float:
    if isinstance(support, SupportPlane):
        return support.height_above(xyz)
    return float(np.asarray(xyz, dtype=float)[2]) - float(support)


def _is_robot_or_high_clutter(det: Detection, obs: Observation, support: SupportPlane | float) -> bool:
    """Reject detections belonging to elevated robot arm/gripper or tall non-tabletop robot pedestal."""
    z_rel = _plane_height(support, det.xyz)
    if z_rel > 0.18:
        return True
    if obs.tcp is not None:
        tcp_xyz = np.asarray(obs.tcp[:3], dtype=float)
        if float(np.linalg.norm(det.xyz - tcp_xyz)) < 0.075 and z_rel > 0.08:
            return True
    sx, sy, sz = float(det.size[0]), float(det.size[1]), float(det.size[2])
    horiz_max = max(sx, sy)
    horiz_min = max(min(sx, sy), 1e-4)
    if sz > 0.075 and horiz_max > 0.10:
        return True
    if horiz_max > 0.11 and (horiz_max / horiz_min) > 1.85:
        return True
    return False


def detect_volumetric_objects(
    perception: Perception,
    obs: Observation,
    support: SupportPlane | float,
) -> list[Detection]:
    """Return volumetric detections (cubes, buttons, robot base) while excluding noisy flat lamina."""
    dets = perception.detect(obs)
    out: list[Detection] = []
    for d in dets:
        sz = float(d.size[2])
        hmax = max(float(d.size[0]), float(d.size[1]), 1e-4)
        # Require both vertical relief (>14mm) and volumetric aspect (>0.24) so 4mm rings under
        # depth noise (sz ~ 13mm, horiz ~ 75mm -> aspect ~ 0.17) never self-occlude as cubes.
        if sz > 0.014 and (sz / hmax) > 0.24:
            out.append(d)
    return out


def detect_cubes(
    perception: Perception,
    obs: Observation,
    support: SupportPlane | float,
) -> list[Detection]:
    """Detect graspable volumetric tabletop cubes using scale-equivariant proportions."""
    dets = perception.detect(obs)
    candidates: list[Detection] = []
    for d in dets:
        if _is_robot_or_high_clutter(d, obs, support):
            continue
        sx, sy, sz = float(d.size[0]), float(d.size[1]), float(d.size[2])
        horiz_max = max(sx, sy)
        horiz_min = max(min(sx, sy), 1e-4)
        z_rel = _plane_height(support, d.xyz)
        # Scale-inclusive volumetric cube criteria (supports 2.0–9.0 cm cubes while rejecting
        # flat target rings with sz <= 0.008 and wide low buttons with sz/horiz_max ~ 0.30).
        if z_rel < 0.010 or z_rel > 0.15:
            continue
        if sz < 0.012 or horiz_max < 0.012 or horiz_max > 0.10:
            continue
        if horiz_max / horiz_min > 1.75:
            continue
        if sz / max(horiz_max, 1e-4) < 0.40:
            continue
        candidates.append(d)

    candidates.sort(key=lambda d: (len(d.views), int(d.points)), reverse=True)
    kept: list[Detection] = []
    for d in candidates:
        rad = 0.5 * max(float(d.size[0]), float(d.size[1]), 0.025)
        if any(float(np.linalg.norm(d.xyz[:2] - k.xyz[:2])) < 0.85 * rad for k in kept):
            continue
        kept.append(d)
    return kept


def detect_obstacles(
    perception: Perception,
    obs: Observation,
    support: SupportPlane | float,
    *,
    exclude_xy: Sequence[np.ndarray] = (),
    exclude_radius_m: float = 0.035,
) -> list[Detection]:
    """Detect tabletop volumetric obstacles (neighboring cubes, button) for collision-free yaw planning."""
    dets = perception.detect(obs)
    obstacles: list[Detection] = []
    for d in dets:
        z_rel = _plane_height(support, d.xyz)
        if z_rel > 0.15 or float(d.size[2]) < 0.012:
            continue
        if obs.tcp is not None and float(np.linalg.norm(d.xyz - np.asarray(obs.tcp[:3], float))) < 0.075 and z_rel > 0.07:
            continue
        if any(float(np.linalg.norm(d.xyz[:2] - ex[:2])) < exclude_radius_m for ex in exclude_xy):
            continue
        obstacles.append(d)
    return obstacles


def _circular_hue_diff_deg(h1: float, h2: float) -> float:
    diff = abs(h1 - h2) % 360.0
    return min(diff, 360.0 - diff)


def _rgb_to_hsv_scalar(rgb: np.ndarray) -> tuple[float, float, float]:
    arr = np.asarray(rgb, dtype=float).reshape(1, 1, 3)
    arr = np.clip(arr, 0.0, 255.0)
    h, s, v = hsv(arr)
    return float(h[0, 0]) * 360.0, float(s[0, 0]), float(v[0, 0])


def appearance_distance(rgb_a: np.ndarray, rgb_b: np.ndarray) -> float:
    """Episode-internal chromatic + luminance distance between two observed cube RGB values.

    Invariant to global white-balance / exposure shifts shared across the same scene because both
    samples come from live observations of the same episode rather than fixed canonical prototypes.
    """
    a = np.clip(np.asarray(rgb_a, dtype=float), 0.0, 255.0) / 255.0
    b = np.clip(np.asarray(rgb_b, dtype=float), 0.0, 255.0) / 255.0
    ha, sa, va = _rgb_to_hsv_scalar(rgb_a)
    hb, sb, vb = _rgb_to_hsv_scalar(rgb_b)
    rgb_d = float(np.linalg.norm(a - b))
    sat_w = min(sa, sb)
    hue_d = (_circular_hue_diff_deg(ha, hb) / 180.0) * sat_w
    return rgb_d + 0.8 * hue_d + 0.3 * abs(sa - sb) + 0.2 * abs(va - vb)


def score_color_match(rgb: np.ndarray, target_color: str, detected_name: str = "unknown") -> float:
    """Compute a continuous similarity score (higher is better) between an RGB sample and target_color.

    Never awards positive scores for an unknown/unrecognized target name.
    """
    target = target_color.lower().strip()
    proto = COLOR_PROTOTYPES.get(target)
    if proto is None:
        return -2.0

    h_deg, sat, val = _rgb_to_hsv_scalar(rgb)
    p_hue, p_sat, p_val = proto
    label_bonus = 0.35 if (detected_name and detected_name != "unknown" and detected_name == target) else 0.0

    if p_hue is None or target in ACHROMATIC_COLORS:
        sat_pen = 2.0 * sat
        val_pen = 1.6 * abs(val - p_val)
        return label_bonus - sat_pen - val_pen

    hue_diff = _circular_hue_diff_deg(h_deg, p_hue)
    hue_pen = (hue_diff / 45.0) ** 1.5
    sat_pen = 1.5 * max(0.0, p_sat - sat)
    val_weight = 1.2 if target in ("brown", "pink") else 0.25
    val_pen = val_weight * abs(val - p_val)
    return label_bonus - hue_pen - sat_pen - val_pen


def match_cube_by_color(
    cubes: Sequence[Detection],
    target_color: str,
    *,
    excluded_colors: Sequence[str] = (),
    reference_rgb: np.ndarray | None = None,
) -> Detection | None:
    """Select the cube best matching target_color (or reference_rgb from the same episode)."""
    if not cubes:
        return None
    scored: list[tuple[float, Detection]] = []
    for c in cubes:
        cname = c.color if c.color and c.color != "unknown" else color_name(c.rgb)
        if cname in excluded_colors and len(cubes) > 1:
            continue
        sc = score_color_match(c.rgb, target_color, cname)
        if reference_rgb is not None:
            sc = sc - 1.2 * appearance_distance(c.rgb, reference_rgb)
        scored.append((sc, c))
    if not scored:
        scored = [(score_color_match(c.rgb, target_color, c.color), c) for c in cubes]
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def filter_ring_candidates(
    entities: Sequence[Any],
    support: SupportPlane | float,
    volumetric_obs: Sequence[Detection],
    *,
    expected_diam_m: float | None = None,
    allow_flush: bool = False,
) -> list[Any]:
    """Filter planar tracker entities to clean circular flat target rings.

    Tilt-invariant height above the fitted support plane, zero hardcoded colors/coordinates,
    and full flush-surface support regardless of whether expected_diam_m is provided.
    """
    vol_circles = [
        (np.asarray(d.xyz[:2], dtype=float), 0.5 * max(float(d.size[0]), float(d.size[1])))
        for d in volumetric_obs
    ]

    def _collect(z_lo: float, z_hi: float, max_aspect: float) -> list[tuple[Any, float, float]]:
        out: list[tuple[Any, float, float]] = []
        for e in entities:
            if e.xyz is None or e.size is None:
                continue
            z_rel = _plane_height(support, e.xyz)
            if not (z_lo <= z_rel <= z_hi):
                continue
            sx, sy, sh = float(e.size[0]), float(e.size[1]), float(e.size[2])
            diam = 0.5 * (sx + sy)
            aspect = max(sx, sy) / max(min(sx, sy), 1e-4)
            if aspect > max_aspect:
                continue
            if sh > 0.22 * max(sx, sy):
                continue
            if expected_diam_m is not None:
                if not (0.60 * expected_diam_m <= diam <= 1.45 * expected_diam_m):
                    continue
            else:
                if not (0.020 <= diam <= 0.22):
                    continue
            xy = np.asarray(e.xyz[:2], dtype=float)
            excl_pad = max(0.012, 0.18 * diam)
            if any(float(np.linalg.norm(xy - vxy)) < max(0.038, vrad + excl_pad) for vxy, vrad in vol_circles):
                continue
            out.append((e, diam, z_rel))
        return out

    if allow_flush:
        # Scene rings are already known to sit flush / near-zero relief; search full plane band directly.
        chosen = _collect(-0.004, 0.028, 1.38)
    else:
        # Prefer raised planar lamina (z_rel >= 2.0mm) to reject z~0 woodgrain patches, while STILL
        # allowing flush fallback whenever expected_diam_m is set (e.g. tilted/thin rings) or <2 raised found.
        raised = _collect(0.0020, 0.028, 1.40)
        chosen = list(raised)
        if expected_diam_m is not None:
            # Include any flush compact circle matching expected_diam_m tightly (rejects irregular table texture).
            flush_tight = _collect(-0.004, 0.0020, 1.28)
            for e, d, zr in flush_tight:
                if abs(d - expected_diam_m) <= 0.24 * expected_diam_m:
                    xy = np.asarray(e.xyz[:2], dtype=float)
                    if not any(float(np.linalg.norm(xy - np.asarray(r.xyz[:2], float))) < 0.55 * d for r, _, _ in chosen):
                        chosen.append((e, d, zr))
        elif len(chosen) < 2:
            flush = _collect(-0.004, 0.028, 1.35)
            if len(flush) >= 2:
                chosen = flush

    if not chosen:
        return []

    # Consensus diameter clustering when ring scale is not yet known.
    if expected_diam_m is None and len(chosen) >= 3:
        diams = np.array([d for _, d, _ in chosen], dtype=float)
        best_cluster: list[tuple[Any, float, float]] = []
        for d0 in diams:
            cluster = [(e, d, zr) for e, d, zr in chosen if abs(d - d0) <= 0.22 * d0]
            if len(cluster) > len(best_cluster):
                best_cluster = cluster
        if len(best_cluster) >= 2:
            chosen = best_cluster

    rings: list[Any] = []
    for e, diam, _ in chosen:
        xy = np.asarray(e.xyz[:2], dtype=float)
        if any(float(np.linalg.norm(xy - np.asarray(r.xyz[:2], dtype=float))) < 0.55 * diam for r in rings):
            continue
        rings.append(e)
    return rings


def detect_rings_on_frame(
    obs: Observation,
    *,
    perception: Perception | None = None,
    support: SupportPlane | float | None = None,
    expected_diam_m: float | None = None,
    allow_flush: bool = False,
) -> tuple[list[Any], SupportPlane]:
    """Detect all clean flat circular target rings visible on a single frame using poliact.tracker."""
    fo = front_view_obs(obs)
    perc = perception or Perception()
    plane = (
        support
        if isinstance(support, SupportPlane)
        else (
            SupportPlane(np.array([0.0, 0.0, float(support)]), np.array([0.0, 0.0, 1.0]))
            if support is not None
            else estimate_support_plane(perc, obs)
        )
    )
    vol_obs = detect_volumetric_objects(perc, obs, plane)

    base = asdict(trk.PRESETS["flat_surface_marker"])
    spec0 = trk.load_spec({
        **base,
        "planar_max_thickness_ratio": 0.15,
        "min_object_area_px": 20.0,
        "appearance_weight": 0.0,
        "orientation_weight": 0.0,
    })
    ctx0 = EpisodeContext.from_replay([fo])
    ctx0.trackers.start("ring_probe", spec=spec0)
    ents = ctx0.trackers.query("ring_probe").data["result"].entities
    ctx0.trackers.stop("ring_probe")

    rings = filter_ring_candidates(
        ents, plane, vol_obs, expected_diam_m=expected_diam_m, allow_flush=allow_flush
    )
    return rings, plane
