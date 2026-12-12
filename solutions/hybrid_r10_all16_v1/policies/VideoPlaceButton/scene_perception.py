"""Scale- and E(3)-equivariant RGB-D tabletop perception and color matching."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from poliact.contracts import Detection, Observation
from poliact.perception import Perception
from poliact.perception.color import (
    ACHROMATIC_COLORS,
    SATURATED_COLORS,
    color_name as canonical_color_name,
    hsv as rgb_to_hsv,
)
from poliact.runtime import EpisodeContext

# Approximate canonical hue angles in [0, 1) aligned with poliact.perception.color.
_CANONICAL_HUE: dict[str, float] = {
    "red": 0.0,
    "orange": 0.075,
    "yellow": 0.165,
    "green": 0.333,
    "cyan": 0.50,
    "blue": 0.667,
    "purple": 0.833,
}

# Planar probe spec for detecting flat circular target rings on a single frame.
PLANAR_PROBE_SPEC: dict[str, Any] = {
    "geometry_mode": "planar",
    "pose_symmetry": "se2_so2",
    "population_mode": "open",
    "planar_max_thickness_ratio": 0.15,
}


@dataclass(frozen=True)
class RingCandidate:
    """Single-frame calibrated flat target ring observation."""

    xyz: np.ndarray
    size: np.ndarray
    diameter_m: float
    entity: Any


def estimate_support_z(perception: Perception, obs: Observation) -> float:
    """Estimate tabletop support plane height from calibrated RGB-D."""
    sup = perception.estimate_support(obs)
    if isinstance(sup, dict) and "center" in sup:
        return float(sup["center"][2])
    return 0.0


def filter_circular_flat_entities(
    entities: Sequence[Any],
    support_z: float | None = None,
    *,
    min_aspect: float = 0.68,
    max_thickness_ratio: float = 0.14,
    max_support_offset_m: float = 0.04,
    expected_diameter_m: float | None = None,
    volumetric_xys: Sequence[tuple[np.ndarray, float]] | None = None,
) -> list[RingCandidate]:
    """Filter planar entities to circular flat markers using scale-invariant geometry.

    Avoids 2-candidate median wipeout: only performs dominant-cluster outlier filtering
    when >= 3 candidates exist (guaranteeing non-empty output).
    """
    cands: list[RingCandidate] = []
    for ent in entities:
        xyz = getattr(ent, "xyz", None)
        size = getattr(ent, "size", None)
        if xyz is None or size is None:
            continue
        xyz_arr = np.asarray(xyz, dtype=float)
        size_arr = np.asarray(size, dtype=float)
        if xyz_arr.shape != (3,) or size_arr.shape != (3,):
            continue
        sx, sy, sz = float(size_arr[0]), float(size_arr[1]), float(size_arr[2])
        smax = max(sx, sy, 1e-6)
        smin = min(sx, sy)
        if smax < 0.015:
            continue
        aspect = smin / smax
        thick = sz / smax
        if aspect < min_aspect or thick > max_thickness_ratio:
            continue
        if support_z is not None and abs(float(xyz_arr[2]) - support_z) > max_support_offset_m:
            continue
        diam = 0.5 * (sx + sy)
        cands.append(RingCandidate(xyz=xyz_arr, size=size_arr, diameter_m=diam, entity=ent))

    if len(cands) <= 1:
        return cands

    # If a reference diameter is already known, keep candidates consistent with it (never wiping all).
    if expected_diameter_m is not None and expected_diameter_m > 0.01:
        matched = [c for c in cands if 0.68 * expected_diameter_m <= c.diameter_m <= 1.38 * expected_diameter_m]
        if matched:
            return matched

    # When >= 3 candidates exist, select the largest coherent diameter cluster (+-30%) to drop
    # isolated smaller cube-shadow or giant background artifacts without wiping valid rings.
    if len(cands) >= 3:
        best_cluster: list[RingCandidate] = []
        for ref in cands:
            cl = [c for c in cands if 0.72 * ref.diameter_m <= c.diameter_m <= 1.32 * ref.diameter_m]
            if len(cl) > len(best_cluster) or (
                len(cl) == len(best_cluster)
                and best_cluster
                and np.mean([c.size[2] for c in cl]) < np.mean([c.size[2] for c in best_cluster])
            ):
                best_cluster = cl
        if len(best_cluster) >= 2:
            return best_cluster
        return cands

    # Exactly 2 candidates: never apply arithmetic-median rejection (which can wipe both).
    # Only drop an obvious cube-shadow artifact sitting directly under a volumetric object that is
    # both much smaller and thicker than the other candidate.
    if len(cands) == 2 and volumetric_xys:
        a, b = cands[0], cands[1]
        def _is_under_vol(rc: RingCandidate) -> bool:
            return any(
                float(np.linalg.norm(rc.xyz[:2] - vxy)) <= 0.55 * vdiam and rc.diameter_m <= 1.15 * vdiam
                for vxy, vdiam in volumetric_xys
            )
        a_sub = _is_under_vol(a) and a.diameter_m < 0.72 * b.diameter_m and a.size[2] > 1.8 * b.size[2]
        b_sub = _is_under_vol(b) and b.diameter_m < 0.72 * a.diameter_m and b.size[2] > 1.8 * a.size[2]
        if a_sub and not b_sub:
            return [b]
        if b_sub and not a_sub:
            return [a]

    return cands


def detect_flat_rings(
    obs: Observation,
    support_z: float | None = None,
    *,
    expected_diameter_m: float | None = None,
    volumetric_xys: Sequence[tuple[np.ndarray, float]] | None = None,
) -> list[RingCandidate]:
    """Detect all flat circular target rings on a single Observation."""
    sub_ctx = EpisodeContext.from_replay([obs])
    sub_ctx.trackers.start("ring_probe", spec=PLANAR_PROBE_SPEC)
    ents = sub_ctx.trackers.query("ring_probe").data["result"].entities
    return filter_circular_flat_entities(
        ents,
        support_z=support_z,
        expected_diameter_m=expected_diameter_m,
        volumetric_xys=volumetric_xys,
    )


def detect_consensus_flat_rings(
    frames: Sequence[Observation],
    support_z: float | None = None,
    *,
    volumetric_xys: Sequence[tuple[np.ndarray, float]] | None = None,
) -> list[tuple[RingCandidate, Observation]]:
    """Build multi-frame consensus ring detections so a single-frame depth hole cannot drop a ring.

    Returns a list of (RingCandidate, source_obs) preferring the latest (e.g. exec[0]) observation
    for each physical ring location, augmented with any ring missed on the last frame but observed
    in immediately preceding settled frames.
    """
    if not frames:
        return []

    # Process from latest frame backward so exec[0] takes priority for positions.
    per_frame: list[tuple[Observation, list[RingCandidate]]] = []
    all_diams: list[float] = []
    for obs in reversed(frames):
        rings = detect_flat_rings(obs, support_z=support_z, volumetric_xys=volumetric_xys)
        per_frame.append((obs, rings))
        all_diams.extend(r.diameter_m for r in rings)

    ref_diam: float | None = None
    if len(all_diams) >= 3:
        best_cluster = max(
            ([d for d in all_diams if 0.72 * d0 <= d <= 1.32 * d0] for d0 in all_diams),
            key=len,
        )
        ref_diam = float(np.median(best_cluster)) if best_cluster else float(np.median(all_diams))
    elif all_diams:
        ref_diam = float(np.median(all_diams))

    merge_tol = max(0.032, 0.55 * (ref_diam if ref_diam else 0.073))

    consensus: list[tuple[RingCandidate, Observation]] = []
    for obs, rings in per_frame:
        for r in rings:
            if (
                len(all_diams) >= 3
                and ref_diam is not None
                and ref_diam > 0.01
                and not (0.68 * ref_diam <= r.diameter_m <= 1.38 * ref_diam)
            ):
                continue
            if all(float(np.linalg.norm(r.xyz[:2] - c.xyz[:2])) > merge_tol for c, _ in consensus):
                consensus.append((r, obs))
    if not consensus:
        for obs, rings in per_frame:
            for r in rings:
                if all(float(np.linalg.norm(r.xyz[:2] - c.xyz[:2])) > merge_tol for c, _ in consensus):
                    consensus.append((r, obs))
    return consensus


def _is_robot_or_non_tabletop(det: Detection, obs: Observation, support_z: float) -> bool:
    """Reject detections floating near the end-effector or not resting on the support plane."""
    xyz = np.asarray(det.xyz, dtype=float)
    size = np.asarray(det.size, dtype=float)
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    smax = max(sx, sy, 1e-6)
    smin = min(sx, sy)

    # Tabletop objects must rest on/near the support plane (E(3)-equivariant).
    bottom_z = float(det.features.get("bottom_z", xyz[2] - 0.5 * sz))
    z_margin = max(0.045, 0.7 * sz)
    if bottom_z > support_z + z_margin or bottom_z < support_z - 0.045:
        return True

    # Reject detections floating high above the tabletop (e.g., robot wrist/links).
    if bottom_z > support_z + 0.08:
        return True

    # Reject tall elongated robot base pedestal (very low aspect AND tall/wide).
    aspect = smin / smax
    if aspect < 0.44 and smax > 0.11 and sz > 0.075:
        return True

    # Reject detections immediately glued to lifted gripper fingers when TCP is high.
    tcp = np.asarray(obs.tcp[:3], dtype=float)
    if tcp[2] > support_z + 0.22 and float(np.linalg.norm(xyz - tcp)) < 0.09:
        return True

    return False


def _dedup_detections_xy(dets: Sequence[Detection], min_sep_m: float) -> list[Detection]:
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda item: (-int(item.points), -len(item.views))):
        xy = np.asarray(d.xyz[:2], dtype=float)
        if all(float(np.linalg.norm(xy - np.asarray(k.xyz[:2], dtype=float))) >= min_sep_m for k in kept):
            kept.append(d)
    return kept


def detect_tabletop_volumetric(
    perception: Perception,
    obs: Observation,
    support_z: float,
) -> list[Detection]:
    """Detect all 3D volumetric objects resting on the tabletop (cubes, blocks, buttons).

    Uses no brittle height-ratio cutoff or hard upper size cap so taller/narrower buttons,
    rectangular blocks, and scaled cubes are all preserved without dead zones.
    """
    raw_dets = perception.detect(obs)
    vol_dets: list[Detection] = []
    for d in raw_dets:
        size = np.asarray(d.size, dtype=float)
        sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
        smax = max(sx, sy, 1e-6)
        smin = min(sx, sy)
        # Skip flat surface markings (rings/decals).
        if sz < 0.010 or (sz / smax) < 0.14:
            continue
        if (smin / smax) < 0.30:
            continue
        if _is_robot_or_non_tabletop(d, obs, support_z):
            continue
        vol_dets.append(d)
    return _dedup_detections_xy(vol_dets, min_sep_m=0.024)


def filter_graspable_objects(
    vol_dets: Sequence[Detection],
    *,
    excluded_button_xys: Sequence[np.ndarray] | None = None,
    exclude_radius_m: float = 0.055,
) -> list[Detection]:
    """Filter tabletop volumetric objects to graspable object candidates.

    Primarily excludes physically identified button locations from the demonstration.
    When no button XY is known, applies a clean non-overlapping geometric preference.
    """
    if not vol_dets:
        return []

    kept: list[Detection] = []
    for d in vol_dets:
        xy = np.asarray(d.xyz[:2], dtype=float)
        if excluded_button_xys and any(
            float(np.linalg.norm(xy - np.asarray(bxy, dtype=float))) <= exclude_radius_m
            for bxy in excluded_button_xys
        ):
            continue
        kept.append(d)

    if excluded_button_xys:
        return kept if kept else list(vol_dets)

    # Without explicit button exclusion, softly separate compact objects from wider low-profile pads
    # without any dead zone: partition cleanly at height_ratio >= 0.45.
    compact = [
        d
        for d in kept
        if float(d.size[2]) / max(float(d.size[0]), float(d.size[1]), 1e-6) >= 0.45
    ]
    return compact if compact else kept


def detect_volumetric_objects(
    perception: Perception,
    obs: Observation,
    support_z: float,
    *,
    excluded_button_xys: Sequence[np.ndarray] | None = None,
) -> tuple[list[Detection], list[Detection]]:
    """Return (graspable_candidates, all_volumetric_objects) without overlapping dead zones."""
    all_vol = detect_tabletop_volumetric(perception, obs, support_z)
    cubes = filter_graspable_objects(all_vol, excluded_button_xys=excluded_button_xys)
    return cubes, all_vol


def _normalize_rgb01(rgb_raw: Any) -> np.ndarray:
    rgb = np.asarray(rgb_raw, dtype=float).reshape(3)
    if rgb.max() > 1.5:
        rgb = rgb / 255.0
    return np.clip(rgb, 0.0, 1.0)


def _hsv_from_rgb(rgb_raw: Any) -> tuple[float, float, float]:
    """Compute normalized (h, s, v) in [0, 1] from an RGB triplet."""
    rgb255 = _normalize_rgb01(rgb_raw) * 255.0
    h_arr, s_arr, v_arr = rgb_to_hsv(rgb255.reshape(1, 1, 3))
    return float(h_arr[0, 0]), float(s_arr[0, 0]), float(v_arr[0, 0])


def detection_hsv(det: Detection) -> tuple[float, float, float]:
    """Compute normalized (h, s, v) in [0, 1] for a Detection's representative RGB."""
    return _hsv_from_rgb(det.rgb)


def detection_color_name(det: Detection) -> str:
    """Resolve canonical color name using both detection metadata and poliact.perception.color."""
    raw = (det.color or "").strip().lower()
    if raw and raw != "unknown":
        return raw
    rgb255 = _normalize_rgb01(det.rgb) * 255.0
    return str(canonical_color_name(rgb255)).strip().lower()


def _hue_distance(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 1.0
    return min(d, 1.0 - d)


def _chromaticity_distance(rgb1: np.ndarray, rgb2: np.ndarray) -> float:
    """Illumination-scale-invariant normalized chromaticity L2 distance."""
    c1 = rgb1 / max(float(rgb1.sum()), 1e-4)
    c2 = rgb2 / max(float(rgb2.sum()), 1e-4)
    return float(np.linalg.norm(c1 - c2))


def _is_achromatic_hsv(s: float, v: float) -> bool:
    return (s < 0.25) or (v < 0.13)


def rgb_color_score(
    rgb_raw: Any,
    det_col: str,
    target_color: str,
    reference_rgb: np.ndarray | None = None,
) -> float:
    """Calibrated, saturation-gated compatibility score robust to photometric drift.

    Prevents false positives on achromatic distractors (white/gray/black), adjacent hues
    (e.g., orange vs red, yellow vs orange), and low-exposure dark cubes.
    """
    target = (target_color or "").strip().lower()
    if not target:
        return 1.0

    rgb1 = _normalize_rgb01(rgb_raw)
    h, s, v = _hsv_from_rgb(rgb1)
    obs_achromatic = _is_achromatic_hsv(s, v)

    score = 0.0
    if target in _CANONICAL_HUE:
        # Strict chromatic gating: achromatic pixels cannot match saturated hues.
        if obs_achromatic:
            return -2.0
        # Smooth saturation/brightness gate in [0, 1] ramping from s=0.25..0.55 and v=0.13..0.30.
        s_gate = float(np.clip((s - 0.25) / 0.30, 0.0, 1.0))
        v_gate = float(np.clip((v - 0.13) / 0.17, 0.0, 1.0))
        chroma_gate = s_gate * v_gate

        dh = _hue_distance(h, _CANONICAL_HUE[target])
        # Tight hue kernel (sigma=0.045 ~ 16 deg) cleanly separates adjacent canonical hues.
        score += (2.5 * math.exp(-((dh / 0.045) ** 2))) * chroma_gate

        if det_col == target:
            score += 2.0 * chroma_gate
        elif det_col in _CANONICAL_HUE and det_col != target:
            # Penalize contradicting canonical saturated hue unless hue angle is close to boundary.
            if dh > 0.055:
                score -= 1.5
        elif det_col in ACHROMATIC_COLORS:
            score -= 1.5

        if reference_rgb is not None:
            rgb2 = _normalize_rgb01(reference_rgb)
            h2, s2, v2 = _hsv_from_rgb(rgb2)
            if not _is_achromatic_hsv(s2, v2):
                dh_ref = _hue_distance(h, h2)
                d_chrom = _chromaticity_distance(rgb1, rgb2)
                # Illumination-invariant hue + chromaticity agreement (zero positive-octant bias).
                ref_sim = math.exp(-((dh_ref / 0.055) ** 2)) * math.exp(-((d_chrom / 0.18) ** 2))
                score += 1.5 * ref_sim * chroma_gate
                if dh_ref > 0.075 or d_chrom > 0.25:
                    score -= 1.0
    elif target in ACHROMATIC_COLORS:
        # Strict achromatic gating: saturated pixels cannot match black/gray/white.
        if not obs_achromatic and s >= 0.32 and v >= 0.16:
            return -2.0
        achrom_gate = float(np.clip((0.35 - s) / 0.20, 0.0, 1.0))
        if target == "black":
            val_sim = math.exp(-((v / 0.18) ** 2))
            score += 2.5 * val_sim + 0.5 * achrom_gate
        elif target == "white":
            val_sim = math.exp(-(((1.0 - v) / 0.22) ** 2))
            score += 2.5 * val_sim * achrom_gate
        else:  # gray
            val_sim = math.exp(-(((v - 0.55) / 0.25) ** 2))
            score += 2.5 * val_sim * achrom_gate
        if det_col == target:
            score += 1.5
        elif det_col in _CANONICAL_HUE:
            score -= 1.5
        if reference_rgb is not None:
            rgb2 = _normalize_rgb01(reference_rgb)
            _, s2, v2 = _hsv_from_rgb(rgb2)
            if _is_achromatic_hsv(s2, v2):
                score += 1.0 * math.exp(-(((v - v2) / 0.20) ** 2))
    else:
        if det_col == target:
            score += 3.0

    return float(score)


def color_match_score(
    det: Detection,
    target_color: str,
    reference_rgb: np.ndarray | None = None,
) -> float:
    """Calibrated continuous compatibility score for a Detection against target_color."""
    return rgb_color_score(det.rgb, detection_color_name(det), target_color, reference_rgb=reference_rgb)


def match_cube_by_color(
    cubes: Sequence[Detection],
    target_color: str,
    reference_rgb: np.ndarray | None = None,
    min_score: float = 1.0,
    allow_map_fallback: bool = False,
) -> Detection | None:
    """Select the tabletop cube best matching target_color (with optional MAP fallback)."""
    if not cubes:
        return None
    scored = [
        (color_match_score(c, target_color, reference_rgb=reference_rgb), c)
        for c in cubes
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_det = scored[0]
    if best_score < min_score and not allow_map_fallback:
        return None
    return best_det


def rgb_matches_color(
    rgb_raw: Any,
    observed_color: str,
    target_color: str,
    all_scene_cubes: Sequence[Detection] | None = None,
    reference_rgb: np.ndarray | None = None,
) -> bool:
    """Decide whether a measured RGB/color observation belongs to target_color.

    Uses illumination-invariant chromaticity and nearest-prototype verification against
    distinct scene cubes so achromatic, adjacent-hue, and dark distractors are rejected.
    """
    target = (target_color or "").strip().lower()
    if not target:
        return True

    rgb1 = _normalize_rgb01(rgb_raw)
    obs_col = (observed_color or "").strip().lower()
    if not obs_col or obs_col == "unknown":
        obs_col = str(canonical_color_name(rgb1 * 255.0)).strip().lower()

    score = rgb_color_score(rgb1, obs_col, target, reference_rgb=reference_rgb)

    # Reject immediately if chromatic/achromatic class mismatches.
    if score < 0.0:
        return False

    # If multiple cubes exist in the scene, verify via nearest-prototype chromaticity matching
    # (prevents adjacent-hue or shifted distractors from merging with target_color).
    if all_scene_cubes and len(all_scene_cubes) >= 2:
        target_cube = match_cube_by_color(
            all_scene_cubes, target, reference_rgb=reference_rgb, min_score=0.5
        )
        if target_cube is not None:
            def _proto_dist(cube_det: Detection) -> float:
                c_rgb = _normalize_rgb01(cube_det.rgb)
                h1, s1, v1 = _hsv_from_rgb(rgb1)
                h2, s2, v2 = _hsv_from_rgb(c_rgb)
                a1, a2 = _is_achromatic_hsv(s1, v1), _is_achromatic_hsv(s2, v2)
                if a1 != a2:
                    return 2.0
                if a1 and a2:
                    return abs(v1 - v2) + 0.5 * abs(s1 - s2)
                return _hue_distance(h1, h2) * 3.0 + _chromaticity_distance(rgb1, c_rgb)

            dists = [(_proto_dist(c), c) for c in all_scene_cubes]
            dists.sort(key=lambda item: item[0])
            nearest_dist, nearest_cube = dists[0]
            if nearest_cube is not target_cube:
                # Another distinct scene cube is strictly closer unless tied with same color.
                if detection_color_name(nearest_cube) != target:
                    return False
            if nearest_dist <= 0.32 and score >= 1.2:
                return True

    if obs_col == target and score >= 1.2:
        return True
    return score >= 2.2
