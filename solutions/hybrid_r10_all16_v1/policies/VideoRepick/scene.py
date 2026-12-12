"""E(3)/Sim(3)-equivariant RGB-D tabletop scene decomposition and physical conservation matching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from poliact.contracts import Detection, Observation
from poliact.perception import Perception, PerceptionConfig
from poliact.perception.geometry import backproject


def build_scene_perception() -> Perception:
    """Geometry-component perception avoids color-splitting shaded surfaces and fuses partial views."""
    return Perception(PerceptionConfig(geometry_components=True, fusion_distance_m=0.028))


@dataclass
class ButtonRegion:
    xy: np.ndarray
    half_xy: np.ndarray
    top_z: float


@dataclass
class SceneSnapshot:
    support_z: float
    objects: list[Detection]
    buttons: list[Detection]
    occluders: list[Detection]
    max_occluder_z: float


def detection_top_z(det: Detection) -> float:
    return float(det.features.get("top_z", det.xyz[2] + 0.5 * det.size[2]))


def detection_bottom_z(det: Detection) -> float:
    return float(det.features.get("bottom_z", det.xyz[2] - 0.5 * det.size[2]))


def button_region_from_detection(det: Detection) -> ButtonRegion:
    """Record a fixed button's actual horizontal footprint and top height."""
    half_xy = np.clip(0.5 * np.asarray(det.size[:2], dtype=float), 0.020, 0.065)
    return ButtonRegion(
        xy=np.asarray(det.xyz[:2], dtype=float).copy(),
        half_xy=half_xy,
        top_z=detection_top_z(det),
    )


def _oriented_xy_box(
    det: Detection,
    obs: Observation | None = None,
    support_z: float = 0.0,
) -> tuple[float, float, np.ndarray]:
    """
    Compute E(3) rotation-invariant (minor_extent, major_extent, major_unit_xy) via 2D PCA
    on the detection's backprojected RGB-D points when cameras are available, falling back
    to (min, max) AABB extents and det.axis[:2] for synthetic/camera-free inputs.
    """
    if obs is not None and obs.cameras and det.views:
        pts_list: list[np.ndarray] = []
        top_z = detection_top_z(det)
        bot_z = detection_bottom_z(det)
        rad_lim = 0.65 * float(np.hypot(det.size[0], det.size[1])) + 0.02
        for cname, bbox in det.views.items():
            cam = obs.cameras.get(cname)
            if cam is None:
                continue
            x0, y0, x1, y1 = [int(v) for v in bbox]
            h, w = cam.depth_m.shape[:2]
            x0, x1 = max(0, x0), min(w, x1)
            y0, y1 = max(0, y0), min(h, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            mask = np.zeros((h, w), dtype=bool)
            mask[y0:y1, x0:x1] = True
            p3, _ = backproject(cam, mask=mask, stride=2)
            if len(p3) == 0:
                continue
            valid = (
                np.isfinite(p3[:, 0])
                & (p3[:, 2] >= max(support_z + 0.004, bot_z - 0.01))
                & (p3[:, 2] <= top_z + 0.015)
                & (np.linalg.norm(p3[:, :2] - det.xyz[:2], axis=1) <= rad_lim)
            )
            if np.any(valid):
                pts_list.append(p3[valid, :2])
        if pts_list:
            xy = np.vstack(pts_list)
            if len(xy) >= 6:
                centered = xy - xy.mean(axis=0, keepdims=True)
                cov = (centered.T @ centered) / max(1, len(xy) - 1)
                evals, evecs = np.linalg.eigh(cov)
                # evecs[:, 1] is major axis, evecs[:, 0] is minor axis
                u_maj = evecs[:, 1]
                u_min = evecs[:, 0]
                proj_maj = centered @ u_maj
                proj_min = centered @ u_min
                ext_maj = float(np.percentile(proj_maj, 98) - np.percentile(proj_maj, 2))
                ext_min = float(np.percentile(proj_min, 98) - np.percentile(proj_min, 2))
                if ext_min > ext_maj:
                    ext_min, ext_maj = ext_maj, ext_min
                    u_maj = u_min
                if ext_maj > 1e-4:
                    return ext_min, ext_maj, u_maj / max(1e-9, float(np.linalg.norm(u_maj)))

    sx, sy = float(det.size[0]), float(det.size[1])
    ax = np.asarray(det.axis[:2], dtype=float)
    an = float(np.linalg.norm(ax))
    if an > 1e-6:
        u = ax / an
    else:
        u = np.array([1.0, 0.0] if sx >= sy else [0.0, 1.0], dtype=float)
    return (sx, sy, u) if sx <= sy else (sy, sx, u)


def button_geometry_score(
    det: Detection,
    support_z: float,
    *,
    oriented_xy: tuple[float, float] | None = None,
) -> float:
    """
    Soft geometric score indicating how well a tabletop detection matches a fixed stop button.
    Accommodates scaled buttons (~4.0–13.5 cm) and partially FOV-truncated buttons without
    razor-thin hard walls.
    """
    if det.kind == "button":
        return 10.0
    top_z = detection_top_z(det)
    height = top_z - support_z
    if oriented_xy is not None:
        xy_min, xy_max = oriented_xy
    else:
        xy_min, xy_max, _ = _oriented_xy_box(det)
    if height < 0.008 or height > 0.080:
        return -1.0
    if xy_max < 0.040 or xy_max > 0.145:
        return -1.0
    if height > 0.80 * xy_max:
        return -1.0
    # Flat, broad, roughly square button base with a stepped raised center cap
    # (step_ratio ≈ 0.45-0.55 for a real push-button vs ~0.00-0.12 for flat-topped blocks/clusters)
    aspect = xy_min / max(xy_max, 1e-6)
    if aspect < 0.40:
        return -1.0
    flatness = 1.0 - min(1.0, height / max(xy_max, 1e-6))
    broadness = min(1.0, max(0.0, (xy_max - 0.040) / 0.040))
    step_ratio = float(np.clip((top_z - float(det.xyz[2])) / max(height, 1e-4), 0.0, 0.65))
    return 2.0 * aspect + 2.0 * flatness + 2.0 * broadness + 4.0 * step_ratio


def is_inside_obstacle_projection(
    det: Detection,
    occ: Detection,
    *,
    occ_box: tuple[float, float, np.ndarray] | None = None,
    margin_m: float = 0.015,
) -> bool:
    """
    Anisotropic oriented-box projection test: returns True only if det's center lies strictly
    within occ's own horizontal oriented footprint (+ tight margin_m), avoiding circular dead
    zones around thin barriers/screens while staying E(3) rotation-invariant.
    """
    occ_min, occ_max, u = occ_box if occ_box is not None else _oriented_xy_box(occ)
    v = np.array([-u[1], u[0]], dtype=float)
    rel = np.asarray(det.xyz[:2] - occ.xyz[:2], dtype=float)
    along = abs(float(np.dot(rel, u)))
    across = abs(float(np.dot(rel, v)))
    return bool(along <= 0.5 * occ_max + margin_m and across <= 0.5 * occ_min + margin_m)


def is_inside_button_region(det: Detection, region: ButtonRegion, *, margin_m: float = 0.008) -> bool:
    """Tight anisotropic containment check for a known fixed button (including clipped fragments)."""
    dx = abs(float(det.xyz[0] - region.xy[0]))
    dy = abs(float(det.xyz[1] - region.xy[1]))
    if dx > float(region.half_xy[0]) + margin_m or dy > float(region.half_xy[1]) + margin_m:
        return False
    return detection_top_z(det) <= region.top_z + 0.016


def analyze_scene(
    obs: Observation,
    perc: Perception | None = None,
    *,
    support_z: float | None = None,
    button_region: ButtonRegion | None = None,
    exclude_button_like: bool = False,
) -> SceneSnapshot:
    """
    Decompose an RGB-D observation into support plane, graspable tabletop objects,
    button candidates, and tall/bulky static obstacles.
    Graspability depends on minor horizontal width (fitting inside parallel jaws) rather than
    arbitrary tight xy_max/height walls.
    """
    p = perc or build_scene_perception()
    if support_z is None:
        sup = p.estimate_support(obs)
        sup_z = float(sup["center"][2]) if sup is not None else 0.0
    else:
        sup_z = float(support_z)

    dets = p.detect(obs)
    tcp_xyz = np.asarray(obs.tcp[:3], dtype=float)
    finger_span = float(np.sum(obs.fingers_m)) if len(obs.fingers_m) else 0.08
    max_grasp_span = max(0.08, finger_span)

    occluders: list[Detection] = []
    occluder_boxes: list[tuple[float, float, np.ndarray]] = []
    remaining: list[tuple[Detection, float, float, float, float, float]] = []

    for d in dets:
        top_z = detection_top_z(d)
        bot_z = detection_bottom_z(d)
        height = top_z - sup_z
        xy_min, xy_max, u_maj = _oriented_xy_box(d, obs, sup_z)

        # Exclude floating elevated robot links (hand/wrist/forearm suspended above the table)
        if bot_z > sup_z + 0.105 or (float(np.linalg.norm(d.xyz - tcp_xyz)) < 0.15 and d.xyz[2] > sup_z + 0.10):
            continue

        # Tall barriers (>18 cm), wide walls (>26 cm), or bulky ungraspable pedestals/robot base
        is_bulky_base = height > 0.075 and xy_max > 0.125 and xy_min > 0.68 * max_grasp_span
        if height > 0.18 or xy_max > 0.26 or is_bulky_base:
            occluders.append(d)
            occluder_boxes.append((xy_min, xy_max, u_maj))
            continue

        remaining.append((d, top_z, bot_z, height, xy_min, xy_max))

    buttons_raw: list[Detection] = []
    objects_raw: list[Detection] = []

    for d, top_z, bot_z, height, xy_min, xy_max in remaining:
        # Exclude lower/secondary fragments lying strictly inside a tall obstacle/base projection
        if any(
            is_inside_obstacle_projection(d, occ, occ_box=obox, margin_m=0.018)
            for occ, obox in zip(occluders, occluder_boxes)
        ):
            continue

        # Known fixed button region takes precedence and absorbs edge-truncated button fragments
        if button_region is not None and is_inside_button_region(d, button_region):
            buttons_raw.append(d)
            continue

        b_score = button_geometry_score(d, sup_z, oriented_xy=(xy_min, xy_max))
        if b_score >= 2.0:
            buttons_raw.append(d)
            if d.kind == "button":
                continue
            if exclude_button_like and button_region is None and b_score >= 5.5 and xy_min >= 0.052:
                continue

        # Graspable tabletop object: minor axis fits parallel jaws, rests near support surface
        if (
            bot_z <= sup_z + 0.055
            and 0.008 <= height <= 0.18
            and xy_min <= max_grasp_span + 0.025
            and 0.012 <= xy_max <= 0.24
            and xy_min >= 0.006
        ):
            objects_raw.append(d)

    # Deduplicate overlapping single-view detections (partial-occlusion splits)
    objects_raw.sort(key=lambda d: (len(d.views), d.points), reverse=True)
    objects: list[Detection] = []
    for d in objects_raw:
        if any(float(np.linalg.norm(d.xyz[:2] - kept.xyz[:2])) < 0.024 for kept in objects):
            continue
        objects.append(d)

    buttons_raw.sort(key=lambda d: (d.kind == "button", button_geometry_score(d, sup_z), len(d.views), d.points), reverse=True)
    buttons: list[Detection] = []
    for b in buttons_raw:
        if any(float(np.linalg.norm(b.xyz[:2] - kept.xyz[:2])) < 0.038 for kept in buttons):
            continue
        buttons.append(b)

    max_occ_z = max((detection_top_z(o) for o in occluders), default=sup_z)
    return SceneSnapshot(
        support_z=sup_z,
        objects=objects,
        buttons=buttons,
        occluders=occluders,
        max_occluder_z=max_occ_z,
    )


def find_stationary_button(
    observations: Sequence[Observation],
    perc: Perception | None = None,
    *,
    exclude_xy: np.ndarray | None = None,
    support_z: float | None = None,
    button_region: ButtonRegion | None = None,
) -> Detection | None:
    """
    Locate the fixed stop button using both geometry and multi-frame stationarity across
    observations, excluding any demonstrated manipulated target location.
    """
    p = perc or build_scene_perception()
    if not observations:
        return None
    snaps = [analyze_scene(obs, p, support_z=support_z, button_region=button_region) for obs in observations]

    # Pool button candidates from latest frame first, falling back to earlier frames if occluded
    candidates: list[Detection] = list(snaps[-1].buttons)
    if not candidates:
        for s in reversed(snaps[:-1]):
            if s.buttons:
                candidates = list(s.buttons)
                break
    # Broad fallback: if no candidate crossed button_geometry_score >= 2.0 (e.g., very small/truncated button),
    # consider stationary low tabletop objects that match button_region or persisted unchanged across frames
    if not candidates and len(snaps) >= 2:
        for d in snaps[-1].objects:
            if button_geometry_score(d, snaps[-1].support_z) >= 0.0:
                candidates.append(d)
    if not candidates:
        return None

    best_btn: Detection | None = None
    best_score = -1e9
    for b in candidates:
        if exclude_xy is not None and float(np.linalg.norm(b.xyz[:2] - exclude_xy[:2])) < 0.035:
            continue
        # Stationarity persistence across snapshots (checks both buttons and objects lists)
        hits = 0
        for s in snaps:
            all_low = list(s.buttons) + list(s.objects)
            if any(float(np.linalg.norm(b.xyz[:2] - ob.xyz[:2])) < 0.020 for ob in all_low):
                hits += 1
        # Strong bonus for staying strictly stationary across all observations when multiple exist
        if len(snaps) >= 2 and hits < len(snaps) and b.kind != "button":
            # Penalize candidates that disappeared or moved across demo -> exec
            stationarity_bonus = 0.5 * hits
        else:
            stationarity_bonus = 3.0 * hits
        hint_bonus = 4.0 if (button_region is not None and is_inside_button_region(b, button_region, margin_m=0.025)) else 0.0
        g_score = max(0.0, button_geometry_score(b, snaps[-1].support_z))
        score = g_score + stationarity_bonus + hint_bonus + 0.4 * len(b.views) + 1e-4 * b.points
        if score > best_score:
            best_score = score
            best_btn = b
    return best_btn


def button_press_target(obs: Observation, btn_det: Detection, perc: Perception | None = None) -> dict:
    """Compute top-cap center target for pressing a button using top_surface_anchor."""
    p = perc or build_scene_perception()
    try:
        anchor = p.top_surface_anchor(obs, btn_det)
        xyz = np.asarray(anchor["xyz_m"], dtype=float)
        if xyz.shape == (3,) and np.isfinite(xyz).all():
            return {
                "id": "stop_button",
                "xyz": xyz,
                "top_z": float(xyz[2]),
                "bottom_z": detection_bottom_z(btn_det),
                "size": np.asarray(btn_det.size, dtype=float).copy(),
                "detection": btn_det,
            }
    except Exception:
        pass
    top_z = detection_top_z(btn_det)
    return {
        "id": "stop_button",
        "xyz": np.asarray(btn_det.xyz, dtype=float).copy(),
        "top_z": top_z,
        "bottom_z": detection_bottom_z(btn_det),
        "size": np.asarray(btn_det.size, dtype=float).copy(),
        "detection": btn_det,
    }


def match_nearest_detection(
    xy: Sequence[float],
    detections: Sequence[Detection],
    *,
    max_dist_m: float = 0.045,
) -> tuple[Detection | None, float]:
    """Find the closest live Detection in XY within max_dist_m."""
    ref = np.asarray(xy[:2], dtype=float)
    best: Detection | None = None
    best_d = float("inf")
    for d in detections:
        dist = float(np.linalg.norm(d.xyz[:2] - ref))
        if dist < best_d:
            best_d = dist
            best = d
    if best is None or best_d > max_dist_m:
        return None, best_d
    return best, best_d


def match_stationary_conservation(
    distractors_before: Sequence[np.ndarray],
    objects_after: Sequence[Detection],
    *,
    expected_total_objects: int | None = None,
    max_stationary_err_m: float = 0.022,
    min_unmatched_clearance_m: float = 0.032,
) -> tuple[Detection | None, float]:
    """
    Strict full-population physical conservation of unmanipulated entities:
    Requires the full tabletop object population to be visible (n_after == n_dist + 1 and
    matching expected_total_objects when known), every pre-pick distractor to remain stationary
    within max_stationary_err_m under optimal 1-to-1 matching, and the single remaining object
    to be clearly separated from all pre-pick distractors.
    Never fires on partial-FOV subsets or non-stationary distractor rearrangements.
    """
    n_dist = len(distractors_before)
    n_after = len(objects_after)
    if n_after == 0:
        return None, float("inf")
    if expected_total_objects is not None and n_after != expected_total_objects:
        return None, float("inf")
    if n_dist == 0:
        return (objects_after[0], 0.0) if n_after == 1 else (None, float("inf"))
    if n_after != n_dist + 1:
        return None, float("inf")

    cost = np.zeros((n_dist, n_after), dtype=float)
    for i, d_xy in enumerate(distractors_before):
        ref = np.asarray(d_xy[:2], dtype=float)
        for j, det in enumerate(objects_after):
            cost[i, j] = float(np.linalg.norm(det.xyz[:2] - ref))

    row_ind, col_ind = linear_sum_assignment(cost)
    matched_dists = [float(cost[r, c]) for r, c in zip(row_ind, col_ind)]
    max_err = max(matched_dists) if matched_dists else float("inf")
    if max_err > max_stationary_err_m:
        return None, max_err

    matched_cols = set(int(c) for c in col_ind)
    unmatched = [j for j in range(n_after) if j not in matched_cols]
    if len(unmatched) != 1:
        return None, max_err

    u_idx = unmatched[0]
    min_dist_to_any_distractor = float(np.min(cost[:, u_idx]))
    if min_dist_to_any_distractor < min_unmatched_clearance_m:
        return None, max_err
    return objects_after[u_idx], max_err
