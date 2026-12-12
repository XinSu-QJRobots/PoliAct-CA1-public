"""Frame-0 multi-view scene discovery with rotation- and scale-invariant geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from poliact.contracts import Detection, Observation
from poliact.perception import Perception, PerceptionConfig, backproject, project

from .colors import classify_color, estimate_white_balance, measure_cube_rgb, rgb_to_hsv_norm


@dataclass
class ButtonTarget:
    button_id: str
    detection: Detection
    anchor_xyz: np.ndarray  # [x, y, top_z]
    base_xyz: np.ndarray
    size: np.ndarray
    intrinsic_span: tuple[float, float]


@dataclass
class CubeEntity:
    cube_id: str
    detection: Detection
    xyz: np.ndarray
    size: np.ndarray
    rgb: np.ndarray
    color: str
    intrinsic_span: tuple[float, float]


@dataclass
class InitialScene:
    support_z: float
    buttons: list[ButtonTarget]
    cubes: list[CubeEntity]
    robot_base_xy: np.ndarray | None
    wb_gains: np.ndarray
    median_cube_h: float
    median_cube_w: float


def _dedup_detections(dets: list[Detection], min_dist_xy: float) -> list[Detection]:
    """Deduplicate overlapping detections in XY, preferring higher view count and point count."""
    ranked = sorted(dets, key=lambda d: (len(d.views), int(d.points)), reverse=True)
    kept: list[Detection] = []
    for d in ranked:
        if any(float(np.linalg.norm(d.xyz[:2] - e.xyz[:2])) < min_dist_xy for e in kept):
            continue
        kept.append(d)
    return kept


def _oriented_xy_footprint(obs: Observation, det: Detection, sup_z: float) -> tuple[float, float]:
    """Compute rotation-invariant intrinsic (w_short, w_long) XY spans via minimum-area box on measured points."""
    r_search = max(0.045, 0.70 * float(np.hypot(det.size[0], det.size[1])))
    top_z = float(det.xyz[2] + det.size[2] / 2.0)
    pts_l: list[np.ndarray] = []
    for cname in ("wrist", "front"):
        cam = obs.cameras.get(cname)
        if cam is None:
            continue
        uv, depth = project(cam, np.asarray(det.xyz, float).reshape(1, 3))
        u0, v0, z0 = float(uv[0, 0]), float(uv[0, 1]), float(depth[0])
        H, W = cam.depth_m.shape
        if z0 <= 0.04 or not (0 <= u0 < W and 0 <= v0 < H):
            continue
        rad_px = 28
        x0, x1 = max(0, int(u0) - rad_px), min(W, int(u0) + rad_px + 1)
        y0, y1 = max(0, int(v0) - rad_px), min(H, int(v0) + rad_px + 1)
        mask = np.zeros((H, W), dtype=bool)
        mask[y0:y1, x0:x1] = True
        p, _ = backproject(cam, mask=mask, stride=1)
        if len(p) == 0:
            continue
        dxy = np.linalg.norm(p[:, :2] - det.xyz[:2], axis=1)
        m = (dxy <= r_search) & (p[:, 2] >= sup_z + 0.005) & (p[:, 2] <= top_z + 0.015)
        if m.any():
            pts_l.append(p[m, :2])
    if not pts_l:
        a, b = float(det.size[0]), float(det.size[1])
        return (min(a, b), max(a, b))
    xy = np.vstack(pts_l)
    if len(xy) < 12:
        a, b = float(det.size[0]), float(det.size[1])
        return (min(a, b), max(a, b))
    c_xy = xy - np.mean(xy, axis=0)
    best_area = float("inf")
    best_pair = (min(float(det.size[0]), float(det.size[1])), max(float(det.size[0]), float(det.size[1])))
    for deg in np.linspace(0.0, 90.0, 37, endpoint=False):
        rad = float(np.radians(deg))
        cs, sn = float(np.cos(rad)), float(np.sin(rad))
        u = c_xy[:, 0] * cs + c_xy[:, 1] * sn
        v = -c_xy[:, 0] * sn + c_xy[:, 1] * cs
        su = float(np.ptp(np.quantile(u, [0.02, 0.98])))
        sv = float(np.ptp(np.quantile(v, [0.02, 0.98])))
        area = su * sv
        if area < best_area and min(su, sv) > 0.005:
            best_area = area
            best_pair = (min(su, sv), max(su, sv))
    return best_pair


def _find_robot_base(
    all_dets: list[Detection],
    workspace_dets: list[Detection],
    obs: Observation,
    sup_z: float,
) -> np.ndarray | None:
    """Locate robot base strictly outside the workspace object cluster (never hijacking tabletop items)."""
    if not all_dets:
        return None
    tcp = np.asarray(obs.tcp[:3], float)
    ws_center = (
        np.median(np.array([d.xyz[:2] for d in workspace_dets], float), axis=0)
        if workspace_dets
        else tcp[:2]
    )
    cands: list[tuple[float, Detection]] = []
    for d in all_dets:
        if float(np.linalg.norm(d.xyz - tcp)) < 0.14:
            continue
        top_h = float(d.xyz[2] + d.size[2] / 2.0) - sup_z
        w_max = max(float(d.size[0]), float(d.size[1]))
        dist_ws = float(np.linalg.norm(d.xyz[:2] - ws_center))
        dist_tcp = float(np.linalg.norm(d.xyz[:2] - tcp[:2]))
        # Robot pedestal sits far away (>0.32m from TCP & >0.35m from workspace center), large footprint, low-to-medium height
        if dist_ws > 0.35 and dist_tcp > 0.32 and w_max > 0.095 and 0.02 < top_h < 0.20:
            cands.append((dist_ws * w_max * float(d.points), d))
    if not cands:
        return None
    best = max(cands, key=lambda item: item[0])[1]
    return np.asarray(best.xyz[:2], float).copy()


def discover_initial_scene(
    obs: Observation,
    perc: Perception,
    *,
    expected_buttons: int = 2,
) -> InitialScene:
    """Discover support plane, fixed buttons, and initially revealed cubes using rotation/scale-invariant cues."""
    sup = perc.estimate_support(obs)
    sup_z = float(sup["center"][2]) if sup is not None else 0.0
    wb_gains = estimate_white_balance(obs, sup_z)

    perc_geo = Perception(PerceptionConfig(geometry_components=True))
    perc_geo.estimate_support(obs)
    all_dets = list(perc_geo.detect(obs))
    for cname in ("wrist", "front"):
        if cname not in obs.cameras:
            continue
        pv = Perception(PerceptionConfig(geometry_components=True, views=(cname,)))
        pv.estimate_support(obs)
        for d in pv.detect(obs):
            if not any(float(np.linalg.norm(d.xyz[:2] - e.xyz[:2])) < 0.028 for e in all_dets):
                all_dets.append(d)

    tcp = np.asarray(obs.tcp[:3], float)
    # Initial tabletop candidates (exclude TCP/hand neighborhood and very tall baffles >0.13m above support)
    raw_table: list[Detection] = []
    for d in all_dets:
        if float(np.linalg.norm(d.xyz - tcp)) < 0.13:
            continue
        top_h = float(d.xyz[2] + d.size[2] / 2.0) - sup_z
        if top_h < 0.008 or top_h > 0.13:
            continue
        raw_table.append(d)

    # Identify robot base far outside the tabletop object cluster (if visible)
    non_huge = [d for d in raw_table if max(float(d.size[0]), float(d.size[1])) < 0.11]
    robot_base_xy = _find_robot_base(all_dets, non_huge, obs, sup_z)

    # Filter out robot base from tabletop candidates
    table_dets: list[Detection] = []
    for d in raw_table:
        if robot_base_xy is not None and float(np.linalg.norm(d.xyz[:2] - robot_base_xy)) < 0.15:
            continue
        if max(float(d.size[0]), float(d.size[1])) > 0.18:
            continue  # huge background/wall artifact
        table_dets.append(d)

    dedup_table = _dedup_detections(table_dets, min_dist_xy=0.032)

    # Measure rotation-invariant intrinsic footprint, stepped-cap geometry, and color for every tabletop item
    records: list[dict] = []
    for d in dedup_table:
        w_short, w_long = _oriented_xy_footprint(obs, d, sup_z)
        area = w_short * w_long
        top_h = float(d.xyz[2] + d.size[2] / 2.0) - sup_z
        rgb = measure_cube_rgb(obs, d, sup_z, wb_gains=wb_gains)
        _, sat, _ = rgb_to_hsv_norm(rgb)

        # Check whether detection has a stepped flat top cap smaller than its base (signature of physical buttons!)
        anc_xyz = np.array([float(d.xyz[0]), float(d.xyz[1]), float(d.xyz[2] + d.size[2] / 2.0)], float)
        has_stepped_cap = False
        cap_ratio = 1.0
        plane_rms = 0.01
        try:
            anc = perc.top_surface_anchor(obs, d, band_m=0.003, min_span_m=0.010)
            anc_xyz = np.asarray(anc["xyz_m"], float)
            c_span = anc.get("span_xy_m", [w_long, w_short])
            cap_w = max(float(c_span[0]), float(c_span[1]))
            cap_ratio = cap_w / max(w_long, 1e-4)
            plane_rms = float(anc.get("plane_rms_m", 0.01))
            if cap_ratio < 0.72 and plane_rms < 0.003:
                has_stepped_cap = True
        except Exception:
            pass

        records.append(
            {
                "det": d,
                "w_short": w_short,
                "w_long": w_long,
                "area": area,
                "top_h": top_h,
                "rgb": rgb,
                "sat": sat,
                "anc_xyz": anc_xyz,
                "has_stepped_cap": has_stepped_cap,
                "cap_ratio": cap_ratio,
                "plane_rms": plane_rms,
            }
        )

    # Separate fixed buttons from cubes using RELATIVE scale + stepped-cap/flat-profile structure
    # (rotation- and scale-equivariant: works under 45-deg rotated cubes, 0.75x-1.3x scales, rectangular buttons/blocks!)
    buttons: list[ButtonTarget] = []
    button_indices: set[int] = set()

    if expected_buttons > 0 and records:
        areas = np.array([r["area"] for r in records], float)
        # Most objects on the table are cubes (or at least >= half); lower-quantile area represents cube scale
        cube_ref_area = float(np.percentile(areas, 35)) if len(records) >= 3 else float(np.min(areas))
        cube_ref_w = float(np.sqrt(max(cube_ref_area, 1e-6)))

        scored_btn: list[tuple[float, int]] = []
        for idx, r in enumerate(records):
            # Exclude very flat slivers (< 10mm tall) and ultra-thin strips
            if r["top_h"] < 0.010 or r["w_short"] < 0.012:
                continue
            area_ratio = r["area"] / max(cube_ref_area, 1e-6)
            flatness = r["w_long"] / max(r["top_h"], 1e-4)  # buttons are wider than tall (~2.0-3.5) vs cubes (~1.0)
            score = 0.0
            if r["has_stepped_cap"]:
                score += 4.0
            if area_ratio >= 1.75:
                score += min(4.0, 1.8 * (area_ratio - 1.0))
            elif area_ratio >= 1.35:
                score += 1.0 * (area_ratio - 1.0)
            if flatness >= 1.55:
                score += min(2.5, (flatness - 1.2) * 1.2)
            # Mild preference for low-saturation mechanical button housing when area/flatness also matches
            if r["sat"] < 0.20 and (area_ratio >= 1.4 or flatness >= 1.5 or r["has_stepped_cap"]):
                score += 0.8
            # Require at least some physical button evidence (stepped cap OR significantly wider/flatter than cubes)
            if score >= 2.2:
                scored_btn.append((score, idx))

        scored_btn.sort(key=lambda item: item[0], reverse=True)
        chosen_btn_recs: list[tuple[int, dict]] = []
        for _, idx in scored_btn:
            if len(chosen_btn_recs) >= expected_buttons:
                break
            r = records[idx]
            # Deduplicate split button base/cap within 0.85 * button width
            if any(
                float(np.linalg.norm(r["det"].xyz[:2] - prev["det"].xyz[:2])) < max(0.050, 0.85 * max(r["w_long"], prev["w_long"]))
                for _, prev in chosen_btn_recs
            ):
                continue
            chosen_btn_recs.append((idx, r))
            button_indices.add(idx)

        for bi, (_, r) in enumerate(chosen_btn_recs):
            buttons.append(
                ButtonTarget(
                    button_id=f"button_{bi}",
                    detection=r["det"],
                    anchor_xyz=r["anc_xyz"].copy(),
                    base_xyz=np.asarray(r["det"].xyz, float).copy(),
                    size=np.asarray(r["det"].size, float).copy(),
                    intrinsic_span=(r["w_short"], r["w_long"]),
                )
            )

    # Remaining compact tabletop objects clear of button footprints are cubes/target objects
    cube_recs: list[dict] = []
    for idx, r in enumerate(records):
        if idx in button_indices:
            continue
        # Exclude fragments overlapping a chosen button footprint
        if any(
            float(np.linalg.norm(r["det"].xyz[:2] - btn.base_xyz[:2])) < max(0.045, 0.72 * btn.intrinsic_span[1])
            for btn in buttons
        ):
            continue
        # Exclude flat surface noise slivers (< 12mm tall) or extreme non-block lines (> 4.0 aspect ratio)
        if r["top_h"] < 0.012 or r["w_short"] < 0.010:
            continue
        if r["w_long"] / max(r["w_short"], 1e-4) > 4.0:
            continue
        cube_recs.append(r)

    # Reject extreme height outliers (e.g. stray baffle base scraps) using relative median cube height
    if len(cube_recs) >= 3:
        heights = np.array([r["top_h"] for r in cube_recs], float)
        med_h = float(np.median(heights))
        cube_recs = [
            r for r, h in zip(cube_recs, heights)
            if abs(h - med_h) <= max(0.016, 0.55 * med_h)
        ]

    cubes: list[CubeEntity] = []
    for i, r in enumerate(cube_recs):
        cname = classify_color(r["rgb"])
        cubes.append(
            CubeEntity(
                cube_id=f"cube_{i}_{cname}",
                detection=r["det"],
                xyz=np.asarray(r["det"].xyz, float).copy(),
                size=np.asarray(r["det"].size, float).copy(),
                rgb=r["rgb"],
                color=cname,
                intrinsic_span=(r["w_short"], r["w_long"]),
            )
        )

    if cubes:
        med_h = float(np.median([float(c.xyz[2] + c.size[2] / 2.0) - sup_z for c in cubes]))
        med_w = float(np.median([0.5 * (c.intrinsic_span[0] + c.intrinsic_span[1]) for c in cubes]))
    else:
        med_h = 0.035
        med_w = 0.035

    return InitialScene(
        support_z=sup_z,
        buttons=buttons,
        cubes=cubes,
        robot_base_xy=robot_base_xy,
        wb_gains=wb_gains,
        median_cube_h=med_h,
        median_cube_w=med_w,
    )
