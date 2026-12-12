"""Demonstration analysis and invariant execution-scene matching for InsertPeg."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from poliact.contracts import NeedObservation, Observation
from poliact.perception.geometry import unit

from .perception import BoxEstimate, PegEstimate, segment_tabletop_scene


@dataclass
class DemoSpec:
    table_z: float
    box: BoxEstimate
    pegs: list[PegEstimate]
    grasped_peg: PegEstimate
    grasp_tcp: np.ndarray
    end_tcp: np.ndarray
    lab_grasp_end: np.ndarray  # shape (3,) scaled CIE-Lab (0.5*L, a, b) of grasped half
    lab_insert_end: np.ndarray  # shape (3,) scaled CIE-Lab (0.5*L, a, b) of protruding insertion half
    grasp_offset_ratio: float  # distance from peg center toward grasped end / peg length
    protrude_len_m: float  # protruding distance from grasp TCP to distal insertion tip
    finger_width_m: float  # 2 * closed finger gap
    insert_axis_xy: np.ndarray  # unit 2D horizontal inward insertion direction
    box_hole_axis_idx: int  # 0 (long axis) or 1 (short axis) of box
    box_is_rectangular: bool
    box_entry_face_lab: np.ndarray  # shape (3,) Lab of approached box face
    box_opposite_face_lab: np.ndarray  # shape (3,) Lab of opposite box face
    box_face_asymmetric: bool  # True if opposite faces have distinct Lab appearance
    tip_penetration_m: float  # how far peg tip enters past outer box face


@dataclass
class ExecutionPlan:
    table_z: float
    box: BoxEstimate
    target_peg: PegEstimate
    protrude_dir_xy: np.ndarray  # unit 2D vector pointing from grasped end -> insertion end
    chroma_confidence: float
    approx_inward_xy: np.ndarray  # top-ranked approximate inward normal of target box face
    box_half_depth: float
    box_half_width: float
    candidate_faces: list[tuple[np.ndarray, float, float]]  # ranked list of all 4 (inward_xy, half_depth, half_width)


def _find_grasp_frame_index(demo_frames: Sequence[Observation]) -> tuple[int, float]:
    fingers = np.array([float(f.fingers_m.mean()) for f in demo_frames], dtype=float)
    tcps = np.array([f.tcp for f in demo_frames], dtype=float)
    f_open = float(np.quantile(fingers[: max(5, len(fingers) // 6)], 0.9))
    thresh = min(0.032, 0.85 * f_open) if f_open > 0.015 else 0.025
    closed = fingers < thresh
    transitions = np.where(np.diff(closed.astype(int)) == 1)[0]
    if len(transitions) > 0:
        return int(transitions[0]), thresh
    horizon = max(2, int(0.6 * len(demo_frames)))
    return int(np.argmin(tcps[:horizon, 2])), thresh


def _extract_insert_axis_xy(
    demo_frames: Sequence[Observation],
    grasp_idx: int,
    close_thresh: float,
    box: BoxEstimate,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the final inserted pose and inward insertion axis, guarded against post-release retraction."""
    tcps = np.array([f.tcp for f in demo_frames], dtype=float)
    fingers = np.array([float(f.fingers_m.mean()) for f in demo_frames], dtype=float)

    # Start search after grasp + lift; ignore any trailing open-finger retraction frames
    start_i = min(len(tcps) - 1, grasp_idx + max(10, (len(tcps) - grasp_idx) // 5))
    closed_after = [i for i in range(start_i, len(tcps)) if fingers[i] < close_thresh + 0.004]
    if closed_after:
        # Check if gripper released and retracted; pick last frame while holding peg closest to box
        last_closed = closed_after[-1]
        # Among the last closed frames near box height, pick the deepest point closest to box center
        cand = [i for i in closed_after if i >= max(start_i, last_closed - 40) and tcps[i, 2] < box.z_top + 0.04]
        if cand:
            # Prefer deepest frame closest to box center (guards against pull-back while still closed)
            end_idx = min(cand, key=lambda i: float(np.linalg.norm(tcps[i, :2] - box.center_xy)))
            # If the final closed frame is within 6mm of the closest point, use it (standard steady hold)
            d_min = float(np.linalg.norm(tcps[end_idx, :2] - box.center_xy))
            if float(np.linalg.norm(tcps[last_closed, :2] - box.center_xy)) <= d_min + 0.006:
                end_idx = last_closed
        else:
            end_idx = last_closed
    else:
        end_idx = len(tcps) - 1

    end_tcp = tcps[end_idx].copy()
    before = None
    for i in range(end_idx - 1, grasp_idx, -1):
        delta = end_tcp[:3] - tcps[i, :3]
        horiz = float(np.linalg.norm(delta[:2]))
        if horiz > 0.025 and abs(float(delta[2])) < 0.018:
            before = tcps[i]
            break
    if before is None:
        for i in range(end_idx - 1, -1, -1):
            if float(np.linalg.norm(end_tcp[:2] - tcps[i, :2])) > 0.020:
                before = tcps[i]
                break
    if before is None:
        raise NeedObservation("Demonstration lacks a measurable final horizontal insertion approach")
    axis_xy = unit(end_tcp[:2] - before[:2])
    return end_tcp, axis_xy


def _aggregate_peg_lab(
    demo_frames: Sequence[Observation],
    table_z: float,
    base_pegs: list[PegEstimate],
    grasp_idx: int,
) -> list[PegEstimate]:
    """Aggregate 3D Lab descriptors across early unobstructed demo frames (relative to table_z)."""
    if not base_pegs:
        return base_pegs
    # Strictly relative elevation above support plane (invariant to vertical table shifts)
    early_idxs = [
        i for i in range(0, max(1, grasp_idx - 10))
        if (float(demo_frames[i].tcp[2]) - table_z) > 0.24
    ]
    if not early_idxs:
        return base_pegs
    if len(early_idxs) > 6:
        sample_idxs = [early_idxs[int(k)] for k in np.linspace(0, len(early_idxs) - 1, 6)]
    else:
        sample_idxs = early_idxs

    pos_samples: list[list[tuple[float, np.ndarray]]] = [[(p.q_pos, p.lab_pos)] for p in base_pegs]
    neg_samples: list[list[tuple[float, np.ndarray]]] = [[(p.q_neg, p.lab_neg)] for p in base_pegs]

    for fidx in sample_idxs[1:]:
        try:
            _, _, pegs_t = segment_tabletop_scene(demo_frames[fidx], table_z=table_z)
        except Exception:
            continue
        for i, bp in enumerate(base_pegs):
            best = min(pegs_t, key=lambda q: float(np.linalg.norm(q.center[:2] - bp.center[:2])), default=None)
            if best is None or float(np.linalg.norm(best.center[:2] - bp.center[:2])) > 0.025:
                continue
            aligned = float(best.major_xy @ bp.major_xy) >= 0.0
            lp, qp = (best.lab_pos, best.q_pos) if aligned else (best.lab_neg, best.q_neg)
            ln, qn = (best.lab_neg, best.q_neg) if aligned else (best.lab_pos, best.q_pos)
            pos_samples[i].append((qp, lp))
            neg_samples[i].append((qn, ln))

    refined: list[PegEstimate] = []
    for i, bp in enumerate(base_pegs):
        def _combine(samples: list[tuple[float, np.ndarray]]) -> tuple[np.ndarray, float]:
            max_q = max(q for q, _ in samples)
            good = [lab for q, lab in samples if q >= max(0.25, 0.7 * max_q)]
            if not good:
                good = [lab for _, lab in samples]
            return np.median(np.asarray(good, dtype=float), axis=0), float(max_q)

        lp, qp = _combine(pos_samples[i])
        ln, qn = _combine(neg_samples[i])
        refined.append(
            PegEstimate(
                center=bp.center,
                z_top=bp.z_top,
                height=bp.height,
                length=bp.length,
                width=bp.width,
                major_xy=bp.major_xy,
                lab_pos=lp,
                lab_neg=ln,
                chroma_quality=min(qp, qn),
                points=bp.points,
                q_pos=qp,
                q_neg=qn,
            )
        )
    return refined


def _lab_weights(d_lab: np.ndarray) -> np.ndarray:
    """Use chroma-emphasized weights on chromatic pegs (spotlight immunity) and full 3D Lab on achromatic pegs."""
    chroma_mag = float(np.linalg.norm(d_lab[1:]))
    if chroma_mag > 16.0:
        return np.array([0.25, 1.0, 1.0], dtype=float)
    return np.array([1.0, 1.0, 1.0], dtype=float)


def analyze_demo(demo_frames: Sequence[Observation]) -> DemoSpec:
    """Extract invariant task parameters from demonstration frames (with multi-frame fallback)."""
    if len(demo_frames) < 5:
        raise NeedObservation("Demonstration too short for analysis")

    grasp_idx, close_thresh = _find_grasp_frame_index(demo_frames)

    # Multi-frame fallback for initial scene segmentation (handles transient frame-0 occlusion/holes)
    tz = None
    box = None
    pegs: list[PegEstimate] = []
    scan_limit = min(len(demo_frames), max(1, min(20, grasp_idx)))
    for idx in range(0, scan_limit, max(1, scan_limit // 8)):
        try:
            tz_i, box_i, pegs_i = segment_tabletop_scene(demo_frames[idx])
            if pegs_i:
                tz, box, pegs = tz_i, box_i, pegs_i
                break
        except NeedObservation:
            continue
    if tz is None or box is None or not pegs:
        raise NeedObservation("Unable to segment box and pegs in early demonstration frames")

    pegs = _aggregate_peg_lab(demo_frames, tz, pegs, grasp_idx)

    grasp_tcp = demo_frames[grasp_idx].tcp.copy()
    settled_idx = min(len(demo_frames) - 1, grasp_idx + 12)
    finger_width = float(2.0 * demo_frames[settled_idx].fingers_m.mean())

    end_tcp, insert_axis_xy = _extract_insert_axis_xy(demo_frames, grasp_idx, close_thresh, box)

    # Identify which peg was grasped via distance to peg segment + post-lift disappearance cross-check
    lift_idx = min(len(demo_frames) - 1, grasp_idx + max(25, (len(demo_frames) - grasp_idx) // 4))
    lifted_pegs: list[PegEstimate] = []
    try:
        _, _, lifted_pegs = segment_tabletop_scene(demo_frames[lift_idx], table_z=tz)
    except Exception:
        lifted_pegs = []

    def _peg_grasp_score(p: PegEstimate) -> float:
        rel = grasp_tcp[:2] - p.center[:2]
        proj = float(rel @ p.major_xy)
        perp = float(np.linalg.norm(rel - proj * p.major_xy))
        excess = max(0.0, abs(proj) - 0.55 * p.length)
        geom_dist = float(np.hypot(perp, excess))
        still_present = any(float(np.linalg.norm(q.center[:2] - p.center[:2])) < 0.030 for q in lifted_pegs)
        bonus = 0.0 if (not lifted_pegs or not still_present) else 0.025
        return geom_dist + bonus

    grasped_peg = min(pegs, key=_peg_grasp_score)

    # Rotation-invariant kinematic back-projection + geometric grasp offset cross-check for end identification
    R_grasp = Rotation.from_euler("xyz", grasp_tcp[3:]).as_matrix()
    R_end = Rotation.from_euler("xyz", end_tcp[3:]).as_matrix()
    ax_3d = np.array([insert_axis_xy[0], insert_axis_xy[1], 0.0], dtype=float)
    protrude_kin_xy = (R_grasp @ (R_end.T @ ax_3d))[:2]
    kin_dot = float(protrude_kin_xy @ grasped_peg.major_xy)
    grasp_proj = float((grasp_tcp[:2] - grasped_peg.center[:2]) @ grasped_peg.major_xy)

    if abs(kin_dot) > 0.35:
        protrude_sign = 1.0 if kin_dot > 0.0 else -1.0
    else:
        protrude_sign = -1.0 if grasp_proj > 0.0 else 1.0

    if protrude_sign > 0.0:
        lab_insert = grasped_peg.lab_pos.copy()
        lab_grasp = grasped_peg.lab_neg.copy()
        grasp_toward_end = -grasp_proj
    else:
        lab_insert = grasped_peg.lab_neg.copy()
        lab_grasp = grasped_peg.lab_pos.copy()
        grasp_toward_end = grasp_proj

    grasp_offset_ratio = float(np.clip(grasp_toward_end / max(grasped_peg.length, 0.025), 0.14, 0.36))
    protrude_len_m = float(0.5 * grasped_peg.length + max(0.0, grasp_toward_end))

    # Determine box hole axis & approached face appearance (for 90-180 deg rotation invariance on asymmetric boxes)
    outward_demo = -insert_axis_xy
    face_outwards = [box.axes_xy[0], -box.axes_xy[0], box.axes_xy[1], -box.axes_xy[1]]
    entry_idx = int(np.argmax([float(outward_demo @ fn) for fn in face_outwards]))
    opp_idx = entry_idx ^ 1  # 0<->1, 2<->3
    hole_axis_idx = 0 if entry_idx in (0, 1) else 1
    box_is_rect = bool(abs(float(box.half_extents[0] - box.half_extents[1])) > 0.006)
    box_half_depth = float(box.half_extents[hole_axis_idx])

    entry_lab = box.face_labs[entry_idx].copy()
    opp_lab = box.face_labs[opp_idx].copy()
    box_asym = bool(
        box.face_lab_valid[entry_idx]
        and box.face_lab_valid[opp_idx]
        and float(np.linalg.norm(entry_lab - opp_lab)) > 12.0
    )

    face_xy_demo = box.center_xy - box_half_depth * insert_axis_xy
    tcp_to_face_demo = float((face_xy_demo - end_tcp[:2]) @ insert_axis_xy)
    tip_penetration = float(np.clip(protrude_len_m - tcp_to_face_demo, 0.015, 0.12))

    return DemoSpec(
        table_z=tz,
        box=box,
        pegs=pegs,
        grasped_peg=grasped_peg,
        grasp_tcp=grasp_tcp,
        end_tcp=end_tcp,
        lab_grasp_end=lab_grasp,
        lab_insert_end=lab_insert,
        grasp_offset_ratio=grasp_offset_ratio,
        protrude_len_m=protrude_len_m,
        finger_width_m=finger_width,
        insert_axis_xy=insert_axis_xy,
        box_hole_axis_idx=hole_axis_idx,
        box_is_rectangular=box_is_rect,
        box_entry_face_lab=entry_lab,
        box_opposite_face_lab=opp_lab,
        box_face_asymmetric=box_asym,
        tip_penetration_m=tip_penetration,
    )


def choose_protrude_direction(peg: PegEstimate, demo: DemoSpec) -> tuple[np.ndarray, float]:
    """Match execution peg ends to demo's (grasp_end, insert_end) via full 3D Lab contrast,
    gracefully falling back to single-clean-half matching when a spotlight clips the opposite half!
    """
    d_demo = demo.lab_insert_end - demo.lab_grasp_end
    w = _lab_weights(d_demo)

    # Single-clean-half spotlight mode: if one half is heavily clipped by a spotlight while the other half
    # is unclipped, match strictly using the unclipped half (immune to spotlight hue shift on the clipped half!)
    if peg.q_pos < 0.45 and peg.q_neg >= 0.60:
        d_neg_grasp = float(np.linalg.norm(w * (peg.lab_neg - demo.lab_grasp_end)))
        d_neg_insert = float(np.linalg.norm(w * (peg.lab_neg - demo.lab_insert_end)))
        # If -major is grasp end, protrude along +major (+1); if -major is insert end, protrude along -major (-1)
        sign = 1.0 if d_neg_grasp <= d_neg_insert else -1.0
        conf = float(min(1.0, abs(d_neg_insert - d_neg_grasp) / 24.0) * peg.q_neg)
        return unit(sign * peg.major_xy), conf
    if peg.q_neg < 0.45 and peg.q_pos >= 0.60:
        d_pos_grasp = float(np.linalg.norm(w * (peg.lab_pos - demo.lab_grasp_end)))
        d_pos_insert = float(np.linalg.norm(w * (peg.lab_pos - demo.lab_insert_end)))
        sign = -1.0 if d_pos_grasp <= d_pos_insert else 1.0
        conf = float(min(1.0, abs(d_pos_insert - d_pos_grasp) / 24.0) * peg.q_pos)
        return unit(sign * peg.major_xy), conf

    d_exec = peg.lab_pos - peg.lab_neg
    wd_demo = w * d_demo
    wd_exec = w * d_exec
    norm_demo = float(np.linalg.norm(wd_demo))
    norm_exec = float(np.linalg.norm(wd_exec))
    dot_diff = float(wd_exec @ wd_demo)

    cost_pos_insert = float(
        np.linalg.norm(w * (peg.lab_pos - demo.lab_insert_end))
        + np.linalg.norm(w * (peg.lab_neg - demo.lab_grasp_end))
    )
    cost_neg_insert = float(
        np.linalg.norm(w * (peg.lab_neg - demo.lab_insert_end))
        + np.linalg.norm(w * (peg.lab_pos - demo.lab_grasp_end))
    )
    margin_direct = cost_neg_insert - cost_pos_insert

    if norm_demo > 6.0 and norm_exec > 6.0:
        sign = 1.0 if dot_diff >= 0.0 else -1.0
        cos_sim = abs(dot_diff) / (norm_demo * norm_exec + 1e-8)
        confidence = float(cos_sim * min(1.0, norm_exec / 18.0) * max(0.15, peg.chroma_quality))
    else:
        sign = 1.0 if margin_direct >= 0.0 else -1.0
        confidence = float(min(1.0, abs(margin_direct) / 24.0) * max(0.15, peg.chroma_quality))

    return unit(sign * peg.major_xy), confidence


def _peg_appearance_cost(peg: PegEstimate, demo: DemoSpec) -> float:
    """Orientation-invariant 3D Lab appearance cost, robust to single-half or full-peg spotlight clipping."""
    d_demo = demo.lab_insert_end - demo.lab_grasp_end
    w = _lab_weights(d_demo)

    # If both halves are heavily spotlight-clipped, appearance is unobservable -> zero false penalty
    if max(peg.q_pos, peg.q_neg) < 0.40:
        return 0.0

    # If only ONE half is spotlight-clipped, score appearance strictly from the clean unclipped half!
    if peg.q_pos < 0.45 and peg.q_neg >= 0.55:
        d_clean = min(
            float(np.linalg.norm(w * (peg.lab_neg - demo.lab_grasp_end))),
            float(np.linalg.norm(w * (peg.lab_neg - demo.lab_insert_end))),
        )
        return float(peg.q_neg * (d_clean / 18.0) ** 2)
    if peg.q_neg < 0.45 and peg.q_pos >= 0.55:
        d_clean = min(
            float(np.linalg.norm(w * (peg.lab_pos - demo.lab_grasp_end))),
            float(np.linalg.norm(w * (peg.lab_pos - demo.lab_insert_end))),
        )
        return float(peg.q_pos * (d_clean / 18.0) ** 2)

    c1 = float(
        np.linalg.norm(w * (peg.lab_pos - demo.lab_insert_end))
        + np.linalg.norm(w * (peg.lab_neg - demo.lab_grasp_end))
    )
    c2 = float(
        np.linalg.norm(w * (peg.lab_neg - demo.lab_insert_end))
        + np.linalg.norm(w * (peg.lab_pos - demo.lab_grasp_end))
    )
    d_exec = peg.lab_pos - peg.lab_neg
    dc = min(
        float(np.linalg.norm(w * (d_exec - d_demo))),
        float(np.linalg.norm(w * (-d_exec - d_demo))),
    )
    eff_q = float(np.clip(peg.chroma_quality, 0.15, 1.0))
    d_app = 0.5 * min(c1, c2) + 0.5 * dc
    return float(eff_q * (d_app / 24.0) ** 2)


def _peg_geometry_cost(peg: PegEstimate, demo: DemoSpec) -> float:
    """3D geometric dimension mismatch cost (length, cross-section width/height, finger grip width)."""
    dL = (peg.length - demo.grasped_peg.length) / max(0.012, 0.12 * demo.grasped_peg.length)
    dW = (peg.width - demo.grasped_peg.width) / max(0.004, 0.18 * demo.grasped_peg.width)
    dH = (peg.height - demo.grasped_peg.height) / max(0.004, 0.18 * demo.grasped_peg.height)
    cost = dL * dL + dW * dW + dH * dH
    if demo.finger_width_m > 0.004:
        # Cross-check peg cross-section width against exact demo closed-finger span
        dF = (peg.width - demo.finger_width_m) / max(0.006, 0.25 * demo.finger_width_m)
        cost += 0.25 * dF * dF
    return float(cost)


def _rank_box_faces(exec_box: BoxEstimate, demo: DemoSpec) -> list[tuple[np.ndarray, float, float]]:
    """Rank all 4 side faces of exec_box best-first using box-local geometry, face appearance, and orientation."""
    # Face k has outward normal face_out[k], inward normal -face_out[k], axis_idx in {0, 1}
    face_specs = [
        (0, -exec_box.axes_xy[0], float(exec_box.half_extents[0]), float(exec_box.half_extents[1])),  # +e0 outer -> -e0 inward
        (1, +exec_box.axes_xy[0], float(exec_box.half_extents[0]), float(exec_box.half_extents[1])),  # -e0 outer -> +e0 inward
        (2, -exec_box.axes_xy[1], float(exec_box.half_extents[1]), float(exec_box.half_extents[0])),  # +e1 outer -> -e1 inward
        (3, +exec_box.axes_xy[1], float(exec_box.half_extents[1]), float(exec_box.half_extents[0])),  # -e1 outer -> +e1 inward
    ]
    exec_is_rect = abs(float(exec_box.half_extents[0] - exec_box.half_extents[1])) > 0.005

    scored = []
    for k, inward_xy, hd, hw in face_specs:
        ax_idx = 0 if k in (0, 1) else 1
        opp_k = k ^ 1
        score = 0.0

        # 1. Soft aspect-ratio axis match (ranks matching hole-axis pair ahead of solid walls, never hard-locks!)
        if demo.box_is_rectangular and exec_is_rect:
            score += 2.0 if ax_idx == demo.box_hole_axis_idx else -2.0

        # 2. Box-local face appearance match (resolves 90-180 deg rotations whenever box faces differ visually)
        if demo.box_face_asymmetric and exec_box.face_lab_valid[k] and exec_box.face_lab_valid[opp_k]:
            d_match = float(np.linalg.norm(exec_box.face_labs[k] - demo.box_entry_face_lab))
            d_swap = float(np.linalg.norm(exec_box.face_labs[opp_k] - demo.box_entry_face_lab))
            score += float(np.clip((d_swap - d_match) / 10.0, -3.0, 3.0))

        # 3. Continuous world-frame orientation alignment
        score += float(unit(inward_xy) @ demo.insert_axis_xy)
        scored.append((score, (unit(inward_xy), hd, hw)))

    scored.sort(key=lambda item: -item[0])
    return [item[1] for item in scored]


def match_execution_scene(obs: Observation, demo: DemoSpec) -> ExecutionPlan:
    """Match execution scene box faces, target peg, and grasp/insert ends invariantly to DemoSpec."""
    tz, exec_box, exec_pegs = segment_tabletop_scene(obs)
    if not exec_pegs:
        raise NeedObservation("No pegs detected in execution scene")

    # Step 1: Match target peg combining BOTH 3D geometry AND 3D Lab appearance (resistant to swaps/rearrangements!)
    geom_costs = [_peg_geometry_cost(p, demo) for p in exec_pegs]
    app_costs = [_peg_appearance_cost(p, demo) for p in exec_pegs]
    total_costs = [g + a for g, a in zip(geom_costs, app_costs)]
    min_total = min(total_costs)
    min_app = min(app_costs)

    # Check whether the exact demonstrated peg stayed at its demo slot WITH verified geometry & appearance
    best_idx = int(np.argmin(total_costs))
    # Only use spatial continuity as a tie-breaker among equally matching (geometry + appearance) candidates!
    # This defeats in-place swaps of differently colored/sized pegs while breaking ties among identical pegs!
    near_best = [i for i, tc in enumerate(total_costs) if tc <= min_total + 1.2 and app_costs[i] <= min_app + 0.8]
    if len(near_best) > 1:
        # Check labeled spatial consistency across scene pegs
        slot_dists = [float(np.linalg.norm(exec_pegs[i].center[:2] - demo.grasped_peg.center[:2])) for i in near_best]
        closest_rel = int(np.argmin(slot_dists))
        if slot_dists[closest_rel] < 0.032:
            best_idx = near_best[closest_rel]
        else:
            # Global translation shift: check relative offset from box center (E(2) translation-equivariant!)
            demo_rel_box = demo.grasped_peg.center[:2] - demo.box.center_xy
            box_rel_dists = [
                float(np.linalg.norm((exec_pegs[i].center[:2] - exec_box.center_xy) - demo_rel_box))
                for i in near_best
            ]
            closest_b = int(np.argmin(box_rel_dists))
            if box_rel_dists[closest_b] < 0.035:
                best_idx = near_best[closest_b]

    target_peg = exec_pegs[best_idx]

    # Step 2: Match peg end orientation (3D Lab chromatic + achromatic)
    protrude_dir, chroma_conf = choose_protrude_direction(target_peg, demo)

    # Step 3: Rank all 4 box faces (allows automatic multi-face fallback if top face is a solid wall!)
    candidate_faces = _rank_box_faces(exec_box, demo)
    approx_inward, half_depth, half_width = candidate_faces[0]

    return ExecutionPlan(
        table_z=tz,
        box=exec_box,
        target_peg=target_peg,
        protrude_dir_xy=protrude_dir,
        chroma_confidence=chroma_conf,
        approx_inward_xy=approx_inward,
        box_half_depth=half_depth,
        box_half_width=half_width,
        candidate_faces=candidate_faces,
    )
