"""Live cross-phase planar tracking for visually identical sliding target rings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from poliact.contracts import (
    ActionRejected,
    EpisodeEnded,
    NeedObservation,
    Observation,
    UncertainAction,
)
from poliact.control import MotionModel, inspect_workspace
from poliact.runtime import EpisodeContext
from poliact.tracker import EntitySeed

from .demo_analyzer import PlaceEvent
from .scene_perception import (
    RingCandidate,
    detect_consensus_flat_rings,
    detect_flat_rings,
    detect_tabletop_volumetric,
    filter_circular_flat_entities,
)

LIVE_RING_SESSION = "target_rings"

# Cadence- and occlusion-resilient closed-population planar TrackerSpec:
# - geometry_mode="planar", pose_symmetry="se2_so2", planar_max_thickness_ratio=0.15:
#   fuses concentric rings and rejects 3D cubes & button by physical thickness.
# - population_mode="closed", appearance_weight=0.0, phase_continuity=True:
#   maintains identity of visually identical flat rings seeded via multi-frame consensus.
# - clutter_max_duration_s=0.0, tracklet_purity_margin=0.20, birth_cost=6.0:
#   preserves short moving swap tracklets even under coarse temporal sampling.
# - occlusion_survival_weight=2.0, free_space_penalty_ratio=0.3, min_visible_fraction=0.25:
#   retains target ring tracks while covered by cubes or gripper.
PLANAR_RING_TRACKER_SPEC: dict[str, Any] = {
    "geometry_mode": "planar",
    "pose_symmetry": "se2_so2",
    "population_mode": "closed",
    "phase_continuity": True,
    "planar_max_thickness_ratio": 0.15,
    "appearance_weight": 0.0,
    "min_visible_fraction": 0.25,
    "occlusion_survival_weight": 2.0,
    "free_space_penalty_ratio": 0.3,
    "concealment_window_s": 0.8,
    "motion_persistence": 1.0,
    "reference_speed_m_s": 0.70,
    "kinematic_weight": 1.5,
    "velocity_continuity_weight": 1.0,
    "clutter_max_duration_s": 0.0,
    "tracklet_purity_margin": 0.20,
    "birth_cost": 6.0,
    "junction_max_duration_s": 0.4,
}


@dataclass
class TrackResolution:
    """Resolved live tracker handle and target ring provenance."""

    session_name: str
    track_id: str | None
    target_entity: Any | None
    target_xyz: np.ndarray | None
    ring_diameter_m: float
    match_distance_m: float
    margin_m: float
    low_confidence: bool = False
    mode: str = "live_full"
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _select_settled_seed_frames(
    demo_frames: Sequence[Observation],
    exec_obs: Observation,
    support_z: float,
    max_demo_tail: int = 3,
) -> list[Observation]:
    """Collect exec_obs plus recent clear settled demo tail frames for multi-frame seeding."""
    tail: list[Observation] = []
    if demo_frames:
        # Take last few high-TCP frames from end of demonstration where rings have settled.
        high_tail = [
            f
            for f in demo_frames[-min(len(demo_frames), 12) :]
            if float(f.tcp[2] - support_z) >= 0.16
        ]
        if high_tail:
            tail = high_tail[-max_demo_tail:]
        else:
            tail = list(demo_frames[-min(len(demo_frames), 2) :])
    return tail + [exec_obs]


def _build_consensus_seeds(
    consensus_rings: Sequence[tuple[RingCandidate, Observation]],
) -> list[EntitySeed]:
    return [
        EntitySeed(
            seed_id=f"ring-{i}",
            label=f"ring-{i}",
            tags=("target_ring",),
            world_xyz=tuple(float(v) for v in ring.xyz),
            radius_m=float(0.5 * ring.diameter_m),
            frame_index=int(src_obs.ref.index),
            phase=str(src_obs.ref.phase),
            kind="target",
        )
        for i, (ring, src_obs) in enumerate(consensus_rings)
    ]


def _is_valid_ring_entity(
    ent: Any,
    support_z: float,
    expected_diam_m: float | None,
) -> bool:
    """Verify a tracked entity has circular flat ring geometry (without discarding occluded rings)."""
    xyz = getattr(ent, "xyz", None)
    size = getattr(ent, "size", None)
    if xyz is None or size is None:
        return False
    cands = filter_circular_flat_entities(
        [ent],
        support_z=support_z,
        expected_diameter_m=expected_diam_m,
    )
    if not cands:
        return False
    if expected_diam_m is not None and expected_diam_m > 0.01:
        return 0.65 * expected_diam_m <= cands[0].diameter_m <= 1.40 * expected_diam_m
    return True


def _history_position_near(
    entity: Any,
    target_time_s: float,
    window_s: float = 1.5,
) -> tuple[np.ndarray | None, float]:
    """Read tracked 3D position closest in time to target_time_s from solved_history."""
    sh = getattr(entity, "solved_history", None) or []
    best_xyz: np.ndarray | None = None
    best_dt = float("inf")
    for sample in sh:
        if isinstance(sample, dict):
            t_s = sample.get("time_s")
            xyz = sample.get("xyz")
        else:
            t_s = getattr(sample, "time_s", None)
            xyz = getattr(sample, "xyz", None)
        if t_s is None or xyz is None or len(xyz) != 3:
            continue
        dt = abs(float(t_s) - target_time_s)
        if dt < best_dt:
            best_dt = dt
            best_xyz = np.asarray(xyz, dtype=float)
    if best_xyz is not None and best_dt <= window_s:
        return best_xyz, best_dt
    return None, best_dt


def _entity_history_near(
    ctx: Any,
    session_name: str,
    track_id: str,
    target_time_s: float,
    window_s: float = 1.5,
) -> tuple[np.ndarray | None, float]:
    """Read tracked 3D position near target_time_s via ctx.trackers.history (works even if occluded now)."""
    try:
        hist = ctx.trackers.history(session_name, target=track_id).data.get("history")
    except (KeyError, ValueError, RuntimeError, NeedObservation):
        return None, float("inf")
    samples = getattr(hist, "samples", None) or []
    best_xyz: np.ndarray | None = None
    best_dt = float("inf")
    for sample in samples:
        t_s = sample.get("time_s") if isinstance(sample, dict) else getattr(sample, "time_s", None)
        xyz = sample.get("xyz") if isinstance(sample, dict) else getattr(sample, "xyz", None)
        if t_s is None or xyz is None or len(xyz) != 3:
            continue
        dt = abs(float(t_s) - target_time_s)
        if dt < best_dt:
            best_dt = dt
            best_xyz = np.asarray(xyz, dtype=float)
    if best_xyz is not None and best_dt <= window_s:
        return best_xyz, best_dt
    return None, best_dt


def _match_track_at_time(
    entities: Sequence[Any],
    query_time_s: float,
    query_xy: np.ndarray,
    *,
    require_observed_now: bool = False,
) -> list[tuple[float, Any, np.ndarray]]:
    """Rank tracked ring entities by proximity to query_xy near query_time_s."""
    ranked: list[tuple[float, Any, np.ndarray]] = []
    for ent in entities:
        if getattr(ent, "xyz", None) is None:
            continue
        if require_observed_now and (
            getattr(ent, "visibility", None) != "observed" or not getattr(ent, "actionable", False)
        ):
            continue
        hist_xyz, _ = _history_position_near(ent, query_time_s)
        if hist_xyz is None:
            continue
        dist = float(np.linalg.norm(hist_xyz[:2] - query_xy))
        ranked.append((dist, ent, hist_xyz))
    ranked.sort(key=lambda item: item[0])
    return ranked


def _run_diagnostic_window(
    window_frames: Sequence[Observation],
    consensus_rings: Sequence[tuple[RingCandidate, Observation]],
    support_z: float,
    ring_diam: float,
) -> list[Any]:
    """Run targeted post-placement planar solve to cross-identify target ring under long occlusion."""
    window_keys = {(str(f.ref.phase), int(f.ref.index)) for f in window_frames}
    exec_obs = window_frames[-1]
    seeds: list[EntitySeed] = []
    for i, (ring, src_obs) in enumerate(consensus_rings):
        key = (str(src_obs.ref.phase), int(src_obs.ref.index))
        eff_phase, eff_idx = (
            key if key in window_keys else (str(exec_obs.ref.phase), int(exec_obs.ref.index))
        )
        seeds.append(
            EntitySeed(
                seed_id=f"win-ring-{i}",
                label=f"win-ring-{i}",
                tags=("target_ring",),
                world_xyz=tuple(float(v) for v in ring.xyz),
                radius_m=float(0.5 * ring.diameter_m),
                frame_index=eff_idx,
                phase=eff_phase,
                kind="target",
            )
        )
    sub_ctx = EpisodeContext.from_replay(window_frames)
    sub_ctx.trackers.start(
        "diag_rings",
        spec=PLANAR_RING_TRACKER_SPEC,
        seeds=seeds if seeds else None,
        phase_continuity=True,
    )
    q = sub_ctx.trackers.query("diag_rings").data["result"]
    return [e for e in q.entities if _is_valid_ring_entity(e, support_z, ring_diam)]


def _find_uncovered_ring_after_unplace(
    demo_frames: Sequence[Observation],
    unplace_time_s: float,
    anchor_xy: np.ndarray,
    support_z: float,
    ring_diameter_m: float,
) -> tuple[float | None, np.ndarray | None]:
    """Find earliest clean post-lift frame confirming the target ring stayed at anchor_xy."""
    tol = max(0.036, 0.58 * ring_diameter_m)
    candidates = [
        f
        for f in demo_frames
        if unplace_time_s <= float(f.ref.time_s) <= unplace_time_s + 1.2
    ]
    if not candidates:
        return None, None
    step = max(1, len(candidates) // 4)
    for obs in candidates[::step][:4]:
        rings = detect_flat_rings(obs, support_z=support_z, expected_diameter_m=ring_diameter_m)
        if not rings:
            continue
        best = min(rings, key=lambda r: float(np.linalg.norm(r.xyz[:2] - anchor_xy)))
        if float(np.linalg.norm(best.xyz[:2] - anchor_xy)) <= tol:
            return float(obs.ref.time_s), best.xyz[:2].copy()
    return None, None


def _map_xy_to_live_entity(
    live_entities: Sequence[Any],
    ref_xy: np.ndarray,
) -> Any | None:
    if not live_entities:
        return None
    return min(
        live_entities,
        key=lambda e: float(np.linalg.norm(np.asarray(e.xyz[:2], dtype=float) - ref_xy)),
    )


def start_and_resolve_target_ring(
    ctx: Any,
    target_event: PlaceEvent | None,
    support_z: float,
    ring_diameter_m: float,
) -> TrackResolution:
    """Attach a LIVE planar tracker to ctx.trackers and tag the resolved target ring track_id.

    Because the tracker runs directly on live ctx.trackers, it automatically ingests every
    execution frame so executor.py can re-ground moving/swapping/occluded rings in real time.
    """
    demo_frames = list(ctx.demo_frames)
    exec_obs = ctx.current
    all_vol = detect_tabletop_volumetric(ctx.perception, exec_obs, support_z)
    vol_xys = [(np.asarray(v.xyz[:2], dtype=float), 0.5 * float(v.size[0] + v.size[1])) for v in all_vol]

    # 1. Build multi-frame consensus seeds so a single-frame depth hole at exec[0] never drops a ring.
    seed_frames = _select_settled_seed_frames(demo_frames, exec_obs, support_z)
    consensus_rings = detect_consensus_flat_rings(seed_frames, support_z=support_z, volumetric_xys=vol_xys)
    eff_diam = (
        float(np.median([r.diameter_m for r, _ in consensus_rings]))
        if consensus_rings
        else ring_diameter_m
    )
    seeds = _build_consensus_seeds(consensus_rings)

    # 2. Start the LIVE tracking session directly on ctx.trackers (auto-ingests all future steps!).
    if LIVE_RING_SESSION in ctx.trackers.sessions():
        ctx.trackers.stop(LIVE_RING_SESSION)
    ctx.trackers.start(
        LIVE_RING_SESSION,
        spec=PLANAR_RING_TRACKER_SPEC,
        seeds=seeds if seeds else None,
        phase_continuity=True,
    )

    q_live = ctx.trackers.query(LIVE_RING_SESSION).data["result"]
    live_entities = [
        e for e in q_live.entities if _is_valid_ring_entity(e, support_z, eff_diam)
    ]

    # If a single-frame depth hole/occlusion at exec[0] hid one or more consensus rings,
    # take a brief non-destructive live observation (2 ticks) to recover the missing ring(s).
    can_step_live = (
        getattr(ctx, "current", None) is not None
        and getattr(ctx.current, "terminal", None) is None
        and (ctx.current.steps_left is None or ctx.current.steps_left >= 25)
        and getattr(ctx, "robot", None) is not None
    )
    if len(live_entities) < len(seeds) and can_step_live:
        try:
            ctx.hold(2, 1)
            q_live = ctx.trackers.query(LIVE_RING_SESSION).data["result"]
            live_entities = [
                e for e in q_live.entities if _is_valid_ring_entity(e, support_z, eff_diam)
            ]
        except (EpisodeEnded, UncertainAction, ActionRejected, NeedObservation):
            pass

    # If still completely empty (e.g., initial arm pose directly blocked all rings), clear the arm.
    if not live_entities and can_step_live and getattr(ctx.current, "terminal", None) is None:
        try:
            inspect_workspace(ctx, settle_ticks=2, step_reserve=25)
            q_live = ctx.trackers.query(LIVE_RING_SESSION).data["result"]
            live_entities = [
                e for e in q_live.entities if _is_valid_ring_entity(e, support_z, eff_diam)
            ]
        except (EpisodeEnded, UncertainAction, ActionRejected, NeedObservation):
            pass

    if not live_entities:
        live_entities = [e for e in q_live.entities if getattr(e, "xyz", None) is not None]

    # Also collect any seeded ring IDs that remain temporarily occluded at exec[0] so their
    # historical trajectories can still be matched and awaited cleanly in execution.
    live_by_id = {str(e.track_id): e for e in live_entities}
    occluded_seed_ids = [sd.seed_id for sd in seeds if sd.seed_id not in live_by_id]

    if not live_entities:
        return TrackResolution(
            session_name=LIVE_RING_SESSION,
            track_id=None,
            target_entity=None,
            target_xyz=None,
            ring_diameter_m=eff_diam,
            match_distance_m=float("inf"),
            margin_m=0.0,
            low_confidence=True,
            mode="empty_live_entities",
            diagnostics={"error": "no_live_ring_entities"},
        )

    if target_event is None:
        # MAP fallback when demonstration lacked a target event: pick first observed ring.
        obs_ents = [e for e in live_entities if getattr(e, "visibility", None) == "observed"]
        chosen = obs_ents[0] if obs_ents else live_entities[0]
        tid = str(chosen.track_id)
        ctx.trackers.tag(LIVE_RING_SESSION, track_id=tid, label="selected_target", tags=("selected_target",))
        return TrackResolution(
            session_name=LIVE_RING_SESSION,
            track_id=tid,
            target_entity=chosen,
            target_xyz=np.asarray(chosen.xyz, dtype=float).copy(),
            ring_diameter_m=eff_diam,
            match_distance_m=float("inf"),
            margin_m=0.0,
            low_confidence=True,
            mode="map_no_demo_event",
            diagnostics={"n_live_rings": len(live_entities), "track_id": tid},
        )

    match_tol = max(0.045, 0.70 * eff_diam)

    # Physical state conservation anchor: when the cube remained stationary on target_event.xy
    # until lifted at unplace_time_s AND RGB-D confirms the target ring sitting right there upon
    # uncovering, anchor at (uncovered_t, uncovered_xy) to bypass the 5-20s full cube-cover
    # occlusion where passing rings can swap occluded track IDs.
    uncovered_t: float | None = None
    uncovered_xy: np.ndarray | None = None
    if (
        target_event.unplace_time_s is not None
        and target_event.unplace_xy is not None
        and float(np.linalg.norm(target_event.unplace_xy - target_event.xy)) <= max(0.045, 0.65 * eff_diam)
    ):
        uncovered_t, uncovered_xy = _find_uncovered_ring_after_unplace(
            demo_frames,
            target_event.unplace_time_s,
            target_event.xy,
            support_z,
            eff_diam,
        )

    def _query_entities(ents: Sequence[Any]) -> list[tuple[float, Any, np.ndarray]]:
        if uncovered_t is not None and uncovered_xy is not None:
            r_un = _match_track_at_time(ents, uncovered_t, uncovered_xy)
            if r_un and r_un[0][0] <= match_tol:
                return r_un
        r_pl = _match_track_at_time(ents, target_event.time_s, target_event.xy)
        r_pre = _match_track_at_time(ents, target_event.pre_descent_time_s, target_event.xy)
        if r_pre and (not r_pl or r_pre[0][0] + 0.008 < r_pl[0][0]):
            return r_pre
        return r_pl

    # 3. Match target_event in the live session's solved_history (including occluded seeds).
    ranked_live = _query_entities(live_entities)

    # Check temporarily occluded seeded tracks via ctx.trackers.history as well.
    query_pairs: list[tuple[float, np.ndarray]] = []
    if uncovered_t is not None and uncovered_xy is not None:
        query_pairs.append((uncovered_t, uncovered_xy))
    query_pairs.extend(
        [
            (target_event.time_s, target_event.xy),
            (target_event.pre_descent_time_s, target_event.xy),
        ]
    )
    occluded_best: tuple[float, str, np.ndarray] | None = None
    for sid in occluded_seed_ids:
        for qt, qxy in query_pairs:
            hxyz, _ = _entity_history_near(ctx, LIVE_RING_SESSION, sid, qt)
            if hxyz is not None:
                d = float(np.linalg.norm(hxyz[:2] - qxy))
                if occluded_best is None or d < occluded_best[0]:
                    occluded_best = (d, sid, hxyz)
                if d <= match_tol and uncovered_t is not None and qt == uncovered_t:
                    break

    # 4. Cross-check with a targeted post-placement diagnostic window (eliminates pre-placement
    # swap drift under sparse cadence or quantized dt), then map to the LIVE track_id.
    mode_used = "live_full_unplace" if (uncovered_t is not None and ranked_live and ranked_live[0][0] <= match_tol) else "live_full"
    best_dist = ranked_live[0][0] if ranked_live else float("inf")
    best_ent = ranked_live[0][1] if ranked_live else None
    best_tid: str | None = str(best_ent.track_id) if best_ent is not None else None
    best_hist_xyz = ranked_live[0][2] if ranked_live else None
    second_dist = ranked_live[1][0] if len(ranked_live) >= 2 else float("inf")

    if occluded_best is not None and occluded_best[0] < best_dist:
        second_dist = best_dist
        best_dist, best_tid, best_hist_xyz = occluded_best
        best_ent = None
        mode_used = "live_occluded_seed"

    # When demo has significant earlier swaps before target_event (Markov boundary), cross-check
    # with the post-placement window (which achieved 19/20 across phase shifts & cadences) whenever
    # full-demo match is loose OR earlier demo prefix > 15% of video AND live_occluded_seed wasn't hit.
    prefix_frac = (
        float(target_event.pre_descent_time_s - float(demo_frames[0].ref.time_s))
        / max(1e-3, float(demo_frames[-1].ref.time_s) - float(demo_frames[0].ref.time_s))
        if len(demo_frames) >= 2
        else 0.0
    )
    need_window_check = (best_dist > match_tol) or (
        mode_used != "live_occluded_seed" and prefix_frac >= 0.15 and len(live_entities) >= len(seeds)
    )

    if need_window_check and demo_frames:
        t_start = max(float(demo_frames[0].ref.time_s), target_event.pre_descent_time_s - 1.5)
        pre_win = [f for f in demo_frames if float(f.ref.time_s) >= t_start]
        if len(pre_win) < 4:
            pre_win = list(demo_frames[-min(len(demo_frames), 12) :])
        pre_win = list(pre_win) + [exec_obs]

        win_ents = _run_diagnostic_window(pre_win, consensus_rings, support_z, eff_diam)
        w_rank = _query_entities(win_ents)

        if w_rank and (w_rank[0][0] <= match_tol or w_rank[0][0] < best_dist):
            mapped = _map_xy_to_live_entity(live_entities, np.asarray(w_rank[0][1].xyz[:2], dtype=float))
            if mapped is not None:
                best_dist = w_rank[0][0]
                best_ent = mapped
                best_tid = str(mapped.track_id)
                best_hist_xyz = w_rank[0][2]
                second_dist = w_rank[1][0] if len(w_rank) >= 2 else float("inf")
                mode_used = "live_with_pre_window_unplace" if uncovered_t is not None else "live_with_pre_window"

    # Secondary occlusion fallback: if still loose, re-track strictly from the uncovered post-lift frame.
    if best_dist > match_tol and uncovered_t is not None and uncovered_xy is not None:
        post_win = [f for f in demo_frames if float(f.ref.time_s) >= uncovered_t - 0.4] + [exec_obs]
        if len(post_win) >= 3:
            post_ents = _run_diagnostic_window(post_win, consensus_rings, support_z, eff_diam)
            p_rank = _match_track_at_time(post_ents, uncovered_t, uncovered_xy)
            if p_rank and p_rank[0][0] < best_dist:
                mapped = _map_xy_to_live_entity(live_entities, np.asarray(p_rank[0][1].xyz[:2], dtype=float))
                if mapped is not None:
                    best_dist = p_rank[0][0]
                    best_ent = mapped
                    best_tid = str(mapped.track_id)
                    best_hist_xyz = p_rank[0][2]
                    second_dist = p_rank[1][0] if len(p_rank) >= 2 else float("inf")
                    mode_used = "live_with_post_unplace"

    # Final MAP fallback: never abstain if legal live ring entities exist.
    low_conf = False
    if best_tid is None:
        best_ent = _map_xy_to_live_entity(live_entities, target_event.xy)
        best_tid = str(best_ent.track_id)
        best_dist = float(np.linalg.norm(np.asarray(best_ent.xyz[:2], dtype=float) - target_event.xy))
        best_hist_xyz = np.asarray(best_ent.xyz, dtype=float)
        low_conf = True
        mode_used = "map_geometric_nearest"
    elif best_dist > max(0.065, 0.95 * eff_diam):
        low_conf = True

    tid = str(best_tid)
    ctx.trackers.tag(
        LIVE_RING_SESSION,
        track_id=tid,
        label="selected_target",
        tags=("selected_target",),
    )

    margin = float(second_dist - best_dist) if np.isfinite(second_dist) else float("inf")
    exec_xy_val = (
        np.round(np.asarray(best_ent.xyz[:2], dtype=float), 4).tolist()
        if (best_ent is not None and getattr(best_ent, "xyz", None) is not None)
        else None
    )
    diag = {
        "n_consensus_seeds": len(seeds),
        "n_live_rings": len(live_entities),
        "mode": mode_used,
        "best_track_id": tid,
        "best_match_dist_m": round(best_dist, 4),
        "margin_m": round(margin, 4) if np.isfinite(margin) else None,
        "low_confidence": low_conf,
        "hist_xy": np.round(best_hist_xyz[:2], 4).tolist() if best_hist_xyz is not None else None,
        "exec_xy": exec_xy_val,
        "visibility": str(getattr(best_ent, "visibility", "occluded")),
    }
    return TrackResolution(
        session_name=LIVE_RING_SESSION,
        track_id=tid,
        target_entity=best_ent,
        target_xyz=np.asarray(best_ent.xyz, dtype=float).copy() if best_ent is not None else None,
        ring_diameter_m=eff_diam,
        match_distance_m=best_dist,
        margin_m=margin,
        low_confidence=low_conf,
        mode=mode_used,
        diagnostics=diag,
    )


def query_live_target_ring(
    ctx: Any,
    session_name: str,
    track_id: str,
    *,
    observed_only: bool = True,
) -> Any | None:
    """Query the current live EntityState of the tracked target ring from ctx.trackers."""
    if session_name not in ctx.trackers.sessions():
        return None
    q = ctx.trackers.query(session_name, track_ids=[track_id], observed_only=observed_only).data["result"]
    for ent in q.entities:
        if str(ent.track_id) == str(track_id):
            if observed_only and (
                getattr(ent, "visibility", None) != "observed" or not getattr(ent, "actionable", False)
            ):
                return None
            return ent
    return None


def fit_live_ring_motion_model(
    ctx: Any,
    session_name: str,
    track_id: str,
) -> MotionModel | None:
    """Fit a live MotionModel when the target ring exhibits non-stationary motion in execution."""
    if session_name not in ctx.trackers.sessions():
        return None
    hist = ctx.trackers.history(session_name, target=track_id, phase="execution").data.get("history")
    if hist is None:
        return None
    if getattr(hist, "currently_stationary", True) and float(getattr(hist, "total_displacement_m", 0.0)) < 0.015:
        return None
    samples = getattr(hist, "samples", None) or []
    mm = MotionModel()
    for s in samples[-40:]:
        t_s = s.get("time_s") if isinstance(s, dict) else getattr(s, "time_s", None)
        xyz = s.get("xyz") if isinstance(s, dict) else getattr(s, "xyz", None)
        vis = s.get("visibility") if isinstance(s, dict) else getattr(s, "visibility", "observed")
        if t_s is not None and xyz is not None and len(xyz) == 3 and str(vis) == "observed":
            mm.add(float(t_s), np.asarray(xyz, dtype=float))
    if len(mm.times) >= 5:
        mm.update()
        if mm.fit:
            return mm
    return None
