"""Post-placement multi-horizon quiescence-windowed planar ring tracking via poliact.tracker."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

import numpy as np

from poliact.contracts import Observation
from poliact.perception.scene import Perception
import poliact.tracker as trk

from .perception_utils import (
    SupportPlane,
    detect_rings_on_frame,
    detect_volumetric_objects,
    front_view_obs,
)


@dataclass
class RingTrackingOutcome:
    entity: Any | None
    xyz: np.ndarray | None
    size: np.ndarray | None
    visibility: str
    actionable: bool
    checkpoints: int
    mode: str
    live_session: trk.TrackingSession | None = None
    target_label: str = ""
    median_diam_m: float = 0.075


def build_planar_ring_spec(*, cadence_s: float = 0.05, workspace_span_m: float = 0.9) -> trk.TrackerSpec:
    """Build the physically grounded 8-domain TrackerSpec for sliding identical flat target rings."""
    base = asdict(trk.PRESETS["flat_surface_marker"])
    t = float(np.clip((cadence_s - 0.10) / 0.15, 0.0, 1.0))
    return trk.load_spec({
        **base,
        "geometry_mode": "planar",
        "pose_symmetry": "se2_so2",
        "population_mode": "closed",
        "phase_continuity": True,
        "planar_max_thickness_ratio": 0.15,
        "min_object_area_px": 25.0,
        "workspace_span_m": float(workspace_span_m),
        "appearance_weight": 0.0,
        "orientation_weight": 0.0,
        "motion_persistence": 1.0,
        "reference_speed_m_s": 0.50 + 0.15 * t,
        "centroid_jitter_ratio": 0.10 + 0.08 * t,
        "velocity_continuity_weight": 2.0,
        "optical_flow_log_odds": 0.0,
        "tracklet_purity_margin": 2.0 - 0.6 * t,
        "birth_cost": 3.5 + 1.3 * t,
        "decision_margin": 0.05 - 0.02 * t,
    })


def _make_seeds(
    ring_state: dict[str, tuple[np.ndarray, float]],
    frame_index: int,
    phase: str,
) -> list[trk.EntitySeed]:
    return [
        trk.EntitySeed(
            seed_id=lbl,
            label=lbl,
            frame_index=frame_index,
            phase=phase,
            world_xyz=tuple(float(v) for v in xyz),
            radius_m=float(rad),
        )
        for lbl, (xyz, rad) in ring_state.items()
    ]


def _estimate_cadence(frames: Sequence[Observation]) -> float:
    dts = [
        float(frames[k].ref.time_s - frames[k - 1].ref.time_s)
        for k in range(1, min(35, len(frames)))
        if frames[k].ref.phase == frames[k - 1].ref.phase and frames[k].ref.time_s > frames[k - 1].ref.time_s
    ]
    return float(np.median(dts)) if dts else 0.05


def _normalize_monotonic_frames(seq_fo: Sequence[Observation]) -> tuple[list[Observation], float]:
    """Ensure strictly increasing ref.time_s and contiguous ref.index across demo -> execution.

    In live SandboxRobotIO, execution resets ref.time_s to 0.0 at step 0 while demonstration frames
    carry demo_frame_index * control_dt (e.g. 65..135s). Normalizing the tracker-internal timeline
    restores physically consistent positive dt across the demo->exec transition and handles any
    dropped-frame index gaps cleanly.
    """
    if not seq_fo:
        return [], 0.05
    cadence = _estimate_cadence(seq_fo)
    out: list[Observation] = [
        replace(seq_fo[0], ref=replace(seq_fo[0].ref, index=0))
    ]
    prev_t = float(seq_fo[0].ref.time_s)
    for k, f in enumerate(seq_fo[1:], start=1):
        cur_t = float(f.ref.time_s)
        if cur_t <= prev_t + 1e-6:
            cur_t = prev_t + cadence
        out.append(replace(f, ref=replace(f.ref, index=k, time_s=cur_t)))
        prev_t = cur_t
    return out, cadence


def _estimate_workspace_span(rings0: Sequence[Any], median_diam: float) -> float:
    """Scale-equivariant workspace span estimate from initial observed ring layout."""
    if len(rings0) < 2:
        return max(0.85, 11.0 * median_diam)
    pts = np.array([np.asarray(r.xyz[:2], dtype=float) for r in rings0], dtype=float)
    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    max_pair = float(np.max(dists))
    return float(np.clip(max(0.85, 1.35 * max_pair), 0.6, 2.5))


def _entities_quiescent(
    session: trk.TrackingSession,
    seeded_observed: Sequence[Any],
    target_track_id: str,
    cur_idx: int,
    cadence: float,
    median_diam: float,
    *,
    min_frames: int = 4,
) -> bool:
    """Check via public TrackingSession.history() whether observed rings are stationary & separated.

    Checks BOTH spatial displacement (invariant to clock rescaling t -> a*t + b) and speed
    over at least min_frames recent observations so checkpoints never open right on a motion onset.
    """
    if len(seeded_observed) < 2:
        return False
    min_span_s = 0.18
    max_gap_s = max(0.75, 4.5 * cadence)
    max_disp_m = max(0.010, 0.14 * median_diam)
    pts: list[np.ndarray] = []
    target_checked = False
    stationary_checked = 0
    for e in seeded_observed:
        if e.xyz is None or int(e.last_seen_index) != cur_idx:
            continue
        pts.append(np.asarray(e.xyz[:2], dtype=float))
        hr = session.history(e.track_id)
        obs_s = [s for s in hr.samples if s.xyz is not None and s.visibility == "observed"]
        if len(obs_s) < min_frames:
            if e.track_id == target_track_id:
                return False
            continue
        s_now = obs_s[-1]
        back_idx = max(0, len(obs_s) - min_frames)
        s_prev = obs_s[back_idx]
        for k in range(back_idx, -1, -1):
            s_prev = obs_s[k]
            if float(s_now.time_s) - float(s_prev.time_s) >= min_span_s - 1e-6:
                break
        dt_span = float(s_now.time_s) - float(s_prev.time_s)
        if dt_span <= 1e-4 or dt_span > max_gap_s:
            if e.track_id == target_track_id:
                return False
            continue
        tail_pts = np.array([np.asarray(s.xyz[:2], dtype=float) for s in obs_s[back_idx:]], dtype=float)
        excursion = float(np.max(np.linalg.norm(tail_pts - tail_pts[-1], axis=1)))
        disp = float(np.linalg.norm(
            np.asarray(s_now.xyz[:2], dtype=float) - np.asarray(s_prev.xyz[:2], dtype=float)
        ))
        if excursion > max_disp_m or disp > max_disp_m or (disp / dt_span) > 0.045:
            return False
        stationary_checked += 1
        if e.track_id == target_track_id:
            target_checked = True
    if not target_checked or stationary_checked < 2 or len(pts) < 2:
        return False
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            if float(np.linalg.norm(pts[a] - pts[b])) < 1.2 * median_diam:
                return False
    return True


def _build_exec_live_session(
    exec_fo_raw: Observation,
    norm_last_idx: int,
    ent_map: dict[str, Any],
    ring_state: dict[str, tuple[np.ndarray, float]],
    target_lbl: str,
    target_xyz: np.ndarray,
    workspace_span_m: float,
    shared_cache: Any,
) -> trk.TrackingSession:
    """Create a lean execution-only TrackingSession seeded at exec[0] using raw execution index/time."""
    raw_idx = int(exec_fo_raw.ref.index)
    exec_state: dict[str, tuple[np.ndarray, float]] = {
        target_lbl: (target_xyz.copy(), ring_state[target_lbl][1])
    }
    for lbl, e in ent_map.items():
        if (
            lbl != target_lbl
            and e.actionable
            and e.visibility == "observed"
            and e.xyz is not None
            and int(e.last_seen_index) == norm_last_idx
        ):
            exec_state[lbl] = (np.asarray(e.xyz, dtype=float), ring_state[lbl][1])
    exec_spec = build_planar_ring_spec(cadence_s=0.20, workspace_span_m=workspace_span_m)
    exec_tracker = trk.build_tracker(exec_spec, cache=shared_cache, phase_continuity=True)
    exec_sess = trk.TrackingSession(
        "exec_live", trk.PoliActKernelAdapter(exec_tracker), phase_continuity=True
    )
    exec_sess.start((), seeds=_make_seeds(exec_state, raw_idx, exec_fo_raw.ref.phase))
    exec_sess.ingest(exec_fo_raw)
    return exec_sess


def _run_windowed_pass(
    seq_full: Sequence[Observation],
    target_seed_xy: np.ndarray,
    ring_diam_hint: float | None,
    support_plane: SupportPlane,
    allow_flush: bool,
    perception: Perception,
    *,
    min_win_s: float = 8.0,
    spec: trk.TrackerSpec | None = None,
    shared_cache: Any | None = None,
    seq_fo_norm: Sequence[Observation] | None = None,
    cadence_override: float | None = None,
    rings0_override: Sequence[Any] | None = None,
    vol_end_override: Sequence[Any] | None = None,
) -> tuple[RingTrackingOutcome, dict[str, Any], dict[str, tuple[np.ndarray, float]], float]:
    """Execute one warm-start quiescence-checkpointed pass over seq_full via public poliact.tracker API."""
    if seq_fo_norm is None or cadence_override is None:
        raw_fo = [front_view_obs(f) for f in seq_full]
        seq_fo, cadence = _normalize_monotonic_frames(raw_fo)
    else:
        seq_fo = list(seq_fo_norm)
        cadence = float(cadence_override)

    if rings0_override is None:
        rings0, _ = detect_rings_on_frame(
            seq_full[0],
            perception=perception,
            support=support_plane,
            expected_diam_m=ring_diam_hint,
            allow_flush=allow_flush,
        )
    else:
        rings0 = list(rings0_override)

    match_tol = max(0.05, 0.72 * (ring_diam_hint or 0.075))
    dists0 = [float(np.linalg.norm(np.asarray(r.xyz[:2], float) - target_seed_xy)) for r in rings0]
    if not dists0 or min(dists0) > match_tol:
        return RingTrackingOutcome(None, None, None, "retired", False, 0, "seed_missing"), {}, {}, 0.9

    t_idx = int(np.argmin(dists0))
    target_lbl = f"ring_{t_idx}"
    ring_state: dict[str, tuple[np.ndarray, float]] = {
        f"ring_{i}": (np.asarray(r.xyz, dtype=float), float(0.5 * max(r.size[0], r.size[1])))
        for i, r in enumerate(rings0)
    }
    median_diam = float(np.median([2.0 * rad for _, rad in ring_state.values()]))
    ws_span = _estimate_workspace_span(rings0, median_diam)
    if spec is None:
        spec = build_planar_ring_spec(cadence_s=cadence, workspace_span_m=ws_span)

    end_t = float(seq_fo[-1].ref.time_s)
    cache = shared_cache if shared_cache is not None else trk.build_shared_session_manager().shared_cache
    win_idx = 0
    checkpoints = 0

    def open_window(pos: int, state_map: dict[str, tuple[np.ndarray, float]]) -> tuple[trk.TrackingSession, float]:
        nonlocal win_idx
        win_idx += 1
        f0 = seq_fo[pos]
        seeds = _make_seeds(state_map, f0.ref.index, f0.ref.phase)
        tracker = trk.build_tracker(spec, cache=cache, phase_continuity=True)
        sess = trk.TrackingSession(f"win_{win_idx}", trk.PoliActKernelAdapter(tracker), phase_continuity=True)
        sess.start((), seeds=seeds)
        return sess, float(f0.ref.time_s)

    sess, w_t0 = open_window(0, ring_state)
    w_pos = 0
    last_check_t = w_t0
    last_check_pos = 0
    n_seq = len(seq_fo)
    min_win_frames = int(min(1_000_000, max(22, round(min_win_s * 4.5))))
    overlap_frames = 5

    for pos, frame_fo in enumerate(seq_fo):
        sess.ingest(frame_fo)
        cur_t = float(frame_fo.ref.time_s)
        cur_idx = int(frame_fo.ref.index)
        is_last = pos == n_seq - 1

        if is_last:
            q = sess.query()
            checkpoints += 1
            ent_map = {e.label: e for e in list(q.entities) + list(q.unresolved) if e.label in ring_state}
            te = ent_map.get(target_lbl)
            if te is None:
                return (
                    RingTrackingOutcome(
                        None, None, None, "retired", False, checkpoints, "missing",
                        live_session=sess, target_label=target_lbl, median_diam_m=median_diam,
                    ),
                    ent_map,
                    ring_state,
                    ws_span,
                )
            xyz = np.asarray(te.xyz, dtype=float) if te.xyz is not None else None
            size = np.asarray(te.size, dtype=float) if te.size is not None else None
            valid_ring = bool(te.actionable and te.visibility == "observed" and xyz is not None)
            if valid_ring and xyz is not None:
                vol_end = (
                    vol_end_override
                    if vol_end_override is not None
                    else detect_volumetric_objects(perception, seq_full[pos], support_plane)
                )
                for vd in vol_end:
                    vrad = 0.5 * max(float(vd.size[0]), float(vd.size[1]))
                    if float(np.linalg.norm(xyz[:2] - np.asarray(vd.xyz[:2], float))) < max(0.04, vrad + 0.01):
                        valid_ring = False
                        break
            return (
                RingTrackingOutcome(
                    entity=te,
                    xyz=xyz if valid_ring else None,
                    size=size if valid_ring else None,
                    visibility=str(te.visibility) if valid_ring else "ambiguous",
                    actionable=valid_ring,
                    checkpoints=checkpoints,
                    mode=f"windowed_{min_win_s:.1f}s",
                    live_session=sess,
                    target_label=target_lbl,
                    median_diam_m=median_diam,
                ),
                ent_map,
                ring_state,
                ws_span,
            )

        if frame_fo.ref.phase != "demonstration":
            continue
        elapsed_w = cur_t - w_t0
        frames_w = pos - w_pos
        if (
            elapsed_w >= min_win_s
            and frames_w >= min_win_frames
            and (cur_t - last_check_t) >= 0.6
            and (pos - last_check_pos) >= 4
            and (end_t - cur_t) > 1.5
            and (n_seq - 1 - pos) >= 10
        ):
            last_check_t = cur_t
            last_check_pos = pos
            q = sess.query()
            ent_map = {e.label: e for e in list(q.entities) + list(q.unresolved) if e.label in ring_state}
            te = ent_map.get(target_lbl)
            seeded_obs = [
                e for e in ent_map.values()
                if e.actionable and e.visibility == "observed" and e.xyz is not None and int(e.last_seen_index) == cur_idx
            ]
            # Wait briefly (up to +1.8s) if some active distractors are transiently occluded.
            few_visible = len(seeded_obs) < max(2, len(ring_state) - 1) and elapsed_w < (min_win_s + 1.8)
            if (
                not few_visible
                and te is not None
                and te.actionable
                and te.visibility == "observed"
                and te.xyz is not None
                and int(te.last_seen_index) == cur_idx
                and _entities_quiescent(sess, seeded_obs, te.track_id, cur_idx, cadence, median_diam)
            ):
                # Warm-start overlap handoff: seed the new window overlap_frames earlier on the
                # quiescent interval so every ring inherits multi-frame stationary tracklet inertia
                # without injecting unverified unseeded tabletop artifacts.
                seed_pos = max(w_pos + 1, pos - overlap_frames)
                seed_idx = int(seq_fo[seed_pos].ref.index)
                seed_state: dict[str, tuple[np.ndarray, float]] = {}
                for lbl, e in ent_map.items():
                    if not (e.actionable and e.visibility == "observed" and e.xyz is not None and int(e.last_seen_index) == cur_idx):
                        continue
                    hr = sess.history(e.track_id)
                    s_at = next(
                        (s for s in hr.samples if int(s.index) == seed_idx and s.xyz is not None and s.visibility == "observed"),
                        None,
                    )
                    if s_at is not None:
                        seed_state[lbl] = (np.asarray(s_at.xyz, dtype=float), ring_state[lbl][1])

                if target_lbl not in seed_state or len(seed_state) < 2:
                    seed_pos = pos
                    seed_state = {
                        lbl: (np.asarray(e.xyz, dtype=float), ring_state[lbl][1])
                        for lbl, e in ent_map.items()
                        if e.actionable and e.visibility == "observed" and e.xyz is not None and int(e.last_seen_index) == cur_idx
                    }

                cand_sess, _ = open_window(seed_pos, seed_state)
                for k_ov in range(seed_pos, pos + 1):
                    cand_sess.ingest(seq_fo[k_ov])
                q_bind = cand_sess.query()
                te_cur_xy = np.asarray(te.xyz[:2], dtype=float)
                bound_ok = any(
                    e.label == target_lbl
                    and e.actionable
                    and e.visibility == "observed"
                    and e.xyz is not None
                    and int(e.last_seen_index) == cur_idx
                    and float(np.linalg.norm(np.asarray(e.xyz[:2], dtype=float) - te_cur_xy)) < 0.018
                    for e in q_bind.entities
                )
                if bound_ok:
                    checkpoints += 1
                    ring_state = seed_state
                    sess, w_t0, w_pos = cand_sess, float(seq_fo[pos].ref.time_s), pos
                    last_check_t = cur_t
                    last_check_pos = pos
                else:
                    last_check_t = cur_t + 0.6
                    last_check_pos = pos + 3
            elif te is None or not te.actionable or te.visibility != "observed":
                last_check_t = cur_t + 1.2
                last_check_pos = pos + 4

    return RingTrackingOutcome(None, None, None, "retired", False, checkpoints, "empty"), {}, ring_state, ws_span


def track_target_ring_to_execution(
    demo_frames: Sequence[Observation],
    exec_obs: Observation,
    *,
    start_pos: int,
    target_seed_xy: np.ndarray,
    ring_diam_hint: float | None,
    support_plane: SupportPlane,
    allow_flush: bool,
    perception: Perception,
) -> RingTrackingOutcome:
    """Track the selected target ring from demo_frames[start_pos] across demo -> exec_obs.

    Uses shared-SceneCache multi-horizon temporal-segmentation consensus (8.0s & 12.0s primary,
    breaking any disagreement with 16.0s & 6.0s tie-breakers and 1e6 full-horizon fallback).
    A physically true trajectory must be invariant to window cut placement; sharing SceneCache
    makes verification passes ~1-2s each with zero duplicate RGB-D perception cost.
    """
    seq_full = list(demo_frames[start_pos:]) + [exec_obs]
    raw_fo = [front_view_obs(f) for f in seq_full]
    seq_fo_norm, cadence = _normalize_monotonic_frames(raw_fo)

    rings0, _ = detect_rings_on_frame(
        seq_full[0],
        perception=perception,
        support=support_plane,
        expected_diam_m=ring_diam_hint,
        allow_flush=allow_flush,
    )
    vol_end = detect_volumetric_objects(perception, exec_obs, support_plane)
    manager = trk.build_shared_session_manager()
    cache = manager.shared_cache

    def _run(mw: float) -> tuple[RingTrackingOutcome, dict[str, Any], dict[str, tuple[np.ndarray, float]], float]:
        return _run_windowed_pass(
            seq_full,
            target_seed_xy=target_seed_xy,
            ring_diam_hint=ring_diam_hint,
            support_plane=support_plane,
            allow_flush=allow_flush,
            perception=perception,
            min_win_s=mw,
            shared_cache=cache,
            seq_fo_norm=seq_fo_norm,
            cadence_override=cadence,
            rings0_override=rings0,
            vol_end_override=vol_end,
        )

    def _finalize(
        chosen: tuple[RingTrackingOutcome, dict[str, Any], dict[str, tuple[np.ndarray, float]], float],
        mode_tag: str,
    ) -> RingTrackingOutcome:
        out, ent_map, r_state, ws_span = chosen
        out.mode = mode_tag
        if out.actionable and out.visibility == "observed" and out.xyz is not None and out.target_label in r_state:
            out.live_session = _build_exec_live_session(
                raw_fo[-1],
                int(seq_fo_norm[-1].ref.index),
                ent_map,
                r_state,
                out.target_label,
                out.xyz,
                ws_span,
                cache,
            )
        return out

    # Primary pair: 8.0s and 12.0s independent checkpoint schedules sharing one SceneCache.
    r8 = _run(8.0)
    r12 = _run(12.0)

    def _is_valid(res: tuple[RingTrackingOutcome, Any, Any, float]) -> bool:
        o = res[0]
        return bool(o.actionable and o.visibility == "observed" and o.xyz is not None)

    def _agree(a: RingTrackingOutcome, b: RingTrackingOutcome) -> bool:
        if a.xyz is None or b.xyz is None:
            return False
        tol = max(0.025, 0.45 * min(a.median_diam_m, b.median_diam_m))
        return float(np.linalg.norm(a.xyz[:2] - b.xyz[:2])) <= tol

    if _is_valid(r8) and _is_valid(r12) and _agree(r8[0], r12[0]):
        return _finalize(r8, "consensus_8_12")

    # Disagreement or unresolved: run 16.0s and 6.0s tie-breakers on the same populated SceneCache.
    candidates = [r8, r12, _run(16.0), _run(6.0)]
    valid = [c for c in candidates if _is_valid(c)]
    if valid:
        best_c = valid[0]
        best_votes = 0
        for c in valid:
            votes = sum(1 for other in valid if _agree(c[0], other[0]))
            if votes > best_votes:
                best_votes = votes
                best_c = c
        return _finalize(best_c, f"consensus_{best_votes}of{len(valid)}_{best_c[0].mode}")

    # Last tracking fallback: un-checkpointed full-horizon pass on the shared cache.
    r_full = _run(1e6)
    if _is_valid(r_full):
        return _finalize(r_full, "full_horizon")

    all_runs = candidates + [r_full]
    for c in all_runs:
        if c[0].entity is not None:
            return c[0]
    return RingTrackingOutcome(None, None, None, "retired", False, 0, "failed")


def resolve_live_map_fallback(
    exec_obs: Observation,
    outcome: RingTrackingOutcome,
    target_seed_xy: np.ndarray,
    ring_diam_hint: float | None,
    support_plane: SupportPlane,
    allow_flush: bool,
    perception: Perception,
) -> tuple[np.ndarray, float] | None:
    """Last-resort physically grounded MAP selection strictly over LIVE RGB-D observed rings on exec_obs.

    Never returns an unmeasured/predicted coordinate: only selects among live measured rings on exec_obs
    closest to the tracker's highest-posterior alternative (if any) or last seen position.
    """
    live_rings, _ = detect_rings_on_frame(
        exec_obs,
        perception=perception,
        support=support_plane,
        expected_diam_m=ring_diam_hint,
        allow_flush=allow_flush,
    )
    if not live_rings:
        return None

    anchor_xy: np.ndarray | None = None
    if outcome.entity is not None:
        alts = getattr(outcome.entity, "alternatives", None) or []
        if alts and "xyz" in alts[0]:
            anchor_xy = np.asarray(alts[0]["xyz"][:2], dtype=float)
        elif outcome.live_session is not None and outcome.target_label:
            try:
                hr = outcome.live_session.history(outcome.entity.track_id)
                obs_s = [s for s in hr.samples if s.xyz is not None and s.visibility == "observed"]
                if obs_s:
                    anchor_xy = np.asarray(obs_s[-1].xyz[:2], dtype=float)
            except Exception:
                pass
    if anchor_xy is None:
        anchor_xy = np.asarray(target_seed_xy[:2], dtype=float)

    best_ring = min(
        live_rings,
        key=lambda r: float(np.linalg.norm(np.asarray(r.xyz[:2], float) - anchor_xy)),
    )
    diam = 0.5 * (float(best_ring.size[0]) + float(best_ring.size[1]))
    return np.asarray(best_ring.xyz, dtype=float), diam
