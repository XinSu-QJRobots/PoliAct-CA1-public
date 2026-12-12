"""Dual-evidence demonstration parser for cube placements onto flat target rings."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from poliact.contracts import Detection, Observation
from poliact.perception.scene import Perception
import poliact.tracker as trk

from .instruction import ParsedGoal
from .perception_utils import (
    SupportPlane,
    appearance_distance,
    detect_cubes,
    detect_rings_on_frame,
    estimate_support_plane,
    front_view_obs,
    match_cube_by_color,
    score_color_match,
)


@dataclass(frozen=True)
class TargetPlacementEvent:
    """One verified placement of the instructed colored cube onto a flat target ring."""
    ordinal_1based: int
    pick_frame_pos: int
    drop_frame_pos: int
    next_pick_frame_pos: int | None
    drop_xy: np.ndarray
    seed_xy: np.ndarray
    track_start_pos: int
    was_uncovered_after_drop: bool
    ring_diam_m: float


@dataclass(frozen=True)
class DemoAnalysisResult:
    target_cube_initial_xy: np.ndarray
    target_cube_rgb: np.ndarray
    target_cube_diam_m: float
    ring_diam_m: float | None
    allow_flush_rings: bool
    support_plane: SupportPlane
    placements: tuple[TargetPlacementEvent, ...]
    selected: TargetPlacementEvent


def _extract_carry_intervals(demo_frames: Sequence[Observation]) -> list[tuple[int, int]]:
    """Detect all robot grasp-carry-release intervals, ignoring empty-gripper button presses."""
    if len(demo_frames) < 3:
        return []
    fingers = np.array([float(np.mean(f.fingers_m)) for f in demo_frames], dtype=float)
    tcp = np.array([np.asarray(f.tcp[:3], dtype=float) for f in demo_frames], dtype=float)
    max_f = float(np.max(fingers))
    if max_f < 1e-4:
        return []

    closed = fingers < 0.78 * max_f
    intervals: list[tuple[int, int]] = []
    n = len(demo_frames)
    i = 0
    while i < n:
        if not closed[i]:
            i += 1
            continue
        j = i
        while j < n and closed[j]:
            j += 1
        end = j - 1
        fmin = float(np.min(fingers[i:j]))
        pick_win_end = min(j, i + max(2, (j - i) // 4))
        drop_win_start = max(i, end - max(2, (j - i) // 4))
        i_pick = i + int(np.argmin(tcp[i:pick_win_end, 2]))
        i_drop = drop_win_start + int(np.argmin(tcp[drop_win_start:j, 2]))
        horiz_disp = float(np.linalg.norm(tcp[i_drop, :2] - tcp[i_pick, :2]))
        lift_gain = float(np.max(tcp[i:j, 2])) - min(float(tcp[i_pick, 2]), float(tcp[i_drop, 2]))

        is_empty_press = (fmin < 0.12 * max_f) and (horiz_disp < 0.04 or lift_gain < 0.035)
        if not is_empty_press and horiz_disp >= 0.025 and lift_gain >= 0.025:
            intervals.append((i_pick, i_drop))
        i = j
    return intervals


def _nearest_clear_frame(
    demo_frames: Sequence[Observation],
    anchor_pos: int,
    direction: int,
    bound_pos: int,
    support_plane: SupportPlane,
    clear_height_m: float,
) -> int | None:
    """Find the nearest frame toward bound_pos where TCP clears above tabletop height (time-scale invariant)."""
    idx = anchor_pos + direction
    while (idx <= bound_pos if direction > 0 else idx >= bound_pos) and 0 <= idx < len(demo_frames):
        if support_plane.height_above(demo_frames[idx].tcp[:3]) > clear_height_m:
            return idx
        idx += direction
    return None


def _confirm_cube_identity_at_xy(
    perception: Perception,
    obs: Observation,
    support_plane: SupportPlane,
    xy: np.ndarray,
    target_cube_id: int,
    cube_rgbs: dict[int, np.ndarray],
    search_rad_m: float,
) -> bool | None:
    """Confirm via episode-internal observed RGB/HSV appearance whether the cube at xy is target_cube_id.

    Compares directly against the observed appearances of all cubes in THIS episode rather than
    fixed canonical prototypes, staying invariant to global white-balance/exposure drift and 'unknown' labels.
    """
    cubes = detect_cubes(perception, obs, support_plane)
    near = [c for c in cubes if float(np.linalg.norm(c.xyz[:2] - xy)) < search_rad_m]
    if not near:
        return None
    cube = min(near, key=lambda c: float(np.linalg.norm(c.xyz[:2] - xy)))
    if target_cube_id not in cube_rgbs:
        return None
    d_target = appearance_distance(cube.rgb, cube_rgbs[target_cube_id])
    other_dists = [
        appearance_distance(cube.rgb, rgb)
        for cid, rgb in cube_rgbs.items()
        if cid != target_cube_id
    ]
    if not other_dists:
        return True
    best_other = min(other_dists)
    # Require a clear margin before voting to override kinematic continuity.
    if d_target + 0.08 < best_other:
        return True
    if best_other + 0.08 < d_target:
        return False
    return None


def _local_moving_ring_probe(
    demo_frames: Sequence[Observation],
    drop_pos: int,
    start_bound: int,
    end_bound: int,
    drop_xy: np.ndarray,
    ring_diam_m: float | None,
    support_plane: SupportPlane,
    allow_flush: bool,
) -> tuple[int | None, bool, float | None, np.ndarray | None]:
    """Local planar tracker fallback when a moving ring slid away before static-XY unocclusion probing."""
    lo = max(start_bound, drop_pos - 24)
    hi = min(end_bound, drop_pos + 24)
    if hi - lo < 3:
        return None, False, ring_diam_m, None
    sub = [front_view_obs(demo_frames[k]) for k in range(lo, hi + 1)]
    base = asdict(trk.PRESETS["flat_surface_marker"])
    spec = trk.load_spec({
        **base,
        "geometry_mode": "planar",
        "pose_symmetry": "se2_so2",
        "population_mode": "open",
        "planar_max_thickness_ratio": 0.15,
        "min_object_area_px": 20.0,
        "appearance_weight": 0.0,
        "orientation_weight": 0.0,
        "motion_persistence": 1.0,
        "optical_flow_log_odds": 0.0,
    })
    manager = trk.build_shared_session_manager()
    tracker = trk.build_tracker(spec, cache=manager.shared_cache, phase_continuity=True)
    sess = trk.TrackingSession("local_probe", trk.PoliActKernelAdapter(tracker), phase_continuity=True)
    sess.start(sub)
    q = sess.query()
    t_drop = float(demo_frames[drop_pos].ref.time_s)
    match_tol = max(0.048, 0.70 * (ring_diam_m or 0.075))

    for e in q.entities:
        if e.size is None:
            continue
        sx, sy = float(e.size[0]), float(e.size[1])
        d = 0.5 * (sx + sy)
        asp = max(sx, sy) / max(min(sx, sy), 1e-4)
        if asp > 1.40 or not (0.020 <= d <= 0.22):
            continue
        if ring_diam_m is not None and not (0.60 * ring_diam_m <= d <= 1.45 * ring_diam_m):
            continue
        hr = sess.history(e.track_id)
        obs_s = [s for s in hr.samples if s.xyz is not None and s.visibility == "observed"]
        if len(obs_s) < 2:
            continue
        # Linearly interpolate/extrapolate the ring's observed motion to t_drop.
        before = [s for s in obs_s if float(s.time_s) <= t_drop]
        after = [s for s in obs_s if float(s.time_s) >= t_drop]
        if before and after:
            s0, s1 = before[-1], after[0]
            dt = float(s1.time_s) - float(s0.time_s)
            alpha = (t_drop - float(s0.time_s)) / dt if dt > 1e-4 else 0.0
            p_est = (1.0 - alpha) * np.asarray(s0.xyz[:2], float) + alpha * np.asarray(s1.xyz[:2], float)
            if float(np.linalg.norm(p_est - drop_xy)) < match_tol:
                post_k = next((k for k in range(drop_pos, hi + 1) if demo_frames[k].ref.index == after[0].index), None)
                if post_k is not None:
                    return post_k, True, d, np.asarray(after[0].xyz[:2], dtype=float)
                pre_k = next((k for k in range(drop_pos, lo - 1, -1) if demo_frames[k].ref.index == before[-1].index), lo)
                return pre_k, False, d, np.asarray(before[-1].xyz[:2], dtype=float)
        elif len(before) >= 2:
            s0, s1 = before[-2], before[-1]
            dt = max(float(s1.time_s) - float(s0.time_s), 1e-3)
            vel = (np.asarray(s1.xyz[:2], float) - np.asarray(s0.xyz[:2], float)) / dt
            dt_extrap = min(max(1.0, 8.0 * dt), max(0.0, t_drop - float(s1.time_s)))
            p_est = np.asarray(s1.xyz[:2], float) + vel * dt_extrap
            if float(np.linalg.norm(p_est - drop_xy)) < match_tol:
                pre_k = next((k for k in range(drop_pos, lo - 1, -1) if demo_frames[k].ref.index == s1.index), lo)
                return pre_k, False, d, np.asarray(s1.xyz[:2], dtype=float)
    return None, False, ring_diam_m, None


def _find_ring_around_drop(
    demo_frames: Sequence[Observation],
    perception: Perception,
    support_plane: SupportPlane,
    pick_pos: int,
    drop_pos: int,
    next_pick_pos: int | None,
    next_drop_pos: int | None,
    drop_xy: np.ndarray,
    ring_diam_m: float | None,
    allow_flush: bool,
    cube_diam_m: float,
) -> tuple[int | None, bool, float | None, np.ndarray | None]:
    """Verify whether drop_xy lies on a target ring and return the cleanest frame & seed_xy to start tracking it.

    Event-bounded (time-scale invariant under t -> a*t + b) with zero blind time skips, plus a local
    moving-ring trajectory probe fallback if a ring was already in motion during contact/lift.
    """
    match_tol = max(0.045, 0.65 * (ring_diam_m or 0.075))
    clear_z = max(0.055, 1.5 * cube_diam_m)

    def _sample_indices(lo: int, hi: int, max_probes: int = 14, *, dense_end: bool = False) -> list[int]:
        if hi < lo:
            return []
        span = hi - lo + 1
        if span <= max_probes:
            return list(range(hi, lo - 1, -1)) if dense_end else list(range(lo, hi + 1))
        if dense_end:
            # Dense 4-frame boundary immediately before drop (hi, hi-1, ...) plus uniform tail down to lo.
            head = list(range(hi, max(lo - 1, hi - 4), -1))
            tail_hi = head[-1] - 1
            if tail_hi < lo:
                return head
            rem = max(1, max_probes - len(head))
            step = max(1, (tail_hi - lo + 1) // rem)
            tail = list(range(tail_hi, lo - 1, -step))
            if tail[-1] != lo:
                tail.append(lo)
            return head + tail
        # Always include the immediate boundary frames (first 4 frames) so fast-departing rings are caught!
        head = list(range(lo, min(lo + 4, hi + 1)))
        tail_lo = head[-1] + 1
        if tail_lo > hi:
            return head
        rem = max(1, max_probes - len(head))
        step = max(1, (hi - tail_lo + 1) // rem)
        tail = list(range(tail_lo, hi + 1, step))
        if tail[-1] != hi:
            tail.append(hi)
        return head + tail

    # 1. Preferred: immediately after next_pick_pos (once cube lifts clear of tabletop) up to next_drop_pos.
    if next_pick_pos is not None:
        upper = (next_drop_pos - 1) if (next_drop_pos is not None and next_drop_pos > next_pick_pos) else (len(demo_frames) - 1)
        first_clear = _nearest_clear_frame(demo_frames, next_pick_pos, +1, upper, support_plane, clear_z)
        scan_lo = first_clear if first_clear is not None else min(next_pick_pos + 1, upper)
        for k in _sample_indices(scan_lo, upper, max_probes=14, dense_end=False):
            if support_plane.height_above(demo_frames[k].tcp[:3]) < clear_z:
                continue
            rings, _ = detect_rings_on_frame(
                demo_frames[k],
                perception=perception,
                support=support_plane,
                expected_diam_m=ring_diam_m,
                allow_flush=allow_flush,
            )
            for r in rings:
                rxy = np.asarray(r.xyz[:2], dtype=float)
                if float(np.linalg.norm(rxy - drop_xy)) < match_tol:
                    d_obs = 0.5 * (float(r.size[0]) + float(r.size[1]))
                    return k, True, (ring_diam_m if ring_diam_m is not None else d_obs), rxy

    # 2. Pre-drop fallback: scan backward immediately from scan_hi (just before drop_pos) down to pick_pos.
    first_pre_clear = _nearest_clear_frame(demo_frames, drop_pos, -1, pick_pos, support_plane, clear_z)
    scan_hi = first_pre_clear if first_pre_clear is not None else max(pick_pos, drop_pos - 1)
    for k in _sample_indices(pick_pos, scan_hi, max_probes=12, dense_end=True):
        if support_plane.height_above(demo_frames[k].tcp[:3]) < clear_z:
            continue
        rings, _ = detect_rings_on_frame(
            demo_frames[k],
            perception=perception,
            support=support_plane,
            expected_diam_m=ring_diam_m,
            allow_flush=allow_flush,
        )
        for r in rings:
            rxy = np.asarray(r.xyz[:2], dtype=float)
            if float(np.linalg.norm(rxy - drop_xy)) < match_tol:
                d_obs = 0.5 * (float(r.size[0]) + float(r.size[1]))
                return k, False, (ring_diam_m if ring_diam_m is not None else d_obs), rxy

    # 3. Non-stationary fallback: local planar tracker probe interpolating ring trajectory to drop_pos.
    probe_hi = next_drop_pos if next_drop_pos is not None else (len(demo_frames) - 1)
    return _local_moving_ring_probe(
        demo_frames, drop_pos, pick_pos, probe_hi, drop_xy, ring_diam_m, support_plane, allow_flush
    )


def _discover_initial_cubes(
    demo_frames: Sequence[Observation],
    parsed_goal: ParsedGoal,
    perception: Perception,
    support_plane: SupportPlane,
) -> tuple[list[Detection], Detection]:
    """Detect initial cubes on early clear frames, scanning forward if frame 0 partially occluded target cube."""
    best_cubes: list[Detection] = []
    best_target: Detection | None = None
    best_score = -1e9

    scan_limit = min(12, len(demo_frames))
    for k in range(scan_limit):
        cubes = detect_cubes(perception, demo_frames[k], support_plane)
        if not cubes:
            continue
        cand = match_cube_by_color(
            cubes, parsed_goal.target_color, excluded_colors=parsed_goal.excluded_colors
        )
        if cand is None:
            continue
        sc = score_color_match(cand.rgb, parsed_goal.target_color, cand.color)
        if sc > best_score:
            best_score = sc
            best_cubes = cubes
            best_target = cand
        # Stop immediately on frame 0 if we got a clean confident match.
        if k == 0 and sc > -0.25:
            break

    if not best_cubes or best_target is None:
        raise RuntimeError(f"Could not ground cube of color {parsed_goal.target_color!r} in demonstration")
    return best_cubes, best_target


def _discover_initial_rings(
    demo_frames: Sequence[Observation],
    perception: Perception,
    support_plane: SupportPlane,
) -> tuple[float | None, bool]:
    """Estimate scene ring diameter and flush-relief mode without locking hardcoded defaults."""
    scan_limit = min(15, len(demo_frames))
    for k in range(scan_limit):
        rings, _ = detect_rings_on_frame(demo_frames[k], perception=perception, support=support_plane)
        if rings:
            diams = [0.5 * (float(r.size[0]) + float(r.size[1])) for r in rings]
            z_rels = [support_plane.height_above(r.xyz) for r in rings]
            ring_diam = float(np.median(diams))
            allow_flush = bool(float(np.median(z_rels)) <= 0.0032)
            return ring_diam, allow_flush
    return None, True


def analyze_demonstration(
    demo_frames: Sequence[Observation],
    parsed_goal: ParsedGoal,
    perception: Perception,
) -> DemoAnalysisResult:
    """Identify the instructed cube, its ordered target-ring placements, and the target tracking seed."""
    if not demo_frames:
        raise ValueError("Demonstration contains no frames")

    support_plane = estimate_support_plane(perception, demo_frames[0])
    cubes0, target_cube0 = _discover_initial_cubes(demo_frames, parsed_goal, perception, support_plane)
    ring_diam_m, allow_flush = _discover_initial_rings(demo_frames, perception, support_plane)

    cube_diam_m = float(np.median([0.5 * (float(c.size[0]) + float(c.size[1])) for c in cubes0]))
    pick_match_tol = max(0.055, 1.45 * cube_diam_m)
    clear_z = max(0.075, 2.0 * cube_diam_m)

    cube_positions: dict[int, np.ndarray] = {
        idx: np.asarray(c.xyz[:2], dtype=float).copy() for idx, c in enumerate(cubes0)
    }
    cube_rgbs: dict[int, np.ndarray] = {
        idx: np.asarray(c.rgb, dtype=float).copy() for idx, c in enumerate(cubes0)
    }
    target_cube_id = next(idx for idx, c in enumerate(cubes0) if c is target_cube0)

    intervals = _extract_carry_intervals(demo_frames)
    target_moves: list[tuple[int, int, np.ndarray, np.ndarray]] = []

    for iv_idx, (i_pick, i_drop) in enumerate(intervals):
        pick_xy = np.asarray(demo_frames[i_pick].tcp[:2], dtype=float)
        drop_xy = np.asarray(demo_frames[i_drop].tcp[:2], dtype=float)

        dists = sorted(
            (float(np.linalg.norm(pos - pick_xy)), cid) for cid, pos in cube_positions.items()
        )
        picked_cid: int | None = dists[0][1] if (dists and dists[0][0] < pick_match_tol) else None
        is_target_by_pos = picked_cid == target_cube_id

        # Event-bounded clear-frame search (invariant to temporal scaling t -> a*t + b).
        prev_bound = intervals[iv_idx - 1][1] if iv_idx > 0 else 0
        next_bound = intervals[iv_idx + 1][0] if (iv_idx + 1 < len(intervals)) else (len(demo_frames) - 1)
        pre_pos = _nearest_clear_frame(demo_frames, i_pick, -1, prev_bound, support_plane, clear_z)
        post_pos = _nearest_clear_frame(demo_frames, i_drop, +1, next_bound, support_plane, clear_z)

        color_pre = (
            _confirm_cube_identity_at_xy(
                perception, demo_frames[pre_pos], support_plane, pick_xy,
                target_cube_id, cube_rgbs, pick_match_tol,
            )
            if pre_pos is not None
            else None
        )
        color_post = (
            _confirm_cube_identity_at_xy(
                perception, demo_frames[post_pos], support_plane, drop_xy,
                target_cube_id, cube_rgbs, pick_match_tol,
            )
            if post_pos is not None
            else None
        )

        if picked_cid is None:
            is_target = bool(color_pre is True or color_post is True)
            if is_target:
                picked_cid = target_cube_id
        elif color_pre is not None and color_post is not None and color_pre == color_post:
            is_target = color_pre
        else:
            is_target = is_target_by_pos

        if picked_cid is not None:
            cube_positions[picked_cid] = drop_xy.copy()
        if is_target:
            cube_positions[target_cube_id] = drop_xy.copy()
            target_moves.append((i_pick, i_drop, pick_xy, drop_xy))

    placements: list[TargetPlacementEvent] = []
    learned_diam = ring_diam_m
    for m_idx, (i_pick, i_drop, _pick_xy, drop_xy) in enumerate(target_moves):
        next_pick = target_moves[m_idx + 1][0] if (m_idx + 1 < len(target_moves)) else None
        next_drop = target_moves[m_idx + 1][1] if (m_idx + 1 < len(target_moves)) else None
        start_pos, uncovered, found_diam, seed_xy = _find_ring_around_drop(
            demo_frames,
            perception,
            support_plane,
            i_pick,
            i_drop,
            next_pick,
            next_drop,
            drop_xy,
            learned_diam,
            allow_flush,
            cube_diam_m,
        )
        if start_pos is not None:
            if learned_diam is None and found_diam is not None:
                learned_diam = found_diam
            placements.append(
                TargetPlacementEvent(
                    ordinal_1based=len(placements) + 1,
                    pick_frame_pos=i_pick,
                    drop_frame_pos=i_drop,
                    next_pick_frame_pos=next_pick,
                    drop_xy=drop_xy.copy(),
                    seed_xy=(seed_xy.copy() if seed_xy is not None else drop_xy.copy()),
                    track_start_pos=start_pos,
                    was_uncovered_after_drop=uncovered,
                    ring_diam_m=float(learned_diam or found_diam or 0.075),
                )
            )

    if not placements:
        raise RuntimeError(
            f"No target-ring placements found for {parsed_goal.target_color} cube in demonstration"
        )

    sel_idx = parsed_goal.resolve_index(len(placements))
    selected = placements[sel_idx]
    return DemoAnalysisResult(
        target_cube_initial_xy=np.asarray(target_cube0.xyz[:2], dtype=float),
        target_cube_rgb=np.asarray(target_cube0.rgb, dtype=float),
        target_cube_diam_m=cube_diam_m,
        ring_diam_m=learned_diam,
        allow_flush_rings=allow_flush,
        support_plane=support_plane,
        placements=tuple(placements),
        selected=selected,
    )
