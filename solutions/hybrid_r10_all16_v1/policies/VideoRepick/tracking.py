"""Demonstration target identification and cross-phase closed-population tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from poliact.contracts import Detection, Observation
import poliact.tracker as tracker

from .scene import (
    ButtonRegion,
    SceneSnapshot,
    analyze_scene,
    build_scene_perception,
    match_nearest_detection,
    match_stationary_conservation,
)

SESSION_NAME = "objects"
TARGET_LABEL = "target"


def build_tracker_spec() -> dict[str, Any]:
    """
    Closed-population MHT spec for visually identical tabletop objects with cross-phase
    continuity and manipulator interaction (minimal deviation from official preset).
    """
    base = dict(tracker.load_spec("closed_population_mht").__dict__)
    base["phase_continuity"] = True
    base["manipulated_targets"] = True
    base["concealment_window_s"] = 0.6
    return base


@dataclass
class DemoManipulation:
    grasp_idx: int
    release_idx: int
    grasp_xy: np.ndarray
    release_xy: np.ndarray
    candidate_seed_indices: list[int]


def find_demo_manipulation(demo_frames: Sequence[Observation], support_z: float) -> DemoManipulation | None:
    """
    Locate the demonstrated pick-and-release event and clean candidate seeding frames.
    Handles both narrow and wide objects (using gripper closure or dual low-Z dip/lift cycles).
    """
    n = len(demo_frames)
    if n == 0:
        return None

    tcps = np.array([f.tcp[:3] for f in demo_frames], dtype=float)
    fings = np.array([float(np.sum(f.fingers_m)) if len(f.fingers_m) else 0.08 for f in demo_frames], dtype=float)
    open_w = float(np.percentile(fings, 90)) if n >= 3 else float(np.max(fings))

    # Detect closed-finger intervals (0.008 m threshold catches wide objects up to ~7.2 cm)
    closed = fings < (open_w - 0.008)
    intervals: list[tuple[int, int, float]] = []
    i = 0
    while i < n:
        if closed[i]:
            j = i
            while j < n and closed[j]:
                j += 1
            seg_z = tcps[i:j, 2]
            min_z = float(np.min(seg_z))
            lift = float(np.max(seg_z) - min_z)
            if min_z < support_z + 0.18:
                intervals.append((i, j - 1, lift))
            i = j
        else:
            i += 1

    if intervals:
        best_iv = max(intervals, key=lambda iv: (iv[2] >= 0.03, iv[2], -iv[0]))
        grasp_idx, release_idx = best_iv[0], best_iv[1]
    else:
        # Wide-object / telemetry-free fallback: detect low-Z manipulation dips separated by a lift
        low_thresh = support_z + 0.14
        low_spans: list[tuple[int, int, int]] = []
        k = 0
        while k < n:
            if tcps[k, 2] < low_thresh:
                m = k
                while m < n and tcps[m, 2] < low_thresh:
                    m += 1
                min_k = k + int(np.argmin(tcps[k:m, 2]))
                low_spans.append((k, m - 1, min_k))
                k = m
            else:
                k += 1
        if not low_spans:
            return None
        if len(low_spans) >= 2:
            # First dip = grasp, second dip = release
            grasp_idx = low_spans[0][2]
            release_idx = low_spans[1][2]
        else:
            grasp_idx = low_spans[0][0]
            release_idx = low_spans[0][1]

    grasp_xy = tcps[grasp_idx, :2].copy()
    release_xy = tcps[release_idx, :2].copy()

    # Build ordered clean seeding frame candidates:
    # Prefer the earliest clean steady elevated frame after release (minimizing drift window),
    # then slight delays (+0.35s, +0.70s) in case the first frame has a transient arm sliver.
    candidates: list[int] = []
    steady_idx: int | None = None
    for k in range(release_idx + 2, n):
        if tcps[k, 2] >= support_z + 0.16:
            dt = max(1e-3, demo_frames[k].ref.time_s - demo_frames[k - 2].ref.time_s)
            speed = float(np.linalg.norm(tcps[k] - tcps[k - 2]) / dt)
            if speed < 0.025:
                steady_idx = k
                break

    if steady_idx is not None:
        t_steady = demo_frames[steady_idx].ref.time_s
        for offset_s in (0.35, 0.0, 0.70):
            idx = _frame_at_time(demo_frames, t_steady + offset_s, lo=steady_idx, hi=n - 1)
            if idx not in candidates:
                candidates.append(idx)

    for k in range(release_idx + 1, n):
        if tcps[k, 2] >= support_z + 0.14:
            if k not in candidates:
                candidates.append(k)
            break
    # Include final demo frame when demo ends soon after release with the arm lifted clear
    if n - 1 > release_idx and tcps[n - 1, 2] >= support_z + 0.12 and (n - 1) not in candidates:
        candidates.append(n - 1)

    # Pre-grasp fallback: latest clean frame just before grasp (or demo[0])
    pre_grasp_k = 0
    for k in range(max(0, grasp_idx - 1), -1, -1):
        if tcps[k, 2] >= support_z + 0.16:
            pre_grasp_k = k
            break
    for k in (pre_grasp_k, 0):
        if k not in candidates:
            candidates.append(k)

    return DemoManipulation(
        grasp_idx=grasp_idx,
        release_idx=release_idx,
        grasp_xy=grasp_xy,
        release_xy=release_xy,
        candidate_seed_indices=candidates,
    )


def _frame_at_time(frames: Sequence[Observation], target_t: float, *, lo: int = 0, hi: int | None = None) -> int:
    hi = len(frames) - 1 if hi is None else min(hi, len(frames) - 1)
    best_i = lo
    best_dt = float("inf")
    for k in range(lo, hi + 1):
        dt = abs(frames[k].ref.time_s - target_t)
        if dt < best_dt:
            best_dt = dt
            best_i = k
    return best_i


def _arm_occludes_point(obs: Observation, xy: np.ndarray, support_z: float) -> bool:
    """True while the robot end-effector is low directly above xy (occluding the object underneath)."""
    return bool(
        float(obs.tcp[2]) < support_z + 0.14
        and float(np.linalg.norm(np.asarray(obs.tcp[:2], dtype=float) - xy[:2])) < 0.085
    )


def _propagate_target_xy(
    demo_frames: Sequence[Observation],
    start_idx: int,
    end_idx: int,
    start_xy: np.ndarray,
    perc: Any,
    support_z: float,
    button_region: ButtonRegion | None,
) -> np.ndarray:
    """
    Propagate the target XY position step-by-step from manipulation frame (release_idx or
    grasp_idx) to the seeding frame once the arm clears above the target, using velocity-gated
    nearest-neighbor matching so post-release rolling/sliding is followed without jumping onto
    nearby distractors while the gripper still covers the target.
    """
    cur_xy = np.asarray(start_xy[:2], dtype=float).copy()
    if start_idx == end_idx:
        return cur_xy
    direction = 1 if end_idx > start_idx else -1
    total_span = abs(end_idx - start_idx)
    stride = max(1, total_span // 12)
    last_t = float(demo_frames[start_idx].ref.time_s)
    k = start_idx + direction * stride
    while (direction > 0 and k < end_idx) or (direction < 0 and k > end_idx):
        fr = demo_frames[k]
        if not _arm_occludes_point(fr, cur_xy, support_z):
            snap = analyze_scene(
                fr,
                perc,
                support_z=support_z,
                button_region=button_region,
                exclude_button_like=(button_region is None),
            )
            dt = abs(float(fr.ref.time_s) - last_t)
            gate = min(0.050, 0.020 + 0.35 * dt)
            matched, _ = match_nearest_detection(cur_xy, snap.objects, max_dist_m=gate)
            if matched is not None:
                cur_xy = matched.xyz[:2].copy()
                last_t = float(fr.ref.time_s)
        k += direction * stride
    return cur_xy


def _build_seeds_at_frame(
    obs: Observation,
    ref_xy: np.ndarray,
    perc: Any,
    support_z: float,
    button_region: ButtonRegion | None,
) -> tuple[list[dict[str, Any]], SceneSnapshot, float]:
    snap = analyze_scene(
        obs,
        perc,
        support_z=support_z,
        button_region=button_region,
        exclude_button_like=(button_region is None),
    )
    if not snap.objects:
        return [], snap, float("inf")
    dists = [float(np.linalg.norm(o.xyz[:2] - ref_xy[:2])) for o in snap.objects]
    tgt_i = int(np.argmin(dists))
    seeds: list[dict[str, Any]] = []
    for idx, obj in enumerate(snap.objects):
        lbl = TARGET_LABEL if idx == tgt_i else f"d_{idx}"
        min_xy = float(min(obj.size[0], obj.size[1]))
        # Tight object-scaled radius prevents competing-component binding failures in dense clutter
        seed_rad = float(np.clip(0.45 * min_xy, 0.012, 0.025))
        seed_entry: dict[str, Any] = {
            "seed_id": lbl,
            "label": lbl,
            "world_xyz": obj.xyz.tolist(),
            "radius_m": seed_rad,
            "frame_index": int(obs.ref.index),
            "phase": str(obs.ref.phase),
            "kind": "object",
        }
        cam_name = "wrist" if "wrist" in obj.views else next(iter(obj.views.keys()), None)
        if cam_name is not None:
            seed_entry["camera"] = cam_name
            seed_entry["bbox"] = tuple(int(v) for v in obj.views[cam_name])
        seeds.append(seed_entry)
    return seeds, snap, dists[tgt_i]


def _extract_target_entity(query_out: Any) -> dict[str, Any] | None:
    data = query_out.data if hasattr(query_out, "data") else query_out
    if not isinstance(data, dict):
        return None
    for group in ("entities", "unresolved"):
        for ent in data.get(group, []):
            if ent.get("label") == TARGET_LABEL:
                return ent
    return None


def is_valid_tabletop_target(ent: dict[str, Any] | None, support_z: float) -> bool:
    """Verify entity is freshly observed, actionable, and physically on the tabletop (not robot arm)."""
    if not ent:
        return False
    if ent.get("visibility") != "observed" or not ent.get("actionable", False):
        return False
    xyz = ent.get("xyz")
    if xyz is None:
        return False
    arr = np.asarray(xyz, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        return False
    return bool(support_z - 0.02 <= arr[2] <= support_z + 0.185)


def start_demo_tracking(
    ctx: Any,
    support_z: float,
    *,
    button_region: ButtonRegion | None = None,
    perc: Any | None = None,
) -> tuple[bool, DemoManipulation | None, int, dict[str, Any]]:
    """
    Start closed-population tracking from demonstration through live execution[0].
    - Propagates target XY step-by-step from manipulation frame to seeding frame.
    - Preserves cleanly bound sessions even if target is momentarily occluded at exec[0].
    - Guarantees SESSION_NAME is always started before returning (never crashes downstream).
    Returns (target_observed_now, manip, expected_object_count, diagnostics).
    """
    p = perc or build_scene_perception()
    demo_frames: list[Observation] = list(getattr(ctx, "demo_frames", ()) or ())
    manip = find_demo_manipulation(demo_frames, support_z)
    spec = build_tracker_spec()

    snap_exec0 = analyze_scene(
        ctx.current,
        p,
        support_z=support_z,
        button_region=button_region,
        exclude_button_like=(button_region is None),
    )
    expected_n = len(snap_exec0.objects)

    diag: dict[str, Any] = {"attempts": []}
    if not demo_frames or manip is None:
        ctx.trackers.start(SESSION_NAME, spec=spec, phase_continuity=True)
        return False, manip, expected_n, diag

    snap0 = analyze_scene(
        demo_frames[0],
        p,
        support_z=support_z,
        button_region=button_region,
        exclude_button_like=(button_region is None),
    )
    expected_n = max(expected_n, len(snap0.objects))

    # Remember the first cleanly-bound post-release seed config in case target is legitimately occluded at exec[0]
    best_bound_seeds: list[dict[str, Any]] | None = None

    for attempt_idx, seed_k in enumerate(manip.candidate_seed_indices):
        fr_seed = demo_frames[seed_k]
        if seed_k <= manip.grasp_idx:
            ref_xy = _propagate_target_xy(
                demo_frames, manip.grasp_idx, seed_k, manip.grasp_xy, p, support_z, button_region
            )
        else:
            ref_xy = _propagate_target_xy(
                demo_frames, manip.release_idx, seed_k, manip.release_xy, p, support_z, button_region
            )

        seeds, _, seed_dist = _build_seeds_at_frame(fr_seed, ref_xy, p, support_z, button_region)
        if not seeds or seed_dist > 0.085:
            diag["attempts"].append({"seed_k": seed_k, "reason": "no_match", "seed_dist": round(seed_dist, 4)})
            continue

        if SESSION_NAME in ctx.trackers.sessions():
            ctx.trackers.stop(SESSION_NAME)
        ctx.trackers.start(SESSION_NAME, spec=spec, seeds=seeds, phase_continuity=True)

        q = ctx.trackers.query(SESSION_NAME, labels=[TARGET_LABEL])
        tgt = _extract_target_entity(q)
        bound = bool(tgt is not None and tgt.get("last_seen_time_s") is not None)
        ok = is_valid_tabletop_target(tgt, support_z)
        diag["attempts"].append(
            {
                "attempt": attempt_idx,
                "seed_k": seed_k,
                "ref_index": int(fr_seed.ref.index),
                "n_seeds": len(seeds),
                "expected_n": expected_n,
                "seed_dist": round(seed_dist, 4),
                "bound": bound,
                "vis": tgt.get("visibility") if tgt else None,
                "ok": ok,
            }
        )
        if ok:
            return True, manip, max(expected_n, len(seeds)), diag
        if bound and best_bound_seeds is None and seed_k >= manip.release_idx:
            best_bound_seeds = seeds

    # Restore cleanly bound post-release session if later fallbacks failed to observe target
    if best_bound_seeds is not None:
        if SESSION_NAME in ctx.trackers.sessions():
            ctx.trackers.stop(SESSION_NAME)
        ctx.trackers.start(SESSION_NAME, spec=spec, seeds=best_bound_seeds, phase_continuity=True)
        return False, manip, max(expected_n, len(best_bound_seeds)), diag

    # Guarantee an active tracking session always exists before returning
    if SESSION_NAME not in ctx.trackers.sessions():
        ctx.trackers.start(SESSION_NAME, spec=spec, phase_continuity=True)

    return False, manip, expected_n, diag


def wait_until_settled(
    ctx: Any,
    support_z: float,
    *,
    max_ticks: int = 100,
    chunk_ticks: int = 5,
    disp_tol_m: float = 0.003,
    stable_checks: int = 2,
    button_region: ButtonRegion | None = None,
    perc: Any | None = None,
) -> dict[str, Any]:
    """
    Observe from the current vantage until the tracked target (and tabletop scene) settle.
    Never treats empty/blind frames as settled and respects finite step budgets.
    """
    p = perc or build_scene_perception()
    used = 0
    prev_tgt_xy: np.ndarray | None = None
    prev_all_xy: list[np.ndarray] | None = None
    stable_streak = 0

    while True:
        tgt = None
        if SESSION_NAME in ctx.trackers.sessions():
            q = ctx.trackers.query(SESSION_NAME)
            ents = q.data.get("entities", [])
            tgt = next((e for e in ents if e.get("label") == TARGET_LABEL), None)

        cur_tgt_xy = np.asarray(tgt["xyz"][:2], dtype=float) if is_valid_tabletop_target(tgt, support_z) else None
        snap = analyze_scene(
            ctx.current,
            p,
            support_z=support_z,
            button_region=button_region,
            exclude_button_like=(button_region is None),
        )
        cur_all_xy = [o.xyz[:2].copy() for o in snap.objects]

        tgt_moved = float("inf")
        if cur_tgt_xy is not None and prev_tgt_xy is not None:
            tgt_moved = float(np.linalg.norm(cur_tgt_xy - prev_tgt_xy))

        if prev_all_xy and cur_all_xy:
            scene_moved = max(
                min(float(np.linalg.norm(c - q_xy)) for q_xy in prev_all_xy) for c in cur_all_xy
            )
        else:
            scene_moved = float("inf")

        tracker_stat = bool(tgt.get("is_stationary")) if tgt else False
        if (
            cur_tgt_xy is not None
            and tgt_moved <= disp_tol_m
            and scene_moved <= disp_tol_m * 1.5
            and (tracker_stat or stable_streak >= 1)
        ):
            stable_streak += 1
        elif cur_tgt_xy is None and prev_all_xy and cur_all_xy and scene_moved <= disp_tol_m:
            stable_streak += 1
        else:
            stable_streak = 0

        if stable_streak >= stable_checks:
            return {"settled": True, "ticks": used, "tgt_moved": tgt_moved, "scene_moved": scene_moved}

        steps_left = getattr(ctx.current, "steps_left", None)
        remaining_budget = max_ticks - used
        if isinstance(steps_left, int) and steps_left > 0:
            remaining_budget = min(remaining_budget, max(0, steps_left - 60))
        if remaining_budget <= 0:
            return {"settled": False, "ticks": used, "tgt_moved": tgt_moved, "scene_moved": scene_moved}

        step_n = min(int(chunk_ticks), remaining_budget)
        prev_tgt_xy = cur_tgt_xy
        prev_all_xy = cur_all_xy
        ctx.hold(step_n, 1)
        used += step_n


def snapshot_distractors(
    obs: Observation,
    target_xy: Sequence[float],
    support_z: float,
    *,
    expected_total_objects: int | None = None,
    button_region: ButtonRegion | None = None,
    perc: Any | None = None,
) -> list[np.ndarray] | None:
    """
    Record live XY positions of all non-target tabletop objects prior to manipulation.
    Returns None if the full expected object population is not visible (preventing partial-FOV
    or stale-snapshot corruption during post-release conservation).
    """
    snap = analyze_scene(
        obs,
        perc,
        support_z=support_z,
        button_region=button_region,
        exclude_button_like=(button_region is None),
    )
    if expected_total_objects is not None and len(snap.objects) != expected_total_objects:
        return None
    ref = np.asarray(target_xy[:2], dtype=float)
    matched, _ = match_nearest_detection(ref, snap.objects, max_dist_m=0.045)
    if matched is None:
        return None
    return [o.xyz[:2].copy() for o in snap.objects if o is not matched]


def _tracked_distractors_stayed_stationary(
    ctx: Any,
    since_index: int | None,
    *,
    expected_distractors: int = 0,
    max_disp_m: float = 0.025,
) -> bool:
    """
    Fail-closed verification via tracker history that non-target tracks stayed stationary since pre-pick.
    Returns False if history cannot be verified (missing since_index, unseeded session, or lookup error).
    """
    if expected_distractors <= 0:
        return True
    if since_index is None or SESSION_NAME not in ctx.trackers.sessions():
        return False
    q = ctx.trackers.query(SESSION_NAME)
    checked = 0
    for ent in q.data.get("entities", []):
        lbl = str(ent.get("label", ""))
        if not lbl.startswith("d_"):
            continue
        try:
            hist = ctx.trackers.history(SESSION_NAME, target=ent["track_id"], since_index=since_index)
            data = hist.data if isinstance(hist.data, dict) else {}
            disp = data.get("total_displacement_m")
            if disp is None:
                disp = data.get("displacement_m")
            if disp is None or not np.isfinite(float(disp)):
                return False
            if float(disp) > max_disp_m:
                return False
            checked += 1
        except Exception:
            return False
    return checked > 0


def resolve_live_target(
    ctx: Any,
    support_z: float,
    *,
    distractors_before: Sequence[np.ndarray] | None = None,
    pre_pick_index: int | None = None,
    expected_total_objects: int | None = None,
    button_region: ButtonRegion | None = None,
    perc: Any | None = None,
) -> tuple[Detection | None, dict[str, Any]]:
    """
    Resolve the live tabletop target Detection:
    - Primary: freshly observed, actionable, tabletop-valid target from the MHT tracker
      (never overridden by static snapshots, preserving soundness under non-stationary swaps).
    - Occlusion recovery (only when tracker_det is None): strict full-population stationary-distractor
      conservation gated by fail-closed tracker non-target stationarity history.
    """
    p = perc or build_scene_perception()
    snap = analyze_scene(
        ctx.current,
        p,
        support_z=support_z,
        button_region=button_region,
        exclude_button_like=(button_region is None),
    )

    tgt = None
    if SESSION_NAME in ctx.trackers.sessions():
        q = ctx.trackers.query(SESSION_NAME, labels=[TARGET_LABEL])
        tgt = _extract_target_entity(q)
    tracker_valid = is_valid_tabletop_target(tgt, support_z)

    tracker_det: Detection | None = None
    tracker_match_d = float("inf")
    if tracker_valid and tgt is not None:
        tracker_det, tracker_match_d = match_nearest_detection(tgt["xyz"], snap.objects, max_dist_m=0.050)

    cons_det: Detection | None = None
    cons_err = float("inf")
    distractors_stationary = False
    if distractors_before is not None:
        distractors_stationary = _tracked_distractors_stayed_stationary(
            ctx,
            pre_pick_index,
            expected_distractors=len(distractors_before),
        )
        if distractors_stationary:
            cons_det, cons_err = match_stationary_conservation(
                distractors_before,
                snap.objects,
                expected_total_objects=expected_total_objects,
                max_stationary_err_m=0.022,
            )

    info: dict[str, Any] = {
        "tracker_valid": tracker_valid,
        "tracker_vis": tgt.get("visibility") if tgt else None,
        "tracker_match_d": round(tracker_match_d, 4) if np.isfinite(tracker_match_d) else None,
        "cons_found": cons_det is not None,
        "cons_err": round(cons_err, 4) if np.isfinite(cons_err) else None,
        "distractors_stationary": distractors_stationary,
        "source": "none",
    }

    if tracker_det is not None:
        if cons_det is not None and float(np.linalg.norm(tracker_det.xyz[:2] - cons_det.xyz[:2])) < 0.030:
            info["source"] = "tracker+conservation"
        else:
            info["source"] = "tracker_primary"
        return tracker_det, info

    if cons_det is not None:
        info["source"] = "conservation_recovery"
        _retag_target(ctx, cons_det)
        return cons_det, info

    return None, info


def select_best_live_fallback(
    ctx: Any,
    support_z: float,
    *,
    last_target_xy: Sequence[float] | None = None,
    button_region: ButtonRegion | None = None,
    perc: Any | None = None,
) -> tuple[Detection | None, dict[str, Any]]:
    """
    Last-resort MAP selection strictly over freshly observed live RGB-D tabletop Detections
    in ctx.current (never contacting predicted/occluded/ambiguous phantom coordinates).
    Invoked only after all non-destructive viewpoint probes have been exhausted to avoid
    zero-EV dead-end abstention when legal physical candidates exist on the table.
    """
    p = perc or build_scene_perception()
    snap = analyze_scene(
        ctx.current,
        p,
        support_z=support_z,
        button_region=button_region,
        exclude_button_like=(button_region is None),
    )
    if not snap.objects:
        return None, {"source": "fallback_empty"}

    # Collect currently observed, confidently-tracked distractor positions to prefer non-distractor live objects
    observed_distractors: list[np.ndarray] = []
    anchor_xy: np.ndarray | None = (
        np.asarray(last_target_xy[:2], dtype=float) if last_target_xy is not None else None
    )
    if SESSION_NAME in ctx.trackers.sessions():
        q = ctx.trackers.query(SESSION_NAME)
        for ent in q.data.get("entities", []):
            lbl = str(ent.get("label", ""))
            if lbl.startswith("d_") and is_valid_tabletop_target(ent, support_z):
                observed_distractors.append(np.asarray(ent["xyz"][:2], dtype=float))
        if anchor_xy is None:
            try:
                hist = ctx.trackers.history(SESSION_NAME, target=TARGET_LABEL)
                samples = hist.data.get("samples", []) if isinstance(hist.data, dict) else []
                for s in reversed(samples):
                    if s.get("visibility") == "observed" and s.get("xyz") is not None:
                        anchor_xy = np.asarray(s["xyz"][:2], dtype=float)
                        break
            except Exception:
                pass

    # Prefer live tabletop objects that do NOT coincide with an actively observed distractor
    non_distractors = [
        o
        for o in snap.objects
        if not any(float(np.linalg.norm(o.xyz[:2] - d_xy)) < 0.025 for d_xy in observed_distractors)
    ]
    pool = non_distractors if non_distractors else snap.objects
    if anchor_xy is not None:
        chosen = min(pool, key=lambda o: float(np.linalg.norm(o.xyz[:2] - anchor_xy)))
    else:
        chosen = pool[0]

    _retag_target(ctx, chosen)
    return chosen, {
        "source": "live_map_fallback",
        "pool_size": len(pool),
        "n_live_objects": len(snap.objects),
        "chosen_xyz": np.round(chosen.xyz, 3).tolist(),
    }


def _retag_target(ctx: Any, det: Detection) -> None:
    """Update tracker session's semantic seed for TARGET_LABEL on the live frame after conservation recovery."""
    if SESSION_NAME not in ctx.trackers.sessions():
        return
    try:
        ctx.trackers.tag(
            SESSION_NAME,
            seeds=[
                {
                    "seed_id": TARGET_LABEL,
                    "label": TARGET_LABEL,
                    "world_xyz": det.xyz.tolist(),
                    "frame_index": int(ctx.current.ref.index),
                    "phase": str(ctx.current.ref.phase),
                    "kind": "object",
                }
            ],
        )
    except Exception:
        pass
