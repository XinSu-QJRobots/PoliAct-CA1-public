"""Multi-object cross-phase cover tracking, noise-immune settling verification, and state conservation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np
from scipy.optimize import linear_sum_assignment

from poliact.contracts import Observation
import poliact.tracker as T

from .perception import (
    CoverDetection,
    RevealAnalysis,
    detect_live_covers,
    get_robot_model,
    point_in_occluders,
)


# Minimal, physics-grounded closed-population TrackerSpec for identical sliding square covers:
# - phase_continuity=True: continuous physical world across demonstration -> execution
# - class_equivalence=True: containers hiding the same color belong to the same equivalence class
# - pose_symmetry="se2_c4": square stepped covers have 4-fold (90 deg) horizontal symmetry
# - direction="forward": seeds anchored at cover-drop propagate causally into execution
# - coplanar_sigma=3.0: standard 3-sigma temporal/spatial tolerance so non-uniform subsampled
#   cadence (dt = 2x median cadence) never triggers false blackout resets or drops optical flow
# - birth_cost=8.0: closed physical population cannot vanish/respawn across occluder crossings
# - relocation_prior_ratio=2.0: unmanipulated covers slide continuously and do not teleport
COVER_TRACKER_SPEC: dict[str, Any] = {
    "preset": "closed_population_mht",
    "phase_continuity": True,
    "class_equivalence": True,
    "pose_symmetry": "se2_c4",
    "direction": "forward",
    "coplanar_sigma": 3.0,
    "birth_cost": 8.0,
    "relocation_prior_ratio": 2.0,
}


@dataclass
class TrackedCover:
    """Conserved physical state of a single seeded cover container."""

    track_id: str
    color: str
    cube_rgb: np.ndarray
    xyz: np.ndarray
    top_z: float
    source: str  # "tracker_observed" or "conservation_live"
    confidence: float
    lifted: bool = False


def measure_cover_centroid_motion(
    prev_covers: Sequence[CoverDetection],
    curr_covers: Sequence[CoverDetection],
    max_match_m: float = 0.08,
) -> tuple[float, bool]:
    """Return (max_xy_displacement_m, count_consistent) between two live cover snapshots.

    Operates on 3D object centroids (averaged over hundreds of pixels per cover), making it
    immune to depth/RGB sensor noise and lighting flicker while detecting even a single small
    low-contrast cover still sliding.
    """
    if not prev_covers and not curr_covers:
        return 0.0, True
    if not prev_covers or not curr_covers:
        return max_match_m, False
    a = np.array([c.xyz[:2] for c in prev_covers], float)
    b = np.array([c.xyz[:2] for c in curr_covers], float)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    assigned_dists = [float(cost[r, c]) for r, c in zip(rows, cols)]
    if not assigned_dists:
        return max_match_m, False
    max_disp = float(max(assigned_dists))
    count_ok = abs(len(prev_covers) - len(curr_covers)) <= 1
    if max_disp > max_match_m:
        return max_disp, False
    return max_disp, count_ok


def wait_until_covers_settled(
    ctx: Any,
    analysis: RevealAnalysis,
    *,
    window_ticks: int = 3,
    required_quiet_windows: int = 2,
    max_wait_ticks: int = 160,
) -> int:
    """Hold safely at the current observation pose until all visible cover centroids are stationary."""
    robot_model = get_robot_model(ctx)
    max_steps = int(getattr(ctx.current, "max_steps", 0) or 0)
    if max_steps > 0:
        max_wait_ticks = min(max_wait_ticks, max(18, int(0.30 * max_steps)))

    disp_thresh = max(0.0030, 0.045 * analysis.cover_width_m)
    prev_covers = detect_live_covers(
        ctx.current,
        analysis.support_z,
        analysis.table_xy_bounds,
        analysis.occluders,
        robot_model=robot_model,
        cover_height_m=analysis.cover_height_m,
        cover_width_m=analysis.cover_width_m,
    )

    quiet_windows = 0
    waited = 0
    while waited < max_wait_ticks:
        step = min(window_ticks, max_wait_ticks - waited)
        ctx.hold(step, 1)
        waited += step
        curr_covers = detect_live_covers(
            ctx.current,
            analysis.support_z,
            analysis.table_xy_bounds,
            analysis.occluders,
            robot_model=robot_model,
            cover_height_m=analysis.cover_height_m,
            cover_width_m=analysis.cover_width_m,
        )
        max_disp, count_ok = measure_cover_centroid_motion(prev_covers, curr_covers)
        if count_ok and max_disp <= disp_thresh:
            quiet_windows += 1
            if quiet_windows >= required_quiet_windows:
                break
        else:
            quiet_windows = 0
        prev_covers = curr_covers
    return waited


def build_cover_seeds(analysis: RevealAnalysis) -> list[T.EntitySeed]:
    """Create EntitySeeds anchored at the cover-drop frame from revealed dual-view cubes."""
    cover_mid_z = analysis.support_z + 0.5 * analysis.cover_height_m
    seed_r = float(np.clip(0.68 * analysis.cover_width_m, 0.032, 0.080))
    seeds: list[T.EntitySeed] = []
    for cube in analysis.cubes:
        seeds.append(
            T.EntitySeed(
                seed_id=cube.cube_id,
                label=cube.color,
                tags=(cube.color, cube.cube_id),
                world_xyz=(float(cube.xyz[0]), float(cube.xyz[1]), float(cover_mid_z)),
                radius_m=seed_r,
                frame_index=int(analysis.drop_index),
                phase="demonstration",
            )
        )
    return seeds


def _extract_entities(query_output: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize TrackingSkillPack.query output into (observed_dicts, unresolved_dicts)."""
    data = query_output.data if hasattr(query_output, "data") else query_output
    ents = data.get("entities", []) if isinstance(data, dict) else getattr(data, "entities", [])
    unres = data.get("unresolved", []) if isinstance(data, dict) else getattr(data, "unresolved", [])

    def _to_dict(e: Any) -> dict[str, Any]:
        if isinstance(e, dict):
            return e
        return {
            "track_id": e.track_id,
            "label": e.label,
            "tags": e.tags,
            "visibility": e.visibility,
            "actionable": e.actionable,
            "xyz": e.xyz,
            "size": e.size,
            "velocity_m_s": e.velocity_m_s,
            "is_stationary": e.is_stationary,
            "confidence": e.confidence,
            "last_seen_index": e.last_seen_index,
        }

    return [_to_dict(e) for e in ents], [_to_dict(e) for e in unres]


def _is_on_tabletop_cover(
    xyz: Sequence[float] | None,
    analysis: RevealAnalysis,
) -> bool:
    if xyz is None:
        return False
    p = np.asarray(xyz, float)
    if not np.isfinite(p).all():
        return False
    lo_xy, hi_xy = analysis.table_xy_bounds
    if not (lo_xy[0] - 0.04 <= p[0] <= hi_xy[0] + 0.04 and lo_xy[1] - 0.04 <= p[1] <= hi_xy[1] + 0.04):
        return False
    dz = float(p[2] - analysis.support_z)
    z_hi = max(0.11, 1.65 * analysis.cover_height_m, analysis.cover_height_m + 0.045)
    if dz < 0.005 or dz > z_hi:
        return False
    if analysis.occluders and bool(point_in_occluders(p.reshape(1, 3), analysis.occluders, pad_m=0.015)[0]):
        return False
    return True


def _reconcile_live_conservation(
    obs_ents: Sequence[dict[str, Any]],
    last_obs_by_tid: dict[str, np.ndarray],
    live_covers: Sequence[CoverDetection],
    analysis: RevealAnalysis,
) -> dict[str, TrackedCover]:
    """Bind observed tracker tracks and resolve any unresolved tracks via live closed-population conservation."""
    cube_by_tid = {c.cube_id: c for c in analysis.cubes}
    seeded_ids = set(cube_by_tid.keys())
    resolved: dict[str, TrackedCover] = {}
    claimed_live_idx: set[int] = set()
    snap_r = max(0.038, 0.62 * analysis.cover_width_m)
    top_lo = analysis.support_z + max(0.018, 0.50 * analysis.cover_height_m)
    top_hi = analysis.support_z + max(0.11, 1.65 * analysis.cover_height_m)

    for e in obs_ents:
        tid = str(e["track_id"])
        if tid not in seeded_ids:
            continue
        if e.get("visibility") != "observed" or not e.get("actionable", False):
            continue
        if not _is_on_tabletop_cover(e.get("xyz"), analysis):
            continue
        txyz = np.asarray(e["xyz"], float)
        top_z = float(txyz[2] + (0.5 * float(e["size"][2]) if e.get("size") is not None else 0.5 * analysis.cover_height_m))

        best_li = None
        best_ld = snap_r
        for li, lc in enumerate(live_covers):
            if li in claimed_live_idx:
                continue
            d = float(np.linalg.norm(lc.xyz[:2] - txyz[:2]))
            if d < best_ld:
                best_ld = d
                best_li = li
        if best_li is not None:
            claimed_live_idx.add(best_li)
            top_z = max(top_z, live_covers[best_li].top_z)

        cube = cube_by_tid[tid]
        resolved[tid] = TrackedCover(
            track_id=tid,
            color=cube.color,
            cube_rgb=cube.rgb.copy(),
            xyz=txyz,
            top_z=float(np.clip(top_z, top_lo, top_hi)),
            source="tracker_observed",
            confidence=float(e.get("confidence", 1.0)),
        )

    # Closed-population physical conservation for unresolved seeded tracks:
    # Always ground 3D targets strictly on live measured unassigned tabletop covers (never predicted xyz!)
    missing_tids = [tid for tid in cube_by_tid if tid not in resolved]
    unclaimed_live = [lc for li, lc in enumerate(live_covers) if li not in claimed_live_idx]

    if missing_tids and unclaimed_live:
        cost = np.zeros((len(missing_tids), len(unclaimed_live)), dtype=float)
        for i, tid in enumerate(missing_tids):
            ref_xyz = last_obs_by_tid.get(tid, cube_by_tid[tid].xyz)
            for j, lc in enumerate(unclaimed_live):
                cost[i, j] = float(np.linalg.norm(lc.xyz[:2] - ref_xyz[:2]))
        rows, cols = linear_sum_assignment(cost)
        unique_bijection = len(missing_tids) == 1 and len(unclaimed_live) == 1
        for r, c in zip(rows, cols):
            tid = missing_tids[int(r)]
            lc = unclaimed_live[int(c)]
            cube = cube_by_tid[tid]
            resolved[tid] = TrackedCover(
                track_id=tid,
                color=cube.color,
                cube_rgb=cube.rgb.copy(),
                xyz=lc.xyz.copy(),
                top_z=float(lc.top_z),
                source="conservation_live",
                confidence=0.85 if unique_bijection else 0.65,
            )

    return resolved


def track_and_resolve_covers(
    ctx: Any,
    analysis: RevealAnalysis,
    *,
    session_name: str = "covers",
    extra_settle_ticks: int = 20,
) -> tuple[dict[str, TrackedCover], dict[str, np.ndarray]]:
    """Run closed-population cross-phase tracker once covers settle and resolve all cover identities.

    Returns (resolved_covers, last_obs_by_tid) so the caller can perform an active overhead
    re-observation if any cover settled behind a static occluder out of initial view.
    """
    seeds = build_cover_seeds(analysis)
    if not seeds:
        return {}, {}

    spec = T.load_spec(COVER_TRACKER_SPEC)
    ctx.trackers.start(session_name, spec=spec, phase_continuity=True, seeds=seeds)
    last_obs_by_tid: dict[str, np.ndarray] = {}

    try:
        q = ctx.trackers.query(session_name)
        obs_ents, unres_ents = _extract_entities(q)

        seeded_ids = {c.cube_id for c in analysis.cubes}
        still_moving = False
        for e in obs_ents:
            if e["track_id"] in seeded_ids and e.get("velocity_m_s") is not None:
                speed = float(np.linalg.norm(np.asarray(e["velocity_m_s"], float)[:2]))
                if speed > 0.025 and e.get("is_stationary") is False:
                    still_moving = True
                    break
        if still_moving and extra_settle_ticks > 0:
            ctx.hold(min(extra_settle_ticks, 15), 1)
            q = ctx.trackers.query(session_name)
            obs_ents, unres_ents = _extract_entities(q)

        for e in unres_ents:
            tid = str(e["track_id"])
            if tid in seeded_ids:
                try:
                    h = ctx.trackers.history(session_name, target=tid)
                    samps = h.data.get("samples", []) if isinstance(h.data, dict) else []
                    obs_samps = [s for s in samps if s.get("visibility") == "observed" and s.get("xyz") is not None]
                    if obs_samps:
                        last_obs_by_tid[tid] = np.asarray(obs_samps[-1]["xyz"], float)
                except Exception:
                    pass
    finally:
        try:
            ctx.trackers.stop(session_name)
        except Exception:
            pass

    robot_model = get_robot_model(ctx)
    live_covers = detect_live_covers(
        ctx.current,
        analysis.support_z,
        analysis.table_xy_bounds,
        analysis.occluders,
        robot_model=robot_model,
        cover_height_m=analysis.cover_height_m,
        cover_width_m=analysis.cover_width_m,
    )
    resolved = _reconcile_live_conservation(obs_ents, last_obs_by_tid, live_covers, analysis)
    return resolved, last_obs_by_tid


def resolve_missing_from_live_view(
    ctx: Any,
    analysis: RevealAnalysis,
    covers: dict[str, TrackedCover],
    last_obs_by_tid: dict[str, np.ndarray],
) -> int:
    """After an active viewpoint shift, bind any newly revealed live covers to unresolved seeds."""
    cube_by_tid = {c.cube_id: c for c in analysis.cubes}
    missing_tids = [tid for tid in cube_by_tid if tid not in covers]
    if not missing_tids:
        return 0

    robot_model = get_robot_model(ctx)
    live = detect_live_covers(
        ctx.current,
        analysis.support_z,
        analysis.table_xy_bounds,
        analysis.occluders,
        robot_model=robot_model,
        cover_height_m=analysis.cover_height_m,
        cover_width_m=analysis.cover_width_m,
    )
    claim_r = max(0.040, 0.65 * analysis.cover_width_m)
    unclaimed: list[CoverDetection] = []
    for lc in live:
        if not any(float(np.linalg.norm(lc.xyz[:2] - c.xyz[:2])) < claim_r for c in covers.values()):
            unclaimed.append(lc)

    if not unclaimed:
        return 0

    cost = np.zeros((len(missing_tids), len(unclaimed)), dtype=float)
    for i, tid in enumerate(missing_tids):
        ref_xyz = last_obs_by_tid.get(tid, cube_by_tid[tid].xyz)
        for j, lc in enumerate(unclaimed):
            cost[i, j] = float(np.linalg.norm(lc.xyz[:2] - ref_xyz[:2]))
    rows, cols = linear_sum_assignment(cost)
    added = 0
    for r, c in zip(rows, cols):
        tid = missing_tids[int(r)]
        lc = unclaimed[int(c)]
        cube = cube_by_tid[tid]
        covers[tid] = TrackedCover(
            track_id=tid,
            color=cube.color,
            cube_rgb=cube.rgb.copy(),
            xyz=lc.xyz.copy(),
            top_z=float(lc.top_z),
            source="conservation_live",
            confidence=0.75,
        )
        added += 1
    return added


def refresh_cover_positions(
    ctx: Any,
    analysis: RevealAnalysis,
    covers: dict[str, TrackedCover],
    *,
    max_nudge_m: float | None = None,
) -> None:
    """Conserve cover positions across sequential picks if a lift/replace nudged or moved a cover."""
    if not covers:
        return
    if max_nudge_m is None:
        max_nudge_m = max(0.055, 0.90 * analysis.cover_width_m)

    robot_model = get_robot_model(ctx)
    live = detect_live_covers(
        ctx.current,
        analysis.support_z,
        analysis.table_xy_bounds,
        analysis.occluders,
        robot_model=robot_model,
        cover_height_m=analysis.cover_height_m,
        cover_width_m=analysis.cover_width_m,
    )
    if not live:
        return

    tids = list(covers.keys())
    cost = np.full((len(tids), len(live)), 1e3, dtype=float)
    for i, tid in enumerate(tids):
        for j, lc in enumerate(live):
            d = float(np.linalg.norm(covers[tid].xyz[:2] - lc.xyz[:2]))
            if d <= max_nudge_m:
                cost[i, j] = d

    rows, cols = linear_sum_assignment(cost)
    for r, c in zip(rows, cols):
        if cost[int(r), int(c)] <= max_nudge_m:
            tid = tids[int(r)]
            lc = live[int(c)]
            covers[tid].xyz = lc.xyz.copy()
            covers[tid].top_z = float(lc.top_z)
