"""Policy entrypoint for VideoUnmaskSwap."""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np

from poliact.contracts import ActionRejected, EpisodeEnded
from poliact.perception.geometry import top_down
from poliact.runtime import EpisodeContext

from .instruction import TargetStage, parse_instruction
from .manipulation import move_with_clearance, operate_cover
from .perception import (
    RevealAnalysis,
    analyze_demonstration,
    continuous_color_distance,
    detect_live_covers,
    get_robot_model,
)
from .tracking import (
    TrackedCover,
    refresh_cover_positions,
    resolve_missing_from_live_view,
    track_and_resolve_covers,
    wait_until_covers_settled,
)

ACTION_SPACE = "joint_servo"


def _select_stage_targets(
    stage: TargetStage,
    covers: dict[str, TrackedCover],
    current_xy: np.ndarray,
    reserved_colors: set[str],
) -> list[TrackedCover]:
    """Select remaining unlifted covers for the current instruction stage.

    Uses exact discrete color matches first, with continuous perceptual HSV similarity fallback
    under chromatic/lighting drift so a drifted color label never causes a 0-attempt silent abort.
    """
    available = [c for c in covers.values() if not c.lifted]
    if not available:
        return []

    if stage.scope == "complement" or stage.color == "*":
        cands = [c for c in available if c.color not in stage.excluded]
        cands.sort(key=lambda c: (-round(c.confidence, 2), float(np.linalg.norm(c.xyz[:2] - current_xy))))
        return cands

    # 1. Exact discrete color matches
    exact = [c for c in available if c.color == stage.color]
    if exact:
        exact.sort(key=lambda c: (-round(c.confidence, 2), float(np.linalg.norm(c.xyz[:2] - current_xy))))
        if stage.scope == "all":
            return exact
        limit = int(stage.count) if stage.count is not None else 1
        return exact[: max(1, limit)]

    # 2. Continuous chromatic fallback when lighting/white-balance drift shifted discrete color_name
    unreserved = [c for c in available if c.color not in reserved_colors]
    pool = unreserved if unreserved else available
    scored = sorted(
        pool,
        key=lambda c: (
            continuous_color_distance(c.cube_rgb, stage.color),
            float(np.linalg.norm(c.xyz[:2] - current_xy)),
        ),
    )
    if not scored:
        return []
    best_dist = continuous_color_distance(scored[0].cube_rgb, stage.color)
    if stage.scope == "all":
        return [c for c in scored if continuous_color_distance(c.cube_rgb, stage.color) <= best_dist + 0.18]
    limit = int(stage.count) if stage.count is not None else 1
    return scored[: max(1, limit)]


def _active_reobserve_missing(
    ctx: Any,
    analysis: RevealAnalysis,
    covers: dict[str, TrackedCover],
    last_obs_by_tid: dict[str, np.ndarray],
) -> None:
    """Shift overhead wrist vantage (up to 2 locations) if any seeded cover settled behind an occluder."""
    missing = [c for c in analysis.cubes if c.cube_id not in covers]
    if not missing:
        return
    max_occ_z = max((float(o.hi[2]) for o in analysis.occluders), default=0.0)
    vantage_z = float(np.clip(max(0.32, max_occ_z + 0.08), 0.30, 0.46))

    vantages: list[np.ndarray] = []
    for mc in missing[:2]:
        vantages.append(last_obs_by_tid.get(mc.cube_id, analysis.table_center_xy)[:2])
    for ref_xy in vantages:
        if len(covers) >= len(analysis.cubes):
            break
        try:
            move_with_clearance(
                ctx,
                ref_xy,
                vantage_z,
                analysis,
                gripper=1,
                rpy=top_down(float(ctx.current.tcp[5])),
            )
            ctx.hold(3, 1)
            resolve_missing_from_live_view(ctx, analysis, covers, last_obs_by_tid)
        except ActionRejected:
            continue


def _populate_live_fallback_covers(
    ctx: Any,
    analysis: RevealAnalysis,
    covers: dict[str, TrackedCover],
) -> int:
    """Add any live measured tabletop covers not currently in `covers` so no visible cover is ignored."""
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
    claim_r = max(0.042, 0.65 * analysis.cover_width_m)
    added = 0
    for idx, lc in enumerate(live):
        if any(float(np.linalg.norm(lc.xyz[:2] - c.xyz[:2])) < claim_r for c in covers.values()):
            continue
        tid = f"live_fallback_{len(covers)}_{idx}"
        covers[tid] = TrackedCover(
            track_id=tid,
            color="unknown",
            cube_rgb=np.array([128.0, 128.0, 128.0], dtype=float),
            xyz=lc.xyz.copy(),
            top_z=float(lc.top_z),
            source="live_fallback",
            confidence=0.35,
        )
        added += 1
    return added


def _build_execution_plan(
    stages: Sequence[TargetStage],
    covers: dict[str, TrackedCover],
    start_xy: np.ndarray,
) -> list[tuple[int, TrackedCover]]:
    """Assemble ordered (stage_idx, cover) list across stages with continuous chromatic drift resilience."""
    exact_colors_present = {c.color for c in covers.values() if not c.lifted}
    stage_colors = {s.color for s in stages if s.color != "*"}

    plan: list[tuple[int, TrackedCover]] = []
    sim_xy = start_xy.copy()
    planned_ids: set[str] = set()
    for stage_idx, stage in enumerate(stages):
        future_exact = {
            s.color for s in stages[stage_idx + 1 :] if s.color != "*" and s.color in exact_colors_present
        }
        available = {tid: c for tid, c in covers.items() if tid not in planned_ids}
        picked = _select_stage_targets(stage, available, sim_xy, future_exact | (stage_colors - {stage.color}))
        for c in picked:
            plan.append((stage_idx, c))
            planned_ids.add(c.track_id)
            sim_xy = c.xyz[:2]
    return plan


def _steps_remaining(ctx: Any) -> int:
    max_steps = int(getattr(ctx.current, "max_steps", 0) or 0)
    if max_steps <= 0:
        return 500
    return max(0, max_steps - int(ctx.current.ref.step))


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    """Run one VideoUnmaskSwap episode end-to-end."""
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()

    stages = parse_instruction(ctx.current.goal)
    analysis = analyze_demonstration(ctx, ctx.demo_frames, ctx.current)
    ctx.log(
        "reveal_analysis",
        goal=ctx.current.goal,
        stages=[(s.color, s.scope, s.count, s.excluded) for s in stages],
        n_cubes=len(analysis.cubes),
        cube_colors=[c.color for c in analysis.cubes],
        reveal_span=(analysis.reveal_indices[0], analysis.reveal_indices[-1]) if analysis.reveal_indices else None,
        drop_index=analysis.drop_index,
        cover_h=round(analysis.cover_height_m, 4),
        cover_w=round(analysis.cover_width_m, 4),
        n_occluders=len(analysis.occluders),
    )

    try:
        # 1. Wait until all visible cover centroids settle using noise-immune 3D centroid tracking
        waited = wait_until_covers_settled(ctx, analysis)
        covers, last_obs_by_tid = track_and_resolve_covers(ctx, analysis)

        # 2. Active overhead re-observation if any seeded cover settled behind an occluder
        if len(covers) < len(analysis.cubes):
            _active_reobserve_missing(ctx, analysis, covers, last_obs_by_tid)

        # 3. Live-cover fallback if reveal/tracking yielded 0 covers while physical covers sit on the table
        if not covers:
            _populate_live_fallback_covers(ctx, analysis, covers)

        # 4. Instruction fallback if out-of-vocabulary wording returned [] while live covers exist
        if not stages and covers:
            stages = [TargetStage(color="*", scope="complement", count=None, excluded=(), raw_clause=ctx.current.goal)]

        ctx.log(
            "tracking_resolved",
            waited_ticks=waited,
            n_resolved=len(covers),
            sources={tid: c.source for tid, c in covers.items()},
        )

        # 5. Build ordered execution plan
        plan = _build_execution_plan(stages, covers, np.asarray(ctx.current.tcp[:2], float))

        # 6. Execute ordered lifts/replacements with strict stage-order conservation
        earlier_stage_failed = False
        for idx, (stage_idx, target) in enumerate(plan):
            is_final = idx == (len(plan) - 1)
            neighbors = [other.xyz[:2] for tid, other in covers.items() if tid != target.track_id]
            ok = operate_cover(
                ctx,
                target,
                analysis,
                neighbors,
                is_final=is_final,
            )
            if not ok:
                refresh_cover_positions(ctx, analysis, covers)
                neighbors = [other.xyz[:2] for tid, other in covers.items() if tid != target.track_id]
                ok = operate_cover(
                    ctx,
                    target,
                    analysis,
                    neighbors,
                    is_final=is_final,
                    max_retries=1,
                )
            if not ok:
                # If an unlifted alternative exists for this EXACT same stage (e.g., same color under "one"),
                # try it before conceding the stage; never skip ahead to a later stage out of order.
                cur_stage = stages[stage_idx]
                same_stage_alts = [
                    c for c in covers.values()
                    if not c.lifted and c.track_id != target.track_id and c.color == cur_stage.color
                ]
                recovered_stage = False
                for alt in same_stage_alts:
                    neighbors = [other.xyz[:2] for tid, other in covers.items() if tid != alt.track_id]
                    if operate_cover(ctx, alt, analysis, neighbors, is_final=is_final, max_retries=1):
                        recovered_stage = True
                        break
                if not recovered_stage:
                    if not is_final:
                        earlier_stage_failed = True
                    break
            if not is_final:
                wait_until_covers_settled(ctx, analysis, window_ticks=2, required_quiet_windows=1, max_wait_ticks=12)
                refresh_cover_positions(ctx, analysis, covers)

        # 7. Bounded non-terminal final-stage recovery: ONLY when all earlier stages succeeded
        # (never lifting a later stage out of order after an earlier stage failure!)
        if stages and not earlier_stage_failed and getattr(ctx.current, "terminal", None) is None:
            final_stage = stages[-1]
            while getattr(ctx.current, "terminal", None) is None and _steps_remaining(ctx) >= 25:
                refresh_cover_positions(ctx, analysis, covers)
                _populate_live_fallback_covers(ctx, analysis, covers)
                extra_cands = _select_stage_targets(
                    TargetStage(
                        color=final_stage.color,
                        scope="one" if final_stage.scope != "complement" else "complement",
                        count=1,
                        excluded=final_stage.excluded,
                    ),
                    covers,
                    np.asarray(ctx.current.tcp[:2], float),
                    set(),
                )
                if not extra_cands:
                    break
                cand = extra_cands[0]
                neighbors = [other.xyz[:2] for tid, other in covers.items() if tid != cand.track_id]
                ok = operate_cover(ctx, cand, analysis, neighbors, is_final=True, max_retries=1)
                # Ensure cand is marked attempted so recovery always terminates cleanly over finite candidates
                cand.lifted = True
                if not ok and _steps_remaining(ctx) < 40:
                    break

    except EpisodeEnded:
        pass

    return {"summary": ctx.summary()}
