"""Entrypoint for VideoUnmask task policy package."""

from __future__ import annotations

from typing import Any
import numpy as np

from poliact.contracts import EpisodeEnded
from poliact.runtime import EpisodeContext

from .instruction import ParsedInstruction, parse_instruction
from .manipulation import execute_unmask_target
from .scene_memory import CoverRecord, SceneMemory, build_scene_memory


ACTION_SPACE = "joint_servo"


def plan_target_sequence(
    parsed: ParsedInstruction,
    memory: SceneMemory,
    start_xy: np.ndarray,
) -> list[CoverRecord]:
    """Resolve ordered instruction groups against frozen scene memory.

    Within each same-color group, orders targets by greedy nearest-neighbor from current XY
    to minimize transit distance and collision exposure. Uses continuous posterior fallbacks
    (respecting cardinality) so chromaticity drift never causes silent empty skips.
    """
    plan: list[CoverRecord] = []
    used_ids: set[int] = set()
    cur_xy = np.asarray(start_xy, dtype=float).copy()

    for grp in parsed.groups:
        if grp.color == "any":
            excl = set(grp.excluded) | set(parsed.excluded_colors) | {"empty", "unknown"}
            candidates = [
                c for c in memory.covers if c.cover_id not in used_ids and c.color_est.color not in excl
            ]
        else:
            candidates = [
                c
                for c in memory.covers
                if c.cover_id not in used_ids and c.color_est.color == grp.color
            ]
            # Graceful fallback under chromaticity drift: collect all strong posterior matches
            # (or MAP best remaining non-empty cover if exact match absent).
            if not candidates:
                scored = [
                    (float(c.color_est.scores.get(grp.color, 0.0)), c)
                    for c in memory.covers
                    if c.cover_id not in used_ids and c.color_est.color != "empty"
                ]
                scored.sort(key=lambda pair: -pair[0])
                strong = [c for sc, c in scored if sc >= 0.25]
                if strong:
                    candidates = strong
                elif scored:
                    candidates = [scored[0][1]]

        if not candidates:
            continue

        remaining = list(candidates)
        ordered: list[CoverRecord] = []
        while remaining:
            nxt = min(remaining, key=lambda c: float(np.linalg.norm(c.xy - cur_xy)))
            ordered.append(nxt)
            remaining.remove(nxt)
            cur_xy = nxt.xy.copy()
            if grp.count is not None and len(ordered) >= grp.count:
                break

        for c in ordered:
            used_ids.add(c.cover_id)
            plan.append(c)

    return plan


def _rank_recovery_candidates(
    parsed: ParsedInstruction,
    memory: SceneMemory,
    attempted_ids: set[int],
    cur_xy: np.ndarray,
) -> list[CoverRecord]:
    """Rank remaining un-attempted legal covers by highest posterior relevance for recovery."""
    excl = set(parsed.excluded_colors)
    req_colors = [g.color for g in parsed.groups if g.color != "any"]
    remaining = [
        c for c in memory.covers if c.cover_id not in attempted_ids and c.color_est.color not in excl
    ]

    def _key(c: CoverRecord) -> tuple[int, float, float]:
        is_non_empty = 1 if c.color_est.color != "empty" else 0
        if req_colors:
            best_prob = max(float(c.color_est.scores.get(col, 0.0)) for col in req_colors)
        else:
            best_prob = float(c.color_est.confidence)
        dist = float(np.linalg.norm(c.xy - cur_xy))
        return (-is_non_empty, -best_prob, dist)

    remaining.sort(key=_key)
    return remaining


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    """Execute one VideoUnmask episode from live observations and conditioning video."""
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()

    goal = ctx.current.goal or (ctx.demo_frames[0].goal if ctx.demo_frames else "")
    parsed = parse_instruction(goal)
    memory = build_scene_memory(ctx.demo_frames, ctx.current, ctx.perception)
    plan = plan_target_sequence(parsed, memory, ctx.current.tcp[:2])

    ctx.log(
        "videounmask_plan",
        goal=goal,
        parsed_groups=[(g.color, g.select_all, g.count) for g in parsed.groups],
        z_table=memory.z_table,
        cover_height_m=memory.cover_height_m,
        n_obstacles=len(memory.obstacles),
        n_covers=len(memory.covers),
        cover_colors=[(c.cover_id, c.color_est.color, round(c.color_est.confidence, 2)) for c in memory.covers],
        plan=[(c.cover_id, c.color_est.color, np.round(c.xy, 3).tolist()) for c in plan],
    )

    completed_ids: list[int] = []
    failed_planned: list[CoverRecord] = []
    attempted_ids: set[int] = set()

    try:
        for idx, cover in enumerate(plan):
            if ctx.current.terminal:
                break
            attempted_ids.add(cover.cover_id)
            is_final = idx == len(plan) - 1
            ok = execute_unmask_target(ctx, cover, memory, is_final=is_final)
            if ok:
                completed_ids.append(cover.cover_id)
            else:
                failed_planned.append(cover)

        # Bounded non-destructive recovery if episode is still ongoing with remaining step budget
        if not ctx.current.terminal:
            # 1. Retry any planned target that did not complete cleanly
            for idx_f, cover in enumerate(failed_planned):
                if ctx.current.terminal or (ctx.current.max_steps > 0 and ctx.current.steps_left < 20):
                    break
                is_last_retry = idx_f == len(failed_planned) - 1
                if execute_unmask_target(ctx, cover, memory, is_final=is_last_retry, max_attempts=2):
                    completed_ids.append(cover.cover_id)

            # 2. If still not terminal, attempt highest-posterior (MAP) remaining legal candidates
            recovery_pool = _rank_recovery_candidates(parsed, memory, attempted_ids, ctx.current.tcp[:2])
            for cover in recovery_pool[:4]:
                if ctx.current.terminal or (ctx.current.max_steps > 0 and ctx.current.steps_left < 25):
                    break
                attempted_ids.add(cover.cover_id)
                if execute_unmask_target(ctx, cover, memory, is_final=True, max_attempts=2):
                    completed_ids.append(cover.cover_id)
    except EpisodeEnded:
        pass

    return {
        "summary": ctx.summary(),
        "completed_cover_ids": completed_ids,
        "planned_count": len(plan),
    }
