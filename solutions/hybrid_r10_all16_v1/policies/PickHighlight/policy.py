"""Entrypoint for the PickHighlight policy package."""

from __future__ import annotations

from typing import Any

import numpy as np

from poliact.contracts import EpisodeEnded
from poliact.runtime import EpisodeContext
from poliact.tracker import EntitySeed

from .control_flow import (
    TrackerQueryCache,
    intercept_and_return_target,
    lift_to_transit_clearance,
    pick_and_return_target,
    press_button,
    return_to_vantage,
    wait_and_select_target,
)
from .scene import (
    HighlightAccumulator,
    analyze_initial_scene,
    locate_button,
    measure_tabletop_motion_m,
    parse_instruction,
)
from .spec import PolicyConfig, block_stationary_speed_m_s, build_blocks_spec

ACTION_SPACE = "joint_servo"


def _observe_highlight_and_initial_motion(
    ctx: EpisodeContext,
    scene: Any,
    cfg: PolicyConfig,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Stay at clear home vantage to capture full highlight cue(s) and let initial motion settle."""
    f0 = ctx.current
    hl_acc = HighlightAccumulator(f0, scene, cfg)

    ticks = 0
    while ticks < cfg.max_wait_for_highlight_ticks + cfg.max_highlight_active_ticks:
        ctx.hold(1, 1)
        ticks += 1
        hl_acc.update(ctx.current)

        if hl_acc.ever_seen_highlight:
            if hl_acc.motion_started:
                break
            if hl_acc.off_streak >= cfg.highlight_off_confirm_ticks:
                break
            if hl_acc.active_frames >= cfg.max_highlight_active_ticks:
                break
        elif ticks >= cfg.max_wait_for_highlight_ticks:
            break

    target_indices, hl_diag = hl_acc.classify_targets(fallback_obs=f0)

    # Wait cleanly at clear home vantage if immediate post-highlight rearrangement starts,
    # using noise-immune centroid displacement so static scenes exit quickly.
    s_block = max(scene.median_block_size_m, 0.020)
    move_thr = max(0.0045, 0.10 * s_block)
    motion_seen = hl_acc.motion_started
    quiet_streak = 0
    wait_ticks = 0
    prev_obs = ctx.current
    while wait_ticks < cfg.max_initial_settle_ticks:
        ctx.hold(1, 1)
        wait_ticks += 1
        mv_m = measure_tabletop_motion_m(prev_obs, ctx.current, scene)
        prev_obs = ctx.current
        if mv_m >= move_thr:
            motion_seen = True
            quiet_streak = 0
        else:
            quiet_streak += 1

        if motion_seen and quiet_streak >= cfg.settle_confirm_ticks:
            break
        if not motion_seen and wait_ticks >= 6:
            break

    return target_indices, hl_diag


def _start_block_tracker(
    ctx: EpisodeContext,
    scene: Any,
    target_indices: list[int],
    first_obs: Any,
) -> tuple[list[str], float]:
    """Start the closed-population block tracker (excluding the static button)."""
    blocks_spec = build_blocks_spec()
    stationary_speed = block_stationary_speed_m_s(blocks_spec)
    tgt_set = set(target_indices)
    seed_r = max(0.022, 0.72 * scene.median_block_size_m)

    seeds: list[EntitySeed] = []
    target_labels: list[str] = []
    for blk in scene.blocks:
        is_tgt = blk.index in tgt_set
        label = f"target_{blk.index}" if is_tgt else f"distractor_{blk.index}"
        if is_tgt:
            target_labels.append(label)
        seeds.append(
            EntitySeed(
                seed_id=f"blk_{blk.index}",
                label=label,
                world_xyz=(float(blk.xyz[0]), float(blk.xyz[1]), float(blk.xyz[2])),
                radius_m=float(seed_r),
                frame_index=int(first_obs.ref.index),
                phase=str(first_obs.ref.phase),
            )
        )

    ctx.trackers.start(
        "blocks",
        spec=blocks_spec,
        seeds=seeds,
        phase_continuity=False,
        stationary_speed_m_s=stationary_speed,
    )
    return target_labels, stationary_speed


def _ensure_button_target(ctx: EpisodeContext, scene: Any, home_tcp: np.ndarray, cfg: PolicyConfig) -> dict[str, Any] | None:
    """Return known button target or attempt live re-localization from clear vantage if missing."""
    if scene.button_target is not None:
        return scene.button_target
    return_to_vantage(ctx, home_tcp, scene, cfg)
    btn_target, btn_det = locate_button(ctx.current, ctx.perception, scene.support)
    if btn_target is not None:
        scene.button_target = btn_target
        scene.button_detection = btn_det
    return scene.button_target


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    """Run one complete PickHighlight episode with closed-loop tracking and verified picks."""
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    cfg = PolicyConfig()
    qcache = TrackerQueryCache()

    first_obs = ctx.current
    home_tcp = np.asarray(first_obs.tcp, dtype=np.float64).copy()
    intent = parse_instruction(first_obs.goal)
    scene = analyze_initial_scene(first_obs, ctx.perception)

    target_labels: list[str] = []
    completed_labels: list[str] = []
    attempt_counts: dict[str, int] = {}

    try:
        # Stage A: Observe full highlight window & initial motion burst from clear home vantage.
        target_indices, hl_diag = _observe_highlight_and_initial_motion(ctx, scene, cfg)
        ctx.log(
            "highlight_classification",
            n_blocks=len(scene.blocks),
            n_targets=len(target_indices),
            target_indices=target_indices,
            diagnostics=hl_diag,
        )

        # Stage B: Start closed-population multi-object tracker across all buffered frames.
        target_labels, stationary_speed = _start_block_tracker(ctx, scene, target_indices, first_obs)

        # Stage C: Initial button press (with live re-localization fallback), then lift to compact clearance.
        if intent.press_start:
            btn = _ensure_button_target(ctx, scene, home_tcp, cfg)
            if btn is not None:
                press_button(ctx, btn, scene, role="start")
                lift_to_transit_clearance(ctx, scene, cfg)

        # Stage D: Non-destructive pick-and-return loop conserving all unpicked targets.
        remaining = list(target_labels) if intent.pick_highlighted else []
        last_failed_label: str | None = None
        consecutive_empty = 0
        max_total_iters = max(14, len(target_labels) * 8)

        for _ in range(max_total_iters):
            if not remaining:
                break
            if ctx.current.max_steps and intent.press_stop:
                if ctx.current.steps_left <= cfg.step_reserve_final_button:
                    break

            chosen, mode, other_xys = wait_and_select_target(
                ctx,
                scene,
                remaining,
                attempt_counts,
                stationary_speed,
                cfg,
                home_tcp=home_tcp,
                qcache=qcache,
                last_failed_label=last_failed_label,
                allow_tight_neighbor=False,
                allow_moving_intercept=False,
            )

            if chosen is None:
                consecutive_empty += 1
                return_to_vantage(ctx, home_tcp, scene, cfg)
                ctx.hold(4, 1)
                # Escalate smoothly to tight-neighbor aligned-yaw, moving intercept, and finally
                # highest-clearance MAP observed fallback rather than abandoning legal observed targets!
                chosen, mode, other_xys = wait_and_select_target(
                    ctx,
                    scene,
                    remaining,
                    attempt_counts,
                    stationary_speed,
                    cfg,
                    home_tcp=home_tcp,
                    qcache=qcache,
                    last_failed_label=last_failed_label,
                    allow_tight_neighbor=True,
                    allow_moving_intercept=(consecutive_empty >= 2),
                    allow_any_observed_fallback=(consecutive_empty >= 3),
                )
                if chosen is None:
                    has_headroom = (not ctx.current.max_steps) or (
                        ctx.current.steps_left > cfg.step_reserve_final_button + 60
                    )
                    if consecutive_empty >= 3 and not has_headroom:
                        break
                    if consecutive_empty >= 8:
                        break
                    continue

            consecutive_empty = 0
            if mode in ("moving_intercept", "map_intercept"):
                status, reason = intercept_and_return_target(
                    ctx,
                    scene,
                    chosen,
                    cfg,
                    qcache=qcache,
                    allow_tight_neighbor=True,
                    enforce_neighbor_conflict=(mode != "map_intercept"),
                )
            else:
                status, reason = pick_and_return_target(
                    ctx,
                    scene,
                    chosen,
                    other_xys,
                    stationary_speed,
                    cfg,
                    qcache=qcache,
                    allow_tight_neighbor=(mode in ("tight_static", "map_static")),
                    enforce_neighbor_conflict=(mode != "map_static"),
                )

            ctx.log(
                "pick_attempt",
                label=chosen.label,
                track_id=chosen.track_id,
                mode=mode,
                status=status,
                reason=reason,
            )
            if status == "picked":
                if chosen.label in remaining:
                    remaining.remove(chosen.label)
                completed_labels.append(chosen.label)
                last_failed_label = None
            else:
                attempt_counts[chosen.label] = attempt_counts.get(chosen.label, 0) + 1
                last_failed_label = chosen.label

            if remaining:
                lift_to_transit_clearance(ctx, scene, cfg)

        # Release tracking session before final stop press to save per-step compute cleanly.
        try:
            ctx.trackers.stop_all()
        except Exception:
            pass

        # Stage E: Final button press to stop (with live re-localization fallback & distinct role).
        if intent.press_stop:
            btn = _ensure_button_target(ctx, scene, home_tcp, cfg)
            if btn is not None:
                press_button(ctx, btn, scene, role="stop")

    except EpisodeEnded:
        pass

    return {
        "summary": ctx.summary(),
        "targets_detected": len(target_labels),
        "targets_picked": len(completed_labels),
        "completed_labels": list(completed_labels),
    }
