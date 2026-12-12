"""Task policy package entrypoint for ButtonUnmaskSwap."""

from __future__ import annotations

from typing import Any

from poliact.contracts import EpisodeEnded
from poliact.runtime import EpisodeContext

from .colors import match_targets_to_cubes
from .instruction import parse_instruction
from .manipulation import lift_target_cover, press_required_buttons
from .scene_init import discover_initial_scene
from .tracker import TopBossClosedTracker

ACTION_SPACE = "joint_servo"


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()

    parsed = parse_instruction(ctx.current.goal)
    initial_tcp = ctx.current.tcp.copy()

    # Frame-0 multi-view scene discovery before any arm motion (with brief re-observation if incomplete)
    scene = discover_initial_scene(
        ctx.current,
        ctx.perception,
        expected_buttons=parsed.required_buttons,
    )
    if (len(scene.buttons) < parsed.required_buttons or len(scene.cubes) < len(parsed.target_colors)):
        try:
            ctx.hold(1, 1)
            scene2 = discover_initial_scene(
                ctx.current,
                ctx.perception,
                expected_buttons=parsed.required_buttons,
            )
            if (len(scene2.buttons), len(scene2.cubes)) > (len(scene.buttons), len(scene.cubes)):
                scene = scene2
        except EpisodeEnded:
            return {"summary": ctx.summary()}

    target_indices = match_targets_to_cubes(
        parsed.target_colors,
        [c.rgb for c in scene.cubes],
    )
    if not target_indices and parsed.excluded_colors:
        excluded_set = set(parsed.excluded_colors)
        target_indices = [i for i, c in enumerate(scene.cubes) if c.color not in excluded_set]

    tracker = TopBossClosedTracker(scene)
    tracker.ingest(ctx.current)
    unsub = ctx.register_observer(tracker.ingest)

    ctx.log(
        "scene_init",
        goal=parsed.raw,
        required_buttons=parsed.required_buttons,
        target_colors=list(parsed.target_colors),
        detected_buttons=len(scene.buttons),
        detected_cubes=len(scene.cubes),
        cube_colors=[c.color for c in scene.cubes],
        target_indices=target_indices,
        support_z=round(scene.support_z, 4),
    )

    try:
        # Phase 1: Dual-button prerequisite (must register before step 180)
        pressed = press_required_buttons(
            ctx,
            scene.buttons,
            parsed.required_buttons,
            tracker,
            initial_tcp=initial_tcp,
        )
        ctx.log(
            "buttons_done",
            pressed=pressed,
            step=ctx.current.ref.step,
            covers_dropped=tracker.covers_dropped,
            cover_top_h=round(tracker.cover_top_h, 4),
            boss_w=round(tracker.boss_w, 4),
            shoulder_h=round(tracker.shoulder_h, 4),
        )

        # Phase 2: Ordered stepped-cover lifting & replacement
        total_targets = len(target_indices)
        allow_settle_wait = True
        completed: set[int] = set()
        for pos_i, cube_idx in enumerate(target_indices):
            is_final = (pos_i == total_targets - 1)
            ok, settled, lifted_idx = lift_target_cover(
                ctx,
                tracker,
                cube_idx,
                is_final=is_final,
                initial_tcp=initial_tcp,
                remaining_targets=total_targets - pos_i,
                allow_settle_wait=allow_settle_wait,
                completed_indices=completed,
            )
            if ok:
                completed.add(lifted_idx)
            if not settled:
                allow_settle_wait = False
            ctx.log(
                "target_step",
                order_index=pos_i,
                cube_idx=cube_idx,
                lifted_idx=lifted_idx,
                color=parsed.target_colors[pos_i] if pos_i < len(parsed.target_colors) else "unknown",
                is_final=is_final,
                ok=ok,
                settled=settled,
                step=ctx.current.ref.step,
            )
            if not ok:
                break
    except EpisodeEnded:
        pass
    finally:
        unsub()

    return {"summary": ctx.summary()}
