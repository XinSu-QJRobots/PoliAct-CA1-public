"""Entrypoint policy for VideoPlaceButton."""

from __future__ import annotations

from typing import Any

from poliact.contracts import ActionRejected, EpisodeEnded, UncertainAction
from poliact.runtime import EpisodeContext

from .demo_analyzer import analyze_demonstration
from .executor import execute_pick_and_place
from .intent import parse_goal
from .ring_tracker import start_and_resolve_target_ring

ACTION_SPACE = "joint_servo"


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    """Solve a temporal-anchor target placement episode from RGB-D demo and live execution."""
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)

    goal_text = ctx.current.goal or (ctx.demo_frames[0].goal if ctx.demo_frames else "")
    intent = parse_goal(goal_text)
    ctx.log(
        "intent",
        place_color=intent.place_color,
        demo_color=intent.demo_color,
        relation=intent.relation,
        ordinal=intent.ordinal,
        button_ordinal=intent.button_ordinal,
    )

    # 1. Analyze demonstration events (button press anchor + colored cube placements on rings).
    analysis = analyze_demonstration(ctx.perception, ctx.demo_frames, ctx.current, intent)
    ctx.log("demo_analysis", **analysis.diagnostics)

    # 2. Start LIVE planar tracking on ctx.trackers and resolve/tag the target ring track_id.
    resolution = start_and_resolve_target_ring(
        ctx,
        analysis.target_event,
        support_z=analysis.support_z,
        ring_diameter_m=analysis.ring_diameter_m,
    )
    ctx.log("ring_resolution", **resolution.diagnostics)

    if resolution.track_id is None:
        return {
            "status": "target_ring_unresolved",
            "intent": intent.__dict__,
            "analysis": analysis.diagnostics,
            "resolution": resolution.diagnostics,
            "summary": ctx.summary(),
        }

    # 3. Execute verified pick-and-place with live target re-grounding and upward retreat.
    ref_rgb = (
        analysis.target_event.cube_rgb
        if (analysis.target_event is not None and intent.place_color == intent.demo_color)
        else None
    )
    try:
        exec_outcome = execute_pick_and_place(
            ctx,
            target_color=intent.place_color,
            ring_session_name=resolution.session_name,
            target_track_id=resolution.track_id,
            ring_diameter_m=resolution.ring_diameter_m,
            support_z=analysis.support_z,
            excluded_button_xys=analysis.button_xys,
            reference_rgb=ref_rgb,
        )
    except EpisodeEnded:
        exec_outcome = {"status": "terminal", "terminal": ctx.current.terminal}
    except (UncertainAction, ActionRejected) as exc:
        exec_outcome = {"status": "action_error", "reason": str(exc), "terminal": ctx.current.terminal}

    return {
        "status": exec_outcome.get("status", "done"),
        "terminal": ctx.current.terminal,
        "intent": intent.__dict__,
        "analysis": analysis.diagnostics,
        "resolution": resolution.diagnostics,
        "execution": exec_outcome,
        "summary": ctx.summary(),
    }
