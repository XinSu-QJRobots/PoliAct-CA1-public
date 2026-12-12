"""Entrypoint policy for VideoPlaceOrder."""
from __future__ import annotations

from typing import Any

from poliact.contracts import EpisodeEnded
from poliact.control import inspect_workspace
from poliact.runtime import EpisodeContext

from .demo_analyzer import analyze_demonstration
from .executor import execute_pick_and_place
from .instruction import parse_goal
from .ring_tracker import resolve_live_map_fallback, track_target_ring_to_execution

ACTION_SPACE = "joint_servo"


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    """Execute one VideoPlaceOrder episode from live RGB-D observations."""
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)

    parsed_goal = parse_goal(ctx.current.goal)
    ctx.log(
        "goal_parsed",
        color=parsed_goal.target_color,
        ordinal=parsed_goal.ordinal,
        demo_frames=len(ctx.demo_frames),
        max_steps=ctx.current.max_steps,
    )

    if not ctx.demo_frames:
        return {"status": "no_demo_frames", "summary": ctx.summary()}

    demo_res = analyze_demonstration(ctx.demo_frames, parsed_goal, ctx.perception)
    sel = demo_res.selected
    ctx.log(
        "demo_analyzed",
        n_placements=len(demo_res.placements),
        selected_ordinal=sel.ordinal_1based,
        drop_frame=sel.drop_frame_pos,
        track_start=sel.track_start_pos,
        uncovered=sel.was_uncovered_after_drop,
        drop_xy=sel.drop_xy.tolist(),
        ring_diam_m=round(sel.ring_diam_m, 4),
        allow_flush=demo_res.allow_flush_rings,
    )

    track_out = track_target_ring_to_execution(
        ctx.demo_frames,
        ctx.current,
        start_pos=sel.track_start_pos,
        target_seed_xy=sel.seed_xy,
        ring_diam_hint=demo_res.ring_diam_m,
        support_plane=demo_res.support_plane,
        allow_flush=demo_res.allow_flush_rings,
        perception=ctx.perception,
    )
    ctx.log(
        "ring_tracked",
        visibility=track_out.visibility,
        actionable=track_out.actionable,
        xyz=track_out.xyz.tolist() if track_out.xyz is not None else None,
        checkpoints=track_out.checkpoints,
        mode=track_out.mode,
    )

    target_xyz = track_out.xyz if (track_out.actionable and track_out.visibility == "observed") else None
    ring_diam = track_out.median_diam_m or sel.ring_diam_m
    live_sess = track_out.live_session
    target_lbl = track_out.target_label

    # If unresolved at exec[0] (e.g., transient sightline occlusion), perform live recovery and
    # fall back to the highest-posterior LIVE-OBSERVED RGB-D ring rather than abstaining at zero EV.
    if target_xyz is None:
        try:
            inspect_workspace(ctx, settle_ticks=3, max_ticks=90)
        except EpisodeEnded:
            return {"status": "terminal", "terminal": ctx.current.terminal, "summary": ctx.summary()}
        map_res = resolve_live_map_fallback(
            ctx.current,
            track_out,
            target_seed_xy=sel.drop_xy,
            ring_diam_hint=demo_res.ring_diam_m,
            support_plane=demo_res.support_plane,
            allow_flush=demo_res.allow_flush_rings,
            perception=ctx.perception,
        )
        if map_res is None:
            return {
                "status": "target_unresolved",
                "visibility": track_out.visibility,
                "summary": ctx.summary(),
            }
        target_xyz, ring_diam = map_res
        live_sess = None
        target_lbl = "map_live_ring"
        ctx.log("ring_map_fallback", xyz=target_xyz.tolist(), ring_diam_m=round(ring_diam, 4))

    try:
        exec_res = execute_pick_and_place(
            ctx,
            parsed_goal,
            tracked_ring_xyz=target_xyz,
            ring_diam_m=ring_diam,
            support_plane=demo_res.support_plane,
            allow_flush_rings=demo_res.allow_flush_rings,
            target_cube_rgb=demo_res.target_cube_rgb,
            live_session=live_sess,
            target_label=target_lbl,
        )
    except EpisodeEnded:
        exec_res = {"status": "terminal", "terminal": ctx.current.terminal}

    return {
        "status": exec_res.get("status", "done"),
        "execution": exec_res,
        "summary": ctx.summary(),
    }
