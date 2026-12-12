"""Entrypoint policy for MoveCube (imitation of five tabletop manipulation methods)."""
from __future__ import annotations

from typing import Any

import numpy as np

from poliact.contracts import EpisodeEnded, NeedObservation
from poliact.runtime import EpisodeContext

from .classifier import (
    classify_demonstration,
    match_execution_tool,
    select_scene_consistent_method,
)
from .executor_scoop import execute_scoop
from .executors_ballistic import execute_ball, execute_cue
from .executors_slide import execute_hook, execute_poke
from .motion import (
    TrialResetSignal,
    TrialTracker,
    clear_sightline,
    grasp_long_tool,
    safe_hold,
    steps_remaining,
)
from .perception import LongToolEstimate, SceneState, parse_scene

ACTION_SPACE = "joint_servo"


def _observe_scene_with_recovery(ctx: Any, demo_info: Any, tracker: TrialTracker) -> tuple[SceneState, str]:
    """Parse execution scene, clearing sightline & re-observing if any required entity is missing."""
    proto = demo_info.prototypes
    scene = parse_scene(ctx.current, perception=ctx.perception, proto=proto)
    method = select_scene_consistent_method(demo_info, scene)
    tool = match_execution_tool(method, scene)

    needs_clear = (
        scene.cube is None
        or scene.ring is None
        or (method == "ball" and (scene.ball is None or scene.ramp is None))
        or (method == "cue" and scene.cue is None)
        or (method in ("hook", "poke", "scoop") and not isinstance(tool, LongToolEstimate))
    )
    if needs_clear and steps_remaining(ctx) > 25:
        clear_sightline(ctx, scene.plane_z, tracker)
        scene2 = parse_scene(ctx.current, perception=ctx.perception, proto=proto)
        if scene2.cube is None and scene.cube is not None:
            scene2.cube = scene.cube
        if scene2.ring is None and scene.ring is not None:
            scene2.ring = scene.ring
        scene = scene2
        method = select_scene_consistent_method(demo_info, scene)
    return scene, method


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery(max_backoffs=3, min_translation_m=0.002, min_rotation_rad=0.01)

    # 1. Classify demonstrated manipulation method & learn Lab prototypes ONCE before execution
    #    (preserved across Trial 1 -> Trial 2 resets!)
    demo_frames = list(ctx.demo_frames)
    demo_info = classify_demonstration(demo_frames, perception=ctx.perception)
    ctx.log(
        "demo_classified",
        method=demo_info.method,
        scores=demo_info.scores,
        grasped_geom=demo_info.grasped_geom_class,
        released_before_cube=demo_info.released_before_cube_motion,
        max_cube_lift=demo_info.max_cube_lift_m,
        max_tcp_speed=demo_info.max_tcp_speed_m_s,
    )

    cur_j = ctx.current.joints
    home_j = np.asarray(cur_j, float)[:7].copy() if (cur_j is not None and len(cur_j) >= 7) else None
    tracker = TrialTracker(home_tcp=np.asarray(ctx.current.tcp, float)[:3].copy(), home_joints=home_j)
    tracker.sync(ctx)

    trial_memory: dict[str, Any] = {}
    outcome_info: dict[str, Any] = {"method": demo_info.method}
    recovery_attempts = 0

    # 2. Execution loop supporting automatic Trial 2 reset (native ref.trial OR TCP teleport) & bounded recovery
    for _loop in range(6):
        if steps_remaining(ctx) < 5:
            break
        tracker.sync(ctx)
        ctx.enable_motion_recovery(max_backoffs=3, min_translation_m=0.002, min_rotation_rad=0.01)

        try:
            exec_scene, chosen_method = _observe_scene_with_recovery(ctx, demo_info, tracker)
            ctx.log(
                "exec_scene_parsed",
                logical_trial=tracker.logical_trial,
                demo_method=demo_info.method,
                chosen_method=chosen_method,
                has_cube=exec_scene.cube is not None,
                has_ring=exec_scene.ring is not None,
                has_ball=exec_scene.ball is not None,
                has_ramp=exec_scene.ramp is not None,
                has_cue=exec_scene.cue is not None,
                long_tools=[t.tool_class for t in exec_scene.long_tools],
            )

            missing_req = (
                exec_scene.cube is None
                or exec_scene.ring is None
                or (chosen_method == "ball" and (exec_scene.ball is None or exec_scene.ramp is None))
                or (chosen_method == "cue" and exec_scene.cue is None)
            )
            if missing_req:
                safe_hold(ctx, 3, 1, tracker)
                fb_scene = parse_scene(ctx.current, perception=ctx.perception, proto=None)
                if exec_scene.cube is None:
                    exec_scene.cube = fb_scene.cube
                if exec_scene.ring is None:
                    exec_scene.ring = fb_scene.ring
                if exec_scene.ball is None:
                    exec_scene.ball = fb_scene.ball
                if exec_scene.ramp is None:
                    exec_scene.ramp = fb_scene.ramp
                if exec_scene.cue is None:
                    exec_scene.cue = fb_scene.cue
                if not exec_scene.long_tools and fb_scene.long_tools:
                    exec_scene.long_tools = fb_scene.long_tools
                chosen_method = select_scene_consistent_method(demo_info, exec_scene)
            if exec_scene.cube is None or exec_scene.ring is None:
                outcome_info = {"method": chosen_method, "status": "missing_cube_or_ring"}
                break

            proto = demo_info.prototypes

            if chosen_method == "ball" and exec_scene.ball is not None and exec_scene.ramp is not None:
                outcome_info = execute_ball(ctx, exec_scene, demo_info, trial_memory, tracker)
            elif chosen_method == "cue" and exec_scene.cue is not None:
                outcome_info = execute_cue(ctx, exec_scene, demo_info, trial_memory, tracker)
            elif chosen_method in ("hook", "poke", "scoop"):
                tool = match_execution_tool(chosen_method, exec_scene)
                if isinstance(tool, LongToolEstimate):
                    held = grasp_long_tool(ctx, tool, exec_scene, tracker, proto=proto)
                    if held is None:
                        outcome_info = {"method": chosen_method, "status": "grasp_failed"}
                    elif chosen_method == "hook":
                        outcome_info = execute_hook(ctx, held, exec_scene, tracker, proto=proto)
                    elif chosen_method == "poke":
                        outcome_info = execute_poke(ctx, held, exec_scene, tracker, proto=proto)
                    else:
                        outcome_info = execute_scoop(ctx, held, exec_scene, tracker, proto=proto)
                else:
                    outcome_info = {"method": chosen_method, "status": "missing_long_tool"}
            else:
                outcome_info = {"method": chosen_method, "status": "no_matching_prop"}

            status = outcome_info.get("status", "")
            if (
                status in ("grasp_failed", "dropped_tool", "missing_long_tool", "no_matching_prop")
                and recovery_attempts < 1
                and steps_remaining(ctx) > 110
            ):
                recovery_attempts += 1
                ctx.log("outer_recovery_retry", status=status, attempt=recovery_attempts)
                safe_hold(ctx, 4, 1, tracker)
                clear_sightline(ctx, exec_scene.plane_z, tracker)
                continue

            break

        except TrialResetSignal as reset_sig:
            ctx.held = None
            recovery_attempts = 0
            ctx.log("handling_trial_reset", logical_trial=reset_sig.new_trial, trial_memory=trial_memory)
            continue
        except EpisodeEnded:
            outcome_info["ended"] = True
            break
        except NeedObservation as exc:
            try:
                tracker.check(ctx)
            except TrialResetSignal as reset_sig:
                ctx.held = None
                recovery_attempts = 0
                ctx.log("handling_trial_reset_fallback", logical_trial=reset_sig.new_trial, trial_memory=trial_memory)
                continue
            if recovery_attempts < 1 and steps_remaining(ctx) > 80:
                recovery_attempts += 1
                ctx.log("need_observation_recovery", error=str(exc), attempt=recovery_attempts)
                safe_hold(ctx, 4, 1, tracker)
                continue
            outcome_info["error"] = str(exc)
            break

    return {"summary": ctx.summary(), "result": outcome_info, "demo_method": demo_info.method}
