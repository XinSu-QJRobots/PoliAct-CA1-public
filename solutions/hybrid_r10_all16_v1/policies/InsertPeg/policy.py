"""Policy entrypoint for InsertPeg."""
from __future__ import annotations

from typing import Any

from poliact.contracts import EpisodeEnded, NeedObservation
from poliact.runtime import EpisodeContext

from .demo_analysis import analyze_demo, match_execution_scene
from .insertion import execute_peg_insertion

ACTION_SPACE = "joint_servo"


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery(max_backoffs=3, min_translation_m=0.002, min_rotation_rad=0.01)

    try:
        demo = analyze_demo(ctx.demo_frames)
        plan = None
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                plan = match_execution_scene(ctx.current, demo)
                break
            except NeedObservation as exc:
                last_err = exc
                if attempt < 2 and not ctx.current.terminal:
                    ctx.hold(3, 1)
        if plan is None:
            raise last_err or NeedObservation("Unable to match execution scene")

        ctx.log(
            "scene_matched",
            demo_peg_xy=demo.grasped_peg.center[:2].round(4).tolist(),
            exec_peg_xy=plan.target_peg.center[:2].round(4).tolist(),
            protrude_dir=plan.protrude_dir_xy.round(3).tolist(),
            chroma_conf=round(plan.chroma_confidence, 3),
            approx_inward=plan.approx_inward_xy.round(3).tolist(),
        )
        result = execute_peg_insertion(ctx, demo, plan)
        return {"summary": ctx.summary(), "result": result}
    except EpisodeEnded as ended:
        return {"summary": ctx.summary(), "terminal": str(ended)}
    except NeedObservation as obs_err:
        ctx.log("need_observation_abort", reason=str(obs_err))
        return {"summary": ctx.summary(), "error": str(obs_err)}
