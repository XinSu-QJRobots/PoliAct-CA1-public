"""Top-level PickXtimes policy entrypoint."""

from __future__ import annotations

from typing import Any

import numpy as np

from poliact.contracts import EpisodeEnded, NeedObservation, SkillStatus
from poliact.runtime import EpisodeContext

from .execution import (
    clear_view_while_holding,
    is_physically_holding,
    pick_target_cube,
    place_on_target_ring,
    press_stop_button,
)
from .instruction import parse_instruction
from .motion import TargetMotionTracker
from .perception import SceneModel

ACTION_SPACE = "joint_servo"


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()

    intent = parse_instruction(ctx.current.goal)
    scene = SceneModel(target_color=intent.target_color)
    scene.initialize(ctx.current)

    tracker = TargetMotionTracker()
    init_ring = scene.measure_ring(ctx.current)
    tracker.update(init_ring)

    # Register continuous ring observer so moving targets are tracked even during grasp & lift
    def _observe_ring(obs: Any) -> None:
        occluder = None
        if ctx.held is not None and ctx.held.get("state") == "verified":
            off = np.asarray(ctx.held.get("offset", [0.0, 0.0, 0.0]), dtype=float)
            occluder = obs.tcp[:2] + off[:2]
        elif scene.last_cube_xy is not None:
            occluder = scene.last_cube_xy
        hint = tracker.predict(float(obs.ref.time_s)).xyz[:2] if tracker.times else scene.ring_last_xy
        search_r = (
            max(0.14, 3.5 * scene.ring_radius)
            if (tracker.times and (float(obs.ref.time_s) - tracker.times[-1]) < 0.35)
            else None
        )
        meas = scene.measure_ring(obs, hint_xy=hint, occluder_xy=occluder, search_r=search_r)
        tracker.update(meas)

    unregister = ctx.register_observer(_observe_ring)

    ctx.log(
        "episode_init",
        goal=intent.raw_goal,
        target_color=intent.target_color,
        required_count=intent.required_count,
        support_z=round(scene.support_z, 5),
        cube_h=round(scene.cube_height, 4),
        ring_mode=scene.ring_mode,
        ring_r=round(scene.ring_radius, 4),
        ring_init_xy=scene.ring_last_xy.round(4).tolist() if scene.ring_last_xy is not None else None,
        button_xy=scene.button.xyz[:2].round(4).tolist() if scene.button is not None else None,
    )

    completed = 0
    last_placed_xy: np.ndarray | None = scene.last_cube_xy
    max_total_cycles = intent.required_count + 8
    cycle_attempts = 0

    try:
        while completed < intent.required_count and cycle_attempts < max_total_cycles:
            if ctx.current.terminal is not None:
                break
            if ctx.current.steps_left is not None and ctx.current.steps_left <= 10:
                break

            # Positive-EV recovery if on final cycle with too few steps for a new pick+place+press
            # and the cube is already observed resting on the ring (e.g. conservative local check missed)
            if (
                completed == intent.required_count - 1
                and ctx.held is None
                and ctx.current.steps_left is not None
                and ctx.current.steps_left <= 38
            ):
                cube_chk = scene.detect_target_cube(ctx.current)
                ring_chk = scene.measure_ring(ctx.current, occluder_xy=cube_chk.xyz[:2] if cube_chk else None)
                if (
                    cube_chk is not None
                    and ring_chk is not None
                    and float(np.linalg.norm(cube_chk.xyz[:2] - ring_chk.xyz[:2])) <= max(0.036, 1.05 * scene.ring_radius)
                ):
                    ctx.log("low_step_on_target_break", completed=completed, steps_left=ctx.current.steps_left)
                    break

            cycle_attempts += 1

            # Conserve verified held state: only pick if NOT already physically holding the verified cube!
            already_holding = bool(
                ctx.held is not None
                and ctx.held.get("state") == "verified"
                and is_physically_holding(ctx)
            )
            if not already_holding:
                if ctx.held is not None and not is_physically_holding(ctx):
                    ctx.held = None
                try:
                    pick_res = pick_target_cube(ctx, scene, hint_xy=last_placed_xy, max_attempts=3)
                except NeedObservation as exc:
                    ctx.log("pick_need_obs", cycle=completed + 1, reason=str(exc))
                    continue

                if pick_res.status != SkillStatus.VERIFIED:
                    ctx.log("pick_failed", cycle=completed + 1, reason=pick_res.reason)
                    last_placed_xy = None
                    continue

                # If the ring paused while the cube sat on it, reset segment cleanly after lift
                if tracker.paused:
                    tracker.reset_segment()
                    _observe_ring(ctx.current)

            # Attempt placement (retaining the verified grasp across up to 2 observation/intercept retries)
            placed = False
            for place_try in range(3):
                if ctx.current.terminal is not None:
                    break
                if ctx.held is None or not is_physically_holding(ctx):
                    ctx.held = None
                    break
                try:
                    place_res = place_on_target_ring(ctx, scene, tracker, max_servo_ticks=160, relax_level=place_try)
                except NeedObservation as exc:
                    ctx.log("place_need_obs", cycle=completed + 1, attempt=place_try + 1, reason=str(exc))
                    clear_view_while_holding(ctx, scene)
                    _observe_ring(ctx.current)
                    continue

                if place_res.status == SkillStatus.VERIFIED:
                    completed += 1
                    placed = True
                    if isinstance(place_res.data, dict) and "cube_xy" in place_res.data:
                        last_placed_xy = np.asarray(place_res.data["cube_xy"], dtype=float)
                    ctx.log(
                        "cycle_completed",
                        completed=completed,
                        required=intent.required_count,
                        step=ctx.current.ref.step,
                        steps_left=ctx.current.steps_left,
                    )
                    break

                if place_res.status == SkillStatus.NEEDS_OBSERVATION and is_physically_holding(ctx):
                    # Cube is STILL securely held — re-acquire ring from clear vantage without dropping!
                    ctx.log("place_reacquire_holding", cycle=completed + 1, attempt=place_try + 1, reason=place_res.reason)
                    clear_view_while_holding(ctx, scene)
                    _observe_ring(ctx.current)
                    continue

                # Cube was released/dropped without verified on-target placement -> re-pick on next cycle
                ctx.log("place_retry", completed=completed, reason=place_res.reason)
                last_placed_xy = None
                break

            if not placed and ctx.current.terminal is not None:
                break

        # Once the cycle loop has exited (either all cycles verified, retries exhausted, or low-step
        # final-cycle exit), always attempt the terminal stop-button press rather than surrendering
        # into zero-EV ongoing!
        should_press = bool(
            completed >= intent.required_count
            or cycle_attempts >= max_total_cycles
            or (completed >= max(1, intent.required_count - 1) and ctx.held is None)
        )
        if should_press and completed < intent.required_count:
            ctx.log(
                "terminal_button_fallback",
                completed=completed,
                required=intent.required_count,
                cycle_attempts=cycle_attempts,
                steps_left=ctx.current.steps_left,
            )

        if ctx.current.terminal is None and should_press:
            for btn_try in range(2):
                if ctx.current.terminal is not None:
                    break
                try:
                    press_stop_button(ctx, scene, attempt_idx=btn_try)
                    break
                except NeedObservation as exc:
                    ctx.log("button_need_obs", attempt=btn_try + 1, reason=str(exc))
    except EpisodeEnded:
        pass
    finally:
        unregister()

    return {
        "summary": ctx.summary(),
        "completed_cycles": completed,
        "required_cycles": intent.required_count,
        "target_color": intent.target_color,
        "ring_mode": scene.ring_mode,
    }
