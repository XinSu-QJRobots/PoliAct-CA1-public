"""Entrypoint policy for VideoRepick."""

from __future__ import annotations

from typing import Any

import numpy as np

from poliact.contracts import ActionRejected, EpisodeEnded, NeedObservation
from poliact.runtime import EpisodeContext

from .execution import execute_pick_and_return, move_to_observation_vantage, press_stop_button
from .instruction import parse_instruction
from .scene import (
    ButtonRegion,
    analyze_scene,
    build_scene_perception,
    button_region_from_detection,
    find_stationary_button,
)
from .tracking import (
    find_demo_manipulation,
    resolve_live_target,
    select_best_live_fallback,
    snapshot_distractors,
    start_demo_tracking,
    wait_until_settled,
)

ACTION_SPACE = "joint_servo"


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()

    perc = build_scene_perception()
    task_spec = parse_instruction(ctx.current.goal)
    initial_tcp = ctx.current.tcp.copy()

    # Estimate support plane and initial scene geometry
    sup = perc.estimate_support(ctx.current)
    support_z = float(sup["center"][2]) if sup is not None else 0.0
    init_snap = analyze_scene(ctx.current, perc, support_z=support_z)
    occluders = list(init_snap.occluders)

    # Identify demonstration manipulation early so fixed-button detection never picks the target
    demo_frames = list(getattr(ctx, "demo_frames", ()) or ())
    pre_manip = find_demo_manipulation(demo_frames, support_z)
    exclude_xy = pre_manip.grasp_xy if pre_manip is not None else None

    # Localize the fixed stop button from stationary observations across demo & exec[0]
    btn_obs = []
    if demo_frames:
        btn_obs.append(demo_frames[0])
        btn_obs.append(demo_frames[-1])
    btn_obs.append(ctx.current)
    init_button = find_stationary_button(btn_obs, perc, exclude_xy=exclude_xy, support_z=support_z)
    button_region: ButtonRegion | None = (
        button_region_from_detection(init_button) if init_button is not None else None
    )

    # Start cross-phase closed-population tracking (excluding fixed button via button_region)
    track_ok, manip, expected_n, track_diag = start_demo_tracking(
        ctx,
        support_z,
        button_region=button_region,
        perc=perc,
    )

    ctx.log(
        "videorepick_init",
        repeat_count=task_spec.repeat_count,
        needs_button_stop=task_spec.needs_button_stop,
        support_z=round(support_z, 4),
        n_occluders=len(occluders),
        expected_n=expected_n,
        track_ok=track_ok,
        track_diag=track_diag,
        button_hint=button_region.xy.round(3).tolist() if button_region is not None else None,
    )

    completed = 0
    max_total_attempts = task_spec.repeat_count + 4
    attempts = 0
    distractors_before: list[np.ndarray] | None = None
    pre_pick_index: int | None = None
    last_target_xy: np.ndarray | None = None
    # Lateral overhead offsets (equivariant pairs) for viewpoint diversity behind occluders
    vantage_probes: tuple[tuple[float, float] | None, ...] = (None, (0.0, 0.11), (0.0, -0.11), (0.09, 0.0))

    try:
        # 1. Wait at high initial overhead vantage for post-transition settling
        settle_info = wait_until_settled(
            ctx,
            support_z,
            max_ticks=100,
            chunk_ticks=5,
            button_region=button_region,
            perc=perc,
        )
        ctx.log("initial_settle", **settle_info)

        # 2. Execute required pick-up-and-place-down cycles on the verified target
        while completed < task_spec.repeat_count and attempts < max_total_attempts:
            steps_left = getattr(ctx.current, "steps_left", None)
            if isinstance(steps_left, int) and steps_left > 0 and steps_left <= 12:
                ctx.log("step_budget_exhausted", completed=completed, steps_left=steps_left)
                break

            # Refresh live occluders from current overhead view so dynamic obstacles are respected
            live_snap = analyze_scene(ctx.current, perc, support_z=support_z, button_region=button_region)
            if live_snap.occluders:
                occluders = list(live_snap.occluders)

            target_det, res_info = resolve_live_target(
                ctx,
                support_z,
                distractors_before=distractors_before,
                pre_pick_index=pre_pick_index,
                expected_total_objects=expected_n if expected_n > 0 else None,
                button_region=button_region,
                perc=perc,
            )
            ctx.log("resolve_target", attempt=attempts, completed=completed, **res_info)

            if target_det is None:
                # Active viewpoint diversity: sweep wide & laterally shifted overhead vantages to look around occluders
                for probe in vantage_probes:
                    move_to_observation_vantage(
                        ctx,
                        initial_tcp,
                        None,
                        support_z,
                        occluders,
                        wide=True,
                        lateral_offset_xy=probe,
                        settle_ticks=3,
                    )
                    wait_until_settled(
                        ctx,
                        support_z,
                        max_ticks=20,
                        chunk_ticks=4,
                        button_region=button_region,
                        perc=perc,
                    )
                    probe_snap = analyze_scene(ctx.current, perc, support_z=support_z, button_region=button_region)
                    if probe_snap.occluders:
                        occluders = list(probe_snap.occluders)
                    target_det, res_info = resolve_live_target(
                        ctx,
                        support_z,
                        distractors_before=distractors_before,
                        pre_pick_index=pre_pick_index,
                        expected_total_objects=expected_n if expected_n > 0 else None,
                        button_region=button_region,
                        perc=perc,
                    )
                    ctx.log("resolve_target_probe", attempt=attempts, probe=probe, **res_info)
                    if target_det is not None:
                        break
                if target_det is None:
                    # All non-destructive probes exhausted: MAP fallback strictly over live RGB-D tabletop objects
                    fb_anchor = last_target_xy if last_target_xy is not None else (manip.release_xy if manip is not None else None)
                    target_det, fb_info = select_best_live_fallback(
                        ctx,
                        support_z,
                        last_target_xy=fb_anchor,
                        button_region=button_region,
                        perc=perc,
                    )
                    ctx.log("resolve_target_fallback", attempt=attempts, **fb_info)
                    if target_det is None:
                        attempts += 1
                        continue

            # Snapshot full-population stationary distractors immediately prior to grasping
            pre_distractors = snapshot_distractors(
                ctx.current,
                target_det.xyz[:2],
                support_z,
                expected_total_objects=expected_n if expected_n > 0 else None,
                button_region=button_region,
                perc=perc,
            )
            cur_pre_pick_index = int(ctx.current.ref.index)

            attempts += 1
            last_target_xy = target_det.xyz[:2].copy()
            ok, reason = execute_pick_and_return(
                ctx,
                target_det,
                support_z,
                occluders,
                lift_m=0.125,
                button_region=button_region,
                perc=perc,
            )
            ctx.log("pick_return_cycle", attempt=attempts, ok=ok, reason=reason, completed=completed + int(ok))
            if ok:
                completed += 1
            # Only carry full-population pre-pick distractors (never stale partial snapshots)
            distractors_before = pre_distractors
            pre_pick_index = cur_pre_pick_index if pre_distractors is not None else None

            # Re-observe & wait for settling if another pick cycle remains
            if completed < task_spec.repeat_count:
                move_to_observation_vantage(
                    ctx,
                    initial_tcp,
                    last_target_xy,
                    support_z,
                    occluders,
                    wide=False,
                    settle_ticks=2,
                )
                post_settle = wait_until_settled(
                    ctx,
                    support_z,
                    max_ticks=50,
                    chunk_ticks=4,
                    button_region=button_region,
                    perc=perc,
                )
                ctx.log("post_release_settle", completed=completed, **post_settle)

        # 3. Press the stop button only after completing the required repetition count
        if task_spec.needs_button_stop and completed >= task_spec.repeat_count:
            if button_region is None:
                move_to_observation_vantage(ctx, initial_tcp, None, support_z, occluders, wide=True, settle_ticks=2)
            btn_ok, btn_reason = press_stop_button(
                ctx,
                button_region,
                support_z,
                occluders,
                initial_tcp=initial_tcp,
                perc=perc,
            )
            ctx.log("stop_button_press", ok=btn_ok, reason=btn_reason, completed=completed)

    except (EpisodeEnded, ActionRejected, NeedObservation) as exc:
        ctx.log("episode_exit", exc=type(exc).__name__, msg=str(exc))

    return {"summary": ctx.summary()}
