"""BinFill task policy entrypoint."""
from __future__ import annotations

import numpy as np

from poliact.contracts import EpisodeEnded, NeedObservation
from poliact.control import inspect_workspace
from poliact.runtime import EpisodeContext

from .control import (
    TargetChoice,
    _safe_transit_z,
    capture_cube,
    discard_wrong_cube,
    drop_in_bin,
    move_to_vantage,
    press_stop_button,
    select_target_cube,
)
from .language import parse_instruction
from .perception import CubeObs, SceneModel, discover_scene
from .tracker import CubeStreamTracker, CubeTrack

ACTION_SPACE = "joint_servo"

_BUTTON_STEP_RESERVE = 65


def _steps_remaining(ctx: EpisodeContext) -> int:
    if ctx.current is None or not ctx.current.max_steps:
        return 10_000
    return int(ctx.current.steps_left)


def _choice_from_bounced(cube: CubeObs) -> TargetChoice:
    tr = CubeTrack(
        track_id=-1,
        color=cube.color,
        last_obs=cube,
        last_time_s=0.0,
        last_step=0,
    )
    return TargetChoice(
        track=tr,
        grasp_yaw=cube.yaw_rad,
        clearance_m=0.08,
        score=10.0,
        allow_bin_rim=True,
    )


def _discover_with_recovery(ctx: EpisodeContext, target_colors: set[str]) -> SceneModel:
    """Discover static landmarks with active arm-clearance recovery if frame 0 is obstructed."""
    try:
        return discover_scene(ctx.current, ctx.perception, target_colors=target_colors)
    except NeedObservation:
        pass
    # Active sightline recovery: return to initial high observation pose and retry
    try:
        inspect_workspace(ctx, settle_ticks=3, max_ticks=60)
    except NeedObservation:
        ctx.hold(3, 1)
    return discover_scene(ctx.current, ctx.perception, target_colors=target_colors)


def run_episode(sim, reset_packet: dict) -> dict:
    """Execute BinFill: collect instructed cube color quotas into the bin, then press stop."""
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()

    spec = parse_instruction(ctx.current.goal)
    remaining: dict[str, int] = dict(spec.quotas)
    achromatic_targets = {c for c in remaining if c in ("white", "black", "gray")}

    try:
        scene = _discover_with_recovery(ctx, set(remaining.keys()))
    except (NeedObservation, EpisodeEnded):
        return {
            "summary": ctx.summary(),
            "quotas": spec.quotas,
            "collected": {c: 0 for c in remaining},
            "remaining": remaining,
        }

    tracker = CubeStreamTracker(achromatic_targets=achromatic_targets)
    tracker.update(ctx.current, scene)

    collected: dict[str, int] = {c: 0 for c in remaining}
    blacklist: dict[int, int] = {}  # track_id -> unblock_step
    pending_bounce: CubeObs | None = None
    idle_waits = 0
    alt_offsets = (
        np.array([0.0, 0.0]),
        np.array([-0.08, 0.08]),
        np.array([-0.08, -0.08]),
    )

    try:
        while sum(remaining.values()) > 0:
            if ctx.current.terminal is not None:
                break
            if _steps_remaining(ctx) <= _BUTTON_STEP_RESERVE:
                break

            now_step = int(ctx.current.ref.step)
            blacklist = {tid: until for tid, until in blacklist.items() if until > now_step}

            if pending_bounce is not None:
                choice = _choice_from_bounced(pending_bounce)
                choice.track.last_time_s = float(ctx.current.ref.time_s)
                choice.track.last_step = now_step
                pending_bounce = None
            else:
                tracker.update(ctx.current, scene)
                relaxed = idle_waits >= 6 or _steps_remaining(ctx) <= _BUTTON_STEP_RESERVE + 140
                choice = select_target_cube(
                    ctx,
                    scene,
                    tracker,
                    remaining,
                    blacklist_ids=set(blacklist.keys()),
                    relaxed=relaxed,
                )

            if choice is None:
                idle_waits += 1
                # Support-relative low-arm sightline clearance check (E(3)-equivariant!)
                low_thresh = max(scene.support_z + 0.22, _safe_transit_z(scene, 0.16))
                if float(ctx.current.tcp[2]) < low_thresh:
                    move_to_vantage(ctx, scene, tracker)
                elif idle_waits in (10, 18):
                    # Secondary recovery: clear blacklist and shift vantage slightly to expose occluded regions
                    blacklist.clear()
                    off = alt_offsets[(idle_waits // 8) % len(alt_offsets)]
                    move_to_vantage(ctx, scene, tracker, lateral_offset=off)
                else:
                    ctx.hold(3, 1)
                    tracker.update(ctx.current, scene)
                if idle_waits >= 6 and blacklist:
                    blacklist.clear()
                continue

            idle_waits = 0
            grasped, actual_color = capture_cube(ctx, scene, tracker, choice)

            if not grasped or actual_color is None:
                if choice.track.track_id >= 0:
                    blacklist[choice.track.track_id] = int(ctx.current.ref.step) + 25
                continue

            # Physical state conservation: only drop in bin if the VERIFIED held color is still needed!
            if remaining.get(actual_color, 0) <= 0:
                discard_wrong_cube(ctx, scene, tracker)
                continue

            status, bounced_cube = drop_in_bin(ctx, scene, actual_color, tracker=tracker)
            if status == "dropped":
                remaining[actual_color] = max(0, remaining[actual_color] - 1)
                collected[actual_color] = collected.get(actual_color, 0) + 1
            elif status == "bounced" and bounced_cube is not None:
                pending_bounce = bounced_cube

        if ctx.current.terminal is None and spec.press_stop:
            press_stop_button(ctx, scene)

    except EpisodeEnded:
        pass

    return {
        "summary": ctx.summary(),
        "quotas": spec.quotas,
        "collected": collected,
        "remaining": remaining,
    }
