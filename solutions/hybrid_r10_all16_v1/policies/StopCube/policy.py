"""StopCube task policy entrypoint using PoliAct-CA1 skills."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from poliact.contracts import EpisodeEnded, NeedObservation, Observation
from poliact.control import inspect_workspace
from poliact.perception import top_down
from poliact.runtime import EpisodeContext

from .counter import PassTracker
from .instruction import parse_target_pass_count
from .perception import StopCubePerception

ACTION_SPACE = "joint_servo"

# Safe compact hover clearance above measured button cap top surface (meters):
# 18mm above cap top (~8mm fingertip clearance, ~15mm above Plus switch trigger) prevents accidental
# early trigger under sensor noise/overshoot while maintaining a crisp 2-3 tick (0.10-0.15s) plunge.
HOVER_CLEARANCE_M = 0.018
# Safe overhead lateral-approach clearance above button cap top surface (meters) before final vertical descent.
APPROACH_CLEARANCE_M = 0.065
# Vertical overtravel below measured button cap top surface during rapid plunge (meters).
PRESS_OVERTRAVEL_M = 0.020
# Nominal fallback vertical descent speed (m/s) before online local-Jacobian measurement over button.
DEFAULT_LOCAL_VZ_M_S = 0.16


def _adaptive_press_lead_s(local_vz: float) -> float:
    """Estimate hover-to-trigger actuation lead time from online-measured local vertical speed over the button."""
    v_eff = float(np.clip(local_vz, 0.08, 0.18))
    plunge_travel_m = max(0.008, HOVER_CLEARANCE_M - 0.002)
    return 0.010 + plunge_travel_m / v_eff


def _step_toward(
    ctx: EpisodeContext,
    goal_xyz: np.ndarray,
    goal_rpy: np.ndarray,
    *,
    gripper: float = -1.0,
    max_step_m: float = 0.040,
    max_rot_rad: float = 0.20,
) -> Observation:
    """Execute one smooth bounded Cartesian servo step toward (goal_xyz, goal_rpy)."""
    actual = ctx.current.tcp
    d = goal_xyz - actual[:3]
    dist = float(np.linalg.norm(d))
    step_xyz = actual[:3] + d * min(1.0, max_step_m / max(dist, 1e-10))
    rot_vec = (Rotation.from_euler("xyz", goal_rpy) * Rotation.from_euler("xyz", actual[3:6]).inv()).as_rotvec()
    rot_mag = float(np.linalg.norm(rot_vec))
    step_rpy = (
        Rotation.from_rotvec(rot_vec * min(1.0, max_rot_rad / max(rot_mag, 1e-10)))
        * Rotation.from_euler("xyz", actual[3:6])
    ).as_euler("xyz")
    return ctx.act(np.r_[step_xyz, step_rpy, float(gripper)])


def _effective_lead_s(
    cur_tcp: np.ndarray,
    hover_xyz: np.ndarray,
    local_vz: float,
) -> float:
    """Compute physical actuation lead time adjusted for local vertical speed and any remaining offset from hover."""
    base_lead = _adaptive_press_lead_s(local_vz)
    extra_z = max(0.0, float(cur_tcp[2] - hover_xyz[2]))
    extra_xy = float(np.linalg.norm(cur_tcp[:2] - hover_xyz[:2]))
    vz = max(local_vz, 0.08)
    return base_lead + (extra_z + 0.5 * max(0.0, extra_xy - 0.006)) / vz


def _recover_button_sightline(
    ctx: EpisodeContext,
    perception: StopCubePerception,
    down_rpy: np.ndarray,
) -> bool:
    """Bounded non-crashing sightline recovery whenever button pose is temporarily unavailable."""
    for attempt in range(4):
        if ctx.current.terminal:
            return False
        if perception.state.button_cap_xy is not None and perception.state.button_top_z is not None:
            return True
        if attempt == 0:
            perception.try_find_button_from_wrist(ctx.current)
        elif attempt == 1:
            ctx.hold(2, -1)
        elif attempt == 2:
            try:
                inspect_workspace(ctx, step_reserve=120)
            except NeedObservation:
                pass
            perception.try_find_button_from_wrist(ctx.current)
        else:
            lift_goal = ctx.current.tcp[:3] + np.array([0.0, 0.0, 0.06], float)
            for _ in range(4):
                if ctx.current.terminal or perception.state.button_cap_xy is not None:
                    break
                _step_toward(ctx, lift_goal, down_rpy, gripper=-1.0, max_step_m=0.025, max_rot_rad=0.15)
            perception.try_find_button_from_wrist(ctx.current)
    return perception.state.button_cap_xy is not None and perception.state.button_top_z is not None


def _execute_vertical_plunge(
    ctx: EpisodeContext,
    cap_xy: np.ndarray,
    top_z: float,
    sup_z: float,
    down_rpy: np.ndarray,
    *,
    overtravel_m: float,
) -> None:
    """Execute one bounded fast vertical plunge onto (cap_xy, top_z - overtravel_m)."""
    press_z = max(sup_z + 0.004, top_z - overtravel_m)
    press_xyz = np.array([cap_xy[0], cap_xy[1], press_z], float)
    for _ in range(22):
        if ctx.current.terminal:
            break
        _step_toward(ctx, press_xyz, down_rpy, gripper=-1.0, max_step_m=0.035, max_rot_rad=0.10)
    for _ in range(5):
        if ctx.current.terminal:
            break
        ctx.act(np.r_[press_xyz, down_rpy, -1.0])


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()

    obs0 = ctx.current
    assert obs0 is not None
    target_k = parse_target_pass_count(obs0.goal)
    control_dt = float(obs0.control_dt or 0.05)

    perception = StopCubePerception(support_perception=ctx.perception)
    tracker = PassTracker(target_count=target_k, control_dt=control_dt)
    plunging = False

    # Register frame-by-frame observer BEFORE any robot motion so every frame (t=0,1,2,...) is tracked!
    def _on_frame(obs: Observation) -> None:
        if obs.ref.phase != "execution":
            return
        cube_xy = perception.update(obs, allow_button_relocalize=(not plunging))
        if perception.initial_cube_track_switched:
            tracker.replace_startup_trajectory(perception.active_cube_init_history(), perception.state.target_xy)
        else:
            tracker.add_observation(
                frame_index=obs.ref.index,
                time_s=obs.ref.time_s,
                cube_xy=cube_xy,
                target_xy=perception.state.target_xy,
                target_radius=perception.state.target_radius,
                cube_radius=perception.state.cube_radius,
            )
            if perception.target_switched and perception.state.target_xy is not None:
                tracker.replay_for_target(perception.state.target_xy)

    ctx.register_observer(_on_frame)

    down_rpy = top_down()

    # Initial button discovery with active sightline recovery if occluded
    if perception.state.button_cap_xy is None or perception.state.button_top_z is None:
        if not _recover_button_sightline(ctx, perception, down_rpy):
            raise NeedObservation("Unable to localize fixed button after bounded sightline recovery")

    pressed = False
    trigger_info: dict[str, float] = {}
    stage_ticks = 0
    plunge_start_step: int | None = None
    last_tcp_z = float(ctx.current.tcp[2])
    local_vz_samples: list[float] = []
    measured_vz = DEFAULT_LOCAL_VZ_M_S

    try:
        # Phase 1: Collision-safe overhead clearance staging over button cap
        max_stage_ticks = 95
        while not ctx.current.terminal and stage_ticks < max_stage_ticks:
            cap_xy = perception.state.button_cap_xy
            top_z = perception.state.button_top_z
            if cap_xy is None or top_z is None:
                # Non-crashing recovery if wrong-button invalidation occurred while true button is occluded
                if not perception.try_find_button_from_wrist(ctx.current):
                    ctx.hold(1, -1)
                stage_ticks += 1
                continue

            hover_xyz = np.array([cap_xy[0], cap_xy[1], top_z + HOVER_CLEARANCE_M], float)
            err_xy = float(np.linalg.norm(ctx.current.tcp[:2] - cap_xy))
            err_3d = float(np.linalg.norm(ctx.current.tcp[:3] - hover_xyz))
            if err_3d <= 0.004:
                break

            if err_xy < 0.014 and err_3d < 0.065:
                lead_s = _effective_lead_s(ctx.current.tcp, hover_xyz, measured_vz)
                fire, info = tracker.should_trigger_press(
                    target_xy=perception.state.target_xy,
                    lead_time_s=lead_s,
                    now_time_s=ctx.current.ref.time_s,
                )
                if fire:
                    trigger_info = info
                    pressed = True
                    break

            if err_xy > 0.025:
                safe_z = top_z + APPROACH_CLEARANCE_M
                stage_goal = np.array([cap_xy[0], cap_xy[1], safe_z], float)
            else:
                stage_goal = hover_xyz

            prev_z = last_tcp_z
            prev_err_xy = err_xy
            _step_toward(ctx, stage_goal, down_rpy, gripper=-1.0, max_step_m=0.040, max_rot_rad=0.20)
            last_tcp_z = float(ctx.current.tcp[2])
            dz_rate = (prev_z - last_tcp_z) / max(control_dt, 1e-4)
            # Measure true local vertical plunge speed directly over button before PD hover braking
            if prev_err_xy <= 0.025 and last_tcp_z > hover_xyz[2] + 0.014 and dz_rate > 0.04:
                local_vz_samples.append(dz_rate)
                measured_vz = float(np.quantile(local_vz_samples, 0.75))
            stage_ticks += 1

        # Phase 2: Hold at refined hover above button cap until pass K arrival window
        wait_ticks = 0
        max_wait_ticks = int(obs0.max_steps) if obs0.max_steps and obs0.max_steps > 0 else 1200
        while not ctx.current.terminal and not pressed and wait_ticks < max_wait_ticks:
            cap_xy = perception.state.button_cap_xy
            top_z = perception.state.button_top_z
            if cap_xy is None or top_z is None:
                if not perception.try_find_button_from_wrist(ctx.current):
                    ctx.hold(1, -1)
                wait_ticks += 1
                continue

            hover_xyz = np.array([cap_xy[0], cap_xy[1], top_z + HOVER_CLEARANCE_M], float)
            err_xy = float(np.linalg.norm(ctx.current.tcp[:2] - cap_xy))

            if err_xy > 0.025:
                safe_z = max(top_z + APPROACH_CLEARANCE_M, float(ctx.current.tcp[2]))
                _step_toward(ctx, np.array([cap_xy[0], cap_xy[1], safe_z], float), down_rpy, gripper=-1.0, max_step_m=0.040, max_rot_rad=0.20)
                wait_ticks += 1
                continue

            lead_s = _effective_lead_s(ctx.current.tcp, hover_xyz, measured_vz)
            fire, info = tracker.should_trigger_press(
                target_xy=perception.state.target_xy,
                lead_time_s=lead_s,
                now_time_s=ctx.current.ref.time_s,
            )
            if fire:
                trigger_info = info
                pressed = True
                break

            if float(np.linalg.norm(ctx.current.tcp[:3] - hover_xyz)) > 0.002:
                _step_toward(ctx, hover_xyz, down_rpy, gripper=-1.0, max_step_m=0.015, max_rot_rad=0.10)
            else:
                ctx.act(np.r_[hover_xyz, down_rpy, -1.0])
            wait_ticks += 1

            if ctx.current.steps_left and ctx.current.steps_left <= 12:
                pressed = True
                trigger_info = {"reason": -1.0, "steps_left": float(ctx.current.steps_left)}
                break

        # Phase 3: Fast vertical plunge + bounded re-centering & alternate-candidate fallback
        if pressed and not ctx.current.terminal:
            plunging = True
            plunge_start_step = ctx.current.ref.step
            sup_z = float(perception.state.support_center[2]) if perception.state.support_center is not None else 0.0

            for press_attempt in range(2):
                if ctx.current.terminal:
                    break
                cap_xy = perception.state.button_cap_xy
                top_z = perception.state.button_top_z
                if cap_xy is None or top_z is None:
                    break
                overtravel = PRESS_OVERTRAVEL_M if press_attempt == 0 else (PRESS_OVERTRAVEL_M + 0.008)
                _execute_vertical_plunge(ctx, cap_xy, top_z, sup_z, down_rpy, overtravel_m=overtravel)
                if not ctx.current.terminal and press_attempt == 0 and (not ctx.current.steps_left or ctx.current.steps_left > 25):
                    retract_xyz = np.array([cap_xy[0], cap_xy[1], top_z + APPROACH_CLEARANCE_M + 0.06], float)
                    for _ in range(8):
                        if ctx.current.terminal:
                            break
                        _step_toward(ctx, retract_xyz, down_rpy, gripper=-1.0, max_step_m=0.035, max_rot_rad=0.15)
                    perception.state.button_wrist_refined = False
                    perception._try_refine_button_from_wrist(ctx.current, require_approach_window=False)

            # Bounded fallback: if two plunges on the first static candidate failed to trigger a switch
            # (e.g. static distractor misidentified as button), retract and try next-ranked static candidate once.
            if not ctx.current.terminal and (not ctx.current.steps_left or ctx.current.steps_left > 45):
                cur_top = perception.state.button_top_z or (sup_z + 0.035)
                retract_xyz = np.array([ctx.current.tcp[0], ctx.current.tcp[1], max(float(ctx.current.tcp[2]), cur_top + APPROACH_CLEARANCE_M + 0.06)], float)
                for _ in range(8):
                    if ctx.current.terminal:
                        break
                    _step_toward(ctx, retract_xyz, down_rpy, gripper=-1.0, max_step_m=0.035, max_rot_rad=0.15)
                if not ctx.current.terminal and perception.reject_current_button_and_select_next(ctx.current):
                    alt_xy = perception.state.button_cap_xy
                    alt_z = perception.state.button_top_z
                    if alt_xy is not None and alt_z is not None:
                        safe_z = max(alt_z + APPROACH_CLEARANCE_M, float(ctx.current.tcp[2]))
                        for _ in range(35):
                            if ctx.current.terminal:
                                break
                            if float(np.linalg.norm(ctx.current.tcp[:2] - alt_xy)) <= 0.015:
                                break
                            _step_toward(ctx, np.array([alt_xy[0], alt_xy[1], safe_z], float), down_rpy, gripper=-1.0, max_step_m=0.040, max_rot_rad=0.20)
                        _execute_vertical_plunge(ctx, alt_xy, alt_z, sup_z, down_rpy, overtravel_m=PRESS_OVERTRAVEL_M)

    except EpisodeEnded:
        pass

    summary = ctx.summary()
    summary.update(
        {
            "target_k": target_k,
            "passes_counted": tracker.pass_count,
            "stage_ticks": stage_ticks,
            "measured_local_vz": measured_vz,
            "plunge_start_step": plunge_start_step,
            "trigger_info": trigger_info,
            "button_cap_xy": None if perception.state.button_cap_xy is None else perception.state.button_cap_xy.tolist(),
            "button_top_z": perception.state.button_top_z,
            "button_wrist_refined": perception.state.button_wrist_refined,
            "target_xy": None if perception.state.target_xy is None else perception.state.target_xy.tolist(),
            "target_top_h": perception.state.target_top_h,
            "target_radius": perception.state.target_radius,
            "target_is_flush": perception.state.target_is_flush,
            "cube_locked_by_motion": perception.state.cube_locked_by_motion,
        }
    )
    return {"summary": summary}
