"""Fixed-control contact pressing, waypoint path following, and closed-loop moving capture."""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from ..contracts import NeedObservation, Observation, SkillResult, SkillStatus, bounded
from ..perception.geometry import top_down
from .motion import MotionModel
from .observation import extract_target_geometry


def stage_contact(
    ctx: Any,
    target: Any,
    *,
    hover_m: float = 0.018,
    step_m: float = 0.025,
    max_ticks: int = 180,
) -> SkillResult:
    """Preposition a closed empty hand above a measured fixed control without contacting it."""
    bounded(hover_m, 0.008, 0.10, "hover_m")
    bounded(step_m, 0.003, 0.04, "step_m")
    bounded(max_ticks, 1, 200, "max_ticks", True)
    if ctx.held is not None:
        raise NeedObservation("Staging above a control requires an empty hand")
    ctx.refresh()
    info = extract_target_geometry(target)
    start = ctx.current.ref
    hover = np.r_[info["xyz"][:2], float(info["top_z"]) + float(hover_m)]
    ctx.hold(3, -1)
    ctx.move(hover, top_down(), gripper=-1, tolerance_m=0.006, max_step_m=float(step_m), max_ticks=int(max_ticks))
    eid = ctx.evidence.add(
        "control_staged",
        info["id"],
        [start, ctx.current.ref],
        {"hover_xyz_m": hover.tolist(), "actual_tcp_m": ctx.current.tcp[:3].tolist()},
    )
    return SkillResult(
        SkillStatus.VERIFIED,
        "control_staged",
        [eid],
        steps_used=max(0, ctx.current.ref.step - start.step),
        data={"hover_xyz_m": hover.tolist()},
    )


def _validate_press_params(
    *,
    hover_m: float,
    overtravel_m: float,
    tcp_offset_m: float,
    retreat_m: float,
    step_m: float,
    close_ticks: int,
    max_ticks: int,
    descent_step_m: float,
    contact_hold_ticks: int,
    contact_settle_ticks: int,
    contact_settle_m: float,
    approach_path: str,
) -> None:
    bounded(hover_m, 0.005, 0.10, "hover_m")
    bounded(overtravel_m, 0.001, 0.04, "overtravel_m")
    bounded(tcp_offset_m, -0.03, 0.03, "tcp_offset_m")
    bounded(retreat_m, 0.03, 0.15, "retreat_m")
    bounded(step_m, 0.001, 0.04, "step_m")
    bounded(close_ticks, 1, 20, "close_ticks", True)
    bounded(max_ticks, 1, 200, "max_ticks", True)
    bounded(descent_step_m, 0.001, 0.01, "descent_step_m")
    bounded(contact_hold_ticks, 0, 20, "contact_hold_ticks", True)
    bounded(contact_settle_ticks, 0, 20, "contact_settle_ticks", True)
    bounded(contact_settle_m, 0.0002, 0.004, "contact_settle_m")
    if 0 < contact_settle_ticks < 4:
        raise ValueError("Contact settling requires 0 or at least 4 ticks")
    if approach_path not in ("direct", "observed_clearance", "current_height_clearance"):
        raise ValueError("Unknown control approach path")


def _is_contact_settled(
    positions: list[np.ndarray],
    *,
    tcp_z: float,
    top_z: float,
    settle_ticks: int,
    settle_m: float,
) -> bool:
    if not settle_ticks or len(positions) < settle_ticks or tcp_z > top_z - 0.002:
        return False
    net_descent = float(positions[0][2] - positions[-1][2])
    spread = float(np.max(np.linalg.norm(np.array(positions) - np.mean(positions, axis=0), axis=1)))
    return net_descent <= min(settle_m, 0.0008) and spread <= settle_m


def press_contact(
    ctx: Any,
    target: Any,
    *,
    deadline_step: int | None = None,
    hover_m: float = 0.03,
    overtravel_m: float = 0.012,
    tcp_offset_m: float = 0.0,
    retreat_m: float = 0.08,
    step_m: float = 0.025,
    close_ticks: int = 3,
    max_ticks: int = 100,
    descent_step_m: float = 0.002,
    contact_hold_ticks: int = 0,
    contact_offset_xy_m: Sequence[float] | None = None,
    contact_settle_ticks: int = 0,
    contact_settle_m: float = 0.0015,
    approach_path: str = "direct",
    role: str = "once",
    button_id: str | None = None,
) -> SkillResult:
    """Execute one bounded vertical contact press on a measured fixed control with latch protection."""
    _validate_press_params(
        hover_m=hover_m,
        overtravel_m=overtravel_m,
        tcp_offset_m=tcp_offset_m,
        retreat_m=retreat_m,
        step_m=step_m,
        close_ticks=close_ticks,
        max_ticks=max_ticks,
        descent_step_m=descent_step_m,
        contact_hold_ticks=contact_hold_ticks,
        contact_settle_ticks=contact_settle_ticks,
        contact_settle_m=contact_settle_m,
        approach_path=approach_path,
    )
    if ctx.held is not None:
        raise NeedObservation("Contact requires an empty hand")

    ctx.refresh()
    info = extract_target_geometry(target)
    bid = str(button_id or info["id"])
    token = f"contact_attempted:{bid}" + ("" if role == "once" else f":{role}")
    if token in ctx.evidence.latches:
        raise NeedObservation("Contact already attempted for this role; verify state before repeating")

    start = ctx.current.ref
    xy = info["xyz"][:2].copy()
    top = float(info["top_z"])
    if contact_offset_xy_m is not None:
        off = np.asarray(contact_offset_xy_m, float)
        if off.shape != (2,) or not np.isfinite(off).all():
            raise ValueError("contact_offset_xy_m requires two finite offsets")
        xy += off
    target_z = top + tcp_offset_m - overtravel_m
    contact_refs = []
    minimum_z = float(ctx.current.tcp[2])
    ticks = 0
    cur_step_m = float(step_m)
    active_deadline = deadline_step

    clearance_source = None
    if approach_path in ("observed_clearance", "current_height_clearance"):
        now = ctx.current.ref
        sources = [
            o
            for o in ctx.observations.values()
            if (o.ref.episode, o.ref.trial, o.ref.phase) == (now.episode, now.trial, now.phase)
        ]
        if not sources:
            raise NeedObservation("Control clearance requires an observed pose in this trial and phase")
        clearance_source = ctx.current if approach_path == "current_height_clearance" else min(sources, key=lambda o: o.ref.index)

    def advance(position: Any) -> None:
        nonlocal ticks, minimum_z
        if active_deadline is not None and ctx.current.ref.step >= active_deadline:
            raise NeedObservation("Contact motion deadline reached")
        if ticks >= max_ticks:
            raise NeedObservation("Bounded contact controller exhausted")
        delta = np.asarray(position, float) - ctx.current.tcp[:3]
        cmd_pos = ctx.current.tcp[:3] + delta * min(1.0, cur_step_m / max(float(np.linalg.norm(delta)), 1e-9))
        with ctx.control_deadline(active_deadline):
            ctx.act(np.r_[cmd_pos, top_down(), -1.0])
        ticks += 1
        minimum_z = min(minimum_z, float(ctx.current.tcp[2]))

    for _ in range(int(close_ticks)):
        advance(ctx.current.tcp[:3])
    hover = np.r_[xy, top + hover_m]
    if clearance_source is not None:
        clearance = max(float(ctx.current.tcp[2]), float(clearance_source.tcp[2]), float(hover[2]))
        for wp in (np.r_[ctx.current.tcp[:2], clearance], np.r_[xy, clearance]):
            while float(np.linalg.norm(ctx.current.tcp[:3] - wp)) > 0.006:
                advance(wp)
    while float(np.linalg.norm(ctx.current.tcp[:3] - hover)) > 0.006:
        advance(hover)
    ctx.evidence.latch(token)

    contact_start = np.r_[xy, top + 0.004]
    while float(np.linalg.norm(ctx.current.tcp[:3] - contact_start)) > 0.004:
        advance(contact_start)

    cur_step_m = float(descent_step_m)
    contact = np.r_[xy, target_z]
    stalled = 0
    last_err = float("inf")
    settle_positions: list[np.ndarray] = []
    while float(np.linalg.norm(ctx.current.tcp[:3] - contact)) > 0.002:
        if active_deadline is not None and ctx.current.ref.step >= active_deadline:
            if float(ctx.current.tcp[2]) <= top - 0.006:
                break
            raise NeedObservation("Contact motion deadline reached before measured descent")
        advance(contact)
        contact_refs.append(ctx.current.ref)
        err = float(np.linalg.norm(ctx.current.tcp[:3] - contact))
        stalled = stalled + 1 if err >= last_err - 0.0001 else 0
        last_err = err
        if stalled >= 6 and float(ctx.current.tcp[2]) <= top + 0.008:
            break
        if contact_settle_ticks:
            settle_positions.append(ctx.current.tcp[:3].copy())
            settle_positions = settle_positions[-contact_settle_ticks:]
            if _is_contact_settled(
                settle_positions,
                tcp_z=float(ctx.current.tcp[2]),
                top_z=top,
                settle_ticks=contact_settle_ticks,
                settle_m=contact_settle_m,
            ):
                break

    for _ in range(int(contact_hold_ticks)):
        advance(contact)
        contact_refs.append(ctx.current.ref)
    contact_refs.append(ctx.current.ref)

    proof = ctx.evidence.add(
        "bounded_button_contact",
        bid,
        [start, *contact_refs],
        {
            "anchor_top_m": top,
            "target_tcp_z_m": target_z,
            "contact_xy_m": xy.tolist(),
            "minimum_tcp_z_m": minimum_z,
            "depression_from_top_m": round(float(top - minimum_z), 5),
        },
    )
    active_deadline = None
    cur_step_m = float(step_m)
    retreat = np.r_[xy, max(top + retreat_m, float(ctx.current.tcp[2]) + retreat_m)]
    while float(np.linalg.norm(ctx.current.tcp[:3] - retreat)) > 0.006:
        advance(retreat)
    ctx.hold(2, -1)
    return SkillResult(
        SkillStatus.VERIFIED,
        "bounded_contact_attempt_completed",
        [proof],
        steps_used=max(0, ctx.current.ref.step - start.step),
        data={
            "button_id": bid,
            "anchor_top_m": top,
            "minimum_tcp_z_m": minimum_z,
            "target_tcp_z_m": target_z,
            "depression_from_top_m": round(float(top - minimum_z), 5),
        },
    )


def follow_path(
    ctx: Any,
    waypoints: Sequence[Any],
    *,
    gripper: int = 0,
    max_step_m: float = 0.012,
    tolerance_m: float = 0.004,
    max_ticks_per_waypoint: int = 60,
    stop_condition: Callable[[Observation], bool] | None = None,
) -> SkillResult:
    """Execute a bounded sequence of 3D positions or 6-DoF TCP poses with optional live stop predicate."""
    start_step = ctx.current.ref.step
    completed = 0
    for wp in waypoints:
        arr = np.asarray(wp, float)
        if arr.shape == (3,):
            xyz, rpy = arr, None
        elif arr.shape == (6,):
            xyz, rpy = arr[:3], arr[3:6]
        else:
            raise ValueError("Waypoints must be 3D xyz or 6D xyz+rpy arrays")
        ctx.move(xyz, rpy, gripper=gripper, tolerance_m=tolerance_m, max_step_m=max_step_m, max_ticks=max_ticks_per_waypoint)
        completed += 1
        if stop_condition is not None and stop_condition(ctx.current):
            return SkillResult(
                SkillStatus.VERIFIED,
                "path_stop_condition_met",
                steps_used=max(0, ctx.current.ref.step - start_step),
                data={"waypoints_completed": completed, "stopped_early": True},
            )
    return SkillResult(
        SkillStatus.VERIFIED,
        "path_completed",
        steps_used=max(0, ctx.current.ref.step - start_step),
        data={"waypoints_completed": completed, "stopped_early": False},
    )


def servo_intercept(
    ctx: Any,
    measure_fn: Callable[[Observation], Any],
    *,
    hover_m: float = 0.07,
    contact_depth_m: float = 0.015,
    lift_m: float = 0.08,
    yaw: float | None = None,
    step_m: float = 0.025,
    lead_s: float = 0.10,
    contact_alignment_m: float = 0.012,
    close_ticks: int = 10,
    max_ticks: int = 180,
    max_missed_ticks: int = 5,
) -> SkillResult:
    """Closed-loop RGB-D visual servoing to track, descend onto, and grasp a moving object."""
    if ctx.held is not None:
        raise NeedObservation("Moving capture requires an empty hand")
    start_step = ctx.current.ref.step
    model = MotionModel(kind="auto")
    missed = 0
    stage = "approach"
    last_info: dict[str, Any] | None = None
    rpy = top_down(float(yaw) if yaw is not None else float(ctx.current.tcp[5]))

    ctx.hold(1, 1)
    for _ in range(int(max_ticks)):
        try:
            info = extract_target_geometry(measure_fn(ctx.current))
            missed = 0
            last_info = info
            if not model.times or ctx.current.ref.time_s > model.times[-1]:
                model.add(ctx.current.ref.time_s, info["xyz"])
        except NeedObservation:
            missed += 1
            if stage != "approach" or missed > max_missed_ticks or last_info is None:
                raise
            ctx.hold(1, 1)
            continue

        pred_xyz, unc = model.predict(ctx.current.ref.time_s + lead_s) if model.fit else (info["xyz"], 0.0)
        aim_xy = pred_xyz[:2] if unc <= 0.025 else info["xyz"][:2]
        top_z = float(info["top_z"])
        xy_err = float(np.linalg.norm(ctx.current.tcp[:2] - aim_xy))

        if stage == "approach":
            desired = np.r_[aim_xy, top_z + hover_m]
            if xy_err <= contact_alignment_m and abs(float(ctx.current.tcp[2]) - (top_z + hover_m)) <= 0.02:
                stage = "descend"
        else:
            desired = np.r_[aim_xy, top_z - contact_depth_m]
            if xy_err <= contact_alignment_m and abs(float(ctx.current.tcp[2]) - desired[2]) <= 0.008:
                before = ctx.current
                ctx.hold(int(close_ticks), -1)
                ctx.held = {"id": info["id"], "state": "uncertain", "offset": (info["xyz"] - before.tcp[:3]).tolist()}
                ctx.move(ctx.current.tcp[:3] + np.array([0.0, 0.0, lift_m]), rpy, gripper=-1, max_step_m=0.008)
                ctx.hold(2, -1)
                width = float(np.mean(ctx.current.fingers_m)) if len(ctx.current.fingers_m) else 0.0
                cfg = ctx.judgment.config
                ok = bool(cfg.finger_closed_m < width < cfg.finger_open_m and (ctx.current.tcp[2] - before.tcp[2]) >= cfg.lift_m)
                eid = ctx.evidence.add("servo_intercept", info["id"], [before.ref, ctx.current.ref], {"finger_m": width, "ok": ok})
                if ok:
                    ctx.held["state"] = "verified"
                    ctx.held["bottom_offset"] = float(info["bottom_z"] - before.tcp[2])
                    return SkillResult(SkillStatus.VERIFIED, "moving_capture_verified", [eid], steps_used=max(0, ctx.current.ref.step - start_step))
                return SkillResult(SkillStatus.RECOVERABLE_FAILURE, "moving_capture_not_proven", [eid], steps_used=max(0, ctx.current.ref.step - start_step))

        delta = desired - ctx.current.tcp[:3]
        cmd_pos = ctx.current.tcp[:3] + delta * min(1.0, float(step_m) / max(float(np.linalg.norm(delta)), 1e-9))
        ctx.act(np.r_[cmd_pos, rpy, 1.0])

    return SkillResult(SkillStatus.NEEDS_OBSERVATION, "servo_intercept_timeout", steps_used=max(0, ctx.current.ref.step - start_step))
