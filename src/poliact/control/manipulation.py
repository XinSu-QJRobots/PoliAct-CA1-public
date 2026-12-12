"""Pick, place, lift-return, and release-recovery manipulation primitives."""
from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

import numpy as np

from ..contracts import Detection, NeedObservation, Observation, SkillResult, SkillStatus, bounded
from ..perception.geometry import grasp_yaw, top_down, top_rectangle_yaw
from .motion import MotionModel
from .observation import extract_target_geometry


def grasp(
    ctx: Any,
    target: Any,
    *,
    hover_m: float = 0.07,
    lift_m: float = 0.08,
    contact_depth_m: float = 0.015,
    yaw: float | None = None,
    yaw_mode: str = "axis",
    close_ticks: int = 12,
    position_reference: str = "centroid",
    source_support_z: float | None = None,
    lift_observation_retries: int = 0,
    lift_observation_step_m: float = 0.015,
    measure_fn: Callable[[Observation], Any] | None = None,
) -> SkillResult:
    """Grasp a measured 3D object and verify rigid lift via proprioception and optional re-observation."""
    bounded(lift_observation_retries, 0, 3, "lift_observation_retries", True)
    bounded(lift_observation_step_m, 0.005, 0.025, "lift_observation_step_m")
    if position_reference not in ("centroid", "top_surface"):
        raise ValueError("position_reference must be 'centroid' or 'top_surface'")
    if ctx.held is not None:
        raise NeedObservation("Hand already holds or may hold an object")

    start_step = ctx.current.ref.step
    info = extract_target_geometry(target)
    d0: Detection | None = info["detection"]
    oid = info["id"]
    point = info["xyz"].copy()
    top = float(info["top_z"])
    surface_ref = None
    if position_reference == "top_surface" and d0 is not None:
        surface_ref = ctx.perception.top_surface_anchor(ctx.current, d0)
        point = np.asarray(surface_ref["xyz_m"], float)
        top = float(point[2])

    if yaw is not None:
        chosen_yaw = float(yaw)
    elif yaw_mode == "top_rectangle" and surface_ref is not None:
        chosen_yaw = top_rectangle_yaw(ctx.current, surface_ref, float(ctx.current.tcp[5]))
    elif d0 is not None:
        chosen_yaw = grasp_yaw(d0, float(ctx.current.tcp[5]))
    else:
        chosen_yaw = float(ctx.current.tcp[5])
    rpy = top_down(chosen_yaw)

    ctx.hold(3, 1)
    ctx.move([point[0], point[1], top + hover_m], rpy, gripper=1)

    if measure_fn is not None:
        refreshed = extract_target_geometry(measure_fn(ctx.current))
        if surface_ref is not None and float(np.linalg.norm(refreshed["xyz"] - info["xyz"])) > 0.035:
            raise NeedObservation("Static grasp target moved before contact; remeasure reference")
        if surface_ref is None:
            point = refreshed["xyz"].copy()
            top = float(refreshed["top_z"])
        d0 = refreshed["detection"] or d0

    contact = np.r_[point[:2], top - contact_depth_m]
    ctx.move(contact, rpy, gripper=1, tolerance_m=0.003, max_step_m=0.006)
    ctx.hold(int(close_ticks), -1)
    before = ctx.current
    ctx.held = {"id": oid, "state": "uncertain", "offset": (point - before.tcp[:3]).tolist()}

    ctx.move(ctx.current.tcp[:3] + np.array([0.0, 0.0, lift_m]), rpy, gripper=-1, max_step_m=0.006)
    ctx.hold(2, -1)

    width = float(np.mean(ctx.current.fingers_m)) if len(ctx.current.fingers_m) else 0.0
    cfg = ctx.judgment.config
    finger_holding = bool(cfg.finger_closed_m < width < cfg.finger_open_m)

    after_det: Detection | None = None
    if measure_fn is not None and d0 is not None:
        for recovery in range(lift_observation_retries + 1):
            try:
                after_info = extract_target_geometry(measure_fn(ctx.current))
                after_det = after_info["detection"]
                if after_det is not None:
                    break
            except NeedObservation:
                pass
            if recovery >= lift_observation_retries or not finger_holding:
                break
            ctx.move(ctx.current.tcp[:3] + np.array([0.0, 0.0, lift_observation_step_m]), rpy, gripper=-1, max_step_m=0.006)
            ctx.hold(2, -1)
            width = float(np.mean(ctx.current.fingers_m)) if len(ctx.current.fingers_m) else 0.0
            finger_holding = bool(cfg.finger_closed_m < width < cfg.finger_open_m)

    if after_det is not None and d0 is not None:
        verdict = ctx.judgment.held(before, ctx.current, d0, after_det)
        proof_refs = [d0.ref, before.ref, ctx.current.ref]
        if not verdict.accepted and finger_holding and (after_det.xyz[2] - d0.xyz[2]) >= cfg.lift_m:
            samples = [(ctx.current, deepcopy(after_det))]
            pose = ctx.current.tcp.copy()
            for dest in (pose[:3] + np.array([0.0, 0.0, 0.025]), pose[:3]):
                ctx.move(dest, pose[3:], gripper=-1, max_step_m=0.006)
                ctx.hold(2, -1)
                probe_info = extract_target_geometry(measure_fn(ctx.current))  # type: ignore[misc]
                if probe_info["detection"] is None:
                    break
                samples.append((ctx.current, deepcopy(probe_info["detection"])))
            if len(samples) == 3:
                verdict = ctx.judgment.attachment_probe(samples)
                proof_refs.extend(o.ref for o, _ in samples[1:])
                after_det = samples[-1][1]
        accepted = verdict.accepted
        measurements = verdict.measurements
        reason = verdict.reason
        final_offset = (after_det.xyz - ctx.current.tcp[:3]).tolist()
    else:
        lifted_dz = float(ctx.current.tcp[2] - before.tcp[2])
        accepted = bool(finger_holding and lifted_dz >= cfg.lift_m)
        measurements = {"tcp_lift_m": lifted_dz, "finger_m": width, "visual_reobserved": False}
        reason = "finger_lift_verified" if accepted else "grasp_not_proven"
        proof_refs = [before.ref, ctx.current.ref]
        final_offset = (point - before.tcp[:3]).tolist()

    eid = ctx.evidence.add("grasp_verification", oid, proof_refs, measurements)
    steps_used = max(0, ctx.current.ref.step - start_step)
    if not accepted:
        return SkillResult(SkillStatus.RECOVERABLE_FAILURE, reason, [eid], steps_used=steps_used, data=measurements)

    bottom_z = source_support_z if source_support_z is not None else float(info["bottom_z"])
    ctx.held = {
        "id": oid,
        "state": "verified",
        "offset": final_offset,
        "bottom_offset": float(bottom_z - before.tcp[2]),
        "source_tcp_z": float(before.tcp[2]),
        "source_support_z": source_support_z,
        "evidence": eid,
    }
    return SkillResult(SkillStatus.VERIFIED, reason, [eid], steps_used=steps_used, data={"object": oid, **measurements})


def place(
    ctx: Any,
    target: Any,
    *,
    hover_m: float = 0.06,
    retreat_m: float = 0.06,
    settle_ticks: int = 5,
    release_ticks: int = 10,
    position_tolerance_m: float = 0.006,
    clearance_z_m: float = 0.002,
    motion_model: MotionModel | None = None,
    measure_fn: Callable[[Observation], Any] | None = None,
    object_measure_fn: Callable[[Observation], Any] | None = None,
) -> SkillResult:
    """Release a verified held object onto a measured static or moving target and verify retreat."""
    if not ctx.held or ctx.held.get("state") != "verified":
        raise NeedObservation("Verified held object required")
    start_step = ctx.current.ref.step
    oid = str(ctx.held["id"])
    held = dict(ctx.held)
    dest = extract_target_geometry(target)
    offset = np.asarray(held["offset"], float)
    support = float(dest["top_z"])
    position = dest["xyz"].copy()

    if motion_model is not None and motion_model.fit:
        arrival = ctx.current.ref.time_s + ctx.durations.estimate(ctx.current.tcp[:3], position) + 0.3
        position, uncertainty = motion_model.predict(arrival)
        if uncertainty > 0.02:
            raise NeedObservation("Dynamic target prediction too uncertain")

    tcp_xy = position[:2] - offset[:2]
    release_z = support - float(held["bottom_offset"]) + float(clearance_z_m)
    ctx.move([*tcp_xy, release_z + hover_m], gripper=-1)

    if measure_fn is not None:
        dest = extract_target_geometry(measure_fn(ctx.current))
        support = float(dest["top_z"])
        position = dest["xyz"].copy()
        if motion_model is not None and motion_model.fit:
            delay = ctx.durations.estimate(ctx.current.tcp[:3], [*position[:2], release_z]) + 0.3
            position, uncertainty = motion_model.predict(ctx.current.ref.time_s + delay)
            if uncertainty > 0.02:
                raise NeedObservation("Re-anchored dynamic target prediction unresolved")
        tcp_xy = position[:2] - offset[:2]
        release_z = support - float(held["bottom_offset"]) + float(clearance_z_m)

    ctx.move([*tcp_xy, release_z], gripper=-1, tolerance_m=float(position_tolerance_m), max_step_m=0.005)
    release_ref = ctx.current.ref
    release_height = float(ctx.current.tcp[2])
    ctx.held = {"id": oid, "state": "release_unverified", "release_position": (ctx.current.tcp[:3] + offset).tolist()}
    ctx.hold(int(release_ticks), 1)
    ctx.move(ctx.current.tcp[:3] + np.array([0.0, 0.0, retreat_m]), gripper=1, max_step_m=0.006)
    ctx.hold(int(settle_ticks), 1)

    obj_det: Detection | None = None
    if object_measure_fn is not None:
        try:
            obj_det = extract_target_geometry(object_measure_fn(ctx.current))["detection"]
        except NeedObservation:
            obj_det = None
    verdict_rel = ctx.judgment.released(ctx.current, obj_det, support, release_tcp_z=release_height)
    measurements = dict(verdict_rel.measurements)
    accepted = verdict_rel.accepted
    if obj_det is not None and dest["detection"] is not None:
        verdict_on = ctx.judgment.on_target(obj_det, dest["detection"])
        measurements.update(verdict_on.measurements)
        accepted = accepted and verdict_on.accepted

    eid = ctx.evidence.add("placement_verification", oid, [release_ref, ctx.current.ref], measurements)
    steps_used = max(0, ctx.current.ref.step - start_step)
    if not accepted:
        return SkillResult(SkillStatus.RECOVERABLE_FAILURE, "placement_not_proven", [eid], steps_used=steps_used, data=measurements)
    ctx.held = None
    return SkillResult(
        SkillStatus.VERIFIED,
        "released_and_retreat_verified",
        [eid],
        steps_used=steps_used,
        data={"object": oid, **measurements},
    )


def release_recovery(ctx: Any, *, retreat_m: float = 0.06, release_ticks: int = 10) -> SkillResult:
    """Explicit recovery release when held state is uncertain."""
    if ctx.held is None:
        return SkillResult(SkillStatus.VERIFIED, "already_empty")
    start_step = ctx.current.ref.step
    oid = str(ctx.held.get("id", "unknown"))
    ctx.hold(int(release_ticks), 1)
    ctx.move(ctx.current.tcp[:3] + np.array([0.0, 0.0, retreat_m]), gripper=1)
    width = float(np.mean(ctx.current.fingers_m)) if len(ctx.current.fingers_m) else 0.0
    ok = width >= ctx.judgment.config.finger_open_m
    eid = ctx.evidence.add("recovery_release", oid, [ctx.current.ref], {"finger_m": width})
    if ok:
        ctx.held = None
        return SkillResult(SkillStatus.VERIFIED, "recovery_release_verified", [eid], steps_used=max(0, ctx.current.ref.step - start_step))
    return SkillResult(SkillStatus.NEEDS_OBSERVATION, "recovery_release_unresolved", [eid], steps_used=max(0, ctx.current.ref.step - start_step))


def pick_place(
    ctx: Any,
    source: Any,
    target: Any,
    *,
    grasp_kwargs: dict[str, Any] | None = None,
    place_kwargs: dict[str, Any] | None = None,
) -> SkillResult:
    """Compose verified grasp and place."""
    g_res = grasp(ctx, source, **(grasp_kwargs or {}))
    if not g_res.verified:
        return g_res
    p_res = place(ctx, target, **(place_kwargs or {}))
    p_res.steps_used += g_res.steps_used
    return p_res


def lift_return(
    ctx: Any,
    target: Any,
    *,
    hold_top_ticks: int = 0,
    grasp_kwargs: dict[str, Any] | None = None,
    place_kwargs: dict[str, Any] | None = None,
) -> SkillResult:
    """Lift a measured object from its observed support plane and return it to the same origin."""
    info = extract_target_geometry(target)
    support_det = ctx.perception.support_patch(ctx.current, info["xyz"])
    support_z = float(support_det.features["top_z"])
    g_kw = dict(grasp_kwargs or {})
    g_kw.setdefault("source_support_z", support_z)
    g_res = grasp(ctx, target, **g_kw)
    if not g_res.verified:
        return g_res
    if hold_top_ticks > 0:
        ctx.hold(int(hold_top_ticks), -1)
    return_target = {"id": "origin_support", "xyz": np.r_[info["xyz"][:2], support_z], "top_z": support_z, "size": info["size"]}
    p_res = place(ctx, return_target, **(place_kwargs or {}))
    p_res.steps_used += g_res.steps_used
    return p_res
