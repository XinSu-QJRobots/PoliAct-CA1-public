"""Workspace observation, target geometry normalization, and multi-frame static confirmation."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import Detection, NeedObservation, SkillResult, SkillStatus, bounded
from ..perception.scene import projected_roi


def extract_target_geometry(target: Any) -> dict[str, Any]:
    """Normalize a Detection, EntityState, dict, or 3D point into {xyz, top_z, bottom_z, size, detection, id}."""
    if isinstance(target, Detection):
        xyz = np.asarray(target.xyz, float).copy()
        size = np.asarray(target.size, float).copy()
        top_z = float(target.features.get("top_z", xyz[2] + size[2] / 2.0))
        bottom_z = float(target.features.get("bottom_z", xyz[2] - size[2] / 2.0))
        return {
            "id": str(target.features.get("semantic_label") or id(target)),
            "xyz": xyz,
            "size": size,
            "top_z": top_z,
            "bottom_z": bottom_z,
            "detection": target,
        }
    # Duck-type EntityState from poliact.tracker.harness
    if hasattr(target, "visibility") and hasattr(target, "xyz"):
        if getattr(target, "visibility", None) != "observed" or not getattr(target, "actionable", False) or target.xyz is None:
            raise NeedObservation(f"Tracked target {getattr(target, 'track_id', '')!r} is not freshly observed/actionable")
        raw = getattr(target, "raw_detection", None)
        if isinstance(raw, Detection):
            info = extract_target_geometry(raw)
            info["id"] = str(getattr(target, "track_id", info["id"]))
            return info
        xyz = np.asarray(target.xyz, float).copy()
        size = np.asarray(target.size if target.size is not None else [0.04, 0.04, 0.04], float).copy()
        return {
            "id": str(getattr(target, "track_id", "entity")),
            "xyz": xyz,
            "size": size,
            "top_z": float(xyz[2] + size[2] / 2.0),
            "bottom_z": float(xyz[2] - size[2] / 2.0),
            "detection": None,
        }
    if isinstance(target, dict) and "xyz" in target:
        xyz = np.asarray(target["xyz"], float).copy()
        size = np.asarray(target.get("size", [0.04, 0.04, 0.04]), float).copy()
        top_z = float(target.get("top_z", xyz[2] + size[2] / 2.0))
        bottom_z = float(target.get("bottom_z", xyz[2] - size[2] / 2.0))
        return {
            "id": str(target.get("id", "target")),
            "xyz": xyz,
            "size": size,
            "top_z": top_z,
            "bottom_z": bottom_z,
            "detection": target.get("detection"),
        }
    arr = np.asarray(target, float)
    if arr.shape == (3,) and np.isfinite(arr).all():
        return {
            "id": "point",
            "xyz": arr.copy(),
            "size": np.array([0.04, 0.04, 0.04]),
            "top_z": float(arr[2]),
            "bottom_z": float(arr[2]),
            "detection": None,
        }
    raise ValueError("Target must be a Detection, actionable EntityState, geometry dict, or 3D xyz coordinate")


_extract_target_geometry = extract_target_geometry


def inspect_workspace(
    ctx: Any,
    *,
    settle_ticks: int = 3,
    max_ticks: int = 180,
    step_m: float = 0.025,
    transit_height_m: float | None = None,
    position_tolerance_m: float | None = None,
    rotation_tolerance_rad: float | None = None,
    step_reserve: int | None = None,
) -> SkillResult:
    """Clear hand occlusion by safely returning an empty hand to this phase's initial observed pose."""
    if ctx.held is not None:
        raise NeedObservation("Workspace inspection requires an empty hand")
    ctx.refresh()
    now = ctx.current
    if step_reserve is not None:
        bounded(step_reserve, 0, 2000, "step_reserve", True)
        if now.max_steps and now.steps_left <= step_reserve:
            return SkillResult(SkillStatus.NEEDS_OBSERVATION, "step_reserve_exhausted")
    if transit_height_m is not None:
        bounded(transit_height_m, 0.1, 0.6, "transit_height_m")
        if len(now.fingers_m) and float(np.min(now.fingers_m)) < 0.025:
            raise NeedObservation("Calibrated observation transit requires an open empty hand")
    sources = [
        o
        for o in ctx.observations.values()
        if (o.ref.episode, o.ref.trial, o.ref.phase) == (now.ref.episode, now.ref.trial, now.ref.phase)
    ]
    if not sources:
        raise NeedObservation("No reached observation pose in this phase and trial")
    initial = min(sources, key=lambda o: o.ref.index)
    home = initial.tcp.copy()
    start = now.ref
    precision: dict[str, Any] = {}
    if position_tolerance_m is not None:
        precision["tolerance_m"] = float(position_tolerance_m)
    if rotation_tolerance_rad is not None:
        precision["rotation_tolerance_rad"] = float(rotation_tolerance_rad)

    clearance = max(float(now.tcp[2]), float(home[2])) if transit_height_m is None else float(transit_height_m)
    ctx.move([*now.tcp[:2], clearance], gripper=1, max_ticks=max_ticks, max_step_m=step_m)
    orientation = home[3:] if transit_height_m is None else now.tcp[3:]
    ctx.move([*home[:2], clearance], orientation, gripper=1, max_ticks=max_ticks, max_step_m=step_m)
    if transit_height_m is not None:
        ctx.move([*home[:2], clearance], home[3:], gripper=1, max_ticks=max_ticks, max_step_m=step_m)
    ctx.move(home[:3], home[3:], gripper=1, max_ticks=max_ticks, max_step_m=step_m, **precision)
    if precision:
        for _ in range(int(settle_ticks)):
            ctx.act(np.r_[home, 1.0])
    else:
        ctx.hold(int(settle_ticks), 1)
    tol = 0.008 if position_tolerance_m is None else float(position_tolerance_m)
    if float(np.linalg.norm(ctx.current.tcp[:3] - home[:3])) > tol:
        raise NeedObservation("Reached observation pose was not recovered")
    if rotation_tolerance_rad is not None:
        angle = (Rotation.from_euler("xyz", home[3:]) * Rotation.from_euler("xyz", ctx.current.tcp[3:]).inv()).magnitude()
        if float(angle) > float(rotation_tolerance_rad):
            raise NeedObservation("Reached observation orientation was not recovered")
    eid = ctx.evidence.add(
        "active_observation_pose",
        "robot",
        [initial.ref, start, ctx.current.ref],
        {"source_pose": home.tolist(), "actual_pose": ctx.current.tcp.tolist()},
    )
    return SkillResult(
        SkillStatus.VERIFIED,
        "observation_pose_reached",
        [eid],
        steps_used=max(0, ctx.current.ref.step - start.step),
        data={"source_frame": initial.ref.index},
    )


def confirm_static(
    ctx: Any,
    detections: dict[str, Detection],
    *,
    frames: int = 3,
    tolerance_m: float = 0.010,
) -> list[str]:
    """Confirm static detections across multiple consecutive fresh RGB-D frames."""
    observed: dict[str, list[tuple[Any, np.ndarray]]] = {
        label: [(ctx.current.ref, det.xyz.copy())] for label, det in detections.items()
    }
    for _ in range(max(0, int(frames) - 1) if detections else 0):
        ctx.hold(1)
        for label, source in detections.items():
            measured: list[Detection] = []
            for view, camera in ctx.current.cameras.items():
                box = projected_roi(camera, source, padding_px=2)
                if box is None:
                    continue
                try:
                    d = ctx.perception.ground(
                        ctx.current,
                        view,
                        box,
                        kind=source.kind,
                        color=None if source.kind == "button" else source.color,
                    )
                except (ValueError, NeedObservation):
                    continue
                if float(np.linalg.norm(d.xyz - source.xyz)) <= tolerance_m:
                    measured.append(d)
            if not measured:
                raise NeedObservation(f"Static detection {label!r} lacks independent current RGB-D confirmation")
            best = min(measured, key=lambda d: float(np.linalg.norm(d.xyz - source.xyz)))
            observed[label].append((ctx.current.ref, best.xyz.copy()))
    proofs: list[str] = []
    for label, rows in observed.items():
        proofs.append(
            ctx.evidence.add(
                "static_confirmation",
                label,
                [r for r, _ in rows],
                {"label": label, "positions_m": [p.tolist() for _, p in rows], "tolerance_m": float(tolerance_m)},
            )
        )
    return proofs
