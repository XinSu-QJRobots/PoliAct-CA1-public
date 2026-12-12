"""Timestamped 3D motion prediction, robot travel-duration estimation, and IK step recovery."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import ActionRejected, FrameRef, NeedObservation, UncertainAction, bounded, plain


@dataclass
class MotionModel:
    """Online 3D trajectory predictor (static, linear, or periodic) fitted in real seconds."""

    times: list[float] = field(default_factory=list)
    positions: list[np.ndarray] = field(default_factory=list)
    max_samples: int = 80
    kind: str = "auto"
    period_bounds: tuple[float, float] = (0.5, 30.0)
    fit: dict[str, Any] = field(default_factory=dict)

    def add(self, time_s: float, xyz: Any) -> None:
        t = float(time_s)
        p = np.asarray(xyz, float)
        if p.shape != (3,) or not np.isfinite(p).all() or not np.isfinite(t):
            raise ValueError("Finite timestamped 3D position required")
        if self.times and t <= self.times[-1]:
            raise ValueError("Motion samples must have strictly increasing timestamps")
        self.times.append(t)
        self.positions.append(p.copy())
        self.times = self.times[-self.max_samples :]
        self.positions = self.positions[-self.max_samples :]
        self._fit()

    def _fit(self) -> None:
        t = np.asarray(self.times, float)
        p = np.asarray(self.positions, float)
        origin = float(t[-1])
        x = t - origin
        self.fit = {"kind": "static", "origin": origin, "center": p[-1], "residual": 0.005, "velocity": np.zeros(3)}
        if self.kind == "static" or float(np.linalg.norm(p - p[-1], axis=1).max()) < 0.003:
            self.fit["center"] = np.median(p, axis=0)
            self.fit["residual"] = float(np.linalg.norm(p - self.fit["center"], axis=1).max()) + 0.001
            return
        if len(t) < 3 or float(np.ptp(t)) < 0.08:
            return
        a = np.c_[np.ones(len(x)), x]
        coef = np.linalg.lstsq(a, p, rcond=None)[0]
        residuals = np.linalg.norm(a @ coef - p, axis=1)
        self.fit = {
            "kind": "linear",
            "origin": origin,
            "coef": coef,
            "residual": float(np.quantile(residuals, 0.9)),
            "velocity": coef[1],
        }
        if self.kind not in ("auto", "periodic") or len(t) < 12 or float(np.ptp(t)) < 1.0:
            return
        split = max(8, int(0.75 * len(t)))
        if split >= len(t):
            return
        lin = np.linalg.lstsq(a[:split], p[:split], rcond=None)[0]
        linear_error = float(np.mean((a[split:] @ lin - p[split:]) ** 2))
        best = None
        for period in np.geomspace(*self.period_bounds, 140):
            b = np.c_[np.ones(len(x)), np.sin(2 * np.pi * x / period), np.cos(2 * np.pi * x / period)]
            c = np.linalg.lstsq(b[:split], p[:split], rcond=None)[0]
            error = float(np.mean((b[split:] @ c - p[split:]) ** 2))
            if best is None or error < best[0]:
                best = (error, float(period), b)
        if best is not None and (self.kind == "periodic" or best[0] < linear_error * 0.65):
            _, period, b = best
            c = np.linalg.lstsq(b, p, rcond=None)[0]
            self.fit = {
                "kind": "periodic",
                "origin": origin,
                "period": period,
                "coef": c,
                "residual": float(np.sqrt(np.mean((b @ c - p) ** 2))),
            }

    def predict(self, time_s: float) -> tuple[np.ndarray, float]:
        if not self.fit:
            raise ValueError("No observed motion samples")
        f = self.fit
        x = float(time_s) - float(f["origin"])
        if f["kind"] == "static":
            p = f["center"]
        elif f["kind"] == "linear":
            p = np.array([1.0, x]) @ f["coef"]
        else:
            p = np.array([1.0, np.sin(2 * np.pi * x / f["period"]), np.cos(2 * np.pi * x / f["period"])]) @ f["coef"]
        uncertainty = float(f["residual"]) + 0.002 + max(0.0, x) * (0.008 if f["kind"] != "periodic" else 0.015)
        return np.asarray(p, float).copy(), float(uncertainty)


@dataclass
class DurationModel:
    """Online robot displacement-time estimator fitted from measured step durations."""

    samples: list[list[float]] = field(default_factory=list)
    conservative_speed_m_s: float = 0.08

    def add(self, start: Any, end: Any, elapsed_s: float) -> None:
        if elapsed_s > 0:
            delta = np.abs(np.asarray(end, float) - np.asarray(start, float))
            self.samples.append([float(np.linalg.norm(delta[:2])), float(delta[2]), float(elapsed_s)])
            self.samples = self.samples[-40:]

    def estimate(self, start: Any, end: Any) -> float:
        delta = np.abs(np.asarray(end, float) - np.asarray(start, float))
        if len(self.samples) < 4:
            return 0.25 + float(np.linalg.norm(delta)) / self.conservative_speed_m_s
        rows = np.asarray(self.samples, float)
        coef = np.maximum(0.0, np.linalg.lstsq(np.c_[np.ones(len(rows)), rows[:, :2]], rows[:, 2], rcond=None)[0])
        return max(0.1, float(np.array([1.0, float(np.linalg.norm(delta[:2])), float(delta[2])]) @ coef))


@dataclass(frozen=True)
class MotionRecoveryPolicy:
    """Bounded Cartesian step reduction policy triggered only after certified unexecuted IK rejection."""

    scope: tuple[str, int, str]
    max_backoffs: int = 3
    min_translation_m: float = 0.002
    min_rotation_rad: float = 0.01

    def __post_init__(self) -> None:
        bounded(self.max_backoffs, 1, 3, "max_backoffs", True)
        bounded(self.min_translation_m, 0.001, 0.01, "min_translation_m")
        bounded(self.min_rotation_rad, 0.001, 0.05, "min_rotation_rad")


def ref_scope(ref: FrameRef) -> tuple[str, int, str]:
    return (ref.episode, ref.trial, ref.phase)


def rejection_record(action_id: str, ref: FrameRef) -> dict[str, Any]:
    return {
        "state": "not_executed",
        "stage": "public_inverse_kinematics",
        "action_id": action_id,
        "source_ref": plain(ref),
    }


def verify_rejection(record: Any, action_id: str, ref: FrameRef) -> None:
    if (
        not isinstance(record, dict)
        or record.get("state") != "not_executed"
        or record.get("stage") != "public_inverse_kinematics"
        or record.get("action_id") != action_id
        or record.get("source_ref") != plain(ref)
    ):
        raise UncertainAction("Action rejection lacks matching pre-execution metadata")


def act_with_recovery(ctx: Any, values: Any, mode: str) -> Any:
    """Execute one Cartesian step with bounded step halving on certified pre-execution IK rejection."""
    policy: MotionRecoveryPolicy = ctx.motion_recovery
    if policy.scope != ref_scope(ctx.current.ref):
        raise NeedObservation("Motion recovery belongs to another trial or phase")
    if mode not in ("ee_pose", "joint_servo"):
        return ctx._act_once(values, mode)
    original = np.asarray(values, float)
    before = ctx.current
    start_ref = before.ref
    pose = before.tcp.copy()
    fingers = before.fingers_m.copy()
    joints = before.joints.copy()
    delta = original[:3] - pose[:3]
    rotation = Rotation.from_euler("xyz", original[3:6]) * Rotation.from_euler("xyz", pose[3:]).inv()
    requested = original.copy()
    for attempt in range(policy.max_backoffs + 1):
        try:
            return ctx._act_once(requested, mode)
        except ActionRejected:
            if attempt == policy.max_backoffs:
                raise
            ctx.refresh()
            if (
                ctx.current.ref.key != start_ref.key
                or not np.array_equal(ctx.current.tcp, pose)
                or not np.array_equal(ctx.current.fingers_m, fingers)
                or not np.array_equal(ctx.current.joints, joints)
            ):
                raise UncertainAction("Robot state changed after pre-execution rejection")
            fraction = 0.5 ** (attempt + 1)
            if (
                float(np.linalg.norm(delta)) * fraction < policy.min_translation_m
                and float(rotation.magnitude()) * fraction < policy.min_rotation_rad
            ):
                raise
            rpy = (Rotation.from_rotvec(rotation.as_rotvec() * fraction) * Rotation.from_euler("xyz", pose[3:])).as_euler("xyz")
            requested = np.r_[pose[:3] + delta * fraction, rpy, original[-1]]
            ctx.log(
                "cartesian_step_reduced",
                source_ref=start_ref,
                attempt=attempt + 1,
                fraction=fraction,
                original_command=original.tolist(),
                reduced_command=requested.tolist(),
                native_action_executed=False,
            )
    raise NeedObservation("Bounded motion recovery exhausted")
