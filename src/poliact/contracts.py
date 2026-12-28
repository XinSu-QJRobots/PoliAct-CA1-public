"""Sensor-only contracts and core data types.

Coordinates are world metres and XYZ intrinsic Euler RPY radians.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
import math
from typing import Any, Protocol

import numpy as np


def vector(value: Any, n: int) -> np.ndarray:
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {n} finite numbers")
    return a.copy()


def bounded(value: Any, lo: float, hi: float, name: str, integer: bool = False) -> int | float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not lo <= value <= hi
        or (integer and type(value) is not int)
    ):
        raise ValueError(f"{name} requires {lo}..{hi}" + (" integer" if integer else ""))
    return value


def plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {f.name: plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


@dataclass(frozen=True, order=True)
class FrameRef:
    episode: str
    trial: int
    phase: str
    index: int
    time_s: float
    step: int
    source_index: int | None = None

    def __post_init__(self) -> None:
        if self.phase not in ("demonstration", "execution"):
            raise ValueError("Unknown observation phase")
        if self.source_index is not None and (type(self.source_index) is not int or self.source_index < 0):
            raise ValueError("Invalid source frame index")
        if self.index < 0 or self.step < 0 or self.trial < 0 or not np.isfinite(self.time_s):
            raise ValueError("Invalid frame reference")

    @property
    def key(self) -> tuple[str, int, str, int]:
        return (self.episode, self.trial, self.phase, self.index)


def _missing_calibration() -> np.ndarray:
    # Required positional fields follow optional depth for RGB-D compatibility.
    raise TypeError("Camera requires intrinsics and camera_to_world")


@dataclass
class Camera:
    rgb: np.ndarray
    depth_m: np.ndarray | None = None
    intrinsics: np.ndarray = field(default_factory=_missing_calibration)
    camera_to_world: np.ndarray = field(default_factory=_missing_calibration)

    def __post_init__(self) -> None:
        self.rgb = np.asarray(self.rgb)
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.uint8:
            raise ValueError("Expected an H x W x 3 uint8 RGB image")
        if self.depth_m is not None:
            depth = np.asarray(self.depth_m, dtype=float)
            hw = self.rgb.shape[:2]
            if depth.shape != hw:
                if depth.ndim < 3 or depth.squeeze().shape != tuple(n for n in hw if n != 1):
                    raise ValueError("RGB/depth dimensions disagree")
                depth = depth.reshape(hw)
            self.depth_m = depth
        k = self.intrinsics = np.asarray(self.intrinsics, dtype=float)
        if k.shape != (3, 3) or not np.isfinite(k).all() or abs(np.linalg.det(k)) < 1e-12:
            raise ValueError("Invalid intrinsics")
        t = self.camera_to_world = np.asarray(self.camera_to_world, dtype=float)
        if t.shape != (4, 4) or not np.isfinite(t).all():
            raise ValueError("Invalid camera transform")
        r = t[:3, :3]
        if not np.allclose(r.T @ r, np.eye(3), atol=2e-3):
            raise ValueError("Invalid camera transform")
        if np.linalg.det(r) < 0.99:
            raise ValueError("Camera transform must preserve handedness")
        if not np.allclose(t[3], [0, 0, 0, 1]):
            raise ValueError("Invalid homogeneous transform")

    @property
    def has_depth(self) -> bool:
        return self.depth_m is not None and self.depth_m.size > 0


@dataclass
class Observation:
    ref: FrameRef
    cameras: dict[str, Camera]
    tcp: np.ndarray
    joints: np.ndarray
    fingers_m: np.ndarray
    goal: str = ""
    max_steps: int = 0
    control_dt: float = 0.05
    terminal: str | None = None
    feedback: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.tcp = vector(self.tcp, 6)
        if np.ndim(self.joints) != 1 or not len(self.joints):
            raise ValueError("Expected a non-empty joint vector")
        self.joints = vector(self.joints, len(self.joints))
        self.fingers_m = np.asarray(self.fingers_m, dtype=float).reshape(-1)
        if not np.isfinite(self.fingers_m).all() or not np.isfinite(self.control_dt) or self.control_dt <= 0:
            raise ValueError("Invalid robot state")

    @property
    def steps_left(self) -> int:
        return max(0, self.max_steps - self.ref.step)


@dataclass
class Detection:
    ref: FrameRef
    xyz: np.ndarray
    size: np.ndarray
    rgb: np.ndarray
    color: str = "unknown"
    kind: str = "object"
    views: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    points: int = 0
    covariance: np.ndarray = field(default_factory=lambda: np.eye(3) * 1e-5)
    axis: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    support_z: float | None = None
    features: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.xyz, self.size, self.rgb = (vector(v, 3) for v in (self.xyz, self.size, self.rgb))
        self.axis = vector(self.axis, 3)
        self.covariance = np.asarray(self.covariance, float).reshape(3, 3)
        if (self.size < 0).any() or not np.isfinite(self.covariance).all():
            raise ValueError("Invalid geometry")


class Visibility(str, Enum):
    OBSERVED = "observed"
    PREDICTED = "predicted"
    OCCLUDED = "occluded"
    AMBIGUOUS = "ambiguous"
    RETIRED = "retired"


class SkillStatus(str, Enum):
    VERIFIED = "verified"
    NEEDS_OBSERVATION = "needs_observation"
    RECOVERABLE_FAILURE = "recoverable_failure"
    TERMINAL = "terminal"
    FAILED = "failed"


@dataclass
class SkillResult:
    status: SkillStatus
    reason: str
    evidence: list[str] = field(default_factory=list)
    steps_used: int = 0
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def verified(self) -> bool:
        return self.status == SkillStatus.VERIFIED


@dataclass
class Action:
    """One native joint/pose/waypoint command. Grip: -1 close, 0 keep, +1 open."""

    mode: str
    values: np.ndarray
    action_id: str

    def __post_init__(self) -> None:
        if self.mode not in ("ee_pose", "joint_angle", "waypoint", "joint_servo", "osc_delta"):
            raise ValueError("Unknown action mode")
        a = np.asarray(self.values, float)
        if a.ndim != 1 or len(a) not in (7, 8) or not np.isfinite(a).all() or not self.action_id:
            raise ValueError("Invalid action")
        if self.mode in ("ee_pose", "waypoint", "osc_delta") and len(a) != 7:
            raise ValueError(f"{self.mode} commands require 7 values")
        if self.mode == "joint_angle" and len(a) != 8:
            raise ValueError("Joint commands require 8 values (7 arm joints + gripper)")
        if not -1.0 <= float(a[-1]) <= 1.0:
            raise ValueError("Invalid gripper command")
        self.values = a


class RobotIO(Protocol):
    def observe(self) -> Observation: ...
    def history(self, after: FrameRef | None = None) -> list[Observation]: ...
    def act(self, action: Action) -> Observation: ...
    def action_status(self, action_id: str) -> dict[str, Any]: ...
    def close(self) -> None: ...


class UncertainAction(RuntimeError):
    """A command may have executed; do not blindly retry."""


class NeedObservation(RuntimeError):
    """Additional calibrated observation is required before proceeding."""


class ActionRejected(NeedObservation):
    """Inverse kinematics refused a command before stepping."""

    def __init__(self, message: str, rejection: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.rejection = rejection


class EpisodeEnded(RuntimeError):
    """Episode reached native terminal status or execution budget limit."""
