"""PoliAct-CA1: unified, task-agnostic RGB-D perception, tracking, and control."""
from .contracts import (
    Action,
    ActionRejected,
    Camera,
    Detection,
    EpisodeEnded,
    FrameRef,
    NeedObservation,
    Observation,
    RobotIO,
    SkillResult,
    SkillStatus,
    UncertainAction,
    Visibility,
    bounded,
    plain,
    vector,
)

__version__ = "0.2.0"

__all__ = [
    "Action",
    "ActionRejected",
    "Camera",
    "Detection",
    "EpisodeEnded",
    "FrameRef",
    "NeedObservation",
    "Observation",
    "RobotIO",
    "SkillResult",
    "SkillStatus",
    "UncertainAction",
    "Visibility",
    "__version__",
    "bounded",
    "plain",
    "vector",
]
