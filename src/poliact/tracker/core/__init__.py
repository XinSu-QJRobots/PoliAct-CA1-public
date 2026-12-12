"""Calibrated, CPU-only parametric physical RGB-D tracking core."""
from .spec import (
    DOMAIN_GROUPS,
    PRESETS,
    TrackerSpec,
    domain_view,
    is_spec_bundle,
    load_spec,
    load_spec_bundle,
    spec_json_schema,
    stationary_speed_of,
    validate_spec,
)
from .tracker import ParameterizedTracker, audit_robustness, build_tracker
from .types import (
    Measurement,
    ReferenceModel,
    SolveResult,
    StepOutput,
    TargetSeed,
    TrackerDiagnostics,
    Tracklet,
    TrackState,
)

__all__ = [
    "DOMAIN_GROUPS",
    "Measurement",
    "PRESETS",
    "ParameterizedTracker",
    "ReferenceModel",
    "SolveResult",
    "StepOutput",
    "TargetSeed",
    "TrackState",
    "TrackerDiagnostics",
    "TrackerSpec",
    "Tracklet",
    "audit_robustness",
    "build_tracker",
    "domain_view",
    "is_spec_bundle",
    "load_spec",
    "load_spec_bundle",
    "spec_json_schema",
    "stationary_speed_of",
    "validate_spec",
]
