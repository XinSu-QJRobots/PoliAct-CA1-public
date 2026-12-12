"""Physical tracker specification and scale-relative parameters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from poliact.tracker import PRESETS, TrackerSpec, load_spec, stationary_speed_of, validate_spec


# Physically grounded closed-population tracker specification for visually similar
# movable tabletop blocks under arm occlusion and manipulation:
# - Closed population + appearance_weight=0.0: visually identical blocks, conserved count.
# - manipulated_targets=True: models held/lifted blocks cleanly during pick-and-return.
# - direction="forward": strictly causal online filtering with bounded latency.
# - concealment_window_s=2.0, occlusion_survival_weight=3.0, birth_cost=9.0,
#   min_visible_fraction=0.25: preserve identities across robot-arm line-of-sight occlusion.
# - geometry_weight=1.5, clutter_max_duration_s=1.5: separate volumetric blocks from the
#   wider flat button and transient robot-arm detections.
# - relocation_prior_ratio=0.20, kinematic_weight=1.6, ray_probes_per_gap=10: prevent
#   occluded tabletop tracks from latching onto elevated retreating robot-arm detections
#   while reducing occlusion-gap solve latency.
BLOCKS_TRACKER_OVERRIDES: dict[str, Any] = {
    "population_mode": "closed",
    "phase_continuity": False,
    "manipulated_targets": True,
    "direction": "forward",
    "appearance_weight": 0.0,
    "concealment_window_s": 2.0,
    "occlusion_survival_weight": 3.0,
    "birth_cost": 9.0,
    "clutter_max_duration_s": 1.5,
    "geometry_weight": 1.5,
    "min_visible_fraction": 0.25,
    "relocation_prior_ratio": 0.20,
    "kinematic_weight": 1.6,
    "ray_probes_per_gap": 10,
}


def build_blocks_spec() -> TrackerSpec:
    """Construct and validate the tabletop block TrackerSpec."""
    raw = dict(PRESETS["closed_population_mht"].__dict__)
    raw.update(BLOCKS_TRACKER_OVERRIDES)
    spec = load_spec(raw)
    validate_spec(spec)
    return spec


def block_stationary_speed_m_s(spec: TrackerSpec | None = None) -> float:
    """Return the physical stationary speed threshold implied by the TrackerSpec."""
    active = spec if spec is not None else build_blocks_spec()
    return float(stationary_speed_of(active))


@dataclass(frozen=True)
class PolicyConfig:
    """Scale-relative perception and bounded execution parameters."""

    # Observation / highlight window bounds (in control ticks at control_dt).
    max_wait_for_highlight_ticks: int = 80
    max_highlight_active_ticks: int = 95
    highlight_off_confirm_ticks: int = 10  # 0.50s patience supports blinks & staggered cues
    max_initial_settle_ticks: int = 50
    settle_confirm_ticks: int = 4

    # Scale-relative highlight classification (relative to rotation-invariant block side s).
    highlight_ring_radius_scale: float = 1.45
    highlight_min_area_ratio: float = 0.35
    highlight_min_sectors: int = 3
    highlight_strong_sectors: int = 5
    highlight_strong_area_ratio: float = 0.22

    # Relative clearance & manipulation bounds (all vertical heights relative to support.z0 / object top_z).
    vantage_min_height_m: float = 0.42
    transit_clearance_m: float = 0.235
    prehover_measure_m: float = 0.175
    grasp_hover_m: float = 0.052
    grasp_lift_m: float = 0.125
    grasp_contact_depth_ratio: float = 0.40
    grasp_close_ticks: int = 7
    hold_top_ticks: int = 2
    place_hover_m: float = 0.032
    place_retreat_m: float = 0.065
    place_release_ticks: int = 6
    place_settle_ticks: int = 2

    # Pre-contact live verification tolerances (relative to block scale / physics).
    max_hover_shift_scale: float = 0.45
    neighbor_conflict_scale: float = 1.05
    tight_neighbor_fallback_scale: float = 0.78
    return_clearance_scale: float = 1.65
    button_clearance_scale: float = 1.75
    max_wait_quiet_ticks: int = 50
    step_reserve_final_button: int = 75
