"""Eight-domain physical world, sensor, geometry, dynamics & inference specification for parametric physical RGB-D tracker."""
from dataclasses import dataclass, fields, replace
import json
import math
from pathlib import Path

HALF_PI = 0.5 * math.pi
BUNDLE_KEYS = ('trackers', 'sessions')


@dataclass(frozen=True)
class TrackerSpec:
    # I. World Topology & Task Axioms (discrete structural priors)
    geometry_mode: str = 'volumetric'
    pose_symmetry: str = 'point_3d'
    population_mode: str = 'open'
    phase_continuity: bool = False
    manipulated_targets: bool = False
    direction: str = 'bidirectional'
    class_equivalence: bool = False

    # II. RGB-D Sensor & Support-Surface Physics
    foreground_snr: float = 4.0
    coplanar_sigma: float = 2.0
    surface_depth_sigma: float = 3.0
    sensor_noise_floor_m: float = 1e-4
    min_object_area_px: float = 8.0
    min_support_inlier_ratio: float = 0.33

    # III. Rigid-Body Geometry, Partial-Occlusion Observability & Multi-View Fusion
    min_visible_fraction: float = 0.50
    min_observable_arc_rad: float = HALF_PI
    centroid_jitter_ratio: float = 0.25
    max_apparent_scale_ratio: float = 4.0
    planar_max_thickness_ratio: float = 0.50
    multiview_fusion_margin: float = 0.25

    # IV. Manipulator Interaction & Unobserved Relocation Physics
    closed_jaw_pad_ratio: float = 0.25
    concealment_window_s: float = 0.20
    relocation_prior_ratio: float = 0.50
    workspace_span_m: float = 0.0

    # V. Stochastic Kinematics & Heavy-Tail Dynamics (CT-OU + IMM + Flow)
    motion_persistence: float = 1.0
    reference_speed_m_s: float = 0.35
    kinematic_weight: float = 1.0
    velocity_continuity_weight: float = 0.50
    stationary_speed_ratio: float = 0.25
    heavy_tail_dof: float = 4.0
    optical_flow_log_odds: float = 0.35

    # VI. Intrinsic Identity & Ray-Existence Observation Likelihoods
    appearance_weight: float = 0.60
    appearance_outlier_prior: float = 0.05
    geometry_weight: float = 0.50
    orientation_weight: float = 0.50
    occlusion_survival_weight: float = 1.0
    free_space_penalty_ratio: float = 1.0

    # VII. Population Lifecycle, Tracklet Hysteresis & Bayesian Decision Risk
    birth_cost: float = 3.5
    clutter_max_duration_s: float = 0.50
    tracklet_purity_margin: float = 0.70
    junction_max_duration_s: float = 0.20
    decision_margin: float = 0.05

    # VIII. Numerical Quadrature & Solver Resolution Budgets
    ray_probes_per_gap: int = 16
    cloud_sample_points: int = 512
    hypothesis_beam_width: int = 12


DEFAULT_CLOUD_SAMPLE_POINTS = TrackerSpec.cloud_sample_points
DEFAULT_CONTOUR_POINTS = DEFAULT_CLOUD_SAMPLE_POINTS // 8


def pose_dof_of(pose_symmetry):
    if pose_symmetry == 'point_3d':
        return 'point_3d'
    return 'rigid_se3' if pose_symmetry == 'se3_rigid' else 'planar_se2'


def symmetry_fold_of(pose_symmetry):
    return {'point_3d': 'inf', 'se2_c1': 1, 'se2_c2': 2, 'se2_c4': 4,
            'se2_so2': 'inf', 'se3_rigid': 1}[pose_symmetry]


def two_sided_tail(sigma):
    """Exact normal tail probability P(Z > sigma) = 0.5 * erfc(sigma / sqrt(2))."""
    return 0.5 * math.erfc(float(sigma) / math.sqrt(2.0))


def crlb_arc_eigenvalue(theta_rad):
    """Exact 2D normal-tensor minimum eigenvalue 0.5 * (1 - sin(theta)/theta) for an arc of span theta."""
    theta = float(theta_rad)
    if theta <= 1e-6:
        return 0.0
    if theta >= math.pi:
        return 0.5
    return 0.5 * (1.0 - math.sin(theta) / theta)


def window_frames(duration_s, cadence_s, *, minimum=1):
    """Frame-rate-invariant conversion from physical time duration (seconds) to discrete frame count."""
    if duration_s <= 0.0:
        return int(minimum)
    safe_dt = max(float(cadence_s), 1e-3)
    return max(int(minimum), int(math.ceil(float(duration_s) / safe_dt - 1e-9)))


def contour_points_of(spec):
    return max(16, int(spec.cloud_sample_points) // 8)


def chamfer_points_of(spec):
    return max(32, int(spec.cloud_sample_points) // 4)


DOMAIN_GROUPS = {
    'world': (
        'geometry_mode', 'pose_symmetry', 'population_mode', 'phase_continuity',
        'manipulated_targets', 'direction', 'class_equivalence',
    ),
    'sensor': (
        'foreground_snr', 'coplanar_sigma', 'surface_depth_sigma',
        'sensor_noise_floor_m', 'min_object_area_px', 'min_support_inlier_ratio',
    ),
    'geometry': (
        'min_visible_fraction', 'min_observable_arc_rad', 'centroid_jitter_ratio',
        'max_apparent_scale_ratio', 'planar_max_thickness_ratio', 'multiview_fusion_margin',
    ),
    'manipulation': (
        'closed_jaw_pad_ratio', 'concealment_window_s', 'relocation_prior_ratio', 'workspace_span_m',
    ),
    'dynamics': (
        'motion_persistence', 'reference_speed_m_s', 'kinematic_weight', 'velocity_continuity_weight',
        'stationary_speed_ratio', 'heavy_tail_dof', 'optical_flow_log_odds',
    ),
    'observation': (
        'appearance_weight', 'appearance_outlier_prior', 'geometry_weight', 'orientation_weight',
        'occlusion_survival_weight', 'free_space_penalty_ratio',
    ),
    'lifecycle': (
        'birth_cost', 'clutter_max_duration_s', 'tracklet_purity_margin',
        'junction_max_duration_s', 'decision_margin',
    ),
    'resolution': (
        'ray_probes_per_gap', 'cloud_sample_points', 'hypothesis_beam_width',
    ),
}

FIELD_DOMAIN = {name: domain for domain, names in DOMAIN_GROUPS.items() for name in names}

UNITS = {
    'geometry_mode': 'enum', 'pose_symmetry': 'enum', 'population_mode': 'enum',
    'phase_continuity': 'bool', 'manipulated_targets': 'bool', 'direction': 'enum', 'class_equivalence': 'bool',
    'foreground_snr': 'sigma', 'coplanar_sigma': 'sigma', 'surface_depth_sigma': 'sigma',
    'sensor_noise_floor_m': 'm', 'min_object_area_px': 'px', 'min_support_inlier_ratio': 'ratio',
    'min_visible_fraction': 'ratio', 'min_observable_arc_rad': 'rad', 'centroid_jitter_ratio': 'ratio',
    'max_apparent_scale_ratio': 'ratio', 'planar_max_thickness_ratio': 'ratio', 'multiview_fusion_margin': 'ratio',
    'closed_jaw_pad_ratio': 'ratio', 'concealment_window_s': 's', 'relocation_prior_ratio': 'ratio',
    'workspace_span_m': 'm',
    'motion_persistence': 'diameters', 'reference_speed_m_s': 'm/s', 'kinematic_weight': 'dimensionless',
    'velocity_continuity_weight': 'dimensionless', 'stationary_speed_ratio': 'ratio',
    'heavy_tail_dof': 'dof', 'optical_flow_log_odds': 'nats',
    'appearance_weight': 'dimensionless', 'appearance_outlier_prior': 'probability',
    'geometry_weight': 'dimensionless', 'orientation_weight': 'dimensionless',
    'occlusion_survival_weight': 'dimensionless', 'free_space_penalty_ratio': 'ratio',
    'birth_cost': 'nats', 'clutter_max_duration_s': 's', 'tracklet_purity_margin': 'nats',
    'junction_max_duration_s': 's', 'decision_margin': 'nats',
    'ray_probes_per_gap': 'probes', 'cloud_sample_points': 'points', 'hypothesis_beam_width': 'hypotheses',
}

ENUMS = {
    'geometry_mode': ['volumetric', 'planar', 'aperture', 'hybrid'],
    'pose_symmetry': ['point_3d', 'se2_c1', 'se2_c2', 'se2_c4', 'se2_so2', 'se3_rigid'],
    'population_mode': ['open', 'closed', 'single'],
    'direction': ['bidirectional', 'forward', 'backward'],
}
BOOLEANS = ('phase_continuity', 'manipulated_targets', 'class_equivalence')
RANGES = {
    'foreground_snr': (1.5, 12.0),
    'coplanar_sigma': (1.0, 4.5),
    'surface_depth_sigma': (1.5, 6.0),
    'sensor_noise_floor_m': (1e-5, 0.02),
    'min_object_area_px': (3.0, 64.0),
    'min_support_inlier_ratio': (0.10, 0.80),
    'min_visible_fraction': (0.10, 0.95),
    'min_observable_arc_rad': (0.52, math.pi),
    'centroid_jitter_ratio': (0.05, 0.50),
    'max_apparent_scale_ratio': (1.2, 8.0),
    'planar_max_thickness_ratio': (0.05, 1.0),
    'multiview_fusion_margin': (0.0, 1.0),
    'closed_jaw_pad_ratio': (0.05, 0.75),
    'concealment_window_s': (0.04, 2.0),
    'relocation_prior_ratio': (0.05, 2.0),
    'workspace_span_m': (0.0, 5.0),
    'motion_persistence': (0.0, 10.0),
    'reference_speed_m_s': (0.0, 5.0),
    'kinematic_weight': (0.05, 6.0),
    'velocity_continuity_weight': (0.0, 3.0),
    'stationary_speed_ratio': (0.02, 1.0),
    'heavy_tail_dof': (1.0, 50.0),
    'optical_flow_log_odds': (0.0, 3.0),
    'appearance_weight': (0.0, 4.0),
    'appearance_outlier_prior': (1e-4, 0.45),
    'geometry_weight': (0.0, 4.0),
    'orientation_weight': (0.0, 4.0),
    'occlusion_survival_weight': (0.0, 4.0),
    'free_space_penalty_ratio': (0.0, 4.0),
    'birth_cost': (0.5, 12.0),
    'clutter_max_duration_s': (0.0, 5.0),
    'tracklet_purity_margin': (0.0, 4.0),
    'junction_max_duration_s': (0.0, 2.0),
    'decision_margin': (0.0, 4.0),
}
INTEGER_RANGES = {
    'ray_probes_per_gap': (4, 128),
    'cloud_sample_points': (64, 4096),
    'hypothesis_beam_width': (1, 64),
}
ALL_FIELDS = frozenset(ENUMS) | frozenset(BOOLEANS) | frozenset(RANGES) | frozenset(INTEGER_RANGES)

PRESETS = {
    'default': TrackerSpec(),
    'tabletop_3d': TrackerSpec(),
    'appearance_invariant_3d': TrackerSpec(appearance_weight=0.0),
    'closed_population_mht': TrackerSpec(appearance_weight=0.0, population_mode='closed'),
    'rigid_template_sot': TrackerSpec(population_mode='single', pose_symmetry='se3_rigid'),
    'flat_surface_marker': TrackerSpec(geometry_mode='planar', pose_symmetry='se2_so2', motion_persistence=0.0),
    'general_sot_hybrid': TrackerSpec(geometry_mode='hybrid', population_mode='single'),
}


def stationary_speed_of(spec=None):
    """Species-specific physical stationarity speed threshold (m/s) derived from TrackerSpec."""
    s = validate_spec(spec) if spec is not None else TrackerSpec()
    return max(float(s.sensor_noise_floor_m), float(s.reference_speed_m_s) * float(s.stationary_speed_ratio))


def domain_view(spec):
    """Return a structured 8-domain dictionary view of a validated TrackerSpec."""
    spec = validate_spec(spec)
    return {domain: {name: getattr(spec, name) for name in names}
            for domain, names in DOMAIN_GROUPS.items()}


def _read_json_if_path(spec_or_path):
    if isinstance(spec_or_path, Path):
        return json.loads(spec_or_path.read_text(encoding='utf-8'))
    if isinstance(spec_or_path, str) and spec_or_path.endswith('.json') and Path(spec_or_path).is_file():
        return json.loads(Path(spec_or_path).read_text(encoding='utf-8'))
    return spec_or_path


def is_spec_bundle(obj):
    """Return True if mapping is a multi-tracker species bundle {'trackers': {...}} or {'sessions': {...}}."""
    return isinstance(obj, dict) and any(k in obj and isinstance(obj[k], dict) for k in BUNDLE_KEYS)


def _extract_bundle_map(mapping):
    found = [k for k in BUNDLE_KEYS if k in mapping and isinstance(mapping[k], dict)]
    if len(found) != 1 or set(mapping) - {found[0]}:
        raise ValueError('Multi-tracker spec bundle must contain exclusively "trackers" or "sessions"')
    raw = mapping[found[0]]
    if not raw:
        raise ValueError('Multi-tracker spec bundle cannot be empty')
    out = {}
    for name, sub_spec in raw.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError('Tracker session name in bundle must be a non-empty string')
        key = name.strip()
        if key in out:
            raise ValueError(f'Duplicate tracker session name in bundle: {key!r}')
        out[key] = sub_spec
    return out


def load_spec_bundle(spec_or_path, *, default_name='default'):
    """Load either a single TrackerSpec or a multi-species bundle into {session_name: TrackerSpec}."""
    if not isinstance(default_name, str) or not default_name.strip():
        raise ValueError('default_name must be a non-empty string')
    if isinstance(spec_or_path, str) and spec_or_path.endswith('.json') and not Path(spec_or_path).is_file():
        raise FileNotFoundError(f'Tracker spec JSON not found: {spec_or_path}')
    data = _read_json_if_path(spec_or_path)
    if is_spec_bundle(data):
        raw_map = _extract_bundle_map(data)
        return {name: validate_spec(sub) for name, sub in raw_map.items()}
    return {default_name.strip(): validate_spec(data)}


def load_spec(spec_or_path, *, name=None):
    """Load and validate one TrackerSpec from a Path, JSON file, preset, dict, or named bundle entry."""
    if isinstance(spec_or_path, str) and spec_or_path.endswith('.json') and not Path(spec_or_path).is_file():
        raise FileNotFoundError(f'Tracker spec JSON not found: {spec_or_path}')
    data = _read_json_if_path(spec_or_path)
    if is_spec_bundle(data):
        raw_map = _extract_bundle_map(data)
        if name is not None:
            key = str(name).strip()
            if key not in raw_map:
                raise KeyError(f'Tracker session {key!r} not found in spec bundle {sorted(raw_map)}')
            return validate_spec(raw_map[key])
        if len(raw_map) == 1:
            return validate_spec(next(iter(raw_map.values())))
        raise ValueError(f'Multi-tracker spec bundle {sorted(raw_map)} requires session name or load_spec_bundle()')
    return validate_spec(data)


def _flatten_spec_mapping(mapping):
    flat = {}
    for key, val in mapping.items():
        if key in DOMAIN_GROUPS and isinstance(val, dict):
            allowed = set(DOMAIN_GROUPS[key])
            if set(val) - allowed:
                raise ValueError(f'Unknown tracker parameter in domain {key}')
            for sub_k, sub_v in val.items():
                if sub_k in flat:
                    raise ValueError(f'Duplicate tracker parameter {sub_k}')
                flat[sub_k] = sub_v
        else:
            if key in flat:
                raise ValueError(f'Duplicate tracker parameter {key}')
            flat[key] = val
    return flat


def validate_spec(spec):
    spec = _read_json_if_path(spec)
    if isinstance(spec, str):
        spec = PRESETS.get(spec)
    if isinstance(spec, dict):
        if is_spec_bundle(spec):
            raw_map = _extract_bundle_map(spec)
            if len(raw_map) != 1:
                raise ValueError('Multi-tracker spec bundle cannot be validated as a single TrackerSpec; pass session name to load_spec()')
            spec = next(iter(raw_map.values()))
            return validate_spec(spec)
        base = None
        mapping = spec
        if 'preset' in spec:
            preset_name = spec['preset']
            base = PRESETS.get(preset_name) if isinstance(preset_name, str) else None
            if base is None:
                raise ValueError(f'Unknown tracker preset: {preset_name!r}')
            mapping = {k: v for k, v in spec.items() if k != 'preset'}
        flat = _flatten_spec_mapping(mapping)
        if set(flat) - ALL_FIELDS:
            raise ValueError('Unknown tracker parameter')
        spec = replace(base, **flat) if base is not None else TrackerSpec(**flat)
    if not isinstance(spec, TrackerSpec):
        raise ValueError('Expected a tracker specification or preset')
    for name, choices in ENUMS.items():
        value = getattr(spec, name)
        if type(value) is not str or value not in choices:
            raise ValueError(f'Invalid {name}')
    for name in BOOLEANS:
        if type(getattr(spec, name)) is not bool:
            raise ValueError(f'Invalid {name}')
    normalized = {}
    for name, (lo, hi) in RANGES.items():
        value = getattr(spec, name)
        if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'Invalid {name}')
        if type(value) is int:
            normalized[name] = float(value)
    for name, (lo, hi) in INTEGER_RANGES.items():
        value = getattr(spec, name)
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f'Invalid {name}')
    return replace(spec, **normalized) if normalized else spec


def spec_json_schema():
    properties = {name: {'enum': list(choices)} for name, choices in ENUMS.items()}
    properties.update({name: {'type': 'boolean'} for name in BOOLEANS})
    properties.update({name: {'type': 'number', 'minimum': lo, 'maximum': hi}
                       for name, (lo, hi) in RANGES.items()})
    properties.update({name: {'type': 'integer', 'minimum': lo, 'maximum': hi}
                       for name, (lo, hi) in INTEGER_RANGES.items()})
    for item in fields(TrackerSpec):
        prop = properties[item.name]
        prop['default'] = item.default
        prop['domain'] = FIELD_DOMAIN[item.name]
        prop['unit'] = UNITS[item.name]
    return {'type': 'object', 'additionalProperties': False, 'properties': properties}
