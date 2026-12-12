"""Public tracker data contracts. Cloud coordinates in a measurement are absolute world metres."""
from __future__ import annotations
from dataclasses import dataclass, field
from math import sqrt
from operator import attrgetter
from weakref import WeakKeyDictionary
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ...contracts import Detection, FrameRef, NeedObservation, Visibility, plain
from .spec import DEFAULT_CLOUD_SAMPLE_POINTS, DEFAULT_CONTOUR_POINTS

HISTORY_WINDOW = 256
TEMPLATE_FRAME_CAP = 8
MIN_EXTENT_M = 1e-9


def sample(cloud, limit=DEFAULT_CLOUD_SAMPLE_POINTS):
    cloud = np.asarray(cloud, float)
    if len(cloud) > limit:
        return cloud[np.linspace(0, len(cloud) - 1, limit, dtype=int)]
    return cloud.copy()


def extent_diameter(extent, pitch):
    x, y, z = extent
    return float(max(2.0 * pitch, sqrt(x * x + y * y + z * z), MIN_EXTENT_M))


def diameter(m):
    if m._diameter is None:
        m._diameter = extent_diameter(m.size, m.pixel_pitch)
    return m._diameter


@dataclass
class TargetSeed:
    seed_id: str
    label: str
    kind: str = 'object'
    source_type: str = 'auto'
    camera: str | None = None
    bbox: tuple | None = None
    mask: np.ndarray | None = None
    world_xyz: tuple | None = None
    radius_m: float | None = None
    color_hint: str | None = None
    frame_index: int | None = None
    detection: Detection | None = None
    track_id: str | None = None
    phase: str | None = None

    def __post_init__(self):
        if isinstance(self.detection, dict):
            fields = dict(self.detection)
            if isinstance(fields.get('ref'), dict):
                fields['ref'] = FrameRef(**fields['ref'])
            self.detection = Detection(**fields)
        if self.detection is not None:
            if not isinstance(self.detection, Detection) or not isinstance(self.detection.ref, FrameRef):
                raise ValueError('Seed detection requires a FrameRef')
            ref = self.detection.ref
            if self.frame_index not in (None, ref.index) or self.phase not in (None, ref.phase):
                raise ValueError('Detection and seed reference disagree')
            self.frame_index, self.phase = ref.index, ref.phase
        if not all(isinstance(x, str) and x.strip() for x in (self.seed_id, self.label, self.kind)):
            raise ValueError('Seed ID, label and kind required')
        if self.source_type not in ('auto', 'bbox', 'mask', 'world_xyz', 'detection', 'track_id'):
            raise ValueError('Unknown seed source')
        if self.source_type != 'auto' and getattr(self, self.source_type) is None:
            raise ValueError(f'Missing seed {self.source_type}')
        if self.phase not in (None, 'demonstration', 'execution'):
            raise ValueError('Invalid seed phase')
        if self.frame_index is not None and (type(self.frame_index) is not int or self.frame_index < 0):
            raise ValueError('Invalid seed frame')
        if self.radius_m is not None and (not np.isfinite(self.radius_m) or self.radius_m <= 0):
            raise ValueError('Positive search radius required')
        if self.world_xyz is not None:
            p = np.asarray(self.world_xyz, float)
            if p.shape != (3,) or not np.isfinite(p).all():
                raise ValueError('Invalid seed coordinates')


@dataclass(frozen=True)
class ReferenceModel:
    template_cloud: np.ndarray
    size_m: np.ndarray
    height_above_support_m: float | None
    rgb_median: np.ndarray
    hsv_hist: np.ndarray
    lab_median: np.ndarray
    saturation_ratio: float
    yaw_rad: float | None
    normal: np.ndarray | None
    symmetry_fold: int | str
    template_contour: np.ndarray | None = None
    cloud_limit: int = DEFAULT_CLOUD_SAMPLE_POINTS
    contour_limit: int = DEFAULT_CONTOUR_POINTS

    def __post_init__(self):
        for name in ('template_cloud', 'size_m', 'rgb_median', 'hsv_hist', 'lab_median', 'normal', 'template_contour'):
            value = getattr(self, name)
            if value is not None:
                a = np.asarray(value, float)
                if name == 'template_cloud':
                    a = sample(a, self.cloud_limit)
                elif name == 'template_contour':
                    a = sample(a, self.contour_limit)
                object.__setattr__(self, name, np.frombuffer(a.tobytes(), dtype=float).reshape(a.shape))


@dataclass(frozen=True)
class ShapePrior:
    """Shape-agnostic predicted rigid-body prior passed from tracker state to perception."""
    center: np.ndarray
    diameter: float
    reach: float | None = None
    template_cloud: np.ndarray | None = None
    template_contour: np.ndarray | None = None
    yaw_rad: float | None = None
    symmetry_fold: int | str = 'inf'
    seeded: bool = False
    active: bool = True


@dataclass(eq=False)
class Measurement:
    ref: FrameRef
    xyz: np.ndarray
    size: np.ndarray
    covariance: np.ndarray
    rgb: np.ndarray
    hsv_hist: np.ndarray
    color: str
    kind: str
    top_z: float
    bottom_z: float
    points: int
    cloud_sample: np.ndarray
    views: dict[str, tuple[int, int, int, int]]
    source_extractor: str
    lab: np.ndarray | None = None
    contour_xy: np.ndarray | None = None
    yaw_rad: float | None = None
    pose_rpy: np.ndarray | None = None
    pose_dof: str = 'point_3d'
    pose_verified: bool = False
    normal: np.ndarray | None = None
    radius_m: float | None = None
    flow_velocity_m_s: np.ndarray | None = None
    flow_residual_m_s: float | None = None
    flow_prev_index: int | None = None
    target_hint: str | None = None
    registration_score: dict | None = None
    view_clouds: dict = field(default_factory=dict, repr=False)
    saturation_ratio: float = 0.
    pixel_pitch: float = 0.
    _diameter: float | None = field(default=None, init=False, repr=False, compare=False)
    _surface_tree: cKDTree | None = field(default=None, init=False, repr=False, compare=False)

    def surface_tree(self):
        if self._surface_tree is None:
            self._surface_tree = cKDTree(self.cloud_sample)
        return self._surface_tree

    def detection(self):
        return Detection(self.ref, self.xyz, self.size, self.rgb, self.color, self.kind, self.views.copy(),
                         self.points, self.covariance, features={'top_z': self.top_z, 'bottom_z': self.bottom_z,
                         'pose_verified': self.pose_verified, 'source_extractor': self.source_extractor})


@dataclass(eq=False)
class Tracklet:
    track_id: str
    samples: list[tuple[FrameRef, Measurement]]
    color: str
    kind: str
    seed_id: str | None = None
    anonymous: bool = True
    _fused_cache: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _chamfer_cache: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _cv_fit: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _diam_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def velocity_and_span(self, end, *, time_at=attrgetter('time_s'), fit_frames=4, min_extent_ratio=0.5):
        """Estimate endpoint velocity and its effective fit baseline dt (excluding truncated frames)."""
        fit_n = max(2, int(fit_frames))
        look_n = fit_n + max(2, fit_n // 2)
        items = self.samples[-fit_n:] if end else self.samples[:fit_n]
        if len(items) == 1:
            flow = items[0][1].flow_velocity_m_s
            return (np.zeros(3) if flow is None else flow), 0.
        if len(self.samples) >= 3:
            window = self.samples[-look_n:] if end else self.samples[:look_n]
            extents = [float(np.linalg.norm(m.size)) for _, m in window]
            ref_ext = max(extents)
            if ref_ext > 0.:
                full = [s for s, ext in zip(window, extents) if ext >= min_extent_ratio * ref_ext]
                if len(full) >= 2:
                    items = full[-fit_n:] if end else full[:fit_n]
        start = time_at(items[0][0])
        t = np.array([time_at(r) - start for r, _ in items], dtype=float)
        span = float(t[-1] - t[0])
        t -= t.mean()
        denom = float(t @ t)
        if denom <= 0.:
            return np.zeros(3), 0.
        return t @ np.array([m.xyz for _, m in items]) / denom, span

    def velocity(self, end, *, time_at=attrgetter('time_s')):
        return self.velocity_and_span(end, time_at=time_at)[0]

    @property
    def start_vel(self):
        return self.velocity(False)

    @property
    def end_vel(self):
        return self.velocity(True)

    @property
    def best_contour(self):
        """Canonical centered 2D boundary contour and verified yaw from the fullest unoccluded observation."""
        best = None
        best_pts = 0
        for _, m in self.samples[-TEMPLATE_FRAME_CAP:]:
            if m.contour_xy is not None and len(m.contour_xy) >= 4 and m.points >= best_pts:
                best, best_pts = m.contour_xy, m.points
        if best is None:
            for _, m in self.samples[:TEMPLATE_FRAME_CAP]:
                if m.contour_xy is not None and len(m.contour_xy) >= 4 and m.points >= best_pts:
                    best, best_pts = m.contour_xy, m.points
        return best

    @property
    def best_contour_and_yaw(self):
        """Canonical (centered_contour, yaw_rad) pair from the tracklet's fullest observation."""
        best_c, best_yaw, best_pts = None, None, 0
        for window in (self.samples[-TEMPLATE_FRAME_CAP:], self.samples[:TEMPLATE_FRAME_CAP]):
            for _, m in window:
                if m.contour_xy is not None and len(m.contour_xy) >= 4 and m.points >= best_pts:
                    best_c = m.contour_xy
                    best_yaw = m.yaw_rad if m.pose_verified else None
                    best_pts = m.points
            if best_c is not None:
                break
        return best_c, best_yaw

    def fused_surface(self, cloud_limit=DEFAULT_CLOUD_SAMPLE_POINTS):
        samples = self.samples
        key = (len(samples), id(samples[0][1]), id(samples[-1][1]), int(cloud_limit))
        cached = self._fused_cache
        if cached is not None and key == cached[0] and all(samples[i][1] is m for i, m in cached[1]):
            return cached[2]
        indices = np.linspace(0, len(samples) - 1, min(len(samples), TEMPLATE_FRAME_CAP), dtype=int)
        items = tuple((i, samples[i][1]) for i in indices)
        source = items[0][1]
        clouds = []
        for _, m in items:
            cloud = m.cloud_sample - m.xyz
            if m is not source and m.pose_dof != 'point_3d':
                if not (source.pose_verified and m.pose_verified):
                    continue
                relative = Rotation.from_euler('xyz', source.pose_rpy) * Rotation.from_euler('xyz', m.pose_rpy).inv()
                cloud = relative.apply(cloud)
            clouds.append(cloud)
        fused = sample(np.concatenate(clouds), cloud_limit)
        self._fused_cache = key, items, fused
        return fused

    @property
    def fused_cloud(self):
        return self.fused_surface(DEFAULT_CLOUD_SAMPLE_POINTS)

    def chamfer_points(self, cap, *, cloud_limit=DEFAULT_CLOUD_SAMPLE_POINTS):
        cloud = self.fused_surface(cloud_limit)
        cached = self._chamfer_cache
        if cached is None or cap != cached[0] or cloud is not cached[1]:
            self._distances = WeakKeyDictionary()
            self._cloud_version = object()
            points = sample(cloud, cap)
            self._cloud_signature = points.tobytes()
            self._tree = None
            cached = self._chamfer_cache = cap, cloud, points
        return cached[2]

    def chamfer_tree(self, cap, *, cloud_limit=DEFAULT_CLOUD_SAMPLE_POINTS):
        points = self.chamfer_points(cap, cloud_limit=cloud_limit)
        if self._tree is None:
            self._tree = cKDTree(points)
        return points, self._tree


@dataclass
class TrackState:
    track_id: str
    label: str
    kind: str
    anonymous: bool = True
    measured: Measurement | None = None
    last_seen: FrameRef | None = None
    predicted: dict | None = None
    visibility: Visibility = Visibility.PREDICTED
    tentative: bool = True
    lost: bool = False
    confidence: float = 0.
    ambiguity_margin: float | None = None
    alternatives: list[dict] = field(default_factory=list)
    gap_s: float = 0.
    unprotected_gap_s: float = 0.
    depth_los: dict | None = None
    pose_verified: bool = False
    history: list[dict] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)

    def __post_init__(self):
        if self.predicted is not None:
            self.predicted = {**self.predicted, 'actionable_for_contact': False}


@dataclass
class TrackerDiagnostics:
    root_causes: list[dict] = field(default_factory=list)
    brittle_warnings: list[dict] = field(default_factory=list)
    min_margin: float | None = None
    feed_ms_mean: float = 0.
    solve_ms: float = 0.
    frame_count: int = 0
    tracklet_count: int = 0
    beam_count: int = 0
    episode_stats: dict = field(default_factory=dict)


@dataclass
class StepOutput:
    ref: FrameRef | None
    tracks: dict[str, TrackState]
    diagnostics: TrackerDiagnostics

    def get(self, id_or_label):
        if id_or_label in self.tracks:
            return self.tracks[id_or_label]
        matches = self.query(label=id_or_label)
        if len(matches) > 1:
            raise NeedObservation('Label identifies multiple tracks')
        return matches[0] if matches else None

    def query(self, selector=None, **filters):
        if isinstance(selector, str):
            return self.get(selector)
        filters = {**(selector or {}), **filters}
        allowed = {'id', 'track_id', 'label', 'kind', 'anonymous', 'visibility', 'color', 'lost', 'tentative'}
        if set(filters) - allowed:
            raise ValueError('Unknown track selector')

        def value(track, key):
            if key == 'color':
                return track.measured.color if track.measured is not None else None
            return getattr(track, 'track_id' if key == 'id' else key)

        return [t for t in self.tracks.values() if all(value(t, k) == v for k, v in filters.items())]

    def to_detections(self):
        return [t.measured.detection() for t in self.tracks.values()
                if t.visibility == Visibility.OBSERVED and t.measured is not None and t.measured.ref == self.ref]

    def summary(self):
        return plain({'ref': self.ref, 'tracks': [{'id': t.track_id, 'label': t.label, 'kind': t.kind,
                      'visibility': t.visibility, 'xyz': t.measured.xyz if t.measured else None,
                      'predicted': t.predicted, 'confidence': t.confidence, 'pose_verified': t.pose_verified,
                      'alternatives': t.alternatives} for t in self.tracks.values()], 'diagnostics': self.diagnostics})


@dataclass
class SolveResult(StepOutput):
    direction: str = 'bidirectional'
    solver: str = 'global_covers'

    def summary(self):
        return {**super().summary(), 'direction': self.direction, 'solver': self.solver}
