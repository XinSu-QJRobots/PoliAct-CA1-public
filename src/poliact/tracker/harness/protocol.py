"""Kernel-agnostic tracker backend protocol, multi-session state contracts, and registry."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from threading import RLock
from typing import Any, Callable, Iterable, Protocol, Sequence, runtime_checkable
import numpy as np

VALID_VISIBILITIES = ("observed", "occluded", "out_of_view", "predicted", "ambiguous", "retired", "lost")
VALID_PHASES = ("demonstration", "execution")


def to_plain(value: Any) -> Any:
    if is_dataclass(value):
        return {f.name: to_plain(getattr(value, f.name)) for f in fields(value) if f.repr}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_plain(v) for k, v in value.items()}
    return [to_plain(v) for v in value] if isinstance(value, (list, tuple)) else value


def qualify_track_id(session: str, track_id: str) -> str:
    return f"{str(session).strip()}:{str(track_id).strip()}"


def parse_qualified_track_id(token: str, known_sessions: Iterable[str] | None = None) -> tuple[str | None, str]:
    raw = str(token).strip()
    if ":" not in raw:
        return None, raw
    prefix, rest = raw.split(":", 1)
    prefix, rest = prefix.strip(), rest.strip()
    if not prefix or not rest:
        return None, raw
    if known_sessions is not None and prefix not in set(known_sessions):
        return None, raw
    return prefix, rest


@dataclass(frozen=True, order=True)
class FrameStamp:
    episode: str
    trial: int
    phase: str
    index: int
    time_s: float

    def __post_init__(self) -> None:
        if self.phase not in VALID_PHASES or self.trial < 0 or self.index < 0 or not np.isfinite(self.time_s):
            raise ValueError("Invalid frame stamp values")

    @property
    def trial_key(self) -> tuple[str, int]:
        return (self.episode, self.trial)

    @property
    def key(self) -> tuple[str, int, str, int]:
        return (self.episode, self.trial, self.phase, self.index)

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


def frame_stamp_of(obj: Any) -> FrameStamp:
    if isinstance(obj, FrameStamp):
        return obj
    ref = getattr(obj, "ref", obj)
    if isinstance(ref, FrameStamp):
        return ref
    get = ref.__getitem__ if isinstance(ref, dict) else lambda k: getattr(ref, k)
    return FrameStamp(str(get("episode")), int(get("trial")), str(get("phase")), int(get("index")), float(get("time_s")))


def _opt_vec3(value: Any) -> tuple[float, float, float] | None:
    if value is None:
        return None
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError("Expected 3 finite numeric coordinates")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def _norm_views(views: Any) -> dict[str, tuple[int, int, int, int]]:
    out = {str(cam): tuple(int(v) for v in box) for cam, box in (views or {}).items()}
    if any(len(b) != 4 for b in out.values()):
        raise ValueError("Each 2D view box must have 4 integers")
    return out


@dataclass
class EntitySeed:
    seed_id: str
    label: str
    tags: tuple[str, ...] = ()
    camera: str | None = None
    bbox: tuple[int, int, int, int] | None = None
    mask: np.ndarray | None = None
    world_xyz: tuple[float, float, float] | None = None
    radius_m: float | None = None
    frame_index: int | None = None
    phase: str | None = None
    track_id: str | None = None
    kind: str = "object"

    def __post_init__(self) -> None:
        if not (isinstance(self.seed_id, str) and self.seed_id.strip() and isinstance(self.label, str) and self.label.strip()):
            raise ValueError("seed_id and label must be non-empty strings")
        self.tags = tuple(dict.fromkeys(str(t).strip() for t in self.tags if str(t).strip()))
        if self.bbox is not None:
            self.bbox = tuple(int(v) for v in self.bbox)
            if len(self.bbox) != 4:
                raise ValueError("bbox must be 4 integers")
        self.world_xyz = _opt_vec3(self.world_xyz)
        if self.radius_m is not None and (not np.isfinite(self.radius_m) or self.radius_m <= 0):
            raise ValueError("radius_m must be positive")
        if self.frame_index is not None and (type(self.frame_index) is not int or self.frame_index < 0):
            raise ValueError("frame_index must be a non-negative integer")
        if self.phase is not None and self.phase not in VALID_PHASES:
            raise ValueError(f"Invalid seed phase: {self.phase!r}")
        if self.bbox is None and self.mask is None and self.world_xyz is None and self.track_id is None:
            raise ValueError("EntitySeed requires bbox, mask, world_xyz, or track_id")


@dataclass
class EntityState:
    track_id: str
    label: str
    tags: tuple[str, ...] = ()
    visibility: str = "predicted"
    actionable: bool = False
    xyz: tuple[float, float, float] | None = None
    size: tuple[float, float, float] | None = None
    velocity_m_s: tuple[float, float, float] | None = None
    is_stationary: bool | None = None
    views: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    confidence: float = 0.0
    last_seen_index: int | None = None
    last_seen_time_s: float | None = None
    frame_stamp: FrameStamp | None = None
    object_handle: dict[str, str] | None = None
    alternatives: list[dict[str, Any]] = field(default_factory=list)
    raw_detection: Any = field(default=None, repr=False, compare=False)
    solved_history: list[TrackSample] | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.visibility not in VALID_VISIBILITIES:
            self.visibility = "predicted"
        self.tags = tuple(dict.fromkeys(str(t) for t in self.tags if str(t)))
        self.xyz, self.size, self.velocity_m_s = _opt_vec3(self.xyz), _opt_vec3(self.size), _opt_vec3(self.velocity_m_s)
        self.views = _norm_views(self.views)
        self.confidence = float(self.confidence)
        if self.visibility != "observed" or self.xyz is None:
            self.actionable = False

    @property
    def qualified_id(self) -> str:
        if isinstance(self.object_handle, dict) and self.object_handle.get("qualified_id"):
            return str(self.object_handle["qualified_id"])
        if isinstance(self.object_handle, dict) and self.object_handle.get("session"):
            return qualify_track_id(self.object_handle["session"], self.track_id)
        return self.track_id

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@dataclass(frozen=True)
class TrackSample:
    phase: str
    index: int
    time_s: float
    visibility: str
    xyz: tuple[float, float, float] | None
    speed_m_s: float | None
    views: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)


@dataclass
class KinematicHistory:
    track_id: str
    label: str
    tags: tuple[str, ...]
    samples: list[TrackSample]
    first_seen: tuple[str, int, float] | None
    last_seen: tuple[str, int, float] | None
    total_displacement_m: float
    path_length_m: float
    peak_speed_m_s: float
    motion_intervals: list[tuple[int, int]]
    stationary_duration_s: float
    currently_stationary: bool

    def to_dict(self) -> dict[str, Any]:
        return {"sample_count": len(self.samples), **to_plain(self)}


@dataclass
class QueryResult:
    frame_stamp: FrameStamp | None
    entities: list[EntityState]
    unresolved: list[EntityState]
    summary: dict[str, Any] = field(default_factory=dict)

    def get(self, id_or_label: str) -> EntityState | None:
        all_items = [*self.entities, *self.unresolved]
        for item in all_items:
            if item.track_id == id_or_label or item.qualified_id == id_or_label:
                return item
        matches = [item for item in all_items if item.label == id_or_label]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous entity label: {id_or_label!r}")
        return matches[0] if matches else None

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@dataclass
class MultiSessionQueryResult:
    frame_stamp: FrameStamp | None
    sessions: dict[str, QueryResult]
    entities: list[EntityState]
    unresolved: list[EntityState]
    summary: dict[str, Any] = field(default_factory=dict)

    def get(self, id_or_label: str) -> EntityState | None:
        sess_name, local = parse_qualified_track_id(id_or_label, self.sessions.keys())
        if sess_name is not None:
            return self.sessions[sess_name].get(local)
        all_items = [*self.entities, *self.unresolved]
        exact_q = [item for item in all_items if item.qualified_id == id_or_label]
        if len(exact_q) == 1:
            return exact_q[0]
        id_matches = [item for item in all_items if item.track_id == id_or_label]
        if len(id_matches) == 1:
            return id_matches[0]
        if len(id_matches) > 1:
            raise ValueError(f"Ambiguous unqualified track_id across sessions: {id_or_label!r}; use 'session:track_id'")
        lbl_matches = [item for item in all_items if item.label == id_or_label]
        if len(lbl_matches) > 1:
            raise ValueError(f"Ambiguous entity label across sessions: {id_or_label!r}")
        return lbl_matches[0] if lbl_matches else None

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


@runtime_checkable
class TrackerBackend(Protocol):
    def reset(self) -> None: ...
    def seed(self, seeds: Sequence[EntitySeed], observation: Any = None) -> Any: ...
    def feed(self, observation: Any, *, held_id: str | None = None) -> Any: ...
    def solve(self, seeds: Sequence[EntitySeed] | None = None) -> Any: ...


_LOCK, _BACKENDS = RLock(), {}


def is_tracker_backend(obj: Any) -> bool:
    return all(callable(getattr(obj, m, None)) for m in ("reset", "seed", "feed", "solve"))


def register_backend(name: str, factory: Callable[..., TrackerBackend], *, overwrite: bool = False) -> None:
    if not isinstance(name, str) or not name.strip() or not callable(factory):
        raise ValueError("Valid non-empty backend name and callable factory required")
    key = name.strip()
    with _LOCK:
        if key in _BACKENDS and not overwrite:
            raise ValueError(f"Tracker backend already registered: {key}")
        _BACKENDS[key] = factory


def unregister_backend(name: str) -> None:
    with _LOCK:
        _BACKENDS.pop(str(name).strip(), None)


def registered_backends() -> tuple[str, ...]:
    with _LOCK:
        return tuple(sorted(_BACKENDS))


def build_backend(backend: str | Callable[..., Any], spec: Any = None, *, shared_cache: Any = None) -> TrackerBackend:
    factory = backend if callable(backend) else None
    if factory is None:
        with _LOCK:
            factory = _BACKENDS.get(str(backend).strip())
        if factory is None:
            raise ValueError(f"Unknown tracker backend: {backend!r}")
    if shared_cache is not None:
        try:
            instance = factory(spec, shared_cache=shared_cache)
        except TypeError:
            instance = factory(spec)
    else:
        instance = factory(spec)
    if not is_tracker_backend(instance):
        raise ValueError("Backend instance does not satisfy TrackerBackend protocol")
    return instance
