"""One-way adapter bridging tracking.harness to parametric physical core and EpisodeContext / Context."""
from __future__ import annotations

from typing import Any, Callable, Sequence
import numpy as np

from .protocol import (
    EntitySeed,
    EntityState,
    TrackSample,
    VALID_VISIBILITIES,
    frame_stamp_of,
    register_backend,
)
from .session import SessionManager


def _resolve_core() -> tuple[Any, ...]:
    """Resolve core parametric physical symbols seamlessly across both tracking/ and tracker/{core,harness} layouts."""
    try:
        from ..core import TargetSeed, build_tracker, validate_spec
        from ..core.scene import SceneCache, freeze_observation
        from ..core.spec import stationary_speed_of
    except ImportError:
        from ..scene import SceneCache, freeze_observation
        from ..spec import stationary_speed_of, validate_spec
        from ..tracker import build_tracker
        from ..types import TargetSeed
    return TargetSeed, build_tracker, validate_spec, stationary_speed_of, SceneCache, freeze_observation


def _vis_name(vis: Any) -> str:
    name = str(getattr(vis, "value", vis)).lower()
    return name if name in VALID_VISIBILITIES else "predicted"


def _to_target_seed(seed: EntitySeed, seed_cls: Any) -> Any:
    source_type = (
        "bbox"
        if seed.bbox is not None
        else ("mask" if seed.mask is not None else ("world_xyz" if seed.world_xyz is not None else "track_id"))
    )
    return seed_cls(
        seed_id=seed.seed_id,
        label=seed.label,
        kind=seed.kind,
        source_type=source_type,
        camera=seed.camera,
        bbox=seed.bbox,
        mask=seed.mask,
        world_xyz=seed.world_xyz,
        radius_m=seed.radius_m,
        frame_index=seed.frame_index,
        track_id=seed.track_id,
        phase=seed.phase,
    )


def _convert_history(raw_history: Sequence[dict[str, Any]]) -> list[TrackSample]:
    samples: list[TrackSample] = []
    prev_obs: TrackSample | None = None
    for item in raw_history or ():
        if item.get("ref") is None:
            continue
        st = frame_stamp_of(item["ref"])
        vis = _vis_name(item.get("visibility", "predicted"))
        xyz = tuple(float(v) for v in item["xyz"]) if (item.get("measured") and item.get("xyz") is not None) else None
        speed = None
        if vis == "observed" and xyz is not None:
            speed = (
                float(np.linalg.norm(np.asarray(xyz) - np.asarray(prev_obs.xyz))) / (st.time_s - prev_obs.time_s)
                if (prev_obs and prev_obs.phase == st.phase and st.time_s > prev_obs.time_s + 1e-6)
                else 0.0
            )
        sample = TrackSample(
            st.phase,
            st.index,
            st.time_s,
            vis,
            xyz if vis == "observed" else None,
            speed,
            dict(item.get("views") or {}),
        )
        samples.append(sample)
        if vis == "observed" and xyz is not None:
            prev_obs = sample
    return samples


def _convert_output(output: Any) -> list[EntityState]:
    if output is None or not hasattr(output, "tracks"):
        return []
    out_stamp = frame_stamp_of(output.ref) if getattr(output, "ref", None) is not None else None
    states: list[EntityState] = []
    for tid, tr in output.tracks.items():
        vis = _vis_name(getattr(tr, "visibility", "predicted"))
        measured = getattr(tr, "measured", None)
        last_seen = getattr(tr, "last_seen", None)
        m_stamp = frame_stamp_of(measured.ref) if measured is not None else None
        fresh = bool(vis == "observed" and measured is not None and out_stamp is not None and m_stamp == out_stamp)
        raw_hist = getattr(tr, "history", None)
        states.append(
            EntityState(
                track_id=str(getattr(tr, "track_id", tid)),
                label=str(getattr(tr, "label", tid)),
                visibility=vis,
                actionable=fresh,
                xyz=tuple(float(v) for v in measured.xyz) if measured is not None else None,
                size=tuple(float(v) for v in measured.size) if measured is not None else None,
                views=dict(measured.views) if measured is not None else {},
                confidence=float(getattr(tr, "confidence", 0.0)),
                last_seen_index=int(last_seen.index) if last_seen is not None else None,
                last_seen_time_s=float(last_seen.time_s) if last_seen is not None else None,
                frame_stamp=m_stamp or out_stamp,
                alternatives=list(getattr(tr, "alternatives", ()) or ()),
                raw_detection=measured.detection() if fresh and hasattr(measured, "detection") else None,
                solved_history=_convert_history(raw_hist) if raw_hist else None,
            )
        )
    return states


class PoliActKernelAdapter:
    """Wraps parametric physical ParameterizedTracker with lazy stream ingestion and 3D held-disambiguation hooks."""

    def __init__(self, tracker: Any, *, seed_cls: Any = None) -> None:
        self.tracker = tracker
        self.spec = getattr(tracker, "spec", None)
        if seed_cls is None:
            seed_cls = _resolve_core()[0]
        self._seed_cls = seed_cls

    def reset(self) -> None:
        self.tracker.reset()

    def accepts_manipulation(self) -> bool:
        return bool(getattr(self.spec, "manipulated_targets", True))

    def default_stationary_speed_m_s(self) -> float:
        stationary_speed_of = _resolve_core()[3]
        return float(stationary_speed_of(self.spec))

    def track_anchor_xyz(self, track_id: str) -> tuple[float, float, float] | None:
        snap = getattr(self.tracker, "output", None)
        if snap is None:
            snap = getattr(self.tracker, "stream", None)
        tracks = getattr(snap, "tracks", None)
        if not isinstance(tracks, dict) or track_id not in tracks:
            return None
        tr = tracks[track_id]
        measured = getattr(tr, "measured", None)
        if measured is not None and getattr(measured, "xyz", None) is not None:
            return tuple(float(v) for v in measured.xyz)
        pred = getattr(tr, "predicted", None)
        if isinstance(pred, dict) and pred.get("xyz") is not None:
            return tuple(float(v) for v in pred["xyz"])
        return None

    def seed(self, seeds: Sequence[EntitySeed], observation: Any = None) -> Any:
        converted = [_to_target_seed(s, self._seed_cls) for s in seeds]
        return self.tracker.seed(converted, None if any(s.frame_index is not None for s in seeds) else observation)

    def feed(
        self,
        observation: Any,
        *,
        held_id: str | None = None,
        held: dict[str, Any] | None = None,
    ) -> list[EntityState]:
        payload = dict(held) if isinstance(held, dict) else ({"id": held_id} if held_id else None)
        if payload is not None and held_id is not None:
            payload["id"] = held_id
        self.tracker.feed(observation, held=payload if (payload and payload.get("id")) else None)
        return []

    def solve(self, seeds: Sequence[EntitySeed] | None = None) -> list[EntityState]:
        converted = [_to_target_seed(s, self._seed_cls) for s in seeds] if seeds else None
        return _convert_output(self.tracker.solve(seeds=converted))


def build_shared_session_manager() -> SessionManager:
    """Create a SessionManager pre-wired with parametric physical shared SceneCache and zero-copy observation freezing."""
    _, _, _, _, scene_cache_cls, freeze_fn = _resolve_core()
    return SessionManager(shared_cache_factory=scene_cache_cls, obs_freezer=freeze_fn)


def register_poliact_backend(
    name: str = "poliact",
    *,
    build_tracker_fn: Callable[..., Any] | None = None,
    seed_cls: Any = None,
    overwrite: bool = True,
) -> None:
    def _factory(spec: Any, *, shared_cache: Any = None) -> PoliActKernelAdapter:
        def_seed_cls, def_builder, validate_spec, _, _, _ = _resolve_core()
        builder = build_tracker_fn or def_builder
        s_cls = seed_cls or def_seed_cls
        validated = validate_spec(spec if spec is not None else "default")
        if shared_cache is not None:
            try:
                trk = builder(validated, cache=shared_cache)
            except TypeError:
                trk = builder(validated)
        else:
            trk = builder(validated)
        return PoliActKernelAdapter(trk, seed_cls=s_cls)

    register_backend(name, _factory, overwrite=overwrite)


def attach_to_context(ctx: Any, manager: SessionManager) -> Callable[[], None]:
    """Attach a SessionManager to an EpisodeContext / Context via observer hook or ingest wrapper."""
    if manager._shared_cache_factory is None or manager.obs_freezer is None:
        _, _, _, _, scene_cache_cls, freeze_fn = _resolve_core()
        if manager._shared_cache_factory is None:
            manager._shared_cache_factory = scene_cache_cls
        if manager.obs_freezer is None:
            manager.obs_freezer = freeze_fn

    def _forward(observation: Any) -> None:
        held = getattr(ctx, "held", None)
        held_dict = dict(held) if isinstance(held, dict) else None
        held_id = held_dict.get("id") if held_dict else None
        manager.ingest(observation, held_id=held_id, held=held_dict)

    if hasattr(ctx, "register_observer") and callable(ctx.register_observer):
        return ctx.register_observer(_forward)

    original_ingest = ctx.ingest
    detached = False

    def _wrapped_ingest(observation: Any) -> Any:
        out = original_ingest(observation)
        _forward(observation)
        return out

    ctx.ingest = _wrapped_ingest

    def _detach() -> None:
        nonlocal detached
        if not detached:
            ctx.ingest = original_ingest
            detached = True

    return _detach
