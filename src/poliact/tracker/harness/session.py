"""Multi-session tracking lifecycle, shared stream replay, held-target routing, and kinematics."""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Iterable, Sequence
import numpy as np

from .protocol import (
    EntitySeed,
    EntityState,
    FrameStamp,
    KinematicHistory,
    MultiSessionQueryResult,
    QueryResult,
    TrackerBackend,
    TrackSample,
    frame_stamp_of,
    parse_qualified_track_id,
    qualify_track_id,
)


def _derive_stationary_speed_m_s(backend: Any) -> float:
    getter = getattr(backend, "default_stationary_speed_m_s", None)
    if callable(getter):
        val = float(getter())
        if np.isfinite(val) and val >= 0.0:
            return val
    spec = getattr(backend, "spec", None)
    ref_v = getattr(spec, "reference_speed_m_s", None)
    ratio = getattr(spec, "stationary_speed_ratio", None)
    floor = getattr(spec, "sensor_noise_floor_m", 1e-4)
    if ref_v is not None and ratio is not None:
        return max(float(floor), float(ref_v) * float(ratio))
    try:
        from ..spec import stationary_speed_of
    except ImportError:
        from ..core.spec import stationary_speed_of
    return float(stationary_speed_of(None))


def _coerce_seed(item: EntitySeed | dict[str, Any]) -> EntitySeed:
    if isinstance(item, EntitySeed):
        return item
    if isinstance(item, dict):
        return EntitySeed(**item)
    raise ValueError("Seed must be an EntitySeed or mapping")


def _extract_states(raw: Any) -> list[EntityState]:
    if isinstance(raw, QueryResult):
        return [*raw.entities, *raw.unresolved]
    if isinstance(raw, dict):
        items = list(raw.values())
    elif isinstance(getattr(raw, "tracks", None), dict):
        items = list(raw.tracks.values())
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        return []
    return items if all(isinstance(x, EntityState) for x in items) else []


HISTORY_WINDOW = 4


def _estimate_velocity(samples: Sequence[TrackSample]) -> tuple[float, float, float] | None:
    tail = samples[len(samples) - min(len(samples), HISTORY_WINDOW):]
    obs = [s for s in tail if s.visibility == "observed" and s.xyz is not None]
    if len(obs) < 2:
        return None
    obs = [s for s in obs if s.phase == obs[-1].phase]
    if len(obs) < 2 or obs[-1].time_s - obs[0].time_s <= 1e-6:
        return (0.0, 0.0, 0.0) if len(obs) >= 2 else None
    t = np.array([s.time_s - obs[0].time_s for s in obs], dtype=float)
    t -= t.mean()
    denom = float(t @ t)
    if denom <= 1e-12:
        return (0.0, 0.0, 0.0)
    vel = (t @ np.array([s.xyz for s in obs], dtype=float)) / denom
    return (float(vel[0]), float(vel[1]), float(vel[2]))


class TrackingSession:
    """Manages one homogeneous object-species tracker instance over a shared observation stream."""

    def __init__(
        self,
        name: str,
        backend: TrackerBackend,
        *,
        phase_continuity: bool = False,
        stationary_speed_m_s: float | None = None,
    ) -> None:
        self.name = name
        self.backend = backend
        self.phase_continuity = bool(phase_continuity)
        self.stationary_speed_m_s = (
            _derive_stationary_speed_m_s(backend)
            if stationary_speed_m_s is None
            else float(stationary_speed_m_s)
        )
        self.seeds: dict[str, EntitySeed] = {}
        self.track_labels: dict[str, str] = {}
        self.track_tags: dict[str, tuple[str, ...]] = {}
        self.history_by_track: dict[str, list[TrackSample]] = {}
        self.active_phase: str | None = None
        self.last_stamp: FrameStamp | None = None
        self.started = False

    def accepts_manipulation(self) -> bool:
        fn = getattr(self.backend, "accepts_manipulation", None)
        if callable(fn):
            return bool(fn())
        spec = getattr(self.backend, "spec", None)
        return bool(getattr(spec, "manipulated_targets", True))

    def track_anchor_xyz(self, track_id: str) -> tuple[float, float, float] | None:
        fn = getattr(self.backend, "track_anchor_xyz", None)
        if callable(fn):
            xyz = fn(track_id)
            if xyz is not None:
                return tuple(float(v) for v in xyz)
        for sample in reversed(self.history_by_track.get(track_id, ())):
            if sample.xyz is not None:
                return sample.xyz
        sd = self.seeds.get(track_id)
        return sd.world_xyz if sd is not None else None

    def knows_track(self, track_id: str) -> bool:
        if track_id in self.history_by_track or track_id in self.track_labels or track_id in self.seeds:
            return True
        return self.track_anchor_xyz(track_id) is not None

    def _replay_observations(self, obs_buffer: Sequence[Any], current_phase: str | None) -> list[Any]:
        if not obs_buffer:
            return []
        if self.phase_continuity:
            order = {"demonstration": 0, "execution": 1}
            return sorted(obs_buffer, key=lambda o: (order.get(frame_stamp_of(o).phase, 2), frame_stamp_of(o).index))
        phase = current_phase or frame_stamp_of(obs_buffer[-1]).phase
        return sorted((o for o in obs_buffer if frame_stamp_of(o).phase == phase), key=lambda o: frame_stamp_of(o).index)

    def _record_samples(self, states: Iterable[EntityState], stamp: FrameStamp) -> None:
        for st in states:
            if st.track_id not in self.track_labels and st.label:
                self.track_labels[st.track_id] = st.label
            if st.tags and st.track_id not in self.track_tags:
                self.track_tags[st.track_id] = st.tags
            if st.solved_history is not None:
                self.history_by_track[st.track_id] = list(st.solved_history)
                continue
            series = self.history_by_track.setdefault(st.track_id, [])
            if series and series[-1].phase == stamp.phase and series[-1].index == stamp.index:
                continue
            speed = None
            if st.visibility == "observed" and st.xyz is not None:
                prev = next((s for s in reversed(series) if s.phase == stamp.phase and s.visibility == "observed" and s.xyz is not None), None)
                if prev is not None and stamp.time_s > prev.time_s + 1e-6:
                    speed = float(np.linalg.norm(np.asarray(st.xyz) - np.asarray(prev.xyz))) / (stamp.time_s - prev.time_s)
                else:
                    speed = 0.0
            series.append(
                TrackSample(
                    stamp.phase,
                    stamp.index,
                    stamp.time_s,
                    st.visibility,
                    st.xyz if st.visibility == "observed" else None,
                    speed,
                    dict(st.views),
                )
            )

    def _register_seed_meta(self, sd: EntitySeed) -> None:
        self.seeds[sd.seed_id] = sd
        if sd.track_id:
            self.track_labels[sd.track_id] = sd.label
            if sd.tags:
                self.track_tags[sd.track_id] = sd.tags

    def _feed_backend(self, obs: Any, *, held_id: str | None = None, held: dict[str, Any] | None = None) -> Any:
        if held is not None:
            try:
                return self.backend.feed(obs, held_id=held_id, held=held)
            except TypeError:
                return self.backend.feed(obs, held_id=held_id)
        return self.backend.feed(obs, held_id=held_id)

    def prepare_start(
        self,
        obs_buffer: Sequence[Any],
        *,
        seeds: Sequence[EntitySeed | dict[str, Any]] | None = None,
    ) -> tuple[list[Any], dict[str, Any]]:
        self.backend.reset()
        self.seeds.clear()
        self.history_by_track.clear()
        self.last_stamp = None
        current_phase = frame_stamp_of(obs_buffer[-1]).phase if obs_buffer else None
        self.active_phase = None if self.phase_continuity else current_phase
        seed_list = [_coerce_seed(s) for s in (seeds or ())]
        for sd in seed_list:
            self._register_seed_meta(sd)
        replay = self._replay_observations(obs_buffer, current_phase)
        if replay:
            cur_stamp = frame_stamp_of(replay[-1])
            allowed_phases = {frame_stamp_of(o).phase for o in replay}
            keys = {(frame_stamp_of(o).phase, frame_stamp_of(o).index) for o in replay}
            prepared: list[EntitySeed] = []
            for sd in seed_list:
                if sd.phase is not None and sd.phase not in allowed_phases:
                    raise ValueError("Seed phase requires phase_continuity=True")
                eff_phase = sd.phase or cur_stamp.phase
                eff_idx = sd.frame_index if sd.frame_index is not None else cur_stamp.index
                if (eff_phase, eff_idx) not in keys:
                    raise ValueError(f"Seed {sd.seed_id!r} references missing frame ({eff_phase}, {eff_idx})")
                pinned = replace(sd, frame_index=eff_idx, phase=eff_phase)
                self.seeds[pinned.seed_id] = pinned
                prepared.append(pinned)
            if prepared:
                self.backend.seed(prepared, None)
        elif seed_list:
            self.backend.seed(seed_list, None)
        info = {
            "name": self.name,
            "replayed_frames": len(replay),
            "seed_ids": sorted(self.seeds),
            "phase_continuity": self.phase_continuity,
            "stationary_speed_m_s": self.stationary_speed_m_s,
        }
        return replay, info

    def start(self, obs_buffer: Sequence[Any], *, seeds: Sequence[EntitySeed | dict[str, Any]] | None = None) -> dict[str, Any]:
        replay, info = self.prepare_start(obs_buffer, seeds=seeds)
        for obs in replay:
            self.ingest(obs)
        self.started = True
        return info

    def ingest(self, obs: Any, *, held_id: str | None = None, held: dict[str, Any] | None = None) -> None:
        stamp = frame_stamp_of(obs)
        if not self.phase_continuity and self.active_phase is not None and stamp.phase != self.active_phase:
            return
        if self.active_phase is None and not self.phase_continuity:
            self.active_phase = stamp.phase
        self.last_stamp = stamp
        states = _extract_states(self._feed_backend(obs, held_id=held_id, held=held))
        if states:
            self._record_samples(states, stamp)

    def tag(
        self,
        *,
        track_id: str | None = None,
        label: str | None = None,
        tags: Sequence[str] | None = None,
        seeds: Sequence[EntitySeed | dict[str, Any]] | None = None,
        obs_buffer: Sequence[Any] = (),
    ) -> dict[str, Any]:
        updated_tracks, added_seeds = [], []
        if track_id is not None:
            sess_prefix, local_tid = parse_qualified_track_id(str(track_id), (self.name,))
            tid = local_tid if sess_prefix == self.name else str(track_id).strip()
            if not tid:
                raise ValueError("track_id must be a non-empty string")
            if label is not None:
                if not isinstance(label, str) or not label.strip():
                    raise ValueError("label must be a non-empty string")
                self.track_labels[tid] = label.strip()
            if tags is not None:
                self.track_tags[tid] = tuple(dict.fromkeys((*self.track_tags.get(tid, ()), *(str(t).strip() for t in tags if str(t).strip()))))
            updated_tracks.append(tid)
        if seeds:
            new_seeds = [_coerce_seed(s) for s in seeds]
            needs_replay = False
            for sd in new_seeds:
                self._register_seed_meta(sd)
                added_seeds.append(sd.seed_id)
                if sd.frame_index is not None and self.last_stamp is not None and (
                    sd.frame_index < self.last_stamp.index or (sd.phase and sd.phase != self.last_stamp.phase)
                ):
                    needs_replay = True
            if needs_replay and obs_buffer:
                saved_labels, saved_tags = dict(self.track_labels), dict(self.track_tags)
                self.start(obs_buffer, seeds=list(self.seeds.values()))
                self.track_labels.update(saved_labels)
                self.track_tags.update(saved_tags)
            else:
                self.backend.seed(new_seeds, obs_buffer[-1] if obs_buffer else None)
        if not updated_tracks and not added_seeds:
            raise ValueError("tag() requires track_id or seeds")
        return {
            "updated_tracks": updated_tracks,
            "added_seeds": added_seeds,
            "track_labels": dict(self.track_labels),
            "track_tags": {k: list(v) for k, v in self.track_tags.items()},
        }

    def query(
        self,
        *,
        labels: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        track_ids: Sequence[str] | None = None,
        observed_only: bool = False,
    ) -> QueryResult:
        states = _extract_states(self.backend.solve())
        stamp = self.last_stamp or (states[0].frame_stamp if states else None)
        if stamp is not None and states:
            self._record_samples(states, stamp)
        label_set = set(labels) if labels is not None else None
        tag_set = set(tags) if tags is not None else None
        id_set: set[str] | None = None
        if track_ids is not None:
            id_set = set()
            for raw_id in track_ids:
                pref, loc = parse_qualified_track_id(str(raw_id), (self.name,))
                if pref == self.name:
                    id_set.add(loc)
                elif ":" not in str(raw_id):
                    id_set.add(str(raw_id).strip())
        resolved, unresolved = [], []
        for st in states:
            eff_label = self.track_labels.get(st.track_id, st.label)
            eff_tags = tuple(dict.fromkeys((*st.tags, *self.track_tags.get(st.track_id, ()))))
            vel = st.velocity_m_s if st.velocity_m_s is not None else _estimate_velocity(self.history_by_track.get(st.track_id, ()))
            stationary = (
                st.is_stationary
                if st.is_stationary is not None
                else (None if vel is None else float(np.linalg.norm(vel)) <= self.stationary_speed_m_s)
            )
            fresh = stamp is not None and st.frame_stamp is not None and st.frame_stamp.key == stamp.key
            handle = (
                dict(st.object_handle)
                if isinstance(st.object_handle, dict) and st.object_handle
                else {
                    "session": self.name,
                    "track_id": st.track_id,
                    "qualified_id": qualify_track_id(self.name, st.track_id),
                }
            )
            norm = replace(
                st,
                label=eff_label,
                tags=eff_tags,
                velocity_m_s=vel,
                is_stationary=stationary,
                object_handle=handle,
                actionable=bool(st.visibility == "observed" and st.xyz is not None and fresh),
            )
            if (id_set is not None and norm.track_id not in id_set) or (label_set and norm.label not in label_set) or (tag_set and not (tag_set & set(norm.tags))):
                continue
            if norm.actionable:
                resolved.append(norm)
            elif not observed_only:
                unresolved.append(norm)
        return QueryResult(
            stamp,
            resolved,
            unresolved,
            {
                "session": self.name,
                "observed_count": len(resolved),
                "unresolved_count": len(unresolved),
                "total_count": len(resolved) + len(unresolved),
            },
        )

    def history(
        self,
        target: str,
        *,
        since_index: int | None = None,
        phase: str | None = None,
        stationary_speed_m_s: float | None = None,
    ) -> KinematicHistory:
        if not self.history_by_track and self.last_stamp is not None:
            self.query()
        pref, loc = parse_qualified_track_id(target, (self.name,))
        tid = self._resolve_track_id(loc if pref == self.name else target)
        thresh = self.stationary_speed_m_s if stationary_speed_m_s is None else float(stationary_speed_m_s)
        series = [
            s
            for s in self.history_by_track.get(tid, ())
            if (phase is None or s.phase == phase) and (since_index is None or s.index >= since_index)
        ]
        obs = [s for s in series if s.visibility == "observed" and s.xyz is not None]
        first_seen = (obs[0].phase, obs[0].index, obs[0].time_s) if obs else None
        last_seen = (obs[-1].phase, obs[-1].index, obs[-1].time_s) if obs else None
        total_disp = float(np.linalg.norm(np.asarray(obs[-1].xyz) - np.asarray(obs[0].xyz))) if len(obs) >= 2 else 0.0
        path_len, peak_speed, intervals, moving_start = 0.0, 0.0, [], None
        for i, s in enumerate(obs):
            if i > 0 and s.phase == obs[i - 1].phase:
                path_len += float(np.linalg.norm(np.asarray(s.xyz) - np.asarray(obs[i - 1].xyz)))
            spd = s.speed_m_s or 0.0
            peak_speed = max(peak_speed, spd)
            if spd > thresh and moving_start is None:
                moving_start = s.index
            elif spd <= thresh and moving_start is not None:
                intervals.append((moving_start, obs[i - 1].index))
                moving_start = None
        if moving_start is not None and obs:
            intervals.append((moving_start, obs[-1].index))
        stationary_dur, currently_stationary = 0.0, False
        if obs and (obs[-1].speed_m_s or 0.0) <= thresh:
            currently_stationary = True
            tail_start = obs[-1].time_s
            for s in reversed(obs):
                if s.phase != obs[-1].phase or (s.speed_m_s or 0.0) > thresh:
                    break
                tail_start = s.time_s
            stationary_dur = max(0.0, obs[-1].time_s - tail_start)
        return KinematicHistory(
            tid,
            self.track_labels.get(tid, tid),
            self.track_tags.get(tid, ()),
            series,
            first_seen,
            last_seen,
            total_disp,
            path_len,
            peak_speed,
            intervals,
            stationary_dur,
            currently_stationary,
        )

    def _resolve_track_id(self, target: str) -> str:
        if target in self.history_by_track or target in self.track_labels:
            return target
        matches = [tid for tid, lbl in self.track_labels.items() if lbl == target]
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"{'Ambiguous' if matches else 'Unknown'} track_id or label: {target!r}")


class SessionManager:
    """Routes an observation stream across multiple species TrackingSessions with cross-session held disambiguation."""

    def __init__(self, *, shared_cache_factory: Callable[[], Any] | None = None, obs_freezer: Callable[[Any], Any] | None = None) -> None:
        self.sessions: dict[str, TrackingSession] = {}
        self.observations: list[Any] = []
        self._trial_key: tuple[str, int] | None = None
        self._shared_cache_factory = shared_cache_factory
        self._shared_cache: Any = None
        self.obs_freezer = obs_freezer
        self._held_latch: tuple[str, str, str] | None = None

    @property
    def shared_cache(self) -> Any:
        if self._shared_cache is None and self._shared_cache_factory is not None:
            self._shared_cache = self._shared_cache_factory()
        return self._shared_cache

    def _grasp_reference_xyz(self, obs: Any, held_dict: dict[str, Any] | None) -> np.ndarray | None:
        tcp = getattr(obs, "tcp", None)
        if tcp is None and isinstance(obs, dict):
            tcp = obs.get("tcp")
        if tcp is None:
            return None
        arr = np.asarray(tcp, dtype=float).ravel()
        if arr.size < 3 or not np.isfinite(arr[:3]).all():
            return None
        base = arr[:3].copy()
        if isinstance(held_dict, dict) and held_dict.get("offset") is not None:
            off = np.asarray(held_dict["offset"], dtype=float).ravel()
            if off.shape == (3,) and np.isfinite(off).all():
                base = base + off
        return base

    def _route_held(
        self,
        obs: Any,
        *,
        held_id: str | None = None,
        held: dict[str, Any] | None = None,
    ) -> dict[str, tuple[str, dict[str, Any]]]:
        held_dict = dict(held) if isinstance(held, dict) else None
        raw = held_id if held_id is not None else (held_dict.get("id") if held_dict else None)
        if raw is None or not str(raw).strip() or not self.sessions:
            self._held_latch = None
            return {}
        raw_str = str(raw).strip()
        base_payload = held_dict if held_dict is not None else {"id": raw_str}

        # 1. Explicit session qualification via held['session'], held['object_handle'], or 'session:track_id'
        explicit_sess: str | None = None
        local_tid = raw_str
        if held_dict is not None:
            if isinstance(held_dict.get("session"), str) and held_dict["session"] in self.sessions:
                explicit_sess = held_dict["session"]
            elif isinstance(held_dict.get("object_handle"), dict):
                oh_sess = held_dict["object_handle"].get("session")
                oh_tid = held_dict["object_handle"].get("track_id")
                if isinstance(oh_sess, str) and oh_sess in self.sessions:
                    explicit_sess = oh_sess
                    if isinstance(oh_tid, str) and oh_tid.strip():
                        local_tid = oh_tid.strip()
        pref, parsed_tid = parse_qualified_track_id(local_tid, self.sessions.keys())
        if pref is not None:
            explicit_sess = pref
            local_tid = parsed_tid
        if explicit_sess is not None:
            self._held_latch = (raw_str, explicit_sess, local_tid)
            return {explicit_sess: (local_tid, {**base_payload, "id": local_tid, "session": explicit_sess})}

        # 2. Single-session fast path (preserves 100% legacy compatibility unless foreign 'other:tid' prefix)
        if len(self.sessions) == 1:
            sole_name, sole_sess = next(iter(self.sessions.items()))
            if ":" in raw_str and not sole_sess.knows_track(raw_str):
                return {}
            self._held_latch = (raw_str, sole_name, raw_str)
            return {sole_name: (raw_str, {**base_payload, "id": raw_str, "session": sole_name})}

        # 3. Multi-session bare track_id disambiguation (latched across continuous grasp)
        if self._held_latch is not None and self._held_latch[0] == raw_str and self._held_latch[1] in self.sessions:
            latched_sess, latched_tid = self._held_latch[1], self._held_latch[2]
            return {latched_sess: (latched_tid, {**base_payload, "id": latched_tid, "session": latched_sess})}

        all_sessions = list(self.sessions.values())
        any_manipulable = any(s.accepts_manipulation() for s in all_sessions)
        pool = [s for s in all_sessions if s.accepts_manipulation()] if any_manipulable else all_sessions
        knowing = [s for s in pool if s.knows_track(raw_str)]
        candidates = knowing if knowing else pool
        if not candidates:
            return {}

        chosen = candidates[0]
        if len(candidates) > 1:
            grasp_xyz = self._grasp_reference_xyz(obs, held_dict)
            if grasp_xyz is not None:
                scored: list[tuple[float, int, TrackingSession]] = []
                for idx, sess in enumerate(candidates):
                    anchor = sess.track_anchor_xyz(raw_str)
                    dist = float(np.linalg.norm(np.asarray(anchor, dtype=float) - grasp_xyz)) if anchor is not None else float("inf")
                    scored.append((dist, idx, sess))
                scored.sort(key=lambda item: (item[0], item[1]))
                chosen = scored[0][2]

        self._held_latch = (raw_str, chosen.name, raw_str)
        return {chosen.name: (raw_str, {**base_payload, "id": raw_str, "session": chosen.name})}

    def ingest(self, obs: Any, *, held_id: str | None = None, held: dict[str, Any] | None = None) -> None:
        stamp = frame_stamp_of(obs)
        if self._trial_key is not None and stamp.trial_key != self._trial_key:
            self.sessions.clear()
            self.observations.clear()
            self._shared_cache = None
            self._held_latch = None
        self._trial_key = stamp.trial_key
        stored_obs = self.obs_freezer(obs) if callable(self.obs_freezer) else obs
        self.observations.append(stored_obs)
        routed = self._route_held(stored_obs, held_id=held_id, held=held)
        for name, session in list(self.sessions.items()):
            target_held = routed.get(name)
            if target_held is not None:
                session.ingest(stored_obs, held_id=target_held[0], held=target_held[1])
            else:
                session.ingest(stored_obs, held_id=None, held=None)

    def register_session(self, session: TrackingSession) -> TrackingSession:
        self.sessions[session.name] = session
        return session

    def session_names(self) -> tuple[str, ...]:
        return tuple(self.sessions.keys())

    def get(self, name: str) -> TrackingSession:
        if name not in self.sessions:
            raise KeyError(f"Unknown tracking session: {name!r}")
        return self.sessions[name]

    def remove(self, name: str) -> TrackingSession | None:
        if self._held_latch is not None and self._held_latch[1] == name:
            self._held_latch = None
        return self.sessions.pop(name, None)

    def clear_sessions(self) -> list[str]:
        names = list(self.sessions.keys())
        self.sessions.clear()
        self._held_latch = None
        return names

    def query_all(
        self,
        *,
        names: Sequence[str] | None = None,
        labels: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        track_ids: Sequence[str] | None = None,
        observed_only: bool = False,
    ) -> MultiSessionQueryResult:
        chosen_names = [str(n) for n in names] if names is not None else list(self.sessions.keys())
        per_session: dict[str, QueryResult] = {}
        entities: list[EntityState] = []
        unresolved: list[EntityState] = []
        stamp: FrameStamp | None = None
        for name in chosen_names:
            sess = self.get(name)
            scoped_ids: list[str] | None = None
            if track_ids is not None:
                scoped_ids = []
                for raw_id in track_ids:
                    pref, loc = parse_qualified_track_id(str(raw_id), self.sessions.keys())
                    if pref is None:
                        scoped_ids.append(str(raw_id))
                    elif pref == name:
                        scoped_ids.append(loc)
                if not scoped_ids:
                    per_session[name] = QueryResult(sess.last_stamp, [], [], {"session": name, "observed_count": 0, "unresolved_count": 0, "total_count": 0})
                    continue
            qr = sess.query(labels=labels, tags=tags, track_ids=scoped_ids, observed_only=observed_only)
            per_session[name] = qr
            if qr.frame_stamp is not None and (stamp is None or qr.frame_stamp > stamp):
                stamp = qr.frame_stamp
            entities.extend(qr.entities)
            unresolved.extend(qr.unresolved)
        return MultiSessionQueryResult(
            stamp,
            per_session,
            entities,
            unresolved,
            {
                "sessions": chosen_names,
                "observed_count": len(entities),
                "unresolved_count": len(unresolved),
                "total_count": len(entities) + len(unresolved),
            },
        )

    def get_observation(self, *, frame_index: int | None = None, phase: str | None = None) -> Any:
        if not self.observations:
            raise ValueError("No observations ingested yet")
        if frame_index is None:
            matches = [o for o in self.observations if phase is None or frame_stamp_of(o).phase == phase]
            if not matches:
                raise ValueError(f"No observations in phase {phase!r}")
            return matches[-1]
        for obs in reversed(self.observations):
            st = frame_stamp_of(obs)
            if st.index == frame_index and (phase is None or st.phase == phase):
                return obs
        raise ValueError(f"Observation not found for phase={phase!r}, frame_index={frame_index}")
