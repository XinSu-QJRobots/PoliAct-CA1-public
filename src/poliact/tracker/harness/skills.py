"""Composable multi-tracker skill pack supporting single-species and multi-species orchestration."""
from __future__ import annotations

from dataclasses import dataclass, is_dataclass, replace
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from PIL import Image

from .protocol import EntitySeed, build_backend, frame_stamp_of, parse_qualified_track_id, qualify_track_id
from .render import render_tracks
from .session import SessionManager, TrackingSession

_BUNDLE_KEYS = ("trackers", "sessions")


def _load_raw_spec(spec: Any) -> Any:
    if isinstance(spec, Path):
        return json.loads(spec.read_text(encoding="utf-8"))
    if isinstance(spec, str) and spec.endswith(".json"):
        p = Path(spec)
        if not p.is_file():
            raise FileNotFoundError(f"Tracker spec JSON not found: {spec}")
        return json.loads(p.read_text(encoding="utf-8"))
    return spec


def _extract_bundle(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    found = [k for k in _BUNDLE_KEYS if k in raw and isinstance(raw[k], dict)]
    if not found:
        return None
    if len(found) != 1 or set(raw) - {found[0]}:
        raise ValueError('Multi-tracker spec bundle must contain exclusively "trackers" or "sessions"')
    bundle = raw[found[0]]
    if not bundle:
        raise ValueError("Multi-tracker spec bundle cannot be empty")
    return {str(k).strip(): v for k, v in bundle.items()}


def _spec_phase_continuity(spec: Any) -> bool | None:
    if isinstance(spec, dict):
        if "phase_continuity" in spec:
            return bool(spec["phase_continuity"])
        world = spec.get("world")
        if isinstance(world, dict) and "phase_continuity" in world:
            return bool(world["phase_continuity"])
        return None
    return getattr(spec, "phase_continuity", None)


def _apply_phase_continuity(spec: Any, phase_continuity: bool | None) -> tuple[Any, bool]:
    spec_pc = _spec_phase_continuity(spec)
    eff_pc = bool(spec_pc) if phase_continuity is None else bool(phase_continuity)
    if isinstance(spec, dict):
        world = spec.get("world")
        if isinstance(world, dict):
            return {**spec, "world": {**world, "phase_continuity": eff_pc}}, eff_pc
        return {**spec, "phase_continuity": eff_pc}, eff_pc
    if isinstance(spec, str) and phase_continuity is not None:
        return {"preset": spec, "phase_continuity": eff_pc}, eff_pc
    if is_dataclass(spec) and phase_continuity is not None and hasattr(spec, "phase_continuity"):
        return replace(spec, phase_continuity=eff_pc), eff_pc
    return spec, eff_pc


@dataclass(frozen=True)
class SkillOutput:
    ok: bool
    status: str
    message: str
    data: dict[str, Any]

    def to_json_dict(self) -> dict[str, Any]:
        payload = {k: v for k, v in self.data.items() if k not in ("result", "history")}
        return {"ok": self.ok, "status": self.status, "message": self.message, "data": payload}


class TrackingSkillPack:
    """Self-contained multi-tracker skill pack for single-species or heterogeneous multi-species tasks."""

    SKILL_NAMES = (
        "track.start",
        "track.start_all",
        "track.tag",
        "track.query",
        "track.query_all",
        "track.history",
        "track.stop",
        "track.stop_all",
    )

    def __init__(self, manager: SessionManager | None = None, *, default_backend: str | Callable[..., Any] | None = None) -> None:
        self.manager = manager if manager is not None else SessionManager()
        self.default_backend = default_backend

    def sessions(self) -> tuple[str, ...]:
        return self.manager.session_names()

    def start(
        self,
        name: str,
        *,
        backend: str | Callable[..., Any] | None = None,
        spec: Any = None,
        seeds: Sequence[EntitySeed | dict[str, Any]] | None = None,
        phase_continuity: bool | None = None,
        stationary_speed_m_s: float | None = None,
    ) -> SkillOutput:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Session name must be a non-empty string")
        clean_name = name.strip()
        chosen = backend if backend is not None else self.default_backend
        if chosen is None:
            raise ValueError("A tracker backend must be supplied")

        resolved_spec = _load_raw_spec(spec)
        bundle = _extract_bundle(resolved_spec)
        if bundle is not None:
            if clean_name in bundle:
                resolved_spec = bundle[clean_name]
            elif len(bundle) == 1:
                resolved_spec = next(iter(bundle.values()))
            else:
                raise KeyError(f"Session {clean_name!r} not found in multi-tracker spec bundle {sorted(bundle)}")

        eff_spec, eff_pc = _apply_phase_continuity(resolved_spec, phase_continuity)
        impl = build_backend(chosen, eff_spec, shared_cache=self.manager.shared_cache)
        if phase_continuity is None:
            eff_pc = bool(getattr(getattr(impl, "spec", None), "phase_continuity", eff_pc))
        session = TrackingSession(
            clean_name,
            impl,
            phase_continuity=eff_pc,
            stationary_speed_m_s=stationary_speed_m_s,
        )
        info = session.start(self.manager.observations, seeds=seeds)
        self.manager.register_session(session)
        return SkillOutput(True, "ok", "tracking_session_started", info)

    def start_all(
        self,
        specs: Any,
        *,
        backend: str | Callable[..., Any] | None = None,
        seeds_by_session: Mapping[str, Sequence[EntitySeed | dict[str, Any]]] | None = None,
        phase_continuity: bool | None = None,
        default_name: str = "default",
    ) -> SkillOutput:
        raw = _load_raw_spec(specs)
        bundle = _extract_bundle(raw)
        if bundle is None:
            if isinstance(raw, dict) and raw and all(isinstance(v, (dict, str)) or hasattr(v, "geometry_mode") for v in raw.values()) and not (
                set(raw) & {"world", "sensor", "geometry", "manipulation", "dynamics", "observation", "lifecycle", "resolution", "preset", "geometry_mode"}
            ):
                bundle = {str(k).strip(): v for k, v in raw.items()}
            else:
                bundle = {default_name.strip(): raw}
        started: dict[str, Any] = {}
        if len(bundle) <= 1:
            for sess_name, sub_spec in bundle.items():
                sub_seeds = (seeds_by_session or {}).get(sess_name)
                out = self.start(
                    sess_name,
                    backend=backend,
                    spec=sub_spec,
                    seeds=sub_seeds,
                    phase_continuity=phase_continuity,
                )
                started[sess_name] = out.data
        else:
            chosen = backend if backend is not None else self.default_backend
            if chosen is None:
                raise ValueError("A tracker backend must be supplied")
            prepared_sessions: list[tuple[TrackingSession, list[Any], dict[str, Any]]] = []
            for sess_name, sub_spec in bundle.items():
                if not isinstance(sess_name, str) or not sess_name.strip():
                    raise ValueError("Session name must be a non-empty string")
                clean_name = sess_name.strip()
                resolved_spec = _load_raw_spec(sub_spec)
                sub_bundle = _extract_bundle(resolved_spec)
                if sub_bundle is not None:
                    if clean_name in sub_bundle:
                        resolved_spec = sub_bundle[clean_name]
                    elif len(sub_bundle) == 1:
                        resolved_spec = next(iter(sub_bundle.values()))
                    else:
                        raise KeyError(f"Session {clean_name!r} not found in multi-tracker spec bundle {sorted(sub_bundle)}")
                eff_spec, eff_pc = _apply_phase_continuity(resolved_spec, phase_continuity)
                impl = build_backend(chosen, eff_spec, shared_cache=self.manager.shared_cache)
                if phase_continuity is None:
                    eff_pc = bool(getattr(getattr(impl, "spec", None), "phase_continuity", eff_pc))
                session = TrackingSession(clean_name, impl, phase_continuity=eff_pc)
                sub_seeds = (seeds_by_session or {}).get(sess_name)
                replay, info = session.prepare_start(self.manager.observations, seeds=sub_seeds)
                prepared_sessions.append((session, replay, info))

            # Interleave replay frame-by-frame so all sessions share hot SceneCache entries with max_frames=1.
            first_replay = prepared_sessions[0][1]
            same_stream = all(
                len(rp) == len(first_replay) and all(a is b for a, b in zip(rp, first_replay))
                for _, rp, _ in prepared_sessions[1:]
            )
            if same_stream:
                sessions_only = [s for s, _, _ in prepared_sessions]
                for obs in first_replay:
                    for sess in sessions_only:
                        sess.ingest(obs)
            else:
                # Merge per-session replay streams in deterministic order while grouping identical observations.
                positions = [0] * len(prepared_sessions)
                order_map = {"demonstration": 0, "video_demo": 0, "execution": 1}
                while True:
                    next_key = None
                    for idx, (_, rp, _) in enumerate(prepared_sessions):
                        pos = positions[idx]
                        if pos < len(rp):
                            st = frame_stamp_of(rp[pos])
                            k = (order_map.get(st.phase, 2), st.index)
                            if next_key is None or k < next_key:
                                next_key = k
                    if next_key is None:
                        break
                    for idx, (sess, rp, _) in enumerate(prepared_sessions):
                        pos = positions[idx]
                        if pos < len(rp):
                            st = frame_stamp_of(rp[pos])
                            if (order_map.get(st.phase, 2), st.index) == next_key:
                                sess.ingest(rp[pos])
                                positions[idx] = pos + 1

            for sess, _, info in prepared_sessions:
                sess.started = True
                self.manager.register_session(sess)
                started[sess.name] = info
        return SkillOutput(
            True,
            "ok",
            "tracking_sessions_started",
            {"sessions": started, "session_names": list(started.keys())},
        )

    def tag(
        self,
        name: str,
        *,
        track_id: str | None = None,
        label: str | None = None,
        tags: Sequence[str] | None = None,
        seeds: Sequence[EntitySeed | dict[str, Any]] | None = None,
    ) -> SkillOutput:
        info = self.manager.get(name).tag(
            track_id=track_id,
            label=label,
            tags=tags,
            seeds=seeds,
            obs_buffer=self.manager.observations,
        )
        return SkillOutput(True, "ok", "tracking_tags_updated", info)

    def query(
        self,
        name: str,
        *,
        labels: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        track_ids: Sequence[str] | None = None,
        observed_only: bool = False,
    ) -> SkillOutput:
        result = self.manager.get(name).query(
            labels=labels,
            tags=tags,
            track_ids=track_ids,
            observed_only=observed_only,
        )
        return SkillOutput(True, "ok", "tracking_query_complete", {"result": result, **result.to_dict()})

    def query_all(
        self,
        *,
        names: Sequence[str] | None = None,
        labels: Sequence[str] | None = None,
        tags: Sequence[str] | None = None,
        track_ids: Sequence[str] | None = None,
        observed_only: bool = False,
    ) -> SkillOutput:
        result = self.manager.query_all(
            names=names,
            labels=labels,
            tags=tags,
            track_ids=track_ids,
            observed_only=observed_only,
        )
        return SkillOutput(True, "ok", "tracking_multi_query_complete", {"result": result, **result.to_dict()})

    def history(
        self,
        name: str | None = None,
        *,
        target: str,
        since_index: int | None = None,
        phase: str | None = None,
        stationary_speed_m_s: float | None = None,
    ) -> SkillOutput:
        sess_name = name
        eff_target = target
        if sess_name is None:
            pref, loc = parse_qualified_track_id(target, self.manager.session_names())
            if pref is None:
                if len(self.manager.sessions) == 1:
                    sess_name = next(iter(self.manager.sessions))
                else:
                    raise ValueError("history() across multiple sessions requires session 'name' or qualified 'session:track_id'")
            else:
                sess_name, eff_target = pref, loc
        hist = self.manager.get(sess_name).history(
            eff_target,
            since_index=since_index,
            phase=phase,
            stationary_speed_m_s=stationary_speed_m_s,
        )
        return SkillOutput(True, "ok", "tracking_history_complete", {"history": hist, **hist.to_dict()})

    def stop(self, name: str) -> SkillOutput:
        removed = self.manager.remove(name)
        if removed is None:
            raise KeyError(f"Unknown tracking session: {name!r}")
        return SkillOutput(True, "ok", "tracking_session_stopped", {"name": name, "tracked_ids": sorted(removed.history_by_track)})

    def stop_all(self) -> SkillOutput:
        stopped = self.manager.clear_sessions()
        return SkillOutput(True, "ok", "tracking_all_sessions_stopped", {"stopped_sessions": stopped})

    def execute(self, skill_name: str, **args: Any) -> SkillOutput:
        dispatch = {
            "track.start": self.start,
            "track.start_all": self.start_all,
            "track.tag": self.tag,
            "track.query": self.query,
            "track.query_all": self.query_all,
            "track.history": self.history,
            "track.stop": self.stop,
            "track.stop_all": self.stop_all,
        }
        fn = dispatch.get(skill_name)
        if fn is None:
            return SkillOutput(False, "unknown_skill", f"Unknown skill: {skill_name}", {})
        try:
            return fn(**args)
        except (TypeError, ValueError, KeyError, FileNotFoundError) as exc:
            return SkillOutput(False, "invalid_arguments", str(exc), {})

    def render(
        self,
        name: str | None = None,
        *,
        names: Sequence[str] | None = None,
        camera: str,
        frame_index: int | None = None,
        phase: str | None = None,
        track_ids: Sequence[str] | None = None,
        labels: Sequence[str] | None = None,
        title: str | None = None,
    ) -> Image.Image:
        chosen_names = (
            [name]
            if name is not None
            else ([str(n) for n in names] if names is not None else list(self.manager.session_names()))
        )
        if not chosen_names:
            raise ValueError("No active tracking sessions to render")
        multi = len(chosen_names) > 1
        obs = self.manager.get_observation(frame_index=frame_index, phase=phase)
        stamp = frame_stamp_of(obs)
        cam_obj = obs.cameras[camera] if hasattr(obs, "cameras") else obs["cameras"][camera]
        rgb = cam_obj.rgb if hasattr(cam_obj, "rgb") else cam_obj["rgb"]
        items: list[dict[str, Any]] = []
        for sess_name in chosen_names:
            session = self.manager.get(sess_name)
            if frame_index is None:
                q = session.query(track_ids=track_ids, labels=labels)
                for e in q.entities + q.unresolved:
                    if camera in e.views:
                        tid = qualify_track_id(sess_name, e.track_id) if multi else e.track_id
                        items.append({"track_id": tid, "label": e.label, "bbox": e.views[camera]})
            else:
                if not session.history_by_track and session.last_stamp is not None:
                    session.query()
                id_set = set(track_ids) if track_ids is not None else None
                lbl_set = set(labels) if labels is not None else None
                for tid, series in session.history_by_track.items():
                    q_tid = qualify_track_id(sess_name, tid)
                    lbl = session.track_labels.get(tid, tid)
                    if id_set and tid not in id_set and q_tid not in id_set:
                        continue
                    if lbl_set and lbl not in lbl_set:
                        continue
                    match = next((s for s in series if s.phase == stamp.phase and s.index == stamp.index), None)
                    if match is not None and camera in match.views:
                        items.append({"track_id": q_tid if multi else tid, "label": lbl, "bbox": match.views[camera]})
        return render_tracks(rgb, items, title=title or f"{stamp.phase}#{stamp.index} ({camera})")

    @staticmethod
    def tool_schemas() -> list[dict[str, Any]]:
        specs = [
            ("track.start", "Start a named species tracking session and replay buffered frames.", ["name"], {"name": {"type": "string"}, "backend": {"type": "string"}, "spec": {"type": ["object", "string", "null"]}, "seeds": {"type": "array"}, "phase_continuity": {"type": "boolean"}}),
            ("track.start_all", "Start multiple species tracking sessions from a multi-tracker spec bundle.", ["specs"], {"specs": {"type": ["object", "string"]}, "backend": {"type": "string"}, "seeds_by_session": {"type": "object"}, "phase_continuity": {"type": "boolean"}}),
            ("track.tag", "Bind labels/tags on an existing track or register incremental seeds.", ["name"], {"name": {"type": "string"}, "track_id": {"type": "string"}, "label": {"type": "string"}, "tags": {"type": "array"}, "seeds": {"type": "array"}}),
            ("track.query", "Query current objective 3D/2D entity state and visibility for one session.", ["name"], {"name": {"type": "string"}, "labels": {"type": "array"}, "tags": {"type": "array"}, "track_ids": {"type": "array"}, "observed_only": {"type": "boolean"}}),
            ("track.query_all", "Query current objective 3D/2D entity state across all or selected active sessions.", [], {"names": {"type": "array"}, "labels": {"type": "array"}, "tags": {"type": "array"}, "track_ids": {"type": "array"}, "observed_only": {"type": "boolean"}}),
            ("track.history", "Query objective kinematic history, motion intervals, and stationarity.", ["target"], {"name": {"type": "string"}, "target": {"type": "string"}, "since_index": {"type": "integer"}, "phase": {"type": "string", "enum": ["demonstration", "execution"]}, "stationary_speed_m_s": {"type": "number"}}),
            ("track.stop", "Stop a named tracking session and release its stream hook.", ["name"], {"name": {"type": "string"}}),
            ("track.stop_all", "Stop all active tracking sessions.", [], {}),
        ]
        return [{"name": n, "description": d, "parameters": {"type": "object", "required": r, "properties": p}} for n, d, r, p in specs]
