"""Host-side dual simulator broker over Unix domain socket (sim.sock).

Runs outside the developer sandbox so robomme_plus, env_metadata, GPUs, and
attempts.sqlite3 never enter the agent namespace. Exposes:
- domain="original": unlimited Original RoboMME train rollouts (separate log)
- domain="plus_train": budget-capped Plus train rollouts with reserve-before-construct
  accounting, single-attempt resets, automatic workspace snapshotting, and
  read-only sanitized rollout publication.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import inspect
import json
import math
import mmap
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any, Iterator
import uuid

import numpy as np

from ._ipc import JsonLineUnixServer, unix_json_rpc
from .audit_daemon import AuditStore
from .ledger import RolloutLedger
from .robomemarena.tasks import ACTION_SPACES, TRAIN_DOMAIN, assert_train_seed
from .sim_backend import (
    BackendFactory,
    GpuSlotPool,
    SimBackendSession,
    StepRejectedError,
    SubprocessSimBackend,
    make_subprocess_backend_factory,
)


def _save_frame_batch(ipc_dir: Path, session_id: str, batch_idx: int, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Spill raw RGB-D numpy arrays into one 8-byte-aligned binary blob and return compact JSON metadata."""
    if frames and isinstance(frames[0], dict) and ("npz_relpath" in frames[0] or "bin_relpath" in frames[0]):
        return frames
    sess_dir = ipc_dir / session_id
    sess_dir.mkdir(parents=True, exist_ok=True)
    bin_name = f"b{batch_idx:05d}.bin"
    bin_path = sess_dir / bin_name
    bin_rel = f"{session_id}/{bin_name}"
    descriptors: list[dict[str, Any]] = []
    offset = 0
    with bin_path.open("wb") as fh:
        for i, frame in enumerate(frames):
            array_specs: dict[str, list[Any]] = {}
            arrays: dict[str, np.ndarray] = {}
            cams_meta: dict[str, Any] = {}
            for cam_name, cam in (frame.get("cameras") or {}).items():
                if "rgb" in cam:
                    arrays[f"{cam_name}_rgb"] = np.ascontiguousarray(cam["rgb"], dtype=np.uint8)
                if cam.get("depth_m") is not None:
                    arrays[f"{cam_name}_depth_m"] = np.ascontiguousarray(cam["depth_m"], dtype=np.float32)
                cams_meta[cam_name] = {
                    "intrinsics": np.asarray(cam["intrinsics"], dtype=float).tolist(),
                    "camera_to_world": np.asarray(cam["camera_to_world"], dtype=float).tolist(),
                }
            for prop_key in ("joint_state", "eef_state", "gripper_state"):
                if prop_key in frame:
                    arrays[prop_key] = np.ascontiguousarray(frame[prop_key], dtype=np.float64)
            for name, arr in arrays.items():
                pad = (-offset) & 7
                if pad:
                    fh.write(b"\x00" * pad)
                    offset += pad
                raw = memoryview(arr).cast("B")
                fh.write(raw)
                array_specs[name] = [offset, list(arr.shape), arr.dtype.str]
                offset += len(raw)
            descriptors.append(
                {
                    "bin_relpath": bin_rel,
                    "arrays": array_specs,
                    "frame_index": int(frame.get("frame_index", i)),
                    "phase": str(frame.get("phase", "execution")),
                    "control_step": int(frame.get("control_step", 0)),
                    "joint_state": np.asarray(frame.get("joint_state", []), dtype=float).tolist(),
                    "eef_state": np.asarray(frame.get("eef_state", []), dtype=float).tolist(),
                    "gripper_state": np.asarray(frame.get("gripper_state", []), dtype=float).tolist(),
                    "cameras": cams_meta,
                    "extra": {key: frame["extra"][key] for key in
                              ("robot_base_pos", "image_shape_hw", "raw_gripper_qpos")
                              if key in (frame.get("extra") or {})},
                }
            )
    bin_path.chmod(0o444)
    return descriptors


@dataclass
class _ActiveSession:
    session_id: str
    domain: str
    task: str
    episode: int
    seed: int
    attempt_id: int | None
    output_dir: Path
    backend: SimBackendSession
    client_run_id: str | None = None
    record_mode: str = "full"
    policy_revision: str | None = None
    batch_counter: int = 0
    closed: bool = False
    close_result: dict[str, Any] = field(default_factory=dict)
    last_activity: float = field(default_factory=time.monotonic)
    lock: threading.RLock = field(default_factory=threading.RLock)


class SimulatorBrokerCore:
    """Thread-safe host broker managing original and budgeted Plus training sessions."""

    def __init__(
        self,
        *,
        ledger: RolloutLedger,
        audit_store: AuditStore,
        workspace_dir: Path,
        ipc_frames_dir: Path,
        public_rollouts_dir: Path,
        original_rollouts_dir: Path,
        backend_factory: BackendFactory,
        session_idle_timeout_s: float = 1800.0,
    ) -> None:
        self.ledger = ledger
        self.audit_store = audit_store
        self.workspace_dir = Path(workspace_dir).resolve()
        self.ipc_frames_dir = Path(ipc_frames_dir).resolve()
        self.public_rollouts_dir = Path(public_rollouts_dir).resolve()
        self.original_rollouts_dir = Path(original_rollouts_dir).resolve()
        self.backend_factory = backend_factory
        try:
            sig = inspect.signature(backend_factory)
            self._factory_accepts_record_mode = (
                "record_mode" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
        except (TypeError, ValueError):
            self._factory_accepts_record_mode = False
        self.session_idle_timeout_s = float(session_idle_timeout_s)
        self.ipc_frames_dir.mkdir(parents=True, exist_ok=True)
        self.public_rollouts_dir.mkdir(parents=True, exist_ok=True)
        self.original_rollouts_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sessions: dict[str, _ActiveSession] = {}
        self._aborted_runs: dict[str, str] = {}
        self._inflight_resets: dict[str, list[threading.Event]] = {}

    def _reap_idle_sessions(self) -> None:
        if self.session_idle_timeout_s <= 0:
            return
        now = time.monotonic()
        with self._lock:
            stale = [
                sid
                for sid, sess in self._sessions.items()
                if not sess.closed and (now - sess.last_activity) > self.session_idle_timeout_s
            ]
        for sid in stale:
            self.close(sid, error="session_idle_timeout")

    def status(self, task: str) -> dict[str, Any]:
        return {"ok": True, **self.ledger.status(task)}

    def reset(
        self,
        *,
        domain: str,
        task: str,
        episode: int | None = None,
        seed: int | None = None,
        action_space: str = "joint_angle",
        policy_revision: str | None = None,
        client_run_id: str | None = None,
        record_mode: str = "full",
    ) -> dict[str, Any]:
        self._reap_idle_sessions()
        arena = self.ledger.verify_binding().get("benchmark") == "robomemarena"
        if domain not in ((TRAIN_DOMAIN,) if arena else ("original", "plus_train")):
            raise ValueError(f"Unsupported simulator domain: {domain!r}")
        if arena and seed is not None:
            assert_train_seed(seed)
        if action_space not in (ACTION_SPACES if arena else ("joint_angle", "ee_pose", "waypoint", "joint_servo")):
            raise ValueError(f"Unsupported action_space: {action_space!r}")
        if record_mode not in ("full", "failures_only"):
            raise ValueError(f"Unsupported record_mode: {record_mode!r}")
        effective_record_mode = record_mode if domain == "original" else "full"

        run_id_str = str(client_run_id) if client_run_id else None
        inflight_evt: threading.Event | None = None
        if run_id_str:
            with self._lock:
                aborted_err = self._aborted_runs.get(run_id_str)
                if aborted_err is not None:
                    raise RuntimeError(f"Client run already aborted: {aborted_err}")
                inflight_evt = threading.Event()
                self._inflight_resets.setdefault(run_id_str, []).append(inflight_evt)

        try:
            return self._reset_body(
                domain=domain,
                task=task,
                episode=episode,
                seed=seed,
                action_space=action_space,
                policy_revision=policy_revision,
                run_id_str=run_id_str,
                effective_record_mode=effective_record_mode,
            )
        finally:
            if run_id_str and inflight_evt is not None:
                inflight_evt.set()
                with self._lock:
                    evts = self._inflight_resets.get(run_id_str)
                    if evts is not None:
                        try:
                            evts.remove(inflight_evt)
                        except ValueError:
                            pass
                        if not evts:
                            self._inflight_resets.pop(run_id_str, None)

    def _reset_body(
        self,
        *,
        domain: str,
        task: str,
        episode: int | None,
        seed: int | None,
        action_space: str,
        policy_revision: str | None,
        run_id_str: str | None,
        effective_record_mode: str,
    ) -> dict[str, Any]:
        session_id = uuid.uuid4().hex[:12]
        if domain in ("plus_train", TRAIN_DOMAIN):
            # 1. Snapshot workspace automatically before reserving start
            reason = "pre_plus_reset" if domain == "plus_train" else "pre_sim_reset"
            snap = self.audit_store.snapshot_workspace(self.workspace_dir, reason=f"{reason}:{task}")
            effective_rev = str(policy_revision or snap["revision"])
            if not self.audit_store.has_revision(effective_rev):
                effective_rev = snap["revision"]

            # 2. Reserve start in SQLite BEFORE constructing simulator
            reserved = self.ledger.reserve(task, policy_revision=effective_rev, seed=seed, episode=episode)
            attempt_id: int | None = reserved.attempt_id
            output_dir = reserved.attempt_dir
            chosen_ep = reserved.episode
            chosen_seed = reserved.seed
        else:
            attempt_id = None
            chosen_ep = int(episode or 0)
            chosen_seed = int(seed or 0)
            output_dir = self.original_rollouts_dir / task / f"orig_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{session_id}"
            output_dir.mkdir(parents=True, exist_ok=False)

        events_file = output_dir / "events.jsonl"
        try:
            if self._factory_accepts_record_mode:
                backend = self.backend_factory(
                    domain,
                    task,
                    chosen_ep,
                    chosen_seed,
                    output_dir,
                    action_space,
                    record_mode=effective_record_mode,
                )
            else:
                backend = self.backend_factory(domain, task, chosen_ep, chosen_seed, output_dir, action_space)
            frames = backend.reset_frames()
            if not events_file.is_file() or events_file.stat().st_size == 0:
                with events_file.open("a", encoding="utf-8") as ef:
                    ef.write(
                        json.dumps(
                            {
                                "event": "reset",
                                "domain": domain,
                                "task": task,
                                "episode": chosen_ep,
                                "seed": chosen_seed,
                                "attempt_id": attempt_id,
                                "limit": int(backend.limit),
                                "instruction": str(backend.instruction),
                            }
                        )
                        + "\n"
                    )
        except BaseException as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            if attempt_id is not None:
                self.ledger.finish(
                    attempt_id,
                    outcome={
                        "success": False,
                        "terminated": False,
                        "truncated": False,
                        "status": "setup_error",
                        "control_steps": 0,
                    },
                    error=err_msg,
                )
            raise

        sess = _ActiveSession(
            session_id=session_id,
            domain=domain,
            task=task,
            episode=chosen_ep,
            seed=chosen_seed,
            attempt_id=attempt_id,
            output_dir=output_dir,
            backend=backend,
            client_run_id=run_id_str,
            record_mode=effective_record_mode,
            policy_revision=str(policy_revision) if policy_revision else None,
            batch_counter=1,
        )
        with sess.lock:
            aborted_err: str | None = None
            with self._lock:
                if run_id_str:
                    aborted_err = self._aborted_runs.get(run_id_str)
                if aborted_err is None:
                    self._sessions[session_id] = sess
            if aborted_err is not None:
                try:
                    self._finish_session(sess, error=aborted_err)
                finally:
                    shutil.rmtree(self.ipc_frames_dir / session_id, ignore_errors=True)
                    if isinstance(sess.backend, SubprocessSimBackend):
                        shutil.rmtree(self.ipc_frames_dir / sess.backend.session_id, ignore_errors=True)
                raise RuntimeError(f"Client run aborted during reset: {aborted_err}")
            try:
                frame_meta = _save_frame_batch(self.ipc_frames_dir, session_id, 0, frames)
            except BaseException as exc:
                self.close(session_id, error=f"{type(exc).__name__}: {exc}")
                raise
        return {
            "ok": True,
            "op": "reset",
            "session_id": session_id,
            "domain": domain,
            "task": task,
            "attempt_id": attempt_id,
            "episode": chosen_ep,
            "seed": chosen_seed,
            "instruction": str(backend.instruction),
            "limit": int(backend.limit),
            "frequency_hz": int(backend.frequency_hz),
            "control_step": int(backend.steps),
            "terminated": bool(backend.terminated),
            "truncated": bool(backend.truncated),
            "success": bool(backend.success),
            "status": str(backend.status_str),
            "failure_reason": str(backend.failure_reason),
            "error_message": str(backend.error_message),
            "robot_calibration": backend.robot_calibration,
            "frames": frame_meta,
        }

    @contextmanager
    def _active_session(self, session_id: str) -> Iterator[_ActiveSession]:
        with self._lock:
            sess = self._sessions.get(session_id)
        if sess is None:
            raise KeyError(f"Unknown or closed simulator session: {session_id!r}")
        with sess.lock:
            if sess.closed:
                raise KeyError(f"Unknown or closed simulator session: {session_id!r}")
            sess.last_activity = time.monotonic()
            yield sess

    def observe(self, session_id: str) -> dict[str, Any]:
        with self._active_session(session_id) as sess:
            frames = sess.backend.observe()
            batch_idx = sess.batch_counter
            sess.batch_counter += 1
            frame_meta = _save_frame_batch(self.ipc_frames_dir, session_id, batch_idx, frames)
            return {
                "ok": True,
                "op": "observe",
                "session_id": session_id,
                "control_step": int(sess.backend.steps),
                "terminated": bool(sess.backend.terminated),
                "truncated": bool(sess.backend.truncated),
                "success": bool(sess.backend.success),
                "status": str(sess.backend.status_str),
                "failure_reason": str(sess.backend.failure_reason),
                "error_message": str(sess.backend.error_message),
                "frames": frame_meta,
            }

    def step(self, session_id: str, action: list[float]) -> dict[str, Any]:
        with self._active_session(session_id) as sess:
            try:
                frames = sess.backend.step(action)
            except StepRejectedError as exc:
                return {
                    "ok": False,
                    "op": "step",
                    "session_id": session_id,
                    "rejected": True,
                    "error": str(exc),
                    "rejection": exc.rejection,
                }
            except BaseException as exc:
                self.close(session_id, error=f"{type(exc).__name__}: {exc}")
                raise
            batch_idx = sess.batch_counter
            sess.batch_counter += 1
            frame_meta = _save_frame_batch(self.ipc_frames_dir, session_id, batch_idx, frames)
            resp = {
                "ok": True,
                "op": "step",
                "session_id": session_id,
                "control_step": int(sess.backend.steps),
                "limit": int(sess.backend.limit),
                "terminated": bool(sess.backend.terminated),
                "truncated": bool(sess.backend.truncated),
                "success": bool(sess.backend.success),
                "status": str(sess.backend.status_str),
                "failure_reason": str(sess.backend.failure_reason),
                "error_message": str(sess.backend.error_message),
                "frames": frame_meta,
            }
            if sess.backend.terminated or sess.backend.truncated:
                # Publish the outcome immediately. The client still needs to read this batch
                # before its explicit close releases the frame directory.
                closed_info = self._finish_session(sess)
                resp["published_rollout_relpath"] = closed_info.get("published_rollout_relpath")
            return resp

    def close(self, session_id: str, *, error: str | None = None) -> dict[str, Any]:
        with self._lock:
            sess = self._sessions.pop(session_id, None)
        if sess is None:
            return {"ok": True, "op": "close", "session_id": session_id, "already_closed": True}
        with sess.lock:
            try:
                return self._finish_session(sess, error=error)
            finally:
                shutil.rmtree(self.ipc_frames_dir / session_id, ignore_errors=True)
                if isinstance(sess.backend, SubprocessSimBackend):
                    shutil.rmtree(self.ipc_frames_dir / sess.backend.session_id, ignore_errors=True)

    def _finish_session(self, sess: _ActiveSession, *, error: str | None = None) -> dict[str, Any]:
        session_id = sess.session_id
        if sess.closed:
            return {**sess.close_result, "already_closed": True}
        sess.closed = True
        try:
            outcome = sess.backend.close(error=error)
        except Exception as exc:
            outcome = {
                "success": bool(sess.backend.success),
                "terminated": bool(sess.backend.terminated),
                "truncated": bool(sess.backend.truncated),
                "control_steps": int(sess.backend.steps),
                "status": "close_error",
            }
            error = error or f"{type(exc).__name__}: {exc}"

        published_rel = None
        if sess.attempt_id is not None:
            final_outcome = self.ledger.finish(sess.attempt_id, outcome=outcome, error=error)
            # Publish 0444 sanitized artifacts into /sandbox/rollouts/<Task>/attempt_XXXX/
            pub_dir = self.public_rollouts_dir / sess.task / f"attempt_{sess.attempt_id:04d}"
            pub_dir.mkdir(parents=True, exist_ok=True)
            summary_path = pub_dir / "outcome.json"
            if summary_path.exists():
                summary_path.chmod(0o644)
            summary_path.write_text(json.dumps(final_outcome, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            summary_path.chmod(0o444)
            recording = "rollout_rgb.h5" if sess.domain == TRAIN_DOMAIN else "rollout_rgbd.h5"
            for media_name in ("rollout.mp4", recording, "actions.jsonl", "observations.jsonl"):
                src_media = sess.output_dir / media_name
                if src_media.is_file():
                    dst_media = pub_dir / media_name
                    if dst_media.exists():
                        dst_media.chmod(0o644)
                        dst_media.unlink()
                    os.link(src_media, dst_media)
                    dst_media.chmod(0o444)
            published_rel = f"{sess.task}/attempt_{sess.attempt_id:04d}"
        else:
            orig_summary = {"error": error, **outcome}
            if sess.policy_revision:
                orig_summary["policy_sha256"] = sess.policy_revision
            (sess.output_dir / "outcome.json").write_text(
                json.dumps(orig_summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            if sess.domain == "original":
                pub_dir = self.public_rollouts_dir / sess.task / "original" / sess.output_dir.name
                pub_dir.mkdir(parents=True, exist_ok=True)
                summary_path = pub_dir / "outcome.json"
                if summary_path.exists():
                    summary_path.chmod(0o644)
                summary_path.write_text(json.dumps(orig_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                summary_path.chmod(0o444)
                if not (sess.record_mode == "failures_only" and bool(outcome.get("success"))):
                    for media_name in ("rollout.mp4", "rollout_rgbd.h5", "actions.jsonl", "observations.jsonl"):
                        src_media = sess.output_dir / media_name
                        if src_media.is_file():
                            dst_media = pub_dir / media_name
                            if dst_media.exists():
                                dst_media.chmod(0o644)
                                dst_media.unlink()
                            os.link(src_media, dst_media)
                            dst_media.chmod(0o444)
                published_rel = f"{sess.task}/original/{sess.output_dir.name}"

        if not (sess.domain == "original" and sess.record_mode == "failures_only" and bool(outcome.get("success"))):
            with (sess.output_dir / "events.jsonl").open("a", encoding="utf-8") as ef:
                ef.write(json.dumps({"event": "close", "error": error, "success": bool(outcome.get("success"))}) + "\n")

        sess.close_result = {
            "ok": True,
            "op": "close",
            "session_id": session_id,
            "attempt_id": sess.attempt_id,
            "outcome": outcome,
            "error": error,
            "published_rollout_relpath": published_rel,
        }
        return sess.close_result

    def close_run(self, client_run_id: str, *, error: str | None = None) -> dict[str, Any]:
        if not client_run_id:
            return {"ok": True, "op": "close_run", "closed": []}
        eff_err = error or "client_run_closed"
        with self._lock:
            self._aborted_runs[client_run_id] = eff_err
            if len(self._aborted_runs) > 1024:
                oldest = next(iter(self._aborted_runs))
                if oldest != client_run_id:
                    self._aborted_runs.pop(oldest, None)
            ids = [sid for sid, sess in self._sessions.items() if sess.client_run_id == client_run_id]
            inflight = list(self._inflight_resets.get(client_run_id, ()))
        closed = [self.close(sid, error=eff_err) for sid in ids]
        for evt in inflight:
            evt.wait(timeout=75.0)
        with self._lock:
            rem_ids = [sid for sid, sess in self._sessions.items() if sess.client_run_id == client_run_id]
        closed.extend(self.close(sid, error=eff_err) for sid in rem_ids)
        return {
            "ok": True,
            "op": "close_run",
            "client_run_id": client_run_id,
            "closed_count": len(closed),
            "waited_inflight": len(inflight),
        }

    def close_all(self) -> None:
        with self._lock:
            ids = list(self._sessions)
        for sid in ids:
            self.close(sid, error="broker_shutdown")


class SimulatorBrokerServer(JsonLineUnixServer):
    def __init__(self, socket_path: Path, core: SimulatorBrokerCore) -> None:
        self.core = core
        super().__init__(socket_path, max_line_bytes=4 * 1024 * 1024)

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op")
        if op == "status":
            return self.core.status(str(req["task"]))
        if op == "reset":
            return self.core.reset(
                domain=str(req.get("domain", "plus_train")),
                task=str(req["task"]),
                episode=req.get("episode"),
                seed=req.get("seed"),
                action_space=str(req.get("action_space", "joint_angle")),
                policy_revision=req.get("policy_revision"),
                client_run_id=req.get("client_run_id"),
                record_mode=str(req.get("record_mode", "full")),
            )
        if op == "observe":
            return self.core.observe(str(req["session_id"]))
        if op == "step":
            return self.core.step(str(req["session_id"]), list(req["action"]))
        if op == "close":
            return self.core.close(str(req["session_id"]), error=req.get("error"))
        if op == "close_run":
            return self.core.close_run(str(req.get("client_run_id") or ""), error=req.get("error"))
        return {"ok": False, "error": f"Unknown broker op: {op!r}"}

    def on_close(self) -> None:
        self.core.close_all()


class BrokerSimClient:
    """Sandbox-side client communicating exclusively with host SimulatorBroker over sim.sock."""

    def __init__(
        self,
        socket_path: Path | str | None = None,
        *,
        ipc_frames_root: Path | str | None = None,
        timeout_s: float = 300.0,
    ) -> None:
        self.socket_path = str(socket_path or os.environ.get("POLIACT_SIM_SOCK", "/run/poliact/sim.sock"))
        self.ipc_frames_root = Path(ipc_frames_root or os.environ.get("POLIACT_IPC_FRAMES_DIR", "/run/poliact_ipc"))
        self.timeout_s = float(timeout_s)
        self._bin_cache: tuple[str, Any, mmap.mmap] | None = None

    def close_ipc(self) -> None:
        if self._bin_cache is not None:
            _, fh, mm = self._bin_cache
            self._bin_cache = None
            try:
                mm.close()
            except Exception:
                pass
            try:
                fh.close()
            except Exception:
                pass

    def __del__(self) -> None:
        self.close_ipc()

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        reply = unix_json_rpc(self.socket_path, payload, timeout_s=self.timeout_s)
        if not reply.get("ok"):
            if reply.get("rejected"):
                return reply
            raise RuntimeError(f"{reply.get('error_type', 'BrokerError')}: {reply.get('error')}")
        return reply

    def status(self, task: str) -> dict[str, Any]:
        return self._rpc({"op": "status", "task": task})

    def reset(
        self,
        *,
        task: str,
        domain: str = "plus_train",
        episode: int | None = None,
        seed: int | None = None,
        action_space: str = "joint_angle",
        policy_revision: str | None = None,
        client_run_id: str | None = None,
        record_mode: str = "full",
    ) -> dict[str, Any]:
        run_id = client_run_id if client_run_id is not None else os.environ.get("POLIACT_RUN_ID")
        return self._rpc(
            {
                "op": "reset",
                "domain": domain,
                "task": task,
                "episode": episode,
                "seed": seed,
                "action_space": action_space,
                "policy_revision": policy_revision,
                "client_run_id": run_id,
                "record_mode": record_mode,
            }
        )

    def observe(self, session_id: str) -> dict[str, Any]:
        return self._rpc({"op": "observe", "session_id": session_id})

    def step(self, session_id: str, action: list[float]) -> dict[str, Any]:
        return self._rpc({"op": "step", "session_id": session_id, "action": [float(x) for x in action]})

    def close(self, session_id: str, *, error: str | None = None) -> dict[str, Any]:
        try:
            return self._rpc({"op": "close", "session_id": session_id, "error": error})
        finally:
            self.close_ipc()

    def close_run(self, client_run_id: str, *, error: str | None = None) -> dict[str, Any]:
        return self._rpc({"op": "close_run", "client_run_id": client_run_id, "error": error})

    def load_frame_arrays(self, frame_descriptor: dict[str, Any]) -> dict[str, np.ndarray]:
        bin_rel = frame_descriptor.get("bin_relpath")
        if bin_rel is not None:
            bin_path = self.ipc_frames_root / bin_rel
            key = str(bin_path)
            if self._bin_cache is None or self._bin_cache[0] != key:
                self.close_ipc()
                fh = bin_path.open("rb")
                size = os.fstat(fh.fileno()).st_size
                if size == 0:
                    fh.close()
                    return {}
                mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                self._bin_cache = (key, fh, mm)
            mm = self._bin_cache[2]
            out: dict[str, np.ndarray] = {}
            for name, (offset, shape, dtype_str) in (frame_descriptor.get("arrays") or {}).items():
                dt = np.dtype(dtype_str)
                count = math.prod(shape) if shape else 1
                out[name] = np.frombuffer(mm, dtype=dt, count=count, offset=int(offset)).reshape(shape).copy()
            return out
        npz_path = self.ipc_frames_root / frame_descriptor["npz_relpath"]
        with np.load(npz_path) as data:
            return {k: data[k].copy() for k in data.files}


__all__ = [
    "BackendFactory",
    "BrokerSimClient",
    "GpuSlotPool",
    "SimBackendSession",
    "SimulatorBrokerCore",
    "SimulatorBrokerServer",
    "StepRejectedError",
    "SubprocessSimBackend",
    "make_subprocess_backend_factory",
]
