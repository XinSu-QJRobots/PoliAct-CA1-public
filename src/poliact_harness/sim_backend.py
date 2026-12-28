"""Host-side simulator subprocess backend and GPU slot coordination."""
from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Callable, Protocol
import uuid


_SINGLE_THREAD_ENV: dict[str, str] = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "OPENCV_NUM_THREADS": "1",
    "TORCH_NUM_THREADS": "1",
}
_COLD_SPAWN_SEM = threading.Semaphore(16)


class StepRejectedError(RuntimeError):
    """Non-fatal pre-execution IK rejection; episode remains open and consumes 0 steps."""

    def __init__(self, message: str, rejection: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.rejection = dict(rejection or {"state": "not_executed", "stage": "public_inverse_kinematics"})


class SimBackendSession(Protocol):
    """Sanitized public episode interface returned by a host simulator backend."""

    instruction: str
    limit: int
    frequency_hz: int
    steps: int
    terminated: bool
    truncated: bool
    success: bool
    status_str: str
    failure_reason: str
    error_message: str
    robot_calibration: dict[str, Any]

    def reset_frames(self) -> list[dict[str, Any]]: ...
    def step(self, action: list[float]) -> list[dict[str, Any]]: ...
    def observe(self) -> list[dict[str, Any]]: ...
    def close(self, *, error: str | None = None) -> dict[str, Any]: ...


BackendFactory = Callable[[str, str, int, int, Path, str], SimBackendSession]
# signature: (domain, task, episode, seed, output_dir, action_space) -> SimBackendSession


class GpuSlotPool:
    """Cross-process fcntl.flock GPU worker slot coordinator."""

    def __init__(self, lock_dir: Path, gpu_ids: list[int], slots_per_gpu: int = 1) -> None:
        self.lock_dir = Path(lock_dir).resolve()
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self.slots: list[tuple[int, int]] = [
            (int(g), int(s))
            for s in range(max(1, int(slots_per_gpu)))
            for g in (gpu_ids or [0])
        ]

    def acquire_slot(
        self,
        *,
        timeout_s: float = 300.0,
        poll_s: float = 0.05,
        preferred_slots: set[tuple[int, int]] | None = None,
        avoid_slots: set[tuple[int, int]] | None = None,
    ) -> tuple[int, int, Any]:
        deadline = time.monotonic() + timeout_s
        if preferred_slots or avoid_slots:
            pref = preferred_slots or set()
            avoid = avoid_slots or set()
            ordered = (
                [s for s in self.slots if s in pref]
                + [s for s in self.slots if s not in pref and s not in avoid]
                + [s for s in self.slots if s in avoid and s not in pref]
            )
        else:
            ordered = self.slots
        while True:
            for gpu_id, slot_idx in ordered:
                lock_file = self.lock_dir / f"gpu_{gpu_id}_slot_{slot_idx}.lock"
                handle = lock_file.open("a+b")
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return gpu_id, slot_idx, handle
                except BlockingIOError:
                    handle.close()
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for a free GPU worker slot")
            time.sleep(poll_s)

    def acquire(self, *, timeout_s: float = 300.0, poll_s: float = 0.05) -> tuple[int, Any]:
        gpu_id, _slot_idx, handle = self.acquire_slot(timeout_s=timeout_s, poll_s=poll_s)
        return gpu_id, handle

    @staticmethod
    def release(handle: Any) -> None:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _terminate_proc(proc: subprocess.Popen[str] | None, stderr_fh: Any | None) -> None:
    if proc is not None:
        try:
            if proc.poll() is None:
                if proc.stdin is not None:
                    try:
                        proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                        proc.stdin.flush()
                    except Exception:
                        pass
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5)
        except Exception:
            pass
    if stderr_fh is not None:
        try:
            stderr_fh.close()
        except Exception:
            pass


def _worker_env(
    *,
    gpu_id: int,
    domain: str,
    harness_src: str,
    benchmark_src: str,
    original_overlay_root: str,
) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(_SINGLE_THREAD_ENV)
    base_pp = f"{original_overlay_root}:{harness_src}" if domain == "original" else f"{benchmark_src}:{harness_src}"
    extra_pp = os.environ.get("POLIACT_SIM_EXTRA_PYTHONPATH", "").strip()
    env["PYTHONPATH"] = f"{base_pp}:{extra_pp}" if extra_pp else base_pp
    return env


@dataclass
class _PooledWorker:
    gpu_id: int
    slot_idx: int
    domain: str
    proc: subprocess.Popen[str]
    stderr_fh: Any
    stderr_path: Path
    episodes_run: int = 0


class _PersistentWorkerPool:
    """Thread-safe pool of warm domain-segregated persistent sim_worker processes pinned per GPU slot."""

    def __init__(
        self,
        *,
        log_dir: Path,
        max_episodes_per_worker: int = 50,
        max_concurrent_spawns: int = 8,
        launcher: Callable[[str, int], tuple[list[str], dict[str, str]]] | None = None,
    ) -> None:
        self.launcher = launcher
        self.log_dir = Path(log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_episodes_per_worker = max(1, int(max_episodes_per_worker))
        self.max_concurrent_spawns = max(1, int(max_concurrent_spawns))
        self._spawn_sem = threading.Semaphore(self.max_concurrent_spawns)
        self._lock = threading.Lock()
        self._idle: dict[tuple[int, int], _PooledWorker] = {}
        self._closed = False
        atexit.register(self.close_all)

    def idle_slots_for_domain(self, domain: str) -> set[tuple[int, int]]:
        with self._lock:
            return {
                slot_key
                for slot_key, w in self._idle.items()
                if w.domain == domain and w.proc.poll() is None and w.episodes_run < self.max_episodes_per_worker
            }

    def idle_slots_for_other_domain(self, domain: str) -> set[tuple[int, int]]:
        with self._lock:
            return {
                slot_key
                for slot_key, w in self._idle.items()
                if w.domain != domain and w.proc.poll() is None and w.episodes_run < self.max_episodes_per_worker
            }

    def prewarm(
        self,
        *,
        gpu_pool: GpuSlotPool,
        counts_by_domain: dict[str, int],
        sim_python: str,
        harness_src: str,
        benchmark_src: str,
        original_overlay_root: str,
        conditioning_video_frames: int,
        save_video: bool,
    ) -> dict[str, int]:
        """Pre-spawn warm persistent workers into distinct GPU slots (respecting _spawn_sem)."""
        plan: list[tuple[int, int, str]] = []
        slot_iter = iter(gpu_pool.slots)
        for domain, count in counts_by_domain.items():
            for _ in range(max(0, int(count))):
                try:
                    gpu_id, slot_idx = next(slot_iter)
                except StopIteration:
                    break
                plan.append((gpu_id, slot_idx, str(domain)))
        if not plan:
            return {d: 0 for d in counts_by_domain}

        def _spawn_one(item: tuple[int, int, str]) -> str:
            gpu_id, slot_idx, domain = item
            pw = self.checkout(
                gpu_id=gpu_id,
                slot_idx=slot_idx,
                domain=domain,
                sim_python=sim_python,
                harness_src=harness_src,
                benchmark_src=benchmark_src,
                original_overlay_root=original_overlay_root,
                conditioning_video_frames=conditioning_video_frames,
                save_video=save_video,
            )
            with self._lock:
                if self._closed:
                    evicted = pw
                else:
                    evicted = self._idle.get((gpu_id, slot_idx))
                    self._idle[(gpu_id, slot_idx)] = pw
            if evicted is not None:
                _terminate_proc(evicted.proc, evicted.stderr_fh)
            return domain

        spawned: dict[str, int] = {d: 0 for d in counts_by_domain}
        with ThreadPoolExecutor(max_workers=min(len(plan), self.max_concurrent_spawns)) as ex:
            for domain in ex.map(_spawn_one, plan):
                spawned[domain] = spawned.get(domain, 0) + 1
        return spawned

    def checkout(
        self,
        *,
        gpu_id: int,
        slot_idx: int,
        domain: str,
        sim_python: str,
        harness_src: str,
        benchmark_src: str,
        original_overlay_root: str,
        conditioning_video_frames: int,
        save_video: bool,
    ) -> _PooledWorker:
        slot_key = (int(gpu_id), int(slot_idx))
        stale: _PooledWorker | None = None
        with self._lock:
            existing = self._idle.pop(slot_key, None)
        if existing is not None:
            if (
                existing.domain == domain
                and existing.proc.poll() is None
                and existing.episodes_run < self.max_episodes_per_worker
            ):
                return existing
            stale = existing
        if stale is not None:
            _terminate_proc(stale.proc, stale.stderr_fh)

        if self.launcher is not None:
            cmd, env = self.launcher(sim_python, gpu_id)
        else:
            env = _worker_env(gpu_id=gpu_id, domain=domain, harness_src=harness_src,
                              benchmark_src=benchmark_src, original_overlay_root=original_overlay_root)
            cmd = [sim_python, "-m", "poliact_harness.sim_worker", "--domain", domain,
                   "--persistent", "--conditioning-video-frames", str(int(conditioning_video_frames))]
            if not save_video:
                cmd.append("--no-video")

        stderr_path = self.log_dir / f"worker_g{gpu_id}_s{slot_idx}_{domain}.stderr.log"
        stderr_fh = stderr_path.open("a", encoding="utf-8")
        proc: subprocess.Popen[str] | None = None
        try:
            # Cap simultaneous CUDA/Vulkan driver initializations to avoid nvidia.ko RM lock convoys.
            with self._spawn_sem:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=stderr_fh,
                    text=True,
                    env=env,
                    bufsize=1,
                )
                first_line = proc.stdout.readline() if proc.stdout else ""
            if not first_line:
                rc = proc.wait(timeout=10)
                tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1000:]
                raise RuntimeError(f"persistent sim_worker exited during startup (rc={rc}): {tail}")
            resp = json.loads(first_line)
            if not resp.get("ok"):
                raise RuntimeError(f"persistent sim_worker startup error: {resp.get('error')}")
            return _PooledWorker(
                gpu_id=gpu_id,
                slot_idx=slot_idx,
                domain=domain,
                proc=proc,
                stderr_fh=stderr_fh,
                stderr_path=stderr_path,
                episodes_run=0,
            )
        except BaseException:
            _terminate_proc(proc, stderr_fh)
            raise

    def checkin(self, worker: _PooledWorker) -> None:
        worker.episodes_run += 1
        if worker.proc.poll() is not None or worker.episodes_run >= self.max_episodes_per_worker:
            _terminate_proc(worker.proc, worker.stderr_fh)
            return
        slot_key = (worker.gpu_id, worker.slot_idx)
        evicted: _PooledWorker | None = None
        with self._lock:
            if self._closed:
                evicted = worker
            else:
                evicted = self._idle.get(slot_key)
                self._idle[slot_key] = worker
        if evicted is not None:
            _terminate_proc(evicted.proc, evicted.stderr_fh)

    def discard(self, worker: _PooledWorker) -> None:
        _terminate_proc(worker.proc, worker.stderr_fh)

    def close_all(self) -> None:
        with self._lock:
            self._closed = True
            workers = list(self._idle.values())
            self._idle.clear()
        for w in workers:
            _terminate_proc(w.proc, w.stderr_fh)


class SubprocessSimBackend:
    """One isolated episode session backed by an exclusive GPU-slot sim_worker subprocess."""

    def __init__(
        self,
        *,
        domain: str,
        task: str,
        episode: int,
        seed: int,
        output_dir: Path,
        action_space: str,
        sim_python: str,
        harness_src: str,
        benchmark_src: str,
        original_overlay_root: str,
        ipc_frames_dir: str,
        gpu_pool: GpuSlotPool,
        conditioning_video_frames: int = 512,
        save_video: bool = True,
        record_mode: str = "full",
        worker_pool: _PersistentWorkerPool | None = None,
    ) -> None:
        self._gpu_pool = gpu_pool
        self._worker_pool = worker_pool
        self._pooled_worker: _PooledWorker | None = None
        self.output_dir = Path(output_dir).resolve()
        self.session_id = f"w_{uuid.uuid4().hex[:10]}"
        pref_slots = worker_pool.idle_slots_for_domain(domain) if worker_pool is not None else None
        avoid_slots = worker_pool.idle_slots_for_other_domain(domain) if worker_pool is not None else None
        self.gpu_id, self.slot_idx, self._gpu_lock = gpu_pool.acquire_slot(
            timeout_s=600.0,
            preferred_slots=pref_slots,
            avoid_slots=avoid_slots,
        )
        self.proc: subprocess.Popen[str] | None = None
        self._stderr_fh: Any = None
        self.instruction = ""
        self.limit = 1000
        self.frequency_hz = 20
        self.steps = 0
        self.terminated = False
        self.truncated = False
        self.success = False
        self.status_str = ""
        self.failure_reason = ""
        self.error_message = ""
        self.robot_calibration: dict[str, Any] = {}
        self._initial_frames: list[dict[str, Any]] = []
        self._closed = False

        try:
            if worker_pool is not None:
                pw = worker_pool.checkout(
                    gpu_id=self.gpu_id,
                    slot_idx=self.slot_idx,
                    domain=domain,
                    sim_python=sim_python,
                    harness_src=harness_src,
                    benchmark_src=benchmark_src,
                    original_overlay_root=original_overlay_root,
                    conditioning_video_frames=conditioning_video_frames,
                    save_video=save_video,
                )
                self._pooled_worker = pw
                self.proc = pw.proc
                resp = self._rpc(
                    {
                        "op": "reset",
                        "seed": int(seed),
                        "domain": domain,
                        "task": task,
                        "episode": int(episode),
                        "action_space": action_space,
                        "session_id": self.session_id,
                        "output_dir": str(self.output_dir),
                        "ipc_frames_dir": ipc_frames_dir,
                        "conditioning_video_frames": int(conditioning_video_frames),
                        "save_video": bool(save_video),
                        "record_mode": record_mode if domain == "original" else "full",
                    }
                )
            else:
                env = _worker_env(
                    gpu_id=self.gpu_id,
                    domain=domain,
                    harness_src=harness_src,
                    benchmark_src=benchmark_src,
                    original_overlay_root=original_overlay_root,
                )
                cmd = [
                    sim_python,
                    "-m",
                    "poliact_harness.sim_worker",
                    "--domain",
                    domain,
                    "--task",
                    task,
                    "--episode",
                    str(int(episode)),
                    "--action-space",
                    action_space,
                    "--session-id",
                    self.session_id,
                    "--output-dir",
                    str(self.output_dir),
                    "--ipc-frames-dir",
                    ipc_frames_dir,
                    "--conditioning-video-frames",
                    str(int(conditioning_video_frames)),
                ]
                if not save_video:
                    cmd.append("--no-video")
                if domain == "original" and record_mode == "failures_only":
                    cmd.extend(["--record-mode", "failures_only"])

                self._stderr_fh = (self.output_dir / "sim_worker.stderr.log").open("w", encoding="utf-8")
                with _COLD_SPAWN_SEM:
                    self.proc = subprocess.Popen(
                        cmd,
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=self._stderr_fh,
                        text=True,
                        env=env,
                        bufsize=1,
                    )
                    first_line = self.proc.stdout.readline() if self.proc.stdout else ""
                if not first_line:
                    rc = self.proc.wait(timeout=10)
                    stderr_tail = (self.output_dir / "sim_worker.stderr.log").read_text(encoding="utf-8", errors="replace")[-1000:]
                    raise RuntimeError(f"sim_worker exited during reset (rc={rc}): {stderr_tail}")
                resp = json.loads(first_line)
                if not resp.get("ok"):
                    raise RuntimeError(f"sim_worker reset error: {resp.get('error')}")

            self.instruction = str(resp.get("instruction", ""))
            self.limit = int(resp.get("limit", 1000))
            self.frequency_hz = int(resp.get("frequency_hz", 20))
            self.robot_calibration = dict(resp.get("robot_calibration") or {})
            self._update(resp)
            self._initial_frames = list(resp.get("frames") or [])
        except BaseException:
            self._cleanup_process(reusable=False)
            raise

    def _update(self, resp: dict[str, Any]) -> None:
        self.steps = int(resp.get("control_step", self.steps))
        self.terminated = bool(resp.get("terminated", self.terminated))
        self.truncated = bool(resp.get("truncated", self.truncated))
        self.success = bool(resp.get("success", self.success))
        self.status_str = str(resp.get("status", self.status_str))
        self.failure_reason = str(resp.get("failure_reason", ""))
        self.error_message = str(resp.get("error_message", ""))

    def _rpc(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("sim_worker process is not running")
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("sim_worker closed stdout unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok"):
            if resp.get("rejected"):
                raise StepRejectedError(str(resp.get("error") or "IK rejected"), resp.get("rejection"))
            raise RuntimeError(f"sim_worker error: {resp.get('error')}")
        return resp

    def reset_frames(self) -> list[dict[str, Any]]:
        return self._initial_frames

    def observe(self) -> list[dict[str, Any]]:
        resp = self._rpc({"op": "observe"})
        self._update(resp)
        return list(resp.get("frames") or [])

    def step(self, action: list[float]) -> list[dict[str, Any]]:
        resp = self._rpc({"op": "step", "action": [float(x) for x in action]})
        self._update(resp)
        return list(resp.get("frames") or [])

    def _cleanup_process(self, *, reusable: bool = False) -> None:
        if self._pooled_worker is not None and self._worker_pool is not None:
            pw = self._pooled_worker
            self._pooled_worker = None
            self.proc = None
            if reusable and pw.proc.poll() is None:
                self._worker_pool.checkin(pw)
            else:
                self._worker_pool.discard(pw)
        else:
            if self.proc is not None:
                try:
                    if self.proc.poll() is None:
                        self.proc.terminate()
                        try:
                            self.proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            self.proc.kill()
                            self.proc.wait(timeout=5)
                except Exception:
                    pass
                self.proc = None
            if self._stderr_fh is not None:
                try:
                    self._stderr_fh.close()
                except Exception:
                    pass
                self._stderr_fh = None
        if self._gpu_lock is not None:
            self._gpu_pool.release(self._gpu_lock)
            self._gpu_lock = None

    def close(self, *, error: str | None = None) -> dict[str, Any]:
        if self._closed:
            return {"success": self.success, "control_steps": self.steps, "status": self.status_str}
        self._closed = True
        outcome = {
            "success": bool(self.success),
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
            "control_steps": int(self.steps),
            "limit": int(self.limit),
            "status": self.status_str or ("success" if self.success else "incomplete"),
            "failure_reason": self.failure_reason,
            "error_message": self.error_message,
            "error": error,
        }
        reusable = False
        try:
            if self.proc is not None and self.proc.poll() is None:
                resp = self._rpc({"op": "close", "error": error})
                if isinstance(resp.get("outcome"), dict):
                    outcome = resp["outcome"]
                if self._pooled_worker is not None and error is None and resp.get("ok"):
                    reusable = True
        except Exception:
            reusable = False
        finally:
            self._cleanup_process(reusable=reusable)
        return outcome


def make_subprocess_backend_factory(
    *,
    sim_python: Path,
    harness_src: Path,
    benchmark_src: Path,
    original_overlay_root: Path,
    ipc_frames_dir: Path,
    gpu_pool: GpuSlotPool,
    conditioning_video_frames: int = 512,
    save_video: bool = True,
    reuse_workers: bool = False,
    max_episodes_per_worker: int = 50,
    max_concurrent_spawns: int = 8,
    launcher: Callable[[str, int], tuple[list[str], dict[str, str]]] | None = None,
) -> BackendFactory:
    """Create a backend factory pinned to exclusive GPU slots (optionally reusing warm workers per slot)."""
    sim_py = os.path.abspath(str(sim_python))
    h_src = str(Path(harness_src).resolve())
    b_src = str(Path(benchmark_src).resolve())
    ov_src = str(Path(original_overlay_root).resolve())
    ipc_root = str(Path(ipc_frames_dir).resolve())
    worker_pool = (
        _PersistentWorkerPool(
            launcher=launcher,
            log_dir=gpu_pool.lock_dir,
            max_episodes_per_worker=max_episodes_per_worker,
            max_concurrent_spawns=max_concurrent_spawns,
        )
        if reuse_workers
        else None
    )

    def _factory(
        domain: str,
        task: str,
        episode: int,
        seed: int,
        output_dir: Path,
        action_space: str,
        *,
        record_mode: str = "full",
    ) -> SubprocessSimBackend:
        return SubprocessSimBackend(
            domain=domain,
            task=task,
            episode=episode,
            seed=seed,
            output_dir=output_dir,
            action_space=action_space,
            sim_python=sim_py,
            harness_src=h_src,
            benchmark_src=b_src,
            original_overlay_root=ov_src,
            ipc_frames_dir=ipc_root,
            gpu_pool=gpu_pool,
            conditioning_video_frames=conditioning_video_frames,
            save_video=save_video,
            record_mode=record_mode,
            worker_pool=worker_pool,
        )

    def _prewarm(counts_by_domain: dict[str, int]) -> dict[str, int]:
        if worker_pool is None:
            return {d: 0 for d in counts_by_domain}
        return worker_pool.prewarm(
            gpu_pool=gpu_pool,
            counts_by_domain=counts_by_domain,
            sim_python=sim_py,
            harness_src=h_src,
            benchmark_src=b_src,
            original_overlay_root=ov_src,
            conditioning_video_frames=conditioning_video_frames,
            save_video=save_video,
        )

    _factory.close_all = worker_pool.close_all if worker_pool is not None else (lambda: None)  # type: ignore[attr-defined]
    _factory.prewarm = _prewarm  # type: ignore[attr-defined]
    return _factory
