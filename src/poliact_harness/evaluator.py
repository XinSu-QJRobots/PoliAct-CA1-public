"""Check-3 compliant frozen multi-GPU test evaluator with UNIQUE(task, episode) accounting."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import threading
from typing import Any, Callable, Sequence

from ._ipc import JsonLineUnixServer, utc_now as _utc_now
from .freeze import FreezeIntegrityError, verify_frozen_study
from .sandbox import SandboxConfig, exec_in_sandbox
from .sim_backend import BackendFactory, GpuSlotPool, StepRejectedError, make_subprocess_backend_factory

# Callback signature: (task, episode, gpu_id, frozen_framework_dir, frozen_policies_dir, output_dir) -> dict
EpisodeRunnerFn = Callable[[str, int, int, Path, Path, Path], dict[str, Any]]


def order_eval_work_items(tasks: Sequence[str], episodes: Sequence[int], *,
                          strategy: str = "interleaved_hard_first") -> list[tuple[str, int]]:
    if strategy == "interleaved_hard_first":
        return [(task, ep) for ep in sorted({int(e) for e in episodes}, reverse=True) for task in tasks]
    if strategy == "sequential":
        return [(task, int(ep)) for task in tasks for ep in episodes]
    raise ValueError(f"Unknown evaluation schedule: {strategy!r}")


class SingleTestEpisodeServer(JsonLineUnixServer):
    """Per-episode host Unix socket bridging one frozen bwrap policy to one plus_test sim_worker."""

    def __init__(
        self,
        socket_path: Path,
        *,
        backend_factory: BackendFactory,
        task: str,
        episode: int,
        output_dir: Path,
    ) -> None:
        self.backend_factory = backend_factory
        self.task = task
        self.episode = int(episode)
        self.output_dir = Path(output_dir)
        self.backend: Any = None
        self.session_id = f"test_{task}_{episode}"
        self.lock = threading.Lock()
        super().__init__(socket_path, max_line_bytes=4 * 1024 * 1024)

    def on_close(self) -> None:
        with self.lock:
            if self.backend is not None:
                try:
                    self.backend.close()
                except Exception:
                    pass
                self.backend = None

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op")
        with self.lock:
            if op == "reset":
                if self.backend is not None:
                    raise RuntimeError("Single test episode socket allows only one reset")
                action_space = str(req.get("action_space", "waypoint"))
                self.backend = self.backend_factory("plus_test", self.task, self.episode, 0, self.output_dir, action_space)
                return {
                    "ok": True,
                    "op": "reset",
                    "session_id": self.session_id,
                    "domain": "plus_test",
                    "task": self.task,
                    "episode": self.episode,
                    "instruction": self.backend.instruction,
                    "limit": self.backend.limit,
                    "frequency_hz": self.backend.frequency_hz,
                    "control_step": self.backend.steps,
                    "terminated": self.backend.terminated,
                    "truncated": self.backend.truncated,
                    "success": self.backend.success,
                    "status": self.backend.status_str,
                    "failure_reason": self.backend.failure_reason,
                    "error_message": self.backend.error_message,
                    "robot_calibration": self.backend.robot_calibration,
                    "frames": self.backend.reset_frames(),
                }
            if op == "observe":
                frames = self.backend.observe()
                return {
                    "ok": True,
                    "op": "observe",
                    "session_id": self.session_id,
                    "control_step": self.backend.steps,
                    "terminated": self.backend.terminated,
                    "truncated": self.backend.truncated,
                    "success": self.backend.success,
                    "status": self.backend.status_str,
                    "error_message": self.backend.error_message,
                    "frames": frames,
                }
            if op == "step":
                try:
                    frames = self.backend.step(list(req["action"]))
                except StepRejectedError as exc:
                    return {
                        "ok": False,
                        "op": "step",
                        "session_id": self.session_id,
                        "rejected": True,
                        "error": str(exc),
                        "rejection": exc.rejection,
                    }
                return {
                    "ok": True,
                    "op": "step",
                    "session_id": self.session_id,
                    "control_step": self.backend.steps,
                    "limit": self.backend.limit,
                    "terminated": self.backend.terminated,
                    "truncated": self.backend.truncated,
                    "success": self.backend.success,
                    "status": self.backend.status_str,
                    "error_message": self.backend.error_message,
                    "frames": frames,
                }
            if op == "close":
                outcome = self.backend.close(error=req.get("error")) if self.backend is not None else {}
                self.backend = None
                return {"ok": True, "op": "close", "session_id": self.session_id, "outcome": outcome}
            return {"ok": False, "error": f"Unknown op: {op!r}"}


def make_sandboxed_test_runner(
    *,
    study_root: Path,
    runtime_root: Path,
    python_base: Path | None = None,
    bwrap_bin: str,
    sim_python: Path,
    harness_src: Path,
    benchmark_src: Path,
    conditioning_video_frames: int = 512,
    save_video: bool = True,
    episode_timeout_s: float = 900.0,
    use_bwrap: bool = True,
    tmp_base_dir: Path | None = None,
) -> EpisodeRunnerFn:
    """Create a Check-3 isolated episode runner executing each frozen test episode inside bwrap."""
    study_root = Path(study_root).resolve()
    runtime_root = Path(runtime_root).resolve()
    python_base = Path(python_base).resolve() if python_base is not None else None
    if tmp_base_dir is None:
        shm = Path("/dev/shm")
        tmp_base_dir = shm if shm.is_dir() and os.access(shm, os.W_OK) else Path("/tmp")
    resolved_tmp_base = Path(tmp_base_dir).resolve()

    def _run_test_ep(task: str, ep: int, gpu_id: int, frozen_fw: Path, frozen_pol: Path, ep_dir: Path) -> dict[str, Any]:
        policy_rel = Path(task) / "policy.py"
        if not (frozen_pol / policy_rel).is_file():
            return {"success": False, "terminal": "missing_policy", "control_steps": 0, "error": f"No frozen policy for {task}"}

        with TemporaryDirectory(prefix=f"pe_{ep:02d}_", dir=str(resolved_tmp_base)) as tmp_s:
            tmp_root = Path(tmp_s)
            sock_dir = tmp_root / "socks"
            ipc_dir = tmp_root / "ipc"
            work_dir = tmp_root / "work"
            sock_dir.mkdir()
            ipc_dir.mkdir()
            work_dir.mkdir()

            single_pool = GpuSlotPool(tmp_root / "gslot", [gpu_id], slots_per_gpu=1)
            bf = make_subprocess_backend_factory(
                sim_python=Path(sim_python),
                harness_src=Path(harness_src),
                benchmark_src=Path(benchmark_src),
                original_overlay_root=study_root / "materials" / "original_overlay",
                ipc_frames_dir=ipc_dir,
                gpu_pool=single_pool,
                conditioning_video_frames=int(conditioning_video_frames),
                save_video=bool(save_video),
            )
            srv = SingleTestEpisodeServer(sock_dir / "sim.sock", backend_factory=bf, task=task, episode=ep, output_dir=ep_dir)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                extra_binds: list[tuple[Path, str]] = [
                    (frozen_fw, "/sandbox/frozen_framework"),
                    (frozen_pol, "/sandbox/frozen_policies"),
                ]
                fw_pp = (
                    "/sandbox/frozen_framework/src:/sandbox/frozen_framework"
                    if (frozen_fw / "src").is_dir()
                    else "/sandbox/frozen_framework"
                )
                env_extra = {
                    "PYTHONPATH": f"{fw_pp}:/sandbox/frozen_policies",
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                    "OPENCV_FOR_THREADS_NUM": "1",
                    "OPENCV_NUM_THREADS": "1",
                    "TORCH_NUM_THREADS": "1",
                }

                cfg = SandboxConfig(
                    work_dir=work_dir,
                    python_env=runtime_root / "sandbox_venv",
                    python_base=python_base,
                    docs_dir=study_root / "materials" / "docs",
                    fixtures_dir=study_root / "materials" / "fixtures",
                    sockets_dir=sock_dir,
                    ipc_frames_dir=ipc_dir,
                    extra_ro_binds=tuple(extra_binds),
                    bwrap_bin=bwrap_bin,
                    env_vars=env_extra,
                )
                res = exec_in_sandbox(
                    cfg,
                    [
                        "/opt/poliact-env/bin/python",
                        "-m",
                        "poliact_harness.policy_driver",
                        "--policy",
                        f"/sandbox/frozen_policies/{task}/policy.py",
                        "--task",
                        task,
                        "--domain",
                        "plus_test",
                        "--episodes",
                        str(ep),
                    ],
                    timeout_s=float(episode_timeout_s),
                    use_bwrap=bool(use_bwrap),
                )
                (ep_dir / "driver.stdout.log").write_text(res.stdout, encoding="utf-8")
                if res.stderr:
                    (ep_dir / "driver.stderr.log").write_text(res.stderr, encoding="utf-8")
            finally:
                srv.shutdown()
                srv.server_close()

        # Authoritative outcome comes strictly from host sim_worker's outcome.json
        outcome_file = ep_dir / "outcome.json"
        if outcome_file.is_file():
            out = json.loads(outcome_file.read_text(encoding="utf-8"))
            return {
                "success": bool(out.get("success", False)),
                "terminal": str(out.get("status", "unknown")),
                "control_steps": int(out.get("control_steps", 0)),
                "error": out.get("error"),
            }
        return {"success": False, "terminal": "no_outcome", "control_steps": 0, "error": f"driver rc={res.exit_code}"}

    return _run_test_ep


class FrozenEvaluator:
    """Runs held-out test evaluation strictly against a verified frozen_evaluation.json."""

    def __init__(
        self,
        study_root: Path,
        *,
        output_dir: Path,
        episode_runner: EpisodeRunnerFn,
        gpu_ids: Sequence[int] = (0,),
        workers: int = 1,
    ) -> None:
        self.study_root = Path(study_root).resolve()
        self.eval_dir = self.study_root / "evaluation"
        self.eval_db = self.eval_dir / "evaluation_attempts.sqlite3"
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.episode_runner = episode_runner
        self.gpu_ids = [int(g) for g in gpu_ids] or [0]
        self.workers = max(1, int(workers))
        self.slot_pool = GpuSlotPool(
            self.output_dir / ".gpu_slots",
            self.gpu_ids,
            slots_per_gpu=max(1, (self.workers + len(self.gpu_ids) - 1) // len(self.gpu_ids)),
        )

    def _connect(self, *, read_only: bool = False) -> sqlite3.Connection:
        if read_only:
            conn = sqlite3.connect(f"file:{self.eval_db}?mode=ro", uri=True, timeout=60.0)
        else:
            conn = sqlite3.connect(str(self.eval_db), timeout=60.0, isolation_level=None)
            conn.execute("PRAGMA synchronous=FULL")
        conn.row_factory = sqlite3.Row
        return conn

    def _reserve_or_resume(self, task: str, episode: int, code_sha256: str, *, resume: bool) -> dict[str, Any] | None:
        """Reserve (task, episode) atomically; return cached result if already finished under same hash."""
        conn = self._connect(read_only=False)
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT code_sha256, ended_at, success, terminal, control_steps, error "
                "FROM eval_episodes WHERE task = ? AND episode = ?",
                (task, episode),
            ).fetchone()
            if row is not None:
                if row["code_sha256"] != code_sha256:
                    conn.execute("ROLLBACK")
                    raise FreezeIntegrityError(
                        f"Code hash mismatch on existing test record for {task} ep_{episode:02d}: "
                        f"{row['code_sha256']} != {code_sha256}"
                    )
                if resume and row["ended_at"] is not None:
                    conn.execute("COMMIT")
                    return {
                        "task": task,
                        "episode": episode,
                        "resumed": True,
                        "code_sha256": row["code_sha256"],
                        "success": bool(row["success"]),
                        "terminal": row["terminal"],
                        "control_steps": int(row["control_steps"] or 0),
                        "error": row["error"],
                    }
                conn.execute("ROLLBACK")
                raise FreezeIntegrityError(
                    f"Duplicate evaluation attempt blocked for {task} ep_{episode:02d} (UNIQUE constraint)"
                )
            conn.execute(
                "INSERT INTO eval_episodes (task, episode, code_sha256, started_at) VALUES (?, ?, ?, ?)",
                (task, episode, code_sha256, _utc_now()),
            )
            conn.execute("COMMIT")
            return None
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def _finish_record(self, task: str, episode: int, result: dict[str, Any]) -> None:
        conn = self._connect(read_only=False)
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE eval_episodes SET ended_at = ?, success = ?, terminal = ?, control_steps = ?, error = ? "
                "WHERE task = ? AND episode = ?",
                (
                    _utc_now(),
                    1 if result.get("success") else 0,
                    str(result.get("terminal") or ""),
                    int(result.get("control_steps") or 0),
                    result.get("error"),
                    task,
                    episode,
                ),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()

    def run(
        self,
        *,
        tasks: Sequence[str] | None = None,
        episodes: Sequence[int] | None = None,
        resume: bool = False,
        schedule_order: str = "interleaved_hard_first",
    ) -> dict[str, Any]:
        start_verify = verify_frozen_study(self.study_root)
        start_sha = start_verify["code_sha256"]
        target_tasks = list(tasks) if tasks is not None else list(start_verify["tasks"])
        ep_count = int(start_verify["episodes_per_task"])
        target_eps = list(episodes) if episodes is not None else list(range(ep_count))

        for t in target_tasks:
            if t not in start_verify["tasks"]:
                raise ValueError(f"Task {t!r} is not authorized in frozen_evaluation.json")
        for e in target_eps:
            if not 0 <= int(e) < ep_count:
                raise ValueError(f"Episode index {e} out of authorized range [0, {ep_count - 1}]")

        work_items = order_eval_work_items(target_tasks, target_eps, strategy=schedule_order)
        results_by_task: dict[str, list[dict[str, Any]]] = {t: [] for t in target_tasks}

        def _exec_one(task: str, ep: int) -> dict[str, Any]:
            cached = self._reserve_or_resume(task, ep, start_sha, resume=resume)
            if cached is not None:
                return cached
            ep_dir = self.output_dir / task / f"ep_{ep:02d}"
            ep_dir.mkdir(parents=True, exist_ok=True)
            gpu_id, lock_handle = self.slot_pool.acquire()
            try:
                # Re-verify immutable hashes immediately before episode launch
                pre = verify_frozen_study(self.study_root)
                if pre["code_sha256"] != start_sha:
                    raise FreezeIntegrityError("Frozen code hash mutated before episode launch")
                raw = self.episode_runner(
                    task,
                    ep,
                    gpu_id,
                    self.eval_dir / "frozen_framework",
                    self.eval_dir / "frozen_policies",
                    ep_dir,
                )
                rec = {
                    "task": task,
                    "episode": ep,
                    "gpu_id": gpu_id,
                    "code_sha256": start_sha,
                    "framework_sha256": start_verify["framework_sha256"],
                    "policies_sha256": start_verify["policies_sha256"],
                    "success": bool(raw.get("success", False)),
                    "terminal": str(raw.get("terminal") or ("success" if raw.get("success") else "failed")),
                    "control_steps": int(raw.get("control_steps", 0)),
                    "error": raw.get("error"),
                }
            except Exception as exc:
                rec = {
                    "task": task,
                    "episode": ep,
                    "gpu_id": gpu_id,
                    "code_sha256": start_sha,
                    "framework_sha256": start_verify["framework_sha256"],
                    "policies_sha256": start_verify["policies_sha256"],
                    "success": False,
                    "terminal": "error",
                    "control_steps": 0,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            finally:
                self.slot_pool.release(lock_handle)

            (ep_dir / "result.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            self._finish_record(task, ep, rec)
            return rec

        if self.workers == 1:
            for t, e in work_items:
                results_by_task[t].append(_exec_one(t, e))
        else:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futs = {pool.submit(_exec_one, t, e): (t, e) for t, e in work_items}
                for fut in as_completed(futs):
                    t, _ = futs[fut]
                    results_by_task[t].append(fut.result())

        # Post-run cryptographic verification (Check 3 end-of-run proof)
        end_verify = verify_frozen_study(self.study_root)
        end_sha = end_verify["code_sha256"]
        code_unchanged = start_sha == end_sha and end_verify["development_starts_after_freeze"] == 0

        task_summaries: dict[str, dict[str, Any]] = {}
        total_ok = 0
        total_n = 0
        for t in target_tasks:
            rows = sorted(results_by_task[t], key=lambda r: int(r["episode"]))
            ok_n = sum(1 for r in rows if r["success"])
            n = len(rows)
            total_ok += ok_n
            total_n += n
            ts = {
                "task": t,
                "episodes": n,
                "successes": ok_n,
                "success_rate": round(ok_n / n, 6) if n else 0.0,
                "start_code_sha256": start_sha,
                "end_code_sha256": end_sha,
                "code_unchanged": code_unchanged,
            }
            task_summaries[t] = ts
            t_dir = self.output_dir / t
            t_dir.mkdir(parents=True, exist_ok=True)
            (t_dir / "task_summary.json").write_text(json.dumps(ts, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        summary = {
            "completed_at": _utc_now(),
            "start_code_sha256": start_sha,
            "end_code_sha256": end_sha,
            "code_unchanged": code_unchanged,
            "framework_sha256": start_verify["framework_sha256"],
            "policies_sha256": start_verify["policies_sha256"],
            "development_starts_after_freeze": end_verify["development_starts_after_freeze"],
            "total_episodes": total_n,
            "total_successes": total_ok,
            "macro_success_rate": round(total_ok / total_n, 6) if total_n else 0.0,
            "tasks": task_summaries,
        }
        (self.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return summary
