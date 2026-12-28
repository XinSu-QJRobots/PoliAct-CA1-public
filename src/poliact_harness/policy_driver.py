"""Unified sandbox-side policy driver for original, plus_train, and frozen plus_test episodes.

Policies live in `policies/<Task>/policy.py` and expose:
    ACTION_SPACE = "joint_servo" | "waypoint" | "ee_pose" | "joint_angle" | "osc_delta"
    def run_episode(sim: EpisodeClient, reset_packet: dict) -> dict
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import importlib.util
import inspect
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
import traceback
from typing import Any, Sequence

import numpy as np

from .broker import BrokerSimClient
from ._ipc import inherit_endpoint, local_endpoint
from .robomemarena.tasks import ACTION_SPACES, TRAIN_DOMAIN, assert_train_seed

_DEFAULT_BROKER_CLIENT = BrokerSimClient
_SINGLE_THREAD_ENV: dict[str, str] = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "OPENCV_NUM_THREADS": "1",
    "TORCH_NUM_THREADS": "1",
}


def _configure_worker_threads(endpoint=None) -> None:
    """Cap native BLAS/OpenMP/OpenCV thread pools to 1 thread per spawned worker process."""
    if endpoint is not None:
        inherit_endpoint(endpoint)
    for key, val in _SINGLE_THREAD_ENV.items():
        os.environ[key] = val
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass


class EpisodeClient:
    """Ergonomic sandbox-side episode handle backed by BrokerSimClient over sim.sock."""

    def __init__(self, broker_client: BrokerSimClient, session_id: str, reset_packet: dict[str, Any]) -> None:
        self._client = broker_client
        self.session_id = session_id
        self.task = str(reset_packet.get("task", ""))
        self.domain = str(reset_packet.get("domain", ""))
        self.episode = int(reset_packet.get("episode", 0))
        self.instruction = str(reset_packet.get("instruction", ""))
        self.limit = int(reset_packet.get("limit", 1000))
        self.frequency_hz = int(reset_packet.get("frequency_hz", 20))
        self.robot_calibration = dict(reset_packet.get("robot_calibration") or {})
        self.terminated = bool(reset_packet.get("terminated", False))
        self.truncated = bool(reset_packet.get("truncated", False))
        self.success = bool(reset_packet.get("success", False))
        self.control_step = int(reset_packet.get("control_step", 0))
        self.status = str(reset_packet.get("status", ""))
        self.failure_reason = str(reset_packet.get("failure_reason", ""))
        self.error_message = str(reset_packet.get("error_message", ""))
        self.published_rollout_relpath: str | None = reset_packet.get("published_rollout_relpath")
        self._closed = False
        self.outcome: dict[str, Any] = {}

    def load_frame(self, frame_desc: dict[str, Any]) -> dict[str, np.ndarray]:
        return self._client.load_frame_arrays(frame_desc)

    def observe(self) -> dict[str, Any]:
        resp = self._client.observe(self.session_id)
        self._update(resp)
        return resp

    def step(self, action: Sequence[float]) -> dict[str, Any]:
        resp = self._client.step(self.session_id, [float(x) for x in action])
        self._update(resp)
        return resp

    def close(self, *, error: str | None = None) -> dict[str, Any]:
        if self._closed:
            return {"ok": True, "already_closed": True}
        self._closed = True
        resp = self._client.close(self.session_id, error=error)
        self.outcome = resp.get("outcome") or {}
        if self.domain == TRAIN_DOMAIN:
            self._update(self.outcome)
            self.failure_reason = self.outcome.get("failure_reason") or ""
        if resp.get("published_rollout_relpath"):
            self.published_rollout_relpath = str(resp["published_rollout_relpath"])
        return resp

    def _update(self, resp: dict[str, Any]) -> None:
        self.control_step = int(resp.get("control_step", self.control_step))
        self.terminated = bool(resp.get("terminated", self.terminated))
        self.truncated = bool(resp.get("truncated", self.truncated))
        self.success = bool(resp.get("success", self.success))
        self.status = str(resp.get("status", self.status))
        self.failure_reason = str(resp.get("failure_reason", self.failure_reason))
        self.error_message = str(resp.get("error_message", ""))
        if resp.get("published_rollout_relpath"):
            self.published_rollout_relpath = str(resp["published_rollout_relpath"])


def unload_policy_modules(policy_path: Path) -> None:
    """Drop policy-local imports when a process is reused for a new episode."""
    root = Path(policy_path).resolve()
    if not root.is_dir():
        root = root.parent
    package = f"poliact_policy_pkg_{root.name}"
    for name, module in tuple(sys.modules.items()):
        filename = getattr(module, "__file__", None)
        if (name == package or name.startswith(package + ".")
                or (isinstance(filename, str) and Path(filename).is_relative_to(root))):
            sys.modules.pop(name, None)
    if str(root) in sys.path:
        sys.path.remove(str(root))


def load_policy_module(policy_path: Path):
    """Load a policy directory (`policies/<Task>/`) or entrypoint (`policies/<Task>/policy.py`).

    Supports both direct sibling imports (`import helper`) and package-relative
    imports (`from .helper import ...`) inside the delivered task folder.
    """
    p = Path(policy_path).resolve()
    if p.is_dir():
        p = p / "policy.py"
    if not p.is_file():
        raise FileNotFoundError(f"Policy module not found: {p}")
    parent_dir = str(p.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    import types

    pkg_name = f"poliact_policy_pkg_{p.parent.name}"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [parent_dir]
        pkg.__package__ = pkg_name
        sys.modules[pkg_name] = pkg

    mod_name = f"{pkg_name}.{p.stem}"
    spec = importlib.util.spec_from_file_location(mod_name, str(p), submodule_search_locations=None)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load policy module: {p}")
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = pkg_name
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "run_episode"):
        raise AttributeError(f"Policy {p} must define run_episode(sim, reset_packet)")
    return mod


def _invoke_run_episode(fn: Any, sim: EpisodeClient, reset_resp: dict[str, Any]) -> Any:
    params = [
        p
        for p in inspect.signature(fn).parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(params) >= 3:
        return fn(sim, reset_resp, None)
    return fn(sim, reset_resp)


def parse_episodes_spec(spec: str) -> list[int]:
    """Parse episode specifications such as '0,1,2' or '0-99' or '0-3,8,10-12'."""
    out: list[int] = []
    for part in str(spec).split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if hi < lo:
                raise ValueError(f"Invalid episode range: {token!r}")
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(token))
    return out


def run_single_episode(
    *,
    policy_path: Path,
    task: str,
    domain: str,
    episode: int | None = None,
    seed: int | None = None,
    sim_sock: str | None = None,
    ipc_frames_root: str | None = None,
    record_mode: str = "full",
    policy_revision: str | None = None,
) -> dict[str, Any]:
    arena = domain == TRAIN_DOMAIN
    if arena:
        if seed is not None:
            assert_train_seed(seed)
        unload_policy_modules(policy_path)
    mod = load_policy_module(policy_path)
    action_space = str(getattr(mod, "ACTION_SPACE", "ee_pose" if arena else "waypoint"))
    if arena and action_space not in ACTION_SPACES:
        raise ValueError(f"Unsupported RoboMemArena action space: {action_space}")
    broker_client = BrokerSimClient(sim_sock, ipc_frames_root=ipc_frames_root)

    reset_kwargs: dict[str, Any] = {
        "task": task,
        "domain": domain,
        "episode": episode,
        "seed": seed,
        "action_space": action_space,
    }
    if policy_revision is not None:
        reset_kwargs["policy_revision"] = policy_revision
    if domain == "original" and record_mode != "full":
        reset_kwargs["record_mode"] = record_mode
    reset_resp = broker_client.reset(**reset_kwargs)
    ep_client = EpisodeClient(broker_client, reset_resp["session_id"], reset_resp)
    err_str = None
    extra: dict[str, Any] = {}
    try:
        ret = _invoke_run_episode(mod.run_episode, ep_client, reset_resp)
        if isinstance(ret, dict):
            extra = ret
    except BaseException as exc:
        err_str = f"{type(exc).__name__}: {exc}"
        extra["traceback"] = traceback.format_exc()[-1500:]
    finally:
        if not ep_client._closed:
            close_resp = ep_client.close(error=err_str)
            out = close_resp.get("outcome") if isinstance(close_resp, dict) else None
            if isinstance(out, dict) and out.get("failure_reason") and not ep_client.failure_reason:
                ep_client.failure_reason = str(out["failure_reason"])
        elif hasattr(broker_client, "close_ipc"):
            broker_client.close_ipc()
        if arena:
            unload_policy_modules(policy_path)

    return {
        "task": task,
        "domain": domain,
        "episode": ep_client.episode,
        "attempt_id": reset_resp.get("attempt_id"),
        "seed": reset_resp.get("seed"),
        "success": bool(ep_client.outcome.get("success", ep_client.success)),
        "outcome": ep_client.outcome,
        "terminated": bool(ep_client.terminated),
        "truncated": bool(ep_client.truncated),
        "control_steps": int(ep_client.control_step),
        "limit": int(ep_client.limit),
        "status": ep_client.status,
        "failure_reason": ep_client.failure_reason,
        "error_message": ep_client.error_message,
        "rollout_relpath": ep_client.published_rollout_relpath,
        "error": err_str,
        "extra": extra,
    }


def run_policy_episodes(
    *,
    policy_path: Path,
    task: str,
    domain: str,
    episodes: Sequence[int | None],
    seed: int | None = None,
    workers: int = 1,
    sim_sock: str | None = None,
    ipc_frames_root: str | None = None,
    record_mode: str = "full",
    policy_revision: str | None = None,
) -> list[dict[str, Any]]:
    if domain == TRAIN_DOMAIN and seed is not None:
        assert_train_seed(seed)
    eps = list(episodes)
    if not eps:
        return []
    n_workers = max(1, min(int(workers), len(eps)))
    results: list[dict[str, Any]] = []
    if n_workers == 1:
        for ep in eps:
            results.append(
                run_single_episode(
                    policy_path=policy_path,
                    task=task,
                    domain=domain,
                    episode=ep,
                    seed=seed if ep is None else None,
                    sim_sock=sim_sock,
                    ipc_frames_root=ipc_frames_root,
                    record_mode=record_mode,
                    policy_revision=policy_revision,
                )
            )
    else:
        # Use isolated OS processes so multi-episode policy rollouts scale across CPU cores without Python GIL contention.
        use_mp = BrokerSimClient is _DEFAULT_BROKER_CLIENT
        prev_env: dict[str, str | None] = {}
        if use_mp:
            for key, val in _SINGLE_THREAD_ENV.items():
                prev_env[key] = os.environ.get(key)
                os.environ[key] = val
        try:
            pool_ctx = (
                ProcessPoolExecutor(
                    max_workers=n_workers,
                    mp_context=get_context("spawn"),
                    initializer=_configure_worker_threads,
                    initargs=(local_endpoint(sim_sock or os.environ.get("POLIACT_SIM_SOCK")),),
                )
                if use_mp
                else ThreadPoolExecutor(max_workers=n_workers)
            )
            with pool_ctx as pool:
                futs = [
                    pool.submit(
                        run_single_episode,
                        policy_path=policy_path,
                        task=task,
                        domain=domain,
                        episode=ep,
                        seed=None,
                        sim_sock=sim_sock,
                        ipc_frames_root=ipc_frames_root,
                        record_mode=record_mode,
                        policy_revision=policy_revision,
                    )
                    for ep in eps
                ]
                for fut in as_completed(futs):
                    results.append(fut.result())
        finally:
            for key, old in prev_env.items():
                if old is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old
        results.sort(key=lambda r: int(r["episode"]))
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a policy against sim.sock (single or parallel episodes).")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--task", default=os.environ.get("POLIACT_RUN_TASK"))
    parser.add_argument("--domain", default=os.environ.get("POLIACT_RUN_DOMAIN", "plus_train"))
    parser.add_argument("--episodes", default=os.environ.get("POLIACT_RUN_EPISODES"))
    parser.add_argument("--seed", type=int, default=int(os.environ["POLIACT_RUN_SEED"]) if os.environ.get("POLIACT_RUN_SEED") else None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sim-sock", default=None)
    parser.add_argument("--ipc-frames-root", default=None)
    parser.add_argument("--record-mode", choices=["full", "failures_only"], default="full")
    args = parser.parse_args(argv)

    if not args.task:
        raise SystemExit("--task or POLIACT_RUN_TASK is required")

    policy_path = Path(args.policy)
    if args.episodes:
        eps: list[int | None] = list(parse_episodes_spec(str(args.episodes)))
    elif args.seed is not None:
        eps = [None]
    else:
        eps = [0]

    results = run_policy_episodes(
        policy_path=policy_path,
        task=args.task,
        domain=args.domain,
        episodes=eps,
        seed=args.seed,
        workers=int(args.workers),
        sim_sock=args.sim_sock,
        ipc_frames_root=args.ipc_frames_root,
        record_mode=str(args.record_mode),
    )

    ok_n = sum(1 for r in results if r["success"])
    summary = {
        "task": args.task,
        "domain": args.domain,
        "total": len(results),
        "successes": ok_n,
        "success_rate": round(ok_n / len(results), 4) if results else 0.0,
        "results": results,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
