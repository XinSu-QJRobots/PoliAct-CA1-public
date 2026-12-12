"""Offline episode replay with frame-major preprocessing shared across candidate specs."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
import os
import sys
import threading
from threading import Lock
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

from ..core import build_tracker, load_spec
from .adapter import PoliActKernelAdapter, build_shared_session_manager
from .session import TrackingSession


def run_episode_spec_group(
    frames: Sequence[Any], specs: Mapping[str, Any], *,
    seeds_by_spec: Mapping[str, Sequence[Any]] | Sequence[Any] | None = None,
    phase_continuity: bool = False, session_prefix: str = "spec",
) -> dict[str, dict[str, Any]]:
    """Feed each frame once. elapsed_s measures candidate setup, kernel feed, query and history."""
    manager = build_shared_session_manager()
    setup_times = {}
    for name, spec in specs.items():
        start = perf_counter()
        tracker = build_tracker(load_spec(spec, name=name), cache=manager.shared_cache,
                                phase_continuity=phase_continuity)
        session = TrackingSession(f"{session_prefix}_{name}", PoliActKernelAdapter(tracker),
                                  phase_continuity=phase_continuity)
        seeds = seeds_by_spec.get(name) if isinstance(seeds_by_spec, Mapping) else seeds_by_spec
        session.start((), seeds=seeds)
        manager.register_session(session)
        setup_times[name] = perf_counter() - start

    for frame in frames:
        manager.ingest(frame)

    results = {}
    for name in specs:
        session = manager.get(f"{session_prefix}_{name}")
        start = perf_counter()
        query = session.query()
        history = {tid: session.history(tid) for tid in session.history_by_track}
        elapsed = setup_times[name] + session.backend.tracker.feed_seconds + (perf_counter() - start)
        results[name] = {"query": query, "history": history, "elapsed_s": elapsed}
    return results


_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENCV_FOR_THREADS_NUM")
_SPAWN_LOCK = Lock()
_FORK_EPISODES: Mapping[Any, Sequence[Any]] | None = None


@contextmanager
def _worker_environment():
    # Spawn inherits the limits before importing NumPy/SciPy, even if the caller already loaded BLAS.
    with _SPAWN_LOCK:
        previous = {key: os.environ.get(key) for key in _THREAD_VARS}
        try:
            os.environ.update(dict.fromkeys(_THREAD_VARS, "1"))
            yield
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _can_use_fork() -> bool:
    return (
        sys.platform.startswith("linux")
        and threading.active_count() == 1
        and all(os.environ.get(key) == "1" for key in _THREAD_VARS)
    )


def _run_fork_job(episode: Any, group: Mapping[str, Any], kwargs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    frames = _FORK_EPISODES[episode]  # type: ignore[index]
    return run_episode_spec_group(frames, group, **kwargs)


def _default_offline_workers(capacity: int) -> int:
    raw = os.environ.get("POLIACT_OFFLINE_WORKERS", "").strip()
    if raw.isdigit() and int(raw) >= 1:
        return min(capacity, int(raw))
    return min(capacity, 24)


def _shard_specs(specs: Mapping[str, Any], shard_count: int) -> list[dict[str, Any]]:
    items = list(specs.items())
    k = max(1, min(int(shard_count), len(items)))
    return [dict(items[i::k]) for i in range(k)]


def sweep_specs_offline(
    episodes: Mapping[Any, Sequence[Any]], specs: Mapping[str, Any], *,
    seeds_fn: Callable[[Any, Sequence[Any], str, Any], Sequence[Any]] | None = None,
    phase_continuity: bool = False, workers: int | None = None, group_by_episode: bool = True,
) -> dict[tuple[Any, str], dict[str, Any]]:
    """Replay one group per episode (sharding specs across spare cores when available). Seed callbacks run locally."""
    if workers is not None and workers < 1:
        raise ValueError("workers must be positive")
    if not episodes or not specs:
        return {}
    capacity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    target_workers = workers or _default_offline_workers(capacity)
    if group_by_episode:
        shards_per_ep = max(1, target_workers // len(episodes)) if len(specs) > 1 else 1
        groups = _shard_specs(specs, shards_per_ep) if shards_per_ep > 1 else [dict(specs)]
    else:
        groups = [{name: spec} for name, spec in specs.items()]
    jobs = []
    for episode, frames in episodes.items():
        for group in groups:
            seeds = {name: seeds_fn(episode, frames, name, spec) for name, spec in group.items()} if seeds_fn else None
            jobs.append((episode, frames, group, dict(seeds_by_spec=seeds, phase_continuity=phase_continuity)))

    count = min(target_workers, len(jobs))
    results = {}
    if count == 1:
        for episode, frames, group, kwargs in jobs:
            for name, result in run_episode_spec_group(frames, group, **kwargs).items():
                results[episode, name] = result
    elif _can_use_fork():
        global _FORK_EPISODES
        with _SPAWN_LOCK:
            _FORK_EPISODES = episodes
            try:
                with ProcessPoolExecutor(max_workers=count, mp_context=get_context("fork")) as pool:
                    pending = [(episode, pool.submit(_run_fork_job, episode, group, kwargs))
                               for episode, _frames, group, kwargs in jobs]
                    for episode, future in pending:
                        for name, result in future.result().items():
                            results[episode, name] = result
            finally:
                _FORK_EPISODES = None
    else:
        with ProcessPoolExecutor(max_workers=count, mp_context=get_context("spawn")) as pool:
            with _worker_environment():
                pending = [(episode, pool.submit(run_episode_spec_group, frames, group, **kwargs))
                           for episode, frames, group, kwargs in jobs]
            for episode, future in pending:
                for name, result in future.result().items():
                    results[episode, name] = result
    return results
