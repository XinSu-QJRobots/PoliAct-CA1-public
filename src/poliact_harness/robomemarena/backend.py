"""RoboMemArena launcher for the shared per-GPU persistent process pool."""
from __future__ import annotations

import os
from pathlib import Path

from ..sim_backend import BackendFactory, GpuSlotPool, _SINGLE_THREAD_ENV, make_subprocess_backend_factory
from .tasks import ACTION_SPACES, TASK_METADATA, TRAIN_DOMAIN, assert_train_seed


def make_robomemarena_backend_factory(
    *, sim_python: Path, benchmark_root: Path, ipc_frames_dir: Path, gpu_pool: GpuSlotPool,
    harness_src: Path | None = None, save_video: bool = True, max_episodes_per_worker: int = 50,
    max_concurrent_spawns: int = 8,
) -> BackendFactory:
    root = Path(benchmark_root).resolve()
    src = Path(harness_src or Path(__file__).parents[2]).resolve()

    def launch(python: str, gpu_id: int) -> tuple[list[str], dict[str, str]]:
        env = {key: os.environ[key] for key in (
            "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "LD_LIBRARY_PATH", "XDG_RUNTIME_DIR",
            "__EGL_VENDOR_LIBRARY_FILENAMES", "NVIDIA_DRIVER_CAPABILITIES",
        ) if key in os.environ}
        env.update(_SINGLE_THREAD_ENV, PYTHONPATH=str(src), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   CUDA_VISIBLE_DEVICES=str(gpu_id), MUJOCO_EGL_DEVICE_ID=str(gpu_id),
                   MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")
        return [python, "-m", "poliact_harness.robomemarena.worker",
                "--benchmark-root", str(root), "--persistent"], env

    pool = make_subprocess_backend_factory(
        sim_python=sim_python, harness_src=src, benchmark_src=root, original_overlay_root=root,
        ipc_frames_dir=ipc_frames_dir, gpu_pool=gpu_pool, save_video=save_video, reuse_workers=True,
        max_episodes_per_worker=max_episodes_per_worker, max_concurrent_spawns=max_concurrent_spawns,
        launcher=launch,
    )

    def factory(domain, task, episode, seed, output_dir, action_space):
        if domain != TRAIN_DOMAIN or task not in TASK_METADATA or action_space not in ACTION_SPACES:
            raise ValueError("Invalid RoboMemArena training request")
        return pool(domain, task, episode, assert_train_seed(seed), output_dir, action_space)

    factory.close_all = pool.close_all
    return factory
