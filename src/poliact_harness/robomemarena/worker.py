"""Host-only EGL simulator. All evaluator imports and scoring stay in this process."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import queue
import sys
from tempfile import TemporaryDirectory
import threading
import traceback
from typing import Any
import uuid

import numpy as np

from ..broker import _save_frame_batch
from .calibration import ROBOT_BASE_POS, extract_calibrated_frame, translate_action
from .sanitize import sanitize_raw_obs
from .tasks import ACTION_SPACES, TASK_METADATA, TRAIN_DOMAIN, assert_train_seed


def _load_evaluator(root: Path, config_dir: Path):
    evaluation = root.resolve() / "evaluation_benchmark"
    fork = evaluation / "libero_fork"
    base = fork / "libero"
    # JSON is a YAML subset. Pre-create the file to avoid LIBERO's interactive setup.
    paths = {"benchmark_root": base, "bddl_files": base / "bddl_files", "init_states": base / "init_files",
             "datasets": fork / "datasets", "assets": base / "assets"}
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    (config_dir / "config.yaml").write_text(json.dumps(paths, default=str), encoding="utf-8")
    sys.path[:0] = [str(evaluation / "scripts"), str(fork)]
    import eval_common as ec
    import eval_tasks2_26 as tasks26
    import task2_26_reference_stage as stages

    tasks26._patch_env_resolution()
    return ec, stages


class StageTracker:
    """Mirror the official sequential checks, including optional stages and monitor deadlines."""

    def __init__(self, stages, task_id: int, env: Any):
        self.api = stages
        self.task_id = task_id
        self.specs = stages._task_specs(task_id)
        self.stage_done = {spec.name: False for spec in self.specs}
        self.state = stages._build_initial_state(env)
        self.start = self.state["step_idx"]
        self.index = 0
        self.counting = stages._is_counting_pour_task(task_id)
        self.extra_check = stages._extra_pour_check(task_id)
        self.monitor_start = None
        self.deadline = None
        self.extra = False
        self.pour_one = self.pour_two = self.goal = None
        self.last = -1

    def update(self, env, obs, t: int) -> bool:
        self.api._update_state(obs, self.state)
        self.last = t
        while self.index < len(self.specs):
            spec = self.specs[self.index]
            if not spec.check_fn(env, self.state, self.start):
                break
            self.stage_done[spec.name] = True
            self.index += 1
            self.start = self.state["step_idx"]
            if spec.name.endswith("_Pour_One"):
                self.pour_one = t
            elif spec.name.endswith("_Pour_Two"):
                self.pour_two = t
                self.monitor_start = self.start
                self.deadline = t + 30
            # eval_common can satisfy both T01 checks in a single tick.
            if self.task_id != 1:
                break

        if self.counting:
            if (self.extra_check is not None and self.pour_two is not None and self.pour_two < t
                    and (self.task_id == 22 or t <= self.deadline)
                    and self.extra_check(env, self.state, self.monitor_start)):
                self.extra = True
            return self.extra or (self.complete and self.monitored)
        if self.complete and self.goal is None:
            self.goal = t
        return self.goal is not None and t >= self.goal + 200

    @property
    def complete(self) -> bool:
        return bool(self.api._stage_success_from_stage_done(self.task_id, self.stage_done))

    @property
    def monitored(self) -> bool:
        return self.deadline is not None and self.last >= self.deadline

    def outcome(self) -> dict:
        reason = None
        if self.extra:
            reason = "extra_pour"
        elif not self.complete:
            reason = "incomplete_stage"
        elif self.counting and not self.monitored:
            reason = "monitor_incomplete"
        score = float(self.api._stage_score_pct(self.task_id, self.stage_done))
        return dict(success=reason is None, tsr=100.0 if reason is None else 0.0, csr=score, score=score,
                    stage_done=dict(self.stage_done), extra_pour_detected=self.extra, failure_reason=reason,
                    pour_1_step=self.pour_one, pour_2_step=self.pour_two,
                    extra_monitor_end_step=self.deadline if self.monitored else None)


class _MediaWriter:
    """One ordered, bounded recording stream per episode."""

    def __init__(self, video, h5, prompt: str):
        self.video, self.h5, self.prompt = video, h5, prompt
        self.queue: queue.Queue[tuple[int, dict, dict] | None] = queue.Queue(maxsize=64)
        self.error: BaseException | None = None
        self._closed = False
        self.thread = threading.Thread(target=self._run, name="rollout-media")
        self.thread.start()

    def _check_error(self) -> None:
        if self.error is not None:
            raise self.error

    def submit(self, frame: dict) -> None:
        if self._closed:
            raise RuntimeError("Media writer is closed")
        self._check_error()
        cams = {key: {field: (array.copy() if hasattr(array, "copy") else array)
                      for field, array in cam.items()}
                for key, cam in frame["cameras"].items()}
        states = {key: frame[key].copy() for key in ("eef_state", "gripper_state", "joint_state")}
        states["raw_gripper_qpos"] = frame["extra"]["raw_gripper_qpos"].copy()
        self.queue.put((frame["control_step"], cams, states))
        self._check_error()  # The writer may have failed while put was blocked.

    def _run(self) -> None:
        while (item := self.queue.get()) is not None:
            # Keep draining after failure so neither a full queue nor close can block the producer.
            if self.error is not None:
                continue
            try:
                self._write(*item)
            except BaseException as exc:
                self.error = exc

    def _write(self, step: int, cams: dict, states: dict) -> None:
        if self.video is not None:
            rgb = np.concatenate([cams[key]["rgb"] for key in ("front", "wrist")], axis=1)
            self.video.write(np.ascontiguousarray(rgb[:, :, ::-1]))
        if self.h5 is not None:
            if step == 0:
                setup = self.h5.create_group("episode_0/setup")
                setup["task_goal"] = self.prompt
                setup["control_freq"] = 20
                for key, cam in cams.items():
                    setup[key + "_camera_intrinsic"] = cam["intrinsics"]
            group = self.h5.create_group(f"episode_0/timestep_{step}/obs")
            for key, cam in cams.items():
                group.create_dataset(key + "_rgb", data=cam["rgb"], compression="lzf")
                group[key + "_camera_extrinsic"] = np.linalg.inv(cam["camera_to_world"])[:3]
            for key, value in states.items():
                group[key] = value

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.queue.put(None)
            self.thread.join()
        self._check_error()


class Episode:
    """A fresh environment, tracker, recording and IPC namespace per reset."""

    def __init__(self, ec, stages):
        self.ec, self.stages = ec, stages
        self.resources = ExitStack()

    def reset(self, *, task: str, episode: int, seed: int, action_space: str, domain: str,
              output_dir: str, ipc_frames_dir: str, save_video: bool = True,
              session_id: str | None = None, **_unused) -> dict:
        if domain != TRAIN_DOMAIN:
            raise PermissionError("Worker is training-only")
        self.seed = assert_train_seed(seed)
        if action_space not in ACTION_SPACES:
            raise ValueError("Invalid action space")
        self.task, self.episode, self.space = task, episode, action_space
        self.meta = TASK_METADATA[task]
        self.steps = 0
        self.grip = -1.0
        self.terminated = self.truncated = False
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.ipc = Path(ipc_frames_dir)
        self.sid = session_id or uuid.uuid4().hex
        if Path(self.sid).name != self.sid or self.sid in (".", ".."):
            raise ValueError("Invalid IPC session")
        tid = self.meta["task_id"]
        OffScreenRenderEnv = self.ec._get_env_class()
        bddl_file_name = str(self.ec._resolve_bddl_path(tid))
        for attempt in range(5):
            np.random.seed(self.seed + attempt)
            try:
                self.env = OffScreenRenderEnv(
                    bddl_file_name=bddl_file_name, camera_depths=False, control_freq=20,
                    ignore_done=True, reward_shaping=True, initialization_noise=None,
                )
            except Exception as exc:
                if type(exc).__name__ != "RandomizationError" or attempt == 4:
                    raise
            else:
                break
        self.resources.callback(self.env.close)
        np.random.seed(self.seed)
        self.env.seed(self.seed)
        obs = self.env.reset()
        for _ in range(self.meta["num_steps_wait"]):
            obs, _, _, _ = self.env.step(self.ec.LIBERO_DUMMY_ACTION)
        self.tracker = StageTracker(self.stages, tid, self.env)
        self.actions = self.resources.enter_context((self.output / "actions.jsonl").open("w", encoding="utf-8"))
        self.observations = self.resources.enter_context((self.output / "observations.jsonl").open("w", encoding="utf-8"))
        self.video = self.h5 = None
        if save_video:
            import cv2
            h, w = obs["agentview_image"].shape[:2]
            self.video = cv2.VideoWriter(str(self.output / "rollout.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         20.0, (w * 2, h))
            self.resources.callback(self.video.release)
            if not self.video.isOpened():
                raise RuntimeError("Cannot open MP4 writer")
        try:
            import h5py
        except ImportError:
            pass
        else:
            self.h5 = self.resources.enter_context(h5py.File(self.output / "rollout_rgb.h5", "w"))
        self.writer = None
        if self.video is not None or self.h5 is not None:
            self.writer = _MediaWriter(self.video, self.h5, self.meta["prompt"])
            # LIFO: drain and join before either recording handle is closed.
            self.resources.callback(self.writer.close)
        self._publish(obs)
        return dict(self.observe(), instruction=self.meta["prompt"], frequency_hz=20,
                    robot_calibration={"robot_base_pos": ROBOT_BASE_POS.tolist()})

    def _publish(self, obs: dict) -> None:
        self.obs = sanitize_raw_obs(obs)
        frame = extract_calibrated_frame(self.obs, frame_index=self.steps, control_step=self.steps)
        if self.writer is not None:
            self.writer.submit(frame)
        self.frames = _save_frame_batch(self.ipc, self.sid, self.steps, [frame])
        public = {k: v for k, v in self.frames[0].items() if k not in ("arrays", "bin_relpath")}
        self.observations.write(json.dumps(public) + "\n")
        # The synchronous client has copied the preceding tick. Bound shared memory per slot.
        if self.steps >= 2:
            (self.ipc / self.sid / f"b{self.steps - 2:05d}.bin").unlink(missing_ok=True)

    def _status(self) -> dict:
        final = self.terminated or self.truncated
        result = self.tracker.outcome() if final else {}
        success = result.get("success", False)
        status = "running" if not final else "success" if success else "timeout" if self.truncated else "failed"
        return dict(control_step=self.steps, limit=self.meta["max_steps"], terminated=self.terminated,
                    truncated=self.truncated, success=success, status=status,
                    failure_reason=result.get("failure_reason") or "")

    def observe(self) -> dict:
        return dict(self._status(), frames=self.frames)

    def step(self, action) -> dict:
        if self.terminated or self.truncated:
            raise RuntimeError("Episode already ended")
        osc, self.grip = translate_action(self.space, action, self.obs, self.grip)
        obs, _, done, _ = self.env.step(osc.tolist())
        t = self.meta["num_steps_wait"] + self.steps
        self.actions.write(json.dumps(dict(step=self.steps, action=list(action), osc=osc.tolist())) + "\n")
        self.steps += 1
        self.terminated = bool(self.tracker.update(self.env, obs, t) or done)
        self.truncated = not self.terminated and self.steps >= self.meta["max_steps"]
        self._publish(obs)
        return self.observe()

    def close(self, error=None) -> dict:
        self.resources.close()
        outcome = {**self._status(), **self.tracker.outcome(), "control_steps": self.steps,
                   "seed": self.seed, "task": self.task, "episode": self.episode, "error": error}
        if not self.terminated and not self.truncated:
            outcome["status"] = "success" if outcome["success"] else "incomplete"
        (self.output / "outcome.json").write_text(json.dumps(outcome, indent=2) + "\n", encoding="utf-8")
        return outcome


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-root", required=True, type=Path)
    parser.add_argument("--persistent", action="store_true", required=True)
    args = parser.parse_args()
    # Reserve the protocol FD before importing LIBERO, including native libraries.
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    with os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1) as rpc, TemporaryDirectory() as tmp:
        ec, stages = _load_evaluator(args.benchmark_root, Path(tmp))
        print(json.dumps({"ok": True, "op": "ready"}), file=rpc)
        episode = None
        try:
            for line in sys.stdin:
                try:
                    req = json.loads(line)
                    op = req.pop("op")
                    if op == "shutdown":
                        break
                    if op == "reset" and episode is None:
                        episode = Episode(ec, stages)
                        reply = episode.reset(**req)
                    elif op == "step" and episode:
                        reply = episode.step(req["action"])
                    elif op == "observe" and episode:
                        reply = episode.observe()
                    elif op == "close" and episode:
                        reply = {"outcome": episode.close(req.get("error"))}
                        episode = None
                    else:
                        raise ValueError("Invalid operation or episode state")
                    print(json.dumps(dict(reply, ok=True, op=op)), file=rpc)
                except Exception as exc:
                    traceback.print_exc(file=sys.stderr)
                    if episode:
                        try:
                            episode.resources.close()
                        except Exception as close_error:
                            if close_error is not exc:
                                traceback.print_exc(file=sys.stderr)
                        episode = None
                    print(json.dumps({"ok": False, "error": type(exc).__name__}), file=rpc)
        finally:
            if episode:
                episode.resources.close()


if __name__ == "__main__":
    main()
