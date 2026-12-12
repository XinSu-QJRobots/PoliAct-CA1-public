"""Isolated per-episode host simulator worker subprocess (one GPU slot per episode).

Communicates over stdin/stdout JSON lines with SimulatorBroker or FrozenEvaluator,
avoiding cross-episode GPU/SAPIEN context interference while enabling high-concurrency
8xGPU parallel training and evaluation.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def _array(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    return np.asarray(val)


def _latest(val: Any) -> Any:
    return val[-1] if isinstance(val, (tuple, list)) else val


def _scalar(val: Any, default: Any = False) -> Any:
    if val is None:
        return default
    arr = _array(_latest(val))
    return arr.reshape(-1)[-1].item() if arr.size else default


def _cam_to_world(ext: Any) -> np.ndarray:
    m = np.asarray(ext, dtype=float).reshape(3, 4)
    out = np.eye(4)
    out[:3, :3] = m[:, :3].T
    out[:3, 3] = -m[:, :3].T @ m[:, 3]
    return out


def _pose_mat(pose: Any) -> np.ndarray:
    p = _array(pose.p).reshape(-1, 3)[0]
    q = _array(pose.q).reshape(-1, 4)[0]
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    m[:3, 3] = p
    return m


def _extract_public_frames(obs: dict, info: dict, *, first_step: int, reset: bool, indices=None) -> list[dict[str, Any]]:
    n = len(obs["front_rgb_list"])
    out: list[dict[str, Any]] = []
    for i in (range(n) if indices is None else indices):
        frame: dict[str, Any] = {
            k: _array(obs[f"{k}_list"][i]).copy()
            for k in ("joint_state", "eef_state", "gripper_state")
        }
        frame["cameras"] = {}
        for cam in ("front", "wrist"):
            intr = info[f"{cam}_camera_intrinsic"]
            if isinstance(intr, list):
                intr = intr[min(i, len(intr) - 1)]
            frame["cameras"][cam] = {
                "rgb": _array(obs[f"{cam}_rgb_list"][i]).astype(np.uint8),
                "depth_m": np.maximum(_array(obs[f"{cam}_depth_list"][i]).squeeze(), 0).astype(np.float32) / 1000.0,
                "intrinsics": _array(intr).reshape(3, 3),
                "camera_to_world": _cam_to_world(obs[f"{cam}_camera_extrinsic_list"][i]),
            }
        frame["phase"] = "video_demo" if reset and i < n - 1 else "execution"
        frame["frame_index"] = int(i)
        frame["control_step"] = 0 if reset else int(first_step + i + 1)
        out.append(frame)
    return out


def _spill_frames(ipc_session_dir: Path, session_id: str, batch_idx: int, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Spill raw RGB-D batch into one 8-byte-aligned binary blob to avoid per-frame ZIP/CRC overhead."""
    ipc_session_dir.mkdir(parents=True, exist_ok=True)
    bin_name = f"b{batch_idx:05d}.bin"
    bin_path = ipc_session_dir / bin_name
    bin_rel = f"{session_id}/{bin_name}"
    descriptors: list[dict[str, Any]] = []
    offset = 0
    with bin_path.open("wb") as fh:
        for frame in frames:
            array_specs: dict[str, list[Any]] = {}
            cams_meta: dict[str, Any] = {}
            arrays: dict[str, np.ndarray] = {}
            for cam_name, cam in frame["cameras"].items():
                arrays[f"{cam_name}_rgb"] = np.ascontiguousarray(cam["rgb"], dtype=np.uint8)
                arrays[f"{cam_name}_depth_m"] = np.ascontiguousarray(cam["depth_m"], dtype=np.float32)
                cams_meta[cam_name] = {
                    "intrinsics": np.asarray(cam["intrinsics"], dtype=float).tolist(),
                    "camera_to_world": np.asarray(cam["camera_to_world"], dtype=float).tolist(),
                }
            for prop_key in ("joint_state", "eef_state", "gripper_state"):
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
                    "frame_index": int(frame["frame_index"]),
                    "phase": str(frame["phase"]),
                    "control_step": int(frame["control_step"]),
                    "joint_state": np.asarray(frame["joint_state"], dtype=float).tolist(),
                    "eef_state": np.asarray(frame["eef_state"], dtype=float).tolist(),
                    "gripper_state": np.asarray(frame["gripper_state"], dtype=float).tolist(),
                    "cameras": cams_meta,
                }
            )
    bin_path.chmod(0o444)
    return descriptors


_PROTO_OUT = sys.stdout


def _isolate_protocol_stdout() -> None:
    """Redirect library/C++ stdout to stderr while reserving a clean FD for JSON-line RPC."""
    global _PROTO_OUT
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    _PROTO_OUT = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)


def _write_json_line(obj: dict[str, Any]) -> None:
    _PROTO_OUT.write(json.dumps(obj) + "\n")
    _PROTO_OUT.flush()


def _world_to_cam_3x4(camera_to_world: np.ndarray) -> np.ndarray:
    c2w = np.asarray(camera_to_world, dtype=float).reshape(4, 4)
    rot_cw = c2w[:3, :3].T
    trans_cw = -rot_cw @ c2w[:3, 3]
    return np.hstack([rot_cw, trans_cw[:, None]])


class _RolloutRecorder:
    """Manages asynchronous host-side actions, observations, events, video, training-only RGB-D H5, and outcome.json."""

    def __init__(
        self,
        output_dir: Path,
        *,
        task: str,
        domain: str,
        episode: int,
        record_mode: str = "full",
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.task = task
        self.domain = domain
        self.episode = int(episode)
        self.record_mode = str(record_mode) if domain == "original" else "full"
        self._actions_fh = (self.output_dir / "actions.jsonl").open("w", encoding="utf-8")
        self._obs_fh = (self.output_dir / "observations.jsonl").open("w", encoding="utf-8")
        self._events_fh = (self.output_dir / "events.jsonl").open("w", encoding="utf-8")
        self._video: Any = None
        self._h5: Any = None
        self._h5_ep: Any = None
        self._h5_step: int = 0
        self._closed = False
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=32)
        self._thread = threading.Thread(target=self._writer_loop, name=f"recorder-{task}-{episode}", daemon=True)
        self._thread.start()

    def _writer_loop(self) -> None:
        while True:
            op, payload = self._queue.get()
            try:
                if op == "open_video":
                    self._do_open_video(payload)
                elif op == "open_rgbd":
                    self._do_open_rgbd(*payload)
                elif op == "frames":
                    self._do_record_frames(payload)
                elif op == "action":
                    step, action_list, at_ts = payload
                    self._actions_fh.write(json.dumps({"step": step, "action": action_list, "at": at_ts}) + "\n")
                    self._actions_fh.flush()
                elif op == "event":
                    self._events_fh.write(json.dumps(payload) + "\n")
                    self._events_fh.flush()
                elif op == "stop":
                    return
            except Exception:
                pass
            finally:
                self._queue.task_done()

    def _do_open_video(self, fps: int) -> None:
        try:
            import imageio.v2 as imageio

            self._video = imageio.get_writer(
                str(self.output_dir / "rollout.mp4"),
                fps=int(fps),
                codec="libx264",
                pixelformat="yuv420p",
                output_params=["-threads", "1", "-preset", "ultrafast", "-movflags", "+faststart"],
            )
        except Exception:
            self._video = None

    def _do_open_rgbd(self, task_goal: str, control_freq: int, first_frame: dict[str, Any]) -> None:
        try:
            import h5py

            h5 = h5py.File(self.output_dir / "rollout_rgbd.h5", "w")
            ep = h5.create_group("episode_0")
            setup = ep.create_group("setup")
            setup.create_dataset("task_goal", data=str(task_goal).encode("utf-8"))
            setup.create_dataset("control_freq", data=np.float64(control_freq))
            for cam_name, cam in sorted(first_frame["cameras"].items()):
                setup.create_dataset(
                    f"{cam_name}_camera_intrinsic",
                    data=np.asarray(cam["intrinsics"], dtype=np.float64).reshape(3, 3),
                )
            self._h5 = h5
            self._h5_ep = ep
            self._h5_step = 0
        except Exception:
            if self._h5 is not None:
                try:
                    self._h5.close()
                except Exception:
                    pass
            self._h5 = None
            self._h5_ep = None

    def _do_record_frames(self, frames: list[dict[str, Any]]) -> None:
        for f in frames:
            if self._video is not None:
                img = np.concatenate([f["cameras"]["front"]["rgb"], f["cameras"]["wrist"]["rgb"]], axis=1)
                if f["phase"] == "video_demo":
                    img = img.copy()
                    img[:4, :, :] = (255, 40, 40)
                self._video.append_data(img)
            if self._h5_ep is not None:
                step_grp = self._h5_ep.create_group(f"timestep_{self._h5_step}")
                obs_grp = step_grp.create_group("obs")
                info_grp = step_grp.create_group("info")
                for cam_name, cam in sorted(f["cameras"].items()):
                    obs_grp.create_dataset(
                        f"{cam_name}_rgb",
                        data=np.asarray(cam["rgb"], dtype=np.uint8),
                        compression="gzip",
                        compression_opts=1,
                    )
                    obs_grp.create_dataset(
                        f"{cam_name}_depth",
                        data=(np.maximum(np.asarray(cam["depth_m"], dtype=np.float32), 0.0) * 1000.0),
                        compression="gzip",
                        compression_opts=1,
                    )
                    obs_grp.create_dataset(
                        f"{cam_name}_camera_extrinsic",
                        data=_world_to_cam_3x4(cam["camera_to_world"]),
                    )
                obs_grp.create_dataset("eef_state", data=np.asarray(f["eef_state"], dtype=np.float64))
                obs_grp.create_dataset("joint_state", data=np.asarray(f["joint_state"], dtype=np.float64))
                obs_grp.create_dataset("gripper_state", data=np.asarray(f["gripper_state"], dtype=np.float64))
                info_grp.create_dataset("is_video_demo", data=bool(f["phase"] == "video_demo"))
                info_grp.create_dataset("native_control_step", data=int(f["control_step"]))
                self._h5_step += 1
            rec = {
                k: (f[k].tolist() if isinstance(f[k], np.ndarray) else f[k])
                for k in ("joint_state", "eef_state", "gripper_state", "phase", "frame_index", "control_step")
            }
            rec["calibration"] = {
                cam: {ck: f["cameras"][cam][ck].tolist() for ck in ("intrinsics", "camera_to_world")}
                for cam in sorted(f["cameras"])
            }
            self._obs_fh.write(json.dumps(rec) + "\n")
        self._obs_fh.flush()

    def open_video(self, fps: int) -> None:
        if not self._closed:
            self._queue.put(("open_video", int(fps)))

    def open_rgbd(self, *, task_goal: str, control_freq: int, first_frame: dict[str, Any]) -> None:
        """Record public RGB-D observations strictly during development (plus_train/original), never on plus_test."""
        if self.domain not in ("plus_train", "original") or self.record_mode == "failures_only" or self._closed:
            return
        self._queue.put(("open_rgbd", (str(task_goal), int(control_freq), first_frame)))

    def record_frames(self, frames: list[dict[str, Any]]) -> None:
        if not self._closed and frames:
            self._queue.put(("frames", list(frames)))

    def record_action(self, step: int, env_action: np.ndarray) -> None:
        if not self._closed:
            self._queue.put(("action", (int(step), env_action.tolist(), time.time())))

    def record_event(self, payload: dict[str, Any]) -> None:
        if not self._closed:
            self._queue.put(("event", dict(payload)))

    def finalize(self, outcome: dict[str, Any]) -> dict[str, Any]:
        if not self._closed:
            self._closed = True
            self._queue.put(("event", {"event": "close", "success": bool(outcome.get("success")), "error": outcome.get("error")}))
            self._queue.put(("stop", None))
            self._thread.join()
            if self._video is not None:
                try:
                    self._video.close()
                except Exception:
                    pass
                self._video = None
            if self._h5 is not None:
                try:
                    self._h5.flush()
                    self._h5.close()
                except Exception:
                    pass
                self._h5 = None
                self._h5_ep = None
            self._actions_fh.close()
            self._obs_fh.close()
            self._events_fh.close()
            if self.domain == "original" and self.record_mode == "failures_only" and bool(outcome.get("success")):
                for fname in ("rollout.mp4", "rollout_rgbd.h5", "actions.jsonl", "observations.jsonl", "events.jsonl"):
                    try:
                        (self.output_dir / fname).unlink(missing_ok=True)
                    except OSError:
                        pass
        (self.output_dir / "outcome.json").write_text(json.dumps(outcome, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return outcome


class _JointServoAdapter:
    """Translates 7D Cartesian ee_pose or 8D joint targets into Panda joint_angle commands via RobotIK."""

    def __init__(self, env: Any) -> None:
        self._env = env
        self._ik_solver: Any = None

    def translate(
        self,
        action: np.ndarray,
        last_frame: dict[str, Any],
        robot_calibration: dict[str, Any],
    ) -> tuple[np.ndarray | None, dict[str, Any] | None]:
        from poliact.contracts import ActionRejected
        from poliact.control.kinematics import RobotIK, choose_solution

        if len(action) == 8:
            cur_arm = np.asarray(last_frame["joint_state"], dtype=float)[:7]
            return np.r_[choose_solution([action[:7]], cur_arm), float(action[-1])], None
        if len(action) != 7:
            return None, {"ok": False, "error": f"joint_servo expects 7D ee_pose or 8D joint_angle, got {len(action)}"}

        if self._ik_solver is None:
            agent = self._env.unwrapped.agent
            robot = agent.robot
            self._ik_solver = RobotIK(
                agent.urdf_path,
                [link.name for link in robot.get_links()],
                [joint.name for joint in robot.get_active_joints()],
            )
        cur_joints = np.r_[last_frame["joint_state"], last_frame["gripper_state"]][: self._ik_solver.joint_count]
        try:
            cmd = self._ik_solver.command(
                action[:6],
                cur_joints,
                np.asarray(robot_calibration["robot_base_world"], dtype=float),
                np.asarray(robot_calibration["native_tcp_to_hand"], dtype=float),
                float(action[-1]),
            )
            return cmd, None
        except ActionRejected as exc:
            return None, {
                "ok": False,
                "rejected": True,
                "error": f"ACTION_REJECTED: {exc}",
                "rejection": {
                    "state": "not_executed",
                    "stage": "public_inverse_kinematics",
                },
            }


def _resolve_panda_asset_cwd() -> None:
    """Ensure relative Panda URDF mesh paths resolve cleanly when using joint_servo IK."""
    try:
        from mani_skill import PACKAGE_ASSET_DIR

        asset_cwd = Path(PACKAGE_ASSET_DIR) / "robots/panda"
        if asset_cwd.is_dir():
            os.chdir(asset_cwd)
    except Exception:
        pass


class _SimWorkerSession:
    """Owns one isolated benchmark simulator environment and its sanitized public state."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.session_id = str(args.session_id)
        self.ipc_session_dir = Path(args.ipc_frames_dir).resolve() / self.session_id
        self.recorder = _RolloutRecorder(
            Path(args.output_dir),
            task=args.task,
            domain=args.domain,
            episode=int(args.episode),
            record_mode=str(getattr(args, "record_mode", "full")),
        )
        self.env: Any = None
        self._servo: _JointServoAdapter | None = None
        self.steps = 0
        self.limit = 1000
        self.frequency_hz = 20
        self.terminated = False
        self.truncated = False
        self.success = False
        self.status_str = ""
        self.failure_reason = ""
        self.error_message = ""
        self.instruction = ""
        self.robot_calibration: dict[str, Any] = {}
        self.last_frames: list[dict[str, Any]] = []
        self._batch_counter = 0

    def _consume_info(self, info: dict[str, Any]) -> None:
        self.steps = int(_scalar(info.get("execution_total_control_steps"), self.steps))
        self.success = bool(_scalar(info.get("success")))
        self.failure_reason = str(_latest(info.get("failure_reason", "")))
        self.error_message = str(_latest(info.get("error_message", "")))
        self.status_str = str(_latest(info.get("status", "")))

    def _update_robot_calibration(self, frame: dict[str, Any]) -> None:
        """Read robot-only proprioceptive base/hand transforms (never scene actors or task state)."""
        robot = self.env.unwrapped.agent.robot
        base_w = _pose_mat(robot.pose)
        hand = next(link for link in robot.get_links() if link.name == "panda_hand")
        hand_w = _pose_mat(hand.pose)
        tcp = np.eye(4)
        tcp[:3, :3] = Rotation.from_euler("xyz", frame["eef_state"][3:6]).as_matrix()
        tcp[:3, 3] = frame["eef_state"][:3]
        tcp_to_hand = np.linalg.inv(tcp) @ hand_w
        self.robot_calibration = {
            "robot_base_world": base_w.tolist(),
            "panda_hand_world": hand_w.tolist(),
            "native_tcp_to_hand": tcp_to_hand.tolist(),
        }

    def _next_frame_meta(self, frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
        meta = _spill_frames(self.ipc_session_dir, self.session_id, self._batch_counter, frames)
        self._batch_counter += 1
        return meta

    def reset(self) -> dict[str, Any]:
        if self.args.domain in ("plus_train", "plus_test"):
            dataset = "train" if self.args.domain == "plus_train" else "test"
            from robomme_plus import BenchmarkEnvBuilder
        elif self.args.domain == "original":
            dataset = "train"
            from robomme.env_record_wrapper import BenchmarkEnvBuilder
        else:
            raise ValueError(f"Unsupported domain: {self.args.domain!r}")

        _resolve_panda_asset_cwd()
        env_action_space = "joint_angle" if self.args.action_space == "joint_servo" else self.args.action_space
        builder = BenchmarkEnvBuilder(self.args.task, dataset=dataset, action_space=env_action_space)
        if hasattr(builder, "get_episode_metadata"):
            meta = builder.get_episode_metadata(int(self.args.episode))
            self.limit = int(meta.get("max_steps", self.limit))
            self.frequency_hz = int(meta.get("control_freq", self.frequency_hz))

        self.env = builder.make_env_for_episode(
            int(self.args.episode),
            include_front_depth=True,
            include_front_camera_intrinsic=True,
            include_front_camera_extrinsic=True,
            include_wrist_depth=True,
            include_wrist_camera_intrinsic=True,
            include_wrist_camera_extrinsic=True,
        )
        if self.args.domain == "plus_train" and hasattr(self.env, "get_wrapper_attr"):
            try:
                self.env.get_wrapper_attr("limit_reset_attempts")(1)
            except Exception:
                pass
        if self.args.action_space == "joint_servo":
            self._servo = _JointServoAdapter(self.env)

        obs, info = self.env.reset()
        self.instruction = str(_latest(info.get("task_goal", "")))
        if not self.limit:
            self.limit = int(_scalar(info.get("max_steps"), 1000))

        n = len(obs["front_rgb_list"])
        indices = None
        max_cond = int(self.args.conditioning_video_frames)
        if max_cond > 0 and max_cond < n - 1:
            keep = np.unique(np.linspace(0, n - 2, max_cond).astype(int)).tolist()
            indices = keep + [n - 1]

        self.last_frames = _extract_public_frames(obs, info, first_step=0, reset=True, indices=indices)
        self._update_robot_calibration(self.last_frames[-1])
        self._consume_info(info)

        if self.args.save_video:
            self.recorder.open_video(self.frequency_hz)
        if self.args.domain in ("plus_train", "original") and self.last_frames:
            self.recorder.open_rgbd(
                task_goal=self.instruction,
                control_freq=self.frequency_hz,
                first_frame=self.last_frames[0],
            )
        self.recorder.record_frames(self.last_frames)
        self.recorder.record_event(
            {
                "event": "reset",
                "domain": self.args.domain,
                "task": self.args.task,
                "episode": int(self.args.episode),
                "video_demo_frames": len(self.last_frames) - 1,
                "limit": self.limit,
                "instruction": self.instruction,
            }
        )
        return {
            "ok": True,
            "op": "reset",
            "session_id": self.session_id,
            "domain": self.args.domain,
            "task": self.args.task,
            "episode": int(self.args.episode),
            "instruction": self.instruction,
            "limit": self.limit,
            "frequency_hz": self.frequency_hz,
            "control_step": self.steps,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "success": self.success,
            "status": self.status_str,
            "failure_reason": self.failure_reason,
            "error_message": self.error_message,
            "robot_calibration": self.robot_calibration,
            "frames": self._next_frame_meta(self.last_frames),
        }

    def observe(self) -> dict[str, Any]:
        return {
            "ok": True,
            "op": "observe",
            "session_id": self.session_id,
            "control_step": self.steps,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "success": self.success,
            "status": self.status_str,
            "failure_reason": self.failure_reason,
            "error_message": self.error_message,
            "frames": self._next_frame_meta([self.last_frames[-1]]),
        }

    def step(self, raw_action: Any) -> dict[str, Any]:
        if self.terminated or self.truncated:
            return {"ok": False, "error": "Episode already terminal"}
        action = np.asarray(raw_action, dtype=float)
        if not np.isfinite(action).all():
            return {"ok": False, "error": "Non-finite action rejected"}
        if self._servo is not None:
            env_action, err_reply = self._servo.translate(action, self.last_frames[-1], self.robot_calibration)
            if err_reply is not None or env_action is None:
                return err_reply or {"ok": False, "error": "joint_servo translation failed"}
        else:
            env_action = action

        self.recorder.record_action(self.steps, env_action)
        obs, _, term, trunc, info = self.env.step(env_action)
        self.terminated = bool(_scalar(term))
        self.truncated = bool(_scalar(trunc))
        prev_steps = self.steps
        self._consume_info(info)
        if isinstance(obs, dict) and obs.get("front_rgb_list"):
            self.last_frames = _extract_public_frames(obs, info, first_step=prev_steps, reset=False)
            if "execution_total_control_steps" not in info:
                self.steps = prev_steps + len(self.last_frames)
            self._update_robot_calibration(self.last_frames[-1])
            self.recorder.record_frames(self.last_frames)
            emitted_frames = self.last_frames
        else:
            # Invalid/unplanned action returns obs=None while episode continues (+100 step penalty)
            fallback = dict(self.last_frames[-1])
            fallback["control_step"] = self.steps
            emitted_frames = [fallback]
        return {
            "ok": True,
            "op": "step",
            "session_id": self.session_id,
            "control_step": self.steps,
            "limit": self.limit,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "success": self.success,
            "status": self.status_str,
            "failure_reason": self.failure_reason,
            "error_message": self.error_message,
            "frames": self._next_frame_meta(emitted_frames),
        }

    def close(self, *, error: str | None = None) -> dict[str, Any]:
        if self.env is not None:
            try:
                self.env.close()
            except Exception:
                pass
            self.env = None
        outcome = {
            "task": self.args.task,
            "domain": self.args.domain,
            "episode": int(self.args.episode),
            "success": bool(self.success),
            "terminated": bool(self.terminated),
            "truncated": bool(self.truncated),
            "control_steps": int(self.steps),
            "limit": int(self.limit),
            "status": self.status_str or ("success" if self.success else ("error" if error else "incomplete")),
            "failure_reason": self.failure_reason,
            "error_message": self.error_message,
            "error": error,
        }
        return self.recorder.finalize(outcome)


def _configure_sim_threads() -> None:
    """Keep per-worker native thread pools bounded to 1 thread under multi-GPU concurrency."""
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass


def _preimport_domain(domain: str) -> None:
    _configure_sim_threads()
    if domain in ("plus_train", "plus_test"):
        from robomme_plus import BenchmarkEnvBuilder  # noqa: F401
    elif domain == "original":
        from robomme.env_record_wrapper import BenchmarkEnvBuilder  # noqa: F401
    else:
        raise ValueError(f"Unsupported domain: {domain!r}")
    _resolve_panda_asset_cwd()


def _run_persistent_worker(args: argparse.Namespace) -> int:
    """Keep heavy simulator imports warm across episodes while creating/closing a fresh env per episode."""
    try:
        _preimport_domain(args.domain)
        _write_json_line({"ok": True, "op": "ready", "domain": args.domain})
    except BaseException as exc:
        _write_json_line({"ok": False, "op": "ready", "error": f"{type(exc).__name__}: {exc}"})
        return 1

    session: _SimWorkerSession | None = None
    try:
        for line in sys.stdin:
            if not line.strip():
                continue
            req = json.loads(line)
            op = req.get("op")
            if op == "shutdown":
                if session is not None:
                    session.close(error="worker_shutdown")
                    session = None
                _write_json_line({"ok": True, "op": "shutdown"})
                return 0
            if op == "reset":
                if session is not None:
                    session.close(error="superseded_by_reset")
                    session = None
                    gc.collect()
                ep_args = argparse.Namespace(
                    domain=args.domain,
                    task=str(req["task"]),
                    episode=int(req["episode"]),
                    action_space=str(req.get("action_space", "waypoint")),
                    session_id=str(req["session_id"]),
                    output_dir=str(req["output_dir"]),
                    ipc_frames_dir=str(req["ipc_frames_dir"]),
                    conditioning_video_frames=int(req.get("conditioning_video_frames", args.conditioning_video_frames)),
                    save_video=bool(req.get("save_video", args.save_video)),
                    record_mode=str(req.get("record_mode", "full")),
                )
                session = _SimWorkerSession(ep_args)
                _write_json_line(session.reset())
            elif op == "observe":
                if session is None:
                    _write_json_line({"ok": False, "error": "No active episode session"})
                else:
                    _write_json_line(session.observe())
            elif op == "step":
                if session is None:
                    _write_json_line({"ok": False, "error": "No active episode session"})
                else:
                    _write_json_line(session.step(req["action"]))
            elif op == "close":
                if session is None:
                    _write_json_line({"ok": True, "op": "close", "already_closed": True, "outcome": {}})
                else:
                    sid = session.session_id
                    outcome = session.close(error=req.get("error"))
                    session = None
                    gc.collect()
                    _write_json_line({"ok": True, "op": "close", "session_id": sid, "outcome": outcome})
            else:
                _write_json_line({"ok": False, "error": f"Unknown op: {op!r}"})
        if session is not None:
            session.close()
        return 0
    except BaseException as exc:
        err = f"{type(exc).__name__}: {exc}"
        outcome: dict[str, Any] = {"success": False, "error": err}
        if session is not None:
            try:
                outcome = session.close(error=err)
            except Exception:
                pass
        _write_json_line(
            {
                "ok": False,
                "op": "error",
                "error": err,
                "traceback": traceback.format_exc()[-1500:],
                "outcome": outcome,
            }
        )
        return 1


def _run_worker(args: argparse.Namespace) -> int:
    _configure_sim_threads()
    session = _SimWorkerSession(args)
    try:
        _write_json_line(session.reset())
        for line in sys.stdin:
            if not line.strip():
                continue
            req = json.loads(line)
            op = req.get("op")
            if op == "observe":
                _write_json_line(session.observe())
            elif op == "step":
                _write_json_line(session.step(req["action"]))
            elif op == "close":
                outcome = session.close(error=req.get("error"))
                _write_json_line({"ok": True, "op": "close", "session_id": session.session_id, "outcome": outcome})
                return 0
            else:
                _write_json_line({"ok": False, "error": f"Unknown op: {op!r}"})
        session.close()
        return 0
    except BaseException as exc:
        err = f"{type(exc).__name__}: {exc}"
        try:
            outcome = session.close(error=err)
        except Exception:
            outcome = {"success": False, "error": err}
        _write_json_line(
            {
                "ok": False,
                "op": "error",
                "error": err,
                "traceback": traceback.format_exc()[-1500:],
                "outcome": outcome,
            }
        )
        return 1


def main() -> int:
    _isolate_protocol_stdout()
    parser = argparse.ArgumentParser(description="Isolated per-episode host RoboMME simulator worker.")
    parser.add_argument("--domain", choices=["original", "plus_train", "plus_test"], required=True)
    parser.add_argument("--persistent", action="store_true", default=False)
    parser.add_argument("--task", default=None)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--action-space", choices=["joint_angle", "ee_pose", "waypoint", "joint_servo"], default="waypoint")
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--ipc-frames-dir", default=None)
    parser.add_argument("--conditioning-video-frames", type=int, default=512)
    parser.add_argument("--no-video", dest="save_video", action="store_false", default=True)
    parser.add_argument("--record-mode", choices=["full", "failures_only"], default="full")
    args = parser.parse_args()
    if args.persistent:
        return _run_persistent_worker(args)
    for req_name in ("task", "session_id", "output_dir", "ipc_frames_dir"):
        if not getattr(args, req_name):
            parser.error(f"--{req_name.replace('_', '-')} is required unless --persistent is set")
    return _run_worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
