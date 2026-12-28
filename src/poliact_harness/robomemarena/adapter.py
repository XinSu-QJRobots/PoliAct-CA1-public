"""Official adapter factory for run_all_tasks1_26.py, one control tick per call."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from typing import Any

import numpy as np

from poliact_harness.policy_driver import EpisodeClient, load_policy_module, unload_policy_modules
from poliact_harness.robomemarena.calibration import ROBOT_BASE_POS, extract_calibrated_frame, translate_action
from poliact_harness.robomemarena.sanitize import sanitize_raw_obs
from poliact_harness.robomemarena.tasks import ACTION_SPACES, resolve_task_by_prompt

try:
    from policy_adapter import BasePolicyAdapter
except ModuleNotFoundError as exc:
    if exc.name != "policy_adapter":
        raise

    class BasePolicyAdapter(ABC):
        def reset(self) -> None:
            pass

        @abstractmethod
        def infer_actions(self, obs: dict[str, Any], prompt: str, resize_size: int) -> np.ndarray:
            pass


class _Stopped(BaseException):
    """Cooperative cancellation at the episode client's next blocking call."""


class _Channel:
    """In-memory BrokerSimClient transport. Only calibrated frames enter these queues."""

    def __init__(self, reset: dict) -> None:
        self.current = reset
        self.commands: Queue = Queue()
        self.replies: Queue = Queue()
        self.cancel = Event()

    @staticmethod
    def load_frame_arrays(desc: dict) -> dict:
        return desc["arrays"]

    def observe(self, session_id: str) -> dict:
        if self.cancel.is_set():
            raise _Stopped
        return self.current

    def step(self, session_id: str, action: list[float]) -> dict:
        if self.cancel.is_set():
            raise _Stopped
        self.commands.put(("action", action))
        packet = self.replies.get()
        if packet is None or self.cancel.is_set():
            raise _Stopped
        self.current = packet
        return packet

    def close(self, session_id: str, *, error: str | None = None) -> dict:
        return {"ok": True}

    def run(self, fn) -> None:
        try:
            client = EpisodeClient(self, self.current["session_id"], self.current)
            fn(client, self.current)
        except _Stopped:
            return
        except BaseException as exc:
            self.commands.put(("error", exc))
        else:
            self.commands.put(("finished", None))


def _packet(frame: dict, op: str) -> dict:
    arrays = {key: frame[key] for key in ("joint_state", "eef_state", "gripper_state")}
    cameras = {}
    for name, cam in frame["cameras"].items():
        arrays[name + "_rgb"] = cam["rgb"]
        cameras[name] = {k: cam[k].tolist() for k in ("intrinsics", "camera_to_world")}
    desc = {k: frame[k] for k in ("frame_index", "control_step", "phase", "extra")}
    desc.update({k: frame[k].tolist() for k in ("joint_state", "eef_state", "gripper_state")})
    desc.update(cameras=cameras, arrays=arrays)
    return dict(ok=True, op=op, session_id="official", frames=[desc], control_step=frame["control_step"],
                limit=2500, terminated=False, truncated=False, success=False, status="running")


class RoboMemArenaPolicyAdapter(BasePolicyAdapter):
    def __init__(self, policies_dir=None, frozen_study_root=None, policy_path=None,
                 prefer_native_res=True, step_timeout_s=60.0):
        if frozen_study_root is not None:
            policies_dir = Path(frozen_study_root) / "frozen/policies"
            if not policies_dir.is_dir():
                raise FileNotFoundError(policies_dir)
        self.policies_dir = Path(policies_dir or "policies").resolve()
        self.policy_path = Path(policy_path).resolve() if policy_path is not None else None
        self.prefer_native_res = prefer_native_res
        self.step_timeout_s = float(step_timeout_s)
        if not np.isfinite(self.step_timeout_s) or self.step_timeout_s <= 0:
            raise ValueError("step_timeout_s must be finite and positive")
        self._thread: Thread | None = None
        self._channel: _Channel | None = None
        self._loaded_path: Path | None = None
        self.reset()

    def close(self) -> None:
        if self._thread is not None:
            self._channel.cancel.set()
            self._channel.replies.put(None)
            self._thread.join(timeout=self.step_timeout_s)
            if self._thread.is_alive():
                raise TimeoutError("Policy did not stop at an episode boundary")
        if self._loaded_path is not None:
            unload_policy_modules(self._loaded_path)
        self._loaded_path = self._thread = self._channel = self._frame = None
        self._finished = True

    def reset(self) -> None:
        self.close()
        self._prev_robosuite_grip = -1.0
        self._steps = 0
        self._finished = False
        self._space = None

    def observe(self, obs, prompt, resize_size) -> None:
        self._frame = extract_calibrated_frame(obs, frame_index=self._steps, control_step=self._steps,
                                               prefer_native_res=self.prefer_native_res)

    def _start(self, prompt: str) -> None:
        if self.policy_path is None:
            slug = resolve_task_by_prompt(prompt)
            path = self.policies_dir / slug / "policy.py"
        else:
            path = self.policy_path
            slug = path.name if path.is_dir() else path.parent.name
        self._loaded_path = path
        mod = load_policy_module(path)
        self._space = getattr(mod, "ACTION_SPACE", "ee_pose")
        if self._space not in ACTION_SPACES:
            raise ValueError(f"Unsupported action space: {self._space}")
        reset = _packet(self._frame, "reset")
        reset.update(task=slug, instruction=str(prompt), domain="robomemarena_test", episode=0,
                     frequency_hz=20, robot_calibration={"robot_base_pos": ROBOT_BASE_POS.tolist()})
        self._channel = _Channel(reset)
        self._thread = Thread(target=self._channel.run, args=(mod.run_episode,), daemon=True)
        self._thread.start()

    def infer_actions(self, obs, prompt, resize_size) -> np.ndarray:
        clean = sanitize_raw_obs(obs)
        self.observe(clean, prompt, resize_size)
        self._steps += 1
        if not self._finished:
            if self._thread is None:
                self._start(prompt)
            else:
                # Complete the preceding sim.step with the new, live observation.
                self._channel.replies.put(_packet(self._frame, "step"))
            try:
                kind, value = self._channel.commands.get(timeout=self.step_timeout_s)
            except Empty as exc:
                self.close()
                raise TimeoutError("Timed out waiting for policy action") from exc
            if kind == "error":
                self.close()
                raise value
            if kind == "action":
                action, self._prev_robosuite_grip = translate_action(
                    self._space, value, clean, self._prev_robosuite_grip)
                return action.reshape(1, 7)
            self._finished = True
        return np.array([[0, 0, 0, 0, 0, 0, self._prev_robosuite_grip]], dtype=np.float32)


def build_adapter(**kwargs) -> RoboMemArenaPolicyAdapter:
    return RoboMemArenaPolicyAdapter(**kwargs)
