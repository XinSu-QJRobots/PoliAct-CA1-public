"""Adapter bridging poliact_harness.EpisodeClient (sim.sock) to poliact.contracts.RobotIO."""
from __future__ import annotations

from typing import Any

import numpy as np

from ..contracts import (
    Action,
    ActionRejected,
    Camera,
    EpisodeEnded,
    FrameRef,
    Observation,
    UncertainAction,
)


def _terminal_label(resp: dict[str, Any]) -> str | None:
    if resp.get("success"):
        return "success"
    if resp.get("truncated"):
        return "timeout"
    if resp.get("terminated"):
        return str(resp.get("status") or "fail")
    return None


class SandboxRobotIO:
    """Implements RobotIO on top of poliact_harness.policy_driver.EpisodeClient.

    Runs inside the offline sandbox with zero simulator imports. RGB and optional depth
    are loaded from read-only IPC NPZ descriptors written by the host broker.
    """

    def __init__(self, sim_client: Any, reset_packet: dict[str, Any]) -> None:
        self.sim = sim_client
        self.episode_id = f"{reset_packet.get('task', 'task')}:{reset_packet.get('episode', 0)}:{reset_packet.get('session_id', 's')}"
        self.goal = str(reset_packet.get("instruction", ""))
        self.max_steps = int(reset_packet.get("limit", 1000))
        freq = int(reset_packet.get("frequency_hz", 20)) or 20
        self.control_dt = 1.0 / float(freq)
        self.robot_calibration = dict(reset_packet.get("robot_calibration") or {})
        self._frame_seq = 0
        self._trial = 0
        self._last_exec_step: int | None = None
        self._frames: list[Observation] = []
        self._actions: dict[str, dict[str, Any]] = {}
        self.current: Observation | None = None
        self._ingest_packet(reset_packet)

    def _frame_to_observation(self, desc: dict[str, Any], packet: dict[str, Any], *, is_last: bool) -> Observation:
        arrays = self.sim.load_frame(desc)
        raw_phase = str(desc.get("phase", "execution"))
        phase = "demonstration" if raw_phase in ("video_demo", "demonstration") else "execution"
        step = max(0, int(desc.get("control_step", packet.get("control_step", 0))))
        if phase == "execution":
            if self._last_exec_step is not None and step < self._last_exec_step:
                self._trial += 1
            self._last_exec_step = step
        src_idx = int(desc.get("frame_index", self._frame_seq))
        time_s = (src_idx if phase == "demonstration" else step) * self.control_dt
        ref = FrameRef(
            episode=self.episode_id,
            trial=self._trial,
            phase=phase,
            index=self._frame_seq,
            time_s=float(time_s),
            step=step,
            source_index=src_idx,
        )
        self._frame_seq += 1

        cameras: dict[str, Camera] = {}
        for cam_name, cam_meta in (desc.get("cameras") or {}).items():
            if cam_meta.get("intrinsics") is None or cam_meta.get("camera_to_world") is None:
                continue
            rgb = arrays[f"{cam_name}_rgb"]
            depth_m = arrays.get(f"{cam_name}_depth_m")
            cameras[cam_name] = Camera(
                rgb=rgb,
                depth_m=depth_m if depth_m is not None and depth_m.size > 0 else None,
                intrinsics=cam_meta["intrinsics"],
                camera_to_world=cam_meta["camera_to_world"],
            )
        tcp = np.asarray(desc.get("eef_state", arrays.get("eef_state")), dtype=float)[:6]
        joints = np.asarray(desc.get("joint_state", arrays.get("joint_state")), dtype=float)
        fingers = np.asarray(desc.get("gripper_state", arrays.get("gripper_state")), dtype=float).reshape(-1)
        terminal = _terminal_label(packet) if is_last else None
        err_msg = str(packet.get("error_message") or "")
        feedback = {
            "status": str(packet.get("status") or ""),
            "failure_reason": str(packet.get("failure_reason") or ""),
            "error_message": err_msg,
            "action_error": bool(err_msg),
        }
        return Observation(
            ref=ref,
            cameras=cameras,
            tcp=tcp,
            joints=joints,
            fingers_m=fingers,
            goal=self.goal,
            max_steps=self.max_steps,
            control_dt=self.control_dt,
            terminal=terminal,
            feedback=feedback,
            extra=dict(desc.get("extra") or {}),
        )

    def _ingest_packet(self, packet: dict[str, Any]) -> Observation:
        descs = list(packet.get("frames") or [])
        if not descs:
            if self.current is None:
                raise RuntimeError("Simulator packet contained no frames")
            return self.current
        n = len(descs)
        for i, desc in enumerate(descs):
            obs = self._frame_to_observation(desc, packet, is_last=(i == n - 1))
            self._frames.append(obs)
            self.current = obs
        assert self.current is not None
        return self.current

    def observe(self) -> Observation:
        if self.current is not None and self.current.terminal:
            return self.current
        if self.current is not None:
            return self.current
        resp = self.sim.observe()
        return self._ingest_packet(resp)

    def history(self, after: FrameRef | None = None) -> list[Observation]:
        if after is None:
            return list(self._frames)
        for idx, obs in enumerate(self._frames):
            if obs.ref.key == after.key:
                return list(self._frames[idx + 1 :])
        return list(self._frames)

    def act(self, action: Action) -> Observation:
        if self.current is not None and self.current.terminal:
            raise EpisodeEnded(self.current.terminal)
        try:
            resp = self.sim.step(action.values.tolist())
        except Exception as exc:
            msg = str(exc)
            if "ACTION_REJECTED:" in msg:
                ref = self.current.ref if self.current is not None else None
                rejection = {
                    "state": "not_executed",
                    "stage": "public_inverse_kinematics",
                    "action_id": action.action_id,
                    "source_ref": {
                        "episode": ref.episode,
                        "trial": ref.trial,
                        "phase": ref.phase,
                        "index": ref.index,
                        "time_s": ref.time_s,
                        "step": ref.step,
                        "source_index": ref.source_index,
                    }
                    if ref is not None
                    else None,
                }
                self._actions[action.action_id] = rejection
                raise ActionRejected(msg, rejection) from exc
            raise UncertainAction(msg) from exc

        if not resp.get("ok", True):
            if resp.get("rejected"):
                rej = dict(resp.get("rejection") or {})
                rej.setdefault("state", "not_executed")
                rej.setdefault("stage", "public_inverse_kinematics")
                rej["action_id"] = action.action_id
                if self.current is not None and "source_ref" not in rej:
                    from ..contracts import plain

                    rej["source_ref"] = plain(self.current.ref)
                self._actions[action.action_id] = rej
                raise ActionRejected(str(resp.get("error") or "Public robot IK could not reach pose"), rej)
            raise RuntimeError(str(resp.get("error") or "Simulator step failed"))

        obs = self._ingest_packet(resp)
        self._actions[action.action_id] = {"state": "completed", "step": obs.ref.step}
        return obs

    def action_status(self, action_id: str) -> dict[str, Any]:
        return dict(self._actions.get(action_id, {"state": "unknown"}))

    def close(self) -> None:
        self.sim.close()
