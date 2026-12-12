"""Unified episode execution context connecting sensors, tracker, and control."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Sequence
import uuid

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import (
    Action,
    ActionRejected,
    EpisodeEnded,
    FrameRef,
    NeedObservation,
    Observation,
    RobotIO,
    UncertainAction,
    bounded,
    plain,
)
from ..control.motion import DurationModel, MotionRecoveryPolicy, act_with_recovery, ref_scope, verify_rejection
from ..control.validation import Judgment, JudgmentConfig
from ..perception.scene import Perception, PerceptionConfig
from .bridge import SandboxRobotIO


@dataclass
class RuntimeLimits:
    controller_s: float = 2400.0
    first_action_s: float = 1200.0
    no_progress_s: float = 360.0
    rpc_s: float = 180.0


class Budget:
    """Episode step and wall-clock watchdog."""

    def __init__(self, limits: RuntimeLimits | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.limits = limits or RuntimeLimits()
        self.clock = clock
        self.started = self.progress = self.clock()
        self.step = 0

    def check(self, observation: Observation) -> None:
        now = self.clock()
        if observation.terminal:
            raise EpisodeEnded(observation.terminal)
        if observation.steps_left <= 0 and observation.max_steps:
            raise EpisodeEnded("step_limit")
        if observation.ref.step > self.step:
            self.step = observation.ref.step
            self.progress = now
        if now - self.started >= self.limits.controller_s:
            raise EpisodeEnded("controller_timeout")
        limit = self.limits.no_progress_s if self.step else self.limits.first_action_s
        if now - self.progress >= limit:
            raise EpisodeEnded("no_control_progress")


class EvidenceLog:
    """Episode-scoped provenance ledger with exactly-once latches."""

    def __init__(self, episode_id: str) -> None:
        self.episode_id = episode_id
        self.records: dict[str, dict[str, Any]] = {}
        self.latches: set[str] = set()
        self._seq = 0

    def add(self, kind: str, subject: str, refs: Sequence[FrameRef], data: dict[str, Any], *, source: str = "sensor") -> str:
        self._seq += 1
        payload = plain({"seq": self._seq, "kind": kind, "subject": subject, "refs": list(refs), "data": data, "source": source})
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        eid = f"e{self._seq:04d}_{digest}"
        self.records[eid] = payload
        return eid

    def latch(self, token: str) -> None:
        self.latches.add(str(token))

    def snapshot(self) -> dict[str, Any]:
        return {"episode": self.episode_id, "records": self.records, "latches": sorted(self.latches)}


class _ReplayRobotIO:
    """Read-only RobotIO backed by an offline list of Observation frames (Stage 0/1 preflight)."""

    def __init__(self, frames: Sequence[Observation]) -> None:
        if not frames:
            raise ValueError("Replay requires at least one Observation")
        self._frames = list(frames)

    def observe(self) -> Observation:
        return self._frames[-1]

    def history(self, after: FrameRef | None = None) -> list[Observation]:
        if after is None:
            return list(self._frames)
        for i, obs in enumerate(self._frames):
            if obs.ref.key == after.key:
                return list(self._frames[i + 1 :])
        return []

    def act(self, action: Action) -> Observation:
        raise RuntimeError("Cannot execute robot actions in offline replay mode")

    def action_status(self, action_id: str) -> dict[str, Any]:
        return {"state": "offline_replay"}

    def close(self) -> None:
        return None


class EpisodeContext:
    """Clean, unified episode runtime combining RobotIO, tracker, perception, and control."""

    def __init__(
        self,
        io: RobotIO,
        *,
        output: str | Path | None = None,
        perception: Perception | None = None,
        judgment: Judgment | None = None,
        limits: RuntimeLimits | None = None,
        default_action_mode: str = "ee_pose",
    ) -> None:
        self.io = io
        self.output = Path(output) if output else None
        if self.output:
            self.output.mkdir(parents=True, exist_ok=True)
        self.perception = perception or Perception(PerceptionConfig())
        self.judgment = judgment or Judgment(JudgmentConfig())
        self.budget = Budget(limits)
        self.durations = DurationModel()
        self.default_action_mode = default_action_mode

        self.evidence: EvidenceLog = EvidenceLog("episode")
        self.current: Observation | None = None
        self.observations: dict[tuple[str, int, str, int], Observation] = {}
        self.held: dict[str, Any] | None = None
        self.actions: dict[str, dict[str, Any]] = {}
        self.trace: list[dict[str, Any]] = []
        self.motion_recovery: MotionRecoveryPolicy | None = None
        self._action_deadlines: list[tuple[str, int, str, int]] = []
        self._observers: list[Callable[[Observation], None]] = []
        self._trackers: Any = None
        self._trackers_detach: Callable[[], None] | None = None

    @classmethod
    def from_sandbox(
        cls,
        sim_client: Any,
        reset_packet: dict[str, Any],
        _unused: Any = None,
        *,
        output: str | Path | None = None,
        perception: Perception | None = None,
        judgment: Judgment | None = None,
        limits: RuntimeLimits | None = None,
        default_action_mode: str = "ee_pose",
    ) -> "EpisodeContext":
        """Build an EpisodeContext directly from poliact_harness.policy_driver arguments."""
        io = SandboxRobotIO(sim_client, reset_packet)
        ctx = cls(
            io,
            output=output,
            perception=perception,
            judgment=judgment,
            limits=limits,
            default_action_mode=default_action_mode,
        )
        ctx.refresh()
        return ctx

    @classmethod
    def from_replay(
        cls,
        frames: Sequence[Observation],
        *,
        perception: Perception | None = None,
    ) -> "EpisodeContext":
        """Build an offline read-only EpisodeContext from pre-recorded Observation frames."""
        ctx = cls(_ReplayRobotIO(frames), perception=perception)
        ctx.refresh()
        return ctx

    @property
    def demo_frames(self) -> list[Observation]:
        return sorted(
            (o for o in self.observations.values() if o.ref.phase == "demonstration"),
            key=lambda o: o.ref.index,
        )

    @property
    def exec_frames(self) -> list[Observation]:
        return sorted(
            (o for o in self.observations.values() if o.ref.phase == "execution"),
            key=lambda o: o.ref.index,
        )

    @property
    def trackers(self) -> Any:
        """Lazily attach poliact.tracker.harness.TrackingSkillPack backed by poliact.tracker.core."""
        if self._trackers is None:
            from ..tracker.harness import (
                TrackingSkillPack,
                attach_to_context,
                build_shared_session_manager,
                register_poliact_backend,
            )

            register_poliact_backend("poliact", overwrite=True)
            mgr = build_shared_session_manager()
            if self.observations:
                phase_order = {"demonstration": 0, "execution": 1}
                for obs in sorted(
                    self.observations.values(),
                    key=lambda o: (phase_order.get(o.ref.phase, 2), o.ref.index),
                ):
                    mgr.ingest(obs)
            self._trackers_detach = attach_to_context(self, mgr)
            self._trackers = TrackingSkillPack(mgr, default_backend="poliact")
        return self._trackers

    def register_observer(self, callback: Callable[[Observation], None]) -> Callable[[], None]:
        """Register a callback invoked whenever a new Observation is ingested."""
        self._observers.append(callback)

        def _unsubscribe() -> None:
            if callback in self._observers:
                self._observers.remove(callback)

        return _unsubscribe

    def enable_motion_recovery(
        self,
        *,
        max_backoffs: int = 3,
        min_translation_m: float = 0.002,
        min_rotation_rad: float = 0.01,
    ) -> MotionRecoveryPolicy:
        """Enable bounded Cartesian step halving on certified pre-execution IK rejection."""
        self.refresh()
        assert self.current is not None
        self.motion_recovery = MotionRecoveryPolicy(
            scope=ref_scope(self.current.ref),
            max_backoffs=max_backoffs,
            min_translation_m=min_translation_m,
            min_rotation_rad=min_rotation_rad,
        )
        self.log("motion_recovery_enabled", policy=self.motion_recovery)
        return self.motion_recovery

    @contextmanager
    def control_deadline(self, last_allowed_step: int | None) -> Iterator[None]:
        """Bound every native action inside this block to an inclusive execution control step."""
        if last_allowed_step is None:
            yield
            return
        if type(last_allowed_step) is not int or last_allowed_step < 0:
            raise ValueError("last_allowed_step must be a nonnegative integer")
        if self.current is None or self.current.ref.phase != "execution":
            raise ValueError("Control deadline requires an execution observation")
        ref = self.current.ref
        guard = (ref.episode, ref.trial, ref.phase, last_allowed_step)
        self._action_deadlines.append(guard)
        try:
            yield
        finally:
            self._action_deadlines.pop()

    def log(self, kind: str, **values: Any) -> None:
        record = plain({"kind": kind, "at": time.time(), **values})
        self.trace.append(record)
        if self.output:
            with (self.output / "events.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, allow_nan=False) + "\n")

    def ingest(self, observation: Observation) -> Observation:
        ref = observation.ref
        if self.current is None:
            self.evidence = EvidenceLog(ref.episode)
        elif ref.episode != self.current.ref.episode or ref.trial != self.current.ref.trial:
            self.perception.reset()
            self.evidence = EvidenceLog(ref.episode)
            self.held = None
            self.actions.clear()
            self.durations = DurationModel()
            self.budget.step = 0
            self.budget.progress = self.budget.clock()
            self.observations.clear()
            self.motion_recovery = None
            self.log("trial_reset", ref=ref)
        if ref.key in self.observations:
            self.current = observation
            return observation
        if self.current is not None and ref.phase != self.current.ref.phase:
            self.motion_recovery = None
        self.current = observation
        self.observations[ref.key] = observation
        for cb in list(self._observers):
            cb(observation)
        self.log("observation", ref=ref, terminal=observation.terminal)
        return observation

    def refresh(self) -> Observation:
        after = self.current.ref if self.current is not None else None
        for obs in self.io.history(after):
            self.ingest(obs)
        latest = self.io.observe()
        if latest.ref.key not in self.observations:
            self.ingest(latest)
        else:
            self.current = latest
        return latest

    def act(self, values: Any, mode: str | None = None) -> Observation:
        chosen_mode = mode or self.default_action_mode
        if self.motion_recovery is None:
            return self._act_once(values, chosen_mode)
        return act_with_recovery(self, values, chosen_mode)

    def _act_once(self, values: Any, mode: str = "ee_pose") -> Observation:
        assert self.current is not None
        self.budget.check(self.current)
        for episode, trial, phase, last_step in self._action_deadlines:
            ref = self.current.ref
            if (ref.episode, ref.trial, ref.phase) != (episode, trial, phase):
                raise NeedObservation("Control deadline scope changed")
            if ref.step >= last_step:
                self.log("control_deadline_reached", last_allowed_step=last_step, ref=ref)
                raise NeedObservation("Control deadline reached before next native action")
        aid = uuid.uuid4().hex
        action = Action(mode, np.asarray(values, float), aid)
        before = self.current
        requested_ref = before.ref
        self.log("action_requested", action=action, ref=before.ref)
        try:
            result = self.io.act(action)
        except ActionRejected as exc:
            if exc.rejection is not None:
                verify_rejection(exc.rejection, aid, requested_ref)
                self.actions[aid] = exc.rejection
            self.log("action_rejected_before_execution", action_id=aid, rejection=exc.rejection)
            raise
        except (TimeoutError, ConnectionError, UncertainAction) as exc:
            try:
                status = self.io.action_status(aid)
            except Exception:
                status = {"state": "unknown"}
            self.actions[aid] = status
            self.log("action_uncertain", action_id=aid, status=status)
            if status.get("state") != "completed":
                raise UncertainAction(str(exc)) from exc
            result = self.io.observe()
        self.actions[aid] = {"state": "completed", "step": result.ref.step}
        for obs in self.io.history(before.ref):
            self.ingest(obs)
        self.ingest(result)
        elapsed = max(0, result.ref.step - before.ref.step) * before.control_dt
        self.durations.add(before.tcp[:3], result.tcp[:3], elapsed)
        self.log("action_completed", action_id=aid, step=result.ref.step, terminal=result.terminal)
        self.budget.check(result)
        if result.ref.trial != before.ref.trial:
            raise NeedObservation("Trial changed; discard prior state and rebind")
        return result

    def hold(self, ticks: int = 1, gripper: int = 0) -> Observation:
        if type(ticks) is not int or ticks < 1:
            raise ValueError("Positive integer tick count required")
        assert self.current is not None
        for _ in range(ticks):
            self.act(np.r_[self.current.tcp, float(gripper)])
        return self.current

    def move(
        self,
        xyz: Any,
        rpy: Any = None,
        *,
        gripper: int = 0,
        tolerance_m: float = 0.006,
        max_ticks: int = 180,
        max_step_m: float = 0.025,
        rotation_tolerance_rad: float = 0.08,
    ) -> Observation:
        bounded(rotation_tolerance_rad, 0.0001, 0.08, "rotation_tolerance_rad")
        assert self.current is not None
        goal = np.r_[np.asarray(xyz, float), self.current.tcp[3:] if rpy is None else np.asarray(rpy, float)]
        if goal.shape != (6,) or not np.isfinite(goal).all():
            raise ValueError("Finite 6-DoF world pose required")
        stalled = 0
        last_error = float("inf")
        for _ in range(int(max_ticks)):
            actual = self.current.tcp
            d = goal[:3] - actual[:3]
            distance = float(np.linalg.norm(d))
            rotation = (Rotation.from_euler("xyz", goal[3:]) * Rotation.from_euler("xyz", actual[3:]).inv()).as_rotvec()
            if distance < tolerance_m and float(np.linalg.norm(rotation)) < rotation_tolerance_rad:
                return self.current
            step = actual[:3] + d * min(1.0, max_step_m / max(distance, 1e-10))
            r = (
                Rotation.from_rotvec(rotation * min(1.0, 0.12 / max(float(np.linalg.norm(rotation)), 1e-10)))
                * Rotation.from_euler("xyz", actual[3:])
            ).as_euler("xyz")
            self.act(np.r_[step, r, float(gripper)])
            remaining_rot = (Rotation.from_euler("xyz", goal[3:]) * Rotation.from_euler("xyz", self.current.tcp[3:]).inv()).magnitude()
            error = float(np.linalg.norm(goal[:3] - self.current.tcp[:3])) + 0.05 * float(remaining_rot)
            stalled = stalled + 1 if error >= last_error - 0.0001 else 0
            last_error = error
            if self.current.feedback.get("action_error"):
                raise NeedObservation(f"Native motion error: {self.current.feedback.get('error_message', '')}")
            if stalled >= 18:
                raise NeedObservation("Robot pose failed to progress toward target")
        actual = self.current.tcp
        angle = (Rotation.from_euler("xyz", goal[3:]) * Rotation.from_euler("xyz", actual[3:]).inv()).magnitude()
        if float(np.linalg.norm(goal[:3] - actual[:3])) < tolerance_m and float(angle) < rotation_tolerance_rad:
            return self.current
        raise NeedObservation("Motion tick bound reached")

    def summary(self) -> dict[str, Any]:
        assert self.current is not None
        return {
            "instruction": self.current.goal,
            "frame": plain(self.current.ref),
            "steps_left": self.current.steps_left,
            "tcp_world": self.current.tcp.tolist(),
            "held": self.held,
            "demo_frames": len(self.demo_frames),
            "exec_frames": len(self.exec_frames),
        }
