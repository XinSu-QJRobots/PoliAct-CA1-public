"""Tests for transactional SQLite rollout ledger and dual-domain Unix socket SimulatorBroker."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import numpy as np
import pytest

from poliact_harness.audit_daemon import AuditStore
from poliact_harness.broker import BrokerSimClient, SimulatorBrokerCore, SimulatorBrokerServer
from poliact_harness.ledger import BudgetExhausted, LedgerIntegrityError, RolloutLedger


class _FakeBackend:
    def __init__(self, domain: str, task: str, episode: int, seed: int, output_dir: Path, action_space: str, *, crash_on_reset: bool = False) -> None:
        self.domain = domain
        self.task = task
        self.episode = episode
        self.seed = seed
        self.output_dir = output_dir
        self.instruction = f"Demo task {task}"
        self.limit = 50
        self.frequency_hz = 20
        self.steps = 0
        self.terminated = False
        self.truncated = False
        self.success = False
        self.status_str = "running"
        self.failure_reason = ""
        self.error_message = ""
        self.robot_calibration = {"robot_base_world": np.eye(4).tolist()}
        if crash_on_reset:
            raise RuntimeError("Simulated reset crash")

    def _frame(self, phase: str) -> dict:
        return {
            "frame_index": 0,
            "phase": phase,
            "control_step": self.steps,
            "joint_state": np.zeros(7),
            "eef_state": np.zeros(6),
            "gripper_state": np.array([0.04, 0.04]),
            "cameras": {
                "front": {
                    "rgb": np.full((8, 8, 3), 12, dtype=np.uint8),
                    "depth_m": np.full((8, 8), 0.5, dtype=np.float32),
                    "intrinsics": np.eye(3),
                    "camera_to_world": np.eye(4),
                }
            },
        }

    def reset_frames(self) -> list[dict]:
        return [self._frame("video_demo"), self._frame("execution")]

    def observe(self) -> list[dict]:
        return [self._frame("execution")]

    def step(self, action: list[float]) -> list[dict]:
        self.steps += 1
        if self.steps >= 2:
            self.terminated = True
            self.success = True
            self.status_str = "success"
        return [self._frame("execution")]

    def close(self, *, error: str | None = None) -> dict:
        return {
            "success": self.success,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "control_steps": self.steps,
            "status": self.status_str,
        }


def _init_ledger(root: Path, budget: int = 3) -> RolloutLedger:
    return RolloutLedger.initialize(
        root,
        method="PoliAct-CA1",
        setting="hybrid",
        budget=budget,
        training_episodes={
            "BinFill": [{"episode": 0, "seed": 101}, {"episode": 1, "seed": 202}, {"episode": 2, "seed": 303}],
        },
        source_fingerprint={"fingerprint_sha256": "abc123", "file_count": 1, "files": {}},
    )


def test_ledger_concurrent_budget_enforcement_and_reconciliation(tmp_path: Path) -> None:
    ledger = _init_ledger(tmp_path / "study", budget=3)

    # Reject non-training seed
    with pytest.raises(ValueError, match="released training seed"):
        ledger.reserve("BinFill", policy_revision="rev1", seed=9999)

    # Concurrent attempts: 6 workers race for 3 budget slots -> exactly 3 succeed
    def _try_reserve(idx: int) -> bool:
        try:
            att = ledger.reserve("BinFill", policy_revision=f"rev_{idx}")
            ledger.finish(att.attempt_id, outcome={"success": True, "control_steps": 5})
            return True
        except BudgetExhausted:
            return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(_try_reserve, range(6)))

    assert sum(outcomes) == 3
    status = ledger.status("BinFill")
    assert status["used"] == 3
    assert status["remaining"] == 0
    rec = ledger.reconcile()
    assert rec["passed"] is True
    assert rec["per_task"]["BinFill"]["reconciled"] == 3

    # Adding an orphan rollout directory must fail reconciliation
    (tmp_path / "study" / "rollouts" / "BinFill" / "attempt_9999").mkdir(parents=True)
    rec_bad = ledger.reconcile()
    assert rec_bad["passed"] is False
    assert any("Orphan" in msg for msg in rec_bad["issues"])


def test_ledger_detects_database_swap(tmp_path: Path) -> None:
    ledger = _init_ledger(tmp_path / "study", budget=3)
    copy_path = tmp_path / "copy.sqlite3"
    copy_path.write_bytes(ledger.db_path.read_bytes())
    ledger.db_path.unlink()
    copy_path.rename(ledger.db_path)  # different inode
    with pytest.raises(LedgerIntegrityError, match="inode mismatch"):
        ledger.verify_binding()


def test_unix_socket_broker_original_vs_plus_and_crash_accounting(tmp_path: Path) -> None:
    study_root = tmp_path / "study"
    ws = tmp_path / "work"
    ws.mkdir()
    (ws / "policy.py").write_text("print('v1')\n", encoding="utf-8")

    ledger = _init_ledger(study_root, budget=2)
    audit = AuditStore(study_root / "audit")

    crash_flag = {"crash": False}

    def _factory(domain, task, ep, seed, out_dir, action_space):
        return _FakeBackend(domain, task, ep, seed, out_dir, action_space, crash_on_reset=crash_flag["crash"])

    core = SimulatorBrokerCore(
        ledger=ledger,
        audit_store=audit,
        workspace_dir=ws,
        ipc_frames_dir=tmp_path / "ipc",
        public_rollouts_dir=tmp_path / "pub_rollouts",
        original_rollouts_dir=tmp_path / "orig_rollouts",
        backend_factory=_factory,
    )
    sock_path = Path("/tmp") / f"poliact_test_sim_{tmp_path.name[:10]}.sock"
    server = SimulatorBrokerServer(sock_path, core)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        client = BrokerSimClient(sock_path, ipc_frames_root=tmp_path / "ipc")

        # 1. Original rollout consumes 0 Plus budget
        orig = client.reset(task="BinFill", domain="original", episode=0)
        assert orig["attempt_id"] is None
        arrs = client.load_frame_arrays(orig["frames"][0])
        assert arrs["front_rgb"].shape == (8, 8, 3)
        client.close(orig["session_id"])
        assert client.status("BinFill")["used"] == 0

        # 2. Plus rollout auto-snapshots workspace, consumes 1 start, publishes 0444 outcome
        r1 = client.reset(task="BinFill", domain="plus_train", episode=0)
        assert r1["attempt_id"] == 1
        assert r1["seed"] == 101
        s1 = client.step(r1["session_id"], [0.0] * 8)
        assert not s1["terminated"]
        s2 = client.step(r1["session_id"], [0.0] * 8)
        assert s2["terminated"] and s2["success"]
        pub_outcome = tmp_path / "pub_rollouts" / s2["published_rollout_relpath"] / "outcome.json"
        assert pub_outcome.is_file()
        assert (pub_outcome.stat().st_mode & 0o777) == 0o444
        assert client.status("BinFill")["used"] == 1

        # 3. Crash during Plus reset MUST still consume start #2 and record outcome.json
        crash_flag["crash"] = True
        with pytest.raises(RuntimeError, match="Simulated reset crash"):
            client.reset(task="BinFill", domain="plus_train", episode=1)
        assert client.status("BinFill")["used"] == 2

        # 4. Third start hits BudgetExhausted
        crash_flag["crash"] = False
        with pytest.raises(RuntimeError, match="BudgetExhausted"):
            client.reset(task="BinFill", domain="plus_train", episode=2)

        rec = ledger.reconcile()
        assert rec["passed"] is True
        assert rec["total_starts"] == 2
    finally:
        server.shutdown()
        server.server_close()


def test_single_test_episode_server_ipc_and_rejection(tmp_path: Path) -> None:
    """Verify SingleTestEpisodeServer enforces one-reset-per-episode and propagates StepRejectedError cleanly."""
    from poliact_harness._ipc import unix_json_rpc
    from poliact_harness.evaluator import SingleTestEpisodeServer
    from poliact_harness.sim_backend import StepRejectedError

    class _RejectingBackend(_FakeBackend):
        def reset_frames(self) -> list[dict[str, Any]]:
            return [{"frame_index": 0, "control_step": 0, "phase": "execution", "npz_relpath": "f0.npz"}]

        def step(self, action: list[float]) -> list[dict[str, Any]]:
            if action and action[0] < -99.0:
                raise StepRejectedError("IK infeasible", {"state": "not_executed", "stage": "public_inverse_kinematics"})
            super().step(action)
            return [{"frame_index": self.steps, "control_step": self.steps, "phase": "execution", "npz_relpath": f"f{self.steps}.npz"}]

    def _factory(domain: str, task: str, episode: int, seed: int, output_dir: Path, action_space: str) -> _RejectingBackend:
        return _RejectingBackend(domain, task, episode, seed, output_dir, action_space)

    from tempfile import TemporaryDirectory

    with TemporaryDirectory(prefix="pa_t_", dir="/tmp") as sock_dir:
        sock_path = Path(sock_dir) / "s.sock"
        srv = SingleTestEpisodeServer(sock_path, backend_factory=_factory, task="BinFill", episode=0, output_dir=tmp_path / "ep0")
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            r0 = unix_json_rpc(sock_path, {"op": "reset", "action_space": "joint_servo"})
            assert r0["ok"] and r0["domain"] == "plus_test" and r0["control_step"] == 0

            # Second reset on same single-episode socket must be rejected
            r_dup = unix_json_rpc(sock_path, {"op": "reset", "action_space": "joint_servo"})
            assert not r_dup["ok"] and "only one reset" in r_dup["error"]

            # Non-fatal IK rejection preserves open session and 0 steps consumed
            rej = unix_json_rpc(sock_path, {"op": "step", "action": [-100.0] * 7})
            assert not rej["ok"] and rej.get("rejected") is True
            assert rej["rejection"]["state"] == "not_executed"

            # Normal step still succeeds cleanly after rejection
            ok_step = unix_json_rpc(sock_path, {"op": "step", "action": [0.0] * 7})
            assert ok_step["ok"] and ok_step["control_step"] == 1

            closed = unix_json_rpc(sock_path, {"op": "close"})
            assert closed["ok"] and closed["outcome"]["control_steps"] == 1
        finally:
            srv.shutdown()
            srv.server_close()
        assert not sock_path.exists()
