"""Tests for high-concurrency IPC backlog, failures_only recording, and persistent sim_worker pooling."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import tempfile
import threading
import numpy as np
import pytest

from poliact_harness._ipc import JsonLineUnixServer, unix_json_rpc
from poliact_harness.policy_driver import parse_episodes_spec
from poliact_harness.sim_backend import _PersistentWorkerPool
from poliact_harness.sim_worker import _RolloutRecorder


def _sample_frame() -> dict:
    return {
        "frame_index": 0,
        "phase": "execution",
        "control_step": 1,
        "joint_state": np.zeros(7),
        "eef_state": np.zeros(6),
        "gripper_state": np.array([0.04, 0.04]),
        "cameras": {
            "front": {
                "rgb": np.full((8, 8, 3), 20, dtype=np.uint8),
                "depth_m": np.full((8, 8), 0.5, dtype=np.float32),
                "intrinsics": np.eye(3),
                "camera_to_world": np.eye(4),
            },
            "wrist": {
                "rgb": np.full((8, 8, 3), 40, dtype=np.uint8),
                "depth_m": np.full((8, 8), 0.4, dtype=np.float32),
                "intrinsics": np.eye(3),
                "camera_to_world": np.eye(4),
            },
        },
    }


def test_parse_episodes_spec() -> None:
    assert parse_episodes_spec("0-3") == [0, 1, 2, 3]
    assert parse_episodes_spec("0,2-4,9") == [0, 2, 3, 4, 9]
    assert len(parse_episodes_spec("0-99")) == 100
    with pytest.raises(ValueError, match="Invalid episode range"):
        parse_episodes_spec("5-2")


def test_rollout_recorder_failures_only_original_vs_plus(tmp_path: Path) -> None:
    frame = _sample_frame()

    # Original + failures_only + success -> skips H5, removes logs, keeps outcome.json only.
    d_pass = tmp_path / "orig_pass"
    rec_pass = _RolloutRecorder(d_pass, task="VideoPlaceButton", domain="original", episode=0, record_mode="failures_only")
    rec_pass.open_rgbd(task_goal="test", control_freq=20, first_frame=frame)
    rec_pass.record_frames([frame])
    rec_pass.record_action(0, np.zeros(7))
    rec_pass.finalize({"success": True, "status": "success"})
    assert (d_pass / "outcome.json").is_file()
    assert not (d_pass / "rollout_rgbd.h5").exists()
    assert not (d_pass / "actions.jsonl").exists()
    assert not (d_pass / "observations.jsonl").exists()
    assert not (d_pass / "events.jsonl").exists()

    # Original + failures_only + failure -> skips H5, keeps diagnostic logs + outcome.json.
    d_fail = tmp_path / "orig_fail"
    rec_fail = _RolloutRecorder(d_fail, task="VideoPlaceButton", domain="original", episode=3, record_mode="failures_only")
    rec_fail.open_rgbd(task_goal="test", control_freq=20, first_frame=frame)
    rec_fail.record_frames([frame])
    rec_fail.record_action(0, np.zeros(7))
    rec_fail.finalize({"success": False, "status": "fail"})
    assert (d_fail / "outcome.json").is_file()
    assert not (d_fail / "rollout_rgbd.h5").exists()
    assert (d_fail / "actions.jsonl").is_file()
    assert (d_fail / "observations.jsonl").is_file()

    # plus_train ALWAYS forces full recording even if failures_only is passed.
    d_plus = tmp_path / "plus_pass"
    rec_plus = _RolloutRecorder(d_plus, task="VideoPlaceButton", domain="plus_train", episode=0, record_mode="failures_only")
    rec_plus.open_rgbd(task_goal="test", control_freq=20, first_frame=frame)
    rec_plus.record_frames([frame])
    rec_plus.record_action(0, np.zeros(7))
    rec_plus.finalize({"success": True, "status": "success"})
    assert rec_plus.record_mode == "full"
    assert (d_plus / "outcome.json").is_file()
    assert (d_plus / "rollout_rgbd.h5").is_file()
    assert (d_plus / "actions.jsonl").is_file()
    assert (d_plus / "observations.jsonl").is_file()


def test_ipc_high_concurrency_backlog_burst() -> None:
    class _EchoServer(JsonLineUnixServer):
        def handle_request(self, req: dict) -> dict:
            return {"ok": True, "id": req["id"]}

    with tempfile.TemporaryDirectory(prefix="pa_ipc_", dir="/tmp") as d:
        sock = Path(d) / "echo.sock"
        srv = _EchoServer(sock)
        assert srv.request_queue_size >= 128
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with ThreadPoolExecutor(max_workers=48) as pool:
                replies = list(pool.map(lambda i: unix_json_rpc(sock, {"id": i}), range(96)))
            assert len(replies) == 96
            assert all(r["ok"] and r["id"] == i for i, r in enumerate(replies))
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5)


def test_persistent_worker_pool_reuses_same_domain_and_segregates_domains(tmp_path: Path) -> None:
    stub_root = tmp_path / "stub_pkg"
    (stub_root / "poliact_harness").mkdir(parents=True)
    (stub_root / "poliact_harness" / "__init__.py").write_text("", encoding="utf-8")
    (stub_root / "poliact_harness" / "sim_worker.py").write_text(
        "import json, os, sys\n"
        "print(json.dumps({'ok': True, 'op': 'ready', 'pid': os.getpid()}), flush=True)\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req.get('op') == 'shutdown':\n"
        "        print(json.dumps({'ok': True, 'op': 'shutdown'}), flush=True)\n"
        "        break\n"
        "    print(json.dumps({'ok': True, 'op': req.get('op'), 'pid': os.getpid()}), flush=True)\n",
        encoding="utf-8",
    )

    pool = _PersistentWorkerPool(log_dir=tmp_path / "logs", max_episodes_per_worker=2, max_concurrent_spawns=4)
    try:
        w1 = pool.checkout(
            gpu_id=0, slot_idx=0, domain="original", sim_python=sys.executable,
            harness_src=str(stub_root), benchmark_src=str(stub_root),
            original_overlay_root=str(stub_root), conditioning_video_frames=8, save_video=False,
        )
        pid1 = w1.proc.pid
        pool.checkin(w1)

        # Same slot + same domain -> reuses warm PID.
        w2 = pool.checkout(
            gpu_id=0, slot_idx=0, domain="original", sim_python=sys.executable,
            harness_src=str(stub_root), benchmark_src=str(stub_root),
            original_overlay_root=str(stub_root), conditioning_video_frames=8, save_video=False,
        )
        assert w2.proc.pid == pid1
        pool.checkin(w2)  # reaches max_episodes_per_worker=2 -> cleanly retired.
        w2.proc.wait(timeout=5)
        assert w2.proc.poll() is not None

        # Domain switch cleanly retires old PID and spawns isolated worker for new domain.
        w3 = pool.checkout(
            gpu_id=0, slot_idx=0, domain="original", sim_python=sys.executable,
            harness_src=str(stub_root), benchmark_src=str(stub_root),
            original_overlay_root=str(stub_root), conditioning_video_frames=8, save_video=False,
        )
        pid3 = w3.proc.pid
        assert pid3 != pid1
        pool.checkin(w3)

        w4 = pool.checkout(
            gpu_id=0, slot_idx=0, domain="plus_train", sim_python=sys.executable,
            harness_src=str(stub_root), benchmark_src=str(stub_root),
            original_overlay_root=str(stub_root), conditioning_video_frames=8, save_video=False,
        )
        assert w4.proc.pid != pid3
        w3.proc.wait(timeout=5)
        assert w3.proc.poll() is not None
        pool.checkin(w4)
    finally:
        pool.close_all()
        w4.proc.wait(timeout=5)
        assert w4.proc.poll() is not None
