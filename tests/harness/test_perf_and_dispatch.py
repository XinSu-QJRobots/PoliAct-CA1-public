"""Sandbox environment, ephemeral frame lifetime, evaluator order and offline spec sweeps."""
from dataclasses import replace
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from poliact.contracts import Camera, FrameRef, Observation
from poliact.tracker import EntitySeed, KinematicHistory, QueryResult, TrackerSpec, run_episode_spec_group, sweep_specs_offline
from poliact.tracker.harness import offline_sweep
from poliact_harness import cli, evaluator, policy_driver
from poliact_harness.broker import BrokerSimClient, SimulatorBrokerCore
from poliact_harness.evaluator import FrozenEvaluator, order_eval_work_items
from poliact_harness.freeze import freeze_study
from poliact_harness.ledger import RolloutLedger
from poliact_harness.sandbox import SandboxConfig, build_bwrap_argv
from poliact_harness.sim_backend import SubprocessSimBackend

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENCV_FOR_THREADS_NUM")


def test_sandbox_thread_limits_and_overrides(tmp_path):
    cfg = SandboxConfig(work_dir=tmp_path, python_env=tmp_path, docs_dir=tmp_path,
                        fixtures_dir=tmp_path, sockets_dir=tmp_path)
    for config in (cfg, replace(cfg, env_vars={"MKL_NUM_THREADS": "3"})):
        argv = build_bwrap_argv(config, ["python", "-V"])
        env = {argv[i + 1]: argv[i + 2] for i, arg in enumerate(argv) if arg == "--setenv"}
        assert {k: env[k] for k in _THREAD_VARS} == dict.fromkeys(_THREAD_VARS, "1") | config.env_vars


def _study(study):
    return RolloutLedger.initialize(study, method="test", setting="hybrid", budget=1,
                                    training_episodes={"A": [{"seed": 1, "episode": 0}]},
                                    source_fingerprint={"fingerprint_sha256": "h"})


def test_dispatch_order_and_evaluator(tmp_path):
    tasks, episodes = ["B", "A"], [0, 49, 25, 1]
    expected = [(t, e) for e in (49, 25, 1, 0) for t in tasks]
    assert order_eval_work_items(tasks, [*episodes, 49]) == expected
    assert order_eval_work_items(tasks, episodes, strategy="sequential") == [(t, e) for t in tasks for e in episodes]
    with pytest.raises(ValueError, match="schedule"):
        order_eval_work_items(tasks, episodes, strategy="unknown")
    study = tmp_path / "study"
    _study(study)
    fw = tmp_path / "framework"
    fw.mkdir()
    (fw / "module.py").write_text("pass")
    freeze_study(study, framework_dir=fw, policies_dir=fw, tasks=tasks)
    calls = []

    def run(task, ep, *args):
        calls.append((task, ep))
        return {"success": True}

    ev = FrozenEvaluator(study, output_dir=tmp_path / "out", episode_runner=run)
    assert ev.run(episodes=episodes)["total_episodes"] == len(expected)
    assert calls == expected
    ev.run(episodes=[3, 2], schedule_order="sequential")
    assert calls[len(expected):] == [(t, e) for t in tasks for e in (3, 2)]


@pytest.mark.parametrize("worker_spilled", [False, True])
def test_broker_releases_frames_after_terminal_packet(tmp_path, worker_spilled):
    ipc = tmp_path / "ipc"
    kwargs = dict(instruction="", limit=10, frequency_hz=20, steps=0, terminated=False,
                  truncated=False, success=False, status_str="", failure_reason="", error_message="",
                  robot_calibration={}, session_id="w_example")
    backend = Mock(spec=SubprocessSimBackend) if worker_spilled else Mock()
    backend.configure_mock(**kwargs)
    frames = [{"frame_index": 0, "joint_state": [0] * 7}]
    if worker_spilled:
        directory = ipc / backend.session_id
        directory.mkdir(parents=True)
        np.savez(directory / "frame.npz", joint_state=np.zeros(7))
        frames = [{"npz_relpath": "w_example/frame.npz"}]
    backend.reset_frames.return_value = frames
    backend.step.return_value = frames
    backend.close.return_value = {"success": True, "control_steps": 1}
    core = SimulatorBrokerCore(ledger=Mock(), audit_store=Mock(), workspace_dir=tmp_path,
                               ipc_frames_dir=ipc, public_rollouts_dir=tmp_path / "public",
                               original_rollouts_dir=tmp_path / "original", backend_factory=lambda *args: backend)
    reset = core.reset(domain="original", task="A")
    directory = ipc / (backend.session_id if worker_spilled else reset["session_id"])
    assert list(directory.glob("*.npz" if worker_spilled else "*.bin"))
    other = ipc / "another_session"
    other.mkdir()
    backend.terminated = True
    packet = core.step(reset["session_id"], [0])
    client = BrokerSimClient(ipc_frames_root=ipc)
    assert client.load_frame_arrays(packet["frames"][0])["joint_state"].shape == (7,)
    summary = tmp_path / "public" / packet["published_rollout_relpath"] / "outcome.json"
    assert json.loads(summary.read_text())["success"]
    core.close(reset["session_id"])
    core.close(reset["session_id"])
    backend.close.assert_called_once()
    assert not directory.exists() and other.exists() and summary.is_file()


def test_driver_automatically_closes_after_reading_terminal_frames(tmp_path, monkeypatch):
    policy = tmp_path / "policy.py"
    policy.write_text(
        "def run_episode(sim, reset):\n"
        "    final = sim.step([0])\n"
        "    return {'value': int(sim.load_frame(final['frames'][0])['joint_state'][0])}\n"
    )
    backend = Mock(instruction="", limit=5, frequency_hz=20, steps=1, terminated=False,
                   truncated=False, success=True, status_str="", failure_reason="", error_message="",
                   robot_calibration={})
    frames = [{"joint_state": [42]}]
    backend.reset_frames.return_value = frames
    def finish(action):
        backend.terminated = True
        return frames
    backend.step.side_effect = finish
    backend.close.return_value = {"success": True}
    ipc = tmp_path / "ipc"
    core = SimulatorBrokerCore(ledger=Mock(), audit_store=Mock(), workspace_dir=tmp_path,
                               ipc_frames_dir=ipc, public_rollouts_dir=tmp_path / "public",
                               original_rollouts_dir=tmp_path / "original", backend_factory=lambda *args: backend)
    client = SimpleNamespace(reset=core.reset, step=core.step, close=core.close,
                             load_frame_arrays=BrokerSimClient(ipc_frames_root=ipc).load_frame_arrays)
    monkeypatch.setattr(policy_driver, "BrokerSimClient", lambda *a, **kw: client)
    result = policy_driver.run_single_episode(policy_path=policy, task="A", domain="original")
    assert result["extra"] == {"value": 42} and result["rollout_relpath"]
    assert list(ipc.iterdir()) == []


def test_broker_ready_and_remote_ipc_mount(tmp_path, monkeypatch):
    study = tmp_path / "study"
    _study(study)
    ram = tmp_path / "ram"
    assert cli._broker_ipc_dir(study) == study / "ipc_frames"
    monkeypatch.setattr(cli, "SimulatorBrokerServer", Mock())
    monkeypatch.setattr(cli, "AuditUnixServer", Mock())
    monkeypatch.setattr(cli, "make_subprocess_backend_factory", Mock())
    ready = study / "broker_ready.json"
    seen = {}

    def stop(signum, handler):
        if signum == cli.signal.SIGTERM:
            seen.update(json.loads(ready.read_text()))
            handler(signum, None)

    monkeypatch.setattr(cli.signal, "signal", stop)
    assert cli.main(["broker", "--study-root", str(study), "--sim-python", "python", "--benchmark-src", ".",
                     "--ipc-dir", str(ram)]) == 0
    assert seen["ipc_frames_dir"] == str(ram.resolve()) and ram.is_dir()
    assert not ready.exists()
    captured = []
    def local_backend(*, sandbox_cfg, **kwargs):
        captured.append(sandbox_cfg.ipc_frames_dir)
        return SimpleNamespace(plus_status=lambda task: {"used": 0})

    monkeypatch.setattr(cli, "LocalSandboxBackend", local_backend)
    for root in (ram, tmp_path / "missing"):
        ready.write_text(json.dumps({"ipc_frames_dir": str(root)}))
        monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(b'{"task":"A"}\n')))
        assert cli.main(["remote-op", "--study-root", str(study), "--op", "plus_status"]) == 0
    assert captured == [ram, study / "ipc_frames"]


def test_evaluation_tmp_base_and_cleanup(tmp_path, monkeypatch):
    ram = tmp_path / "ram"
    ram.mkdir()
    policy = tmp_path / "A"
    policy.mkdir()
    (policy / "policy.py").write_text("pass")
    monkeypatch.setattr(evaluator, "SingleTestEpisodeServer", Mock())
    used = []
    def run(cfg, *args, **kwargs):
        used.append(cfg.ipc_frames_dir)
        assert cfg.ipc_frames_dir.is_dir() and cfg.ipc_frames_dir.is_relative_to(ram)
        return SimpleNamespace(stdout="", stderr="", exit_code=0)

    monkeypatch.setattr(evaluator, "exec_in_sandbox", run)
    runner = evaluator.make_sandboxed_test_runner(study_root=tmp_path, runtime_root=tmp_path, python_base=tmp_path,
                bwrap_bin="bwrap", sim_python=tmp_path, harness_src=tmp_path, benchmark_src=tmp_path, tmp_base_dir=ram)
    runner("A", 2, 0, tmp_path, tmp_path, tmp_path)
    assert len(used) == 1 and list(ram.iterdir()) == []


@pytest.mark.parametrize("writable", [True, False])
def test_default_evaluation_tmp_base(tmp_path, monkeypatch, writable):
    policy = tmp_path / "A"
    policy.mkdir()
    (policy / "policy.py").write_text("pass")
    shm = Path("/dev/shm")
    is_dir = Path.is_dir
    monkeypatch.setattr(Path, "is_dir", lambda p: p == shm or is_dir(p))
    monkeypatch.setattr(evaluator.os, "access", lambda path, mode: writable)
    temp = Mock(side_effect=RuntimeError("captured temp base"))
    monkeypatch.setattr(evaluator, "TemporaryDirectory", temp)
    runner = evaluator.make_sandboxed_test_runner(study_root=tmp_path, runtime_root=tmp_path, python_base=tmp_path,
                bwrap_bin="bwrap", sim_python=tmp_path, harness_src=tmp_path, benchmark_src=tmp_path)
    with pytest.raises(RuntimeError, match="captured"):
        runner("A", 0, 0, tmp_path, tmp_path, tmp_path)
    assert Path(temp.call_args.kwargs["dir"]) == (shm if writable else Path("/tmp")).resolve()


def _frames(episode):
    k = np.array([[90, 0, 32], [0, 90, 32], [0, 0, 1]], dtype=float)
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 0.75
    rgb = np.full((64, 64, 3), 180, dtype=np.uint8)
    rgb[26:38, 26:38] = [235, 20, 20]
    depth = np.full((64, 64), 0.75)
    depth[26:38, 26:38] = 0.70
    return [Observation(FrameRef(episode, 0, "execution", i, i * .05, i),
                        {"front": Camera(rgb, depth, k, pose)}, np.array([.45, .45, .40, 0, 0, 0]), np.zeros(7), np.ones(2) * .04)
            for i in range(2)]


def test_offline_sweep_reuses_frame_products(monkeypatch):
    captured = []
    factory = offline_sweep.build_shared_session_manager
    def manager():
        mgr = factory()
        captured.append(mgr)
        return mgr
    monkeypatch.setattr(offline_sweep, "build_shared_session_manager", manager)
    specs = {"first": TrackerSpec(), "second": {"preset": "tabletop_3d"}}
    seed = EntitySeed("item", "object", camera="front", bbox=(25, 25, 39, 39), frame_index=0)
    result = run_episode_spec_group(_frames("trial"), specs, seeds_by_spec=[seed], session_prefix="trial")
    assert len(captured) == 1
    mgr = captured[0]
    assert len(mgr.observations) == 2
    a, b = (s.backend.tracker for s in mgr.sessions.values())
    assert a.cache is b.cache is mgr.shared_cache
    assert a._prev_scene.views["front"].world is b._prev_scene.views["front"].world
    assert a._prev_scene.views["front"]._visuals is b._prev_scene.views["front"]._visuals
    for name in specs:
        row = result[name]
        assert isinstance(row["query"], QueryResult) and row["query"].frame_stamp.index == 1
        assert row["query"].get("item").track_id == "item"
        history = row["history"]["item"]
        assert isinstance(history, KinematicHistory) and len(history.samples) == 2
        assert row["elapsed_s"] > 0


def _check_worker(*args, **kwargs):
    assert all(os.environ.get(key) == "1" for key in _THREAD_VARS)
    return {name: dict(row, worker_pid=os.getpid()) for name, row in run_episode_spec_group(*args, **kwargs).items()}


@pytest.mark.parametrize("grouped", [True, False])
def test_offline_process_sweep_with_seed_closure(grouped, monkeypatch):
    episodes = {e: _frames(e) for e in ("one", "two")}
    specs = {"one": "tabletop_3d", "two": TrackerSpec()}
    bbox = (25, 25, 39, 39)
    def seeds(episode, frames, name, spec):
        return [EntitySeed(f"{episode}-{name}", "object", camera="front", bbox=bbox)]
    sequential = sweep_specs_offline(episodes, specs, seeds_fn=seeds, workers=1, phase_continuity=True)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setattr(offline_sweep, "run_episode_spec_group", _check_worker)
    parallel = sweep_specs_offline(episodes, specs, seeds_fn=seeds, workers=2, group_by_episode=grouped, phase_continuity=True)
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert parallel.keys() == sequential.keys() == {(e, s) for e in episodes for s in specs}
    for (episode, name), row in parallel.items():
        baseline = sequential[episode, name]
        assert row["worker_pid"] != os.getpid()
        assert row["query"].summary == baseline["query"].summary
        tid = f"{episode}-{name}"
        assert row["history"][tid].to_dict() == baseline["history"][tid].to_dict()


def test_offline_sweep_shards_specs_on_spare_cores():
    episodes = {e: _frames(e) for e in ("one", "two")}
    specs = {f"s{i}": TrackerSpec() for i in range(4)}
    seq = sweep_specs_offline(episodes, specs, workers=1, group_by_episode=True)
    par = sweep_specs_offline(episodes, specs, workers=4, group_by_episode=True)
    assert par.keys() == seq.keys()
    for key in seq:
        assert par[key]["query"].summary == seq[key]["query"].summary


def test_flat_binary_ipc_roundtrip_and_batch_switch(tmp_path):
    from poliact_harness.sim_worker import _spill_frames

    ipc = tmp_path / "ipc"
    intr = np.eye(3)
    c2w = np.eye(4)
    batch0 = [
        {
            "frame_index": i,
            "phase": "video_demo" if i == 0 else "execution",
            "control_step": i,
            "joint_state": np.arange(7, dtype=float) + i,
            "eef_state": np.arange(6, dtype=float) * 0.1 + i,
            "gripper_state": np.array([0.04, 0.04]),
            "cameras": {
                "front": {
                    "rgb": np.full((8, 10, 3), i * 17, dtype=np.uint8),
                    "depth_m": np.full((8, 10), 0.5 + 0.05 * i, dtype=np.float32),
                    "intrinsics": intr,
                    "camera_to_world": c2w,
                },
            },
        }
        for i in range(3)
    ]
    descs0 = _spill_frames(ipc / "s1", "s1", 0, batch0)
    descs1 = _spill_frames(ipc / "s1", "s1", 1, [batch0[2]])
    assert len(list((ipc / "s1").glob("*.bin"))) == 2
    client = BrokerSimClient(ipc_frames_root=ipc)
    try:
        for i, desc in enumerate(descs0):
            loaded = client.load_frame_arrays(desc)
            assert np.array_equal(loaded["front_rgb"], batch0[i]["cameras"]["front"]["rgb"])
            assert np.array_equal(loaded["front_depth_m"], batch0[i]["cameras"]["front"]["depth_m"])
            assert np.array_equal(loaded["joint_state"], batch0[i]["joint_state"])
            assert loaded["front_rgb"].flags.writeable
        loaded1 = client.load_frame_arrays(descs1[0])
        assert np.array_equal(loaded1["front_rgb"], batch0[2]["cameras"]["front"]["rgb"])
    finally:
        client.close_ipc()


def test_broker_close_run_and_idle_reaping(tmp_path):
    ipc = tmp_path / "ipc"

    def make_backend(*_args):
        b = Mock(instruction="", limit=10, frequency_hz=20, steps=0, terminated=False,
                 truncated=False, success=False, status_str="", failure_reason="", error_message="",
                 robot_calibration={})
        b.reset_frames.return_value = [{"joint_state": [1.0]}]
        b.close.return_value = {"success": False, "control_steps": 0}
        return b

    core = SimulatorBrokerCore(
        ledger=Mock(), audit_store=Mock(), workspace_dir=tmp_path,
        ipc_frames_dir=ipc, public_rollouts_dir=tmp_path / "public",
        original_rollouts_dir=tmp_path / "original", backend_factory=make_backend,
        session_idle_timeout_s=0.05,
    )
    r1 = core.reset(domain="original", task="A", client_run_id="run_1")
    r2 = core.reset(domain="original", task="A", client_run_id="run_2")
    closed = core.close_run("run_1", error="timeout")
    assert closed["closed_count"] == 1
    assert r1["session_id"] not in core._sessions and r2["session_id"] in core._sessions
    import time
    time.sleep(0.08)
    r3 = core.reset(domain="original", task="A", client_run_id="run_3")
    assert r2["session_id"] not in core._sessions and r3["session_id"] in core._sessions
    core.close_all()


def test_sandbox_cache_dir_mount_optional(tmp_path):
    base = SandboxConfig(work_dir=tmp_path, python_env=tmp_path, docs_dir=tmp_path,
                         fixtures_dir=tmp_path, sockets_dir=tmp_path)
    argv_no = build_bwrap_argv(base, ["python", "-V"])
    assert "/cache/poliact" not in argv_no and "POLIACT_CACHE_DIR" not in argv_no
    cdir = tmp_path / "cache"
    argv_yes = build_bwrap_argv(replace(base, cache_dir=cdir), ["python", "-V"])
    assert "/cache/poliact" in argv_yes and "POLIACT_CACHE_DIR" in argv_yes and cdir.is_dir()


def test_replay_h5_phase_skip_and_disk_cache_equivalence(tmp_path, monkeypatch):
    from poliact.runtime.replay import load_h5_episode
    from poliact_harness.sim_worker import _RolloutRecorder

    intr = np.array([[100.0, 0.0, 8.0], [0.0, 100.0, 8.0], [0.0, 0.0, 1.0]])
    c2w = np.eye(4)
    frames = [
        {
            "phase": "video_demo" if i < 2 else "execution",
            "frame_index": i,
            "control_step": 0 if i < 2 else i - 1,
            "joint_state": np.full(7, float(i)),
            "eef_state": np.full(6, float(i) * 0.1),
            "gripper_state": np.array([0.04, 0.04]),
            "cameras": {
                "front": {
                    "rgb": np.full((16, 16, 3), 20 * i, dtype=np.uint8),
                    "depth_m": np.full((16, 16), 0.4 + 0.05 * i, dtype=np.float32),
                    "intrinsics": intr,
                    "camera_to_world": c2w,
                },
            },
        }
        for i in range(5)
    ]
    rec = _RolloutRecorder(tmp_path / "rec", task="T", domain="plus_train", episode=0)
    rec.open_rgbd(task_goal="test goal", control_freq=20, first_frame=frames[0])
    rec.record_frames(frames)
    rec.record_action(0, np.zeros(8))
    rec.finalize({"success": True, "control_steps": 3})
    h5_path = tmp_path / "rec" / "rollout_rgbd.h5"

    monkeypatch.delenv("POLIACT_CACHE_DIR", raising=False)
    ref_all = load_h5_episode(h5_path, episode=0)
    ref_demo = load_h5_episode(h5_path, episode=0, phase="demonstration")
    ref_exec = load_h5_episode(h5_path, episode=0, phase="execution")
    assert len(ref_all) == 5 and len(ref_demo) == 2 and len(ref_exec) == 3

    cache_root = tmp_path / "cache"
    monkeypatch.setenv("POLIACT_CACHE_DIR", str(cache_root))
    cold = load_h5_episode(h5_path, episode=0, phase="execution")
    warm = load_h5_episode(h5_path, episode=0, phase="execution")
    assert len(list((cache_root / "h5_replay").glob("*.bin"))) == 1
    for a, b, c in zip(ref_exec, cold, warm):
        assert a.ref == b.ref == c.ref
        assert np.array_equal(a.tcp, b.tcp) and np.array_equal(a.tcp, c.tcp)
        assert np.array_equal(a.cameras["front"].rgb, c.cameras["front"].rgb)
        assert np.array_equal(a.cameras["front"].depth_m, c.cameras["front"].depth_m)
        assert c.cameras["front"].rgb.flags.writeable and c.cameras["front"].depth_m.flags.writeable


def test_multiframe_scene_cache_and_lossless_perception_equivalence():
    from poliact.perception.color import hsv
    from poliact.perception.geometry import backproject
    from poliact.tracker.core.scene import FrameContext, SceneCache, freeze_observation
    from poliact.tracker.core.shapes import _sdf_2d, cloud_statistics
    from scipy.spatial.distance import cdist

    # 1. Multi-frame SceneCache reuses frame 0 even after frame 1 is processed when max_frames > 1
    ep = [freeze_observation(f) for f in _frames("mf")]
    spec = TrackerSpec()
    cache = SceneCache(max_frames=16)
    s0 = FrameContext(ep[0], spec, cache)
    _ = FrameContext(ep[1], spec, cache)
    s0_again = FrameContext(ep[0], spec, cache)
    assert s0_again.views["front"].world is s0.views["front"].world

    # 2. backproject exact equivalence across stride=1 and stride=3
    cam = ep[0].cameras["front"]
    pts1, uv1 = backproject(cam, stride=1)
    pts3, uv3 = backproject(cam, stride=3)
    d = cam.depth_m
    grid = np.zeros(d.shape, bool)
    grid[::3, ::3] = True
    v, u = np.nonzero(np.isfinite(d) & (d > 0) & grid)
    ref_pts3 = (np.c_[u, v, np.ones(len(u))] @ np.linalg.inv(cam.intrinsics).T) * d[v, u, None]
    ref_pts3 = ref_pts3 @ cam.camera_to_world[:3, :3].T + cam.camera_to_world[:3, 3]
    assert np.allclose(pts3, ref_pts3, atol=0, rtol=0)
    assert np.array_equal(uv3, np.c_[u, v]) and len(pts1) == d.size

    # 3. hsv exact equivalence
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(20, 20, 3), dtype=np.uint8)
    h, s, v_ch = hsv(rgb)
    a = rgb.astype(float) / 255.0
    hi, lo = a.max(-1), a.min(-1)
    delta = hi - lo
    h_ref = np.zeros_like(hi)
    nz = delta > 1e-8
    for i in range(3):
        m = nz & (a.argmax(-1) == i)
        h_ref[m] = ((a[..., (i + 1) % 3][m] - a[..., (i + 2) % 3][m]) / delta[m] + 2 * i) / 6.0
    assert np.allclose(h, h_ref % 1.0, atol=1e-15, rtol=1e-15)
    assert np.allclose(s, delta / np.maximum(hi, 1e-8), atol=1e-15, rtol=1e-15)
    assert np.array_equal(v_ch, hi)

    # 4. _sdf_2d exact equivalence vs cdist euclidean
    q = rng.normal(size=(40, 2))
    tmpl = rng.normal(size=(32, 2))
    norms = tmpl / np.maximum(np.linalg.norm(tmpl, axis=1, keepdims=True), 1e-9)
    center = np.array([0.1, -0.2])
    sd, nr, nn = _sdf_2d(q, center, tmpl, norms)
    dmat = cdist(q - center, tmpl)
    idx = np.argmin(dmat, axis=1)
    ref_sd = np.where(np.sum((q - center - tmpl[idx]) * norms[idx], axis=1) >= 0.0, 1.0, -1.0) * dmat[np.arange(len(q)), idx]
    assert np.allclose(sd, ref_sd, atol=1e-14, rtol=1e-14)
    assert np.array_equal(nr, tmpl[idx]) and np.array_equal(nn, norms[idx])

    # 5. cloud_statistics sanity
    cloud = rng.normal(size=(120, 3))
    c_mid, sz, med_ext, z0, z1, cov, bnd = cloud_statistics(cloud)
    assert np.allclose(z0, cloud_statistics(cloud)[3], atol=0) and sz.shape == (3,) and cov.shape == (3, 3)


def test_policy_driver_multiprocess_execution(tmp_path):
    from tempfile import TemporaryDirectory
    import threading
    from poliact_harness.broker import SimulatorBrokerServer

    policy = tmp_path / "policy.py"
    policy.write_text(
        "import os\n"
        "def run_episode(sim, reset):\n"
        "    arr = sim.load_frame(reset['frames'][0])\n"
        "    return {'pid': os.getpid(), 'ep': reset['episode'], 'j0': float(arr['joint_state'][0])}\n"
    )

    def make_backend(domain, task, ep, seed, out_dir, action_space):
        b = Mock(instruction="", limit=5, frequency_hz=20, steps=0, terminated=False,
                 truncated=False, success=True, status_str="success", failure_reason="", error_message="",
                 robot_calibration={})
        b.reset_frames.return_value = [{"frame_index": 0, "phase": "execution", "control_step": 0, "joint_state": [float(ep + 10)]}]
        b.close.return_value = {"success": True, "control_steps": 0}
        return b

    ipc = tmp_path / "ipc"
    core = SimulatorBrokerCore(
        ledger=Mock(), audit_store=Mock(), workspace_dir=tmp_path,
        ipc_frames_dir=ipc, public_rollouts_dir=tmp_path / "public",
        original_rollouts_dir=tmp_path / "original", backend_factory=make_backend,
    )
    with TemporaryDirectory(prefix="pa_mp_", dir="/tmp") as sdir:
        sock = Path(sdir) / "sim.sock"
        srv = SimulatorBrokerServer(sock, core)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            import io as _io
            from contextlib import redirect_stdout

            buf = _io.StringIO()
            with redirect_stdout(buf):
                rc = policy_driver.main([
                    "--policy", str(policy), "--task", "A", "--domain", "original",
                    "--episodes", "1,2", "--workers", "2",
                    "--sim-sock", str(sock), "--ipc-frames-root", str(ipc),
                ])
            assert rc == 0
            summary = json.loads(buf.getvalue())
            assert summary["total"] == 2 and summary["successes"] == 2
            pids = {r["extra"]["pid"] for r in summary["results"]}
            assert os.getpid() not in pids
            assert [r["extra"]["j0"] for r in summary["results"]] == [11.0, 12.0]
        finally:
            srv.shutdown()
            srv.server_close()


def test_local_sandbox_reaps_broker_sessions_on_timeout(tmp_path, monkeypatch):
    from poliact_harness import mcp_server
    from poliact_harness.audit_daemon import AuditStore
    from poliact_harness.sandbox import SandboxExecResult

    study = tmp_path / "study"
    ledger = _study(study)
    audit = AuditStore(study / "audit")
    ipc = tmp_path / "ipc"
    work = tmp_path / "work"
    work.mkdir()

    def make_backend(*_args):
        b = Mock(instruction="", limit=10, frequency_hz=20, steps=5, terminated=False,
                 truncated=False, success=False, status_str="ongoing", failure_reason="", error_message="",
                 robot_calibration={})
        b.reset_frames.return_value = [{"joint_state": [1.0]}]
        b.close.return_value = {"success": False, "control_steps": 5, "status": "ongoing"}
        return b

    core = SimulatorBrokerCore(
        ledger=ledger, audit_store=audit, workspace_dir=work,
        ipc_frames_dir=ipc, public_rollouts_dir=study / "public_rollouts",
        original_rollouts_dir=study / "original_rollouts", backend_factory=make_backend,
    )
    cfg = SandboxConfig(work_dir=work, python_env=tmp_path, docs_dir=tmp_path,
                        fixtures_dir=tmp_path, sockets_dir=tmp_path)
    sb = mcp_server.LocalSandboxBackend(sandbox_cfg=cfg, ledger=ledger, audit_store=audit, broker=core, use_bwrap=False)

    def fake_exec(run_cfg, _cmd, **_kwargs):
        # Simulate a policy opening a plus_train session and then hitting timeout before close()
        core.reset(domain="plus_train", task="A", episode=0, client_run_id=run_cfg.env_vars["POLIACT_RUN_ID"])
        return SandboxExecResult(exit_code=124, stdout="", stderr="timeout", duration_s=1.0, timed_out=True)

    monkeypatch.setattr(mcp_server, "exec_in_sandbox", fake_exec)
    out = sb.run_policy(domain="plus_train", task="A", policy_cmd=["python"], episodes=[0], timeout_s=1.0)
    assert out["timed_out"] is True
    assert len(core._sessions) == 0
    import sqlite3
    with sqlite3.connect(str(study / "attempts.sqlite3")) as conn:
        rows = conn.execute("SELECT ended_at, error FROM attempts WHERE task = 'A'").fetchall()
    assert len(rows) == 1 and rows[0][0] is not None and rows[0][1] == "policy_driver_timeout"
    assert (study / "public_rollouts/A/attempt_0001/outcome.json").is_file()


def test_start_all_interleaved_shares_scene_cache_and_matches_sequential():
    from poliact.runtime import EpisodeContext
    import poliact.tracker as pt

    frames = _frames("shared_ep")
    ctx_seq = EpisodeContext.from_replay(frames)
    ctx_seq.trackers.start("vol", spec=pt.load_spec("tabletop_3d"))
    ctx_seq.trackers.start("pln", spec=pt.load_spec("flat_surface_marker"))

    ctx_all = EpisodeContext.from_replay(frames)
    cache = ctx_all.trackers.manager.shared_cache
    sensor_puts = 0
    orig_put = cache.put_frame_sensor

    def _counting_put(key, value):
        nonlocal sensor_puts
        sensor_puts += 1
        return orig_put(key, value)

    cache.put_frame_sensor = _counting_put
    ctx_all.trackers.start_all({"vol": pt.load_spec("tabletop_3d"), "pln": pt.load_spec("flat_surface_marker")})

    # Interleaved replay computes each frame's sensor bundle once across both trackers instead of 2x.
    assert sensor_puts == len(frames)
    for name in ("vol", "pln"):
        assert ctx_all.trackers.query(name).data["result"].summary == ctx_seq.trackers.query(name).data["result"].summary


def test_broker_close_run_reaps_inflight_reset(tmp_path):
    import sqlite3
    import threading
    from poliact_harness.audit_daemon import AuditStore

    study = tmp_path / "study"
    ledger = _study(study)
    audit = AuditStore(study / "audit")
    ipc = tmp_path / "ipc"
    work = tmp_path / "work"
    work.mkdir()

    entered = threading.Event()
    release = threading.Event()

    def slow_backend(*_args):
        entered.set()
        release.wait(timeout=5.0)
        b = Mock(instruction="", limit=10, frequency_hz=20, steps=0, terminated=False,
                 truncated=False, success=False, status_str="incomplete", failure_reason="", error_message="",
                 robot_calibration={})
        b.reset_frames.return_value = [{"joint_state": [1.0]}]
        b.close.return_value = {"success": False, "control_steps": 0, "status": "incomplete"}
        return b

    core = SimulatorBrokerCore(
        ledger=ledger, audit_store=audit, workspace_dir=work,
        ipc_frames_dir=ipc, public_rollouts_dir=study / "public_rollouts",
        original_rollouts_dir=study / "original_rollouts", backend_factory=slow_backend,
    )
    reset_err = []

    def _run_reset():
        try:
            core.reset(domain="plus_train", task="A", episode=0, client_run_id="run_slow")
        except Exception as exc:
            reset_err.append(str(exc))

    t = threading.Thread(target=_run_reset)
    t.start()
    assert entered.wait(timeout=5.0)

    # Trigger close_run while reset is still blocked inside backend_factory!
    def _release_soon():
        import time
        time.sleep(0.05)
        release.set()

    threading.Thread(target=_release_soon).start()
    reaped = core.close_run("run_slow", error="policy_driver_timeout")
    t.join(timeout=5.0)

    assert reaped["waited_inflight"] == 1
    assert reset_err and "aborted during reset" in reset_err[0]
    assert len(core._sessions) == 0
    with sqlite3.connect(str(study / "attempts.sqlite3")) as conn:
        rows = conn.execute("SELECT ended_at, error FROM attempts WHERE task = 'A'").fetchall()
    assert len(rows) == 1 and rows[0][0] is not None and rows[0][1] == "policy_driver_timeout"
    assert ledger.reconcile()["passed"] is True


def test_gpu_slot_pool_domain_affinity_ordering(tmp_path):
    from poliact_harness.sim_backend import GpuSlotPool

    pool = GpuSlotPool(tmp_path / "slots", [0, 1], slots_per_gpu=2)
    # Slots order: (0,0), (1,0), (0,1), (1,1).
    # Avoid (0,0) and prefer (1,1) -> must pick (1,1) first.
    g, s, h1 = pool.acquire_slot(preferred_slots={(1, 1)}, avoid_slots={(0, 0)})
    try:
        assert (g, s) == (1, 1)
        # Next with no preferred, avoid (0,0) -> must pick neutral (1,0), not (0,0).
        g2, s2, h2 = pool.acquire_slot(avoid_slots={(0, 0)})
        try:
            assert (g2, s2) == (1, 0)
        finally:
            pool.release(h2)
    finally:
        pool.release(h1)


def test_offline_workers_env_and_sandbox_caps(tmp_path, monkeypatch):
    from poliact_harness.sandbox import SandboxConfig, build_bwrap_argv

    monkeypatch.setenv("POLIACT_OFFLINE_WORKERS", "20")
    assert offline_sweep._default_offline_workers(128) == 20
    assert offline_sweep._default_offline_workers(8) == 8
    monkeypatch.delenv("POLIACT_OFFLINE_WORKERS", raising=False)
    assert offline_sweep._default_offline_workers(128) == 24

    cfg = SandboxConfig(
        work_dir=tmp_path / "w",
        python_env=tmp_path / "venv",
        docs_dir=tmp_path / "d",
        fixtures_dir=tmp_path / "f",
        sockets_dir=tmp_path / "s",
    )
    argv = build_bwrap_argv(cfg, ["python", "-c", "pass"])
    env_pairs = {argv[i + 1]: argv[i + 2] for i in range(len(argv) - 2) if argv[i] == "--setenv"}
    assert env_pairs["POLIACT_OFFLINE_WORKERS"] == "20"
    assert env_pairs["OPENCV_NUM_THREADS"] == "1"
    assert env_pairs["TORCH_NUM_THREADS"] == "1"

    monkeypatch.setenv("POLIACT_OFFLINE_WORKERS", "8")
    argv_override = build_bwrap_argv(cfg, ["python", "-c", "pass"])
    env_override = {argv_override[i + 1]: argv_override[i + 2] for i in range(len(argv_override) - 2) if argv_override[i] == "--setenv"}
    assert env_override["POLIACT_OFFLINE_WORKERS"] == "8"


def test_offline_workers_forwarded_across_ssh_and_remote_op(tmp_path, monkeypatch):
    import io
    import json
    from types import SimpleNamespace
    from poliact_harness import cli, mcp_server
    from poliact_harness.ledger import RolloutLedger

    # 1) SshRemoteSandboxBackend forwards offline_workers in remote-op payloads (except sync)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.py").write_text("x = 1\n", encoding="utf-8")
    sent: list[tuple[str, dict]] = []

    def fake_run(cmd, *, input, capture_output, timeout, check):
        header = json.loads(input.split(b"\n", 1)[0].decode("utf-8"))
        op = cmd[-1].split("--op ")[-1]
        sent.append((op, header))
        return SimpleNamespace(returncode=0, stdout=json.dumps({"ok": True}).encode("utf-8"), stderr=b"")

    monkeypatch.setattr(mcp_server.subprocess, "run", fake_run)
    ssh_backend = mcp_server.SshRemoteSandboxBackend(
        mcp_server.RemoteSshConfig(
            host="127.0.0.1",
            port=22,
            user="tester",
            remote_python="/opt/py",
            remote_study_root="/srv/study",
            local_workspace=ws,
            audit_root=tmp_path / "audit",
            control_path=tmp_path / "ctl",
            offline_workers=8,
        )
    )
    ssh_backend.exec_cmd("BinFill", ["/opt/poliact-env/bin/python", "-c", "pass"])
    ssh_backend.run_policy(domain="original", task="BinFill", policy_cmd=["/opt/poliact-env/bin/python", "-m", "poliact_harness.policy_driver"])
    by_op = {op: hdr for op, hdr in sent}
    assert "offline_workers" not in by_op["sync"]
    assert by_op["exec"]["offline_workers"] == 8
    assert by_op["run_policy"]["offline_workers"] == 8

    # 2) remote-op applies payload.offline_workers into SandboxConfig.env_vars
    study = tmp_path / "study"
    RolloutLedger.initialize(
        study,
        method="Test",
        setting="hybrid",
        budget=10,
        training_episodes={"BinFill": [{"episode": 0, "seed": 1}]},
        source_fingerprint={"fingerprint_sha256": "0" * 64, "files": {}},
    )
    captured_cfgs = []

    class FakeLocalBackend:
        def __init__(self, *, sandbox_cfg, ledger, audit_store, use_bwrap):
            captured_cfgs.append(sandbox_cfg)

        def exec_cmd(self, task, command, timeout_s=300.0):
            return {"ok": True, "task": task}

    monkeypatch.setattr(cli, "LocalSandboxBackend", FakeLocalBackend)
    req = json.dumps({"task": "BinFill", "command": ["echo", "hi"], "offline_workers": 8}).encode("utf-8") + b"\n"
    monkeypatch.setattr(cli.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(req)))
    assert cli.main(["remote-op", "--study-root", str(study), "--op", "exec"]) == 0
    assert captured_cfgs[-1].env_vars == {"POLIACT_OFFLINE_WORKERS": "8"}

    # Reject invalid offline_workers values
    for bad in (0, -2, True):
        with pytest.raises(ValueError):
            cli._parse_offline_workers(bad)

    # 3) sandbox-cli config + env fallback in ssh and local modes
    captured_ssh = []

    class FakeSshBackend:
        def __init__(self, cfg):
            captured_ssh.append(cfg)

        def plus_status(self, task):
            return {"task": task, "used": 0}

    monkeypatch.setattr(cli, "SshRemoteSandboxBackend", FakeSshBackend)
    ssh_cfg_path = tmp_path / "bridge_ssh.json"
    ssh_cfg_path.write_text(json.dumps({
        "mode": "ssh",
        "ssh_host": "127.0.0.1",
        "ssh_port": 22,
        "ssh_user": "tester",
        "remote_python": "/opt/py",
        "remote_study_root": "/srv/study",
        "workspace": str(ws),
        "audit_root": str(tmp_path / "audit"),
        "control_path": str(tmp_path / "ctl"),
        "offline_workers": 8,
    }), encoding="utf-8")
    assert cli.main(["sandbox-cli", "--config", str(ssh_cfg_path), "--task", "BinFill", "plus-status"]) == 0
    assert captured_ssh[-1].offline_workers == 8

    # Env fallback when bridge config omits offline_workers
    ssh_cfg_env = tmp_path / "bridge_ssh_env.json"
    ssh_cfg_env.write_text(json.dumps({
        "mode": "ssh",
        "ssh_host": "127.0.0.1",
        "ssh_port": 22,
        "ssh_user": "tester",
        "remote_python": "/opt/py",
        "remote_study_root": "/srv/study",
        "workspace": str(ws),
        "audit_root": str(tmp_path / "audit"),
        "control_path": str(tmp_path / "ctl"),
    }), encoding="utf-8")
    monkeypatch.setenv("POLIACT_OFFLINE_WORKERS", "6")
    assert cli.main(["sandbox-cli", "--config", str(ssh_cfg_env), "--task", "BinFill", "plus-status"]) == 0
    assert captured_ssh[-1].offline_workers == 6

    # Local mode bridge config offline_workers -> SandboxConfig.env_vars
    local_cfg_path = tmp_path / "bridge_local.json"
    local_cfg_path.write_text(json.dumps({
        "mode": "local",
        "study_root": str(study),
        "workspace": str(ws),
        "audit_root": str(tmp_path / "audit"),
        "offline_workers": 7,
    }), encoding="utf-8")
    monkeypatch.setattr(FakeLocalBackend, "plus_status", lambda self, task: {"task": task, "used": 0}, raising=False)
    assert cli.main(["sandbox-cli", "--config", str(local_cfg_path), "--task", "BinFill", "plus-status"]) == 0
    assert captured_cfgs[-1].env_vars == {"POLIACT_OFFLINE_WORKERS": "7"}





