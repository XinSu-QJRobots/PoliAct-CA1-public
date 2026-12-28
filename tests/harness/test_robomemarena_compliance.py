"""CPU contract checks for the training worker, policy boundary and official adapter."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import h5py
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from poliact_harness import cli, policy_driver
from poliact_harness.audit_daemon import AuditStore
from poliact_harness.broker import BrokerSimClient, SimulatorBrokerCore, SimulatorBrokerServer
from poliact_harness.code_audit import record_code_audit
from poliact_harness.ledger import RolloutLedger
from poliact_harness.mcp_server import LocalSandboxBackend, SandboxMcpServer
from poliact_harness.robomemarena import calibration as cal
from poliact_harness.robomemarena import worker
from poliact_harness.robomemarena.adapter import BasePolicyAdapter, build_adapter
from poliact_harness.robomemarena.backend import make_robomemarena_backend_factory
from poliact_harness.robomemarena.sanitize import ALLOWED_RAW_OBS_KEYS, assert_obs_clean, sanitize_raw_obs
from poliact_harness.robomemarena.tasks import (
    HOLDOUT_TEST_SEEDS, SUITES, TASK_METADATA, TRAIN_DOMAIN, TRAIN_SEEDS, assert_train_seed, resolve_task_by_prompt,
)
from poliact_harness.robomemarena.worker import Episode, StageTracker
from poliact_harness.sandbox import DEFAULT_FORBIDDEN_MOUNT_TOKENS, SandboxConfig, run_preflight_probe
from poliact_harness.sim_backend import GpuSlotPool

TASK = "T01_CookiesTomatoBasket"
PROMPT = TASK_METADATA[TASK]["prompt"]
ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = {"object-state", "cookies_1_pos", "cookies_1_quat", "cookies_1_to_robot0_eef_pos",
             "cookies_1_to_robot0_eef_quat", "_raw_obs", "env.sim", "agentview_depth", "robot0_eye_in_hand_depth",
             "agentview_segmentation", "robot0_other_pos", "eef_pos", "base_0_rgb", "unknown"}


def observation():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    image[-1, :, 0] = 50
    resized = np.zeros((256, 256, 3), dtype=np.uint8)
    resized[0, :, 1] = 70
    return {
        **dict.fromkeys(FORBIDDEN, object()),
        "agentview_image": image, "robot0_eye_in_hand_image": image + 1,
        "observation/image": resized, "observation/wrist_image": resized + 2,
        "robot0_eef_pos": np.array([0.1, -0.2, 0.6]),
        "robot0_eef_quat": np.array([0., 0., 0., 1.]),
        "robot0_joint_pos": np.arange(7), "robot0_gripper_qpos": np.array([0.02, -0.025]),
    }


def test_registry_matches_guides_and_official_prompts(monkeypatch):
    guides = ROOT / "prompts/task_guides/robomemarena"
    slugs = tuple(p.stem.removeprefix("TASK_GUIDE_") for p in sorted(guides.glob("TASK_GUIDE_*.md")))
    assert len(TASK_METADATA) == 26 and tuple(TASK_METADATA) == slugs == SUITES["all"]
    assert SUITES["pilot4"] == (TASK, "T04_ButterNonEmptyDrawer", "T07_PourSauceFrypanTwice", "T25_ButterCreamPlate")
    assert [len(SUITES[k]) for k in ("sequence", "occlusion", "counting", "transfer")] == [4, 11, 7, 4]
    # SHA-256 of eval_common.TASK_PROMPTS in numeric order, newline separated.
    prompts = "\n".join(meta["prompt"] for meta in TASK_METADATA.values())
    assert hashlib.sha256(prompts.encode()).hexdigest() == "cfc32eb3ad3dcca5df30050957ed170a85c26cd0bc82331ead9124e946beeb81"
    for i, (task, meta) in enumerate(TASK_METADATA.items(), 1):
        assert (meta["task_id"], meta["task_key"], meta["max_steps"], meta["num_steps_wait"]) == (i, f"task{i}", 2500, 10)
        assert task in SUITES[meta["suite"]]
        assert meta["counting_pour"] == (i in {6, 7, 8, 9, 10, 15, 16, 22})
        prompt = meta["prompt"]
        assert resolve_task_by_prompt(prompt) == task
        assert resolve_task_by_prompt(" \n " + prompt.upper().replace(" ", "   ").rstrip(".") + "!!") == task
    with pytest.raises(KeyError):
        resolve_task_by_prompt("pick")
    monkeypatch.setitem(TASK_METADATA, "duplicate", TASK_METADATA[TASK])
    with pytest.raises(KeyError):
        resolve_task_by_prompt(PROMPT)


def test_allowlist_never_reads_privileged_values():
    class Guard(dict):
        def __getitem__(self, key):
            assert key not in FORBIDDEN
            return super().__getitem__(key)

    expected = {"agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat",
                "robot0_gripper_qpos", "robot0_gripper_qvel", "robot0_joint_pos", "robot0_joint_pos_cos",
                "robot0_joint_pos_sin", "robot0_joint_vel", "robot0_proprio-state", "observation/image",
                "observation/wrist_image", "observation/state", "prompt"}
    assert ALLOWED_RAW_OBS_KEYS == expected
    obs = Guard(dict.fromkeys(expected | FORBIDDEN, 1))
    clean = sanitize_raw_obs(obs)
    assert clean is not obs and clean == dict.fromkeys(expected, 1)
    assert_obs_clean(clean)
    for key in FORBIDDEN:
        with pytest.raises(PermissionError):
            assert_obs_clean({**clean, key: None})
    cal.extract_calibrated_frame(Guard(observation()), frame_index=0, control_step=0)


def test_seed_firewall_at_reset_and_reservation(tmp_path):
    assert TRAIN_SEEDS == tuple(range(100, 150))
    assert HOLDOUT_TEST_SEEDS == tuple(range(50, 100))
    env = Mock()
    for seed in (-1, 0, 49, *HOLDOUT_TEST_SEEDS):
        with pytest.raises(PermissionError):
            assert_train_seed(seed)
        with pytest.raises(PermissionError):
            Episode(env, None).reset(task=TASK, episode=0, seed=seed, action_space="ee_pose", domain=TRAIN_DOMAIN,
                                     output_dir=str(tmp_path), ipc_frames_dir=str(tmp_path))
    env._get_env_class.assert_not_called()
    assert [assert_train_seed(x) for x in TRAIN_SEEDS] == list(TRAIN_SEEDS)
    kwargs = dict(method="test", setting="hybrid", tasks=[TASK], benchmark="robomemarena",
                  source_fingerprint={"fingerprint_sha256": "sha"})
    for budget in (-1, 51):
        with pytest.raises(ValueError):
            RolloutLedger.initialize(tmp_path, budget=budget, **kwargs)
    with pytest.raises(ValueError):
        RolloutLedger.initialize(tmp_path, budget=20, **{**kwargs, "tasks": ["BinFill"]})
    with pytest.raises(PermissionError):
        RolloutLedger.initialize(tmp_path, budget=50, training_episodes={TASK: [{"episode": 0, "seed": 99}]}, **kwargs)
    ledger = RolloutLedger.initialize(tmp_path, budget=50, **kwargs)
    with pytest.raises(PermissionError):
        ledger.reserve(TASK, seed=50, policy_revision="revision")
    study = json.loads(ledger.study_json_path.read_text())
    study["training_episodes"][TASK][0]["seed"] = 99
    ledger.study_json_path.write_text(json.dumps(study))
    with pytest.raises(PermissionError):
        ledger.reserve(TASK, episode=0, policy_revision="revision")
    assert ledger.total_attempts() == 0


@pytest.mark.parametrize("fovy", [45., 75.])
def test_exact_intrinsics(fovy):
    f = 240 / np.tan(np.deg2rad(fovy / 2))
    np.testing.assert_allclose(cal.pinhole_intrinsics(480, 640, fovy), [[f, 0, 320], [0, f, 240], [0, 0, 1]])
    np.testing.assert_allclose(cal.pinhole_intrinsics(256, 256, fovy),
                               [[f * 256/640, 0, 128], [0, f * 256/480, 128], [0, 0, 1]])


def test_exact_camera_and_site_geometry():
    front = cal.agentview_camera_to_world()
    np.testing.assert_allclose(front[:3, :3].T @ front[:3, :3], np.eye(3), atol=1e-15)
    assert np.linalg.det(front[:3, :3]) == pytest.approx(1)
    np.testing.assert_allclose(front[:3, 3], [1.2879197620252157, 0., 1.6155250360558634])
    obs = observation()
    pos, site, tcp = cal.eef_pose_from_obs(obs)
    np.testing.assert_array_equal(site, [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(tcp, np.r_[pos, 0., 0., -np.pi/2])
    wrist = cal.wrist_camera_to_world(obs)
    np.testing.assert_allclose(wrist[:3, 3], pos + [0.05, 0, -0.097])
    moving = Rotation.from_euler("xyz", [.3, -.4, .8])
    transform = np.eye(4)
    transform[:3, :3] = moving.as_matrix()
    transform[:3, 3] = [.8, -.2, .1]
    obs.update(robot0_eef_quat=moving.as_quat(), robot0_eef_pos=moving.apply(pos) + transform[:3, 3])
    np.testing.assert_allclose(cal.wrist_camera_to_world(obs), transform @ wrist, atol=1e-15)
    np.testing.assert_allclose(cal.eef_pose_from_obs(obs)[1], moving.as_matrix() @ site)


@pytest.mark.parametrize("native", [True, False])
def test_rgb_frame(native):
    raw = observation()
    frame = cal.extract_calibrated_frame(raw, frame_index=5, control_step=3, prefer_native_res=native)
    assert frame["frame_index"] == 5 and frame["control_step"] == 3
    assert frame["extra"]["image_shape_hw"] == ([480, 640] if native else [256, 256])
    assert frame["extra"]["raw_gripper_qpos"] == [0.02, -0.025]
    np.testing.assert_array_equal(frame["gripper_state"], [.02, .025])
    np.testing.assert_array_equal(frame["joint_state"], np.arange(7))
    for name, key, resized, fovy in (("front", "agentview_image", "observation/image", 45.),
                                     ("wrist", "robot0_eye_in_hand_image", "observation/wrist_image", 75.)):
        cam = frame["cameras"][name]
        assert set(cam) == {"rgb", "intrinsics", "camera_to_world"} and cam["rgb"].dtype == np.uint8
        np.testing.assert_array_equal(cam["rgb"], raw[key][::-1] if native else raw[resized])
        np.testing.assert_allclose(cam["intrinsics"], cal.pinhole_intrinsics(*cam["rgb"].shape[:2], fovy))
    del raw["agentview_image"]
    assert cal.extract_calibrated_frame(raw, frame_index=0, control_step=0)["extra"]["image_shape_hw"] == [256, 256]


@pytest.mark.parametrize("grip,prev,expected", [(1, 1, -1), (-1, -1, 1), (0, 1, 1), (.249, -1, -1), (.25, 1, -.25)])
def test_world_osc_error_and_grip(grip, prev, expected):
    current = Rotation.from_euler("xyz", [.7, -.6, .4])
    desired = Rotation.from_rotvec([-.25, .1, .7]) * current
    pose = np.r_[.025, -.2, 0., desired.as_euler("xyz"), grip]
    action, sign = cal.poliact_ee_pose_to_osc(pose, np.zeros(3), current.as_matrix(), prev_robosuite_grip=prev)
    delta, sign2 = cal.poliact_osc_delta_to_osc([.5, -4, 0, -.5, .2, 1.4, grip], prev_robosuite_grip=prev)
    assert sign == sign2 == expected and action.dtype == delta.dtype == np.float32
    np.testing.assert_allclose(action, [.5, -1, 0, -.5, .2, 1, expected])
    np.testing.assert_allclose(delta, action)
    with pytest.raises(ValueError):
        cal.poliact_osc_delta_to_osc([np.nan] * 7)


def test_official_adapter_closed_loop_and_reset(tmp_path):
    policies = tmp_path / "frozen/policies"
    policy = policies / TASK
    policy.mkdir(parents=True)
    (policy / "helper.py").write_text("counter = 0\n")
    (policy / "policy.py").write_text("""
from . import helper
from poliact.runtime.context import EpisodeContext
import numpy as np
ACTION_SPACE = "ee_pose"

def check(data):
    if isinstance(data, dict):
        for key, value in data.items():
            assert key not in ("object-state", "_raw_obs", "env.sim", "cookies_1_pos", "cookies_1_quat")
            assert "to_robot0_eef" not in key and "depth" not in key
            check(value)
    if isinstance(data, (list, tuple)):
        for value in data:
            check(value)

def run_episode(sim, reset_packet):
    assert helper.counter == 0 and sim.control_step == 0
    helper.counter += 1
    assert sim.task == "T01_CookiesTomatoBasket" and sim.limit == 2500 and sim.frequency_hz == 20
    check(reset_packet)
    check(sim.observe())
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    assert ctx.current.cameras["front"].depth_m is None
    assert ctx.current.cameras["front"].rgb[0,0,0] == 50
    assert ctx.current.extra["raw_gripper_qpos"] == [0.02, -0.025]
    sim.step(np.r_[ctx.current.tcp, 0])
    packet = sim.observe()
    check(packet)
    assert packet["control_step"] == 1
    assert sim.load_frame(packet["frames"][0])["front_rgb"][0,0,0] == 60
    sim.step(np.r_[ctx.current.tcp, -1])
""")
    adapter = build_adapter(frozen_study_root=tmp_path, step_timeout_s=3)
    assert isinstance(adapter, BasePolicyAdapter)
    try:
        for _ in range(2):
            adapter.reset()
            raw = observation()
            for tick, grip in enumerate((-1., 1., 1., 1.)):
                raw["agentview_image"][-1, 0, 0] = 50 + 10*tick
                adapter.observe(raw, PROMPT, 256)
                output = adapter.infer_actions(raw, PROMPT, 256)
                assert output.dtype == np.float32 and output.shape == (1, 7)
                np.testing.assert_allclose(output[0], [0]*6 + [grip], atol=1e-6)
                assert adapter._finished == (tick >= 2)
        adapter.reset()
        adapter.infer_actions(observation(), PROMPT, 256)
        old = adapter._thread
        adapter.reset()
        assert not old.is_alive() and adapter._steps == 0 and not adapter._finished
        with pytest.raises(KeyError):
            adapter.infer_actions(observation(), "unrecognized", 256)
    finally:
        adapter.close()
    with pytest.raises(FileNotFoundError):
        build_adapter(frozen_study_root=tmp_path / "missing")


def test_explicit_policy_delta_and_exception(tmp_path):
    path = tmp_path / "policy.py"
    path.write_text("""ACTION_SPACE = 'osc_delta'
def run_episode(sim, packet):
    sim.step([2, -3, 0, 0, 0, 0, -1])
    raise ValueError("policy raised")
""")
    adapter = build_adapter(policy_path=path, prefer_native_res=False)
    try:
        np.testing.assert_array_equal(adapter.infer_actions(observation(), "anything", 256),
                                      [[1, -1, 0, 0, 0, 0, 1]])
        with pytest.raises(ValueError, match="policy raised"):
            adapter.infer_actions(observation(), "anything", 256)
    finally:
        adapter.close()


def _stages(names, *, extra_at=None, optional=()):
    def passing(done):
        return [ok for key, ok in done.items() if key not in optional]

    def specs(tid):
        return [SimpleNamespace(name=name, check_fn=lambda env, state, start: env) for name in names]

    return SimpleNamespace(
        _task_specs=specs,
        _build_initial_state=lambda env: {"step_idx": 0},
        _update_state=lambda obs, state: state.update(step_idx=state["step_idx"] + 1),
        _is_counting_pour_task=lambda tid: tid in (7, 22),
        _extra_pour_check=lambda tid: lambda env, state, start: state["step_idx"] - start == extra_at,
        _stage_success_from_stage_done=lambda tid, done: all(passing(done)),
        _stage_score_pct=lambda tid, done: 100. * sum(passing(done)) / len(passing(done)),
    )


@pytest.mark.parametrize("extra_at", [None, 1, 30, 31])
def test_counting_deadline_inclusive_and_csr_independent(extra_at):
    api = _stages(["01_Pour_One", "02_Pour_Two"], extra_at=extra_at)
    tracker = StageTracker(api, 7, True)
    assert not tracker.update(True, {}, 10)
    assert not tracker.update(True, {}, 11)
    assert tracker.outcome()["failure_reason"] == "monitor_incomplete"
    for t in range(12, 42):
        if tracker.update(True, {}, t):
            break
        assert tracker.outcome()["failure_reason"] == "monitor_incomplete"
    bad = extra_at in (1, 30)
    result = tracker.outcome()
    assert result["pour_1_step"] == 10 and result["pour_2_step"] == 11
    assert result["extra_pour_detected"] is bad and result["success"] is not bad
    assert result["tsr"] == (0 if bad else 100) and result["csr"] == result["score"] == 100
    assert result["failure_reason"] == ("extra_pour" if bad else None)
    assert t == (12 if extra_at == 1 else 41)


def test_t22_continuous_monitor_optional_close_and_post_goal():
    api = _stages(["01_Pour_Two", "02_Place", "03_Close"], optional=["03_Close"], extra_at=35)
    for tid in (7, 22):
        tracker = StageTracker(api, tid, True)
        assert not tracker.update(True, {}, 10)
        for t in range(11, 45):
            assert not tracker.update(False, {}, t)
        assert tracker.update(True, {}, 45)
        result = tracker.outcome()
        assert result["csr"] == 100 and not result["stage_done"]["03_Close"]
        assert result["extra_monitor_end_step"] == 40 and result["extra_pour_detected"] == (tid == 22)
    for tid in (1, 2):
        tracker = StageTracker(_stages(["stage_a", "stage_b"]), tid, True)
        assert not tracker.update(True, {}, 10)
        assert tracker.outcome()["csr"] == (100 if tid == 1 else 50)
        for t in range(11, 210):
            assert not tracker.update(True, {}, t)
        assert tracker.update(True, {}, 210) == (tid == 1)
        if tid == 2:
            assert tracker.update(True, {}, 211)


@pytest.fixture
def study(tmp_path):
    root = tmp_path / "study"
    assert cli.main(["robomemarena-prepare", "--study-root", str(root), "--benchmark-root", str(tmp_path),
                     "--suite", "pilot4", "--budget", "20", "--method", "PoliAct-CA1"]) == 0
    return root


def test_prepare_and_attest_empty_demos(study):
    ledger = RolloutLedger(study)
    assert ledger.verify_binding()["benchmark"] == json.loads(ledger.study_json_path.read_text())["benchmark"] == "robomemarena"
    materials = study / "materials"
    for task in SUITES["pilot4"]:
        status = ledger.status(task)
        assert status["budget"] == 20 and status["instance_ids"] == list(range(50))
        assert status["training_seeds"] == list(TRAIN_SEEDS)
        assert not list((materials / "demos" / task).iterdir())
    for folder in ("docs", "fixtures"):
        manifest = json.loads((materials / folder / f"{folder}_manifest.json").read_text())
        for name, entry in manifest.items():
            path = materials / folder / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"]
            assert path.stat().st_mode & 0o777 == 0o444
    assert set(json.loads((materials / "docs/tasks.json").read_text())) == set(SUITES["pilot4"])
    rules = ROOT / "prompts/robomemarena/PUBLIC_RULES.md"
    assert (materials / "docs/ROBOMEMARENA_PUBLIC_RULES.md").read_bytes() == rules.read_bytes()
    np.testing.assert_allclose(json.loads((materials / "fixtures/calibration.json").read_text())["front_intrinsics"],
                               cal.pinhole_intrinsics(480, 640, 45))
    checks = run_preflight_probe(docs_dir=materials / "docs", demos_dir=materials / "demos" / TASK,
                                 verify_h5_contents=True, require_no_network=False)["checks"]
    assert checks["public_docs_verified"] and checks["demos_clean"] and checks["demos_checked"] == 0
    assert {"ref_robomemarena", "evaluation_benchmark", "task2_26_reference_stage", ".bddl"} <= set(DEFAULT_FORBIDDEN_MOUNT_TOKENS)


def test_broker_driver_terminal_frame_and_publication(study):
    ledger = RolloutLedger(study)
    ws = study / "workspaces" / TASK
    ws.mkdir(parents=True)
    policy = ws / "policy.py"
    policy.write_text("""ACTION_SPACE = "osc_delta"
def run_episode(sim, reset):
    assert "depth_m" not in sim.load_frame(reset["frames"][0])
    last = sim.step([0]*7)
    assert "front_depth_m" not in sim.load_frame(last["frames"][0])
    assert last["frames"][0]["extra"]["raw_gripper_qpos"] == [.02, -.025]
    assert sim.close()["outcome"]["csr"] == 75.0
""")
    outcome = dict(success=False, control_steps=1, csr=75., score=75., tsr=0., failure_reason="incomplete_stage")

    def factory(domain, task, episode, seed, output_dir, action_space):
        assert (domain, task, episode, seed, action_space) == (TRAIN_DOMAIN, TASK, 2, 102, "osc_delta")
        assert ledger.status(task)["used"] == 1
        backend = Mock(limit=2500, instruction=PROMPT, robot_calibration={}, steps=0, terminated=False,
                       truncated=False, success=False, status_str="running", error_message="", failure_reason="",
                       frequency_hz=20)
        frame = cal.extract_calibrated_frame(observation(), frame_index=0, control_step=0)
        frame["cameras"]["front"]["depth_m"] = None
        backend.reset_frames.return_value = [frame]

        def step(action):
            backend.steps = 1
            backend.terminated = True
            return [dict(frame, control_step=1, frame_index=1)]

        backend.step.side_effect = step
        backend.close.return_value = outcome
        for name in ("rollout.mp4", "rollout_rgb.h5", "actions.jsonl", "observations.jsonl"):
            (output_dir / name).write_bytes(b"fixture")
        return backend

    ipc = study / "ipc"
    core = SimulatorBrokerCore(ledger=ledger, audit_store=AuditStore(study / "audit"), workspace_dir=ws,
                               ipc_frames_dir=ipc, public_rollouts_dir=study / "public", original_rollouts_dir=study / "orig",
                               backend_factory=factory)
    with pytest.raises(PermissionError):
        core.reset(domain=TRAIN_DOMAIN, task=TASK, seed=99, action_space="ee_pose")
    for domain, action in [("original", "ee_pose"), ("plus_train", "ee_pose"), (TRAIN_DOMAIN, "waypoint")]:
        with pytest.raises(ValueError):
            core.reset(domain=domain, task=TASK, episode=2, action_space=action)
    assert ledger.total_attempts() == 0
    with TemporaryDirectory(dir="/tmp") as d:
        sock = Path(d) / "sim.sock"
        server = SimulatorBrokerServer(sock, core)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            result = policy_driver.run_single_episode(policy_path=policy, domain=TRAIN_DOMAIN, task=TASK,
                                                      episode=2, sim_sock=str(sock), ipc_frames_root=str(ipc))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
    assert result["error"] is None and result["outcome"] == outcome and result["control_steps"] == 1
    assert ledger.reconcile()["passed"] and ledger.status(TASK)["remaining"] == 19
    assert not list(ipc.iterdir())
    public = study / "public" / result["rollout_relpath"]
    assert {p.name for p in public.iterdir()} == {"outcome.json", "actions.jsonl", "observations.jsonl",
                                                  "rollout_rgb.h5", "rollout.mp4"}
    assert all(p.stat().st_mode & 0o777 == 0o444 for p in public.iterdir())


def test_cli_and_mcp_require_bwrap_and_current_stage1(study, monkeypatch, capsys):
    ws = study / "workspaces" / TASK
    policy = ws / "policies" / TASK
    policy.mkdir(parents=True)
    entry = policy / "policy.py"
    entry.write_text("pass")
    cfg = study / "bridge.json"
    cfg.write_text(json.dumps(dict(mode="local", study_root=str(study), workspace=str(ws), require_code_audit_gate=False)))
    command = ["sandbox-cli", "--config", str(cfg), "--task", TASK]
    capsys.readouterr()
    assert cli.main(command + ["sim-status"]) == 0
    assert json.loads(capsys.readouterr().out)["benchmark"] == "robomemarena"
    run = command + ["run-sim", "--policy", f"policies/{TASK}", "--episodes", "0"]
    args = dict(task=TASK, policy_dir=policy, auditor_id="auditor")
    cfg_sandbox = SandboxConfig(work_dir=ws, python_env=ws, docs_dir=ws, fixtures_dir=ws, sockets_dir=ws)
    backend = LocalSandboxBackend(sandbox_cfg=cfg_sandbox, ledger=RolloutLedger(study),
                                  audit_store=AuditStore(study / "audit"), use_bwrap=False)
    with pytest.raises(PermissionError, match="bwrap"):
        backend.run_policy(domain=TRAIN_DOMAIN, task=TASK, policy_cmd=[])
    mcp = SandboxMcpServer(backend)
    assert mcp.dispatch_tool("sim_status", {"task": TASK})["used"] == 0
    mocked = Mock(return_value={"ok": True})
    monkeypatch.setattr(LocalSandboxBackend, "run_policy", mocked)
    for stage, verdict in [("stage2_pre_freeze", "PASS"), ("stage1_pre_plus", "REJECT")]:
        record_code_audit(study / "audit", stage=stage, verdict=verdict, **args)
        assert cli.main(run) == 2
        assert json.loads(capsys.readouterr().out)["blocked_by"] == "code_audit_gate"
    mocked.assert_not_called()
    record_code_audit(study / "audit", stage="stage1_pre_plus", verdict="PASS", **args)
    assert cli.main(run) == 0 and mocked.call_args.kwargs["domain"] == TRAIN_DOMAIN
    backend.use_bwrap = True
    mcp.dispatch_tool("run_sim", {"task": TASK, "policy_cmd": ["python"], "episodes": [0]})
    assert mocked.call_args.kwargs["domain"] == TRAIN_DOMAIN
    entry.write_text("x=1")
    assert cli.main(run) == 2


def test_broker_cli_setup(study, monkeypatch):
    monkeypatch.setattr(cli, "SimulatorBrokerServer", Mock())
    monkeypatch.setattr(cli, "AuditUnixServer", Mock())
    factory = Mock()
    monkeypatch.setattr(cli, "make_robomemarena_backend_factory", factory)
    monkeypatch.setattr(cli.signal, "signal", lambda sig, handler: handler(sig, None))
    ipc = study / "shm"
    assert cli.main(["robomemarena-broker", "--study-root", str(study), "--benchmark-root", str(study.parent),
                     "--sim-python", sys.executable, "--gpus", "0-3", "--slots-per-gpu", "4",
                     "--ipc-frames-dir", str(ipc), "--no-video"]) == 0
    options = factory.call_args.kwargs
    assert len(options["gpu_pool"].slots) == 16 and options["ipc_frames_dir"] == ipc and not options["save_video"]
    factory.return_value.close_all.assert_called_once()
    with pytest.raises(ValueError, match="mismatch"):
        cli.main(["broker", "--study-root", str(study), "--benchmark-src", ".", "--sim-python", sys.executable])


def test_persistent_worker_rpc_egl_and_artifacts(tmp_path):
    """Run the real worker and backend with CPU-only replacements for the evaluator imports."""
    scripts = tmp_path / "evaluation_benchmark/scripts"
    scripts.mkdir(parents=True)
    (scripts / "eval_tasks2_26.py").write_text("""
import os, sys, json
from pathlib import Path
count = 0
def _patch_env_resolution():
    global count
    count += 1
    assert count == 1
    os.write(1, b'native constructor warning\\n')
    assert os.environ["CUDA_VISIBLE_DEVICES"] == os.environ["MUJOCO_EGL_DEVICE_ID"] == "3"
    assert os.environ["MUJOCO_GL"] == os.environ["PYOPENGL_PLATFORM"] == "egl"
    base = Path(__file__).parents[1] / "libero_fork"
    assert str(base) in sys.path[:2]
    cfg = json.loads((Path(os.environ["LIBERO_CONFIG_PATH"]) / "config.yaml").read_text())
    assert cfg["benchmark_root"] == str(base / "libero")
""")
    (scripts / "eval_common.py").write_text("""
import numpy as np
LIBERO_DUMMY_ACTION = [0.] * 6 + [-1.]
def _resolve_bddl_path(tid):
    assert tid == 1
    return "task1"
def _get_env_class():
    return Env
class Env:
    def __init__(self, **kw):
        print("robosuite warning")
        assert kw == dict(camera_depths=False, ignore_done=True, reward_shaping=True, control_freq=20,
                          initialization_noise=None, bddl_file_name="task1")
    def seed(self, seed):
        assert seed >= 100 and np.random.get_state()[1][0] == seed
    def reset(self):
        self.steps = 0
        return {}
    def step(self, action):
        self.steps += 1
        if self.steps <= 10:
            assert action == LIBERO_DUMMY_ACTION
        else:
            assert np.allclose(action, [0.5, 0., 0., 0., 0., 0., 1.], atol=1e-6)
        rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        rgb[-1] = [17, 25, self.steps]
        return {"agentview_image": rgb, "robot0_eye_in_hand_image": rgb+1,
                "robot0_joint_pos": np.arange(7), "robot0_eef_pos": [0., 0., 0.],
                "robot0_eef_quat": [0., 0., 0., 1.], "robot0_gripper_qpos": [.01, -.02],
                "_raw_obs": object(), "object-state": object(), "cookies_1_pos": [9., 9., 9.]}, 0., self.steps == 11, {}
    def close(self): pass
""")
    (scripts / "task2_26_reference_stage.py").write_text("""
from types import SimpleNamespace
def _task_specs(i):
    return [SimpleNamespace(name="one", check_fn=lambda env, state, start: state["step_idx"] == 1)]
def _build_initial_state(env):
    assert env.steps == 10
    return dict(step_idx=0)
def _update_state(obs, state):
    state["step_idx"] += 1
def _is_counting_pour_task(i): return False
def _extra_pour_check(i): return None
def _stage_success_from_stage_done(i, done): return all(done.values())
def _stage_score_pct(i, done): return 100. * all(done.values())
""")
    ipc = tmp_path / "ipc"
    factory = make_robomemarena_backend_factory(
        sim_python=Path(sys.executable), benchmark_root=tmp_path, ipc_frames_dir=ipc,
        gpu_pool=GpuSlotPool(tmp_path / "slots", [3]), save_video=True,
    )
    reader = BrokerSimClient(ipc_frames_root=ipc)
    try:
        with pytest.raises(PermissionError):
            factory(TRAIN_DOMAIN, TASK, 0, 99, tmp_path, "osc_delta")
        for i, space in enumerate(("ee_pose", "osc_delta")):
            output = tmp_path / f"attempt_{i}"
            backend = factory(TRAIN_DOMAIN, TASK, i, 100+i, output, space)
            try:
                if i == 0:
                    proc = backend.proc
                else:
                    assert backend.proc is proc
                assert backend.instruction == PROMPT and backend.limit == 2500
                initial = backend.reset_frames()[0]
                assert backend.observe()[0] == initial
                assert initial["control_step"] == 0
                assert set(initial["arrays"]) == {"front_rgb", "wrist_rgb", "joint_state", "eef_state", "gripper_state"}
                np.testing.assert_array_equal(reader.load_frame_arrays(initial)["front_rgb"][0, 0], [17, 25, 10])
                action = [.025, 0, 0, 0, 0, -np.pi/2, -1] if i == 0 else [.5, 0, 0, 0, 0, 0, -1]
                last = backend.step(action)[0]
                assert backend.terminated and backend.success and last["control_step"] == 1
            finally:
                outcome = backend.close()
            assert outcome["success"] and outcome["score"] == outcome["csr"] == outcome["tsr"] == 100.
            assert outcome["control_steps"] == 1 and outcome["seed"] == 100+i and outcome["task"] == TASK
            assert json.loads((output / "outcome.json").read_text()) == outcome
            assert (output / "rollout.mp4").stat().st_size > 0
            assert json.loads((output / "actions.jsonl").read_text())["osc"][-1] == 1
            logs = (output / "observations.jsonl").read_text()
            assert len(logs.splitlines()) == 2 and not any(key in logs for key in FORBIDDEN)
            with h5py.File(output / "rollout_rgb.h5") as h5:
                keys = []
                h5.visit(keys.append)
                assert not any("depth" in key or any(bad in key for bad in FORBIDDEN) for key in keys)
                np.testing.assert_array_equal(h5["episode_0/timestep_1/obs/front_rgb"][0, 0], [17, 25, 11])
                assert h5["episode_0/setup/wrist_camera_intrinsic"].shape == (3, 3)
    finally:
        reader.close_ipc()
        factory.close_all()
    assert proc.poll() == 0


def test_freeze_uses_only_stage2_and_loads_official_policy(tmp_path):
    from poliact_harness.freeze import FreezeIntegrityError, freeze_study, verify_frozen_study
    from poliact_harness.ledger import StudyFrozenError

    root = tmp_path / "study"
    ledger = RolloutLedger.initialize(root, method="test", benchmark="robomemarena", setting="hybrid",
                                      budget=0, tasks=[TASK], source_fingerprint={"fingerprint_sha256": "sha"})
    framework = tmp_path / "framework"
    framework.mkdir()
    (framework / "module.py").write_text("pass")
    task_dir = tmp_path / "policies" / TASK
    task_dir.mkdir(parents=True)
    (task_dir / "policy.py").write_text("def run_episode(sim, reset_packet):\n    return {}\n")
    kwargs = dict(framework_dir=framework, policies_dir=task_dir.parent)
    audit = dict(task=TASK, policy_dir=task_dir, auditor_id="assigned-reviewer")
    record_code_audit(root / "audit", stage="STAGE1", verdict="PASS", **audit)
    with pytest.raises(FreezeIntegrityError):
        freeze_study(root, **kwargs)
    record_code_audit(root / "audit", stage="stage2_pre_freeze", verdict="PASS", **audit)
    record_code_audit(root / "audit", stage="stage2_pre_freeze", verdict="REJECT", **audit)
    with pytest.raises(FreezeIntegrityError):
        freeze_study(root, **kwargs)
    record_code_audit(root / "audit", stage="STAGE2", verdict="PASS", **audit)
    assert freeze_study(root, **kwargs)["tasks"] == [TASK]
    assert verify_frozen_study(root)["verified"]
    with pytest.raises(StudyFrozenError):
        ledger.reserve(TASK, policy_revision="after-freeze")
    adapter = build_adapter(frozen_study_root=root)
    try:
        out = adapter.infer_actions(observation(), PROMPT, 256)
        np.testing.assert_array_equal(out, [[0, 0, 0, 0, 0, 0, -1]])
    finally:
        adapter.close()


def test_offline_scripts_cannot_spend_starts(study, monkeypatch):
    from poliact_harness import mcp_server

    ws = study / "workspace"
    ws.mkdir()
    cfg = SandboxConfig(work_dir=ws, python_env=ws, docs_dir=ws, fixtures_dir=ws,
                        sockets_dir=study / "sockets", ipc_frames_dir=study / "ipc")
    backend = LocalSandboxBackend(sandbox_cfg=cfg, ledger=RolloutLedger(study),
                                  audit_store=AuditStore(study / "audit"))
    call = Mock(return_value=Mock(exit_code=0))
    monkeypatch.setattr(mcp_server, "exec_in_sandbox", call)
    backend.exec_cmd(TASK, ["python", "_offline.py"])
    offline = call.call_args.args[0]
    assert offline.sockets_dir != cfg.sockets_dir and not list(offline.sockets_dir.iterdir())
    assert offline.ipc_frames_dir is None and call.call_args.kwargs["use_bwrap"]
    assert backend.ledger.total_attempts() == 0


@pytest.fixture
def recording(tmp_path):
    obs = observation()
    obs["agentview_image"] = np.full((24, 32, 3), [180, 40, 20], np.uint8)
    obs["robot0_eye_in_hand_image"] = np.full((24, 32, 3), [10, 30, 210], np.uint8)
    ec = Mock()
    ec._get_env_class.return_value.return_value.step.return_value = obs, 0., False, {}
    ep = Episode(ec, _stages(["one"]))
    opts = dict(task=TASK, episode=0, seed=100, action_space="osc_delta", domain=TRAIN_DOMAIN,
                output_dir=str(tmp_path / "public_rollouts" / TASK / "attempt"), ipc_frames_dir=str(tmp_path / "ipc"))
    with ep.resources:
        yield ep, obs, opts


def test_media_writer_overlap_snapshots_and_formats(recording, monkeypatch):
    ep, obs, opts = recording
    started, resume = threading.Event(), threading.Event()
    write = worker._MediaWriter._write

    def hold(writer, *args):
        assert threading.current_thread() is writer.thread
        started.set()
        assert resume.wait(5)
        write(writer, *args)

    monkeypatch.setattr(worker._MediaWriter, "_write", hold)
    expected, published = [], []

    def extract(raw, **kwargs):
        expected.append(cal.extract_calibrated_frame(raw, **kwargs))
        published.append(cal.extract_calibrated_frame(raw, **kwargs))
        return published[-1]

    monkeypatch.setattr(worker, "extract_calibrated_frame", extract)
    try:
        ep.reset(**opts)
        assert started.wait(5) and ep.writer.queue.maxsize == 64
        obs["agentview_image"][:] = [20, 200, 60]
        obs["robot0_joint_pos"] += 1
        assert ep.step([0.] * 7)["control_step"] == 1
        for frame in published:
            for cam in frame["cameras"].values():
                for array in cam.values():
                    array.fill(0)
            for key in ("joint_state", "eef_state", "gripper_state"):
                frame[key].fill(0)
            frame["extra"]["raw_gripper_qpos"].clear()
    finally:
        resume.set()
    ep.close()
    assert not ep.writer.thread.is_alive() and not ep.video.isOpened() and not ep.h5.id.valid
    with h5py.File(ep.output / "rollout_rgb.h5") as h5:
        assert set(h5) == {"episode_0"}
        group = h5["episode_0"]
        assert set(group) == {"setup", "timestep_0", "timestep_1"}
        setup = group["setup"]
        assert set(setup) == {"task_goal", "control_freq", "front_camera_intrinsic", "wrist_camera_intrinsic"}
        assert setup["task_goal"].asstr()[()] == PROMPT and setup["control_freq"][()] == 20
        for i, frame in enumerate(expected):
            tick = group[f"timestep_{i}"]
            assert set(tick) == {"obs"}
            data = tick["obs"]
            assert set(data) == {"front_rgb", "wrist_rgb", "front_camera_extrinsic", "wrist_camera_extrinsic",
                                 "eef_state", "gripper_state", "joint_state", "raw_gripper_qpos"}
            for key, cam in frame["cameras"].items():
                np.testing.assert_array_equal(setup[key + "_camera_intrinsic"], cam["intrinsics"])
                np.testing.assert_array_equal(data[key + "_camera_extrinsic"], np.linalg.inv(cam["camera_to_world"])[:3])
                assert data[key + "_rgb"].compression == "lzf"
                np.testing.assert_array_equal(data[key + "_rgb"], cam["rgb"])
            for key in ("eef_state", "gripper_state", "joint_state"):
                np.testing.assert_array_equal(data[key], frame[key])
            np.testing.assert_array_equal(data["raw_gripper_qpos"], frame["extra"]["raw_gripper_qpos"])
    video = cv2.VideoCapture(str(ep.output / "rollout.mp4"))
    try:
        assert video.get(cv2.CAP_PROP_FPS) == 20 and video.get(cv2.CAP_PROP_FRAME_COUNT) == 2
        for frame in expected:
            ok, bgr = video.read()
            assert ok and bgr.shape == (24, 64, 3)
            rgb = np.concatenate([frame["cameras"][key]["rgb"] for key in ("front", "wrist")], axis=1)
            np.testing.assert_allclose(bgr[:, :, ::-1], rgb, atol=8)  # mp4v is lossy
        assert not video.read()[0]
    finally:
        video.release()


@pytest.mark.parametrize("publish_again", [True, False])
def test_media_writer_failure_drains_full_queue(recording, monkeypatch, publish_again):
    ep, obs, opts = recording
    started, resume = threading.Event(), threading.Event()

    def fail(*args):
        started.set()
        assert resume.wait(5)
        raise OSError("media write failed")

    monkeypatch.setattr(worker._MediaWriter, "_write", fail)
    try:
        ep.reset(**opts)
        assert started.wait(5)
        frame = cal.extract_calibrated_frame(obs, frame_index=1, control_step=1)
        for _ in range(64):
            ep.writer.submit(frame)
        assert ep.writer.queue.full()
    finally:
        resume.set()
    # A slot can only become available once the blocked write has failed.
    if publish_again:
        with pytest.raises(OSError, match="media write failed"):
            ep.step([0.] * 7)
    with pytest.raises(OSError, match="media write failed"):
        ep.close()
    assert not ep.writer.thread.is_alive() and not ep.video.isOpened() and not ep.h5.id.valid
    ep.env.close.assert_called_once()


@pytest.mark.parametrize("fail_at", [0, 1])
def test_media_writer_teardown_on_partial_publish(recording, monkeypatch, fail_at):
    ep, _, opts = recording
    save_batch = worker._save_frame_batch

    def interrupt(ipc, sid, step, frames):
        if step == fail_at:
            raise OSError("IPC failed")
        return save_batch(ipc, sid, step, frames)

    monkeypatch.setattr(worker, "_save_frame_batch", interrupt)
    with pytest.raises(OSError, match="IPC failed"), ep.resources:
        ep.reset(**opts, save_video=False)
        ep.step([0.] * 7)
    assert not ep.writer.thread.is_alive() and not ep.h5.id.valid
    ep.env.close.assert_called_once()
    with h5py.File(ep.output / "rollout_rgb.h5") as h5:
        assert f"episode_0/timestep_{fail_at}/obs/front_rgb" in h5


@pytest.fixture
def frame_backend(tmp_path, recording):
    ep, obs, opts = recording
    ep.reset(**opts)
    obs["agentview_image"][:] = [20, 200, 60]
    ep.step([0.] * 7)
    ep.close()
    cfg = SandboxConfig(work_dir=tmp_path / "ws", python_env=tmp_path, docs_dir=tmp_path / "docs",
                        fixtures_dir=tmp_path, sockets_dir=tmp_path, rollouts_dir=ep.output.parent)
    return LocalSandboxBackend(sandbox_cfg=cfg, ledger=RolloutLedger(tmp_path), audit_store=AuditStore(tmp_path / "audit"))


def test_fetch_frame_png_and_bounds(frame_backend):
    backend = frame_backend
    rel = f"{TASK}/attempt/rollout.mp4"
    result = backend.fetch_frame(TASK, "rollouts", rel, 1)
    png = base64.b64decode(result.pop("png_b64"), validate=True)
    assert result == dict(ok=True, frame_count=2, offset=1, bytes=len(png))
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and not backend.cache_dir.exists()
    video = cv2.VideoCapture(str(backend.sandbox_cfg.rollouts_dir / "attempt/rollout.mp4"))
    try:
        assert video.grab()
        np.testing.assert_array_equal(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR), video.read()[1])
    finally:
        video.release()
    event = json.loads(backend.audit_store.events_path.read_text())
    assert event["event"] == "fetch_frame"
    assert event["payload"] == dict(task=TASK, source="rollouts", rel_path=rel, frame_count=2, offset=1, bytes=len(png))
    assert backend.fetch_frame(TASK, "rollouts", "attempt/rollout.mp4", 2) == dict(
        ok=False, error="no_frame", frame_count=2, offset=2)


def test_fetch_frame_scope_and_offset(frame_backend, monkeypatch):
    backend = frame_backend
    root = backend.sandbox_cfg.rollouts_dir
    rel = "attempt/rollout.mp4"
    (root / "link.mp4").symlink_to(root / rel)
    (root / "linked").symlink_to(root / "attempt", target_is_directory=True)
    (root / "outside.mp4").symlink_to(root.parent / "other.mp4")
    for path in ("../other.mp4", str(root / rel), "link.mp4", "linked/rollout.mp4", "outside.mp4",
                 "attempt/observations.jsonl", "attempt/rollout_rgb.h5"):
        with pytest.raises(PermissionError):
            backend.fetch_frame(TASK, "rollouts", path, 0)
    for source, path in (("unknown", rel), ("rollouts", "missing.mp4")):
        with pytest.raises(FileNotFoundError):
            backend.fetch_frame(TASK, source, path, 0)
    for offset in (True, -1, 1.5, "0"):
        with pytest.raises(ValueError):
            backend.fetch_frame(TASK, "rollouts", rel, offset)
    monkeypatch.setattr("poliact_harness.mcp_server.MAX_FETCH_BYTES", 1)
    with pytest.raises(ValueError, match="fetch cap"):
        backend.fetch_frame(TASK, "rollouts", rel, 0)


def test_fetch_frame_ssh_cli_roundtrip(frame_backend, tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "bridge.json"
    cfg.write_text(json.dumps(dict(mode="ssh", ssh_host="unused", ssh_port=22, ssh_user="user", remote_python="python",
                                   remote_study_root=str(tmp_path), workspace=str(tmp_path / "ws"),
                                   audit_root=str(tmp_path / "local"), control_path=str(tmp_path / "socket"))))

    def loopback(self, op, payload):
        assert op == "fetch_frame" and payload == dict(task=TASK, source="rollouts", rel_path="attempt/rollout.mp4",
                                                      offset=offset)
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(payload).encode())))
        assert cli.main(["remote-op", "--study-root", str(tmp_path), "--op", op]) == 0
        return json.loads(capsys.readouterr().out)

    monkeypatch.setattr(cli.SshRemoteSandboxBackend, "_remote_call", loopback)
    for offset in (1, 99):
        assert cli.main(["sandbox-cli", "--config", str(cfg), "--task", TASK, "fetch-frame", "--source", "rollouts",
                         "--rel-path", "attempt/rollout.mp4", "--offset", str(offset)]) == 0
        assert json.loads(capsys.readouterr().out) == frame_backend.fetch_frame(TASK, "rollouts", "attempt/rollout.mp4", offset)


def test_fetch_frame_corrupt_mp4_and_cli_missing_file(frame_backend, tmp_path, monkeypatch, capsys):
    root = frame_backend.sandbox_cfg.rollouts_dir
    (root / "corrupt").mkdir(parents=True)
    (root / "corrupt/rollout.mp4").write_bytes(b"")
    assert frame_backend.fetch_frame(TASK, "rollouts", "corrupt/rollout.mp4", 0) == dict(
        ok=False, error="no_frame", frame_count=0, offset=0)

    cfg = tmp_path / "bridge_missing.json"
    cfg.write_text(json.dumps(dict(mode="ssh", ssh_host="unused", ssh_port=22, ssh_user="user", remote_python="python",
                                   remote_study_root=str(tmp_path), workspace=str(tmp_path / "ws"),
                                   audit_root=str(tmp_path / "local"), control_path=str(tmp_path / "socket"))))

    def loopback(self, op, payload):
        monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(json.dumps(payload).encode())))
        assert cli.main(["remote-op", "--study-root", str(tmp_path), "--op", op]) == 0
        return json.loads(capsys.readouterr().out)

    monkeypatch.setattr(cli.SshRemoteSandboxBackend, "_remote_call", loopback)
    assert cli.main(["sandbox-cli", "--config", str(cfg), "--task", TASK, "fetch-frame", "--source", "rollouts",
                     "--rel-path", "missing/rollout.mp4", "--offset", "0"]) == 0
    assert json.loads(capsys.readouterr().out) == dict(ok=False, error="not_found", offset=0)


def test_media_writer_none_field_and_idempotent_close(recording):
    ep, obs, _ = recording
    writer = worker._MediaWriter(Mock(), None, PROMPT)
    frame = cal.extract_calibrated_frame(obs, frame_index=0, control_step=0)
    frame_with_none = {**frame, "cameras": {k: {**v, "depth_m": None} for k, v in frame["cameras"].items()}}
    writer.submit(frame_with_none)
    writer.close()
    assert not writer.thread.is_alive() and writer.queue.empty()
    writer.close()
    assert writer.queue.empty()
    with pytest.raises(RuntimeError, match="closed"):
        writer.submit(frame)
