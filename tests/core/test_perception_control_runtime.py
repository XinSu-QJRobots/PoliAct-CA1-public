"""Unit and integration tests for perception, control, visualization, and runtime (sim.sock + H5)."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from typing import Any

import h5py
import numpy as np
import pytest

from poliact.contracts import ActionRejected, Camera, Detection, FrameRef, NeedObservation, Observation
from poliact.control import (
    DurationModel,
    Judgment,
    MotionModel,
    follow_path,
    grasp,
    inspect_workspace,
    place,
    press_contact,
)
from poliact.perception import (
    Perception,
    assess_depth_visibility,
    backproject,
    color_mask,
    color_name,
    planar_similarity,
    project,
    rectangular_clearance,
    rim_geometry,
    timed_path_targets,
    top_down,
)
from poliact.runtime import EpisodeContext, annotate_candidates, build_filmstrip, list_h5_episodes, load_h5_episode
from poliact_harness.audit_daemon import AuditStore
from poliact_harness.broker import BrokerSimClient, SimulatorBrokerCore, SimulatorBrokerServer, StepRejectedError
from poliact_harness.ledger import RolloutLedger
from poliact_harness.policy_driver import EpisodeClient


def _make_cam(z_table: float = 0.0, cam_z: float = 0.8) -> Camera:
    intr = np.array([[180.0, 0.0, 32.0], [0.0, 180.0, 32.0], [0.0, 0.0, 1.0]], dtype=float)
    c2w = np.eye(4, dtype=float)
    c2w[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    c2w[:3, 3] = [0.0, 0.0, cam_z]
    rgb = np.full((64, 64, 3), (200, 200, 200), dtype=np.uint8)
    depth = np.full((64, 64), cam_z - z_table, dtype=float)
    # Place a small red cube centered at (0, 0), height 0.04
    rgb[26:38, 26:38] = (230, 30, 30)
    depth[26:38, 26:38] = cam_z - (z_table + 0.04)
    return Camera(rgb=rgb, depth_m=depth, intrinsics=intr, camera_to_world=c2w)


def _make_obs(step: int, tcp_xyz: tuple[float, float, float], finger: float = 0.04, phase: str = "execution") -> Observation:
    cam = _make_cam()
    ref = FrameRef("ep", 0, phase, step, step * 0.05, step if phase == "execution" else 0, step)
    return Observation(
        ref=ref,
        cameras={"front": cam, "wrist": cam},
        tcp=np.r_[tcp_xyz, top_down()],
        joints=np.zeros(7),
        fingers_m=np.array([finger, finger]),
        goal="press the red button",
        max_steps=300,
        control_dt=0.05,
    )


def test_perception_color_geometry_aperture_and_tool() -> None:
    assert color_name([240, 20, 20]) == "red"
    assert color_name([20, 220, 40]) == "green"
    assert color_name([20, 40, 230]) == "blue"
    obs = _make_obs(0, (0.0, 0.0, 0.30))
    mask = color_mask(obs.cameras["front"].rgb, "red")
    assert int(mask.sum()) == 12 * 12

    pts, _ = backproject(obs.cameras["front"], mask)
    uv, z = project(obs.cameras["front"], pts[:4])
    assert np.all(z > 0) and np.all(np.isfinite(uv))

    perc = Perception()
    dets = perc.detect(obs)
    assert any(d.color == "red" for d in dets)
    vis = assess_depth_visibility(obs, [[0.0, 0.0, 0.02], [0.006, 0.0, 0.02], [-0.006, 0.0, 0.02]])
    assert vis["state"] == "occluded"  # cube top at z=0.04 blocks z=0.02

    # Open receptacle rim + rectangular clearance (positive and negative)
    xs = np.linspace(-0.06, 0.06, 25)
    rim_pts = []
    for v in xs:
        rim_pts.extend([[v, -0.05, 0.08], [v, 0.05, 0.08], [-0.06, v * 0.8, 0.08], [0.06, v * 0.8, 0.08]])
    interior = [[x, y, 0.01] for x in np.linspace(-0.02, 0.02, 5) for y in np.linspace(-0.02, 0.02, 5)]
    g = rim_geometry(np.array(rim_pts + interior))
    small_body = np.array([[x, y, 0.02] for x in np.linspace(-0.015, 0.015, 4) for y in np.linspace(-0.015, 0.015, 4)])
    large_body = np.array([[x, y, 0.02] for x in np.linspace(-0.08, 0.08, 4) for y in np.linspace(-0.08, 0.08, 4)])
    assert rectangular_clearance(g, small_body)["accepted"] is True
    assert rectangular_clearance(g, large_body)["accepted"] is False

    # Planar similarity & timed path resampling
    src = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]])
    theta = 0.4
    rot = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    dst = 1.2 * (src @ rot) + np.array([0.05, -0.03])
    sim = planar_similarity(src, dst)
    assert abs(sim["scale"] - 1.2) < 1e-4
    resampled = timed_path_targets([[0.0, 0.0], [0.1, 0.2]], [0.0, 0.2], 0.05)
    assert resampled.shape == (4, 2)


def test_motion_model_and_judgment_validators() -> None:
    # Linear motion
    lin = MotionModel(kind="auto")
    for i in range(10):
        t = i * 0.1
        lin.add(t, [0.1 * t, 0.0, 0.02])
    pred, unc = lin.predict(1.2)
    assert np.allclose(pred, [0.12, 0.0, 0.02], atol=1e-3)
    assert unc < 0.01

    # Periodic motion
    per = MotionModel(kind="auto", period_bounds=(0.5, 4.0))
    for i in range(40):
        t = i * 0.1
        per.add(t, [0.05 * np.sin(2 * np.pi * t / 2.0), 0.0, 0.02])
    assert per.fit["kind"] == "periodic"
    assert abs(per.fit["period"] - 2.0) < 0.08

    # Duration model & Judgment
    dur = DurationModel()
    assert dur.estimate([0, 0, 0], [0.1, 0, 0]) > 0.25
    j = Judgment()
    o0 = _make_obs(0, (0.0, 0.0, 0.05), finger=0.015)
    o1 = _make_obs(1, (0.0, 0.0, 0.12), finger=0.015)
    d0 = Detection(o0.ref, [0.0, 0.0, 0.02], [0.04, 0.04, 0.04], [220, 20, 20], "red")
    d1 = Detection(o1.ref, [0.0, 0.0, 0.09], [0.04, 0.04, 0.04], [220, 20, 20], "red")
    assert j.held(o0, o1, d0, d1).accepted is True
    # Stationary object must NOT pass held()
    assert j.held(o0, o1, d0, Detection(o1.ref, [0.0, 0.0, 0.02], [0.04, 0.04, 0.04], [220, 20, 20], "red")).accepted is False


def test_runtime_render_helpers() -> None:
    obs0 = _make_obs(0, (0.0, 0.0, 0.30))
    annotated = annotate_candidates(obs0.cameras["front"].rgb, [{"bbox": [24, 24, 40, 40], "label": "c0"}])
    assert annotated.size == (64, 64)
    strip = build_filmstrip([obs0], view="front", columns=1, tile=64)
    assert strip.size == (64, 86)


def test_runtime_context_over_broker_and_ik_recovery(tmp_path: Path) -> None:
    """End-to-end test of EpisodeContext.from_sandbox over sim.sock including IK rejection recovery and primitives."""
    study = tmp_path / "study"
    ledger = RolloutLedger.initialize(
        study,
        method="PoliAct-CA1",
        setting="hybrid",
        budget=10,
        training_episodes={"PickHighlight": [{"episode": 0, "seed": 1}]},
        source_fingerprint={"fingerprint_sha256": "abc123", "file_count": 1, "files": {}},
    )
    audit = AuditStore(study / "audit")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "policy.py").write_text("x = 1\n", encoding="utf-8")

    class _FakeKinematicBackend:
        def __init__(self, domain: str, task: str, episode: int, seed: int, output_dir: Path, action_space: str) -> None:
            self.instruction = "press button then pick cube"
            self.limit = 200
            self.frequency_hz = 20
            self.steps = 0
            self.terminated = False
            self.truncated = False
            self.success = False
            self.status_str = ""
            self.failure_reason = ""
            self.error_message = ""
            self.robot_calibration = {}
            self.tcp = np.r_[[0.0, 0.0, 0.25], top_down()]
            self.finger = 0.04
            self.reject_large_once = True

        def _frame(self, phase: str, idx: int) -> dict[str, Any]:
            cam = _make_cam()
            return {
                "frame_index": idx,
                "phase": phase,
                "control_step": self.steps,
                "joint_state": [0.0] * 7,
                "eef_state": self.tcp.tolist(),
                "gripper_state": [self.finger, self.finger],
                "cameras": {
                    "front": {"rgb": cam.rgb, "depth_m": cam.depth_m, "intrinsics": cam.intrinsics, "camera_to_world": cam.camera_to_world},
                    "wrist": {"rgb": cam.rgb, "depth_m": cam.depth_m, "intrinsics": cam.intrinsics, "camera_to_world": cam.camera_to_world},
                },
            }

        def reset_frames(self) -> list[dict[str, Any]]:
            return [self._frame("video_demo", 0), self._frame("execution", 1)]

        def observe(self) -> list[dict[str, Any]]:
            return [self._frame("execution", self.steps + 1)]

        def step(self, action: list[float]) -> list[dict[str, Any]]:
            arr = np.asarray(action, float)
            # Trigger a certified pre-execution IK rejection once for a large step (> 0.02m)
            if self.reject_large_once and float(np.linalg.norm(arr[:3] - self.tcp[:3])) > 0.02:
                self.reject_large_once = False
                raise StepRejectedError("ACTION_REJECTED: simulated IK limit")
            self.tcp = arr[:6].copy()
            grip = float(arr[-1])
            if grip < -0.5:
                self.finger = 0.015
            elif grip > 0.5:
                self.finger = 0.04
            self.steps += 1
            return [self._frame("execution", self.steps + 1)]

        def close(self, *, error: str | None = None) -> dict[str, Any]:
            return {"success": self.success, "control_steps": self.steps, "error": error}

    core = SimulatorBrokerCore(
        ledger=ledger,
        audit_store=audit,
        workspace_dir=ws,
        ipc_frames_dir=tmp_path / "ipc",
        public_rollouts_dir=tmp_path / "pub",
        original_rollouts_dir=tmp_path / "orig",
        backend_factory=_FakeKinematicBackend,
    )
    with TemporaryDirectory(prefix="pa_sim_", dir="/tmp") as sock_dir:
        sim_sock = Path(sock_dir) / "sim.sock"
        srv = SimulatorBrokerServer(sim_sock, core)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            client = BrokerSimClient(sim_sock, ipc_frames_root=tmp_path / "ipc")
            reset_pkt = client.reset(task="PickHighlight", domain="original", episode=0, action_space="joint_servo")
            ep_client = EpisodeClient(client, reset_pkt["session_id"], reset_pkt)
            ctx = EpisodeContext.from_sandbox(ep_client, reset_pkt, None)

            assert len(ctx.demo_frames) == 1
            assert len(ctx.exec_frames) == 1
            assert ctx.current is not None

            # Enable IK step reduction recovery & test large move triggers backoff without failing
            ctx.enable_motion_recovery(max_backoffs=3)
            ctx.move([0.05, 0.0, 0.25], gripper=1, max_step_m=0.04)
            assert any(rec.get("kind") == "cartesian_step_reduced" for rec in ctx.trace)

            # Test press_contact + once-latch protection
            btn = {"id": "btn_0", "xyz": [0.02, 0.0, 0.04], "top_z": 0.05, "size": [0.03, 0.03, 0.02]}
            pr = press_contact(ctx, btn, hover_m=0.03, overtravel_m=0.01, retreat_m=0.05, max_ticks=80)
            assert pr.verified
            with pytest.raises(NeedObservation, match="already attempted"):
                press_contact(ctx, btn, hover_m=0.03, overtravel_m=0.01, retreat_m=0.05)

            # Test grasp + place + follow_path + inspect_workspace
            cube = {"id": "cube_0", "xyz": [0.0, 0.0, 0.02], "top_z": 0.04, "bottom_z": 0.0, "size": [0.04, 0.04, 0.04]}
            gr = grasp(ctx, cube, hover_m=0.05, lift_m=0.06, close_ticks=2)
            assert gr.verified and ctx.held is not None
            pl = place(ctx, {"id": "dst", "xyz": [0.06, 0.0, 0.0], "top_z": 0.0, "size": [0.05, 0.05, 0.01]}, hover_m=0.04, retreat_m=0.05, release_ticks=2, settle_ticks=2)
            assert pl.verified and ctx.held is None

            fp = follow_path(ctx, [[0.03, 0.0, 0.20], [0.0, 0.0, 0.22]], gripper=1)
            assert fp.verified and fp.data["waypoints_completed"] == 2

            iw = inspect_workspace(ctx, settle_ticks=2)
            assert iw.verified
            ep_client.close()
        finally:
            srv.shutdown()
            srv.server_close()


def test_offline_h5_replay_loader(tmp_path: Path) -> None:
    """Verify load_h5_episode loads sanitized Plus HDF5 frames into calibrated Observations."""
    h5_path = tmp_path / "record_dataset_Sample.h5"
    cam = _make_cam()
    ext = np.linalg.inv(cam.camera_to_world)[:3, :4]
    with h5py.File(h5_path, "w") as f:
        ep = f.create_group("episode_0")
        setup = ep.create_group("setup")
        setup.create_dataset("task_goal", data=np.bytes_("pick the red cube"))
        setup.create_dataset("control_freq", data=np.array(20))
        setup.create_dataset("front_camera_intrinsic", data=cam.intrinsics)
        setup.create_dataset("wrist_camera_intrinsic", data=cam.intrinsics)
        for t in range(3):
            ts = ep.create_group(f"timestep_{t}")
            obs = ts.create_group("obs")
            info = ts.create_group("info")
            for name in ("front", "wrist"):
                obs.create_dataset(f"{name}_rgb", data=cam.rgb)
                obs.create_dataset(f"{name}_depth", data=(cam.depth_m * 1000.0).astype(np.int16)[..., None])
                obs.create_dataset(f"{name}_camera_extrinsic", data=ext)
            obs.create_dataset("eef_state", data=np.r_[[0.0, 0.0, 0.25], top_down()])
            obs.create_dataset("joint_state", data=np.zeros(7))
            obs.create_dataset("gripper_state", data=np.array([0.04, 0.04]))
            info.create_dataset("is_video_demo", data=np.bool_(t < 2))
            info.create_dataset("native_control_step", data=np.int64(t))

    assert list_h5_episodes(h5_path) == [0]
    frames = load_h5_episode(h5_path, episode=0)
    assert len(frames) == 3
    assert [fr.ref.phase for fr in frames] == ["demonstration", "demonstration", "execution"]
    ctx = EpisodeContext.from_replay(frames)
    assert len(ctx.demo_frames) == 2
    assert len(ctx.exec_frames) == 1
    assert ctx.current is not None and ctx.current.goal == "pick the red cube"
