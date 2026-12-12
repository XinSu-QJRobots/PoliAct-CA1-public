"""Zero-cost synthetic RPC fixtures for pre-rollout policy and serialization validation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .materials import sha256_file


def _identity_camera() -> dict[str, Any]:
    return {
        "intrinsics": [
            [256.0, 0.0, 128.0],
            [0.0, 256.0, 128.0],
            [0.0, 0.0, 1.0],
        ],
        "camera_to_world": np.eye(4, dtype=float).tolist(),
    }


def make_synthetic_frame(*, frame_index: int, phase: str, control_step: int, height: int = 32, width: int = 32) -> dict[str, Any]:
    """Build a synthetic public observation frame matching the exact broker schema."""
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    depth_m = np.full((height, width), 0.75, dtype=np.float32)
    return {
        "frame_index": int(frame_index),
        "phase": phase,
        "control_step": int(control_step),
        "joint_state": [0.0, -0.4, 0.0, -2.2, 0.0, 1.8, 0.785],
        "eef_state": [0.0, 0.0, 0.35, 3.14159, 0.0, 0.0],
        "gripper_state": [0.04, 0.04],
        "cameras": {
            "front": {
                "shape": [height, width, 3],
                "dtype_rgb": "uint8",
                "dtype_depth_m": "float32",
                "rgb_mean": float(rgb.mean()),
                "depth_m_mean": float(depth_m.mean()),
                **_identity_camera(),
            },
            "wrist": {
                "shape": [height, width, 3],
                "dtype_rgb": "uint8",
                "dtype_depth_m": "float32",
                "rgb_mean": float(rgb.mean()),
                "depth_m_mean": float(depth_m.mean()),
                **_identity_camera(),
            },
        },
    }


def generate_protocol_fixtures(output_dir: Path) -> dict[str, Any]:
    """Write read-only synthetic RPC packets and NPZ frames for 0-start integration testing."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    reset_packet = {
        "ok": True,
        "op": "reset",
        "domain": "synthetic_fixture",
        "task": "SyntheticFixture",
        "episode": 0,
        "seed": 0,
        "instruction": "Synthetic fixture instruction for interface verification.",
        "limit": 400,
        "frequency_hz": 20,
        "terminated": False,
        "truncated": False,
        "success": False,
        "status": "running",
        "failure_reason": "",
        "error_message": "",
        "robot_calibration": {
            "robot_base_world": np.eye(4, dtype=float).tolist(),
            "panda_hand_world": np.eye(4, dtype=float).tolist(),
            "native_tcp_to_hand": np.eye(4, dtype=float).tolist(),
        },
        "frames": [
            make_synthetic_frame(frame_index=0, phase="video_demo", control_step=0),
            make_synthetic_frame(frame_index=1, phase="execution", control_step=0),
        ],
    }
    step_ok_packet = {
        "ok": True,
        "op": "step",
        "control_step": 1,
        "limit": 400,
        "terminated": False,
        "truncated": False,
        "success": False,
        "status": "running",
        "failure_reason": "",
        "error_message": "",
        "frames": [make_synthetic_frame(frame_index=0, phase="execution", control_step=1)],
    }
    step_invalid_packet = {
        "ok": True,
        "op": "step",
        "control_step": 101,
        "limit": 400,
        "terminated": False,
        "truncated": False,
        "success": False,
        "status": "running",
        "failure_reason": "",
        "error_message": "Invalid action penalty: +100 steps",
        "frames": [make_synthetic_frame(frame_index=0, phase="execution", control_step=101)],
    }
    terminal_success_packet = {
        "ok": True,
        "op": "step",
        "control_step": 42,
        "limit": 400,
        "terminated": True,
        "truncated": False,
        "success": True,
        "status": "success",
        "failure_reason": "",
        "error_message": "",
        "frames": [make_synthetic_frame(frame_index=0, phase="execution", control_step=42)],
    }

    written: dict[str, str] = {}
    for filename, payload in (
        ("reset_packet.json", reset_packet),
        ("step_ok_packet.json", step_ok_packet),
        ("step_invalid_action_packet.json", step_invalid_packet),
        ("terminal_success_packet.json", terminal_success_packet),
    ):
        target = out / filename
        if target.exists():
            target.chmod(0o644)
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        target.chmod(0o444)
        written[filename] = sha256_file(target)

    # Also write a compact sample RGB-D NPZ matching broker binary frame layout
    npz_path = out / "sample_frame.npz"
    if npz_path.exists():
        npz_path.chmod(0o644)
    np.savez_compressed(
        npz_path,
        front_rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        front_depth_m=np.full((32, 32), 0.75, dtype=np.float32),
        front_intrinsics=np.array([[256.0, 0.0, 128.0], [0.0, 256.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        front_camera_to_world=np.eye(4, dtype=np.float64),
        wrist_rgb=np.zeros((32, 32, 3), dtype=np.uint8),
        wrist_depth_m=np.full((32, 32), 0.45, dtype=np.float32),
        wrist_intrinsics=np.array([[256.0, 0.0, 128.0], [0.0, 256.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64),
        wrist_camera_to_world=np.eye(4, dtype=np.float64),
        joint_state=np.array([0.0, -0.4, 0.0, -2.2, 0.0, 1.8, 0.785], dtype=np.float64),
        eef_state=np.array([0.0, 0.0, 0.35, 3.14159, 0.0, 0.0], dtype=np.float64),
        gripper_state=np.array([0.04, 0.04], dtype=np.float64),
    )
    npz_path.chmod(0o444)
    written["sample_frame.npz"] = sha256_file(npz_path)

    manifest_path = out / "fixtures_manifest.json"
    if manifest_path.exists():
        manifest_path.chmod(0o644)
    manifest_path.write_text(json.dumps(written, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path.chmod(0o444)
    return written
