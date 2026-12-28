"""Analytic camera geometry and delta OSC_POSE for the public Panda observation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .sanitize import sanitize_raw_obs

RAW_RENDER_HEIGHT = 480
RAW_RENDER_WIDTH = 640
AGENTVIEW_FOVY_DEG = 45.0
WRIST_FOVY_DEG = 75.0
AGENTVIEW_POS = np.array([1.2879197620252157, 0.0, 1.6155250360558634], dtype=float)
AGENTVIEW_QUAT_WXYZ = np.array([
    0.6380177736282349, 0.3048497438430786, 0.30484986305236816, 0.6380177736282349,
], dtype=float)
R_OBS_TO_SITE = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=float)
T_OBS_EEF_TO_WRISTCAM = np.array([
    [0, -1, 0, 0.050], [1, 0, 0, 0], [0, 0, 1, -0.097], [0, 0, 0, 1],
], dtype=float)
OSC_INPUT_MIN = -1.0
OSC_INPUT_MAX = 1.0
OSC_OUTPUT_MAX = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5], dtype=float)
OSC_OUTPUT_MIN = -OSC_OUTPUT_MAX
ROBOT_BASE_POS = np.array([-0.51, 0.0, 0.41], dtype=float)


def pinhole_intrinsics(height: int, width: int, fovy_deg: float, *,
                       raw_height: int = RAW_RENDER_HEIGHT, raw_width: int = RAW_RENDER_WIDTH) -> np.ndarray:
    focal = 0.5 * raw_height / np.tan(np.deg2rad(fovy_deg) / 2)
    raw = np.array([[focal, 0, raw_width / 2], [0, focal, raw_height / 2], [0, 0, 1]])
    return np.diag([width / raw_width, height / raw_height, 1.0]) @ raw


def _pose(pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rot
    transform[:3, 3] = pos
    return transform


def agentview_camera_to_world() -> np.ndarray:
    rot = Rotation.from_quat(AGENTVIEW_QUAT_WXYZ[[1, 2, 3, 0]]).as_matrix()
    return _pose(AGENTVIEW_POS, rot @ np.diag([1, -1, -1]))


def _obs_pose(obs: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    return (np.array(obs["robot0_eef_pos"], dtype=float).reshape(3),
            Rotation.from_quat(obs["robot0_eef_quat"]).as_matrix())


def eef_pose_from_obs(obs: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pos, rot = _obs_pose(obs)
    site = rot @ R_OBS_TO_SITE
    return pos, site, np.r_[pos, Rotation.from_matrix(site).as_euler("xyz")]


def wrist_camera_to_world(obs: Mapping[str, Any]) -> np.ndarray:
    return _pose(*_obs_pose(obs)) @ T_OBS_EEF_TO_WRISTCAM


def extract_calibrated_frame(raw_obs: Mapping[str, Any], *, frame_index: int, control_step: int,
                             prefer_native_res: bool = True) -> dict[str, Any]:
    obs = sanitize_raw_obs(raw_obs)
    native_keys = ("agentview_image", "robot0_eye_in_hand_image")
    native = prefer_native_res and all(obs.get(k) is not None for k in native_keys)
    front, wrist = native_keys if native else ("observation/image", "observation/wrist_image")

    def camera(key: str, fovy: float, transform: np.ndarray) -> dict[str, np.ndarray]:
        image = np.asarray(obs[key])
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected HxWx3 RGB")
        h, w = image.shape[:2]
        raw = dict(raw_height=h, raw_width=w) if native else {}
        return {
            "rgb": np.array(np.flipud(image) if native else image, dtype=np.uint8, order="C", copy=True),
            "intrinsics": pinhole_intrinsics(h, w, fovy, **raw),
            "camera_to_world": transform,
        }

    cameras = {"front": camera(front, AGENTVIEW_FOVY_DEG, agentview_camera_to_world()),
               "wrist": camera(wrist, WRIST_FOVY_DEG, wrist_camera_to_world(obs))}
    fingers = np.asarray(obs["robot0_gripper_qpos"], dtype=float).reshape(2)
    return {
        "frame_index": frame_index, "control_step": control_step, "phase": "execution",
        "cameras": cameras, "joint_state": np.array(obs["robot0_joint_pos"], dtype=float).reshape(7),
        "eef_state": eef_pose_from_obs(obs)[2], "gripper_state": np.abs(fingers),
        "extra": {"robot_base_pos": ROBOT_BASE_POS.tolist(),
                  "image_shape_hw": list(cameras["front"]["rgb"].shape[:2]),
                  "raw_gripper_qpos": fingers.tolist()},
    }


def _command(values: Sequence[float]) -> np.ndarray:
    command = np.asarray(values, dtype=float)
    if command.shape != (7,) or not np.isfinite(command).all():
        raise ValueError("Expected a finite 7D command")
    return command


def poliact_osc_delta_to_osc(delta_7d: Sequence[float], *,
                             prev_robosuite_grip: float = -1.0) -> tuple[np.ndarray, float]:
    delta = _command(delta_7d)
    grip = float(prev_robosuite_grip if abs(delta[6]) < 0.25 else np.clip(-delta[6], -1.0, 1.0))
    return np.r_[np.clip(delta[:6], OSC_INPUT_MIN, OSC_INPUT_MAX), grip].astype(np.float32), grip


def poliact_ee_pose_to_osc(target_7d: Sequence[float], current_pos: np.ndarray, current_rot_site: np.ndarray,
                           *, prev_robosuite_grip: float = -1.0) -> tuple[np.ndarray, float]:
    target = _command(target_7d)
    dp = target[:3] - current_pos
    desired = Rotation.from_euler("xyz", target[3:6]).as_matrix()
    dr = Rotation.from_matrix(desired @ current_rot_site.T).as_rotvec()
    return poliact_osc_delta_to_osc(np.r_[np.r_[dp, dr] / OSC_OUTPUT_MAX, target[6]],
                                    prev_robosuite_grip=prev_robosuite_grip)


def translate_action(space: str, command: Sequence[float], obs: Mapping[str, Any],
                     prev_grip: float) -> tuple[np.ndarray, float]:
    if space == "osc_delta":
        return poliact_osc_delta_to_osc(command, prev_robosuite_grip=prev_grip)
    if space == "ee_pose":
        pos, rot, _ = eef_pose_from_obs(obs)
        return poliact_ee_pose_to_osc(command, pos, rot, prev_robosuite_grip=prev_grip)
    raise ValueError(f"Unsupported action space: {space}")
