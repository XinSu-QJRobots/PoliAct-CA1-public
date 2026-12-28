"""The only raw observation fields used at the policy boundary."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

ALLOWED_RAW_OBS_KEYS = frozenset({
    "agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat",
    "robot0_gripper_qpos", "robot0_gripper_qvel", "robot0_joint_pos", "robot0_joint_pos_cos",
    "robot0_joint_pos_sin", "robot0_joint_vel", "robot0_proprio-state", "observation/image",
    "observation/wrist_image", "observation/state", "prompt",
})


def sanitize_raw_obs(raw_obs: Mapping[str, Any]) -> dict[str, Any]:
    # Never fetch values of object fields, including the evaluator's nested raw observation.
    return {key: raw_obs[key] for key in ALLOWED_RAW_OBS_KEYS if key in raw_obs}


def assert_obs_clean(obs: Mapping[str, Any]) -> None:
    unexpected = set(obs) - ALLOWED_RAW_OBS_KEYS
    if unexpected:
        raise PermissionError(f"Forbidden observation keys: {unexpected!r}")
