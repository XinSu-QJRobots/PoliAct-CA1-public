"""Robot-only inverse kinematics with continuous branch selection.

Uses only public robot URDF, joint states, and robot base/hand calibration.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import ActionRejected, NeedObservation


def choose_solution(solutions: Sequence[Any], current: Any, max_joint_step: float = 0.10) -> np.ndarray:
    """Select the finite IK branch nearest to current arm joints with bounded joint step."""
    q = np.asarray(current, float)[:7]
    candidates = [np.asarray(s, float)[:7] for s in solutions if len(s) >= 7 and np.isfinite(s).all()]
    if not candidates:
        raise NeedObservation("Robot IK has no finite arm solution")
    goal = min(candidates, key=lambda s: float(np.linalg.norm(s - q)))
    delta = goal - q
    scale = min(1.0, float(max_joint_step) / max(float(np.abs(delta).max()), 1e-9))
    return q + delta * scale


class RobotIK:
    """Thin wrapper over mplib.Planner for robot-only Cartesian-to-joint IK."""

    def __init__(
        self,
        urdf: str | Path,
        link_names: Sequence[str],
        joint_names: Sequence[str],
        *,
        move_group: str = "panda_hand",
        max_joint_step: float = 0.10,
    ) -> None:
        import mplib

        urdf_path = Path(urdf)
        self.joint_count = len(joint_names)
        self.max_joint_step = float(max_joint_step)
        self.planner = mplib.Planner(
            urdf=str(urdf_path),
            srdf=str(urdf_path.with_suffix(".srdf")),
            user_link_names=list(link_names),
            user_joint_names=list(joint_names),
            move_group=move_group,
        )

    def command(
        self,
        pose: Any,
        current: Any,
        robot_base_world: Any,
        native_tcp_to_hand: Any,
        gripper: float,
    ) -> np.ndarray:
        """Convert a world 6-DoF TCP pose [x,y,z,rx,ry,rz] + gripper to an 8D joint command."""
        p = np.asarray(pose, float)
        target = np.eye(4)
        target[:3, 3] = p[:3]
        target[:3, :3] = Rotation.from_euler("xyz", p[3:6]).as_matrix()
        hand_base = np.linalg.inv(np.asarray(robot_base_world, float)) @ target @ np.asarray(native_tcp_to_hand, float)
        quat = Rotation.from_matrix(hand_base[:3, :3]).as_quat()
        goal = np.r_[hand_base[:3, 3], quat[[3, 0, 1, 2]]]
        status, solutions = self.planner.IK(goal, np.asarray(current, float))
        if status != "Success":
            raise ActionRejected("Public robot IK could not reach pose")
        return np.r_[choose_solution(solutions, current, max_joint_step=self.max_joint_step), float(gripper)]
