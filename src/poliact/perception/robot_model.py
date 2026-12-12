"""Public robot collision boxes projected from measured TCP and finger states.

Excludes known robot volume from RGB-D point clouds using explicit URDF geometry.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..contracts import Observation


def _origin(element: ET.Element | None) -> np.ndarray:
    t = np.eye(4)
    if element is not None:
        t[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        t[:3, :3] = Rotation.from_euler("xyz", np.fromstring(element.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return t


def from_urdf(
    path: str | Path,
    *,
    tcp_joint: str,
    finger_joints: dict[str, int],
    margin_m: float = 0.002,
    include_fixed_meshes: bool = False,
) -> dict[str, Any]:
    """Build a validated robot self-occlusion collision model from a public URDF."""
    root = ET.parse(Path(path)).getroot()
    joints = {j.attrib["name"]: j for j in root.findall("joint")}
    links = {link.attrib["name"]: link for link in root.findall("link")}
    tcp = joints[tcp_joint]
    if tcp.attrib["type"] != "fixed":
        raise ValueError("TCP calibration requires a fixed joint")
    parent = tcp.find("parent").attrib["link"]  # type: ignore[union-attr]
    tcp_to_parent = np.linalg.inv(_origin(tcp.find("origin")))
    boxes: list[dict[str, Any]] = []
    for name, index in finger_joints.items():
        joint = joints[name]
        if joint.attrib["type"] != "prismatic" or joint.find("parent").attrib["link"] != parent:  # type: ignore[union-attr]
            raise ValueError("Finger joints must be prismatic children of the TCP parent")
        axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")  # type: ignore[union-attr]
        child_link = joint.find("child").attrib["link"]  # type: ignore[union-attr]
        for collision in links[child_link].findall("collision"):
            box = collision.find("geometry/box")
            if box is None:
                raise ValueError("Explicit box geometry required")
            boxes.append(
                {
                    "finger_index": int(index),
                    "tcp_to_joint": (tcp_to_parent @ _origin(joint.find("origin"))).tolist(),
                    "axis": axis.tolist(),
                    "joint_to_box": _origin(collision.find("origin")).tolist(),
                    "size_m": np.fromstring(box.attrib["size"], sep=" ").tolist(),
                }
            )
    model: dict[str, Any] = {"boxes": boxes, "margin_m": float(margin_m)}
    if include_fixed_meshes:
        import trimesh
        from scipy.spatial import ConvexHull

        parents = {j.find("child").attrib["link"]: j for j in joints.values()}  # type: ignore[union-attr]
        link = parent
        transform = tcp_to_parent
        convexes: list[dict[str, Any]] = []
        while True:
            for collision in links[link].findall("collision"):
                mesh = collision.find("geometry/mesh")
                if mesh is None:
                    continue
                filename = Path(path).parent / mesh.attrib["filename"]
                vertices = np.asarray(trimesh.load(filename, force="mesh", process=False).vertices, float)
                vertices *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
                planes = ConvexHull(vertices).equations
                convexes.append(
                    {
                        "tcp_to_shape": (transform @ _origin(collision.find("origin"))).tolist(),
                        "planes": planes.tolist(),
                        "source_link": link,
                        "bounds_m": [vertices.min(0).tolist(), vertices.max(0).tolist()],
                    }
                )
            joint = parents.get(link)
            if joint is None or joint.attrib["type"] != "fixed":
                break
            transform = transform @ np.linalg.inv(_origin(joint.find("origin")))
            link = joint.find("parent").attrib["link"]  # type: ignore[union-attr]
        model["convexes"] = convexes
    return validate_robot_model(model)


def validate_robot_model(model: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(model, dict) or {"boxes", "margin_m"} - set(model) or set(model) - {"boxes", "margin_m", "convexes"}:
        raise ValueError("Explicit robot box model required")
    if not isinstance(model["boxes"], list) or not 1 <= len(model["boxes"]) <= 32:
        raise ValueError("Bounded robot box list required")
    if not 0 <= float(model["margin_m"]) <= 0.003:
        raise ValueError("Robot surface tolerance must be in 0..3mm")
    for box in model["boxes"]:
        if set(box) != {"finger_index", "tcp_to_joint", "axis", "joint_to_box", "size_m"}:
            raise ValueError("Unknown robot box fields")
        if type(box["finger_index"]) is not int or not 0 <= box["finger_index"] < 2:
            raise ValueError("Measured finger index required")
        size = np.asarray(box["size_m"], float)
        axis = np.asarray(box["axis"], float)
        if size.shape != (3,) or not np.isfinite(size).all() or not ((size > 0) & (size <= 0.15)).all():
            raise ValueError("Invalid robot box size")
        if axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1.0):
            raise ValueError("Unit prismatic axis required")
        for key in ("tcp_to_joint", "joint_to_box"):
            t = np.asarray(box[key], float)
            if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1]):
                raise ValueError("Finite rigid transform required")
            if not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6) or np.linalg.det(t[:3, :3]) < 0.999:
                raise ValueError("Rigid rotation required")
    convexes = model.get("convexes", [])
    if not isinstance(convexes, list) or len(convexes) > 8:
        raise ValueError("Bounded rigid collision shapes required")
    for shape in convexes:
        if {"tcp_to_shape", "planes", "source_link"} - set(shape) or set(shape) - {
            "tcp_to_shape",
            "planes",
            "source_link",
            "bounds_m",
        }:
            raise ValueError("Unknown rigid collision fields")
        t = np.asarray(shape["tcp_to_shape"], float)
        planes = np.asarray(shape["planes"], float)
        if (
            t.shape != (4, 4)
            or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(t[:3, :3]) < 0.999
        ):
            raise ValueError("Rigid collision transform required")
        if (
            planes.ndim != 2
            or planes.shape[1] != 4
            or not 4 <= len(planes) <= 4096
            or not np.isfinite(planes).all()
            or not np.allclose(np.linalg.norm(planes[:, :3], axis=1), 1.0)
        ):
            raise ValueError("Finite normalized collision halfspaces required")
        if "bounds_m" in shape:
            bounds = np.asarray(shape["bounds_m"], float)
            if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or not (bounds[1] > bounds[0]).all():
                raise ValueError("Finite collision mesh bounds required")
    return model


def mask_robot_points(points: Any, observation: Observation, model: dict[str, Any]) -> np.ndarray:
    """Return a boolean mask marking world points that lie inside the robot collision volume."""
    validate_robot_model(model)
    pts = np.asarray(points, float)
    tcp = (pts - observation.tcp[:3]) @ Rotation.from_euler("xyz", observation.tcp[3:]).as_matrix()
    selected = np.zeros(len(pts), bool)
    margin = float(model["margin_m"])
    for box in model["boxes"]:
        index = box["finger_index"]
        if index >= len(observation.fingers_m):
            raise ValueError("Robot observation lacks calibrated finger state")
        motion = np.eye(4)
        motion[:3, 3] = np.asarray(box["axis"], float) * observation.fingers_m[index]
        t = np.asarray(box["tcp_to_joint"], float) @ motion @ np.asarray(box["joint_to_box"], float)
        local = (tcp - t[:3, 3]) @ t[:3, :3]
        selected |= (np.abs(local) <= np.asarray(box["size_m"], float) / 2.0 + margin).all(1)
    for shape in model.get("convexes", []):
        t = np.asarray(shape["tcp_to_shape"], float)
        planes = np.asarray(shape["planes"], float)
        local = (tcp - t[:3, 3]) @ t[:3, :3]
        indices = np.arange(len(local))
        if "bounds_m" in shape:
            lo, hi = np.asarray(shape["bounds_m"], float)
            indices = np.flatnonzero(((local >= lo - margin) & (local <= hi + margin)).all(1))
        for start in range(0, len(indices), 2048):
            ids = indices[start : start + 2048]
            selected[ids] |= (local[ids] @ planes[:, :3].T + planes[:, 3] <= margin).all(1)
    return selected
