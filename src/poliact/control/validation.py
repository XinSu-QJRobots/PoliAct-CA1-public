"""Reusable physical validators for grasping, placement, attachment, and surface appearance."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..contracts import Detection, Observation
from ..perception.geometry import backproject


@dataclass
class JudgmentConfig:
    lift_m: float = 0.025
    rigid_residual_m: float = 0.018
    support_tolerance_m: float = 0.012
    retreat_m: float = 0.05
    stationary_m: float = 0.004
    min_confirm_frames: int = 2
    finger_closed_m: float = 0.002
    finger_open_m: float = 0.028


@dataclass
class Verdict:
    accepted: bool
    reason: str
    measurements: dict[str, Any]


class Judgment:
    """Sensor-backed physical postcondition evaluators. Never override native terminal status."""

    def __init__(self, config: JudgmentConfig | None = None) -> None:
        self.config = config or JudgmentConfig()

    def held(
        self,
        before: Observation,
        after: Observation,
        object_before: Detection,
        object_after: Detection,
    ) -> Verdict:
        cfg = self.config
        robot = after.tcp[:3] - before.tcp[:3]
        obj = object_after.xyz - object_before.xyz
        residual = float(np.linalg.norm(obj - robot))
        width = float(np.mean(after.fingers_m)) if len(after.fingers_m) else 0.0
        ok = bool(obj[2] >= cfg.lift_m and residual <= cfg.rigid_residual_m and cfg.finger_closed_m < width < cfg.finger_open_m)
        return Verdict(
            ok,
            "rigid_lift" if ok else "grasp_not_proven",
            {
                "object_delta_m": obj.tolist(),
                "tcp_delta_m": robot.tolist(),
                "rigid_residual_m": residual,
                "finger_m": width,
            },
        )

    def released(
        self,
        observation: Observation,
        object_detection: Detection | None,
        support_z: float,
        *,
        release_tcp_z: float | None = None,
    ) -> Verdict:
        cfg = self.config
        width = float(np.mean(observation.fingers_m)) if len(observation.fingers_m) else 0.0
        retreat = release_tcp_z is None or float(observation.tcp[2] - release_tcp_z) >= cfg.retreat_m * 0.9
        if object_detection is None:
            ok = bool(width >= cfg.finger_open_m and retreat)
            return Verdict(
                ok,
                "released_open_retreat" if ok else "release_not_proven",
                {"finger_m": width, "support_z": float(support_z), "retreat": bool(retreat), "object_reobserved": False},
            )
        bottom = float(object_detection.features.get("bottom_z", object_detection.xyz[2] - object_detection.size[2] / 2.0))
        supported = abs(bottom - float(support_z)) <= cfg.support_tolerance_m
        ok = bool(width >= cfg.finger_open_m and supported and retreat)
        return Verdict(
            ok,
            "released_supported" if ok else "release_not_proven",
            {"finger_m": width, "bottom_z": bottom, "support_z": float(support_z), "retreat": bool(retreat), "object_reobserved": True},
        )

    def attachment_probe(
        self,
        samples: Sequence[tuple[Observation, Detection]],
        min_motion_m: float = 0.015,
    ) -> Verdict:
        """Prove rigid attachment via an observed bidirectional out-and-back TCP motion."""
        rows: list[dict[str, Any]] = []
        cfg = self.config
        if len(samples) != 3:
            return Verdict(False, "need_three_attachment_samples", {})
        refs = [o.ref for o, _ in samples]
        if (
            len({r.key for r in refs}) != 3
            or any((r.episode, r.trial, r.phase) != (refs[0].episode, refs[0].trial, refs[0].phase) for r in refs)
            or any(b.index <= a.index for a, b in zip(refs, refs[1:]))
            or any(o.ref.key != d.ref.key for o, d in samples)
        ):
            return Verdict(False, "attachment_samples_must_be_fresh_and_ordered", {})
        motions: list[np.ndarray] = []
        for (a, da), (b, db) in zip(samples, samples[1:]):
            robot = b.tcp[:3] - a.tcp[:3]
            obj = db.xyz - da.xyz
            length = float(np.linalg.norm(robot))
            residual = float(np.linalg.norm(obj - robot))
            width = float(np.mean(b.fingers_m)) if len(b.fingers_m) else 0.0
            follows = bool(
                length >= min_motion_m
                and float(np.dot(obj, robot)) >= 0.6 * (length**2)
                and residual <= cfg.rigid_residual_m
                and cfg.finger_closed_m < width < cfg.finger_open_m
            )
            rows.append(
                {
                    "tcp_delta_m": robot.tolist(),
                    "object_delta_m": obj.tolist(),
                    "rigid_residual_m": residual,
                    "finger_m": width,
                    "accepted": follows,
                }
            )
            motions.append(robot)
        reverses = bool(float(np.dot(*motions)) < -0.6 * float(np.linalg.norm(motions[0])) * float(np.linalg.norm(motions[1])))
        ok = bool(reverses and all(r["accepted"] for r in rows))
        return Verdict(
            ok,
            "bidirectional_attachment" if ok else "attachment_not_proven",
            {"segments": rows, "opposite_directions": reverses, "scope": "observed_object_motion"},
        )

    def stationary(self, positions: Any, times: Any) -> Verdict:
        p = np.asarray(positions, float)
        t = np.asarray(times, float)
        if len(p) < self.config.min_confirm_frames or len(np.unique(t)) != len(t):
            return Verdict(False, "need_distinct_timestamps", {})
        span = float(np.linalg.norm(p - p[0], axis=1).max())
        return Verdict(span <= self.config.stationary_m, "motion_span", {"span_m": span, "duration_s": float(t[-1] - t[0])})

    def on_target(self, object_detection: Detection, target_detection: Detection, margin_m: float = 0.004) -> Verdict:
        delta = np.abs(object_detection.xyz[:2] - target_detection.xyz[:2])
        half = target_detection.size[:2] / 2.0 - margin_m
        ok = bool((half > 0).all() and (delta <= half).all())
        return Verdict(ok, "target_containment", {"delta_xy_m": delta.tolist(), "allowed_half_extent_m": half.tolist()})


def color_scores(
    detection: Detection,
    observation: Observation,
    *,
    rgb: Sequence[float],
    chroma_tolerance: float = 0.22,
    min_brightness: float = 0.30,
    depth_tolerance_m: float = 0.008,
    min_pixels: int = 8,
    views: Sequence[str] | None = None,
    excluded: Detection | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Measure surface color fraction inside a detection's calibrated 3D depth band."""
    reference = np.asarray(rgb, float)
    if reference.shape != (3,) or float(reference.sum()) <= 0:
        raise ValueError("Non-zero RGB reference triplet required")
    reference = reference / float(reference.sum())
    scores: dict[str, float] = {}
    required = list(views) if views is not None else list(detection.views)
    missing: list[str] = []
    for view in required:
        if view not in observation.cameras or view not in detection.views:
            missing.append(view)
            continue
        camera = observation.cameras[view]
        x0, y0, x1, y1 = detection.views[view]
        h, w = camera.depth_m.shape
        if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
            missing.append(view)
            continue
        mask = np.zeros((h, w), bool)
        mask[y0:y1, x0:x1] = True
        if excluded is not None and view in excluded.views:
            a, b, c, d = excluded.views[view]
            mask[max(0, b) : min(h, d), max(0, a) : min(w, c)] = False
        points, uv = backproject(camera, mask)
        if len(points) < min_pixels:
            missing.append(view)
            continue
        pixel = camera.rgb[uv[:, 1], uv[:, 0]].astype(float)
        chroma = pixel / np.maximum(pixel.sum(1, keepdims=True), 1.0)
        colored = (np.linalg.norm(chroma - reference, axis=1) <= chroma_tolerance) & (pixel.max(1) / 255.0 >= min_brightness)
        surface = np.abs(points[:, 2] - float(detection.features.get("top_z", detection.xyz[2]))) <= depth_tolerance_m
        scores[view] = float(np.count_nonzero(colored & surface) / len(points))
    return scores, missing
