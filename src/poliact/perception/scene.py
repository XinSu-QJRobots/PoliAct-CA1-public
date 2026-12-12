"""Multi-view tabletop RGB-D perception, semantic grounding, and depth visibility."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from ..contracts import Camera, Detection, NeedObservation, Observation, bounded
from .aperture import aperture
from .color import HUE_BIN_EDGES, SATURATED_COLORS, color_name, hsv
from .geometry import backproject, bbox_mask, depth_components, plane, project, summarize, unit


@dataclass
class PerceptionConfig:
    min_pixels: int = 12
    min_height_m: float = 0.004
    max_extent_m: float = 0.40
    fusion_distance_m: float = 0.018
    support_tolerance_m: float = 0.004
    max_depth_m: float = 3.0
    geometry_components: bool = False
    depth_jump_m: float = 0.012
    views: tuple[str, ...] | None = None
    preserve_primary_geometry: bool = False
    button_cap_band_m: float = 0.003
    button_max_height_m: float = 0.10
    bound_top_surface: bool = False


def projected_roi(camera: Camera, detection_or_xyz: Any, *, size: Any = None, padding_px: int = 5) -> list[int] | None:
    """Project a 3D entity or Detection into a bounded pixel ROI in a calibrated camera."""
    det = getattr(detection_or_xyz, "detection", detection_or_xyz)
    if getattr(det, "kind", None) == "hole" and "rim_corners" in getattr(det, "features", {}):
        uv, z = project(camera, det.features["rim_corners"])
        if (z <= 0).any() or not np.isfinite(uv).all():
            return None
        h, w = camera.depth_m.shape
        lo = np.floor(uv.min(0)).astype(int)
        hi = np.ceil(uv.max(0)).astype(int) + 1
        box = [max(0, int(lo[0])), max(0, int(lo[1])), min(w, int(hi[0])), min(h, int(hi[1]))]
        return box if box[2] > box[0] and box[3] > box[1] else None
    xyz = np.asarray(getattr(det, "xyz", detection_or_xyz), float)
    extent_arr = getattr(det, "size", size)
    uv, z = project(camera, [xyz])
    u, v = uv[0]
    if z[0] <= 0 or not np.isfinite([u, v]).all():
        return None
    extent = max(0.008, float(np.max(extent_arr))) if extent_arr is not None else 0.04
    radius = max(padding_px, int(camera.intrinsics[0, 0] * extent / z[0] / 2.0) + padding_px)
    radius = min(radius, 60)
    h, w = camera.depth_m.shape
    box = [max(0, int(u - radius)), max(0, int(v - radius)), min(w, int(u + radius + 1)), min(h, int(v + radius + 1))]
    return box if box[2] > box[0] and box[3] > box[1] else None


def assess_depth_visibility(
    observation: Observation,
    world_points: Any,
    *,
    depth_tolerance_m: float = 0.008,
    min_clear_pixels: int = 2,
) -> dict[str, Any]:
    """Assess line-of-sight depth visibility of world probe points across calibrated cameras."""
    bounded(depth_tolerance_m, 0.001, 0.02, "depth_tolerance_m")
    bounded(min_clear_pixels, 1, 32, "min_clear_pixels", True)
    points = np.asarray(world_points, float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Visibility requires finite nonempty world XYZ probes")
    views: list[dict[str, Any]] = []
    for name, camera in observation.cameras.items():
        uv, z = project(camera, points)
        ids = np.where(np.isfinite(uv).all(1) & np.isfinite(z) & (z > 0))[0]
        pixels = np.rint(uv[ids]).astype(int)
        inside = (
            (pixels[:, 0] >= 0)
            & (pixels[:, 0] < camera.depth_m.shape[1])
            & (pixels[:, 1] >= 0)
            & (pixels[:, 1] < camera.depth_m.shape[0])
        )
        ids, pixels = ids[inside], pixels[inside]
        if len(pixels):
            _, unique = np.unique(pixels, axis=0, return_index=True)
            ids, pixels = ids[unique], pixels[unique]
        depth = camera.depth_m[pixels[:, 1], pixels[:, 0]]
        valid = np.isfinite(depth) & (depth > 0)
        clear = valid & (depth >= z[ids] - depth_tolerance_m)
        blocked = valid & ~clear
        views.append(
            {
                "camera": name,
                "in_frame_pixels": len(pixels),
                "valid_depth_pixels": int(valid.sum()),
                "clear_pixels": int(clear.sum()),
                "blocked_pixels": int(blocked.sum()),
            }
        )
    if any(v["clear_pixels"] >= min_clear_pixels for v in views):
        state = "clear"
    elif views and all(v["blocked_pixels"] >= min_clear_pixels and v["clear_pixels"] == 0 for v in views):
        state = "occluded"
    else:
        state = "unresolved"
    return {"state": state, "views": views, "scope": "line_of_sight_only", "object_presence_verified": False}


class Perception:
    """Calibrated multi-view RGB-D tabletop detector and semantic box grounder."""

    def __init__(self, config: PerceptionConfig | None = None) -> None:
        self.config = config or PerceptionConfig()
        self.support: dict[str, Any] | None = None
        self.diagnostics: dict[str, Any] = {}

    def reset(self) -> None:
        self.support = None
        self.diagnostics = {}

    def _active_views(self, observation: Observation) -> list[str]:
        if self.config.views is None:
            return list(observation.cameras.keys())
        return [v for v in self.config.views if v in observation.cameras]

    def estimate_support(self, observation: Observation) -> dict[str, Any] | None:
        clouds = [backproject(observation.cameras[name], stride=8)[0] for name in self._active_views(observation)]
        points = np.concatenate(clouds) if clouds else np.empty((0, 3))
        try:
            fit = plane(points, self.config.support_tolerance_m)
            if fit["normal"][2] > 0.9:
                self.support = fit
        except ValueError:
            pass
        return self.support

    def _measurement(self, observation: Observation, name: str, mask: np.ndarray, **labels: Any) -> Detection | None:
        cam = observation.cameras[name]
        points, uv = backproject(cam, mask)
        if len(points) < self.config.min_pixels:
            return None
        g = summarize(points)
        if max(g["size"]) > self.config.max_extent_m:
            return None
        rgb = np.median(cam.rgb[uv[:, 1], uv[:, 0]], axis=0)
        lo, hi = uv.min(0), uv.max(0) + 1
        support_z = float(self.support["center"][2]) if self.support else None
        return Detection(
            observation.ref,
            g["center"],
            g["size"],
            rgb,
            labels.get("color") or color_name(rgb),
            labels.get("kind", "object"),
            {name: tuple(map(int, [*lo, *hi]))},
            len(points),
            g["covariance"],
            g["axis"],
            support_z,
            {"top_z": g["top_z"], "bottom_z": g["bottom_z"], "axis_reliable": g["axis_reliable"], **labels.get("features", {})},
        )

    def ground(
        self,
        observation: Observation,
        camera: str,
        bbox: Any,
        *,
        label: str | None = None,
        color: str | None = None,
        kind: str = "object",
        pixels: Any = None,
    ) -> Detection:
        """Tighten a semantic pixel box into a calibrated 3D Detection using RGB-D geometry."""
        cam = observation.cameras[camera]
        if kind == "hole":
            center, normal, rms, corners = aperture(cam, bbox)
            mask = bbox_mask(cam, bbox)
            rgb = np.median(cam.rgb[mask], axis=0)
            return Detection(
                observation.ref,
                center,
                np.ptp(corners, axis=0),
                rgb,
                color or color_name(rgb),
                kind,
                {camera: tuple(map(int, bbox))},
                int(mask.sum()),
                axis=normal,
                features={"aperture_normal": normal.tolist(), "rim_rms_m": rms, "rim_corners": corners.tolist()},
            )
        mask = bbox_mask(cam, bbox) if pixels is None else np.asarray(pixels, bool)
        if mask.shape != cam.depth_m.shape:
            raise ValueError("Grounding mask shape mismatch")
        if self.support is None:
            self.estimate_support(observation)
        points, uv = backproject(cam, mask)
        if self.support is not None and len(points):
            height = (points - self.support["center"]) @ self.support["normal"]
            high = height > self.config.min_height_m
            if high.sum() >= self.config.min_pixels and kind not in ("ring", "target", "hole", "support"):
                mask[:] = False
                mask[uv[high, 1], uv[high, 0]] = True
        if color:
            h, s, v = hsv(cam.rgb)
            names = np.array(SATURATED_COLORS)
            bins = np.digitize(h, HUE_BIN_EDGES) % len(SATURATED_COLORS)
            if color in SATURATED_COLORS:
                candidate = mask & (names[bins] == color) & (s > 0.2)
                if candidate.sum() >= self.config.min_pixels:
                    mask = candidate
            elif color in ("gray", "white", "black"):
                candidate = mask & ((v < 0.17) if color == "black" else ((s <= 0.28) & (v >= 0.17)))
                if color == "white":
                    candidate &= v > 0.65
                if candidate.sum() >= self.config.min_pixels:
                    mask = candidate
        if kind == "button":
            cap_points, cap_uv = backproject(cam, mask)
            if len(cap_points) < self.config.min_pixels:
                raise NeedObservation("Button cap has insufficient depth")
            if self.support is not None:
                height = (cap_points - self.support["center"]) @ self.support["normal"]
                near_table = (height > self.config.min_height_m) & (height < self.config.button_max_height_m)
                cap_points = cap_points[near_table]
                cap_uv = cap_uv[near_table]
                if len(cap_points) < self.config.min_pixels:
                    raise NeedObservation("Button cap outside configured control height range")
            top = float(np.quantile(cap_points[:, 2], 0.95))
            cap = cap_points[:, 2] >= top - self.config.button_cap_band_m
            if cap.sum() < self.config.min_pixels:
                raise NeedObservation("Raised button cap is not resolved")
            mask[:] = False
            mask[cap_uv[cap, 1], cap_uv[cap, 0]] = True
        if kind not in ("support", "target", "ring", "hole"):
            components = [m for m in depth_components(cam, mask, self.config.depth_jump_m) if m.sum() >= self.config.min_pixels]
            if not components:
                raise NeedObservation("Semantic region has no coherent depth component")
            if len(components) > 1 and components[1].sum() > 0.6 * components[0].sum():
                raise NeedObservation("Semantic region contains competing depth components")
            mask = components[0]
        d = self._measurement(observation, camera, mask, color=color, kind=kind, features={"semantic_label": label} if label else {})
        if d is None:
            raise ValueError("Semantic region has insufficient or mixed geometry")
        return d

    def detect(self, observation: Observation) -> list[Detection]:
        self.estimate_support(observation)
        cfg = self.config
        detections: list[Detection] = []
        active = self._active_views(observation)
        for name in active:
            cam = observation.cameras[name]
            points, uv = backproject(cam)
            valid = np.zeros(cam.depth_m.shape, bool)
            if len(points):
                keep = cam.depth_m[uv[:, 1], uv[:, 0]] < cfg.max_depth_m
                if self.support is not None:
                    height = (points - self.support["center"]) @ self.support["normal"]
                    keep &= height > cfg.min_height_m
                valid[uv[keep, 1], uv[keep, 0]] = True
            if cfg.geometry_components:
                for mask in depth_components(cam, valid, cfg.depth_jump_m):
                    if mask.sum() < cfg.min_pixels:
                        continue
                    d = self._measurement(observation, name, mask)
                    if d is not None:
                        detections.append(d)
                continue
            h, s, v = hsv(cam.rgb)
            bins = np.digitize(h, HUE_BIN_EDGES) % len(SATURATED_COLORS)
            masks = [(valid & (bins == i) & (s > 0.28) & (v > 0.15), color) for i, color in enumerate(SATURATED_COLORS)]
            masks += [(valid & (s <= 0.28) & (v >= 0.17), "gray"), (valid & (v < 0.17), "black")]
            for mask, color in masks:
                lab, _ = ndimage.label(mask)
                for i, region in enumerate(ndimage.find_objects(lab), 1):
                    if region is None or np.count_nonzero(lab[region] == i) < cfg.min_pixels:
                        continue
                    d = self._measurement(observation, name, lab == i, color=color)
                    if d is not None:
                        detections.append(d)
        fused = self.fuse(detections, primary_view=active[0] if active else None)
        self.diagnostics = {"detections": len(fused), "support_resolved": self.support is not None, "frame": observation.ref.key}
        return fused

    def fuse(self, detections: list[Detection], *, primary_view: str | None = None) -> list[Detection]:
        """Fuse cross-camera compatible detections without merging same-view neighbors."""
        out: list[Detection] = []
        primary = primary_view or (self.config.views[0] if self.config.views else None)
        for d in sorted(detections, key=lambda item: -item.points):
            candidates = [
                x
                for x in out
                if not (set(x.views) & set(d.views))
                and (x.color == d.color or self.config.geometry_components)
                and x.kind == d.kind
                and np.linalg.norm(x.xyz - d.xyz) < self.config.fusion_distance_m
            ]
            if not candidates:
                out.append(d)
                continue
            x = min(candidates, key=lambda item: float(np.linalg.norm(item.xyz - d.xyz)))
            w = d.points / (x.points + d.points)
            disagreement = np.outer(x.xyz - d.xyz, x.xyz - d.xyz)
            if self.config.preserve_primary_geometry and primary and primary in d.views:
                x.xyz = d.xyz.copy()
                x.covariance = d.covariance.copy()
                x.rgb = d.rgb.copy()
                x.features = dict(d.features)
            elif not (self.config.preserve_primary_geometry and primary and primary in x.views):
                x.xyz = x.xyz * (1.0 - w) + d.xyz * w
                x.covariance = x.covariance * (1.0 - w) + d.covariance * w + disagreement * w * (1.0 - w)
            x.size = np.maximum(x.size, d.size)
            x.views.update(d.views)
            x.points += d.points
        return out

    def top_surface_anchor(
        self,
        observation: Observation,
        detection: Detection,
        *,
        band_m: float = 0.002,
        min_span_m: float = 0.012,
    ) -> dict[str, Any]:
        """Measure a coherent visible horizontal top patch for a static grasp reference."""
        candidates: list[dict[str, Any]] = []
        top = float(detection.features.get("top_z", detection.xyz[2] + detection.size[2] / 2.0))
        for name, box in detection.views.items():
            if name not in observation.cameras:
                continue
            camera = observation.cameras[name]
            height, width = camera.depth_m.shape
            x0, y0, x1, y1 = box
            if x0 <= 0 or y0 <= 0 or x1 >= width or y1 >= height:
                continue
            points, uv = backproject(camera, bbox_mask(camera, box))
            selected = np.abs(points[:, 2] - top) <= band_m
            if self.config.bound_top_surface:
                selected &= (np.abs(points[:, :2] - np.asarray(detection.xyz[:2])) <= np.asarray(detection.size[:2]) / 2.0 + 0.012).all(1)
            mask = np.zeros(camera.depth_m.shape, bool)
            if selected.any():
                mask[uv[selected, 1], uv[selected, 0]] = True
            labels, count = ndimage.label(mask)
            if not count:
                continue
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            patch = labels == int(np.argmax(sizes))
            if patch.sum() < self.config.min_pixels:
                continue
            cloud, _ = backproject(camera, patch)
            lo, hi = np.quantile(cloud[:, :2], [0.05, 0.95], axis=0)
            spans = hi - lo
            required = np.maximum(min_span_m, 0.4 * np.asarray(detection.size[:2]))
            if (spans < required).any():
                continue
            try:
                fit = plane(cloud, tolerance=0.0015, trials=120, normal=[0, 0, 1], min_alignment=0.95)
            except ValueError:
                continue
            inliers = cloud[fit["inliers"]]
            if len(inliers) < self.config.min_pixels:
                continue
            anchor = np.mean(inliers, axis=0)
            candidates.append(
                {
                    "xyz_m": anchor.tolist(),
                    "camera": name,
                    "bbox": list(box),
                    "points": len(inliers),
                    "span_xy_m": spans.tolist(),
                    "plane_rms_m": fit["rms"],
                    "scope": "visible_top_surface_only",
                }
            )
        if not candidates:
            raise NeedObservation("Complete visible top surface not resolved; obtain a clearer view")
        candidates.sort(key=lambda row: (-float(np.prod(row["span_xy_m"])), -int(row["points"])))
        return candidates[0]

    def support_patch(self, observation: Observation, around: Any, radius_m: float = 0.05) -> Detection:
        """Measure a local horizontal support plane beneath a 3D position."""
        center = np.asarray(around, float)
        clouds = []
        for camera in observation.cameras.values():
            points, _ = backproject(camera, stride=2)
            near = np.linalg.norm(points[:, :2] - center[:2], axis=1) < radius_m
            below = points[:, 2] < center[2] - 0.004
            clouds.append(points[near & below])
        points = np.concatenate(clouds) if clouds else np.empty((0, 3))
        try:
            fit = plane(points, tolerance=0.0025, trials=240, normal=[0, 0, 1], min_alignment=0.95)
        except ValueError as exc:
            raise NeedObservation("Insufficient local support depth") from exc
        if fit["normal"][2] < 0.95 or fit["inliers"].sum() < 20:
            raise NeedObservation("Local tabletop support not resolved")
        n = fit["normal"]
        z = float(fit["center"][2] - ((center[:2] - fit["center"][:2]) @ n[:2]) / n[2])
        p = np.r_[center[:2], z]
        g = summarize(points[fit["inliers"]])
        return Detection(
            observation.ref,
            p,
            np.r_[g["size"][:2], 0.0],
            np.array([128.0, 128.0, 128.0]),
            "gray",
            "support",
            points=int(fit["inliers"].sum()),
            axis=unit([1, 0, 0]),
            support_z=z,
            features={"top_z": z, "bottom_z": z, "local_support": True, "plane_rms_m": fit["rms"]},
        )
