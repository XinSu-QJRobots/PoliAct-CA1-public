"""Metric tabletop observations. All lengths are in metres."""
from dataclasses import dataclass

import cv2
import numpy as np
from poliact.perception.color import SATURATED_COLORS, color_mask, color_name


class View:
    """Rays through pixel centres, reused for the fixed camera in the video."""

    def __init__(self, camera):
        self.pose = camera.camera_to_world
        self.origin = self.pose[:3, 3]
        self.K = camera.intrinsics
        v, u = np.indices(camera.depth_m.shape)
        dirs = self.pose[:3, :3] @ np.linalg.inv(self.K)
        self.rays = (np.stack([u + .5, v + .5, np.ones_like(u)], 2) @ dirs.T).astype(np.float32)

    def matches(self, camera):
        return (self.rays.shape[:2] == camera.depth_m.shape and
                np.array_equal(self.K, camera.intrinsics) and
                np.array_equal(self.pose, camera.camera_to_world))

    def height_map(self, camera, support):
        return (camera.depth_m * self.rays[:, :, 2] + (self.origin[2] - support)).astype(np.float32)

    def xy(self, rays, z):
        return self.origin[:2] + rays[:, :2] * ((z - self.origin[2]) / rays[:, 2, None])


def components(mask, min_pixels):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for i in range(1, len(stats)):
        x, y, w, h, n = stats[i]
        if n >= min_pixels:
            roi = np.s_[y:y+h, x:x+w]
            yield roi, labels[roi] == i


@dataclass
class Cube:
    xy: np.ndarray
    side: float
    yaw: float
    support: float
    color: str | None = None

    @property
    def geometry(self):
        return dict(xyz=np.r_[self.xy, self.support + self.side / 2], size=np.full(3, self.side),
                    bottom_z=self.support, top_z=self.support + self.side)


def vertical_resolution(heights):
    # Use only near-plane residuals. Background, clutter and the arm can
    # occupy most of a view. The depth sensor resolves millimetres.
    residual = abs(heights)
    near = residual[residual < .003]
    return max(.0005, float(np.median(near))) if len(near) else .0005


def measure_cube(observation, color, support):
    """Find the colored square top. Side faces would bias the grasp toward the camera."""
    estimates = []
    for camera in observation.cameras.values():
        view = View(camera)
        h = view.height_map(camera, support)
        if color is None:
            # Without a named hue, use square geometry alone. The cube may be gray.
            mask = np.ones(h.shape, dtype=bool)
        else:
            mask = color_mask(camera.rgb, color, min_saturation=.15, min_value=.08)
        mask &= (h > 5 * vertical_resolution(h)) & (camera.depth_m > 0)
        for roi, region in components(mask, 12):
            heights = h[roi][region]
            side = np.percentile(heights, 75)
            top = abs(heights - side) < .075 * side
            if top.sum() < 9:
                continue
            side = float(np.median(heights[top]))
            p = view.xy(view.rays[roi][region][top], support + side)
            center, spans, angle = cv2.minAreaRect(p.astype(np.float32))
            if min(spans) < .57 * side or max(spans) > 1.35 * side:
                continue
            # Rank by visible area and agreement with the measured height, so
            # weaker square fragments elsewhere cannot veto a well seen cube.
            quality = np.exp(-np.linalg.norm(np.log(np.array(spans) / side)))
            rgb = np.median(camera.rgb[roi][region][top], axis=0)
            estimates.append((np.array(center), side, np.radians(angle), top.sum(), quality, rgb))
    if not estimates:
        raise ValueError('No measurable square top for the requested cube')
    centers, sides, angles, weights, quality, colors = map(np.array, zip(*estimates))
    distances = np.linalg.norm(centers[:, None] - centers[None, :], axis=2)
    nearby = distances < .5 * np.minimum.outer(sides, sides)
    scores = nearby @ (quality * np.sqrt(weights))
    cluster = nearby[scores.argmax()]
    weights = weights[cluster]
    # The same jaw alignment has four equivalent representations on a square.
    yaw = np.angle(np.average(np.exp(4j * angles[cluster]), weights=weights)) / 4
    cue = color or color_name(np.average(colors[cluster], axis=0, weights=weights))
    return Cube(np.average(centers[cluster], axis=0, weights=weights), float(np.median(sides[cluster])),
                float(yaw), support, cue if cue in SATURATED_COLORS else None)


def clearance_yaw(observation, cube, destination):
    """Choose between the square's grasp axes using the two finger sweeps."""
    obstacles = []
    for camera in observation.cameras.values():
        view = View(camera)
        h = view.height_map(camera, cube.support)
        raised = (h > .4 * cube.side) & (h < 1.5 * cube.side)
        xy = view.origin[:2] + view.rays[raised, :2] * camera.depth_m[raised, None]
        obstacles.append(xy[np.linalg.norm(xy - cube.xy, axis=1) > .8 * cube.side])
    points = np.vstack(obstacles)
    offsets = np.vstack((points - cube.xy, points - destination[:2]))

    def clearance(yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        x, y = abs(offsets @ np.array([[c, -s], [s, c]])).T
        # Panda pads sweep from the cube face to the outer open finger edge.
        gap = np.maximum.reduce([x - .012, cube.side / 2 - y,
                                 y - .040 - .019])
        return gap.min(initial=.01)

    across = cube.yaw - np.copysign(np.pi / 2, cube.yaw)
    return float(max((cube.yaw, across), key=clearance))


@dataclass
class Layout:
    positions: np.ndarray
    radius: float
    support: float
    relief: float
    appearance: np.ndarray | None = None

    def classify(self, rgb):
        """Appearance evidence for missing video depth, never a contact anchor."""
        if self.appearance is None:
            return np.zeros(rgb.shape[:-1], dtype=np.int8)
        return self.appearance[color_bins(rgb)]


def color_bins(rgb):
    # Quantize to allow small illumination and camera color differences.
    return (rgb.astype(np.int32) // 16) @ np.array([256, 16, 1], dtype=np.int32)


def appearance_model(observation, layout):
    counts = np.zeros((3, 16**3), dtype=int)
    for camera in observation.cameras.values():
        view = View(camera)
        height = view.height_map(camera, layout.support) / layout.relief
        classes = np.zeros_like(height, dtype=np.int8)
        classes[abs(height) < .45] = 1
        face = abs(height - 1) < .45
        points = view.xy(view.rays[face], layout.support + layout.relief)
        inside = np.zeros(len(points), dtype=bool)
        for site in layout.positions:
            inside |= np.linalg.norm(points - site, axis=1) < layout.radius
        classes[face] = inside * 2
        colors = color_bins(camera.rgb)
        for k in range(len(counts)):
            counts[k] += np.bincount(colors[classes == k], minlength=counts.shape[1])
    # Reject colors also common on the hand, background or other objects.
    result = np.zeros(counts.shape[1], dtype=np.int8)
    total = counts.sum(axis=0)
    for k, label in ((1, -1), (2, 1)):
        result[(counts[k] >= 3) & (counts[k] > .85 * total)] = label
    return result


def discs(view, heights, support, radius, lower, upper, partial=False, appearance=None):
    """Fit circles to thin patches, with optional RGB evidence in the video."""
    depth_band = (heights > lower) & (heights < upper)
    band = depth_band if appearance is None else depth_band | appearance
    for roi, blob in components(band, 15):
        measured = heights[roi][blob & depth_band[roi]]
        h = float(np.median(measured)) if measured.size else (lower + upper) / 2
        rays = view.rays[roi][blob]
        p = view.xy(rays, support + h)
        center, r = cv2.minEnclosingCircle(p.astype(np.float32))
        if radius is None:
            if h > .55 * r:  # volumetric object instead of a thin marker
                continue
        elif not .68 * radius < r < 1.35 * radius:
            continue
        # Area of one pixel on the support-parallel plane, from the pinhole Jacobian.
        dz = abs(view.origin[2] - support - h)
        pixel_area = dz**2 / (view.K[0, 0] * view.K[1, 1] * abs(np.median(rays[:, 2]))**3)
        coverage = len(p) * pixel_area / (np.pi * r**2)
        if coverage > (.28 if partial else .68):
            yield np.asarray(center), r, h, coverage


def measure_layout(observation, cube):
    """Search occupied height bands for low-profile discs and fuse the two views."""
    patches = []
    for c in observation.cameras.values():
        view = View(c)
        heights = cv2.medianBlur(view.height_map(c, cube.support), 3)
        noise = vertical_resolution(heights)
        # Infer relief from dense horizontal layers above the support. A target's
        # dimensions are measured independently of the carried object.
        foreground = heights[(heights > 3 * noise) & np.isfinite(heights)]
        levels, counts = np.unique(np.rint(foreground / (2 * noise)), return_counts=True)
        used = []
        for i in np.argsort(-counts):
            if counts[i] < 15:
                break
            level = levels[i] * (2 * noise)
            if any(abs(level - z) < 4 * noise for z in used):
                continue
            used.append(level)
            low = max(3 * noise, level - 4 * noise)
            patches.extend(discs(view, heights, cube.support, None, low, level + 4 * noise))
    if not patches:
        raise ValueError('No circular marker surfaces')
    # Repeated identical markers provide their own scale. Suppress small
    # fragments of a face that was also observed as a whole in another band.
    radius = np.median([p[1] for p in patches])
    patches = [p for p in patches if .6 * radius <= p[1] <= radius / .6]
    if not patches:
        raise ValueError('Inconsistent marker dimensions')
    groups = []
    for item in sorted(patches, key=lambda x: -x[3]):
        for group in groups:
            if np.linalg.norm(group[0][0] - item[0]) < min(item[1], group[0][1]):
                group.append(item)
                break
        else:
            groups.append([item])
    positions = [np.average([x[0] for x in g], axis=0, weights=[x[3] for x in g]) for g in groups]
    layout = Layout(np.array(positions), float(np.median([p[1] for p in patches])),
                    cube.support, float(np.median([p[2] for p in patches])))
    layout.appearance = appearance_model(observation, layout)
    return layout
