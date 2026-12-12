"""Independent height measurements for the actuator, target and moving object."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.perception.geometry import backproject


# Width of a horizontal depth cluster, allowing for millimetre quantization
# and small errors in the support fit.
BAND = .0025


@dataclass
class Patch:
    center: np.ndarray
    radius: float
    height: float
    roundness: float
    banded: bool = False

    def distance(self, other):
        return np.linalg.norm(self.center[:2] - other.center[:2])


def patch(points, heights):
    center = points.mean(axis=0)
    xy = points[:, :2] - center[:2]
    small, large = np.linalg.eigvalsh(xy.T @ xy)
    return Patch(center, np.percentile(np.linalg.norm(xy, axis=1), 95),
                 np.median(heights), small / max(large, 1e-10))


def level(heights):
    """Peak of a smoothed histogram of observed relief, in metres."""
    hist = np.bincount(np.rint(heights*1000).astype(int))
    return np.argmax(np.convolve(hist, [1, 2, 3, 2, 1], 'same')) * .001


class Surface:
    def __init__(self, obs, plane, view='front'):
        camera = obs.cameras[view]
        self.shape = camera.rgb.shape[:2]
        self.rgb = camera.rgb
        self.points, self.uv = backproject(camera)
        if view == 'wrist':
            # Measured finger envelopes in TCP coordinates. Preserve tabletop
            # objects outside the fingers at every elevation.
            local = (self.points-obs.tcp[:3]) @ Rotation.from_euler('xyz', obs.tcp[3:]).as_matrix()
            x, y, z = local.T
            offset = abs(y) - np.mean(obs.fingers_m)
            fingers = ((abs(x) < .014) & (offset > -.003) & (offset < .027)
                       & (z > -.04) & (z < .010))
            self.points, self.uv = self.points[~fingers], self.uv[~fingers]
        self.h = (self.points - plane['center']) @ plane['normal']

    def components(self, mask):
        u, v = self.uv[mask].astype(int).T
        image = np.zeros(self.shape, np.uint8)
        image[v, u] = 1
        # Bridge narrow holes for connectivity only. All fits use real points.
        image = cv2.morphologyEx(image, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(image)
        ids = labels[v, u]
        indices = np.flatnonzero(mask)
        for i in range(1, n):
            if stats[i, -1] >= 10:
                yield indices[ids == i]

    def button(self):
        # Look for a compact cap and a lower, concentric shelf. Fit the two
        # levels separately, without assuming an aspect ratio or pedestal height.
        candidates = []
        for group in self.components(self.h > 2*BAND):
            h = self.h[group]
            peak = np.percentile(h, 90)
            top = group[abs(h - peak) < BAND]
            if len(top) < 10:
                continue
            cap = patch(self.points[top], self.h[top])
            if cap.roundness < .38:
                continue
            lower = group[h < cap.height - 2*BAND]
            xy = self.points[lower, :2] - cap.center[:2]
            d = np.linalg.norm(xy, axis=1) / cap.radius
            annulus = lower[(d > 1) & (d < 2.1)]
            if len(annulus) < 8:
                continue
            z = self.h[annulus]
            shelf = self.points[annulus[abs(z-level(z)) < BAND], :2]
            if len(shelf) < max(8, .25*len(top)):
                continue
            # A neighboring disk or vertical side occupies only one side.
            if np.linalg.norm(shelf.mean(axis=0)-cap.center[:2]) < cap.radius:
                candidates.append(cap)
        return candidates[0] if len(candidates) == 1 else None

    def radial_bands(self, obj, indices):
        # A concentric marking has radial contrast that changes sign.
        # This cue breaks ties between pads without needing a specific hue.
        xy = self.points[indices, :2] - obj.center[:2]
        bins = np.floor(6*np.linalg.norm(xy, axis=1)/obj.radius)
        u, v = self.uv[indices].astype(int).T
        rgb = self.rgb[v, u].astype(float)
        profile = [rgb[bins == i].mean(axis=0) for i in range(6) if (bins == i).sum() >= 3]
        if len(profile) < 4:
            return False
        change = np.diff(profile, axis=0)
        reversal = np.max(-np.sum(change[1:] * change[:-1], axis=1))
        return bool(reversal > max(12**2, rgb.var(axis=0).sum()))

    def faces(self, cap):
        """Resolve flat layers even if the cube touches the target in projection."""
        objects = []
        for group in self.components(self.h > 2*BAND):
            remaining = group
            while len(remaining) >= 10:
                z = self.h[remaining]
                residual = abs(z-level(z))
                face = remaining[residual < BAND]
                if len(face) < max(10, .12*len(group)):
                    break
                remaining = remaining[residual > 1.5*BAND]
                obj = patch(self.points[face], self.h[face])
                if obj.roundness > .2 and obj.distance(cap) > cap.radius + .5*obj.radius:
                    obj.banded = self.radial_bands(obj, face)
                    objects.append(obj)
        return objects

    def tops(self, template, cap):
        # The cube keeps its own observed height while crossing the disk.
        for group in self.components(abs(self.h-template.height) < 1.5*BAND):
            z = self.h[group]
            top = group[abs(z - np.median(z)) < BAND]
            if len(top) < 8:
                continue
            obj = patch(self.points[top], self.h[top])
            if (obj.roundness > .2 and .5 < obj.radius/template.radius < 1.6
                    and obj.distance(cap) > cap.radius + .5*obj.radius):
                yield obj


def same_place(obj, other):
    return (abs(obj.height-other.height) < 2*BAND and
            obj.distance(other) < .3*obj.radius)


def disk_candidate(obj, cube):
    return (obj.height + 2*BAND < cube.height and obj.roundness > .55
            and obj.distance(cube) > obj.radius+cube.radius)


def separate(objects, reference):
    """Identify motion against retained anchors and keep all plausible disks."""
    fixed = [obj for obj in objects if any(same_place(obj, p) for p in reference)]
    prior = tuple(reference)
    pairs = []
    for obj in objects:
        if any(obj is p for p in fixed):
            continue
        # Keep the first anchor through small movements, so even a slow
        # departure accumulates enough displacement to resolve the role.
        similar = any(abs(obj.height-p.height) < 2*BAND and
                      .5 < obj.radius/p.radius < 1.6 for p in prior)
        reference.append(obj)
        if not similar:
            continue
        disks = [p for p in fixed if disk_candidate(p, obj)]
        if disks:
            pairs.append((disks, obj, fixed))
    return pairs[0] if len(pairs) == 1 else None


def visible_cap(obs, cap):
    """Check the exposed edge of the cap beside the fingers in either view."""
    # The face moves under load. The lower end of the closed fingers is
    # about 8 mm below the TCP, based on the wrist depth during contact.
    height = min(cap.center[2], obs.tcp[2] - .008)
    for view in ('wrist', 'front'):
        points, _ = backproject(obs.cameras[view])
        near = points[abs(points[:, 2] - height) < 2*BAND, :2]
        delta = near - cap.center[:2]
        distance = np.linalg.norm(delta, axis=1)
        surface = delta[(distance > .65*cap.radius) & (distance < 1.1*cap.radius)]
        if len(surface) >= 12 and np.linalg.norm(np.ptp(surface, axis=0)) > cap.radius:
            return True
    return False
