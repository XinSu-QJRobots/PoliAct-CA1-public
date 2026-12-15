"""Calibrated tabletop geometry. Distances are in metres."""
from dataclasses import dataclass

import cv2
import numpy as np


def cloud(camera):
    # Depth samples are at pixel centres. Use the same convention on both views.
    k = camera.intrinsics.astype(np.float32)
    t = camera.camera_to_world
    y, x = np.indices(camera.depth_m.shape, dtype=np.float32)
    rays = np.stack(((x + .5 - k[0, 2]) / k[0, 0],
                     (y + .5 - k[1, 2]) / k[1, 1], np.ones_like(x)), -1)
    return (rays @ t[:3, :3].astype(np.float32).T) * camera.depth_m.astype(np.float32, copy=False)[..., None] + t[:3, 3].astype(np.float32)


def components(xyz, rgb, mask, min_area=10):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    for j in range(1, n):
        x, y, w, h, area = stats[j]
        if area < min_area:
            continue
        box = np.s_[y:y+h, x:x+w]
        valid = labels[box] == j
        yield xyz[box][valid], rgb[box][valid]


@dataclass
class Cube:
    xy: np.ndarray
    yaw: float
    rgb: np.ndarray
    quality: float
    top: float


def square_angle(theta):
    return (theta + np.pi/4) % (np.pi/2) - np.pi/4


def peaks(z):
    """Horizontal planes within the range of graspable edge lengths."""
    hist, edges = np.histogram(z, bins=np.arange(.009, .085, .001))
    hist = np.convolve(hist, [1, 2, 1], 'same')
    while hist.max() >= 20:
        i = hist.argmax()
        height = edges[i] + .0005
        yield float(np.median(z[np.abs(z - height) < .002]))
        hist[max(0, i-2):i+3] = 0


def neutral(rgb):
    # Relative chroma tolerates exposure changes and a white balance cast.
    return np.ptp(rgb, axis=-1) < .34 * rgb.max(-1) + 5


class Table:
    def __init__(self, ctx):
        self.button = None
        self.heights = []
        self.side = None
        obs = ctx.current
        estimate = ctx.perception.estimate_support(obs)
        self.base = None
        if estimate is not None:
            z = np.concatenate([cloud(c)[..., 2].ravel() for c in obs.cameras.values()])
            floor = z[np.abs(z - estimate['center'][2]) < .005]
            if len(floor) >= 12:
                self.base = float(np.median(floor))
                self.button = self.find_button(obs)

    def find_button(self, obs, near=None):
        """Measure a gray cap centred over a wider, lighter, raised base."""
        scores = []
        for c in obs.cameras.values():
            p = cloud(c)
            z = p[..., 2] - self.base
            gray = neutral(c.rgb)
            # Cap and base are both neutral. The lower surface surrounds the
            # cap and is brighter. No absolute gray level identifies either.
            for h in peaks(z[gray]):
                cap = (np.abs(z - h) < .09*h) & gray
                for pts, colors in components(p, c.rgb, cap):
                    xy, wh, _ = cv2.minAreaRect(pts[:, :2].copy())
                    center = np.array(xy)
                    if min(wh) < .75*h or max(wh) > 1.65*h:
                        continue
                    if near is not None and np.linalg.norm(center - near[:2]) > .45*h:
                        continue
                    # The round cap has no square corners. Its housing does.
                    # Test both boundaries even if exposure clips both colors.
                    _, radius = cv2.minEnclosingCircle(pts[:, :2].copy())
                    if 2*radius > 1.21*max(wh):
                        continue
                    base = (z > .28*h) & (z < .68*h) & gray
                    light = c.rgb.mean(-1) >= .85*np.median(colors)
                    offsets = (p[base & light, :2] - center) / h
                    dist = np.linalg.norm(offsets, axis=1)
                    rim = offsets[(dist > .63) & (dist < 1.75)].astype(np.float32)
                    if len(rim) < 12 or np.linalg.norm(rim.mean(axis=0)) > .75:
                        continue
                    _, size, _ = cv2.minAreaRect(rim)
                    fill = cv2.contourArea(cv2.convexHull(rim)) / max(.01, np.prod(size))
                    if min(size) > 1.6 and fill > .89:
                        scores.append((len(rim)*fill, np.r_[center, np.median(pts[:, 2])]))
        return max(scores, key=lambda s: s[0])[1] if scores else None

    def cubes(self, camera, discover):
        p = cloud(camera)
        z = p[..., 2] - self.base
        out = []
        heights = list(self.heights)
        if discover:
            for h in peaks(z):
                if all(abs(h - v) > .05*v for v in heights):
                    heights.append(h)
        for h in heights:
            mask = np.abs(z - h) < .11*h
            if self.button is not None:
                offset = p[mask, :2] - self.button[:2]
                mask[mask] = np.linalg.norm(offset, axis=1) > .93*(self.button[2] - self.base)
            for pts, colors in components(p, camera.rgb, mask):
                xy, wh, angle = cv2.minAreaRect(pts[:, :2].copy())
                short, long = np.sort(wh) / h
                if not (.5 < short and .73 < long < 1.28):
                    continue
                top = np.median(pts[:, 2])
                if abs(top - self.base - h) > .07*h:
                    continue
                quality = 1 - max(abs(1-short), abs(1-long))
                out.append(Cube(np.array(xy), square_angle(np.deg2rad(angle)),
                                np.median(colors, axis=0), quality, float(top)))
        return out

    def observe(self, obs, discover=False):
        if self.base is None:
            return []
        candidates = [b for cam in obs.cameras.values() for b in self.cubes(cam, discover)]
        blocks = []
        for cube in sorted(candidates, key=lambda b: -b.quality):
            h = cube.top - self.base
            if any(np.linalg.norm(cube.xy - b.xy) < .7*max(h, b.top-self.base) for b in blocks):
                continue
            blocks.append(cube)
            if discover and cube.quality > .72 and all(abs(h-v) > .05*v for v in self.heights):
                self.heights.append(h)
        if discover and blocks:
            self.side = float(np.median([b.top for b in blocks]) - self.base)
        return blocks


def highlights(table, obs, blocks):
    """Measure low, light, disc-like geometry around each current top.

    Normalize votes by the full projected annulus, including off-image parts.
    A sliver in the wrist image cannot outvote a clear front observation.
    This absolute test also works on the first available cue frame.
    """
    scores = np.zeros(len(blocks))
    if not blocks:
        return scores
    centers = np.array([b.xy for b in blocks])
    sides = np.array([b.top - table.base for b in blocks])
    for c in obs.cameras.values():
        p = cloud(c)
        # The cue is a raised plane. Use geometry for ownership and allow
        # chromatic illumination, including saturated highlights.
        low = (p[..., 2] > table.base + .07*min(sides)) & (p[..., 2] < table.base + .55*max(sides))
        pts = p[low]
        if table.button is not None:
            r = np.linalg.norm(pts[:, :2] - table.button[:2], axis=1)
            pts = pts[r > 1.65*(table.button[2] - table.base)]
        # Each point votes for at most one annulus, even for merged discs.
        distances = np.linalg.norm(pts[:, None, :2] - centers, axis=2) / sides
        owners = distances.argmin(axis=1)
        t = c.camera_to_world
        k = c.intrinsics
        for j, b in enumerate(blocks):
            side = b.top - table.base
            z = table.base + .25*side
            depth = (np.r_[b.xy, z] - t[:3, 3]) @ t[:3, 2]
            if depth <= 0:
                continue
            density = k[0, 0]*k[1, 1]*abs(t[2, 3] - z)/depth**3
            area = density*np.pi*(1.16**2 - .68**2)*side**2
            r = distances[:, j]
            height = (pts[:, 2] - table.base) / side
            votes = pts[(owners == j) & (r > .68) & (r < 1.16) & (height > .09) & (height < .54)]
            if not len(votes):
                continue
            level = np.median(votes[:, 2])
            plane = votes[abs(votes[:, 2] - level) < .08*side, :2] - b.xy
            angles = np.arctan2(plane[:, 1], plane[:, 0])
            coverage = np.histogram(angles, bins=12, range=(-np.pi, np.pi))[0]
            # Retain partial discs for cross-view and count-based ranking.
            # Concentration in a narrow arc weakens the vote continuously.
            sectors = np.count_nonzero(coverage)
            confidence = min(1., sectors / 6.) * min(1., len(plane) / 8.)
            strength = len(plane) / max(20, area) * confidence
            scores[j] = max(scores[j], strength)
    return scores
