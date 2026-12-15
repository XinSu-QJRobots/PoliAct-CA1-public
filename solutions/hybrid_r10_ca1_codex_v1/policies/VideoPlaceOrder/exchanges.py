"""Table-plane observations and optional paired motion constraints."""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np


class TableView:
    """Occupancy in the narrow layer containing the marker tops."""

    def __init__(self, layout, extra=()):
        r = layout.radius
        self.z = layout.surface
        self.tolerance = .47 * (self.z - layout.table)
        self.pitch = r / 6
        bounds = np.vstack([layout.sites, *extra])
        self.origin = bounds.min(axis=0) - 6*r
        self.shape = tuple(np.ceil((bounds.max(axis=0) + 6*r - self.origin) / self.pitch).astype(int))
        self.transform = np.array([[self.pitch, 0, self.origin[0]],
                                   [0, self.pitch, self.origin[1]], [0, 0, self.z]])
        self.background = np.ones(self.shape[::-1], np.float32)
        for point in self.index(layout.sites):
            cv2.circle(self.background, tuple(point), 7, 0, -1)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)).astype(np.float32)
        self.kernel /= self.kernel.sum()

    def index(self, xy):
        return np.rint((xy - self.origin) / self.pitch).astype(int)

    def coverage(self, cam):
        rot, pos = cam.camera_to_world[:3, :3], cam.camera_to_world[:3, 3]
        plane = self.transform.copy()
        plane[:, 2] -= pos
        k = cam.intrinsics.copy()
        k[:2, 2] -= .5
        h = k @ rot.T @ plane
        d = cam.depth_m
        v, u = np.ogrid[:d.shape[0], :d.shape[1]]
        dz = (rot[2, 0] * (u - k[0, 2]) / k[0, 0] +
              rot[2, 1] * (v - k[1, 2]) / k[1, 1] + rot[2, 2])
        mask = (np.abs(d * dz + pos[2] - self.z) < self.tolerance) & (d > 0)
        return cv2.warpPerspective(mask.astype(np.float32), h, self.shape,
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def measure(self, obs):
        cover = np.maximum.reduce([self.coverage(c) for c in obs.cameras.values()])
        return (cv2.filter2D(cover, -1, self.kernel),
                cv2.filter2D(cover*self.background, -1, self.kernel))

    def peaks(self, area):
        # Non-maximum suppression in metres, including locations with no
        # corresponding site in either the first or last frame.
        smooth = cv2.GaussianBlur(area, (5, 5), 1.2)
        local = cv2.dilate(smooth, np.ones((13, 13), np.uint8))
        y, x = np.where((smooth == local) & (smooth > .52))
        peaks = []
        for i in np.argsort(-smooth[y, x]):
            xy = self.origin + self.pitch * np.array([x[i], y[i]])
            if all(np.linalg.norm(xy - p) > 7*self.pitch for p in peaks):
                peaks.append(xy)
        return np.asarray(peaks).reshape(-1, 2)


def duration_estimate(strength, times):
    active = strength > .48
    edges = np.diff(np.r_[False, active, False].astype(int))
    a, b = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    dt = np.median(np.diff(times))
    spans = times[b - 1] - times[a] + dt
    if np.any(b - a >= 2):
        return np.percentile(spans[b - a >= 2], 65) / .60
    # A single off-site maximum can be bracketed by two partial moves.
    return 3*dt if len(spans) else 0.


@dataclass
class Exchange:
    time: float
    ends: tuple
    period: float
    bow: float
    score: float

    def points(self, t, layout):
        a, b = layout.sites[list(self.ends)]
        d = b - a
        normal = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        u = np.clip(.5 + (t - self.time) / self.period, 0., 1.)
        angle = np.pi * u*u*(3 - 2*u)
        delta = d/2 * np.cos(angle) + self.bow * normal * layout.radius * np.sin(angle)
        return np.array([(a+b)/2 + delta, (a+b)/2 - delta])


def paired_paths(grid, layout, stamps, resting, moving):
    """Find high-support paired arcs to bridge crossings and occlusions.

    Other motion is associated directly between consecutive measurements.
    """
    sites = layout.sites
    if len(stamps) < 3 or len(sites) < 2:
        return []
    moving = np.maximum(moving - np.median(moving, axis=0), 0.)
    duration = duration_estimate(moving.max(axis=(1, 2)), stamps)
    if not duration:
        return []
    a, b = np.asarray(list(combinations(range(len(sites)), 2))).T
    axis = sites[b] - sites[a]
    normal = np.stack([-axis[:, 1], axis[:, 0]], axis=1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    centre = (sites[a] + sites[b]) * .5
    dt = np.median(np.diff(stamps))
    times = np.arange(stamps[0], stamps[-1], min(dt, duration / 36))
    scores = np.zeros((len(times), len(a)))
    periods, bows = np.zeros_like(scores), np.zeros_like(scores)
    for period in duration * np.geomspace(2/3, 1.5, 5):
        # Group real observation times by candidate midpoint. Include the
        # shoulders of the motion when sampling is sparse.
        window = max(.30 * period, dt)
        lo = np.searchsorted(stamps, times - window)
        hi = np.searchsorted(stamps, times + window, side='right')
        rows = np.flatnonzero(hi - lo >= 2)
        if not len(rows):
            continue
        counts = hi[rows] - lo[rows]
        starts = counts.cumsum() - counts
        centre_ids = np.repeat(rows, counts)
        ti = np.repeat(lo[rows] - starts, counts) + np.arange(len(centre_ids))
        phase = np.clip(.5 + (stamps[ti] - times[centre_ids]) / period, 0., 1.)
        angle = np.pi * phase**2 * (3 - 2*phase)
        along = np.cos(angle)[:, None, None] * axis / 2
        across = np.sin(angle)[:, None, None] * normal * layout.radius
        # Discount hypotheses leaving clearly stationary markers unexplained.
        # Near the shoulders even a moving marker can overlap its rest site.
        # Weight the visible middle most, especially for a single sampled peak.
        weight = np.sin(angle)[:, None]
        mass = np.add.reduceat(weight, starts, axis=0)
        penalty = (resting[:, a] + resting[:, b])[ti] * .35
        for bow in (-5.5, -4, -2.5, 2.5, 4, 5.5):
            delta = along + bow * across
            values = -penalty
            for path in (centre + delta, centre - delta):
                u, v = np.moveaxis(grid.index(path), -1, 0)
                values += moving[ti[:, None], v, u] * .5
            arc = np.add.reduceat(values * weight, starts, axis=0) / np.maximum(mass, 1.)
            improve = arc > scores[rows]
            periods[rows] = np.where(improve, period, periods[rows])
            bows[rows] = np.where(improve, bow, bows[rows])
            scores[rows] = np.maximum(scores[rows], arc)
    out = []
    while scores.max() > .30:
        row, col = np.unravel_index(scores.argmax(), scores.shape)
        i, j = int(a[col]), int(b[col])
        conflict = (a == i) | (b == i) | (a == j) | (b == j)
        simultaneous = abs(times - times[row]) < .30 * duration
        other = conflict & (np.arange(len(a)) != col)
        if not np.any(scores[np.ix_(simultaneous, other)] >= .95 * scores[row, col]):
            out.append(Exchange(times[row], (i, j), periods[row, col], bows[row, col], scores[row, col]))
        scores[np.ix_(abs(times - times[row]) < .7 * duration, conflict)] = 0.
    return sorted(out, key=lambda e: -e.time)
