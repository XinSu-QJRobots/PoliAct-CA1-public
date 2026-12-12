"""Recover the raised marker lattice and read cap activation in RGB-D."""
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import connected_components

from poliact.contracts import NeedObservation
from poliact.perception.geometry import backproject, project


def cloud(camera):
    # Renderer samples pixel centers. Put integer backprojection rays there.
    k = camera.intrinsics.copy()
    k[:2, 2] -= .5
    xyz, uv = backproject(replace(camera, intrinsics=k))
    image = np.full((*camera.rgb.shape[:2], 3), np.nan)
    image[uv[:, 1], uv[:, 0]] = xyz
    return image


def mode_z(z, bin_m=.001):
    vals, counts = np.unique(np.rint(z / bin_m), return_counts=True)
    if not len(vals):
        raise NeedObservation('No depth returns')
    peak = vals[np.argmax(counts)] * bin_m
    return np.median(z[np.abs(z - peak) < 1.5 * bin_m])


def surfaces(image, support):
    # Segment by observed table noise, then find the flat top of each
    # component separately. Activated caps can stand higher than their peers.
    z = image[:, :, 2]
    floor = z[abs(z - support) < .006]
    if not len(floor):
        return []
    noise = 1.48 * np.median(abs(floor - np.median(floor)))
    mask = z > np.median(floor) + max(.001, 4 * noise)
    if not mask.any():
        return []
    # Slice out the most common raised plane before labeling. That keeps
    # an occluding arm or shaft from joining several nearby dots in 2-D.
    width = max(.0014, 2.3 * noise)
    main = mask & (abs(z - mode_z(z[mask])) < width)
    found = []
    for region in (main, mask):
        filled = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(filled)
        for i in np.flatnonzero(stats[1:, -1] >= 8) + 1:
            pts = image[(labels == i) & region]
            if len(pts) < 6:
                continue
            top = mode_z(pts[:, 2])
            cap = pts[abs(pts[:, 2] - top) < width]
            if len(cap) < max(6, .35 * len(pts)):
                continue
            radii = np.sqrt(4 * np.maximum(0, np.linalg.eigvalsh(np.cov(cap[:, :2].T))))
            if radii[0] > .4 * radii[1]:
                found.append((*cap.mean(axis=0), radii.mean()))
    return found


def lattice(samples, reference=0.):
    """Fit orthogonal axes modulo quarter turns, with a pitch per axis."""
    if len(samples) < 4:
        raise NeedObservation('Too few visible dot surfaces')
    samples = np.array(sorted(map(tuple, samples)))
    radius = np.median(samples[:, 3])
    samples = samples[np.abs(samples[:, 3] - radius) < .45 * radius]
    d = cdist(samples[:, :2], samples[:, :2])
    n, group = connected_components(d < radius)
    if n < 4:
        raise NeedObservation('Insufficient distinct landmarks')
    points = np.array([np.median(samples[group == k, :3], axis=0) for k in range(n)])
    z = points[:, 0] + 1j * points[:, 1]
    diff = z[None, :] - z[:, None]
    d = abs(diff)
    np.fill_diagonal(d, np.inf)
    near = np.median(d.min(axis=0))
    edges = diff[abs(d - near) < .16 * near]
    if not len(edges):
        raise NeedObservation('No repeated neighbor distance')
    # Select the smallest rotation relative to the demonstration axes.
    theta = reference + np.angle(np.mean(np.exp(4j * (np.angle(edges) - reference)))) / 4
    q = z * np.exp(-1j * theta)
    coords = np.c_[q.real, q.imag]
    adjacent = np.zeros((n, n), bool)
    delta = np.abs(coords[:, None] - coords[None, :])
    pitches = []
    for axis, transverse in [(0, 1), (1, 0)]:
        along = np.where((delta[:, :, transverse] < .2 * near) & (d > .5 * near),
                         delta[:, :, axis], np.inf)
        np.fill_diagonal(along, np.inf)
        nearest = along.min(axis=0)
        if not np.isfinite(nearest).any():
            raise NeedObservation('Missing grid axis')
        pitch = np.median(nearest[np.isfinite(nearest)])
        adjacent |= abs(along - pitch) < .16 * pitch
        pitches.append(pitch)
    coords /= pitches
    _, group = connected_components(adjacent)
    keep = group == np.bincount(group).argmax()
    coords = coords[keep]
    phase = np.angle(np.mean(np.exp(2j * np.pi * coords), axis=0)) / (2 * np.pi)
    fractional = coords - phase
    cell = np.rint(fractional).astype(int)
    valid = np.linalg.norm(fractional - cell, axis=1) < .16
    cell = cell[valid]
    if len(cell) < 4 or len(np.unique(cell, axis=0)) != len(cell):
        raise NeedObservation('Ambiguous lattice positions')
    cell -= cell.min(axis=0)
    A = np.c_[np.ones(len(cell)), cell]
    fit, _, rank, _ = np.linalg.lstsq(A, z[keep][valid], rcond=None)
    if rank != 3:
        raise NeedObservation('Incomplete grid basis')
    height = np.median(points[keep][valid, 2])
    # Joint denoising of measured centers only. Never fill missing dots.
    centers = {tuple(ij): np.array([v.real, v.imag, height]) for ij, v in zip(cell, A @ fit)}
    return centers, radius, fit[1]


@dataclass
class Board:
    dots: dict
    radius: float
    step: complex
    support: float
    front: object
    views: tuple

    def open_edges(self):
        """Which borders could hide another full line of dots?

        Test for free space at the adjacent grid sites. These probes are
        solely for rejecting impossible registrations, never for motion.
        """
        cells = np.array(list(self.dots))
        points = np.array(list(self.dots.values()))
        basis = np.linalg.lstsq(np.c_[np.ones(len(cells)), cells], points, rcond=None)[0]
        edges = []
        for axis, size in enumerate(self.shape):
            for side in (-1, size):
                row = np.arange(self.shape[1 - axis])
                sites = np.c_[np.full(len(row), side), row]
                if axis == 1:
                    sites = sites[:, ::-1]
                edges.append(np.c_[np.ones(len(row)), sites] @ basis)
        probes = np.vstack(edges)
        empty = np.zeros(len(probes), bool)
        # A depth hole or a flying pixel cannot establish free space. Test a
        # neighborhood inside each hypothetical cap in each view.
        xy = (np.indices((3, 3)).reshape(2, -1).T - 1) * (.4 * self.radius)
        disk = np.c_[xy, np.zeros(len(xy))]
        sites = (probes[:, None, :] + disk).reshape(-1, 3)
        for camera in self.views:
            uv, depth = project(camera, sites)
            h, w = camera.rgb.shape[:2]
            u, v = uv.T
            ok = (depth > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
            pixel = v[ok].astype(int) * w + u[ok].astype(int)
            seen = camera.depth_m.reshape(-1)[pixel]
            free = np.full(len(sites), -1)
            beyond = seen > depth[ok] + .5 * (sites[ok, 2] - self.support)
            free[ok] = np.where(beyond, pixel, -1)
            for i, row in enumerate(free.reshape(len(probes), -1)):
                hits = row[row >= 0]
                if len(hits) > len(row) / 2 and len(np.unique(hits)) >= 3:
                    empty[i] = True
        lines = np.split(empty, np.cumsum(list(map(len, edges)))[:-1])
        return np.array([not line.any() for line in lines]).reshape(2, 2)

    @property
    def shape(self):
        return tuple(np.max(list(self.dots), axis=0) + 1)

    @classmethod
    def observe(cls, obs, reference=0., extra=()):
        # Estimate support from the first intact front view. If that camera
        # is unavailable throughout, use the moving wrist views.
        views = tuple(f.cameras[name] for name in ('front', 'wrist') for f in (obs, *extra))
        samples = []
        table = None
        for camera in views:
            xyz = cloud(camera)
            z = xyz[:, :, 2]
            valid = z[np.isfinite(z)]
            if not len(valid):
                continue
            if table is None:
                table = mode_z(valid)
            samples.extend(surfaces(xyz, table))
        return cls(*lattice(samples, reference), table, obs.cameras['front'], views)

    def refine(self, key, camera):
        """Localize a stalled target again in the close wrist view."""
        xyz = cloud(camera)
        p, r = self.dots[key], self.radius
        mask = ((np.linalg.norm(xyz[:, :, :2] - p[:2], axis=2) < 1.8 * r) &
                (abs(xyz[:, :, 2] - p[2]) < .2 * r))
        cap = xyz[mask]
        if len(cap) < 20:
            return None
        # Pixel area on a horizontal plane scales as depth cubed. Trim
        # outlying trail pixels and require a resolved disk in both axes.
        weights = camera.depth_m.reshape(mask.shape)[mask] ** 3
        center = np.average(cap, axis=0, weights=weights)
        core = np.linalg.norm(cap[:, :2] - center[:2], axis=1) < 1.1 * r
        if core.sum() < 20:
            return None
        center = np.average(cap[core], axis=0, weights=weights[core])
        radii = 2 * np.sqrt(np.linalg.eigvalsh(np.cov(cap[core, :2].T, aweights=weights[core])))
        if np.all(abs(radii - r) < .25 * r) and np.linalg.norm(center - p) < .75 * r:
            return center
        return None

    def patch(self, key, camera=None):
        # Project an interior disk so a temporarily obscured cap can be
        # checked again after the initial observation or from the wrist.
        if camera is None:
            camera = self.front
        point = self.dots[key]
        xy = np.indices((13, 13)).reshape(2, -1).T - 6
        xy = xy[np.linalg.norm(xy, axis=1) <= 6] * (.75 * self.radius / 6)
        uv, depth = project(camera, point + np.c_[xy, np.zeros(len(xy))])
        h, w = camera.rgb.shape[:2]
        u, v = uv.T
        ok = (depth > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
        u, v = np.unique(uv[ok].astype(int), axis=0).T
        # Cache ray z coefficients for reading the changing height of the cap.
        T = camera.camera_to_world
        rays = np.c_[u + .5, v + .5, np.ones(len(u))] @ np.linalg.inv(camera.intrinsics).T
        return v, u, rays @ T[2, :3], T[2, 3] - point[2], self.radius


def cap_state(obs, patch, view='front'):
    """Read chroma and height on the cap itself, excluding occluding pixels."""
    v, u, rz, dz, radius = patch
    if len(v) < 3:
        return None
    cam = obs.cameras[view]
    rise = (dz + cam.depth_m.reshape(cam.rgb.shape[:2])[v, u] * rz) / radius
    surface = (rise > -.2) & (rise < .65)
    if surface.sum() < max(3, len(u) / 4):
        return None
    r, g, b = cam.rgb[v[surface], u[surface]].astype(float).T
    chroma = (r - np.maximum(g, b)) / (r + 5.)
    return np.array([np.percentile(chroma, 70), np.median(rise[surface])])


def active(state):
    return state is not None and (state[0] > .22 or state[1] > .14)


def painted(obs, patch, view='front'):
    return active(cap_state(obs, patch, view))
