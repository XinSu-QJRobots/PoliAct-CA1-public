"""Metric measurements from the calibrated cameras."""
from dataclasses import dataclass

import cv2
import numpy as np
from poliact.perception.color import color_mask
from poliact.perception.geometry import backproject


@dataclass
class Cube:
    xy: np.ndarray
    top: float
    side: float
    yaw: float


@dataclass
class Layout:
    sites: np.ndarray
    radius: float
    surface: float
    table: float


def points(cam, mask):
    xyz, uv = backproject(cam, mask)
    # The depth buffer samples the centres of pixel cells.
    u, v = uv.T
    ray_offset = cam.camera_to_world[:3, :2] @ (.5 / cam.intrinsics.diagonal()[:2])
    return xyz + cam.depth_m[v, u, None] * ray_offset, uv


def components(cam, xyz, uv, select, minimum, smooth=False):
    mask = np.zeros(cam.depth_m.shape, np.uint8)
    u, v = uv.T
    mask[v, u] = select
    clean = cv2.medianBlur(mask, 3) if smooth else mask
    _, labels, stats, _ = cv2.connectedComponentsWithStats(clean)
    for k in np.flatnonzero(stats[1:, -1] >= minimum) + 1:
        member = (labels[v, u] == k) & select
        if member.sum() >= minimum:
            yield xyz[member]


def cube_view(cam, name, table, opening):
    xyz, uv = points(cam, color_mask(cam.rgb, name, min_saturation=.25))
    select = (xyz[:, 2] > table + .10 * opening) & (xyz[:, 2] < table + opening)
    # Validate geometry before ranking. A large same-hue patch on a flat
    # surface is a poor fit to a cube even if it dominates the image.
    candidates = []
    for obj in components(cam, xyz, uv, select, 12):
        z = np.percentile(obj[:, 2], 85)
        top = obj[np.abs(obj[:, 2] - z) < .09 * (z - table)]
        if len(top) < 8:
            continue
        centre, dims, ang = cv2.minAreaRect(top[:, :2].astype(np.float32))
        height = np.median(top[:, 2]) - table
        if min(dims) < .55 * height or max(dims) > 1.5 * height:
            continue
        error = np.linalg.norm(np.array(dims) / height - 1)
        candidates.append((error, Cube(np.array(centre), table + height, height, np.deg2rad(ang))))
    if candidates:
        return min(candidates, key=lambda q: q[0])[1]
    return None


def cube_pose(obs, name, table, opening):
    cubes = [cube_view(c, name, table, opening) for c in obs.cameras.values()]
    cubes = [q for q in cubes if q is not None]
    if not cubes:
        return None
    xy = np.mean([q.xy for q in cubes], axis=0)
    side = np.median([q.side for q in cubes])
    if any(np.linalg.norm(q.xy - xy) > .35 * side for q in cubes):
        return None
    yaw = np.angle(np.mean([np.exp(4j * q.yaw) for q in cubes])) / 4
    return Cube(xy, table + side, side, yaw)


def discs(cam, table):
    # Estimate foreground relative to local plane noise. Neither marker
    # height nor radius is inferred from the size of the carried object.
    xyz, uv = points(cam, None)
    z = xyz[:, 2]
    floor = z[np.abs(z - table) < .005]
    if len(floor) < 20:
        return
    base = np.median(floor)
    mad = np.median(abs(floor - base))
    foreground = z > base + max(.0012, 3 * mad)
    # A nearby tall object can join the foreground silhouette in an oblique
    # view. Separate thin patches by their own observed height distribution.
    layer = foreground.copy()
    best = []
    for _ in range(2):
        objects = []
        for cloud in components(cam, xyz, uv, layer, 20, smooth=True):
            xy = cloud[:, :2].astype(np.float32)
            centre, radius = cv2.minEnclosingCircle(xy)
            height = np.median(cloud[:, 2])
            if height <= table or np.percentile(cloud[:, 2], 90) - base > .5 * radius:
                continue
            hull = cv2.contourArea(cv2.convexHull(xy))
            if hull >= .60 * np.pi * radius**2:
                objects.append((np.array(centre), radius, height))
        if not objects:
            break
        if len(objects) >= len(best):
            best = objects
        top = np.median([z0 for _, _, z0 in objects])
        layer = foreground & (np.abs(z - top) < .48 * (top - base))
    yield from best


def measure_layout(obs, table):
    groups = []
    for cam in obs.cameras.values():
        for xy, r, z in discs(cam, table):
            for group in groups:
                if np.linalg.norm(group[0][0] - xy) < .7 * r:
                    group.append((xy, r, z))
                    break
            else:
                groups.append([(xy, r, z)])
    if not groups:
        return None
    sites = np.array([np.mean([p for p, _, _ in group], axis=0) for group in groups])
    radius = np.median([r for group in groups for _, r, _ in group])
    surface = np.median([z for group in groups for _, _, z in group])
    return Layout(sites, radius, surface, table)


def boundary_layout(video, live_obs, table):
    """Seed histories from the most complete view at the phase boundary."""
    initial = measure_layout(video[0], table)
    candidates = [measure_layout(video[-1], table), measure_layout(live_obs, table)]
    # Revisit the last visible moments when the arm covers the final view.
    # Prefer later frames on ties so a preceding slide cannot undo a move.
    candidates.extend(measure_layout(f, table) for f in video[-2:-6:-1])
    layouts = [q for q in candidates if q is not None]
    if not layouts:
        return initial, None
    best = max(layouts, key=lambda q: len(q.sites))
    if initial is not None and len(initial.sites) > len(best.sites):
        # Complementary occlusions may leave every frame incomplete. Recover
        # additional measured locations, respecting the observed population.
        sites = list(best.sites)
        # Backfill from the initial measurement as well. An object visible
        # only early in the video still contributes to the release sequence.
        for q in layouts + [initial]:
            for xy in q.sites:
                if (len(sites) < len(initial.sites) and
                        np.min(np.linalg.norm(np.asarray(sites)-xy, axis=1)) > 1.5*best.radius):
                    sites.append(xy)
        best = Layout(np.array(sites), best.radius, best.surface, table)
    return initial, best
