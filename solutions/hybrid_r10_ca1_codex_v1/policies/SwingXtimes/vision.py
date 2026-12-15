"""Metric tabletop features in calibrated live observations."""
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.linalg import norm
from poliact.contracts import NeedObservation


def cloud(camera):
    # Rendered samples are at pixel centers. Keep image adjacency for segmentation.
    d = camera.depth_m.astype(np.float32, copy=False)
    k = camera.intrinsics
    v, u = np.ogrid[:d.shape[0], :d.shape[1]]
    rays = np.stack((d * ((u + .5 - k[0, 2]) / k[0, 0]).astype('f'),
                     d * ((v + .5 - k[1, 2]) / k[1, 1]).astype('f'), d), axis=-1)
    t = camera.camera_to_world.astype('f')
    return rays @ t[:3, :3].T + t[:3, 3]


def table(ctx):
    fit = ctx.perception.estimate_support(ctx.current)
    if fit is None:
        raise NeedObservation('no horizontal support')
    z = cloud(ctx.current.cameras['front'])[:, :, 2]
    inliers = z[np.abs(z - fit['center'][2]) < .003]
    if len(inliers) < 100:
        raise NeedObservation('too few support samples')
    return float(np.median(inliers))


def components(xyz, rgb, mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    for i in range(1, n):
        u, v, w, h, count = stats[i]
        if count < 15 or min(w, h) < 3:
            continue
        box = np.s_[v:v+h, u:u+w]
        keep = labels[box] == i
        yield xyz[box][keep], rgb[box][keep]


@dataclass
class Top:
    xy: np.ndarray
    z: float
    yaw: float
    rgb: np.ndarray
    width: float
    platform: float
    points: int
    height: float
    wrist_frame: np.ndarray


def relief(xyz, floor):
    # Calibrate the noise gate separately per view. Millimeter quantization
    # can shift a low surface by an appreciable fraction of its thickness.
    h = xyz[:, :, 2] - floor
    patch = h[np.abs(h) < .0035]
    if len(patch) < 50:
        return h, .0015
    zero = np.median(patch)
    sigma = 1.48 * np.median(np.abs(patch - zero))
    return h - zero, max(.0015, 3 * sigma)


def tops(obs, floor):
    """Measure graspable tops and the button cap on its wider pedestal."""
    jaw_span = .08
    for camera in obs.cameras.values():
        xyz = cloud(camera)
        height, noise = relief(xyz, floor)
        mask = (height > noise) & (height < jaw_span)
        for pts, colors in components(xyz, camera.rgb, mask):
            high = np.percentile(pts[:, 2], 96)
            top = np.abs(pts[:, 2] - high) < max(noise, .065 * (high - floor))
            if top.sum() < 8:
                continue
            face = pts[top]
            center, dims, angle = cv2.minAreaRect(face[:, :2].copy())
            width = np.mean(dims)
            if min(dims) <= .6 * max(dims) or width >= jaw_span or high - floor < .35 * width:
                continue
            xy = np.array(center)
            yaw = (np.deg2rad(angle) + np.pi / 4) % (np.pi / 2) - np.pi / 4
            # Score lower, surrounding surfaces relative to the observed cap.
            # Vertical sides of a cube are small and usually one-sided.
            lower = pts[pts[:, 2] < floor + .8 * (high - floor), :2] - xy
            dist = norm(lower, axis=1)
            band = (dist > .57 * width) & (dist < 1.25 * width)
            vectors = lower[band] / dist[band, None]
            platform = (len(vectors) - norm(vectors.sum(0))) / len(face)
            yield Top(xy, float(np.median(face[:, 2])), yaw, np.median(colors[top], axis=0),
                      width, platform, len(face), high - floor,
                      obs.cameras['wrist'].camera_to_world)


COLORS = {'red': (1, 0, 0), 'blue': (0, 0, 1), 'green': (0, 1, 0), 'yellow': (1, 1, 0),
          'orange': (1, .55, 0), 'purple': (.65, 0, 1), 'pink': (1, .3, .65),
          'cyan': (0, 1, 1), 'magenta': (1, 0, 1)}


def ranked_top(choices, score, name):
    """Rank physical candidates by evidence across views, refine on approach."""
    groups = []
    for t in sorted(choices, key=lambda x: x.points, reverse=True):
        for group in groups:
            if norm(t.xy - group[0].xy) < .5 * t.width:
                group.append(t)
                break
        else:
            groups.append([t])
    if not groups:
        raise NeedObservation('missing ' + name)
    # Break semantic ties using visibility and proximity to the wrist axis.
    # The chosen top is independently resolved from the hover before contact.
    def rank(group):
        best = group[0]
        frame = best.wrist_frame
        offset = frame[:3, :2].T @ (np.r_[best.xy, best.z] - frame[:3, 3])
        return (np.mean([score(t) for t in group]), len(group), best.points,
                -norm(offset), *offset)
    return max(groups, key=rank)[0]


def cube(features, color, near=None):
    def error(t):
        return norm(t.rgb / max(t.rgb.max(), 1.) - COLORS[color])
    choices = [t for t in features if t.platform < .55 and error(t) < .65
               and .6 < t.width / t.height < 1.5
               and (near is None or norm(t.xy - near) < t.width * .6)]
    return ranked_top(choices, lambda t: -error(t) - .1 * abs(t.width / t.height - 1), color + ' cube')


def button(features, near=None):
    caps = [t for t in features if t.platform > .55
            and (near is None or norm(t.xy - near) < .6 * t.width)]
    return ranked_top(caps, lambda t: t.platform, 'button cap')


@dataclass
class Ring:
    xy: np.ndarray
    radius: float
    area: float
    red: float
    height: float
    contrast: float
    points: np.ndarray

    def center(self, radius):
        """Correct the center of a truncated disk using its observed full radius."""
        if self.area > .7 * np.pi * radius**2:
            return self.xy
        # The enclosing circle of a short arc is centered on its chord.
        # Its narrow PCA axis approximates the chord normal. Move inward
        # from the visible rim along that axis by one measured radius.
        offset = self.xy - self.points
        values, axes = np.linalg.eigh(np.cov(offset.T))
        normal = axes[:, 0]
        mean = normal @ offset.mean(0)
        if values[0] > .55 * values[1]:
            return self.xy
        normal *= np.sign(mean)
        shift = radius - (offset @ normal).max()
        candidate = self.xy + normal * max(0., shift)
        # Reject a correction that would put observed points outside the rim.
        if norm(self.points - candidate, axis=1).max() > 1.1 * radius:
            return self.xy
        return candidate

    @property
    def quality(self):
        return self.area / (np.pi * self.radius**2) + 2 * min(.3, self.contrast)


def disks(camera, floor, templates=None):
    """Find shallow disks and measure radial bands in their own metric frame."""
    xyz = cloud(camera)
    h, noise = relief(xyz, floor)
    mask = (h > noise) & (camera.depth_m > 0)
    if templates is None:
        # Separate adjoining silhouettes at steps up to a taller surface.
        high = cv2.dilate(np.where(mask, h, 0.), np.ones((3, 3), np.uint8))
        mask &= (high - h < 2 * noise)
    else:
        # Accommodate relief changes when the disk lights up. Exclude the
        # gripper and other high surfaces even if touching in projection.
        mask &= np.logical_or.reduce([np.abs(h - t.height) < .15 * t.radius + noise for t in templates])
    for pts, rgb in components(xyz, camera.rgb, mask):
        xy = pts[:, :2].copy()
        center, r = cv2.minEnclosingCircle(xy)
        z = np.median(pts[:, 2]) - floor
        if z > .5 * r or np.std(pts[:, 2]) > max(noise, .05 * r):
            continue
        area = cv2.contourArea(cv2.convexHull(xy))
        if area < .32 * np.pi * r**2:
            continue
        # Alternating peaks of the radial profile distinguish a target
        # from a plain circular coaster or a monotone lighting gradient.
        index = np.minimum((norm(xy - center, axis=1) / r * 10).astype(int), 9)
        brightness = np.minimum(rgb[:, 1], rgb[:, 2]).astype(float)
        counts = np.bincount(index)
        profile = np.bincount(index, weights=brightness)[counts > 0] / counts[counts > 0]
        variation = np.abs(np.diff(profile)).sum() - abs(profile[-1] - profile[0])
        contrast = variation / (4 * max(profile.max(), 1.))
        # Compare to local white stripes so additive red light on gray
        # cannot stand in for the much darker G/B channels of active bands.
        gb = np.maximum(rgb[:, 1], rgb[:, 2]).astype(float)
        red = np.mean((rgb[:, 0] > 1.8 * gb) & (gb < .64 * np.percentile(gb, 85)))
        yield Ring(np.array(center), r, area, red, z, contrast, xy)


def footprints(obs, floor, templates=None):
    hits = [h for c in obs.cameras.values() for h in disks(c, floor, templates)]
    rings = []
    for hit in sorted(hits, key=lambda r: r.quality, reverse=True):
        for ring in rings:
            if norm(hit.xy - ring.xy) <= max(hit.radius, ring.radius):
                # Keep the most complete outline, but the other view may
                # expose active stripes that the gripper covers in this one.
                if hit.radius >= .7 * ring.radius:
                    ring.red = max(ring.red, hit.red)
                break
        else:
            rings.append(hit)
    return rings


def initial_rings(obs, floor):
    rings = footprints(obs, floor)
    if len(rings) < 2:
        raise NeedObservation('unresolved pair of concentric targets')
    # Assign sides once. Break equal appearance scores using measured
    # separation along the initial wrist's left/right axis.
    right = obs.cameras['wrist'].camera_to_world[:2, 0]
    def rank(pair):
        a, b = pair
        return (a.quality + b.quality, abs((a.xy - b.xy) @ right),
                -abs(a.radius - b.radius), -norm(a.xy - b.xy))
    pairs = ((a, b) for i, a in enumerate(rings) for b in rings[i+1:])
    return sorted(max(pairs, key=rank), key=lambda r: r.xy @ right)


def observe_rings(obs, floor, previous, templates, *, reobserved=False):
    """Jointly assign visible disks, including the one not being pursued."""
    hits = footprints(obs, floor, templates)
    options = []
    for last, t in zip(previous, templates):
        scores = {}
        for j, hit in enumerate(hits):
            d = norm(hit.xy - last) / t.radius
            size_error = abs(hit.radius / t.radius - 1.)
            if size_error > .28 or (d > 1. and hit.contrast < .25 * t.contrast):
                continue
            # A soft displacement cost still permits a large dodge. Retain
            # distance ordering even on long gaps with only one visible disk.
            scores[j] = hit.quality - 2 * size_error - .45 * d
        options.append(scores)
    left, right = options
    pairs = [(left[i] + right[j], i, j) for i in left for j in right if i != j]
    if pairs:
        # Marginalize uncertainty independently. A tie on one side gives
        # no reason to withhold a measurement shared by all good matches.
        if reobserved:
            # After changing viewpoint, approach the best measured pair.
            # Counting still requires stationary activation in subsequent views.
            _, i, j = max(pairs, key=lambda p: (p[0], -norm(hits[p[1]].xy - previous[0]),
                                                -norm(hits[p[2]].xy - previous[1])))
            return hits[i], hits[j]
        best = max(pairs)[0]
        plausible = [p for p in pairs if p[0] >= best - .12]
        result = []
        for col in (1, 2):
            matched = {p[col] for p in plausible}
            result.append(hits[matched.pop()] if len(matched) == 1 else None)
        return tuple(result)
    else:
        singles = sorted(((v, s, j) for s, group in enumerate(options)
                          for j, v in group.items()), reverse=True)
        if singles and (reobserved or len(singles) == 1 or singles[0][0] - singles[1][0] > .12):
            _, s, j = singles[0]
            return (hits[j], None) if s == 0 else (None, hits[j])
    return None, None
