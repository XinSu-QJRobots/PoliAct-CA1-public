"""Table-relative surfaces of the fixed switch, exposed blocks and cover handles."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from poliact.perception.geometry import backproject
from poliact.contracts import NeedObservation


def cloud(cam):
    # Depth samples represent pixel centres. Keep the grid for connectivity.
    p, uv = backproject(cam)
    x, y = uv.T.astype(int)
    shift = cam.camera_to_world[:3, :2] @ (.5 / np.diag(cam.intrinsics)[:2])
    grid = np.full((*cam.depth_m.shape, 3), np.nan)
    grid[y, x] = p + cam.depth_m[y, x, None] * shift
    return grid


def components(mask, minimum=8):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for i in range(1, n):
        x, y, w, h, size = stats[i]
        if size >= minimum:
            v, u = np.where(labels[y:y+h, x:x+w] == i)
            yield v + y, u + x


def level(z, tol):
    """Estimate the most densely sampled plane, ignoring side walls."""
    bins = np.rint((z - z.min()) / tol).astype(int)
    peak = z.min() + tol * np.argmax(np.bincount(bins))
    return np.median(z[np.abs(z - peak) <= tol])


def switch(obs, floor):
    # The switch is the squat two-level structure visible before the reveal.
    candidates = []
    for cam in obs.cameras.values():
        grid = cloud(cam)
        h = grid[:, :, 2] - floor
        # Noise clearance and the actual height of the raised hand bound
        # the search. Check the proportions of each candidate independently.
        # Delete depth discontinuities between structures that touch only
        # in image space (e.g. an occluding post against the button).
        fg = (h > .007) & (h < obs.tcp[2] - floor - .03)
        d = np.where(fg, cam.depth_m, np.inf).astype(np.float32)
        near = cv2.erode(d, np.ones((3, 3), np.uint8))
        for ix in components(fg & (d / 1.12 < near), 24):
            p = grid[ix]
            z = p[:, 2] - floor
            height = np.percentile(z, 96)
            top = p[z > height * .78]
            ring = p[(z > .31 * height) & (z < .67 * height)]
            if len(ring) < 5 or len(top) < 7:
                continue
            centre = np.median(top, axis=0)
            centre[:2] = np.mean(top[:, :2], axis=0)
            radius = np.linalg.norm(top[:, :2] - centre[:2], axis=1)
            rim = np.linalg.norm(ring[:, :2] - centre[:2], axis=1)
            outer = np.percentile(radius, 95)
            # A cube wall projects at the edge of its own top, while the
            # base of a switch extends beyond the entire footprint of its cap.
            if .36 < outer / height < 1 and np.median(rim) > outer * 1.08:
                support = np.sum(abs(ring[:, 2] - np.median(ring[:, 2])) < height * .07)
                candidates.append((support * len(top), centre))
    if not candidates:
        raise NeedObservation('No raised switch with surrounding base')
    best = max(candidates, key=lambda p: p[0])[1]
    return np.mean([p for _, p in candidates if np.linalg.norm(p-best) < .012], axis=0)


def pigment(rgb):
    """Separate saturated primaries from e.g. orange, yellow and purple."""
    r, g, b = np.median(rgb, axis=0).astype(float)
    low, mid, high = sorted((r, g, b))
    if high < 55:
        return 'black'
    if high - low < high * .29:
        return 'white' if high > 185 else 'gray'
    # Primary hues within 15 degrees of a channel axis. Compare channel
    # differences to suppress common lighting offsets and gain changes.
    if mid - low < .25 * (high - low):
        return ('red', 'green', 'blue')[np.argmax((r, g, b))]
    if low == b:
        return 'yellow' if g > .84 * r else 'orange'
    if low == g:
        return 'purple'
    return None


@dataclass(eq=False)
class Face:
    xy: np.ndarray
    z: float
    yaw: float
    width: float
    quality: float
    color: str = ''
    seen: float = 0.


def layers(height, eligible):
    """Resolve the horizontal surface modes from this view's height histogram."""
    # Aggregate over a few depth quantization levels. Suppression separates
    # adjacent strata while retaining small, isolated tops.
    dz = .002
    bins = np.rint(height[eligible] / dz).astype(int)
    if len(bins) < 8:
        return
    counts = np.bincount(bins)
    mass = np.convolve(counts, [1, 2, 1], mode='same')
    peaks = []
    while mass.max() >= 12:
        j = int(np.argmax(mass))
        peaks.append(j * dz)
        mass[max(0,j-4):j+5] = 0
    for h in sorted(peaks, reverse=True):
        yield eligible & (abs(height - h) <= 2 * dz)


def surface(p, rgb, floor, opening):
    z = level(p[:, 2], .0015)
    at_top = abs(p[:, 2] - z) < .0022
    xy = p[at_top, :2]
    if len(xy) < 7:
        return None
    centre, sizes, degrees = cv2.minAreaRect(xy.astype(np.float32))
    small, large = sorted(sizes)
    if large > opening or small < .28 * large or small < .10 * opening:
        return None
    # A cube is about as high as its own top is wide. A cover's narrow
    # grasp boss sits atop a second tier. No shared scale with the button.
    aspect = (z - floor) / large
    if aspect < .65:
        return None
    # A narrow handle can be arbitrarily high above the support. Judge
    # graspability by the measured square and jaw span, independent of height.
    cube = aspect < 1.38
    if not cube and (small < .58 * large or large < .2 * opening):
        return None
    if np.linalg.norm(np.mean(xy, axis=0) - centre) > .23 * large:
        return None
    color = pigment(rgb[at_top]) if cube else ''
    if cube and not color:
        return None
    quality = (small / large) * min(1., np.sqrt(len(xy) / 80))
    if cube and color in ('red', 'green', 'blue'):
        lo, mid, hi = sorted(np.median(rgb[at_top], axis=0))
        quality *= 1 - 3 * (mid - lo) / (hi - lo)
    yaw = np.deg2rad((degrees + 45) % 90 - 45)
    return Face(np.array(centre), z, yaw, large, quality, color)


class Table:
    def __init__(self, ctx, obs):
        plane = ctx.perception.estimate_support(obs)
        if plane is None:
            raise NeedObservation('No table')
        self.floor = float(plane['center'][2])
        self.button = switch(obs, self.floor)
        self.scale = self.button[2] - self.floor
        self.opening = float(obs.fingers_m.sum())
        self.home = obs.tcp.copy()
        self.posts = []
        # Initialize occluder footprints and top elevations from the raised
        # wrist. Their horizontal locations can change during the reveal.
        grid = cloud(obs.cameras['wrist'])
        z = grid[:, :, 2]
        for ix in components((z > self.floor + 2*self.opening) & (z < self.home[2] - .05), 30):
            p = grid[ix]
            top = p[p[:, 2] > np.percentile(p[:, 2], 95) - .004, :2]
            if len(top) > 15:
                xy, radius = cv2.minEnclosingCircle(top.astype(np.float32))
                self.posts.append((np.array(xy), radius, float(np.percentile(p[:, 2], 99))))

    def refresh_posts(self, grids):
        # Retrieve top patches by physical elevation and footprint. Position
        # ranks matches but cannot veto a relocation across an occlusion.
        patches = []
        for top in sorted({z for _, _, z in self.posts}):
            for grid in grids:
                for ix in components(abs(grid[:, :, 2] - top) < .004, 20):
                    p = grid[ix]
                    # A slice through a sloping arm link may have the right
                    # area but lacks a horizontal surface normal.
                    centred = p - p.mean(axis=0)
                    normal = np.linalg.eigh(centred.T @ centred)[1][:, 0]
                    if abs(normal[2]) < .92:
                        continue
                    xy, r = cv2.minEnclosingCircle(p[:, :2].astype(np.float32))
                    patches.append((len(p), np.array(xy), r, np.median(p[:, 2])))
        # Suppress duplicate views, then assign compatible tops one-to-one so
        # two previously adjacent posts cannot absorb the same observation.
        unique = []
        for _, xy, r, z in sorted(patches, key=lambda p: -p[0]):
            if not any(np.linalg.norm(xy-c) < min(r, radius) for c, radius, _ in unique):
                unique.append((xy, r, z))
        if not unique:
            return
        costs = np.full((len(self.posts), len(unique)), np.inf)
        for i, (centre, radius, top) in enumerate(self.posts):
            for j, (xy, r, z) in enumerate(unique):
                if abs(r-radius) <= .25*radius and abs(z-top) < .004:
                    costs[i, j] = np.linalg.norm(xy-centre) + abs(r-radius)
        invalid = 1 + costs[np.isfinite(costs)].sum()
        rows, cols = linear_sum_assignment(np.minimum(costs, invalid))
        for i, j in zip(rows, cols):
            if np.isfinite(costs[i, j]):
                _, radius, top = self.posts[i]
                self.posts[i] = (unique[j][0], radius, top)

    def mask_hand(self, grid, tcp):
        # Apply the same self-mask before obstacle association and face
        # extraction. Otherwise a horizontal palm patch can mimic a post top.
        dz = grid[:, :, 2] - tcp[2]
        radial2 = (grid[:, :, 0] - tcp[0])**2 + (grid[:, :, 1] - tcp[1])**2
        hand = (dz > -.012) & (radial2 < self.opening**2)
        hand |= (dz > .04) & (radial2 < .105**2)
        grid[hand] = np.nan

    def read(self, obs, watch=True, wrist_only=False):
        cubes, covers = [], []
        grids = {name: cloud(cam) for name, cam in obs.cameras.items()
                 if not wrist_only or name == 'wrist'}
        for grid in grids.values():
            self.mask_hand(grid, obs.tcp)
        if self.posts:
            self.refresh_posts(grids.values())
        for name, grid in grids.items():
            cam = obs.cameras[name]
            height = grid[:, :, 2] - self.floor
            eligible = (height > .007) & (grid[:, :, 2] < self.home[2] - .03)
            for c, radius, _ in self.posts:
                eligible &= (grid[:, :, 0] - c[0])**2 + (grid[:, :, 1] - c[1])**2 > radius**2
            found = []
            for mask in layers(height, eligible):
                for ix in components(mask):
                    face = surface(grid[ix], cam.rgb[ix], self.floor, self.opening)
                    if face is None or np.linalg.norm(face.xy - self.button[:2]) < 1.25*self.scale:
                        continue
                    if any(np.linalg.norm(face.xy - c) <= r for c,r,_ in self.posts):
                        continue
                    # From top to bottom, suppress the lower shoulder of each hood.
                    if any(np.linalg.norm(face.xy - f.xy) < .72*max(f.width, face.width) for f in found):
                        continue
                    found.append(face)
                    face.seen = obs.ref.time_s
                    if not face.color:
                        covers.append(face)
                    elif watch:
                        cubes.append(face)
        return cubes, covers

    def near(self, faces, xy):
        return max((f for f in faces if np.linalg.norm(f.xy - xy) < .85*f.width),
                   key=lambda f: f.quality, default=None)
