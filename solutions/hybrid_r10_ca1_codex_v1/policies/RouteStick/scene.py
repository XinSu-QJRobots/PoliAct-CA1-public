"""Measure the rigid drawing attachment and stationary landmarks in RGB-D."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.perception import geometry, tool_frame
from poliact.contracts import NeedObservation


def cloud(camera):
    points, _ = geometry.backproject(camera)
    # Shift rays to pixel centers.
    shift = camera.camera_to_world[:3, :3] @ np.linalg.solve(camera.intrinsics, [.5, .5, 0.])
    valid = (camera.depth_m > 0) & np.isfinite(camera.depth_m)
    image = np.full(camera.rgb.shape, np.nan)
    image[valid] = points + camera.depth_m[valid, None] * shift
    return image


def attachment(obs, wrist, floor, tol):
    # Work in the TCP frame with positive z toward the flange. Follow the
    # shaft all the way to the support, including in videos starting low.
    rotation = Rotation.from_euler('xyz', obs.tcp[3:]).as_matrix()
    local = (wrist - obs.tcp[:3]) @ rotation * [1, -1, -1]
    radial = np.linalg.norm(local[..., :2], axis=2)
    # Omit the fitted support inlier band, which otherwise contributes
    # a broad annulus around a contacting tip. Keep the plane as the end
    # measurement if the shaft reaches it to within sensor resolution.
    near = (radial < .022) & (wrist[..., 2] > floor + tol)
    if near.sum() < 50:
        raise NeedObservation('Insufficient visible shaft')
    # Follow the continuous surface in depth. Shading can change sharply
    # along the shaft, so appearance does not gate the distal sample.
    mask = near.copy()
    # Retain the continuous axial component running down from the mount.
    # Separated background surfaces can share its color and projected axis.
    levels = np.sort(local[mask, 2])
    splits = np.flatnonzero(np.diff(levels) > max(.008, 2*tol))
    if len(splits):
        mask &= local[..., 2] > levels[splits[-1]]
    shaft = local[mask]
    if len(shaft) < 50 or np.median(shaft[:, 2]) < -np.linalg.norm(obs.cameras['wrist'].camera_to_world[:3, 3] - obs.tcp[:3]):
        raise NeedObservation('Unresolved shaft')
    end, mount = np.percentile(shaft[:, 2], [.5, 99])
    distal = mask & (local[..., 2] < end + .004)
    border = cv2.dilate(distal.astype('uint8'), np.ones((7, 7), 'uint8')).astype(bool) & ~mask
    missing = cv2.morphologyEx((~np.isfinite(wrist[..., 2])).astype('uint8'),
                               cv2.MORPH_OPEN, np.ones((3, 3), 'uint8'))
    if border.any() and np.mean(missing[border]) > .20:
        raise NeedObservation('Missing depth across distal rim')
    reaches_support = np.percentile(wrist[mask, 2], .5) <= floor + 2*tol
    if reaches_support:
        end = (floor - obs.tcp[2]) / -rotation[2, 2]
    if mount - end > .03:
        fit = tool_frame.cylinder_frame(shaft, max_residual_m=.002)
        endpoint = np.array(fit['visible_endpoint'])
        if reaches_support:
            endpoint[2] = end
        return endpoint, mount, fit['radius_m']
    # The axis fit on a short mount is poorly conditioned. Fit one
    # transverse circle near the visible end and check radial dispersion.
    xy = shaft[shaft[:, 2] < end + .016, :2]
    design = np.column_stack((2*xy, np.ones(len(xy))))
    center = np.linalg.lstsq(design, (xy**2).sum(1), rcond=None)[0][:2]
    radius = np.linalg.norm(xy-center, axis=1)
    error = np.percentile(abs(radius - np.median(radius)), 90)
    if mount-end < .004 or error > .0025 or np.median(radius) < .004:
        raise NeedObservation('No reliable circular drawing tip')
    return np.r_[center, end], mount, np.median(radius)


def normal(axis):
    return np.array([axis[1], -axis[0]])


@dataclass
class Row:
    pillars: np.ndarray
    dots: np.ndarray
    colors: np.ndarray
    sizes: np.ndarray
    top: float
    floor: float
    tip: np.ndarray
    mount: float
    radius: float
    heights: np.ndarray

    @property
    def pitch(self):
        return np.median(np.linalg.norm(np.diff(self.dots, axis=0), axis=1))

    def match(self, source, required=None):
        # An unused end of either row can be truncated or extended. Slide
        # the ordered sequences both ways, retaining the whole live scene
        # for clearance. Only the demonstrated span has to be matched.
        n, m = len(source.colors), len(self.colors)
        first, last = (0, n-1) if required is None else (min(required), max(required))
        alignment = (self.dots[-1] - self.dots[0]) @ (source.dots[-1] - source.dots[0])
        def signature(colors, gaps):
            relative = colors / colors.mean(axis=0).clip(1)
            chroma = colors / colors.mean(axis=1, keepdims=True).clip(1)
            return np.column_stack((relative, chroma, gaps / gaps.mean()))
        candidates = []
        a = np.linalg.norm(np.diff(source.dots, axis=0), axis=1)
        b = np.linalg.norm(np.diff(self.dots, axis=0), axis=1)
        for shift in range(-first, m-last):
            i = np.arange(max(0, -shift), min(n, m-shift))
            ref = signature(source.colors[i], a[i])
            for sign in (1, -1):
                j = i+shift if sign == 1 else m-1-i-shift
                cost = np.mean((ref - signature(self.colors[j], b[j]))**2)
                cost += .02*(min(m,n)-len(i)) + .001*(alignment*sign < 0)
                # Appearance can be symmetric even for distinct measured
                # spans. Prefer the smaller physical relocation on ties.
                relocation = np.mean(np.linalg.norm(self.pillars[j]-source.pillars[i], axis=1))
                candidates.append((cost, relocation, shift, sign))
        if not candidates:
            raise NeedObservation('Required crossings not all visible')
        _, _, shift, sign = min(candidates)
        if sign < 0:
            self.pillars = self.pillars[::-1]
            self.sizes = self.sizes[::-1]
            self.heights = self.heights[::-1]
            self.colors = self.colors[::-1]
            self.dots = self.dots[::-1]
        return shift

    def leg(self, index):
        """Local metric basis and three landmarks of one passage."""
        a, b = self.dots[index:index+2]
        length = np.linalg.norm(b-a)
        axis = (b-a) / length
        anchors = np.array([a, self.pillars[index], b])
        depth = anchors @ axis
        if np.min(np.diff(depth)) <= self.radius:
            raise NeedObservation('Unresolved gap between dot and obstacle')
        return length, axis, depth, anchors @ normal(axis)


def patches(cam, points, floor, tol, tcp, mount, radius):
    """Flat elevated patches. Use sensor noise for height resolution."""
    z = points[..., 2]
    valid = np.isfinite(z)
    kernel = np.ones((3, 3), 'uint8')
    upper = cv2.dilate(np.where(valid, z, np.nanmin(z)), kernel)
    lower = cv2.erode(np.where(valid, z, np.nanmax(z)), kernel)
    flat = valid & (upper - lower < tol * 1.5) & (z > floor + 2*tol)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(flat.astype('uint8'))
    for i in range(1, n):
        if stats[i, 4] < 8:
            continue
        core = labels == i
        h = np.median(z[core])
        if np.percentile(abs(z[core] - h), 90) > tol * 1.5:
            continue
        patch = (cv2.dilate(core.astype('uint8'), kernel) > 0) & (abs(z-h) < tol)
        p = points[patch, :2].astype('float32')
        rect = cv2.minAreaRect(p)
        center = np.array(rect[0])
        small, large = sorted(rect[1])
        if small < tol or small < .1 * large:
            continue
        # Only suppress the shaft footprint. A patch higher than the
        # mount can still belong to a nearby obstacle.
        d = np.linalg.norm(center-tcp[:2])
        if d < 2*radius and large < 3*radius and h >= tcp[2]:
            continue
        corners = cv2.boxPoints(rect) - center
        fill = cv2.contourArea(cv2.convexHull(p)) / (small * large)
        rgb = np.median(cam.rgb[patch], axis=0)
        yield center, rgb, corners, h, fill, small/large


def combine(items):
    groups = []
    for item in items:
        scale = np.linalg.norm(item[2][0])
        for group in groups:
            if np.linalg.norm(group[0][0] - item[0]) < .6 * scale:
                group.append(item)
                break
        else:
            groups.append([item])
    return groups


def dot_centers(pillars, markers):
    # Prefer measured dot tops. Occluded parts of the pattern are described
    # in the local gap geometry of the measured neighboring pillars.
    gaps = np.diff(pillars, axis=0)
    anchors = np.vstack((pillars[0] - .5*gaps[0], pillars[:-1] + .5*gaps,
                         pillars[-1] + .5*gaps[-1]))
    if markers:
        xy = np.array([np.mean([m[0] for m in group], axis=0) for group in markers])
        for j, point in enumerate(anchors):
            span = np.linalg.norm(gaps[min(len(gaps)-1, max(0, j-1))])
            distance = np.linalg.norm(xy-point, axis=1)
            k = distance.argmin()
            if distance[k] < .45 * span:
                anchors[j] = xy[k]
    return anchors


def observe(ctx, obs):
    support = ctx.perception.estimate_support(obs)
    if support is None:
        raise NeedObservation('No drawing surface')
    floor = support['center'][2]
    tol = max(.002, 4 * support['rms'])
    views = {name: cloud(cam) for name, cam in obs.cameras.items()}
    tip, mount, radius = attachment(obs, views['wrist'], floor, tol)
    candidates = []
    wrist = obs.cameras['wrist'].camera_to_world[:3, 3]
    hand = Rotation.from_euler('xyz', obs.tcp[3:]).as_matrix()
    for name, points in views.items():
        for item in patches(obs.cameras[name], points, floor, tol, obs.tcp, mount, radius):
            center, rgb, corners, h, fill, aspect = item
            # Mask the neutral housing in the hand frame, above the
            # measured wrist camera. Nearby colored caps remain observable.
            local = (np.r_[center, h] - obs.tcp[:3]) @ hand
            housing = abs(local[0]) < .065 and abs(local[1]) < .105
            if housing and h > wrist[2] and np.ptp(rgb) < .05*rgb.mean():
                continue
            candidates.append(item)
    # Estimate the layer of the shallow circular marks. Use relative height,
    # contour and relief together to tolerate common color casts.
    caps, markers = [], []
    heights = np.array([p[3] - floor for p in candidates])
    if len(heights) < 2:
        raise NeedObservation('Too few elevated surfaces')
    order = np.argsort(heights)
    # Select the strongest separation in log height, accounting for depth
    # resolution. Small differences among shallow marks are often noise.
    levels = heights[order] + tol
    ratios = levels[1:] / levels[:-1]
    split = int(np.argmax(ratios)) + 1
    lower = [candidates[j] for j in order[:split]]
    disks = [p for p in lower if p[4] < .91 and p[5] > .50]
    separate = ratios.max() > 1.5 and len(order)-split >= 2 and bool(disks)
    level = heights[order[split-1]] if separate else 0.
    for item in candidates:
        if item[3]-floor <= level and (item[4] < .93 or item[5] > .60 or np.ptp(item[1]) < .2*item[1].mean()):
            markers.append(item)
        else:
            caps.append(item)
    groups = combine(caps)
    if len(groups) < 2:
        raise NeedObservation('Row not visible')
    xy = np.array([np.mean([item[0] for item in g], axis=0) for g in groups])
    # Use the row only for ordering and clutter rejection. Local metric
    # frames below keep the individual offsets, spans and spacings.
    scales = np.array([max(np.linalg.norm(p[2][0]) for p in g) for g in groups])
    weights = np.array([len(g) for g in groups])
    separations = np.linalg.norm(xy[:, None] - xy, axis=2)
    np.fill_diagonal(separations, np.inf)
    # Use nearest-neighbor spacing for clutter scale, independent of cap
    # width. Keep staggered, multi-view observations within the chain.
    spacing = np.median(np.min(separations, axis=1))
    tolerance = np.maximum(scales, spacing * .55)
    def consensus(i, j):
        d = xy[j] - xy[i]
        line = normal(d) / max(np.linalg.norm(d), tol)
        distance = abs((xy - xy[i]) @ line)
        keep = distance < tolerance
        return weights @ keep, -distance[keep].sum(), keep
    pairs = (consensus(i, j) for i in range(len(groups)) for j in range(i))
    keep = max(pairs, key=lambda t: t[:2])[2]
    axis = np.linalg.svd(xy[keep] - xy[keep].mean(axis=0), full_matrices=False)[2][0]
    order = []
    for i in np.argsort(xy @ axis):
        if not keep[i]:
            continue
        if order and (xy[i] - xy[order[-1]]) @ axis < max(scales[i], scales[order[-1]]):
            if weights[i]*scales[i] > weights[order[-1]]*scales[order[-1]]:
                order[-1] = i
        else:
            order.append(i)
    if len(order) < 2:
        raise NeedObservation('Isolated cap')
    pillars = xy[order]
    dots = dot_centers(pillars, combine(markers))
    colors, sizes = [], []
    for i, k in enumerate(order):
        v = dots[i+1] - dots[i]
        if np.linalg.norm(v) <= 2*radius:
            raise NeedObservation('Adjacent dots not separated')
        v = v / np.linalg.norm(v)
        group = groups[k]
        colors.append(np.mean([p[1] for p in group], axis=0))
        sizes.append(np.max([np.ptp(p[2] @ np.stack([normal(v), v]).T, axis=0)
                             for p in group], axis=0))
    heights = np.array([max(p[3] for p in groups[i]) for i in order])
    return Row(pillars, dots, np.array(colors), np.array(sizes), heights.max(),
               floor, tip, mount, radius, heights)
