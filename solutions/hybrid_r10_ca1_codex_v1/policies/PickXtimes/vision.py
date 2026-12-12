"""Metric RGB-D measurements of the three objects involved in a transfer."""
from dataclasses import dataclass
import cv2
import numpy as np
from poliact.contracts import NeedObservation
from poliact.perception.color import color_mask
from poliact.perception.geometry import backproject


def cloud(cam, mask=None):
    # Calibration uses the corner of the image as origin. Sample pixel centers.
    p, uv = backproject(cam, mask)
    half = 0.5 / np.diag(cam.intrinsics)[:2]
    d = cam.depth_m[uv[:, 1], uv[:, 0]]
    p += d[:, None] * (cam.camera_to_world[:3, :2] @ half)
    return p, uv


def layer(cam, floor, low, high, mask=None):
    # Cull rays outside the height interval before backprojection.
    k = cam.intrinsics
    a, b, c, z = cam.camera_to_world[2]
    y, x = np.ogrid[:cam.depth_m.shape[0], :cam.depth_m.shape[1]]
    h = (z-floor) + cam.depth_m * (a*(x+.5-k[0, 2])/k[0, 0] + b*(y+.5-k[1, 2])/k[1, 1] + c)
    keep = (h > low) & (h < high)
    return cloud(cam, keep if mask is None else (keep & mask))


def patches(cam, floor, low, high, mask=None, minimum=10):
    p, uv = layer(cam, floor, low, high, mask)
    image = np.zeros(cam.rgb.shape[:2], np.uint8)
    x, y = uv.T
    image[y, x] = 1
    _, labels, stats, _ = cv2.connectedComponentsWithStats(image)
    ids = labels[y, x]
    for k in np.flatnonzero(stats[1:, -1] >= minimum) + 1:
        part = ids == k
        yield p[part], cam.rgb[y[part], x[part]]


def select(choices, description, near=None):
    """Rank observed hypotheses by shape, view agreement and optional proximity."""
    if not choices:
        raise NeedObservation(description + ' not visible')
    ranked = []
    for strength, xy, size, item in choices:
        agreement = sum(w for w, v, _, _ in choices if np.linalg.norm(xy-v) < .45*size)
        score = strength + agreement
        if near is not None:
            # A soft preference allows recovery even after a nudge or slip.
            score *= 1 + 1/(1 + (np.linalg.norm(xy-near[:2])/size)**2)
        ranked.append((score, xy, size, item))
    # All entries have individually passed their shape and visibility tests.
    # A weaker alternative does not invalidate a stronger measurement.
    return max(ranked, key=lambda t:(t[0], t[2]))[-1]


@dataclass
class Cube:
    center: np.ndarray
    side: float
    yaw: float
    top: float


def square(points):
    (x, y), (w, h), degrees = cv2.minAreaRect(points[:, :2].astype(np.float32))
    return np.array([x, y]), np.array([w, h]), np.deg2rad((degrees + 45) % 90 - 45)


def cube(obs, floor, color, near=None, side=None, support_rise=0.):
    """Isolate the horizontal top, then fit both grasp axes in world XY."""
    found = []
    for cam in obs.cameras.values():
        mask = color_mask(cam.rgb, color)
        # During reacquisition, let the known cube rest anywhere from the
        # table to the observed upper surface of the marker.
        low, high = (.006, obs.fingers_m.sum()+.008) if side is None else (.55*side, 1.3*side+support_rise)
        for p, _ in patches(cam, floor, low, high, mask):
            z = np.quantile(p[:, 2], .88)
            s = side if side is not None else z-floor
            if not floor+.84*s <= z <= floor+1.16*s+support_rise:
                continue
            top = p[np.abs(p[:, 2]-z) < max(.002, .07*s)]
            if len(top) < 8:
                continue
            xy, spans, yaw = square(top)
            if np.min(spans) < .7*s or np.max(spans) > 1.24*s:
                continue
            quality = np.sqrt(len(top)) * min(spans)/max(spans)
            found.append((quality, xy, s, Cube(xy, s, yaw, float(np.median(top[:, 2])))))
    return select(found, 'cube top', near)


def button(obs, floor, near=None):
    """Detect a raised cap surrounded by a broad, lower horizontal plinth."""
    choices = []
    for cam in obs.cameras.values():
        for p, _ in patches(cam, floor, .004, obs.tcp[2]-floor, minimum=32):
            z = np.quantile(p[:, 2], .9)
            height = z-floor
            top = p[p[:, 2] > z-.0025]
            base = p[(p[:, 2] < z-.004) & (p[:, 2] > floor+.2*height)]
            if len(top) < 12:
                continue
            xy, spans, _ = square(top)
            size = np.mean(spans)
            if min(spans) < .7*max(spans) or size < .5*height:
                continue
            cap = np.r_[xy, np.median(top[:, 2])]
            quality = np.sqrt(len(top))*min(spans)/max(spans)
            if near is not None:
                # This fixed control was identified from both levels at reset.
                # Reconfirm the cap's footprint and height even if the base is hidden.
                if np.linalg.norm(near[:2]-xy) > .45*size:
                    continue
                if len(near) == 3:
                    if abs(near[2]-cap[2]) < .15*height:
                        choices.append((quality, xy, size, cap))
                    continue
            if len(base) < 12:
                continue
            r = np.linalg.norm(base[:, :2]-xy, axis=1)/size
            skirt = base[(r > .72) & (r < 1.5)]
            if len(skirt) < .2*len(top):
                continue
            level = np.median(skirt[:, 2])
            skirt = skirt[np.abs(skirt[:, 2]-level) < .0025]
            if len(skirt) < 8 or np.min(np.ptp(skirt[:, :2], axis=0)) < 1.35*size:
                continue
            choices.append((quality, xy, size, cap))
    return select(choices, 'stop cap', near)


def channels(rgb):
    # Relative channels tolerate shadowing. Include luminance for neutral ink.
    x = rgb.astype(np.float32)
    peak = np.maximum(1., x.max(axis=-1, keepdims=True))
    return np.concatenate([x/peak, peak/255], axis=-1)


def disk_candidates(cam, floor, printed):
    if not printed:
        # Estimate this view's noise and table bias before segmenting relief.
        p, _ = layer(cam, floor, -.01, .01)
        if len(p) > 0:
            base = np.median(p[:, 2])
            mad = np.median(np.abs(p[:, 2]-base))
            yield from patches(cam, base, max(.0006, 4*mad), cam.camera_to_world[2, 3]-base, minimum=45)
        return
    # If relief is indistinguishable from support noise, use closed image
    # contours as hypotheses. Validate each in metric space just like relief.
    feats = channels(cam.rgb)
    for channel in (feats[:, :, :3].min(axis=2), feats[:, :, 3]):
        edges = cv2.Canny((channel*255).astype(np.uint8), 10, 25)
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 45 or area < .6*np.pi*cv2.minEnclosingCircle(contour)[1]**2:
                continue
            mask = np.zeros_like(edges)
            cv2.drawContours(mask, [contour], 0, 1, -1)
            p, uv = layer(cam, floor, -.01, .01, mask.astype(bool))
            if len(p) >= .75*area:
                yield p, cam.rgb[uv[:, 1], uv[:, 0]]


def radial_fit(p, rgb, grid):
    planar = p[:, :2].astype(np.float32)
    ctr, radius = cv2.minEnclosingCircle(planar)
    # Test circular coverage in the least favorable orientation. A rotated
    # square also has large axis-aligned spans but a narrow inscribed width.
    if min(cv2.minAreaRect(planar)[1]) < 1.65*radius:
        return None
    if np.ptp(np.quantile(p[:, 2], [.1, .9])) > .2*radius:
        return None
    center = np.array(ctr)
    dist = np.linalg.norm(p[:, :2]-center, axis=1)/radius
    kernels = np.exp(-.5*((dist[:, None]-grid)/.05)**2)
    kernels /= np.maximum(1.e-6, kernels.sum(0))
    feats = channels(rgb)
    averages = kernels.T @ feats
    # Choose the channel with the largest radial variation and learn the
    # two tones' midpoint. This works for pastel and inverted markings too.
    span = np.ptp(averages, axis=0)
    k = span.argmax()
    if span[k] < .035:
        return None
    lo, hi = np.quantile(averages[:, k], [.1, .9])
    threshold = (lo+hi)/2
    profile = kernels.T @ (2.*(feats[:, k] > threshold)-1.)
    # A visible outer band suffices even if interior printing is faded.
    if not (profile.min() < -.45 and profile.max() > .45):
        return None
    return len(p), center, radius, np.median(p[:, 2]), k, threshold, profile


class Ring:
    """Learn a radial paint profile from the thin disk. Match even on partial arcs."""
    def __init__(self, obs, floor):
        self.floor = floor
        grid = np.linspace(0, 1, 41)
        disks = []
        for printed in (False, True):
            for cam in obs.cameras.values():
                for p, rgb in disk_candidates(cam, floor, printed):
                    fit = radial_fit(p, rgb, grid)
                    if fit is not None:
                        n, center, radius, _, _, _, profile = fit
                        bands = np.sign(profile[np.abs(profile) > .45])
                        changes = np.count_nonzero(np.diff(bands))
                        quality = np.sqrt(n) * np.std(profile) * np.sqrt(changes)
                        disks.append((quality, center, radius, fit))
            if disks:
                break
        _, self.center, self.radius, z, self.channel, self.threshold, self.profile = select(disks, 'disk')
        self.height = max(0., z-floor)

    def points(self, cam):
        width = max(.0015, .55*self.height)
        p, uv = layer(cam, self.floor, self.height-width, self.height+width)
        rgb = cam.rgb[uv[:, 1], uv[:, 0]]
        return p[:, :2], channels(rgb)[:, self.channel] > self.threshold

    def outer_edge(self, obs, p):
        # A large centered cube can cover all but a single annulus. In this
        # case require measured rim points all around the grasp, with the
        # calibrated diameter. Neither the TCP nor a predicted marker is a fit.
        local = p[np.linalg.norm(p-obs.tcp[:2], axis=1) < 2*self.radius]
        if len(local) < 24:
            return None
        center, radius = cv2.minEnclosingCircle(local.astype(np.float32))
        if abs(radius-self.radius) > .08*self.radius:
            return None
        d = local-center
        rim = d[np.linalg.norm(d, axis=1) > .88*radius]
        if len(rim) < 16:
            return None
        angles = np.sort(np.arctan2(rim[:, 1], rim[:, 0]))
        if np.max(np.diff(np.r_[angles, angles[0]+2*np.pi])) > np.pi/2:
            return None
        return np.array(center)

    def measure(self, obs, hint=None):
        groups = [self.points(c) for c in obs.cameras.values()]
        p, colored = (np.concatenate(v) for v in zip(*groups))
        if len(p) < 24:
            return None
        # One vote per metric cell, independent of camera range and pixel count.
        # Bound memory by adapting map resolution to the observed view extent.
        pitch = max(self.radius/24, np.max(np.ptp(p, axis=0))/1200)
        half = int(np.ceil(self.radius/pitch))
        t = np.arange(-half, half+1)*pitch/self.radius
        r = np.hypot(t[None, :], t[:, None])
        disc = (r <= 1).astype(np.float32)
        template = disc*np.interp(r, np.linspace(0, 1, len(self.profile)), self.profile).astype(np.float32)
        ij = np.rint(p/pitch).astype(np.int32)
        origin = ij.min(0) - 2*half
        ij -= origin
        shape = ij.max(0) + 2*half + 1
        image = np.zeros(tuple(shape), np.float32)
        image[ij[:, 0], ij[:, 1]] = 2*colored.astype(np.float32)-1
        # Center both signals locally on the visible part of each candidate.
        # Uniform patches have zero covariance, unrelated distant paint has no vote.
        def corr(src, kernel):
            return cv2.matchTemplate(src, kernel, cv2.TM_CCORR)
        valid = np.abs(image)
        n = np.maximum(1, corr(valid, disc))
        value, model = corr(image, disc), corr(valid, template)
        cov = corr(image, template) - value*model/n
        variance = np.maximum(1, corr(valid, template**2)-model**2/n)
        votes = cov/np.sqrt(variance)
        contrast = np.maximum(1, n-value**2/n)
        votes[(n < 23.5) | (votes < .5*np.sqrt(contrast))] = 0
        if votes.max() < 3.5:
            return self.outer_edge(obs, p)
        # Compare distinct measured peaks. Recent observations can resolve
        # close competitors but never introduce a peak or shift its location.
        peaks = []
        for _ in range(3):
            i, j = np.unravel_index(votes.argmax(), votes.shape)
            score = votes[i, j]
            if score < 3.5:
                break
            window = votes[i-2:i+3, j-2:j+3].copy()
            votes[i-5:i+6, j-5:j+6] = 0
            weight = np.maximum(window-.72*score, 0)
            delta = np.array([weight.sum(axis=k) @ np.arange(-2, 3) for k in (1, 0)])/weight.sum()
            xy = (origin + np.array([i, j]) + half + delta)*pitch
            if hint is not None:
                score *= 1 + .25/(1 + (np.linalg.norm(xy-hint)/self.radius)**2)
            peaks.append((score, xy))
            if votes.max() < .75*score:
                break
        return max(peaks, key=lambda v:(v[0], -np.linalg.norm(v[1]-obs.tcp[:2])))[1]
