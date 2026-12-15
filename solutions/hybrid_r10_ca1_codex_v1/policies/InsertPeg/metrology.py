"""Estimate the mouth and the exposed peg independently before contact."""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .scene import points, basis, require


@dataclass
class Slot:
    center: np.ndarray
    axes: np.ndarray
    size: np.ndarray
    samples: int


def aperture(frame, task):
    """Refit the entry face, then intersect recessed depth rays with that face."""
    cam = frame.cameras['wrist']
    world, _ = points(cam)
    p = (world - task.face) @ task.axes
    h = task.box.size[2]
    w = task.span
    interior = (abs(p[:, 1]) < w/2 - .002) & (p[:, 2] > .002) & (p[:, 2] < h - .002)
    error = p[:, 0]
    for tolerance in (.004, .0015, .0008):
        wall = p[interior & (abs(error) < tolerance)]
        require(len(wall) > 100 and np.std(wall[:, 1]) > .1 * min(w, h), 'insufficient view of entry face')
        slope, shift = np.polyfit(wall[:, 1], wall[:, 0], 1)
        error = p[:, 0] - shift - slope * p[:, 1]
        if tolerance == .004:
            noise = 1.48 * np.median(abs(wall[:, 0] - shift - slope * wall[:, 1]))
    require(abs(slope) < .09, 'box turned')
    axes = task.axes @ basis(np.array([1., -slope]))
    origin = task.face + task.axes[:, 0] * shift
    p = (world - origin) @ axes
    camera = (cam.camera_to_world[:3, 3] - origin) @ axes
    # Look through the front wall. Exclude nearer surfaces (hand/peg), the
    # outer contour of the block and isolated flying pixels.
    gap = max(.0006, 3.25 * noise)
    wall = p[np.abs(p[:, 0]) <= gap]
    visible = wall[:, 1:] - wall[:, :1] * (wall[:, 1:] - camera[1:]) / (wall[:, :1] - camera[0])
    p = p[p[:, 0] > gap]
    ray = (p - camera) / (p[:, :1] - camera[0])
    hit = p[:, 1:] - p[:, :1] * ray[:, 1:]
    valid = (abs(hit[:, 0]) < w/2 - .002) & (hit[:, 1] > .002) & (hit[:, 1] < h - .002)
    hit, p, ray = hit[valid], p[valid], ray[valid]
    dense = cKDTree(hit).query_ball_point(hit, .0035, return_length=True) >= 5
    hit, p, ray = hit[dense], p[dense], ray[dense]
    require(len(hit) >= 55, 'recess not visible')
    # At the threshold depth, the far jamb and the sill already hide some rays.
    edges = np.vstack((hit, hit + gap * ray[:, 1:]))
    lo, hi = np.percentile(edges, [.18, 99.82], axis=0)
    # The last recessed pixel alone systematically underestimates the top.
    # Bracket it with the first ray hitting the lintel at the same lateral band.
    middle = (lo[0] + hi[0])/2
    lintel = visible[(abs(visible[:, 0] - middle) < .3 * (hi[0] - lo[0])) & (visible[:, 1] > hi[1]), 1]
    require(len(lintel) and lintel.min() - hi[1] < .005, 'upper edge not bracketed')
    hi[1] = (hi[1] + lintel.min())/2
    bottom = p[(abs(hit[:, 0] - middle) < .24 * (hi[0] - lo[0])) & (p[:, 0] > .001), 2]
    require(len(bottom) >= 20, 'no sill')
    sill = np.median(bottom)
    require(np.median(abs(bottom - sill)) < .001 and abs(lo[1] - sill) < .003, 'sill inconsistent with mouth')
    lo[1] = sill
    size = hi - lo
    require(np.all((size > .82 * task.peg.size[1:]) & (size < 2. * task.peg.size[1:])), 'incomplete opening')
    return Slot(origin + axes[:, 1:] @ ((lo + hi)/2), axes, size, len(hit))


def hand(frame):
    return Rotation.from_euler('xyz', frame.tcp[3:]).as_matrix()


def section_view(frame, task):
    """Project the visible top onto its plane before pooling descent views."""
    cam = frame.cameras['wrist']
    p, _ = points(cam)
    length, width, height = task.peg.size
    z = task.floor + height
    local = (p[:, :2] - task.peg.center) @ basis(task.nose)[:2, :2]
    keep = ((abs(local[:, 0]) < .4*length) & (abs(local[:, 1]) < .6*width)
            & (abs(p[:, 2] - z) < .00035))
    origin = cam.camera_to_world[:3, 3]
    rays = p[keep] - origin
    return origin[:2] + rays[:, :2] * ((z - origin[2]) / rays[:, 2:])


def refine_width(views, peg):
    points_xy = np.vstack(views)
    if len(points_xy) > 100:
        width = min(cv2.minAreaRect(points_xy.astype('float32'))[1])
        if abs(width - peg.size[1]) < .1 * peg.size[1]:
            peg.size[1] = width


def check_pick(frame, task):
    p, _ = points(frame.cameras['wrist'])
    local = (p - frame.tcp[:3]) @ hand(frame)
    length, width, height = task.peg.size
    pad = (abs(local[:, 0]) < .1 * length) & (abs(local[:, 1]) < .35 * width)
    require(np.sum(pad & (abs(p[:, 2] - task.floor - height) < .002)) > 50, 'peg not between jaws')


def check_entry(frame, slot):
    """Require both live wall and recessed rays around the intended entry."""
    cam = frame.cameras['wrist']
    world, _ = points(cam)
    p = (world - slot.center) @ slot.axes
    c = (cam.camera_to_world[:3, 3] - slot.center) @ slot.axes
    p = p[p[:, 0] > -.002]
    hit = p[:, 1:] - p[:, :1] * (p[:, 1:] - c[1:]) / (p[:, :1] - c[0])
    radius = np.max(abs(hit) / slot.size, axis=1)
    center = p[radius < .35, 0]
    rim = p[(radius > .55) & (radius < .8), 0]
    require(len(center) > 12 and np.median(center) > .001 and len(rim) > 20
            and np.median(abs(rim)) < .001, 'opening no longer confirmed')


def attached(frame, peg, reach=None):
    """Fit the exposed tip center and orthonormal peg axes in TCP coordinates."""
    wrist = frame.cameras['wrist']
    world, uv = points(wrist)
    p = (world - frame.tcp[:3]) @ hand(frame) * [1, -1, -1]
    length, width, height = peg.size
    # The grasp-time measurement bounds the distal search. Keep samples on
    # both sides of a depth hole and reject foreshortening before any descent.
    limit = length if reach is None else reach + .012
    keep = ((p[:, 0] > .014) & (p[:, 0] < limit) & (abs(p[:, 1]) < width * 1.15)
            & (abs(p[:, 2] - height/2) < .38 * height))
    q = p[keep]
    require(len(q) >= 100, 'no exposed tip')
    # Trim visible side facets before fitting the top and its rectangular extent.
    residual = q[:, 2] - np.median(q[:, 2])
    for tol in (.003, .0012, .00085):
        top = q[abs(residual) < tol]
        require(len(top) >= 100, 'held surface too small')
        slope, intercept = np.polyfit(top[:, 0], top[:, 2], 1)
        residual = q[:, 2] - intercept - slope * q[:, 0]
    rect = cv2.minAreaRect(top[:, :2].astype('float32'))
    corners = cv2.boxPoints(rect)
    edge = corners[corners[:, 0].argsort()[-2:]]
    tip = edge.mean(axis=0)
    axis = tip - np.array(rect[0])
    require(np.linalg.norm(axis) > .002, 'short exposed segment')
    axis /= np.linalg.norm(axis)
    require(abs(np.linalg.norm(edge[1] - edge[0]) - width) < .27 * width and axis[0] > .96 and abs(slope) < .12,
            'peg outline inconsistent')
    # The wrist also sees a vertical side. In a nearly axial view the top
    # silhouette is quantized to whole pixels, while side depth still resolves
    # lateral motion and roll. Fit y = a*x + b*z + c away from the edges.
    transverse = (p[:, 1] - tip[1])*axis[0] - (p[:, 0] - tip[0])*axis[1]
    side = p[(p[:, 0] > .014) & (p[:, 0] < tip[0] - .001)
             & (abs(transverse - width/2) < .09*width)
             & (abs(p[:, 2] - intercept - slope*p[:, 0] + height/2) < .39*height)]
    lateral = None
    if len(side) > 40 and np.ptp(side[:, 2]) > height/2 and np.ptp(side[:, 0]) > .4 * tip[0]:
        A = np.c_[side[:, 0], side[:, 2], np.ones(len(side))]
        plane = np.linalg.lstsq(A, side[:, 1], rcond=None)[0]
        if np.std(A @ plane - side[:, 1]) < .00025 and abs(plane[1]) < .12:
            lateral = plane
    # A near-horizontal top can occupy a single millimetre depth bin on the
    # wrist. Use the oblique front depth gradients to resolve height and pitch
    # when the central strip is also visible there.
    world, _ = points(frame.cameras['front'])
    front = (world - frame.tcp[:3]) @ hand(frame) * [1, -1, -1]
    x, y, z = front.T
    transverse = (y - tip[1]) * axis[0] - (x - tip[0]) * axis[1]
    # A long tool can extend beyond the wrist image. In that case locate its
    # distal edge from the other camera along the measured axis.
    distal = uv[keep][q[:, 0] > tip[0] - .003]
    if np.any((distal < 2) | (distal >= np.array(wrist.rgb.shape[1::-1]) - 2)):
        extension = ((x > tip[0]) & (x < limit) & (abs(transverse) < .45 * width)
                     & (abs(z - intercept - x * slope) < .002))
        require(extension.sum() > 4, 'tip outside both views')
        tip = tip + axis * ((np.percentile(x[extension], 99) - tip[0]) / axis[0])
    require(.02 < tip[0] < length, 'incomplete peg')
    if reach is not None:
        require(abs(tip[0] - reach) < .008, 'tip disagrees with measured grasp reach')
    strip = ((x > .015) & (x < tip[0] - .002) & (abs(transverse) < .32 * width)
             & (abs(z - intercept - x * slope) < .0013))
    if strip.sum() >= 20 and np.ptp(x[strip]) > .55 * tip[0]:
        z_top = z[strip].copy()
        if lateral is not None:
            z_top += lateral[1] * transverse[strip]
        gradient, offset = np.polyfit(x[strip], z_top, 1)
        if abs(gradient - slope) < .025:
            slope, intercept = gradient, offset
    center = np.r_[tip, intercept + slope * tip[0] - height/2]
    normal = np.array([0., 0., -1.])
    forward = np.r_[axis, slope] * [1, -1, -1]
    if lateral is not None:
        a, b, c = lateral
        center[1] = a*tip[0] + b*center[2] + c - width/2 * np.sqrt(1 + a*a + b*b)
        forward = np.array([1., -a - b*slope, -slope])
        across = np.array([-a, -1., b])
        normal = np.cross(forward, across)
    forward /= np.linalg.norm(forward)
    across = np.cross(normal, forward)
    across /= np.linalg.norm(across)
    return center * [1, -1, -1], np.stack((forward, across, np.cross(forward, across)))
