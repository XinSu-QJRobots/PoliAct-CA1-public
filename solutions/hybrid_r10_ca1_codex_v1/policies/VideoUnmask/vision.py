"""World-space geometry of the independent square tops of stepped covers."""
from dataclasses import dataclass

import cv2
import numpy as np
from poliact.perception.geometry import backproject


@dataclass(frozen=True)
class Boss:
    xy: np.ndarray
    z: float
    width: float
    yaw: float
    shoulder: float | None = None


def cloud(camera, mask=None):
    points, pixels = backproject(camera, mask)
    # Integrate finite pixel footprints at their ray centres.
    u, v = pixels.T
    offset = camera.camera_to_world[:3, :2] @ (.5 / np.diag(camera.intrinsics)[:2])
    return points + camera.depth_m[v, u, None] * offset, pixels


def external_points(ob, view):
    """Remove the gripper and wrist from both panoramic point clouds."""
    camera = ob.cameras[view]
    p, uv = cloud(camera)
    # Use the measured hand frame. Local +z points through the finger tips.
    from scipy.spatial.transform import Rotation
    local = (p-ob.tcp[:3]) @ Rotation.from_euler('xyz', ob.tcp[3:6]).as_matrix()
    x, y, z = local.T
    hand = (abs(x) < .07) & (abs(y) < .115) & (z < .018) & (z > -.18)
    wrist = (x*x+y*y < .115**2) & (z <= -.10) & (z > -.30)
    keep = ~(hand | wrist)
    if view == 'wrist':
        keep &= camera.depth_m[uv[:, 1], uv[:, 0]] > .09
    return p[keep], uv[keep]


def levels(heights, minimum=10):
    """Horizontal modes in millimetre depth data. Keep every resolved layer."""
    if len(heights) < minimum:
        return []
    mm = heights * 1000
    start = int(np.floor(mm.min()))
    hist = np.bincount(np.rint(mm).astype(int) - start)
    area = np.convolve(hist, [1, 2, 3, 2, 1], 'full')[2:-2]
    peaks = np.flatnonzero((area >= 2*minimum) & (area >= np.r_[0, area[:-1]]) &
                           (area > np.r_[area[1:], 0]))
    return [(start+k) / 1000 for k in peaks[::-1]]


def squares(camera, points, pixels, level, opening):
    keep = np.abs(points[:, 2] - level) < .004
    if np.count_nonzero(keep) < 10:
        return
    p = points[keep]
    u, v = pixels[keep].T
    layer = np.zeros(camera.depth_m.shape, np.uint8)
    layer[v, u] = 1
    closed = cv2.morphologyEx(layer, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, components = cv2.connectedComponents(closed)
    labels = components[v, u]
    for label in np.flatnonzero(np.bincount(labels) >= 10):
        patch = p[labels == label]
        xy = np.ascontiguousarray(patch[:, :2], dtype=np.float32)
        center, sides, angle = cv2.minAreaRect(xy)
        a, b = sorted(sides)
        # Width is constrained by the jaws independently of elevation. Reject
        # vertical slivers, empty rings, and substantially truncated squares.
        if a < .010 or b >= opening or a < .78 * b:
            continue
        if cv2.contourArea(cv2.convexHull(xy)) < .72 * a * b:
            continue
        center = np.asarray(center)
        if np.mean(np.sum((xy - center)**2, axis=1) <= (.24*a)**2) < .06:
            continue
        yield Boss(center, float(np.median(patch[:, 2])), (a+b)/2,
                   np.deg2rad((angle + 45) % 90 - 45))


def shoulder_height(p, face, support):
    # Look for a horizontal ledge immediately outside the observed square.
    rel = p[:, :2] - face.xy
    c, s = np.cos(face.yaw), np.sin(face.yaw)
    r = np.max(np.abs(rel @ np.array([[c, -s], [s, c]])), axis=1) / face.width
    ring = p[(r > .53) & (r < .95), 2]
    ring = ring[(ring > support + .005) & (ring < face.z - .008)]
    for h in levels(ring, minimum=5):
        flat = ring[np.abs(ring-h) < .0025]
        if len(flat) >= .2 * len(ring):
            return float(np.median(flat))
    return None


def same_site(a, b):
    # A visible fragment can have a much smaller extent but its centre must
    # remain inside the full top. Neighbouring bases have separate footprints.
    return np.linalg.norm(a.xy-b.xy) <= .55 * max(a.width, b.width)


def survey(ob, support, opening, known=()):
    sites = list(known)
    for view in ('wrist', 'front'):
        camera = ob.cameras.get(view)
        if camera is None:
            continue
        p, uv = external_points(ob, view)
        above = p[:, 2] > support + .008
        p, uv = p[above], uv[above]
        for z in levels(p[:, 2]):
            for b in squares(camera, p, uv, z, opening):
                k = next((j for j,old in enumerate(sites) if same_site(b,old)), None)
                if k is None:
                    sites.append(Boss(b.xy, b.z, b.width, b.yaw, shoulder_height(p, b, support)))
                elif abs(sites[k].z-b.z) < .005 and sites[k].width < .8*b.width:
                    # Preserve the site index but replace a cropped fit with
                    # the larger, coplanar square from the other sightline.
                    sites[k] = Boss(b.xy, b.z, b.width, b.yaw, shoulder_height(p,b,support))
    return sites


def resolve(ob, anchor, opening):
    """Require a fresh square at this particular site and elevation."""
    for view in ('wrist', 'front'):
        camera = ob.cameras.get(view)
        if camera is None:
            continue
        p, uv = cloud(camera)
        matches = [b for b in squares(camera, p, uv, anchor.z, opening)
                   if same_site(b,anchor) and b.width >= .78 * anchor.width]
        if len(matches) == 1:
            return matches[0]
        if matches:
            break
    return None


def visible_top(ob, xy, z, width):
    # A central patch remains visible between the fingers at contact and lift.
    for camera in ob.cameras.values():
        p, _ = cloud(camera)
        nearby = p[np.abs(p[:, 2]-z) < .006]
        inside = np.sum((nearby[:, :2]-xy)**2, axis=1) < (.27*width)**2
        if inside.sum() >= 8:
            return True
    return False
