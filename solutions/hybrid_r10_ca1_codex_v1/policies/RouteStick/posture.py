"""Screen the wrist, palm and drawing attachment against the live caps."""
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from poliact.contracts import NeedObservation
from .route import hand_path
from .scene import normal


def hand_gap(row, path, z, camera, pitch):
    """Separating-axis clearance for the two hand volumes along a passage.

    Front RGB-D in the moving hand frame gives a palm about 46 x 204 mm,
    starting 85 mm above the TCP, and a 24 x 100 mm camera housing whose
    bottom is level with the optical center. Both tilt with the attachment.
    """
    angles = np.column_stack((np.zeros(len(path)), np.full(len(path), pitch), path[:, 2]))
    rotation = Rotation.from_euler('xyz', angles).as_matrix()
    axes = rotation.transpose(0, 2, 1)
    tcp = np.column_stack((path[:, :2], np.full(len(path), z)))
    boxes = [([0, 0, .115], [.023, .102, .030]),
             ([camera[0], 0, camera[2]+.014], [.012, .050, .014])]
    gap = np.inf
    for k, xy in enumerate(row.pillars):
        along = row.leg(k)[1]
        basis = np.eye(3)
        basis[:2, :2] = [normal(along), along]
        height = row.heights[k] - row.floor
        center = np.r_[xy, row.floor + height/2]
        half = np.r_[row.sizes[k], height] / 2
        # Face normals and all pairs of crossed edge directions. Use only
        # separations preserved by lifting the wrist vertically from here.
        cross = np.cross(axes[:, :, None], basis[None, None]).reshape(len(path), 9, 3)
        cross /= np.linalg.norm(cross, axis=2, keepdims=True).clip(1e-9)
        planes = np.concatenate((axes, np.broadcast_to(basis, axes.shape), cross), axis=1)
        planes[planes[..., 2] < 0] *= -1
        cap_extent = abs(planes @ basis.T) @ half
        projection = abs(planes @ rotation)
        for offset, extent in boxes:
            delta = tcp + rotation @ offset - center
            distance = np.einsum('ijk,ik->ij', planes, delta)
            distance = np.where(planes[..., 2] < 1e-8, abs(distance), distance)
            separation = distance - cap_extent - projection @ extent
            gap = min(gap, separation.max(axis=1).min())
    return gap


def plan(obs, row, curves, tip_height):
    """Test at demonstrated contact height before adding approach margin."""
    rotation = Rotation.from_euler('xyz', obs.tcp[3:]).as_matrix()
    offset = obs.cameras['wrist'].camera_to_world[:3, 3] - obs.tcp[:3]
    camera = (offset @ rotation) * [1, -1, -1]
    # Prefer one continuous yaw family, then a global half-turn, then
    # individually selected alternatives if a neighbor blocks the camera.
    best = None
    for choices in ((False,), (True,), (False, True)):
        for pitch in np.linspace(0, -.32, 33):
            tip = Rotation.from_euler('y', pitch).apply(row.tip)
            live = replace(row, tip=tip)
            z = tip_height - tip[2]
            over = live.top - live.mount + .008
            low_hand = z < over
            paths, gap = [], np.inf
            for curve in curves:
                for flip in choices:
                    try:
                        p = hand_path(live, curve, low_hand, obs.tcp[5], pitch, flip)
                    except NeedObservation:
                        continue
                    margin = hand_gap(live, p, z, camera, pitch)
                    if margin >= .001:
                        gap = min(gap, margin)
                        paths.append(np.column_stack((p, np.full(len(p), pitch))))
                        break
                else:
                    break
            if len(paths) == len(curves):
                if best is None or gap > best[-1]:
                    best = live, paths, z, over, low_hand, gap
                if gap >= .003:
                    return best
    if best is None:
        raise NeedObservation('No collision-free wrist posture at drawing height')
    return best
