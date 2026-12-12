"""Fit the measured cylindrical shaft in one frame rigidly attached to the TCP."""
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from poliact.contracts import NeedObservation
from poliact.perception.tool_frame import cylinder_frame, align_vectors

from .board import cloud


def rotation(pose):
    return Rotation.from_euler('xyz', pose[..., 3:6])


# Cylinder fitter expects the distal end down. TCP +z points out of the hand.
FLIP = np.array([1., -1., -1.])


def shaft_points(obs, board, name):
    camera = obs.cameras[name]
    # Center the millimeter depth bins before fitting a sub-centimeter radius.
    depth = camera.depth_m
    xyz = cloud(replace(camera, depth_m=np.where(depth > 0, depth + .0005, 0)))
    local = (xyz - obs.tcp[:3]) @ rotation(obs.tcp).as_matrix() * FLIP
    # The hand housing begins about 85 mm back from the TCP in RGB-D.
    # Use proximity to the TCP to seed components, not to clip their length.
    mask = (xyz[:, :, 2] > board.support + 2 * board.radius) & (local[:, :, 2] < .082)
    filled = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(filled)
    seeds = mask & (np.linalg.norm(local, axis=2) < .14)
    return local[mask & np.isin(labels, np.unique(labels[seeds]))]


@dataclass
class Stick:
    end: np.ndarray
    axis: np.ndarray

    @classmethod
    def fit(cls, points):
        if len(points) < 30:
            raise NeedObservation('Insufficient shaft coverage')
        model = cylinder_frame(points, min_span_m=.006, max_residual_m=.0016)
        a = np.array(model['axis'])
        p = np.array(model['visible_endpoint'])
        # Refine the distal rim using axial projections. Equal quantiles
        # would bias long shafts where proximal pixels greatly outnumber
        # the few visible pixels at the tip.
        radial = np.linalg.norm(np.cross(points - p, a), axis=1)
        axial = (points - p) @ a
        inliers = abs(radial - model['radius_m']) < .002
        if inliers.mean() < .8:
            raise NeedObservation('No consistent shaft surface')
        extent = np.sort(axial[inliers])
        # A long shaft may have only one or two pixels at the rim.
        count = np.searchsorted(extent, extent[0] + model['radius_m'])
        edge = np.median(extent[:max(1, min(7, count // 10))])
        return cls((p + edge * a) * FLIP, a * FLIP)

    def clear(self, obs, board):
        # A low view can cut off the end at the table segmentation plane.
        # Such a boundary is not a usable length measurement.
        return self.tip(obs.tcp)[2] > board.support + 2.5 * board.radius

    @classmethod
    def observe(cls, obs, board):
        tool = cls.fit(shaft_points(obs, board, 'wrist'))
        if not tool.clear(obs, board):
            raise NeedObservation('Distal edge too close to support cutoff')
        return tool

    @classmethod
    def wrist_series(cls, frames, board):
        """Fuse intermittent returns on a rigid camera-to-shaft attachment."""
        obs = frames[0]
        depths = np.stack([frame.cameras['wrist'].depth_m for frame in frames])
        valid = np.isfinite(depths) & (depths > 0)
        votes = max(2, len(frames) // 3)
        mask = valid.sum(axis=0) >= votes
        if not mask.any():
            raise NeedObservation('No repeatable wrist returns')
        median = np.zeros_like(depths[0])
        median[mask] = np.nanmedian(np.where(valid[:, mask], depths[:, mask], np.nan), axis=0)
        # Reject moving background returns outside a three-sigma band for
        # the 2 mm depth-noise stress test. Keep the original calibration.
        coherent = (abs(depths - median) < .006) & valid
        median[coherent.sum(axis=0) < votes] = 0
        wrist = replace(obs.cameras['wrist'], depth_m=median)
        fused = replace(obs, cameras={**obs.cameras, 'wrist': wrist})
        return cls.observe(fused, board)

    @classmethod
    def side_view(cls, frames, board):
        # The front camera can resolve a short shaft outside the wrist FOV.
        # Fuse several distinct views in the moving TCP frame.
        points = [shaft_points(f, board, 'front') for f in frames]
        tool = cls.fit(np.vstack(points))
        if not any(len(p) and tool.clear(f, board) for f, p in zip(frames, points)):
            raise NeedObservation('No clear side view of distal edge')
        return tool

    def tip(self, pose):
        return pose[..., :3] + rotation(pose).apply(self.end)

    def upright(self, reference):
        r = rotation(reference)
        return align_vectors(r.apply(self.axis), [0., 0., 1.]) * r
