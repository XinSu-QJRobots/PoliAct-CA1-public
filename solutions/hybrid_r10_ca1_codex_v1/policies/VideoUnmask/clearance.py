"""Swept hand clearance against the panoramic RGB-D point cloud."""
import numpy as np
from poliact.contracts import NeedObservation
from poliact.perception.geometry import project

from .vision import external_points


class Scene:
    def __init__(self, initial, support):
        self.points = np.empty((0, 3))
        self.support = support
        self.opening = float(sum(initial.fingers_m))
        self.home = initial.tcp.copy()
        self.reference = initial.cameras['front']
        self.observe(initial)

    def observe(self, ob):
        """Add obstacles revealed from an unloaded survey position."""
        parts = [self.points]
        for view in ob.cameras:
            p, _ = external_points(ob, view)
            p = p[p[:, 2] > self.support + .005]
            if view == 'front' and len(self.points):
                # The forearm can pass through the front view as the wrist
                # descends. Reject high returns in previously seen free space.
                high = np.flatnonzero(p[:, 2] > ob.tcp[2]+.03)
                if len(high):
                    uv, depth = project(self.reference, p[high])
                    u,v = np.floor(uv).astype(int).T
                    h,w = self.reference.depth_m.shape
                    inside = (u>=0) & (u<w) & (v>=0) & (v<h) & (depth>0)
                    free = self.reference.depth_m[v[inside],u[inside]] > depth[inside]+.01
                    p = np.delete(p, high[inside][free], axis=0)
            parts.append(p)
        self.points = np.vstack(parts)

    def column_clear(self, xy, z, yaw, target=None):
        """Test the full vertical sweep down to z, at fixed tool heading."""
        p = self.points[self.points[:, 2] > z-.011]
        c, s = np.cos(yaw), np.sin(yaw)
        dx, dy = np.abs((p[:, :2]-xy) @ np.array([[c, -s], [s, c]])).T
        # The wide part of the hand sits above the tips. Include clearance
        # around the wrist and the camera offset in any orientation.
        upper = (p[:, 2] > z+.03) & (((dx < .037) & (dy < .105)) | (dx**2+dy**2 < .061**2))
        tips = (dx < .015) & (dy < self.opening/2 + .016)
        if target is not None:
            own = np.linalg.norm(p[:, :2]-target.xy, axis=1) < .8*target.width
            tips &= ~(own & (p[:, 2] <= target.z+.004))
        return not np.any(upper | tips)

    def transit_height(self, start, end):
        # Use a circumscribed disk during combined translation and rotation.
        # The maximum in the swept corridor also bounds both vertical ends.
        p = self.points
        d = end-start
        along = np.clip((p[:, :2]-start) @ d / max(1e-9, d @ d), 0, 1)
        distance = np.linalg.norm(p[:, :2]-start-along[:, None]*d, axis=1)
        return np.max(p[distance < .12, 2], initial=-np.inf) + .03

    def route(self, tcp, xy, z, yaw):
        """Direct open transit or rise, cross above the obstruction, descend."""
        high = self.transit_height(tcp[:2], xy)
        if high > min(tcp[2], z):
            if high > self.home[2]:
                raise NeedObservation('obstacle above available clearance')
            if tcp[2] < high:
                if not self.column_clear(tcp[:2], tcp[2], tcp[5]):
                    raise NeedObservation('blocked vertical retreat')
                yield tcp[:2], high, tcp[5]
            if z < high:
                if not self.column_clear(xy, z, yaw):
                    raise NeedObservation('blocked vertical approach')
                yield xy, high, yaw
        yield xy, z, yaw
