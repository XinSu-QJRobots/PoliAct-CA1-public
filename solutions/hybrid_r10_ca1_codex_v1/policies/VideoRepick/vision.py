"""Table-relative depth measurements for a set of identical small solids."""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=4)
def pixels(shape):
    return np.indices(shape, dtype=np.float32) + 0.5


@dataclass
class Patch:
    xyz: np.ndarray
    area: float
    cloud: np.ndarray
    shared: bool = False

    @property
    def xy(self):
        return self.xyz[:2]


def patch(cloud, area, shared=False):
    return Patch(np.r_[cloud[:, :2].mean(0), np.median(cloud[:, 2])], area, cloud, shared)


class View:
    """Compute heights first, then unproject only the required pixels."""
    def __init__(self, camera):
        self.depth = camera.depth_m
        v, u = pixels(self.depth.shape)
        k = camera.intrinsics
        self.x = (u - k[0, 2]) / k[0, 0]
        self.y = (v - k[1, 2]) / k[1, 1]
        self.f2 = k[0, 0] * k[1, 1]
        self.rotation = camera.camera_to_world[:3, :3]
        self.origin = camera.camera_to_world[:3, 3]
        a, b, c = self.rotation[2]
        self.z = self.origin[2] + self.depth * (a*self.x + b*self.y + c)
        self.z[self.depth <= 0] = np.nan

    def support(self, floor):
        # Account for small independent depth offsets of the two views.
        z = self.z[::4, ::4]
        local = z[np.abs(z-floor)<.006]
        return np.median(local) if len(local)>100 else floor

    def points(self, v, u):
        d = self.depth[v, u]
        return np.column_stack((self.x[v,u]*d, self.y[v,u]*d, d)) @ self.rotation.T + self.origin

    def clear_pads(self, mask, frame):
        # Remove the two finger volumes during opening and withdrawal.
        j,i = np.nonzero(mask & (self.z>frame.tcp[2]-.012))
        if len(j):
            x,y = (self.points(j,i)[:,:2]-frame.tcp[:2]).T
            c,s = np.cos(frame.tcp[5]), np.sin(frame.tcp[5])
            u,w = x*c+y*s, np.abs(y*c-x*s)-frame.fingers_m.mean()
            pad = (abs(u)<.012) & (w>-.001) & (w<.023)
            mask[j[pad],i[pad]] = False
        return mask

    def regions(self, mask, min_pixels=4):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        for label, (u, v, w, h, n) in enumerate(stats[1:], 1):
            if n < min_pixels:
                continue
            j, i = np.nonzero(labels[v:v+h,u:u+w] == label)
            j += v
            i += u
            p = self.points(j, i)
            # Area of the pixel footprints on the horizontal surface.
            dz = self.origin[2] - np.median(p[:,2])
            if dz > 0:
                yield patch(p, n * float(self.depth[j,i].mean())**3 / (self.f2 * dz))


def button(frame, floor):
    """Score a raised plateau by the lower terrace visible around it.

    The two views can see complementary arcs. The height separation has
    to be resolved by the depth sensor but need not be a fixed step size.
    """
    choices = []
    for cam in frame.cameras.values():
        v = View(cam)
        base = v.support(floor)
        ground = v.z[np.abs(v.z-base) < .005]
        noise = np.median(np.abs(ground-base)) if len(ground) else 0.
        band = max(.0013, 2.5*noise)
        near = (v.z > base+2*band) & (v.z < frame.tcp[2]-.025)
        p = v.points(*np.nonzero(near))
        levels = p[:,2]
        while len(levels) >= 6:
            mm, count = np.unique(np.round(levels, 3), return_counts=True)
            if max(count) < 4:
                break
            z = mm[np.argmax(count)]
            levels = levels[np.abs(levels-z) > band]
            for cap in v.regions(np.abs(v.z-z) < band, 6):
                r = np.sqrt(cap.area/np.pi)
                q = p - cap.xyz
                dist = np.linalg.norm(q[:,:2],axis=1)
                rim = q[(dist > r) & (dist < 2*r) & (q[:,2] < -band)]
                if not len(rim):
                    continue
                rim = rim[np.abs(rim[:,2]-np.median(rim[:,2])) <= band]
                if len(rim) < max(4, .2*len(cap.cloud)):
                    continue
                theta = np.arctan2(rim[:,1],rim[:,0])
                coverage = len(np.unique(np.floor(theta*6/np.pi)))/12
                # Discard isolated pixels and narrow side strips. A terrace
                # occupies horizontal area over a range of bearings.
                if coverage < .25 or abs(np.mean(np.exp(1j*theta))) > .87:
                    continue
                core = np.linalg.norm(cap.cloud[:,:2]-cap.xy,axis=1)<.65*r
                score = coverage**2 * np.sqrt(len(rim)*core.sum())
                if score>0:
                    choices.append((score,cap))
    if not choices:
        return None
    def evidence(candidate):
        score,cap = candidate
        return score + sum(s for s,q in choices if q is not cap and
                           abs(q.xyz[2]-cap.xyz[2]) < .003 and
                           np.linalg.norm(q.xy-cap.xy)<.4*np.sqrt(cap.area))
    return max(choices,key=lambda item:(evidence(item),item[0]))[1]


def separate(region):
    """Estimate both centers of a touching pair, only for data association."""
    q = region.cloud
    xy = q[:,:2] - region.xy
    axis = np.linalg.eigh(xy.T @ xy)[1][:,-1]
    side = xy @ axis > 0
    for _ in range(4):
        a, b = xy[side].mean(0), xy[~side].mean(0)
        side = (xy - (a+b)/2) @ (a-b) > 0
    for use in (side, ~side):
        yield patch(q[use], region.area * use.mean(), True)


@dataclass
class Scene:
    floor: float
    height: float
    area: float
    control: Patch | None

    @property
    def scale(self):
        return np.sqrt(self.area)

    @classmethod
    def measure(cls, approach, live, floor):
        # Measure the piece as the fingers approach it. A moving piece
        # need not have occupied the grasp site at the start of the video.
        aperture = max(f.fingers_m.sum() for f in approach)
        refs = []
        for f in reversed(approach):
            if f.tcp[2]-floor < .75*aperture:
                continue
            for camera in f.cameras.values():
                v = View(camera)
                base = v.support(floor)
                mask = (v.z>base+.004) & (v.z<f.tcp[2]-.012)
                pts = v.points(*np.nonzero(mask))
                near = np.linalg.norm(pts[:,:2]-f.tcp[:2],axis=1)<.5*aperture
                if near.sum()<6:
                    continue
                top = np.percentile(pts[near,2],75)
                parts = [p for p in v.regions(mask & (abs(v.z-top)<.004))
                         if np.linalg.norm(p.xy-f.tcp[:2])<.5*aperture]
                if parts:
                    ref = min(parts,key=lambda p:np.linalg.norm(p.xy-f.tcp[:2]))
                    refs.append((ref.xyz[2]-base,ref.area,len(ref.cloud)))
            if len(refs)>=5:
                break
        if refs:
            best = sorted(refs,key=lambda r:-r[2])[:3]
            height, area, _ = np.median(best,axis=0)
        else:
            # With the grasp site hidden, estimate the repeated visible
            # geometry from the wide execution observation.
            tops = []
            for camera in live.cameras.values():
                v = View(camera)
                for p in v.regions((v.z>floor+.005)&(v.z<floor+2*aperture)):
                    top = np.percentile(p.cloud[:,2],90)
                    area = p.area*np.mean(p.cloud[:,2]>top-.004)
                    if 0<area<aperture**2:
                        tops.append((top-floor,area))
            if not tops:
                raise ValueError('Grasp and execution views both obstructed')
            height,area = np.median(tops,axis=0)
        scene = cls(floor, height, area, button(live,floor))
        areas = [p.area for p in scene.surfaces(live) if not p.shared and p.area>.6*area]
        if areas:
            scene.area = float(np.median(areas))
        return scene

    def surfaces(self, frame):
        candidates = []
        for camera in frame.cameras.values():
            v = View(camera)
            top = v.support(self.floor)+self.height
            slab = np.abs(v.z-top) < max(.004,.1*self.height)
            if frame.tcp[2] < top+.025:
                v.clear_pads(slab,frame)
            for p in v.regions(slab):
                if not .22*self.area < p.area < 2.7*self.area:
                    continue
                centered = p.cloud[:,:2]-p.xy
                inertia = np.linalg.eigvalsh(centered.T @ centered)
                if inertia[0] < .04*inertia[1]:  # vertical edges through the slab
                    continue
                if self.control is not None and np.linalg.norm(p.xy-self.control.xy) < .8*np.sqrt(self.control.area):
                    continue
                if p.area > 1.55*self.area:
                    candidates.extend(separate(p))
                else:
                    candidates.append(p)
        # Prefer the most complete top when the other camera clips it.
        candidates.sort(key=lambda p:(p.shared, abs(np.log(p.area/self.area)), -len(p.cloud)))
        unique = []
        for p in candidates:
            if all(np.linalg.norm(p.xy-q.xy) > .82*self.scale for q in unique):
                unique.append(p)
        return unique

    def wrist(self, frame):
        """Full silhouettes include pieces that have fallen onto their sides."""
        if 'wrist' not in frame.cameras:
            return
        v = View(frame.cameras['wrist'])
        mask = (v.z > self.floor+.005) & (v.z < self.floor+1.7*self.height)
        if frame.tcp[2] < self.floor+2.1*self.height:
            v.clear_pads(mask,frame)
        for p in v.regions(mask, 8):
            if self.control is not None and np.linalg.norm(p.xy-self.control.xy) < np.sqrt(self.control.area):
                continue
            if p.area < .32*self.area or p.area > 3.5*self.area:
                continue
            top = np.percentile(p.cloud[:,2], 96)
            flat = p.cloud[p.cloud[:,2] > top-.0025]
            if len(flat)/len(p.cloud)*p.area > .5*self.area:
                result = patch(flat, p.area*len(flat)/len(p.cloud))
            else:
                result = patch(p.cloud, p.area)
            result.xyz[2] = top
            if result.area > 1.55*self.area:
                yield from separate(result)
            else:
                yield result
