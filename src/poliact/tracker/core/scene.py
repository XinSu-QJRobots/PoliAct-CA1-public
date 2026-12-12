"""Calibrated RGB-D sensor field: range noise, support plane, manipulator mask & color spaces."""
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from hashlib import blake2b
from itertools import product
from math import cos, pi, sqrt
from types import SimpleNamespace
import cv2
import numpy as np

from ...contracts import Camera
from ...perception.geometry import plane
from .spec import TrackerSpec

CALIBRATION_DIGEST_BYTES = 16
MAX_PLANE_TRIALS = 32
SUPPORT_SAMPLE_STRIDE = 8
NOISE_SAMPLE_STRIDE = 4
BILATERAL_DIAMETER = 5
MEDIAN_SORT_CAP = 32
HUE_SECTORS = 6

# Exact normal-distribution & chromatic mathematical constants (zero empirical tuning):
#   MAD_TO_SIGMA        = 1 / Phi^{-1}(0.75)
#   Q75_TO_SIGMA        = 1 / Phi^{-1}(0.875) for folded half-normal |Z| 75th percentile
#   LAPLACIAN_MAD_SCALE = sqrt(20) * Phi^{-1}(0.75)  for 2D 4-neighbor Laplacian of N(0,1)
#   LAPLACIAN_Q75_SCALE = sqrt(20) * Phi^{-1}(0.875) for 2D 4-neighbor Laplacian of N(0,1)
MAD_TO_SIGMA = 1.4826022
Q75_TO_SIGMA = 0.8693011
LAPLACIAN_MAD_SCALE = 3.0164102
LAPLACIAN_Q75_SCALE = 5.1445191
UPPER_QUARTILE = 0.75
HUE_SECTOR_STEP = 1.0 / HUE_SECTORS
HUE_HALF_SECTOR_COS = cos(pi / HUE_SECTORS)
SQRT3_HALF = 0.5 * sqrt(3.0)
BOX_CORNERS = np.array(list(product((-1., 1.), repeat=3)))


def fast_median_1d(values):
    """Median of a nonempty, finite float64 array without axis dispatch."""
    n = len(values)
    lo, hi = (n - 1) >> 1, n >> 1
    ordered = (np.sort(values) if n <= MEDIAN_SORT_CAP
               else np.partition(values, lo if lo == hi else (lo, hi)))
    if lo == hi:
        return float(ordered[hi]) + 0.
    return .5 * (float(ordered[lo] + ordered[hi]) + 0.)


def fast_quantile_1d(values, quantile):
    """Exact linear-interpolation 1D quantile via O(N) selection."""
    rank = quantile * (len(values) - 1)
    lo, hi = int(rank), min(int(rank) + 1, len(values) - 1)
    ordered = np.partition(values, (lo, hi))
    a, b = ordered[lo], ordered[hi]
    weight = rank - lo
    return a + weight * (b - a) if weight < .5 else b - (1 - weight) * (b - a)


def pixel_pitch(cam, z_vals):
    return fast_median_1d(np.asarray(z_vals, dtype=float).ravel()) / np.sqrt(cam.intrinsics[0, 0] * cam.intrinsics[1, 1])


def depth_tolerance(pitch, surface_sigma=TrackerSpec.surface_depth_sigma):
    """Calibrated RGB-D surface-depth tolerance (surface_depth_sigma * lateral pixel pitch)."""
    return surface_sigma * pitch


def is_thick_body(thickness, tolerance):
    """A body thicker than 2*tolerance resolves side walls and self-occludes its center layer."""
    return thickness >= tolerance + tolerance


def depth_jump(snr, rms, pitch, surface_sigma=TrackerSpec.surface_depth_sigma):
    return max(snr * rms, depth_tolerance(pitch, surface_sigma))


@lru_cache(maxsize=1)
def _hue_tables():
    values = np.arange(256)
    step = 180 // HUE_SECTORS
    hue = ((values + step // 2) // step) % HUE_SECTORS
    neutral = np.where(values * (1 / 255) > 0.5 * HUE_SECTOR_STEP, 0, HUE_SECTORS)
    return hue.astype(np.uint8), neutral.astype(np.uint8)


def hue_bins(colors):
    hsv = cv2.cvtColor(colors, cv2.COLOR_RGB2HSV)
    hue, neutral = _hue_tables()
    if colors.shape[0] == 1:
        return np.maximum(hue[hsv[..., 0]], neutral[hsv[..., 1]])
    return np.maximum(cv2.LUT(cv2.extractChannel(hsv, 0), hue),
                      cv2.LUT(cv2.extractChannel(hsv, 1), neutral))


def opponent_chromaticity(rgb):
    """Unit opponent-plane hue vector and saturation for RGB in [0, 255]."""
    arr = np.asarray(rgb, dtype=float) * (1 / 255)
    mx = np.max(arr, axis=-1)
    chroma = mx - np.min(arr, axis=-1)
    sat = np.where(mx > 1e-6, chroma / np.maximum(mx, 1e-6), 0.)
    c0, c1, c2 = np.moveaxis(arr, -1, 0)
    alpha = c0 - .5 * (c1 + c2)
    beta = SQRT3_HALF * (c1 - c2)
    norm = np.hypot(alpha, beta)
    ux = np.where(norm > 1e-6, alpha / np.maximum(norm, 1e-6), 0.)
    uy = np.where(norm > 1e-6, beta / np.maximum(norm, 1e-6), 0.)
    return ux, uy, sat


def rgb_to_lab_unit(rgb):
    """Convert single or batched RGB [0, 255] to normalized CIELAB [0, 1]."""
    arr = np.clip(np.rint(np.asarray(rgb, dtype=float)), 0, 255).astype(np.uint8)
    if arr.ndim == 1:
        return cv2.cvtColor(arr.reshape(1, 1, 3), cv2.COLOR_RGB2LAB)[0, 0].astype(float) * (1 / 255)
    return cv2.cvtColor(arr.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB)[:, 0, :].astype(float) * (1 / 255)


def _estimate_range_noise(arr, valid):
    """Planar-invariant isotropic 2D Laplacian quantile-envelope estimator of sensor range noise."""
    rows, cols = arr.shape
    if rows <= 2 or cols <= 2:
        return 0.
    stride = NOISE_SAMPLE_STRIDE
    c = arr[1:-1:stride, 1:-1:stride]
    u = arr[:-2:stride, 1:-1:stride]
    d = arr[2::stride, 1:-1:stride]
    l = arr[1:-1:stride, :-2:stride]
    r = arr[1:-1:stride, 2::stride]
    ok = (valid[1:-1:stride, 1:-1:stride] & valid[:-2:stride, 1:-1:stride]
          & valid[2::stride, 1:-1:stride] & valid[1:-1:stride, :-2:stride]
          & valid[1:-1:stride, 2::stride])
    if not ok.any():
        return 0.
    lap = np.abs(u + d + l + r - 4 * c)[ok]
    q50 = fast_median_1d(lap) / LAPLACIAN_MAD_SCALE
    q75 = float(fast_quantile_1d(lap, UPPER_QUARTILE)) / LAPLACIAN_Q75_SCALE
    return min(q50, q75)


def _repair_isolated_dropouts(arr, valid, tol, *, all_valid=None):
    """Fill isolated single-sample dropouts enclosed by four coplanar valid neighbors."""
    rows, cols = arr.shape
    is_complete = bool(valid.all()) if all_valid is None else bool(all_valid)
    if is_complete or rows <= 2 or cols <= 2:
        return arr, valid, False
    ok = (~valid[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1]
          & valid[1:-1, :-2] & valid[1:-1, 2:])
    if not ok.any():
        return arr, valid, False
    u, d, l, r = arr[:-2, 1:-1], arr[2:, 1:-1], arr[1:-1, :-2], arr[1:-1, 2:]
    hi = np.maximum(np.maximum(u, d), np.maximum(l, r))
    lo = np.minimum(np.minimum(u, d), np.minimum(l, r))
    fill = ok & ((hi - lo) <= tol)
    if not fill.any():
        return arr, valid, False
    out_a = np.array(arr, dtype=float, copy=True)
    out_v = valid.copy()
    out_a[1:-1, 1:-1][fill] = (u[fill] + d[fill] + l[fill] + r[fill]) / 4
    out_v[1:-1, 1:-1][fill] = True
    return out_a, out_v, True


def _clean_range_map(arr, valid, pitch, spec, scene_pitch=0., *, all_valid=None):
    """Repair pervasive 2D coplanar dropouts and apply bilateral filtering above Nyquist half-voxel noise."""
    sigma = _estimate_range_noise(arr, valid)
    scale = scene_pitch if scene_pitch > 0. else pitch
    noisy = sigma > .5 * scale and scale > 0.
    surf_sig = spec.surface_depth_sigma
    arr_c, valid_c, repaired = _repair_isolated_dropouts(
        arr, valid, depth_tolerance(pitch, surf_sig) + surf_sig * sigma, all_valid=all_valid
    )
    if repaired and not noisy:
        filled = int(np.count_nonzero(valid_c)) - int(np.count_nonzero(valid))
        rows, cols = arr.shape
        if filled <= rows + cols:
            arr_c, valid_c, repaired = arr, valid, False
    if noisy:
        src = np.where(valid_c, arr_c, 0.).astype(np.float32, copy=False)
        filtered = cv2.bilateralFilter(
            src, BILATERAL_DIAMETER, float(surf_sig * sigma), float(spec.coplanar_sigma)
        ).astype(np.float64)
        filtered[~valid_c] = 0.
        return filtered, valid_c, _estimate_range_noise(filtered, valid_c), True
    return arr_c, valid_c, 0., repaired


def depth_labels(mask, horizontal, vertical):
    """Put pixels and their admitted edges on a 4-connected lattice."""
    h, w = mask.shape
    lattice = np.zeros((2 * h - 1, 2 * w - 1), dtype=np.uint8)
    lattice[::2, ::2] = mask
    lattice[::2, 1::2] = horizontal
    lattice[1::2, ::2] = vertical
    count, labels = cv2.connectedComponentsWithAlgorithm(lattice, 4, cv2.CV_32S, cv2.CCL_WU)
    return count - 1, labels[::2, ::2]


def surface_steps(depth, valid, jump):
    horizontal = valid[:, :-1] & valid[:, 1:]
    vertical = valid[:-1] & valid[1:]
    dx = np.subtract(depth[:, 1:], depth[:, :-1], out=np.zeros_like(horizontal, dtype=depth.dtype), where=horizontal)
    dy = np.subtract(depth[1:], depth[:-1], out=np.zeros_like(vertical, dtype=depth.dtype), where=vertical)
    return horizontal, vertical, dx, dy, horizontal & (abs(dx) < jump), vertical & (abs(dy) < jump)


def fingerprint(*arrays):
    h = blake2b(digest_size=CALIBRATION_DIGEST_BYTES)
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(memoryview(a).cast('B'))
    return h.digest()


def freeze_observation(obs):
    """Retain the sensor values even when the producer reuses its image buffers."""
    if getattr(obs, '_frozen', False):
        return obs

    def copy(a):
        if isinstance(a, np.ndarray) and not a.flags.writeable:
            return a
        result = np.array(a, copy=True)
        result.flags.writeable = False
        return result

    cameras = {name: Camera(copy(cam.rgb), copy(cam.depth_m), copy(cam.intrinsics), copy(cam.camera_to_world))
               for name, cam in obs.cameras.items()}
    return SimpleNamespace(ref=obs.ref, cameras=cameras, tcp=copy(obs.tcp),
                           joints=copy(obs.joints), fingers_m=copy(obs.fingers_m),
                           control_dt=obs.control_dt, _frozen=True)


class _SharedVisuals:
    """Read-only lazy color-space & pyramid cache shared across co-resident trackers on one camera frame."""
    __slots__ = ('rgb', 'hsv', 'lab', 'gray', 'flow_pyramids')

    def __init__(self, rgb):
        self.rgb = rgb
        self.hsv = None
        self.lab = None
        self.gray = None
        self.flow_pyramids = {}


@dataclass(slots=True)
class View:
    camera: Camera
    world: np.ndarray
    valid: np.ndarray
    height: np.ndarray
    pixel_pitch: float
    world_to_camera: np.ndarray
    foreground: np.ndarray | None = None
    eligible_points: np.ndarray | None = None
    flat_foreground: np.ndarray | None = None
    _visuals: _SharedVisuals | None = field(default=None, repr=False)
    _all_valid: bool | None = field(default=None, repr=False)
    _manipulator_mask: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        if self._visuals is None:
            self._visuals = _SharedVisuals(self.camera.rgb)

    @property
    def flow_pyramids(self):
        return self._visuals.flow_pyramids

    @flow_pyramids.setter
    def flow_pyramids(self, value):
        self._visuals.flow_pyramids = {} if value is None else value

    @property
    def hsv(self):
        if self._visuals.hsv is None:
            self._visuals.hsv = cv2.cvtColor(self.camera.rgb, cv2.COLOR_RGB2HSV)
        return self._visuals.hsv

    @property
    def lab(self):
        """Orthogonal luminance-chrominance image in normalized float32 [0, 1] units."""
        if self._visuals.lab is None:
            raw = cv2.cvtColor(self.camera.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            raw *= 1 / 255
            self._visuals.lab = raw
        return self._visuals.lab

    @property
    def gray(self):
        if self._visuals.gray is None:
            self._visuals.gray = cv2.cvtColor(self.camera.rgb, cv2.COLOR_RGB2GRAY)
        return self._visuals.gray


class SceneCache:
    def __init__(self, *, max_frames: int = 1):
        self.max_frames = max(1, int(max_frames))
        self.episode_key = None
        self.scope = None
        self.max_finger_span = 0.
        self.views = {}
        self.support = None
        self.support_cameras = None
        self.frame_key = None
        self.frame_sensor = None
        self.frame_sensors: OrderedDict[tuple, tuple] = OrderedDict()
        self.derived_obs_key = None
        self.frame_heights: dict[tuple, dict[str, np.ndarray]] = {}
        self.frame_arm_masks: dict[tuple, np.ndarray] = {}

    def sync_derived_obs(self, obs_key):
        if obs_key != self.derived_obs_key:
            self.derived_obs_key = obs_key
            self.frame_heights.clear()
            self.frame_arm_masks.clear()

    def get_frame_sensor(self, key):
        if key == self.frame_key and self.frame_sensor is not None:
            return self.frame_sensor
        hit = self.frame_sensors.get(key)
        if hit is not None:
            self.frame_sensors.move_to_end(key)
            self.frame_key = key
            self.frame_sensor = hit
        return hit

    def put_frame_sensor(self, key, value):
        self.frame_key = key
        self.frame_sensor = value
        self.frame_sensors[key] = value
        self.frame_sensors.move_to_end(key)
        while len(self.frame_sensors) > self.max_frames:
            self.frame_sensors.popitem(last=False)


class FrameContext:
    def __init__(self, obs, spec, cache=None, held_roi=None, *, replay_frame=None):
        self.obs, self.spec = obs, spec
        self.elevated_band = None
        self.held_roi = replay_frame.held_roi if replay_frame is not None else held_roi
        cache = cache if cache is not None else SceneCache()
        self._cache = cache
        scope = obs.ref.key[:3]
        ep_key = scope[:2]
        if cache.episode_key != ep_key:
            cache.__init__(max_frames=cache.max_frames)
            cache.episode_key = ep_key
        if scope != cache.scope:
            cache.scope = scope
            cache.support = None
            cache.support_cameras = None
            cache.frame_key = None
            cache.frame_sensor = None
            cache.frame_sensors.clear()
            cache.derived_obs_key = None
            cache.frame_heights.clear()
            cache.frame_arm_masks.clear()
        cache.sync_derived_obs((obs.ref.key, id(obs)))
        live_span = float(np.sum(np.abs(obs.fingers_m)))
        cache.max_finger_span = max(cache.max_finger_span, live_span)
        self.live_finger_span = live_span
        self.max_finger_span = cache.max_finger_span
        self.closed_pad_span = spec.closed_jaw_pad_ratio * cache.max_finger_span
        self.views = {}

        f_key = (obs.ref.key, id(obs), spec.coplanar_sigma, spec.surface_depth_sigma, spec.sensor_noise_floor_m)
        self._frame_key = f_key
        cached_sensor = cache.get_frame_sensor(f_key) if replay_frame is None else None
        if cached_sensor is not None:
            tpl_views, points, self.bounds, self.workspace_span, self.pixel_pitch, self.sensor_noise = cached_sensor
            for name, tv in tpl_views.items():
                self.views[name] = View(
                    tv.camera, tv.world, tv.valid, np.empty(0), tv.pixel_pitch, tv.world_to_camera,
                    _visuals=tv._visuals, _all_valid=tv._all_valid,
                )
        else:
            samples = []
            sensor_noises = []
            retained = getattr(replay_frame, 'view_products', {})
            prepared = []
            raw_pitches = []
            for name, cam in obs.cameras.items():
                h, w = cam.depth_m.shape
                key = (h, w, cam.intrinsics.shape, cam.intrinsics.dtype.str, cam.intrinsics.tobytes(),
                       cam.camera_to_world.shape, cam.camera_to_world.dtype.str, cam.camera_to_world.tobytes())
                slot = cache.views.setdefault(name, {})
                if slot.get('calib') != key:
                    lens = (h, w, cam.intrinsics.tobytes())
                    if slot.get('lens') != lens:
                        v, u = np.indices((h, w))
                        slot['local'] = np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(cam.intrinsics).T
                        slot['lens'] = lens
                    rays = np.ascontiguousarray(slot['local'] @ cam.camera_to_world[:3, :3].T)
                    slot.update(calib=key, rays=rays, inverse=np.linalg.inv(cam.camera_to_world[:3, :3]))
                valid = np.isfinite(cam.depth_m) & (cam.depth_m > 0)
                complete = bool(valid.all())
                depth = cam.depth_m if complete else np.where(valid, cam.depth_m, 0.)
                if name in retained:
                    pitch = retained[name][0]
                else:
                    depths = depth.ravel() if complete else depth[valid]
                    pitch = pixel_pitch(cam, depths) if depths.size else 0.
                if pitch > 0.:
                    raw_pitches.append(pitch)
                prepared.append((name, cam, slot, valid, complete, depth, pitch))
            scene_pitch = float(np.cbrt(np.mean(np.power(raw_pitches, 3)))) if raw_pitches else 0.
            for name, cam, slot, valid, complete, depth, pitch in prepared:
                if name in retained:
                    pitch, foreground, flat = retained[name]

                    def unpack(mask):
                        return None if mask is None else np.unpackbits(mask, count=valid.size).reshape(valid.shape).view(bool)

                    world = slot['rays'] * depth[..., None]
                    world += cam.camera_to_world[:3, 3]
                    stride = SUPPORT_SAMPLE_STRIDE
                    samples.append(world[::stride, ::stride][valid[::stride, ::stride]])
                    view = View(cam, world, valid, np.empty(0), pitch, slot['inverse'], foreground=unpack(foreground),
                                flat_foreground=unpack(flat), _all_valid=complete)
                else:
                    depth_clean, valid, res_noise, changed = _clean_range_map(
                        depth, valid, pitch, spec, scene_pitch, all_valid=complete
                    )
                    if changed:
                        cam = Camera(cam.rgb, depth_clean, cam.intrinsics, cam.camera_to_world)
                        depth = depth_clean
                        complete = bool(valid.all())
                    if res_noise > 0.:
                        sensor_noises.append(res_noise)
                    world = slot['rays'] * depth[..., None]
                    world += cam.camera_to_world[:3, 3]
                    stride = SUPPORT_SAMPLE_STRIDE
                    samples.append(world[::stride, ::stride][valid[::stride, ::stride]])
                    view = View(cam, world, valid, np.empty(0), pitch, slot['inverse'], _all_valid=complete)
                self.views[name] = view
            points = np.concatenate(samples) if samples else np.empty((0, 3))
            self.bounds = (points.min(0), points.max(0)) if len(points) else None
            self.workspace_span = float(np.linalg.norm(self.bounds[1] - self.bounds[0])) if self.bounds is not None else 0.
            pitches = [v.pixel_pitch for v in self.views.values() if v.pixel_pitch > 0.]
            self.pixel_pitch = float(np.median(pitches)) if pitches else 0.
            self.sensor_noise = max(sensor_noises, default=0.)
            if replay_frame is None:
                cache.put_frame_sensor(
                    f_key, (self.views, points, self.bounds, self.workspace_span, self.pixel_pitch, self.sensor_noise)
                )
        fit = replay_frame.support if replay_frame is not None else cache.support
        cameras = frozenset(self.views)
        surf_sig = spec.surface_depth_sigma
        if replay_frame is None and (fit is None or cache.support_cameras != cameras or not len(points) or
                np.count_nonzero(np.abs((points - fit['center']) @ fit['normal'])
                                 <= surf_sig * max(fit['rms'], self.pixel_pitch, self.sensor_noise))
                < spec.min_support_inlier_ratio * len(points)):
            try:
                fit = plane(points, tolerance=max(self.pixel_pitch, surf_sig * self.sensor_noise), normal=[0, 0, 1],
                            trials=MAX_PLANE_TRIALS, min_alignment=1 / np.hypot(1, 1 / spec.foreground_snr))
            except ValueError:
                fit = None
            if fit is not None and self.sensor_noise > fit['rms']:
                fit = {**fit, 'rms': self.sensor_noise}
            cache.support_cameras, cache.support = cameras, fit
        elif fit is not None and self.sensor_noise > fit['rms']:
            fit = {**fit, 'rms': self.sensor_noise}
        self.support = fit
        self._support_key = (
            None if fit is None else (fit['center'].tobytes(), fit['normal'].tobytes(), float(fit['rms']))
        )
        self.height_sigma = max(fit['rms'], .5 * self.pixel_pitch) if fit is not None else .5 * self.pixel_pitch
        h_cache_key = (f_key, self._support_key) if replay_frame is None else None
        cached_heights = cache.frame_heights.get(h_cache_key) if h_cache_key is not None else None
        if cached_heights is not None and len(cached_heights) == len(self.views):
            for name, view in self.views.items():
                view.height = cached_heights[name]
        else:
            new_heights = {}
            for name, view in self.views.items():
                if fit is None:
                    view.height = np.full(view.valid.shape, np.nan)
                elif np.array_equal(fit['normal'], (0., 0., 1.)):
                    view.height = view.world[..., 2] - fit['center'][2]
                else:
                    normal = fit['normal']
                    slot = cache.views[name]
                    nkey = normal.tobytes()
                    if slot.get('normal_key') != nkey or slot.get('ray_z_calib') != slot.get('calib'):
                        slot['ray_z'] = slot['rays'] @ normal
                        slot['normal_key'] = nkey
                        slot['ray_z_calib'] = slot.get('calib')
                    cam = view.camera
                    offset = float((cam.camera_to_world[:3, 3] - fit['center']) @ normal)
                    all_ok = view._all_valid if view._all_valid is not None else bool(view.valid.all())
                    depth = cam.depth_m if all_ok else np.where(view.valid, cam.depth_m, 0.)
                    view.height = slot['ray_z'] * depth + offset
                new_heights[name] = view.height
            if h_cache_key is not None:
                cache.frame_heights[h_cache_key] = new_heights

    @property
    def height_floor(self):
        return self.spec.foreground_snr * self.height_sigma

    def set_elevation_band(self, heights, *, bounded=True):
        """Restrict planar extraction to the calibrated coplanar elevation band above support."""
        if self.support is None or not heights:
            return None
        band_margin = self.spec.coplanar_sigma * self.height_sigma
        if all(h is not None and h > band_margin for h in heights):
            ceiling = max(heights) + band_margin if bounded else None
            self.elevated_band = (min(heights), ceiling)
            for v in self.views.values():
                v._manipulator_mask = v.eligible_points = None
        return self.elevated_band

    def eligible(self, name):
        v = self.views[name]
        if v.eligible_points is None:
            if self.spec.manipulated_targets and self.spec.geometry_mode != 'planar' and self.held_roi is None:
                v.eligible_points = v.valid
            else:
                v.eligible_points = v.valid & ~self.manipulator_mask(name)
        return v.eligible_points.copy()

    def manipulator_mask(self, name):
        """Known kinematic occupancy field for jaw, wrist carriage, and connected forearm outside held ROI."""
        v = self.views[name]
        if v._manipulator_mask is not None:
            return v._manipulator_mask
        pad_pitch = self.spec.coplanar_sigma * v.pixel_pitch
        tcp = self.obs.tcp[:3]
        held_key = (
            None
            if self.held_roi is None
            else (tuple(float(c) for c in self.held_roi[0]), float(self.held_roi[1]))
        )
        arm_key = (
            name,
            self._frame_key,
            self._support_key,
            float(self.closed_pad_span),
            float(self.max_finger_span),
            float(self.spec.foreground_snr),
            held_key,
        )
        base_jaw = self._cache.frame_arm_masks.get(arm_key)
        if base_jaw is None:
            jaw_span = max(self.live_finger_span, self.closed_pad_span) + pad_pitch
            wrist_span = max(self.live_finger_span, self.max_finger_span) + pad_pitch
            below_span = self.live_finger_span + pad_pitch
            pose = v.camera.camera_to_world
            corners = tcp + wrist_span * BOX_CORNERS - pose[:3, 3]
            local = corners @ v.world_to_camera.T
            image = local @ v.camera.intrinsics.T
            divisor = image[:, -1]
            crop = np.s_[:, :]
            base_jaw = np.zeros_like(v.valid)
            early_empty = False
            if (local[:, -1] > 0).all() and (divisor > 0).all():
                uv = image[:, :-1] / divisor[:, None]
                dims = v.valid.shape[::-1]
                left, top = np.clip(np.floor(uv.min(axis=0)), 0, dims).astype(int)
                right, bottom = np.clip(np.ceil(uv.max(axis=0)) + 1, 0, dims).astype(int)
                if left >= right or top >= bottom:
                    early_empty = True
                else:
                    crop = np.s_[top:bottom, left:right]
                    nearest, farthest, _, _ = cv2.minMaxLoc(v.camera.depth_m[crop], mask=v.valid[crop].view(np.uint8))
                    if nearest > divisor.max() + v.pixel_pitch or farthest < divisor.min() - v.pixel_pitch:
                        early_empty = True
            if not early_empty:
                points = v.world[crop]
                x, y, z = points.transpose(2, 0, 1)
                tx, ty, tz = tcp
                h_rel = (points - tcp) @ self.support['normal'] if self.support is not None else z - tz
                dx, dy = np.abs(x - tx), np.abs(y - ty)
                fingertip = (dx <= jaw_span) & (dy <= jaw_span) & (h_rel >= -below_span) & (h_rel <= jaw_span)
                wrist = (dx <= wrist_span) & (dy <= wrist_span) & (h_rel > jaw_span) & (h_rel <= wrist_span)
                near = (fingertip | wrist) & v.valid[crop]
                if self.held_roi is not None:
                    center, radius = self.held_roi
                    near &= np.sum((points - center) ** 2, axis=-1) > radius ** 2
                base_jaw[crop] = near
                if self.support is not None and near.any():
                    tcp_height = (tcp - self.support['center']) @ self.support['normal']
                    above = v.valid & (v.height > tcp_height + wrist_span)
                    if self.held_roi is not None:
                        above &= np.sum((v.world - center) ** 2, axis=-1) > radius ** 2
                    if above.any():
                        jump = depth_jump(self.spec.foreground_snr, self.support['rms'], v.pixel_pitch, self.spec.surface_depth_sigma)
                        active = (v.valid & (v.height > jump)) | above | base_jaw
                        bx, by, bw, bh = cv2.boundingRect(active.view(np.uint8))
                        if bw:
                            vh, vw = v.valid.shape
                            x0, y0 = max(0, bx - 1), max(0, by - 1)
                            x1, y1 = min(vw, bx + bw + 1), min(vh, by + bh + 1)
                            box = np.s_[y0:y1, x0:x1]
                            *_, step_x, step_y = surface_steps(v.camera.depth_m[box], v.valid[box], jump)
                            count, labels = depth_labels(v.valid[box], step_x, step_y)
                            jaw_box = base_jaw[box]
                            airborne = np.zeros(count + 1, dtype=bool)
                            airborne[labels[jaw_box]] = True
                            airborne[labels[v.valid[box] & (v.height[box] <= jump)]] = False
                            attached = airborne[labels]
                            if not airborne[labels[jaw_box]].all():
                                hi_mask = above[box] | jaw_box
                                hx, hy, hw, hh = cv2.boundingRect(hi_mask.view(np.uint8))
                                if hw:
                                    hbox = np.s_[hy:hy + hh, hx:hx + hw]
                                    hi_count, hi_labels = depth_labels(hi_mask[hbox], step_x[hy:hy + hh, hx:hx + hw - 1],
                                                                       step_y[hy:hy + hh - 1, hx:hx + hw])
                                    upper = np.zeros(hi_count + 1, dtype=bool)
                                    upper[hi_labels[jaw_box[hbox]]] = True
                                    attached[hbox] |= upper[hi_labels]
                            base_jaw[box] |= above[box] & attached
            self._cache.frame_arm_masks[arm_key] = base_jaw
        jaw = base_jaw
        band = self.elevated_band
        if band is not None and band[1] is not None and self.support is not None:
            tcp_height = (tcp - self.support['center']) @ self.support['normal']
            if tcp_height > band[1] + pad_pitch:
                jaw = base_jaw & (v.height > band[1])
        v._manipulator_mask = jaw
        return jaw
