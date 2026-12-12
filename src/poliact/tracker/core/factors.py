"""Unified 3-factor spatiotemporal probabilistic energy model (Identity + Dynamics + Visibility)."""
from collections import defaultdict, deque
from dataclasses import dataclass, field
from math import exp, log, sqrt
import numpy as np
from scipy.spatial.distance import cdist

from ...contracts import NeedObservation
from .motion import MIN_MOTION_SCALE, imm_kinematic_nllr, student_t_nll
from .scene import HUE_SECTORS, Q75_TO_SIGMA, UPPER_QUARTILE, fast_median_1d, fast_quantile_1d, rgb_to_lab_unit
from .solver import INF, isolate_contested_junctions
from .spec import chamfer_points_of, symmetry_fold_of, window_frames
from .types import HISTORY_WINDOW, diameter
from .visibility import CLEAR, OCCLUDED, OcclusionBounds, assess_visibility_frames, probe_indices

EDGE_BATCH_CAP = 32768
PAIR_ROW_CHUNK = 256
INV_SQRT3 = 1.0 / sqrt(3.0)
INV_SQRT12 = 1.0 / sqrt(12.0)
QUANT_HUE_FLOOR = INV_SQRT12 / HUE_SECTORS


@dataclass
class Frame:
    obs: object
    candidates: list
    nodes: list[int]
    continuous_time_s: float
    held: dict | None = None
    support: dict | None = None
    held_roi: tuple | None = None
    view_products: dict = field(default_factory=dict)
    _geometry_cache: np.ndarray | None = field(default=None, init=False, repr=False)
    _depth_cache: dict = field(default_factory=dict, init=False, repr=False)

    def replace_candidate(self, index, m):
        self.candidates[index] = m
        self._geometry_cache = None

    def candidate_geometry(self):
        if self._geometry_cache is None:
            if not self.candidates:
                self._geometry_cache = np.empty((0, 5), dtype=float)
            else:
                self._geometry_cache = np.array(
                    [[m.xyz[0], m.xyz[1], m.xyz[2], diameter(m), m.size[2]] for m in self.candidates],
                    dtype=float,
                )
        return self._geometry_cache


class Scales:
    """Self-calibrated episode noise, kinematics, illumination-adaptive Lab & scale statistics."""
    def __init__(self, spec):
        self.spec = spec
        self.sizes = deque(maxlen=HISTORY_WINDOW)
        self.errors = deque(maxlen=HISTORY_WINDOW)
        self.speeds = deque(maxlen=HISTORY_WINDOW)
        self.moving_speeds = deque(maxlen=HISTORY_WINDOW)
        self.lab_deltas = deque(maxlen=HISTORY_WINDOW)
        self.hue_deltas = deque(maxlen=HISTORY_WINDOW)
        self.logd_deltas = deque(maxlen=HISTORY_WINDOW)
        self.intervals = deque(maxlen=HISTORY_WINDOW)
        self.noise = float(spec.sensor_noise_floor_m)
        self.diameter = max(2.0 * self.noise, MIN_MOTION_SCALE)
        self.cadence = max(0.5 * float(spec.concealment_window_s), 1e-3)
        self.speed = (max(float(spec.reference_speed_m_s), self.noise / self.cadence)
                      if spec.motion_persistence > 0.0 else self.noise / self.cadence)
        self.workspace_span = float(spec.workspace_span_m) if spec.workspace_span_m > 0.0 else 2.0 * self.diameter
        self.max_finger_span = 0.0
        self._max_scene_span = 0.0
        self._xyz_min = None
        self._xyz_max = None
        quant_lab = spec.surface_depth_sigma / 255.0
        self.sigma_lab = np.array([quant_lab, quant_lab, quant_lab], dtype=float)
        self.sigma_hue = QUANT_HUE_FLOOR
        self.sigma_logd = sqrt(2.0) * self.noise / max(self.diameter, self.noise)

    def update(self, pitch, sizes, errors, speeds, lab_d, hue_d, logd_d,
               dt=None, centers=None, finger_span=0.0, scene_span=0.0):
        spec = self.spec
        if finger_span > self.max_finger_span:
            self.max_finger_span = float(finger_span)
        if scene_span is not None and scene_span > self._max_scene_span:
            self._max_scene_span = float(scene_span)
        if dt is not None and dt > MIN_MOTION_SCALE:
            self.intervals.append(float(dt))
        self.sizes.extend(sizes)
        self.errors.extend(errors)
        if centers:
            pts = np.asarray(centers, dtype=float)
            cmin, cmax = pts.min(axis=0), pts.max(axis=0)
            self._xyz_min = cmin if self._xyz_min is None else np.minimum(self._xyz_min, cmin)
            self._xyz_max = cmax if self._xyz_max is None else np.maximum(self._xyz_max, cmax)
        if self.intervals:
            self.cadence = fast_median_1d(np.asarray(self.intervals, dtype=float))
        if self.sizes:
            self.diameter = fast_median_1d(np.asarray(self.sizes, dtype=float))
        if spec.workspace_span_m > 0.0:
            self.workspace_span = float(spec.workspace_span_m)
        else:
            cand_span = float(np.linalg.norm(self._xyz_max - self._xyz_min)) if self._xyz_min is not None else 0.0
            self.workspace_span = max(2.0 * self.diameter, self._max_scene_span, cand_span)
        med_err = fast_median_1d(np.asarray(self.errors, dtype=float)) if self.errors else 0.
        self.noise = max(spec.coplanar_sigma * pitch, med_err, spec.sensor_noise_floor_m)
        for spd in speeds:
            self.speeds.append(float(spd))
            if spec.motion_persistence > 0. and dt is not None and spd * dt > spec.surface_depth_sigma * self.noise:
                self.moving_speeds.append(float(spd))
        self.lab_deltas.extend(lab_d)
        self.hue_deltas.extend(hue_d)
        self.logd_deltas.extend(logd_d)

        safe_cadence = max(self.cadence, MIN_MOTION_SCALE)
        if self.moving_speeds:
            v_q = float(fast_quantile_1d(np.fromiter(self.moving_speeds, dtype=float, count=len(self.moving_speeds)), UPPER_QUARTILE))
        elif self.speeds:
            v_q = float(fast_quantile_1d(np.fromiter(self.speeds, dtype=float, count=len(self.speeds)), UPPER_QUARTILE))
        else:
            v_q = 0.
        prior_v = float(spec.reference_speed_m_s) if spec.motion_persistence > 0. else 0.
        self.speed = max(prior_v, self.noise / safe_cadence, v_q)

        quant_lab = spec.surface_depth_sigma / 255.0
        if self.lab_deltas:
            arr = np.asarray(self.lab_deltas, dtype=float)
            sig_c = Q75_TO_SIGMA * np.quantile(arr, UPPER_QUARTILE, axis=0)
            self.sigma_lab = np.array([max(quant_lab, spec.coplanar_sigma * float(sig_c[0])),
                                       max(quant_lab, float(sig_c[1])),
                                       max(quant_lab, float(sig_c[2]))], dtype=float)
        if self.hue_deltas:
            h_arr = np.fromiter(self.hue_deltas, dtype=float, count=len(self.hue_deltas))
            self.sigma_hue = max(QUANT_HUE_FLOOR, Q75_TO_SIGMA * float(fast_quantile_1d(h_arr, UPPER_QUARTILE)))
        logd_phys = sqrt(2.0) * self.noise / max(self.diameter, self.noise)
        if self.logd_deltas:
            ld_arr = np.fromiter(self.logd_deltas, dtype=float, count=len(self.logd_deltas))
            self.sigma_logd = max(logd_phys, Q75_TO_SIGMA * float(fast_quantile_1d(ld_arr, UPPER_QUARTILE)))
        else:
            self.sigma_logd = logd_phys

    def summary(self):
        return {
            'noise_m': round(self.noise, 5), 'diameter_m': round(self.diameter, 5),
            'speed_m_s': round(self.speed, 4), 'cadence_s': round(self.cadence, 4),
            'workspace_span_m': round(self.workspace_span, 4),
            'sigma_lab': [round(float(x), 4) for x in self.sigma_lab],
            'sigma_hue': round(self.sigma_hue, 4), 'sigma_logd': round(self.sigma_logd, 4),
        }


# === Factor 1: Intrinsic Rigid-Body Identity (Photometry + Scale + Orientation + Shape) ===

def cyclic_hue_emd_batch(hist_a, hist_b):
    """Exact circular 1D Earth Mover's Distance on chromatic hue histograms, normalized to [0, 1]."""
    ha, hb = hist_a[..., :HUE_SECTORS], hist_b[..., :HUE_SECTORS]
    sa, sb = ha.sum(axis=-1), hb.sum(axis=-1)
    both = (sa > 1e-6) & (sb > 1e-6)
    na = np.where(both[..., None], ha / np.maximum(sa[..., None], 1e-6), 1.0 / HUE_SECTORS)
    nb = np.where(both[..., None], hb / np.maximum(sb[..., None], 1e-6), 1.0 / HUE_SECTORS)
    cdf = np.cumsum(na - nb, axis=-1)
    med = np.median(cdf, axis=-1, keepdims=True)
    emd = np.sum(np.abs(cdf - med), axis=-1) / (0.5 * HUE_SECTORS)
    tv = 0.5 * np.sum(np.abs(hist_a - hist_b), axis=-1)
    return np.where(both, emd, tv)


def identity_nllr(da, db, lab_a, lab_b, hist_a, hist_b, scales, spec,
                  *, yaw_a=None, yaw_b=None, has_yaw=None):
    """Unified Factor 1: Intrinsic rigid-body identity NLLR (shared by online & global graph)."""
    nu = spec.heavy_tail_dof
    abs_log_r = np.abs(np.log(np.maximum(da, MIN_MOTION_SCALE) / np.maximum(db, MIN_MOTION_SCALE)))
    logd_z = abs_log_r / scales.sigma_logd
    nll_shape = spec.geometry_weight * student_t_nll(logd_z * logd_z, dim=1, nu=nu)

    if spec.appearance_weight > 0.:
        dlab = (lab_a - lab_b) / scales.sigma_lab
        lab_sq = np.sum(dlab * dlab, axis=-1)
        hue_z = cyclic_hue_emd_batch(hist_a, hist_b) / scales.sigma_hue
        raw_d = 0.5 * (student_t_nll(lab_sq, dim=3, nu=nu) + student_t_nll(hue_z * hue_z, dim=1, nu=nu))
        eps = spec.appearance_outlier_prior
        nll_app = spec.appearance_weight * (-np.logaddexp(log(1.0 - eps) - raw_d, log(eps)))
    else:
        nll_app = np.zeros_like(nll_shape)

    nll_yaw = np.zeros_like(nll_shape)
    fold = symmetry_fold_of(spec.pose_symmetry)
    if fold != 'inf' and spec.orientation_weight > 0. and yaw_a is not None and yaw_b is not None and has_yaw is not None:
        nll_yaw = np.where(has_yaw, spec.orientation_weight * (1.0 - np.cos((yaw_a - yaw_b) * fold)), 0.0)

    return nll_app + nll_shape + nll_yaw, abs_log_r, logd_z, nll_shape


def surface_contained(ma, mb, noise, coplanar_sigma):
    """True when the smaller measurement's point cloud lies on the larger body's surface."""
    da, db = diameter(ma), diameter(mb)
    small, big = (ma, mb) if da <= db else (mb, ma)
    if not len(small.cloud_sample) or not len(big.cloud_sample):
        return False
    tol = coplanar_sigma * noise
    if float(np.linalg.norm(ma.xyz - mb.xyz)) > .5 * max(da, db) + tol:
        return False
    return fast_median_1d(big.surface_tree().query(small.cloud_sample)[0]) <= tol


def _batch_chamfer(nodes, left_idx, right_idx, builder):
    """Cached bidirectional median Chamfer distance between pairs of tracklet fused clouds."""
    n = len(left_idx)
    out = np.zeros(n, dtype=float)
    if not n:
        return out
    spec = builder.spec
    ch_cap = chamfer_points_of(spec)
    cloud_lim = spec.cloud_sample_points
    cache = builder.shape_distances
    todo = []
    for k, (u, v) in enumerate(zip(left_idx, right_idx)):
        na, nb = nodes[u], nodes[v]
        pa = na.chamfer_points(ch_cap, cloud_limit=cloud_lim)
        pb = nb.chamfer_points(ch_cap, cloud_limit=cloud_lim)
        key = (na._cloud_signature, nb._cloud_signature)
        val = cache.get(key)
        if val is not None:
            out[k] = val
        else:
            todo.append((k, key, pa, pb))
    for k, key, pa, pb in todo:
        if not len(pa) or not len(pb):
            val = 0.
        else:
            dmat = cdist(pa, pb)
            val = 0.5 * (fast_median_1d(dmat.min(axis=1)) + fast_median_1d(dmat.min(axis=0)))
        out[k] = val
        cache[key] = val
        if len(cache) > EDGE_BATCH_CAP:
            cache.popitem(last=False)
    return out


# === Factor 3 Helpers: Occupancy, Visibility, Concealment & Boundary Potentials ===

def touches_border(measured, frame):
    """True when all observed views touch the sensor edge and no unobserved camera sees the full body."""
    obs = frame.obs
    if not measured.views:
        return False
    for name, (x0, y0, x1, y1) in measured.views.items():
        cam = obs.cameras.get(name)
        if cam is None:
            continue
        h, w = cam.depth_m.shape
        if not (x0 <= 1 or y0 <= 1 or x1 >= w - 1 or y1 >= h - 1):
            return False
    if len(obs.cameras) > len(measured.views):
        stencil = np.array([[0., 0., 0.], [-1., -1., -1.], [1., 1., 1.], [-1., 1., -1.], [1., -1., 1.]])
        pts = measured.xyz + .5 * measured.size * stencil
        for name, cam in obs.cameras.items():
            if name in measured.views:
                continue
            local = (pts - cam.camera_to_world[:3, 3]) @ cam.camera_to_world[:3, :3]
            if not (local[:, 2] > 0.).all():
                continue
            uvw = local @ cam.intrinsics.T
            proj = uvw[:, :-1] / uvw[:, -1:]
            h, w = cam.depth_m.shape
            if ((1. < proj[:, 0]) & (proj[:, 0] < w - 1.) & (1. < proj[:, 1]) & (proj[:, 1] < h - 1.)).all():
                return False
    return True


def endpoint_intrinsic_diam(node, end, *, window=8):
    """Canonical robust rigid-body diameter estimator (resists partial-occlusion shrinkage)."""
    win = max(2, int(window))
    all_samples = node.samples
    n = len(all_samples)
    ckey = (bool(end), win)
    sig = (n, id(all_samples[-1][1]), id(all_samples[0][1])) if n else (0, 0, 0)
    cached = getattr(node, '_diam_cache', None)
    if cached is not None:
        hit = cached.get(ckey)
        if hit is not None and hit[0] == sig:
            return hit[1]
    samples = all_samples[-win:] if end else all_samples[:win]
    diams = np.array([diameter(m) for _, m in samples], dtype=float)
    val = fast_median_1d(diams) if len(diams) < 3 else float(fast_quantile_1d(diams, UPPER_QUARTILE))
    if cached is not None:
        cached[ckey] = (sig, val)
    return val


def _probe_overlaps(frames, frame_indices, xyz, diams, sizes, noise, spec):
    """Single vectorized broad-phase + surface-cloud occupancy check for intermediate gap probes."""
    n = len(frame_indices)
    out = np.zeros(n, dtype=bool)
    if not n:
        return out
    by_frame = defaultdict(list)
    for row_i, fi in enumerate(frame_indices):
        by_frame[int(fi)].append(row_i)
    two_noise = spec.coplanar_sigma * noise
    single_scale = sqrt(spec.max_apparent_scale_ratio)
    for fi, rows in by_frame.items():
        frame = frames[fi]
        geom = frame.candidate_geometry()
        if not len(geom):
            continue
        r_idx = np.asarray(rows, dtype=np.intp)
        q_xyz = xyz[r_idx]
        q_d = diams[r_idx]
        q_h = sizes[r_idx, 2]
        dx = q_xyz[:, None, 0] - geom[None, :, 0]
        dy = q_xyz[:, None, 1] - geom[None, :, 1]
        dz = np.abs(q_xyz[:, None, 2] - geom[None, :, 2])
        reach = .5 * np.maximum(q_d[:, None], geom[None, :, 3]) + two_noise
        vert = .5 * (q_h[:, None] + geom[None, :, 4]) + two_noise
        hit = (dx * dx + dy * dy <= reach * reach) & (dz <= vert)
        if not hit.any():
            continue
        small_hit = hit & (geom[None, :, 3] <= single_scale * q_d[:, None])
        confirmed = small_hit.any(axis=1)
        out[r_idx[confirmed]] = True
        for local_i in np.flatnonzero(~confirmed & hit.any(axis=1)):
            ri = r_idx[local_i]
            rad = .5 * q_d[local_i] + two_noise
            rad_sq = rad * rad
            for ci in np.flatnonzero(hit[local_i]):
                pts = frame.candidates[ci].cloud_sample
                if len(pts) and np.any(np.sum((pts - q_xyz[local_i]) ** 2, axis=1) <= rad_sq):
                    out[ri] = True
                    break
    return out


def _tcp_concealed_mask(frames, frame_indices, xyz, sizes, scales, spec):
    """Scale-invariant gripper-enclosure check calibrated from observed finger span & sensor noise."""
    out = np.zeros(len(frame_indices), dtype=bool)
    pad = spec.coplanar_sigma * scales.noise
    closed_pad = spec.closed_jaw_pad_ratio * scales.max_finger_span
    for idx, fi in enumerate(frame_indices):
        obs = frames[int(fi)].obs
        if obs.tcp is not None and obs.fingers_m is not None:
            live = float(np.sum(np.abs(obs.fingers_m)))
            jaw = max(live, closed_pad) + pad
            if np.all(np.abs(obs.tcp[:3] - xyz[idx]) <= 0.5 * sizes[idx] + jaw):
                out[idx] = True
    return out


def _batch_concealed(frames, frame_indices, xyz, sizes, diams, scales, spec):
    """Batched overlap + gripper-enclosure + depth-occlusion check across frames."""
    count = len(frame_indices)
    if not count:
        return np.zeros(0, dtype=bool)
    out = _probe_overlaps(frames, frame_indices, xyz, diams, sizes, scales.noise, spec)
    todo = np.flatnonzero(~out)
    if len(todo):
        tcp_hit = _tcp_concealed_mask(frames, frame_indices[todo], xyz[todo], sizes[todo], scales, spec)
        out[todo[tcp_hit]] = True
        todo = todo[~tcp_hit]
    if len(todo):
        order = np.argsort(frame_indices[todo], kind='stable')
        sr = todo[order]
        s_pf = frame_indices[sr]
        cuts = np.flatnonzero(np.r_[True, s_pf[1:] != s_pf[:-1], True])
        blocks = [(frames[int(s_pf[cuts[i]])].obs, int(cuts[i + 1] - cuts[i])) for i in range(len(cuts) - 1)]
        ext = np.linalg.norm(sizes[sr], axis=1)
        fracs = {}
        codes, _, _ = assess_visibility_frames(
            blocks, xyz[sr], sizes[sr], ext, fractions=fracs,
            surface_sigma=spec.surface_depth_sigma, jitter_ratio=spec.centroid_jitter_ratio,
        )
        out[sr] = (codes == OCCLUDED) | (fracs['occ_frac'] > 0.)
    return out


def _batch_vacated_origin(frames, frame_indices, xyz, diams, noise, spec):
    """Vectorized origin-vacation check: no candidate covers footprint and rays see empty space."""
    n = len(frame_indices)
    if not n:
        return np.zeros(0, dtype=bool)
    free = np.ones(n, dtype=bool)
    by_frame = defaultdict(list)
    for idx, fi in enumerate(frame_indices):
        by_frame[int(fi)].append(idx)
    for fi, rows in by_frame.items():
        geom = frames[fi].candidate_geometry()
        if not len(geom):
            continue
        r_idx = np.asarray(rows, dtype=np.intp)
        q_xyz = xyz[r_idx]
        q_d = diams[r_idx]
        reach = 0.5 * np.minimum(geom[None, :, 3], q_d[:, None]) + noise
        dist_sq = np.sum((q_xyz[:, None, :] - geom[None, :, :3]) ** 2, axis=2)
        free[r_idx] = ~np.any(dist_sq <= reach * reach, axis=1)
    todo = np.flatnonzero(free)
    out = np.zeros(n, dtype=bool)
    if len(todo):
        order = np.argsort(frame_indices[todo], kind='stable')
        sr = todo[order]
        s_pf = frame_indices[sr]
        cuts = np.flatnonzero(np.r_[True, s_pf[1:] != s_pf[:-1], True])
        blocks = [(frames[int(s_pf[cuts[i]])].obs, int(cuts[i + 1] - cuts[i])) for i in range(len(cuts) - 1)]
        sz = np.repeat(np.maximum(diams[sr] * INV_SQRT3, noise)[:, None], 3, axis=1)
        ext = np.maximum(diams[sr], noise)
        codes, _, empty_r = assess_visibility_frames(
            blocks, xyz[sr], sz, ext, for_gap=True,
            surface_sigma=spec.surface_depth_sigma, jitter_ratio=spec.centroid_jitter_ratio,
        )
        out[sr] = (codes == CLEAR) & empty_r
    return out


class _Endpoints:
    """Packed vectorized endpoint beliefs for all tracklets in a graph solve."""
    def __init__(self, nodes, end, builder):
        n = len(nodes)
        spec = builder.spec
        scales = builder.scales
        self.n = n
        self.end = end
        self.pos = np.empty((n, 3), dtype=float)
        self.size = np.empty((n, 3), dtype=float)
        self.diam = np.empty(n, dtype=float)
        self.diam_int = np.empty(n, dtype=float)
        self.vel = np.zeros((n, 3), dtype=float)
        self.p_vel = np.full(n, np.inf, dtype=float)
        self.lab = np.empty((n, 3), dtype=float)
        self.hist = np.empty((n, HUE_SECTORS + 1), dtype=float)
        self.yaw = np.zeros(n, dtype=float)
        self.has_yaw = np.zeros(n, dtype=bool)
        self.frame = np.empty(n, dtype=np.intp)
        self.time = np.empty(n, dtype=float)
        self.length = np.empty(n, dtype=np.intp)
        self.duration_s = np.empty(n, dtype=float)
        self.kind = np.empty(n, dtype=object)
        self.border = np.zeros(n, dtype=bool)
        self.meas = [None] * n

        noise = scales.noise
        cadence = max(scales.cadence, MIN_MOTION_SCALE)
        sigma_logd = scales.sigma_logd
        coplanar = spec.coplanar_sigma
        diam_win = window_frames(2.0 * spec.concealment_window_s, cadence, minimum=4)
        vel_win = window_frames(spec.concealment_window_s, cadence, minimum=3)
        min_ext_ratio = exp(-sigma_logd)
        single_scale = sqrt(spec.max_apparent_scale_ratio)

        for i, node in enumerate(nodes):
            ref, m = node.samples[-1 if end else 0]
            self.meas[i] = m
            self.pos[i] = m.xyz
            self.size[i] = m.size
            d = diameter(m)
            d_int = endpoint_intrinsic_diam(node, end, window=diam_win)
            self.diam[i] = d
            self.diam_int[i] = d_int
            self.lab[i] = m.lab if m.lab is not None else rgb_to_lab_unit(m.rgb)
            self.hist[i] = m.hsv_hist
            if m.yaw_rad is not None and m.pose_verified:
                self.yaw[i] = m.yaw_rad
                self.has_yaw[i] = True
            fi = builder.frame_pos(ref)
            self.frame[i] = fi
            self.time[i] = builder.frames[fi].continuous_time_s
            self.length[i] = len(node.samples)
            f0 = builder.frame_pos(node.samples[0][0])
            f1 = builder.frame_pos(node.samples[-1][0])
            self.duration_s[i] = max(0.0, builder.frames[f1].continuous_time_s - builder.frames[f0].continuous_time_s) + cadence
            self.kind[i] = node.kind
            self.border[i] = touches_border(m, builder.frames[fi])

            untruncated = (d * single_scale >= d_int
                           and abs(log(max(d, MIN_MOTION_SCALE) / max(d_int, MIN_MOTION_SCALE))) <= sigma_logd)
            if untruncated:
                vel, span = node.velocity_and_span(
                    end, time_at=builder.time_at, fit_frames=vel_win, min_extent_ratio=min_ext_ratio,
                )
                if span > MIN_MOTION_SCALE:
                    self.vel[i] = vel
                    self.p_vel[i] = (coplanar * noise / span) ** 2
                elif m.flow_velocity_m_s is not None:
                    self.vel[i] = m.flow_velocity_m_s
                    fres = float(m.flow_residual_m_s or 0.)
                    self.p_vel[i] = (coplanar * noise / cadence) ** 2 + fres * fres

        self.dep_concealed_frame = np.full(n, len(builder.frames) + 1, dtype=np.intp)
        self.arr_concealed = np.zeros(n, dtype=bool)
        if spec.motion_persistence > 0. and n:
            if end:
                self._populate_dep_concealed(builder)
            else:
                self._populate_arr_concealed(builder)

    def _populate_dep_concealed(self, builder):
        last_f = len(builder.frames) - 1
        dep_win = window_frames(builder.spec.concealment_window_s, builder.scales.cadence, minimum=2)
        unresolved = np.flatnonzero(self.frame < last_f)
        for offset in range(1, dep_win + 1):
            if not len(unresolved):
                break
            target_f = self.frame[unresolved] + offset
            in_range = target_f <= last_f
            unresolved = unresolved[in_range]
            if not len(unresolved):
                break
            target_f = target_f[in_range]
            hit = _batch_concealed(builder.frames, target_f, self.pos[unresolved],
                                   self.size[unresolved], self.diam[unresolved], builder.scales, builder.spec)
            if hit.any():
                self.dep_concealed_frame[unresolved[hit]] = target_f[hit]
                unresolved = unresolved[~hit]

    def _populate_arr_concealed(self, builder):
        valid = np.flatnonzero(self.frame > 0)
        if len(valid):
            self.arr_concealed[valid] = _batch_concealed(
                builder.frames, self.frame[valid] - 1,
                self.pos[valid], self.size[valid], self.diam[valid], builder.scales, builder.spec,
            )


def _physical_reach_cone(d_max, dt, noise, speed, surface_sigma):
    return np.maximum(surface_sigma * d_max + surface_sigma * noise,
                      d_max + surface_sigma * noise + surface_sigma * speed * dt)


# === Unified 3-Factor Transition Energy: E(u->v) = E_id + E_dyn + E_vis ===

def score_transitions(nodes, ends, starts, u_idx, v_idx, builder, *,
                      bounds=None, include_transport=True, edge_cap=None):
    """Unified vectorized 3-factor NLLR: Intrinsic Identity + Dynamics Mixture + Ray Existence."""
    n = len(u_idx)
    costs = np.full(n, INF, dtype=float)
    if not n:
        return costs
    spec, scales = builder.spec, builder.scales
    noise, speed = scales.noise, scales.speed
    coplanar = spec.coplanar_sigma
    surf_sig = spec.surface_depth_sigma
    max_log_scale = log(spec.max_apparent_scale_ratio)

    fa, fb = ends.frame[u_idx], starts.frame[v_idx]
    dt = starts.time[v_idx] - ends.time[u_idx]
    ok = (fa < fb) & (dt > 0.) & (ends.kind[u_idx] == starts.kind[v_idx])
    if not ok.any():
        return costs
    active = np.flatnonzero(ok)
    ua, vb = u_idx[active], v_idx[active]
    fa_a, fb_a, dt_a = fa[active], fb[active], dt[active]
    default_cap = 2.0 * spec.birth_cost + spec.decision_margin
    cap_a = edge_cap[active] if edge_cap is not None else np.full(len(active), default_cap, dtype=float)

    # Factor 1: Intrinsic Rigid-Body Identity (photometry + scale + symmetry yaw)
    pos_a, pos_b = ends.pos[ua], starts.pos[vb]
    dist = np.linalg.norm(pos_b - pos_a, axis=1)
    da_int, db_int = ends.diam_int[ua], starts.diam_int[vb]
    d_min = np.minimum(da_int, db_int)
    d_max = np.maximum(da_int, db_int)
    nll_id, abs_log_r, logd_z, nll_shape = identity_nllr(
        da_int, db_int, ends.lab[ua], starts.lab[vb], ends.hist[ua], starts.hist[vb],
        scales, spec, yaw_a=ends.yaw[ua], yaw_b=starts.yaw[vb],
        has_yaw=ends.has_yaw[ua] & starts.has_yaw[vb],
    )
    big_shape = abs_log_r > max_log_scale
    check_cont = (logd_z > coplanar) & (dist <= 0.5 * d_max + coplanar * noise)
    if check_cont.any():
        for local_k in np.flatnonzero(check_cont):
            if surface_contained(ends.meas[ua[local_k]], starts.meas[vb[local_k]], noise, coplanar):
                relaxed = 0.5 * spec.geometry_weight * (1.0 - d_min[local_k] / max(d_max[local_k], MIN_MOTION_SCALE))
                nll_id[local_k] += relaxed - nll_shape[local_k]
                big_shape[local_k] = False

    # Factor 2 (Modes 0 & 1): Bounded-Workspace CT-OU + Chapman-Kolmogorov 2-Mode IMM
    nll_kin, _, _ = imm_kinematic_nllr(
        pos_a, pos_b, ends.vel[ua], starts.vel[vb], ends.p_vel[ua], starts.p_vel[vb],
        dt_a, d_min, noise, speed, spec.motion_persistence,
        jitter_ratio=spec.centroid_jitter_ratio,
        kinematic_weight=spec.kinematic_weight,
        velocity_continuity_weight=spec.velocity_continuity_weight,
        stationary_speed_ratio=spec.stationary_speed_ratio,
        heavy_tail_dof=spec.heavy_tail_dof,
        workspace_span=scales.workspace_span,
    )

    # Exact lossless lower-bound pruning before ray probing and Chamfer
    phase_idx = sorted(builder.phase_transitions)
    crosses_phase = np.zeros(len(active), dtype=bool)
    if spec.phase_continuity and phase_idx:
        for pi_f in phase_idx:
            crosses_phase |= (fa_a < pi_f) & (pi_f <= fb_a)

    unobs_all = builder.blackout_time[fb_a] - builder.blackout_time[fa_a]
    dt_obs_all = np.maximum(0.0, dt_a - unobs_all)
    tau_vis_all = np.maximum(np.maximum(d_min, noise) / max(speed, MIN_MOTION_SCALE),
                             max(scales.cadence, MIN_MOTION_SCALE))
    flow_odds = spec.optical_flow_log_odds
    flow_lb_all = np.where(fb_a == fa_a + 1, -flow_odds, 0.0)
    span_all = fb_a - fa_a - 1

    reach_cone = _physical_reach_cone(d_max, dt_a, noise, speed, surf_sig)
    lb_ord = nll_id + nll_kin + flow_lb_all

    # Factor 2 (Mode 2): Certified Unobserved Relocation (zero arbitrary frame-count cap!)
    reloc_prior = spec.relocation_prior_ratio * spec.birth_cost
    can_tr = (include_transport and spec.motion_persistence > 0.0
              and (span_all > 0) & ~crosses_phase
              & (ends.dep_concealed_frame[ua] < fb_a) & starts.arr_concealed[vb])
    if isinstance(can_tr, bool):
        can_tr = np.zeros(len(active), dtype=bool)
    tr_scale = np.maximum(np.maximum(scales.workspace_span, d_max + speed * dt_a), noise)
    lb_tr = nll_id + reloc_prior + dist / tr_scale

    ord_ok = (dist <= reach_cone) & (lb_ord < cap_a)
    ph_ok = crosses_phase & (nll_id < cap_a)
    tr_ok = can_tr & (dist <= reach_cone) & (lb_tr < cap_a)
    feasible = (~big_shape) & (ord_ok | ph_ok | tr_ok)
    if not feasible.any():
        return costs

    # Factor 3: Ray-Consistent Existence & Lomax Survival
    f_idx = np.flatnonzero(feasible)
    f_occ = np.zeros(len(f_idx), dtype=float)
    f_emp = np.zeros(len(f_idx), dtype=float)
    span_frames = span_all[f_idx]
    need_probes = np.flatnonzero((span_frames > 0) & ord_ok[f_idx])
    ray_limit = spec.ray_probes_per_gap
    if len(need_probes):
        p_edges, p_frames, p_xyz, p_diam, p_size = [], [], [], [], []
        for lk in need_probes:
            gk = f_idx[lk]
            f0, f1 = int(fa_a[gk]), int(fb_a[gk])
            idxs = list(probe_indices(f0 + 1, f1, ray_limit))
            t0, t1 = float(ends.time[ua[gk]]), float(starts.time[vb[gk]])
            dt_span = max(t1 - t0, MIN_MOTION_SCALE)
            pa, pb = pos_a[gk], pos_b[gk]
            sz = np.minimum(ends.size[ua[gk]], starts.size[vb[gk]])
            dm = float(d_min[gk])
            for fi in idxs:
                alpha = (builder.frames[fi].continuous_time_s - t0) / dt_span
                p_edges.append(lk)
                p_frames.append(fi)
                p_xyz.append(pa + alpha * (pb - pa))
                p_diam.append(dm)
                p_size.append(sz)
        if p_edges:
            pe = np.asarray(p_edges, dtype=np.intp)
            pf = np.asarray(p_frames, dtype=np.intp)
            pxyz = np.asarray(p_xyz, dtype=float)
            pd = np.asarray(p_diam, dtype=float)
            psz = np.asarray(p_size, dtype=float)
            pext = np.linalg.norm(psz, axis=1)

            ovl = _probe_overlaps(builder.frames, pf, pxyz, pd, psz, noise, spec)
            prot_w = ovl.astype(float)
            emp_w = np.zeros(len(pe), dtype=float)
            ray_rows = np.flatnonzero(~ovl)
            if len(ray_rows):
                order = np.argsort(pf[ray_rows], kind='stable')
                sr = ray_rows[order]
                s_pf = pf[sr]
                cuts = np.flatnonzero(np.r_[True, s_pf[1:] != s_pf[:-1], True])
                blocks = [(builder.frames[int(s_pf[cuts[i]])].obs, int(cuts[i + 1] - cuts[i])) for i in range(len(cuts) - 1)]
                fracs = {}
                codes, surf, empty_r = assess_visibility_frames(
                    blocks, pxyz[sr], psz[sr], pext[sr],
                    for_gap=spec.min_visible_fraction, fractions=fracs,
                    surface_sigma=surf_sig, jitter_ratio=spec.centroid_jitter_ratio,
                )
                occ_c = np.where(codes == OCCLUDED, 1.0, fracs['occ_frac'])
                surf_c = np.where(surf & ~empty_r, np.maximum(occ_c, fracs['hit_frac'] + fracs['occ_frac']), occ_c)
                prot_w[sr] = np.clip(surf_c, 0.0, 1.0)
                emp_w[sr] = empty_r.astype(float)

            safe_c = np.maximum(np.bincount(pe, minlength=len(f_idx)).astype(float), 1.0)
            f_occ = np.bincount(pe, weights=prot_w, minlength=len(f_idx)) / safe_c
            f_emp = np.bincount(pe, weights=emp_w, minlength=len(f_idx)) / safe_c

    dt_exp = (1.0 - f_occ) * dt_obs_all[f_idx]
    nll_surv = spec.occlusion_survival_weight * np.log1p(dt_exp / tau_vis_all[f_idx])
    in_place = dist[f_idx] <= 0.5 * d_min[f_idx] + coplanar * noise
    all_empty_stat = in_place & (span_frames >= 2) & (f_emp + 1e-6 >= 1.0)
    free_pen = spec.free_space_penalty_ratio * spec.birth_cost
    nll_vis = np.where(all_empty_stat, 2.0 * free_pen, np.where(in_place, free_pen * f_emp, 0.0))

    flow_adj = np.zeros(len(f_idx), dtype=float)
    if flow_odds > 0.:
        for lk in np.flatnonzero(fb_a[f_idx] == fa_a[f_idx] + 1):
            gk = f_idx[lk]
            mb = starts.meas[vb[gk]]
            if mb.flow_prev_index is not None:
                fr_a = builder.frames[int(fa_a[gk])]
                idx_a = fr_a.nodes.index(int(ua[gk])) if int(ua[gk]) in fr_a.nodes else -1
                if idx_a >= 0:
                    flow_adj[lk] = -flow_odds if mb.flow_prev_index == idx_a else flow_odds

    pre_ord = np.where(ord_ok[f_idx], nll_id[f_idx] + nll_kin[f_idx] + nll_surv + nll_vis + flow_adj, INF)
    cap_f = cap_a[f_idx]

    # Certify Mode 2 unobserved relocation length scale L_reloc (unified for phase reset & concealed transport)
    reloc_scale = np.full(len(f_idx), np.inf, dtype=float)
    tr_cands = np.flatnonzero(tr_ok[f_idx] & ((pre_ord >= spec.birth_cost) | ~ord_ok[f_idx]))
    if len(tr_cands):
        tc_g = f_idx[tr_cands]
        tc_f0, tc_f1 = fa_a[tc_g], fb_a[tc_g]
        tc_xyz, tc_d = pos_a[tc_g], d_min[tc_g]
        vac = in_place[tr_cands] & (f_emp[tr_cands] > 0.)
        rem = np.flatnonzero(~vac)
        if len(rem):
            vac[rem] = _batch_vacated_origin(builder.frames, tc_f1[rem], tc_xyz[rem], tc_d[rem], noise, spec)
        rem = np.flatnonzero(~vac)
        if len(rem):
            mid_f = (tc_f0[rem] + tc_f1[rem]) // 2
            ok_m = mid_f > tc_f0[rem]
            if ok_m.any():
                vac[rem[ok_m]] = _batch_vacated_origin(builder.frames, mid_f[ok_m], tc_xyz[rem[ok_m]], tc_d[rem[ok_m]], noise, spec)
        reloc_scale[tr_cands[vac]] = tr_scale[tc_g[vac]]

    ph_local = np.flatnonzero(ph_ok[f_idx] & (pre_ord >= reloc_prior))
    sup = builder.frames[0].support if builder.frames else None
    ph_win = window_frames(spec.concealment_window_s, scales.cadence, minimum=2)
    for lk in ph_local:
        gk = f_idx[lk]
        f0, f1 = int(fa_a[gk]), int(fb_a[gk])
        p_hit = [p for p in phase_idx if f0 < p <= f1 and (p - f0 <= ph_win or ends.dep_concealed_frame[ua[gk]] < p) and f1 - p < ph_win]
        if not p_hit:
            continue
        if sup is not None and abs(float((pos_b[gk] - pos_a[gk]) @ sup['normal'])) > surf_sig * (float(d_max[gk]) + noise):
            continue
        span_ws = min(max(builder.phase_transitions[p] for p in p_hit), scales.workspace_span)
        reloc_scale[lk] = min(reloc_scale[lk], max(0.5 * span_ws, float(d_max[gk]), noise))

    reloc_ok = np.isfinite(reloc_scale)
    need_ch = (pre_ord < cap_f) | reloc_ok
    if not need_ch.any():
        return costs

    # Lazy Factor 1 shape refinement: bidirectional Chamfer on surviving pairs only
    ch_local = np.flatnonzero(need_ch)
    ch_global = f_idx[ch_local]
    nll_ch = np.zeros(len(f_idx), dtype=float)
    if spec.geometry_weight > 0.:
        chamfer = _batch_chamfer(nodes, ua[ch_global], vb[ch_global], builder)
        ch_scale = np.maximum(0.5 * d_min[ch_global] + coplanar * noise, MIN_MOTION_SCALE)
        nll_ch[ch_local] = spec.geometry_weight * student_t_nll((chamfer / ch_scale) ** 2, dim=1, nu=spec.heavy_tail_dof)

    total_f = np.where(pre_ord < cap_f, pre_ord + nll_ch, INF)
    reloc_cost = np.where(
        reloc_ok,
        nll_id[f_idx] + nll_ch + reloc_prior + dist[f_idx] / np.where(reloc_ok, reloc_scale, 1.0),
        INF,
    )
    costs[active[f_idx]] = np.minimum(total_f, reloc_cost)
    return costs


def _boundary_potentials(nodes, ends, starts, owners, builder):
    """Zhang-Li-Nevatia physical boundary potentials & frame-rate-invariant clutter-skip rewards."""
    n = len(nodes)
    spec = builder.spec
    scales = builder.scales
    last_f = len(builder.frames) - 1
    phase_starts = {0} if spec.phase_continuity else ({0} | set(builder.phase_transitions.keys()))
    phase_ends = {last_f} if spec.phase_continuity else ({last_f} | {p - 1 for p in builder.phase_transitions.keys() if p > 0})
    c_birth = spec.birth_cost
    death = np.zeros(n, dtype=float)
    birth = np.zeros(n, dtype=float)
    skip_reward = np.full(n, INF, dtype=float)
    closed = spec.population_mode == 'closed'

    occ_at_end = np.zeros(n, dtype=bool)
    if closed and n and builder.frames:
        check_end = np.flatnonzero(~np.isin(ends.frame, list(phase_ends)) & ~ends.border)
        if len(check_end):
            p_ends_sorted = sorted(phase_ends)
            target_f = np.array([next((pe for pe in p_ends_sorted if pe >= int(ends.frame[i])), last_f) for i in check_end], dtype=np.intp)
            order = np.argsort(target_f, kind='stable')
            sr = check_end[order]
            sf = target_f[order]
            cuts = np.flatnonzero(np.r_[True, sf[1:] != sf[:-1], True])
            blocks = [(builder.frames[int(sf[cuts[k]])].obs, int(cuts[k + 1] - cuts[k])) for k in range(len(cuts) - 1)]
            ext = np.linalg.norm(ends.size[sr], axis=1)
            has_cand = _probe_overlaps(builder.frames, sf, ends.pos[sr], ends.diam[sr], ends.size[sr], scales.noise, spec)
            codes, _, _ = assess_visibility_frames(
                blocks, ends.pos[sr], ends.size[sr], ext,
                surface_sigma=spec.surface_depth_sigma, jitter_ratio=spec.centroid_jitter_ratio,
            )
            occ_at_end[sr] = (~has_cand) & (codes == OCCLUDED)

    cadence = max(scales.cadence, MIN_MOTION_SCALE)
    clutter_denom = log(1.0 + spec.clutter_max_duration_s / cadence) if spec.clutter_max_duration_s > 0.0 else 0.0

    for i in range(n):
        in_start = int(starts.frame[i]) in phase_starts or bool(starts.border[i])
        in_end = int(ends.frame[i]) in phase_ends or bool(ends.border[i])
        if closed:
            if not in_end:
                death[i] = 0.5 * c_birth if occ_at_end[i] else c_birth
            if not in_start and i not in owners:
                birth[i] = c_birth
            if i not in owners and not in_start and not in_end and clutter_denom > MIN_MOTION_SCALE:
                boundary_sum = death[i] + birth[i]
                skip_reward[i] = boundary_sum * log(1.0 + float(ends.duration_s[i]) / cadence) / clutter_denom
        else:
            if not in_end:
                death[i] = 0.5 * c_birth
            if not in_start:
                birth[i] = 0.5 * c_birth
    return death, birth, skip_reward


def _candidate_pairs(ends, starts, owners, builder):
    """100% lossless exact vectorized reach-cone & phase-transition candidate pair generator."""
    n = ends.n
    spec, scales = builder.spec, builder.scales
    noise, speed = scales.noise, scales.speed
    surf_sig = spec.surface_depth_sigma
    phase_idx = sorted(builder.phase_transitions) if (spec.phase_continuity and builder.phase_transitions) else ()
    owner_arr = np.array([owners.get(i, '') for i in range(n)], dtype=object)
    has_owner = np.array([i in owners for i in range(n)], dtype=bool)

    u_chunks, v_chunks = [], []
    for r0 in range(0, n, PAIR_ROW_CHUNK):
        r1 = min(n, r0 + PAIR_ROW_CHUNK)
        f_u = ends.frame[r0:r1, None]
        f_v = starts.frame[None, :]
        dt = starts.time[None, :] - ends.time[r0:r1, None]
        valid = (f_u < f_v) & (dt > 0.) & (ends.kind[r0:r1, None] == starts.kind[None, :])
        if not valid.any():
            continue
        if len(owners) >= 2:
            both_owned = has_owner[r0:r1, None] & has_owner[None, :]
            valid &= (~both_owned) | (owner_arr[r0:r1, None] == owner_arr[None, :])
            if not valid.any():
                continue

        d_max = np.maximum(ends.diam_int[r0:r1, None], starts.diam_int[None, :])
        reach = _physical_reach_cone(d_max, np.maximum(dt, 0.0), noise, speed, surf_sig)
        diff = starts.pos[None, :, :] - ends.pos[r0:r1, :, None].swapaxes(1, 2)
        dist_sq = np.sum(diff * diff, axis=-1)
        admissible = dist_sq <= reach * reach
        if phase_idx:
            for pi_f in phase_idx:
                admissible |= (f_u < pi_f) & (pi_f <= f_v)
        keep = valid & admissible
        if keep.any():
            lu, lv = np.nonzero(keep)
            u_chunks.append(lu + r0)
            v_chunks.append(lv)

    if not u_chunks:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    return np.concatenate(u_chunks).astype(np.intp), np.concatenate(v_chunks).astype(np.intp)


def build_flow_matrix(nodes, builder, owners, *, forced=(), forbidden=()):
    """Build the unified Zhang-Li-Nevatia boundary-potential min-cost circulation matrix."""
    n = len(nodes)
    matrix = np.full((n, n), INF, dtype=float)
    if n < 2:
        return matrix
    spec = builder.spec
    ends = _Endpoints(nodes, True, builder)
    starts = _Endpoints(nodes, False, builder)
    death, birth, skip_reward = _boundary_potentials(nodes, ends, starts, owners, builder)
    margin_pad = spec.decision_margin

    u_arr, v_arr = _candidate_pairs(ends, starts, owners, builder)
    if len(u_arr):
        bounds = OcclusionBounds(builder.frames, jitter_ratio=spec.centroid_jitter_ratio)
        for s0 in range(0, len(u_arr), EDGE_BATCH_CAP):
            s1 = min(len(u_arr), s0 + EDGE_BATCH_CAP)
            ua, vb = u_arr[s0:s1], v_arr[s0:s1]
            caps = death[ua] + birth[vb] + margin_pad
            nllr = score_transitions(nodes, ends, starts, ua, vb, builder, bounds=bounds, edge_cap=caps)
            matrix[ua, vb] = np.where(nllr < 0.5 * INF, nllr - death[ua] - birth[vb], INF)

    for i in range(n):
        if skip_reward[i] < 0.5 * INF:
            w_skip = float(skip_reward[i] - death[i] - birth[i])
            if w_skip < 0.0:
                matrix[i, i] = w_skip

    junc_frames = window_frames(spec.junction_max_duration_s, builder.scales.cadence, minimum=2)
    for j in isolate_contested_junctions(matrix, ends.length, owners, max_len=junc_frames):
        matrix[j, :] = INF
        matrix[:, j] = INF

    for u, v in forced:
        if ends.frame[u] >= starts.frame[v]:
            raise NeedObservation('Forced link violates chronological order')
        matrix[u, :] = INF
        matrix[:, v] = INF
        matrix[u, v] = -INF
    for u, v in forbidden:
        matrix[u, v] = INF
    return matrix
