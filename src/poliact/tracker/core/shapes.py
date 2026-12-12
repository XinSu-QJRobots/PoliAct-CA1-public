"""Shape-agnostic rigid-body geometry: CSG Union-SDF, rigid registration & multi-view fusion."""
from collections import defaultdict
from dataclasses import replace
from itertools import zip_longest
from math import cos, fsum, pi, sin, sqrt
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from ...perception.geometry import project
from .scene import (HUE_SECTOR_STEP, MEDIAN_SORT_CAP, UPPER_QUARTILE, depth_tolerance,
                    fast_median_1d, fast_quantile_1d, is_thick_body, rgb_to_lab_unit)
from .spec import (TrackerSpec, chamfer_points_of, contour_points_of, crlb_arc_eigenvalue,
                   symmetry_fold_of, two_sided_tail)
from .types import ReferenceModel, diameter, extent_diameter, sample

MIN_SCALE = 1e-9
INF = 1e6
UNION_FIT_ITERS = 10
MIN_BOUNDARY_POINTS = 3
ICP_ITERS = 18
YAW_STEPS = 19
ISOTROPIC_CONTOUR_PTS = 32
SQRT2 = sqrt(2.0)


def _build_iso_unit_circle():
    angles = np.linspace(0.0, 2.0 * pi, ISOTROPIC_CONTOUR_PTS, endpoint=False)
    return np.ascontiguousarray(np.column_stack((np.cos(angles), np.sin(angles))))


_iso_unit_circle = _build_iso_unit_circle()


def _dist2(a, b) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    return sqrt(dx * dx + dy * dy)


def _dist3(a, b) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return sqrt(dx * dx + dy * dy + dz * dz)


def _median3(v) -> float:
    a, b, c = float(v[0]), float(v[1]), float(v[2])
    return a + b + c - min(a, b, c) - max(a, b, c)


def _quantile_span_1d(arr, tail: float) -> float:
    n = len(arr)
    if n <= 1:
        return 0.0
    lo_r = tail * (n - 1)
    hi_r = (1.0 - tail) * (n - 1)
    lo_i = int(lo_r)
    lo_u = lo_i + 1 if lo_i + 1 < n else n - 1
    hi_i = int(hi_r)
    hi_u = hi_i + 1 if hi_i + 1 < n else n - 1
    w_lo = lo_r - lo_i
    w_hi = hi_r - hi_i
    buf = np.array(arr, dtype=float, copy=True)
    if n <= MEDIAN_SORT_CAP:
        buf.sort()
    else:
        buf.partition(sorted({lo_i, lo_u, hi_i, hi_u}))
    a0, b0 = float(buf[lo_i]), float(buf[lo_u])
    a1, b1 = float(buf[hi_i]), float(buf[hi_u])
    q_lo = a0 + w_lo * (b0 - a0) if w_lo < 0.5 else b0 - (1.0 - w_lo) * (b0 - a0)
    q_hi = a1 + w_hi * (b1 - a1) if w_hi < 0.5 else b1 - (1.0 - w_hi) * (b1 - a1)
    return q_hi - q_lo


def cloud_statistics(cloud, bound_clutter=False, *,
                     coplanar_sigma=TrackerSpec.coplanar_sigma,
                     cloud_limit=TrackerSpec.cloud_sample_points):
    """Robust coplanar-sigma tail quantile center, 3D extents, z-bounds and sample covariance."""
    limit = cloud_limit + cloud_limit
    bounds = None
    if bound_clutter and len(cloud) > limit:
        bounds = np.stack((cloud.min(axis=0), cloud.max(axis=0)))
        cloud = sample(cloud, limit)
    n = len(cloud)
    tail = two_sided_tail(coplanar_sigma)
    lo_r = tail * (n - 1)
    hi_r = (1.0 - tail) * (n - 1)
    lo_i = int(lo_r)
    lo_u = lo_i + 1 if lo_i + 1 < n else n - 1
    hi_i = int(hi_r)
    hi_u = hi_i + 1 if hi_i + 1 < n else n - 1
    w_lo = lo_r - lo_i
    w_hi = hi_r - hi_i
    ordered = cloud.T.copy(order='C')
    if n <= MEDIAN_SORT_CAP:
        ordered.sort(axis=-1)
        bounds = np.stack((ordered[:, 0], ordered[:, -1]))
    else:
        uniq = sorted({lo_i, lo_u, hi_i, hi_u})
        ordered.partition(uniq, axis=-1)
        if bounds is None:
            bounds = np.stack((ordered[:, :uniq[0] + 1].min(axis=1), ordered[:, uniq[-1]:].max(axis=1)))
    a0, b0 = ordered[:, lo_i], ordered[:, lo_u]
    a1, b1 = ordered[:, hi_i], ordered[:, hi_u]
    low = a0 + w_lo * (b0 - a0) if w_lo < 0.5 else b0 - (1.0 - w_lo) * (b0 - a0)
    high = a1 + w_hi * (b1 - a1) if w_hi < 0.5 else b1 - (1.0 - w_hi) * (b1 - a1)
    centered = cloud - cloud.mean(axis=0)
    covariance = (centered.T @ centered) / max(1, (n - 1) * n)
    size = high - low
    return (low + high) * 0.5, size, _median3(size), float(low[2]), float(high[2]), covariance, bounds


def planar_principal_extents(cloud, cov, *, coplanar_sigma=TrackerSpec.coplanar_sigma):
    """Rotation-invariant horizontal quantile extents along 2D principal axes."""
    tail = two_sided_tail(coplanar_sigma)
    _, axes = np.linalg.eigh(cov[:2, :2])
    proj = cloud[:, :2] @ axes
    lo = _quantile_span_1d(proj[:, 0], tail)
    hi = _quantile_span_1d(proj[:, 1], tail)
    return (lo, hi) if lo <= hi else (hi, lo)


def _contour_normals(contour_xy):
    """Outward unit boundary normals for an arbitrary centered 2D closed polygon."""
    c = np.asarray(contour_xy, dtype=float)
    tang = np.roll(c, -1, axis=0) - np.roll(c, 1, axis=0)
    norm = np.column_stack((tang[:, 1], -tang[:, 0]))
    mag = np.hypot(norm[:, 0], norm[:, 1])[:, None]
    rad = np.hypot(c[:, 0], c[:, 1])[:, None]
    fallback = c / np.maximum(rad, MIN_SCALE)
    unit = np.where(mag > MIN_SCALE, norm / np.maximum(mag, MIN_SCALE), fallback)
    if fast_median_1d(c[:, 0] * unit[:, 0] + c[:, 1] * unit[:, 1]) < 0.0:
        unit = -unit
    return unit


def _isotropic_contour(diam):
    """Zero-assumption isotropic 2D contour fallback when no prior silhouette has been recorded."""
    r = float(diam) / (2.0 * SQRT2)
    return r * _iso_unit_circle, _iso_unit_circle


def _template_2d(prior):
    if prior.template_contour is not None and len(prior.template_contour) >= MIN_BOUNDARY_POINTS:
        pts = np.asarray(prior.template_contour, dtype=float)
        if prior.yaw_rad is not None and prior.symmetry_fold != 'inf' and abs(float(prior.yaw_rad)) > MIN_SCALE:
            c_ang, s_ang = cos(float(prior.yaw_rad)), sin(float(prior.yaw_rad))
            pts = pts @ np.array([[c_ang, s_ang], [-s_ang, c_ang]], dtype=float)
        return pts, _contour_normals(pts)
    return _isotropic_contour(prior.diameter)


def _sdf_2d(query_xy, center, tmpl, normals, *, rows=None):
    """Exact signed distance and nearest template boundary point for an arbitrary 2D rigid shape."""
    local = query_xy - center
    dmat_sq = cdist(local, tmpl, 'sqeuclidean')
    r = np.arange(len(query_xy)) if rows is None else rows
    nn = np.argmin(dmat_sq, axis=1)
    nearest = tmpl[nn]
    vec = local - nearest
    dist = np.sqrt(dmat_sq[r, nn])
    n_nn = normals[nn]
    dot = vec[:, 0] * n_nn[:, 0] + vec[:, 1] * n_nn[:, 1]
    sign = np.where(dot >= 0.0, 1.0, -1.0)
    return sign * dist, nearest, n_nn


def sanitize_priors(priors, spec=None):
    """Remove unseeded composite priors spanned by >=2 children or dormant nested fragments."""
    if len(priors) < 2:
        return list(priors)
    max_ratio = (spec.max_apparent_scale_ratio if spec is not None else TrackerSpec.max_apparent_scale_ratio)
    drop = set()
    for i, pi in enumerate(priors):
        if pi.seeded:
            continue
        children = []
        for j, pj in enumerate(priors):
            if j == i or pj.diameter >= pi.diameter or pj.diameter * max_ratio < pi.diameter:
                continue
            if (_dist3(pj.center, pi.center) <= .5 * pi.diameter
                    and abs(float(pj.center[2] - pi.center[2])) <= .5 * pj.diameter):
                children.append(pj)
        if len(children) >= 2:
            for a in range(len(children)):
                for b in range(a + 1, len(children)):
                    sep = _dist3(children[a].center, children[b].center)
                    da, db = children[a].diameter, children[b].diameter
                    if sep >= .5 * min(da, db) and max(da + db, sep + .5 * (da + db)) >= pi.diameter:
                        drop.add(i)
                        break
                if i in drop:
                    break
        if i not in drop and not pi.active:
            for j, pj in enumerate(priors):
                if (j != i and j not in drop and pi.diameter < .5 * pj.diameter
                        and _dist3(pi.center, pj.center) < .5 * pj.diameter):
                    drop.add(i)
                    break
    return [p for idx, p in enumerate(priors) if idx not in drop]


def _select_prior_indices(priors, low, high, dim, min_sep_fn, *, expand_reach=False):
    centers = np.array([p.center[:dim] for p in priors], dtype=float)
    diams = np.array([p.diameter for p in priors], dtype=float)
    extra = (np.array([float(p.reach or 0.) for p in priors], dtype=float)
             if expand_reach else np.zeros(len(priors), dtype=float))
    pad = (.5 * diams + extra)[:, None]
    within = ((low - pad <= centers) & (centers <= high + pad)).all(axis=1)
    cand_order = np.flatnonzero(within)
    dist_fn = _dist2 if dim == 2 else _dist3
    if expand_reach and len(cand_order) > 1:
        mid = .5 * (low + high)
        cand_order = sorted(cand_order, key=lambda idx: dist_fn(centers[idx], mid))
    matches = []
    for i in cand_order:
        if all(dist_fn(centers[i], centers[j]) >= min_sep_fn(diams[i], diams[j]) for j in matches):
            matches.append(int(i))
    return matches


def _prior_shift_limit(prior, diam, jitter_ratio):
    reach = float(prior.reach) if prior.reach is not None else jitter_ratio * float(diam)
    return .5 * float(diam) + max(reach, jitter_ratio * float(diam))


def _solve_union_2d(contour_xy, cloud, priors, step, min_area, spec, *, allow_single=False):
    """Unified CSG Union-of-Shapes SDF solver for K=1 partial occlusion & K>=2 overlapping planar bodies."""
    min_k = 1 if allow_single else 2
    if not priors or len(priors) < min_k or len(cloud) < min_k * min_area or len(contour_xy) < min_k * MIN_BOUNDARY_POINTS:
        return None
    points = cloud[:, :2]
    low, high = points.min(0), points.max(0)
    two_step = spec.coplanar_sigma * step
    matches = _select_prior_indices(priors, low, high, 2, lambda _da, _db: two_step, expand_reach=allow_single)
    if len(matches) < min_k:
        return None
    if allow_single and len(matches) > 1:
        matches = matches[:1]
    span = _dist2(high, low)
    q = np.asarray(contour_xy, dtype=float)
    eps_conv = step / (spec.coplanar_sigma + spec.coplanar_sigma)
    rows_q = np.arange(len(q))
    rows_p = np.arange(len(points))
    crlb_min = crlb_arc_eigenvalue(spec.min_observable_arc_rad)
    jitter = spec.centroid_jitter_ratio

    while len(matches) >= min_k:
        sel_priors = [priors[i] for i in matches]
        initial = np.array([p.center[:2] for p in sel_priors], dtype=float)
        diams = np.array([p.diameter for p in sel_priors], dtype=float)
        if len(matches) >= 2 and span < float(diams.max()):
            return None
        templates = [_template_2d(p) for p in sel_priors]
        radii = np.array([fast_median_1d(np.hypot(t[:, 0], t[:, 1])) for t, _ in templates], dtype=float)
        r_med = fast_median_1d(radii)
        tau = max(two_step, jitter * r_med)
        c = initial.copy()
        k_count = len(matches)

        for _ in range(UNION_FIT_ITERS):
            prev = c.copy()
            sdfs = np.empty((len(q), k_count), dtype=float)
            nearests = []
            for k, (tmpl, norms) in enumerate(templates):
                sk, nk, _ = _sdf_2d(q, c[k], tmpl, norms, rows=rows_q)
                sdfs[:, k] = sk
                nearests.append(nk)
            owner = np.argmin(sdfs, axis=1)
            abs_s = np.abs(sdfs[rows_q, owner])
            weights = np.where(abs_s <= tau, 1., tau / np.maximum(abs_s, MIN_SCALE))
            for k in range(k_count):
                sel = (owner == k) & (abs_s <= tau + tau)
                if np.count_nonzero(sel) < MIN_BOUNDARY_POINTS:
                    continue
                targets = q[sel] - nearests[k][sel]
                wk = weights[sel]
                cand = (wk[:, None] * targets).sum(axis=0) / wk.sum()
                lim = _prior_shift_limit(sel_priors[k], diams[k], jitter)
                shift = cand - initial[k]
                sn = sqrt(float(shift[0]) * float(shift[0]) + float(shift[1]) * float(shift[1]))
                if sn > lim:
                    cand = initial[k] + shift * (lim / sn)
                c[k] = cand
            diff_c = c - prev
            if float(np.max(np.hypot(diff_c[:, 0], diff_c[:, 1]))) < eps_conv:
                break

        sdfs = np.empty((len(q), k_count), dtype=float)
        q_norms = []
        for k, (tmpl, norms) in enumerate(templates):
            sk, _, qn = _sdf_2d(q, c[k], tmpl, norms, rows=rows_q)
            sdfs[:, k] = sk
            q_norms.append(qn)
        owner = np.argmin(sdfs, axis=1)
        min_sdf = sdfs[rows_q, owner]
        tol = two_step + jitter * r_med

        if k_count == 1:
            inliers = np.abs(sdfs[:, 0]) <= tol
            if np.count_nonzero(inliers) < MIN_BOUNDARY_POINTS:
                return None
            n_in = q_norms[0][inliers]
            info_mat = (n_in.T @ n_in) / len(n_in)
            eig_min = float(np.linalg.eigvalsh(info_mat)[0])
            if eig_min < crlb_min:
                return None
            if fast_median_1d(np.abs(sdfs[:, 0])) > tol:
                return None
            reach = sel_priors[0].reach
            if reach is not None and _dist2(c[0], initial[0]) > float(reach) + two_step:
                return None
            p_sdf0, _, _ = _sdf_2d(points, c[0], templates[0][0], templates[0][1], rows=rows_p)
            if float(np.mean(p_sdf0 <= two_step)) < spec.min_visible_fraction:
                return None
            idx = np.arange(len(cloud), dtype=np.intp)
            shape = cloud_statistics(cloud, coplanar_sigma=spec.coplanar_sigma, cloud_limit=spec.cloud_sample_points)
            tmpl = templates[0][0]
            t_span = np.ptp(tmpl, axis=0)
            sz = np.array([max(float(t_span[0]), shape[1][0]), max(float(t_span[1]), shape[1][1]), shape[1][2]], dtype=float)
            shape = (shape[0], sz, _median3(sz), shape[3], shape[4], shape[5], shape[6])
            return [(c[0], sel_priors[0], idx, (cloud, shape), tmpl)]

        p_sdfs = np.empty((len(points), k_count), dtype=float)
        p_computed = [False] * k_count
        bad = []
        for k in range(k_count):
            others = np.delete(sdfs, k, axis=1).min(axis=1)
            u_bnd = np.count_nonzero((owner == k) & (np.abs(sdfs[:, k]) <= tol) & (others >= step))
            if u_bnd < MIN_BOUNDARY_POINTS:
                bad.append(k)
                continue
            p_sdfs[:, k], _, _ = _sdf_2d(points, c[k], templates[k][0], templates[k][1], rows=rows_p)
            p_computed[k] = True
            if np.count_nonzero(p_sdfs[:, k] <= two_step) < min_area:
                bad.append(k)
        if bad:
            ext = [k for k in bad if not ((low - step <= initial[k]) & (initial[k] <= high + step)).all()]
            drop = ext if (ext and len(matches) - len(ext) >= 2) else bad
            if len(matches) - len(drop) >= 2:
                matches = [m for k, m in enumerate(matches) if k not in drop]
                continue
            return None
        if any(_dist2(c[i], c[j]) < two_step for i in range(k_count) for j in range(i + 1, k_count)):
            return None
        if fast_median_1d(np.abs(min_sdf)) > tol:
            return None
        if any(sel_priors[k].reach is not None
               and _dist2(c[k], initial[k]) > float(sel_priors[k].reach) + two_step
               for k in range(k_count)):
            return None
        for k in range(k_count):
            if not p_computed[k]:
                p_sdfs[:, k], _, _ = _sdf_2d(points, c[k], templates[k][0], templates[k][1], rows=rows_p)

        powner = np.argmin(p_sdfs, axis=1)
        result = []
        for k in range(k_count):
            idx = np.flatnonzero((powner == k) & (p_sdfs[:, k] <= two_step))
            if len(idx) < min_area:
                idx = np.flatnonzero(p_sdfs[:, k] <= two_step)
            if len(idx) < min_area:
                return None
            subset = cloud[idx]
            shape = cloud_statistics(subset, coplanar_sigma=spec.coplanar_sigma, cloud_limit=spec.cloud_sample_points)
            tmpl = templates[k][0]
            t_span = np.ptp(tmpl, axis=0)
            sz = np.array([float(t_span[0]), float(t_span[1]), shape[1][2]], dtype=float)
            shape = (shape[0], sz, _median3(sz), shape[3], shape[4], shape[5], shape[6])
            result.append((c[k], sel_priors[k], idx, (subset, shape), tmpl))
        return result
    return None


def _voronoi_groups(points, centers):
    dists_sq = cdist(points, centers, 'sqeuclidean')
    labels = np.argmin(dists_sq, axis=1)
    counts = np.bincount(labels, minlength=len(centers))
    return np.split(np.argsort(labels, kind='stable'), counts.cumsum()[:-1])


def _solve_union_3d(cloud, priors, step, min_area, spec, *, bounds=None, extent=None,
                    min_middle=0., camera=None, part_mask=None, origin=(0, 0)):
    """Unified 3D multi-body set-cover partition with unique-explanation conservation."""
    if not priors or len(priors) < 2 or len(cloud) < min_area + min_area:
        return []
    low, high = bounds if bounds is not None else (cloud.min(0), cloud.max(0))
    centers_all = np.array([p.center for p in priors], dtype=float)
    diams_all = np.array([p.diameter for p in priors], dtype=float)
    pad = (.5 * diams_all)[:, None]
    cand_ids = np.flatnonzero(((low - pad <= centers_all) & (centers_all <= high + pad)).all(axis=1))
    if len(cand_ids) > 2 and camera is not None and part_mask is not None:
        uv, z_cam = project(camera, centers_all[cand_ids])
        ph, pw = part_mask.shape
        ox, oy = origin
        core, halo = [], []
        for pos, idx in enumerate(cand_ids):
            d = diams_all[idx]
            sq = np.sum((cloud - centers_all[idx]) ** 2, axis=1)
            in_core = np.count_nonzero(sq <= (.5 * d) ** 2) >= min_area
            if not in_core and z_cam[pos] > 0. and np.isfinite(uv[pos]).all():
                pu, pv = int(round(uv[pos, 0])) - ox, int(round(uv[pos, 1])) - oy
                in_core = (0 < pu < pw - 1 and 0 < pv < ph - 1
                           and part_mask[:pv, pu].any() and part_mask[pv + 1:, pu].any()
                           and part_mask[pv, :pu].any() and part_mask[pv, pu + 1:].any())
            if in_core:
                core.append(int(idx))
            elif np.count_nonzero(sq <= d * d) >= max(1, min_area // 2):
                halo.append(int(idx))
        supported = core if len(core) >= 2 else core + halo
        if len(supported) < 2:
            return []
        cand_ids = np.asarray(supported, dtype=np.intp)

    matches = []
    for i in cand_ids:
        pi, di = centers_all[i], diams_all[i]
        if all(float(np.linalg.norm(pi - centers_all[j])) >= .5 * min(di, diams_all[j]) for j in matches):
            matches.append(int(i))
    if len(matches) < 2:
        return []
    span = float(np.linalg.norm(high - low)) if extent is None else extent
    two_step = spec.coplanar_sigma * step
    jitter = spec.centroid_jitter_ratio
    single_scale = sqrt(spec.max_apparent_scale_ratio)

    while len(matches) >= 2:
        sel_priors = [priors[i] for i in matches]
        initial = centers_all[matches]
        sizes = diams_all[matches]
        if span < float(sizes.max()):
            return []
        c = initial.copy()
        groups = _voronoi_groups(cloud, c)
        for _ in range(2):
            prev = c.copy()
            for k, idx in enumerate(groups):
                if len(idx) >= min_area:
                    shift = cloud[idx].mean(0) - initial[k]
                    lim = _prior_shift_limit(sel_priors[k], sizes[k], jitter)
                    c[k] = initial[k] + shift * min(1., lim / max(float(np.linalg.norm(shift)), MIN_SCALE))
            if np.array_equal(prev, c):
                break
            groups = _voronoi_groups(cloud, c)
        starved = [pos for pos, idx in enumerate(groups) if len(idx) < min_area]
        if starved:
            ext = [pos for pos in starved
                   if not ((low - step <= initial[pos]) & (initial[pos] <= high + step)).all()]
            if len(ext) == len(starved) and len(matches) - len(ext) >= 2:
                matches = [m for pos, m in enumerate(matches) if pos not in ext]
                continue
            return []

        k_count = len(matches)
        d_to_c_sq = cdist(cloud, c, 'sqeuclidean')
        radii = .5 * sizes + two_step
        covered = d_to_c_sq <= (radii * radii)[None, :]
        unique_fail = []
        for k in range(k_count):
            other_cov = np.delete(covered, k, axis=1).any(axis=1)
            if np.count_nonzero(~other_cov) < min_area:
                unique_fail.append(k)
        if unique_fail:
            ext = [k for k in unique_fail
                   if not ((low - step <= initial[k]) & (initial[k] <= high + step)).all()]
            drop = ext if (ext and len(matches) - len(ext) >= 2) else unique_fail
            if len(matches) - len(drop) >= 2:
                matches = [m for k, m in enumerate(matches) if k not in drop]
                continue
            return []

        result, accepted = [], []
        for p, idx in zip(sel_priors, groups):
            subset = cloud[idx]
            shape = cloud_statistics(subset, coplanar_sigma=spec.coplanar_sigma, cloud_limit=spec.cloud_sample_points)
            if min_middle > 0. and shape[2] < min_middle:
                return []
            if step > 0.:
                center = shape[0]
                d = p.diameter
                sz = extent_diameter(shape[1], step)
                lim = _prior_shift_limit(p, d, jitter)
                if not (d / single_scale <= sz <= single_scale * d) or float(np.linalg.norm(center - p.center)) > lim:
                    return []
                if any(float(np.linalg.norm(center - oc)) < .5 * min(sz, osz) for oc, osz in accepted):
                    return []
                accepted.append((center, sz))
            result.append((shape[0], p, idx, (subset, shape), None))
        return result
    return []


def solve_union_shapes(cloud, priors, step, min_area, *, spec=None, planar=False, contour_xy=None,
                       allow_single=False, bounds=None, extent=None, min_middle=0.,
                       camera=None, part_mask=None, origin=(0, 0)):
    """Shape-agnostic CSG union-surface solver (planar 2D boundary SDF or volumetric 3D set-cover)."""
    use_spec = TrackerSpec() if spec is None else spec
    if planar:
        if contour_xy is None:
            return []
        out = _solve_union_2d(contour_xy, cloud, priors, step, min_area, use_spec, allow_single=allow_single)
        return out if out is not None else []
    return _solve_union_3d(cloud, priors, step, min_area, use_spec, bounds=bounds, extent=extent,
                           min_middle=min_middle, camera=camera, part_mask=part_mask, origin=origin)


def touches_camera_edge(measured, obs):
    for name, (left, top, right, bottom) in measured.views.items():
        cam = obs.cameras.get(name)
        if cam is not None:
            ch, cw = cam.depth_m.shape
            if left <= 1 or top <= 1 or right >= cw - 1 or bottom >= ch - 1:
                return True
    return False


def unique_unclipped_host(scene, measured, candidates, *, color_hint=None, edge_flags=None, check_surface=False):
    """Return the unique complete other-view candidate covering a FOV-border-clipped sliver."""
    if len(measured.views) != 1 or not touches_camera_edge(measured, scene.obs):
        return None
    obs, spec = scene.obs, scene.spec
    coplanar = spec.coplanar_sigma
    vname = next(iter(measured.views))
    dm = diameter(measured)
    mlab = measured.lab if measured.lab is not None else rgb_to_lab_unit(measured.rgb)
    hosts = []
    for idx, cand in enumerate(candidates):
        if vname in cand.views or cand.kind != measured.kind:
            continue
        if color_hint is not None and cand.color != color_hint:
            continue
        if edge_flags[idx] if edge_flags is not None else touches_camera_edge(cand, obs):
            continue
        dc = diameter(cand)
        step = max(measured.pixel_pitch, cand.pixel_pitch)
        if dc <= dm + step:
            continue
        if spec.appearance_weight > 0.:
            clab = cand.lab if cand.lab is not None else rgb_to_lab_unit(cand.rgb)
            if float(np.linalg.norm(mlab - clab)) > coplanar * HUE_SECTOR_STEP:
                continue
        if (float(np.linalg.norm(measured.xyz - cand.xyz)) <= .5 * dc + depth_tolerance(step, spec.surface_depth_sigma)
                or (check_surface and len(measured.cloud_sample) and len(cand.cloud_sample)
                    and float(cdist(measured.cloud_sample, cand.cloud_sample).min()) <= coplanar * step)):
            hosts.append(idx)
    return hosts[0] if len(hosts) == 1 else None


def _reconcile_partial_views(groups, fused, spec, scene=None):
    """Unified cross-view surface containment, compound-host rejection, and FOV-border sliver absorption."""
    singletons = [i for i, g in enumerate(groups) if len(g) == 1]
    if singletons:
        members = [(i, name, m) for i, g in enumerate(groups) for m in g for name in m.views]
        surfaces = [m.view_clouds.get(name, m.cloud_sample) for _, name, m in members]
        lower = np.array([c.min(axis=0) for c in surfaces])
        upper = np.array([c.max(axis=0) for c in surfaces])
        gids = np.array([i for i, _, _ in members])
        sizes = np.array([diameter(m) for _, _, m in members])
        cams = np.array([name for _, name, _ in members])
        kinds = np.array([m.kind for _, _, m in members])
        pitches = np.array([m.pixel_pitch for _, _, m in members])
        trees = {}
        pending = defaultdict(list)
        claimed = set()
        for i in sorted(singletons, key=lambda i: diameter(groups[i][0]), reverse=True):
            crop = groups[i][0]
            name, = crop.views
            pts = crop.view_clouds.get(name, crop.cloud_sample)
            noise = np.maximum(pitches, crop.pixel_pitch)
            low, high = pts.min(axis=0), pts.max(axis=0)
            left, right = lower - noise[:, None], upper + noise[:, None]
            possible = ((sizes > diameter(crop) + noise) & (cams != name) & (kinds == crop.kind)
                        & (left <= high).all(axis=1) & (right >= low).all(axis=1))
            owners = set()
            for host in set(gids[possible]) - claimed:
                indices = np.flatnonzero(possible & (gids == host))
                if (left[indices].min(axis=0) > low).any() or (right[indices].max(axis=0) < high).any():
                    continue
                covered = np.zeros(len(pts), dtype=bool)
                for j in indices:
                    tree = trees.get(j)
                    if tree is None:
                        tree = trees[j] = cKDTree(surfaces[j])
                    covered[~covered] = tree.query(pts[~covered], distance_upper_bound=noise[j] + MIN_SCALE)[0] <= noise[j]
                    if covered.all():
                        break
                if covered.all():
                    owners.add(host)
            if len(owners) == 1:
                host, = owners
                pending[host, name].append((i, crop))
                claimed.add(i)

        evidence, absorbed, compound = {}, set(), set()
        for (host, name), items in pending.items():
            disjoint = []
            for idx, item in sorted(items, key=lambda x: x[1].points, reverse=True):
                if all(_dist3(item.xyz, prev.xyz) >= .5 * min(diameter(item), diameter(prev))
                       for _, prev in disjoint):
                    disjoint.append((idx, item))
            if len(disjoint) >= 2:
                if len(groups[host]) == 1:
                    compound.add(host)
                continue
            views = evidence.setdefault(host, {k: m for m in groups[host] for k in m.views})
            for idx, item in items:
                absorbed.add(idx)
                if name not in views or item.points > views[name].points:
                    views[name] = item
        absorbed |= compound
        for host, views in evidence.items():
            if host in compound:
                continue
            clouds = {k: m.cloud_sample for k, m in views.items()}
            fused[host] = replace(
                fused[host],
                views={k: m.views[k] for k, m in views.items()},
                view_clouds=clouds,
                cloud_sample=sample(np.concatenate(list(clouds.values())), spec.cloud_sample_points),
                points=sum(m.points for m in views.values()),
            )
        fused = [m for idx, m in enumerate(fused) if idx not in absorbed]

    if scene is not None and len(scene.views) > 1 and len(fused) > 1:
        flags = [touches_camera_edge(m, scene.obs) for m in fused]
        drop = {i for i, m in enumerate(fused)
                if flags[i] and unique_unclipped_host(scene, m, fused, edge_flags=flags) is not None}
        if drop:
            fused = [m for idx, m in enumerate(fused) if idx not in drop]
    return fused


def sampled_view(m, cloud_limit=TrackerSpec.cloud_sample_points):
    name, = m.views
    if name in m.view_clouds and len(m.view_clouds[name]) <= cloud_limit:
        return m
    return replace(m, view_clouds={name: m.cloud_sample})


def fuse_multiview(rows, spec, *, scene=None):
    """Physical surface-area weighted cross-view fusion with unambiguous Hungarian matching."""
    groups, by_view = [], {}
    for m in rows:
        by_view.setdefault(next(iter(m.views)), []).append(m)
    surf_sig = spec.surface_depth_sigma
    for cands in by_view.values():
        if not groups:
            groups = [[m] for m in cands]
            continue
        centers = np.array([m.xyz for m in cands])
        diams = np.array([diameter(m) for m in cands])
        pitches = np.array([m.pixel_pitch for m in cands])
        kinds = np.array([m.kind for m in cands])
        cost = np.zeros((len(groups), len(cands)))
        for layer in zip_longest(*groups):
            indices = [i for i, m in enumerate(layer) if m is not None]
            members = [layer[i] for i in indices]
            reach = (.5 * np.minimum.outer([diameter(m) for m in members], diams)
                     + surf_sig * np.maximum.outer([m.pixel_pitch for m in members], pitches))
            dists = cdist([m.xyz for m in members], centers) / reach
            dists[np.not_equal.outer([m.kind for m in members], kinds)] = INF
            cost[indices] = np.maximum(cost[indices], dists)
        cost[cost >= 1.] = INF
        nr, nc = cost.shape
        aug = np.full((nr, nc + nr), INF)
        aug[:, :nc] = cost
        np.fill_diagonal(aug[:, nc:], 1.)
        r_opt, c_opt = linear_sum_assignment(aug)
        opt_tot = fsum(aug[r_opt, c_opt])
        real_links = cost.copy()
        joined = set()
        for i, j in zip(r_opt, c_opt):
            if j < nc:
                real_links[i, j] = INF
        for i, j in zip(r_opt, c_opt):
            if j >= nc:
                continue
            comp = min(float(real_links[i].min()), float(real_links[:, j].min()))
            if comp < .5 * INF:
                aug[i, j] = INF
                ar, ac = linear_sum_assignment(aug)
                margin = fsum(aug[ar, ac]) - opt_tot
                aug[i, j] = cost[i, j]
                if margin <= spec.multiview_fusion_margin:
                    continue
            groups[i].append(cands[j])
            joined.add(j)
        groups.extend([m] for j, m in enumerate(cands) if j not in joined)
    out = []
    cloud_lim = spec.cloud_sample_points
    for group in groups:
        group = [sampled_view(m, cloud_lim) for m in group]
        if len(group) == 1:
            out.append(group[0])
            continue
        best = max(group, key=lambda m: m.points)
        clouds = {k: v for m in group for k, v in m.view_clouds.items()}
        cloud = sample(np.concatenate(list(clouds.values())), cloud_lim)
        scaled = all(m.pixel_pitch > 0. for m in group)
        weights = np.asarray([m.points * m.pixel_pitch * m.pixel_pitch if scaled else m.points for m in group], dtype=float)
        means = np.asarray([m.xyz for m in group])
        xyz = np.average(means, axis=0, weights=weights)
        resolved = [is_thick_body(m.size[2], depth_tolerance(m.pixel_pitch, surf_sig)) for m in group]
        if best.kind == 'object' and any(resolved) and not all(resolved):
            xyz[2] = np.average(means[:, 2], weights=weights * np.array([max(m.pixel_pitch, m.size[2]) for m in group]))
        cov = sum((m.covariance + np.outer(m.xyz - xyz, m.xyz - xyz)) * w for m, w in zip(group, weights)) / weights.sum()
        fused_size = np.maximum(best.size, cloud_statistics(cloud, coplanar_sigma=spec.coplanar_sigma, cloud_limit=cloud_lim)[1])
        out.append(replace(best, xyz=xyz, size=fused_size, covariance=cov,
                           points=int(sum(m.points for m in group)), cloud_sample=cloud, view_clouds=clouds,
                           pixel_pitch=min(m.pixel_pitch for m in group),
                           top_z=max(m.top_z for m in group), bottom_z=min(m.bottom_z for m in group),
                           views={k: b for m in group for k, b in m.views.items()}))
    return _reconcile_partial_views(groups, out, spec, scene=scene) if len(by_view) > 1 else out


def reference_from_frame(m, scene, spec):
    colors = []
    for name, cloud in m.view_clouds.items():
        if name in scene.views and len(cloud):
            cam = scene.views[name].camera
            uv, z = project(cam, cloud)
            h, w = cam.depth_m.shape
            u, v = np.rint(uv[:, 0]).astype(int), np.rint(uv[:, 1]).astype(int)
            ok = (z > 0) & (0 <= u) & (u < w) & (0 <= v) & (v < h)
            if ok.any():
                colors.append(cam.rgb[v[ok], u[ok]])
    rgb = np.median(np.concatenate(colors), axis=0) if colors else m.rgb
    lab = cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
    height = float((m.xyz - scene.support['center']) @ scene.support['normal']) if scene.support is not None else None
    return ReferenceModel(m.cloud_sample - m.xyz, m.size, height, rgb, m.hsv_hist, lab,
                          m.saturation_ratio, m.yaw_rad, m.normal, symmetry_fold_of(spec.pose_symmetry),
                          template_contour=m.contour_xy,
                          cloud_limit=spec.cloud_sample_points,
                          contour_limit=contour_points_of(spec))


def reference_model(m, scene):
    return reference_from_frame(m, scene, scene.spec)


def _registration_score(clouds, template, rotation, shift, tolerance, *,
                        min_coverage=TrackerSpec.min_visible_fraction,
                        template_tree=None, union_tree=None):
    template_tree = cKDTree(template) if template_tree is None else template_tree
    aligned = [(c - shift) @ rotation for c in clouds]
    residual = max(float(np.quantile(template_tree.query(c)[0], .5)) for c in aligned)
    if residual > tolerance:
        return None
    reverse = (cKDTree(np.concatenate(aligned)).query(template)[0] if union_tree is None
               else union_tree.query(template @ rotation.T)[0])
    coverage = float(np.mean(reverse <= tolerance))
    if coverage < min_coverage:
        return None
    return {'residual_m': residual, 'source_coverage': coverage, 'translation_m': shift.tolist()}


def _model_cache(model):
    if not isinstance(model, ReferenceModel):
        return {}
    cache = getattr(model, '_reg_cache', None)
    if cache is None:
        cache = {}
        object.__setattr__(model, '_reg_cache', cache)
    return cache


def _rigid_icp(m, model, prior, tolerance, cache, spec):
    template = model.template_cloud
    min_pts = max(MIN_BOUNDARY_POINTS, int(round(spec.min_object_area_px)))
    if len(template) < min_pts or len(m.view_clouds) < 2 or model.symmetry_fold != 1:
        return None
    icp_limits = (chamfer_points_of(spec), spec.cloud_sample_points)
    cache_key = ('rigid', icp_limits)
    if cache_key not in cache:
        spread = np.linalg.svd(template - template.mean(0), compute_uv=False) / sqrt(len(template))
        _, sides, _ = cv2.minAreaRect(template[:, :2].astype(np.float32))
        stages = tuple((t, cKDTree(t)) for t in (sample(template, lim) for lim in icp_limits))
        cache[cache_key] = spread, abs(sides[0] - sides[1]), stages
    spread, side_gap, stages = cache[cache_key]
    coplanar = spec.coplanar_sigma
    if spread[-1] < m.pixel_pitch or np.min(spread[:-1] - spread[1:]) < .5 * m.pixel_pitch or side_gap < coplanar * m.pixel_pitch:
        return None
    R = Rotation.from_euler('xyz', prior if prior is not None else np.zeros(3)).as_matrix()
    shift = np.zeros(3)
    res = m.pixel_pitch / (coplanar + coplanar)
    for limit, (target, tree) in zip(icp_limits, stages):
        moving = sample(m.cloud_sample - m.xyz, limit)
        for _ in range(ICP_ITERS):
            dists, ids = tree.query((moving - shift) @ R)
            keep = dists <= np.quantile(dists, UPPER_QUARTILE)
            p, q = target[ids[keep]], moving[keep]
            u, _, vt = np.linalg.svd((p - p.mean(0)).T @ (q - q.mean(0)))
            corr = np.eye(3)
            corr[-1, -1] = np.linalg.det(vt.T @ u.T)
            new_R = vt.T @ corr @ u.T
            new_shift = q.mean(0) - p.mean(0) @ new_R.T
            done = np.linalg.norm(R - new_R) * diameter(m) <= res and np.linalg.norm(new_shift - shift) <= res
            R, shift = new_R, new_shift
            if done:
                break
    score = _registration_score([c - m.xyz for c in m.view_clouds.values()], template, R, shift, tolerance,
                                min_coverage=spec.min_visible_fraction, template_tree=cache['tree'])
    if score is None:
        return None
    return replace(m, xyz=m.xyz + shift, pose_rpy=Rotation.from_matrix(R).as_euler('xyz'), pose_verified=True,
                   registration_score={**score, 'registration': 'trimmed_se3'}, source_extractor='template_icp')


def register_measurement(m, model, spec, prior=None, recovery=False):
    template = model.template_cloud
    clouds = [c - m.xyz for c in m.view_clouds.values()]
    if not clouds:
        return None
    tolerance = depth_tolerance(m.pixel_pitch, spec.surface_depth_sigma)
    min_cov = spec.min_visible_fraction
    cache = _model_cache(model)
    tree = cache.setdefault('tree', cKDTree(template))
    if m.pose_dof == 'rigid_se3':
        rigid = _rigid_icp(m, model, prior, tolerance, cache, spec)
        if rigid is not None:
            return rigid
    shift = np.zeros(3)
    if m.pose_dof == 'planar_se2' and model.symmetry_fold != 'inf':
        src_yaw = model.yaw_rad or 0.
        init = (prior[2] if prior is not None else m.yaw_rad or src_yaw) - src_yaw
        span = pi / model.symmetry_fold * (1. if recovery else spec.centroid_jitter_ratio)
        best = None
        utree = cKDTree(np.concatenate(clouds))
        for ang in np.linspace(init - span, init + span, YAW_STEPS):
            score = _registration_score(clouds, template, Rotation.from_euler('z', ang).as_matrix(),
                                        shift, tolerance, min_coverage=min_cov, template_tree=tree, union_tree=utree)
            if score is not None and (best is None or score['residual_m'] < best[0]['residual_m']):
                best = score, ang
        if best is not None:
            score, ang = best
            yaw = (ang + src_yaw) % (2 * pi / model.symmetry_fold)
            return replace(m, yaw_rad=yaw, pose_rpy=np.array([0., 0., yaw]),
                           registration_score=score, source_extractor='template_icp')
    score = _registration_score(clouds, template, np.eye(3), shift, tolerance, min_coverage=min_cov, template_tree=tree)
    if score is None:
        cur = m.cloud_sample - m.xyz
        med = cache.setdefault('median', np.median(template, axis=0))
        shift = np.median(cur, axis=0) - med
        for _ in range(4):
            shift = np.median(cur - template[tree.query(cur - shift)[1]], axis=0)
        if np.linalg.norm(shift) > spec.surface_depth_sigma * tolerance:
            return None
        score = _registration_score(clouds, template, np.eye(3), shift, tolerance, min_coverage=min_cov, template_tree=tree)
    if score is None:
        return None
    return replace(m, source_extractor='template_icp', registration_score=score, pose_verified=False, pose_rpy=None, yaw_rad=None)
