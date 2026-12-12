"""Unified single-kernel calibrated depth-ray visibility and free-space evidence."""
from collections import defaultdict
from functools import cached_property, lru_cache
import numpy as np
from .scene import depth_tolerance, is_thick_body
from .spec import TrackerSpec

MIN_CLEAR_PIXELS = 2
PROJECTION_DEPTH_EPS = 1e-6
VISIBILITY_BATCH_ROWS = 2048
CLEAR = 1
OCCLUDED = 2
_STATES = ('unresolved', 'clear', 'occluded')


@lru_cache(maxsize=16)
def _footprint_stencil(jitter_ratio):
    eta = float(jitter_ratio)
    full = np.array([[x, y, z] for x in (-eta, 0., eta) for y in (-eta, 0., eta) for z in (0., .5)])
    flat = full[full[:, 2] == 0.]
    return full, flat, full.min(axis=0), full.max(axis=0)


class OcclusionBounds:
    """Depth-range bound for rejecting impossible occlusions during graph evaluation."""
    def __init__(self, frames, *, jitter_ratio=TrackerSpec.centroid_jitter_ratio):
        self.frames = frames
        self.jitter_ratio = float(jitter_ratio)

    @cached_property
    def frame_times(self):
        return np.asarray([f.continuous_time_s for f in self.frames])

    @cached_property
    def ordered(self):
        return np.all(self.frame_times[:-1] <= self.frame_times[1:])

    @cached_property
    def camera_bounds(self):
        poses, depths = [], []
        for frame in self.frames:
            camera = next(iter(frame.obs.cameras.values()), None)
            if camera is None:
                poses.append(np.eye(4))
                depths.append(np.inf)
            else:
                depth = camera.depth_m
                poses.append(camera.camera_to_world)
                depths.append(np.min(depth, where=(depth > 0.) & np.isfinite(depth), initial=np.inf))
        poses = np.asarray(poses)
        fixed = poses[0] if np.all(poses == poses[0]) else None
        return poses, np.asarray(depths), fixed, min(depths), max(depths)

    def sweep(self, origins, delta, sizes):
        """Bound all interpolated footprint depths at once for a fixed camera."""
        _, _, pose, nearest, farthest = self.camera_bounds
        if pose is None:
            return np.zeros(len(origins), bool), np.ones(len(origins), bool)
        _, _, f_min, f_max = _footprint_stencil(self.jitter_ratio)
        axis = pose[:3, 2]
        end = origins + delta
        low, high = np.minimum(origins, end), np.maximum(origins, end)
        offset = sizes * np.where(axis * sizes >= 0., f_max, f_min)

        def camera_z(point):
            local = (point + offset - pose[:3, 3])[:, None, :] @ pose[:3, :3]
            return local[:, 0, 2]

        lower = camera_z(np.where(axis >= 0., low, high))
        upper = camera_z(np.where(axis >= 0., high, low))
        return farthest < lower, nearest < upper

    def possible(self, indices, centers, sizes):
        poses, depths, fixed, _, _ = self.camera_bounds
        _, _, f_min, f_max = _footprint_stencil(self.jitter_ratio)
        pose = poses[indices] if fixed is None else fixed
        axis = pose[..., :3, 2]
        far = centers + sizes * np.where(axis * sizes >= 0., f_max, f_min)
        local = (far - pose[..., :3, 3])[:, None, :] @ pose[..., :3, :3]
        return depths[indices] < local[:, 0, 2]


def _finite_footprints(xyz, size):
    centers = np.asarray(xyz, dtype=float)
    sizes = np.asarray(size, dtype=float)
    if not (np.isfinite(centers).all() and np.isfinite(sizes).all()):
        raise ValueError('Visibility requires finite world XYZ probes')
    return centers, sizes


def _gap_surface_visible(seen, clear, blocked, valid, thick, is_empty, vf):
    """True when surface rays are not merely a sub-threshold partial-occlusion fragment."""
    if vf is None:
        return seen > 0
    eff_vf = np.where(thick, .5 * vf, vf) if isinstance(seen, np.ndarray) else (.5 * vf if thick else vf)
    part_occ = (blocked >= MIN_CLEAR_PIXELS) & (clear < eff_vf * valid) & ~is_empty
    return (seen > 0) & ~part_occ


def _empty_view(empty, seen, blocked, for_gap):
    return (empty >= MIN_CLEAR_PIXELS) & ((empty > blocked + seen) if for_gap else (empty >= seen))


def _unblocked_tie(empty, seen, blocked):
    return (blocked == 0) & (empty == seen) & (empty >= MIN_CLEAR_PIXELS)


def _view_counts(name, pixels, valid, blocked, empty):
    clear = valid - blocked
    return {'camera': name, 'in_frame_pixels': pixels, 'valid_depth_pixels': valid,
            'clear_pixels': clear, 'blocked_pixels': blocked,
            'surface_present': clear - empty, 'empty_behind': empty}


def _report(state, views, surface, empty, blocked, valid):
    return {'state': state, 'views': views, 'scope': 'line_of_sight_only', 'object_presence_verified': False,
            'occluded_fraction': blocked / valid if valid else None, 'empty_clear': empty,
            'surface_present': surface}


def _visibility_rows(blocks, xyz_batch, size_batch, extent_batch, details, for_gap, *,
                     fractions=None, surface_sigma=TrackerSpec.surface_depth_sigma,
                     jitter_ratio=TrackerSpec.centroid_jitter_ratio):
    """Canonical single vectorized ray-casting kernel for both scalar (N=1) and batch queries."""
    full_st, flat_st, _, _ = _footprint_stencil(jitter_ratio)
    stencil = full_st if size_batch[:, 2].any() else flat_st
    probes = xyz_batch[:, None, :] + stencil * size_batch[:, None, :]
    count = len(probes)
    clear_view = np.zeros(count, dtype=bool)
    empty_view = clear_view.copy()
    surface = clear_view.copy()
    all_blocked = np.empty(count, dtype=bool)
    if fractions is not None:
        f_valid = np.zeros(count, dtype=np.intp)
        f_hit = np.zeros(count, dtype=np.intp)
        f_occ = np.zeros(count, dtype=np.intp)
        f_emp = np.zeros(count, dtype=np.intp)
    channels = defaultdict(list)
    start = 0
    for obs, length in blocks:
        stop = start + length
        all_blocked[start:stop] = bool(obs.cameras)
        for name, camera in obs.cameras.items():
            channels[name, camera.depth_m.shape].append((camera, start, stop))
        start = stop

    for (name, (height, width)), images in channels.items():
        contiguous = images[-1][2] - images[0][1] == sum(hi - lo for _, lo, hi in images)
        indices = (np.arange(images[0][1], images[-1][2]) if contiguous else
                   np.concatenate([np.arange(lo, hi) for _, lo, hi in images]))
        lengths = np.array([hi - lo for _, lo, hi in images])
        if details is None and fractions is None:
            resolved = clear_view[indices] & empty_view[indices]
            if resolved.all():
                continue
            if resolved.any():
                remaining = np.flatnonzero(~resolved)
                cuts = np.r_[0, lengths.cumsum()]
                lengths = np.diff(np.searchsorted(remaining, cuts))
                indices = indices[remaining]
        elif details is not None and name not in details:
            details[name] = np.zeros((count, 4), dtype=np.intp)
        footprint = probes if len(indices) == count else probes[indices]
        if len(images) == 1:
            camera = images[0][0]
            transform, intrinsics = camera.camera_to_world, camera.intrinsics
            fixed_pose, fixed_lens = transform, intrinsics
            local = (footprint - transform[:3, 3]) @ transform[:3, :3]
            uvw = local @ intrinsics.T
            focal = np.sqrt(intrinsics[0, 0] * intrinsics[1, 1])
        else:
            poses = np.stack([cam.camera_to_world for cam, _, _ in images])
            lenses = np.stack([cam.intrinsics for cam, _, _ in images])
            fixed_pose = poses[0] if np.all(poses == poses[0]) else None
            fixed_lens = lenses[0] if np.all(lenses == lenses[0]) else None
            if fixed_pose is None or fixed_lens is None:
                image = np.repeat(np.arange(len(images)), lengths)
            local = ((footprint - fixed_pose[:3, 3]) @ fixed_pose[:3, :3] if fixed_pose is not None
                     else (footprint - poses[image, None, :3, 3]) @ poses[image, :3, :3])
            if fixed_lens is not None:
                uvw = local @ fixed_lens.T
                focal = np.sqrt(fixed_lens[0, 0] * fixed_lens[1, 1])
            else:
                uvw = local @ lenses.transpose(0, 2, 1)[image]
                focal = np.sqrt(lenses[:, 0, 0] * lenses[:, 1, 1])[image]
        z = local[..., 2]
        denominator = uvw[..., 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            u = np.rint(uvw[..., 0] / denominator)
            v = np.rint(uvw[..., 1] / denominator)
        inside = (z > PROJECTION_DEPTH_EPS) & (0 <= u) & (u < width) & (0 <= v) & (v < height)
        visible = inside.any(axis=1)
        if not visible.all():
            all_blocked[indices[~visible]] = False
            kept = np.flatnonzero(visible)
            if not kept.size:
                continue
            lengths = np.diff(np.searchsorted(kept, np.r_[0, lengths.cumsum()]))
            indices = indices[kept]
            u, v, z, inside = u[kept], v[kept], z[kept], inside[kept]
            if np.ndim(focal):
                focal = focal[kept]

        sentinel = height * width
        rows = np.arange(len(indices))
        partial = ~inside.all(axis=1)
        lo, hi = (z.shape[1] - 1) // 2, z.shape[1] // 2
        axis = np.flatnonzero(fixed_pose[:3, 2]) if fixed_pose is not None else ()
        if len(axis) == 1:
            rank = np.argsort(stencil[:, axis[0]])
            med_z = .5 * (z[:, rank[lo]] + z[:, rank[hi]])
        else:
            ordered_z = np.partition(z, (lo, hi), axis=1)
            med_z = .5 * (ordered_z[:, lo] + ordered_z[:, hi])
        keys = v * width + u
        if partial.any():
            subset = inside[partial]
            n_in = subset.sum(axis=1)
            ordered_z = np.sort(np.where(subset, z[partial], np.inf), axis=1)
            r = np.arange(len(n_in))
            med_z[partial] = .5 * (ordered_z[r, (n_in - 1) // 2] + ordered_z[r, n_in // 2])
            keys[~inside] = sentinel
        pitch = med_z / focal
        keys = keys.astype(np.intp)
        tolerance = depth_tolerance(pitch, surface_sigma)
        thick = is_thick_body(size_batch[indices, 2], tolerance)
        back = np.where(thick, np.maximum(tolerance + pitch, .5 * extent_batch[indices]), tolerance)

        order = np.argsort(keys, axis=1, kind='stable')
        ordered = keys[rows[:, None], order]
        unique = ordered < sentinel
        unique[:, 1:] &= ordered[:, 1:] != ordered[:, :-1]
        pixels = ordered
        if partial.any():
            pixels[ordered == sentinel] = 0
        depth = np.empty(pixels.shape)
        start = 0
        for (camera, _, _), length in zip(images, lengths):
            stop = start + length
            plane = camera.depth_m
            flat = plane.reshape(-1) if plane.flags.c_contiguous else plane.flat
            depth[start:stop] = flat[pixels[start:stop]]
            start = stop
        valid = unique & np.isfinite(depth) & (depth > 0)
        delta = depth - z[rows[:, None], order]
        blocked = (valid & (delta < -tolerance[:, None])).sum(axis=1)
        empty = (valid & (delta > back[:, None])).sum(axis=1)
        valid_n = valid.sum(axis=1)
        clear = valid_n - blocked
        seen = clear - empty
        if details is not None:
            details[name][indices] = np.column_stack((unique.sum(axis=1), valid_n, blocked, empty))
        if fractions is not None:
            f_valid[indices] += valid_n
            f_hit[indices] += seen
            f_occ[indices] += blocked
            f_emp[indices] += empty
        is_empty = _empty_view(empty, seen, blocked, for_gap)
        if for_gap:
            ties = np.flatnonzero(_unblocked_tie(empty, seen, blocked) & ~is_empty & ~empty_view[indices])
            if ties.size:
                t_valid = valid[ties]
                py_t, px_t = divmod(pixels[ties], width)
                dep_t = np.where(t_valid, depth[ties], 0.)
                if fixed_pose is not None and fixed_lens is not None:
                    z_axis = np.linalg.solve(fixed_lens.T, fixed_pose[2, :3])
                    z_pts = fixed_pose[2, 3] + dep_t * (px_t * z_axis[0] + py_t * z_axis[1] + z_axis[2])
                else:
                    camera_ids = np.searchsorted(lengths.cumsum(), ties, side='right')
                    u_ids, inv = np.unique(camera_ids, return_inverse=True)
                    p_u = np.broadcast_to(fixed_pose, (len(u_ids), 4, 4)) if fixed_pose is not None else poses[u_ids]
                    l_u = np.broadcast_to(fixed_lens, (len(u_ids), 3, 3)) if fixed_lens is not None else lenses[u_ids]
                    axes = np.linalg.solve(l_u.transpose(0, 2, 1), p_u[:, 2, :3, None])[..., 0]
                    ax = axes[inv]
                    z_pts = p_u[inv, 2, 3:4] + dep_t * (px_t * ax[:, 0:1] + py_t * ax[:, 1:2] + ax[:, 2:3])
                max_h = np.where(t_valid, z_pts, -np.inf).max(axis=1)
                rows_t = indices[ties]
                is_empty[ties] = t_valid.any(axis=1) & (max_h + pitch[ties] < xyz_batch[rows_t, 2] - .5 * size_batch[rows_t, 2])
        vf = for_gap if isinstance(for_gap, float) else None
        clear_view[indices] |= clear >= MIN_CLEAR_PIXELS
        all_blocked[indices] &= (blocked >= MIN_CLEAR_PIXELS) & (clear == 0)
        empty_view[indices] |= is_empty
        surface[indices] |= _gap_surface_visible(seen, clear, blocked, valid_n, thick, is_empty, vf)
    if fractions is not None:
        denom = np.maximum(f_valid, 1)
        fractions['valid'] = f_valid
        fractions['hit_frac'] = np.where(f_valid > 0, f_hit / denom, 0.)
        fractions['occ_frac'] = np.where(f_valid > 0, f_occ / denom, 0.)
        fractions['empty_frac'] = np.where(f_valid > 0, f_emp / denom, 0.)
    empty_clear = clear_view & empty_view
    return np.where(clear_view, CLEAR, np.where(all_blocked, OCCLUDED, 0)), surface & ~empty_clear, empty_clear


def assess_visibility_frames(blocks, xyz_batch, size_batch, extent_batch, for_gap=False, *,
                             details=None, fractions=None, surface_sigma=TrackerSpec.surface_depth_sigma,
                             jitter_ratio=TrackerSpec.centroid_jitter_ratio):
    """Batch footprint rows from successive images through the single visibility kernel."""
    if len(xyz_batch) <= VISIBILITY_BATCH_ROWS:
        return _visibility_rows(blocks, xyz_batch, size_batch, extent_batch, details, for_gap,
                                fractions=fractions, surface_sigma=surface_sigma, jitter_ratio=jitter_ratio)
    results = []
    start = 0
    chunk = []
    length = 0
    for obs, count in blocks:
        while count:
            used = min(count, VISIBILITY_BATCH_ROWS - length)
            chunk.append((obs, used))
            length += used
            count -= used
            if length == VISIBILITY_BATCH_ROWS or start + length == len(xyz_batch):
                rows = slice(start, start + length)
                reports = {} if details is not None else None
                fracs = {} if fractions is not None else None
                results.append(_visibility_rows(chunk, xyz_batch[rows], size_batch[rows], extent_batch[rows],
                                                reports, for_gap, fractions=fracs,
                                                surface_sigma=surface_sigma, jitter_ratio=jitter_ratio))
                if reports is not None:
                    for name, values in reports.items():
                        if name not in details:
                            details[name] = np.zeros((len(xyz_batch), values.shape[1]), dtype=values.dtype)
                        details[name][rows] = values
                if fracs is not None:
                    for k, values in fracs.items():
                        if k not in fractions:
                            fractions[k] = np.zeros(len(xyz_batch), dtype=values.dtype)
                        fractions[k][rows] = values
                start += length
                chunk, length = [], 0
    return tuple(np.concatenate(column) for column in zip(*results))


def assess_visibility_batch(observation, xyz_batch, size_batch, extent_batch, *, fractions=None,
                            surface_sigma=TrackerSpec.surface_depth_sigma,
                            jitter_ratio=TrackerSpec.centroid_jitter_ratio):
    """Return state codes, surface hits and empty rays for one frame's probes."""
    return assess_visibility_frames([(observation, len(xyz_batch))], xyz_batch, size_batch, extent_batch,
                                    fractions=fractions, surface_sigma=surface_sigma, jitter_ratio=jitter_ratio)


def assess_visibility_many(observation, centers, sizes, *,
                           surface_sigma=TrackerSpec.surface_depth_sigma,
                           jitter_ratio=TrackerSpec.centroid_jitter_ratio):
    """Detailed per-body evidence for independent predictions in the same image set."""
    centers, sizes = _finite_footprints(centers, sizes)
    extent = np.linalg.norm(sizes, axis=1)
    counts = {}
    codes, surface, empty = assess_visibility_frames(
        [(observation, len(centers))], centers, sizes, extent, details=counts,
        surface_sigma=surface_sigma, jitter_ratio=jitter_ratio,
    )
    views = [[] for _ in centers]
    valid = np.zeros(len(centers), dtype=np.intp)
    blocked = valid.copy()
    for name, rows in counts.items():
        valid += rows[:, 1]
        blocked += rows[:, 2]
        for row, values in zip(views, rows.tolist()):
            row.append(_view_counts(name, *values))
    return [_report(_STATES[code], v, bool(s), bool(e), int(b), int(n))
            for code, v, s, e, b, n in zip(codes, views, surface, empty, blocked, valid)]


def assess_visibility(observation, xyz, size, *,
                      surface_sigma=TrackerSpec.surface_depth_sigma,
                      jitter_ratio=TrackerSpec.centroid_jitter_ratio):
    xyz_arr, size_arr = _finite_footprints(xyz, size)
    return assess_visibility_many(
        observation, xyz_arr[None], size_arr[None], surface_sigma=surface_sigma, jitter_ratio=jitter_ratio,
    )[0]


def fully_occluded(observation, xyz, size, *,
                   surface_sigma=TrackerSpec.surface_depth_sigma,
                   jitter_ratio=TrackerSpec.centroid_jitter_ratio):
    xyz_arr, size_arr = _finite_footprints(xyz, size)
    return bool(fully_occluded_many(
        observation, xyz_arr[None], size_arr[None], surface_sigma=surface_sigma, jitter_ratio=jitter_ratio,
    )[0])


def fully_occluded_many(observation, centers, sizes, *,
                        surface_sigma=TrackerSpec.surface_depth_sigma,
                        jitter_ratio=TrackerSpec.centroid_jitter_ratio):
    centers, sizes = _finite_footprints(centers, sizes)
    codes, _, _ = assess_visibility_batch(
        observation, centers, sizes, np.linalg.norm(sizes, axis=1),
        surface_sigma=surface_sigma, jitter_ratio=jitter_ratio,
    )
    return codes == OCCLUDED


def is_empty_clear(los):
    return los['state'] == 'clear' and los.get('empty_clear', True)


def probe_indices(start, stop, limit):
    """Select bounded indices across [start, stop), including the midpoint."""
    if stop - start <= limit:
        return range(start, stop)
    middle = (start + stop) // 2
    left_count = limit // 2
    left_steps = max(1, left_count - 1)
    right_steps = limit - left_count
    left = tuple(start + (middle - start) * k // left_steps for k in range(left_count))
    right = tuple(middle + (stop - 1 - middle) * k // right_steps for k in range(1, right_steps + 1))
    return left + right
