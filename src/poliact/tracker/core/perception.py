"""Shape-agnostic single-frame RGB-D surface extraction: GLRT foreground, depth & chromatic clustering."""
from collections import defaultdict
from dataclasses import replace
from math import pi, sqrt
import cv2
import numpy as np
from scipy.ndimage import find_objects
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from ...contracts import NeedObservation
from ...perception.geometry import bbox_mask, plane
from ...perception.color import color_name
from .scene import (BOX_CORNERS, HUE_HALF_SECTOR_COS, HUE_SECTORS, HUE_SECTOR_STEP,
                    MAD_TO_SIGMA, MAX_PLANE_TRIALS, UPPER_QUARTILE,
                    depth_jump, depth_labels, fast_median_1d, fast_quantile_1d, hue_bins,
                    opponent_chromaticity, pixel_pitch, rgb_to_lab_unit, surface_steps)
from .shapes import (MIN_SCALE, cloud_statistics, fuse_multiview, planar_principal_extents,
                     register_measurement, sanitize_priors, solve_union_shapes)
from .spec import contour_points_of, pose_dof_of, symmetry_fold_of, two_sided_tail
from .types import Measurement, diameter, sample

BACKGROUND_GRID_CAP = 64


def min_area_for(scene, view=None):
    minimum = max(3, int(round(scene.spec.min_object_area_px)))
    if view is not None and len(scene.views) > 1 and 0 < view.pixel_pitch < scene.pixel_pitch:
        return int(np.ceil(minimum * np.square(scene.pixel_pitch / view.pixel_pitch)))
    return minimum


def _patch_centers(mask, x, y, shape, *, labeled=False, patch_size=3):
    h, w = mask.shape
    stencil = np.ones((patch_size, patch_size), np.uint8)
    if labeled:
        values = mask.astype(np.float64)
        low = cv2.erode(values, stencil)
        centers = (low > 0) & (low == cv2.dilate(values, stencil))
    else:
        centers = cv2.erode(mask.astype(np.uint8, copy=False), stencil).view(bool)
    if y > 0:
        centers[0] = 0
    if patch_size > 2 and y + h < shape[0]:
        centers[-1] = 0
    if x > 0:
        centers[:, 0] = 0
    if patch_size > 2 and x + w < shape[1]:
        centers[:, -1] = 0
    return centers


def _components(mask, min_area, *, patch_bounds=None, patch_size=3):
    centers = None
    image = mask.view(np.uint8) if mask.dtype == bool else mask.astype(np.uint8, copy=False)
    x, y, w, h = cv2.boundingRect(image)
    if not w:
        return
    left, top = x & ~1, y & ~1
    w, h, x, y = w + x - left, h + y - top, left, top
    crop = np.s_[y:y + h, x:x + w]
    if patch_bounds is not None:
        bx, by, shape = patch_bounds
        centers = _patch_centers(mask[crop], bx + x, by + y, shape, patch_size=patch_size)
        if not centers.any():
            return
    _, labels, stats, _ = cv2.connectedComponentsWithStats(image[crop], connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    if centers is not None:
        keep &= np.bincount(labels[centers], minlength=len(stats)) > 0
    keep[0] = False
    for i in np.flatnonzero(keep):
        rx, ry, rw, rh, _ = stats[i]
        yield labels[ry:ry + rh, rx:rx + rw] == i, int(x + rx), int(y + ry)


def _plane_contrast(v, low, spec):
    """Per-pixel GLRT photometric contrast against a robustly smoothed local support background."""
    sigma_thresh = spec.foreground_snr
    h, w = v.valid.shape
    stride = max(4, (max(h, w) + BACKGROUND_GRID_CAP - 1) // BACKGROUND_GRID_CAP)
    sw, sh = (w + stride - 1) // stride, (h + stride - 1) // stride
    on_plane = v.valid & (abs(v.height) <= low)
    if not on_plane.any():
        return on_plane
    img = v.camera.rgb.astype(np.float32)
    img *= np.float32(1.0 / 255.0)
    work = np.empty_like(img)
    bg_f = np.empty((h, w), dtype=np.float32)
    grid = np.empty((sh, sw, 4), dtype=np.float32)
    cap_sq = BACKGROUND_GRID_CAP * BACKGROUND_GRID_CAP
    quant_sigma = float(spec.coplanar_sigma * sqrt(3.0)) * (1 / 255)
    blur_w = max(1., sw / max(2., 2 * sigma_thresh))
    bg = on_plane
    for refine in (False, True):
        np.copyto(work, img)
        cv2.bitwise_and(work, 0., dst=work, mask=(~bg).view(np.uint8))
        np.copyto(bg_f, bg)
        grid[..., :3] = cv2.resize(work, (sw, sh), interpolation=cv2.INTER_AREA)
        grid[..., 3] = cv2.resize(bg_f, (sw, sh), interpolation=cv2.INTER_AREA)
        smooth = cv2.GaussianBlur(grid, (0, 0), sigmaX=blur_w)
        ch = img.shape[-1]
        bg_rgb, weights = smooth[..., :ch], smooth[..., ch]
        cv2.resize(bg_rgb / np.maximum(weights[..., None], MIN_SCALE), (w, h), dst=work)
        supported = cv2.resize(weights, (w, h)) > MIN_SCALE
        active = bg & supported
        delta = np.subtract(img, work, out=work)
        np.square(delta, out=delta)
        diff_sq = delta[..., 0]
        diff_sq += delta[..., 1]
        diff_sq += delta[..., 2]
        diff = np.sqrt(diff_sq, out=diff_sq)
        diff_bg = diff[active]
        threshold = sigma_thresh * quant_sigma
        if diff_bg.size:
            std = float(np.std(diff_bg)) if refine else 0.
            if max(sw, sh) == BACKGROUND_GRID_CAP and diff_bg.size > cap_sq:
                diff_bg = diff_bg[::diff_bg.size // cap_sq].copy()
            med_bg = fast_median_1d(diff_bg)
            mad_sigma = MAD_TO_SIGMA * fast_median_1d(np.abs(diff_bg - med_bg))
            threshold = med_bg + sigma_thresh * max(mad_sigma, quant_sigma, std)
        if not refine:
            bg = active & (diff <= threshold)
    return supported & (diff > threshold)


def foreground_mask(scene, name, roi=None):
    v = scene.views[name]
    if v.foreground is None:
        v.foreground = (scene.eligible(name) & (v.height >= scene.height_floor)
                        if scene.support is not None else np.zeros_like(v.valid))
    if roi is None:
        return v.foreground.copy()
    return (v.foreground if scene.support is not None else scene.eligible(name)) & roi


def _flat_contrast(scene, name, roi=None):
    v, spec = scene.views[name], scene.spec
    if scene.support is None or spec.geometry_mode not in ('planar', 'aperture', 'hybrid'):
        return np.zeros_like(v.valid)
    if v.flat_foreground is None:
        low = scene.height_floor
        flat = scene.eligible(name) & (v.height >= -spec.coplanar_sigma * scene.height_sigma) & (v.height < low)
        if spec.geometry_mode == 'hybrid' and spec.manipulated_targets and scene.held_roi is None:
            flat &= ~scene.manipulator_mask(name)
        if flat.any():
            flat &= _plane_contrast(v, low, spec)
        v.flat_foreground = flat
    return v.flat_foreground.copy() if roi is None else v.flat_foreground & roi


def recovery_pixels(scene, name):
    if scene.support is None:
        return scene.eligible(name)
    mask = foreground_mask(scene, name)
    if scene.spec.geometry_mode in ('planar', 'aperture', 'hybrid'):
        mask |= _flat_contrast(scene, name)
    return mask


def _search_boxes(camera, centers, radii):
    height, width = camera.depth_m.shape
    bounds = np.tile([0, 0, width, height], (len(centers), 1))
    corners = centers[:, None, :] + radii[:, None, None] * BOX_CORNERS
    projector = np.linalg.solve(camera.camera_to_world[:3, :3].T, camera.intrinsics.T)
    projected = (corners - camera.camera_to_world[:3, 3]) @ projector
    divisor = projected[..., -1:]
    bounds[np.all(divisor[..., 0] <= 0., axis=1)] = 0
    bounded = np.all(divisor[..., 0] > 0., axis=1)
    pixels = projected[bounded, :, :2] / divisor[bounded]
    bounds[bounded, :2] = np.clip(np.floor(pixels.min(axis=1)), 0, [width, height])
    bounds[bounded, 2:] = np.clip(np.ceil(pixels.max(axis=1)) + 1, 0, [width, height])
    return bounds


def recovery_support(scene, centers, radii):
    centers, radii = np.asarray(centers, dtype=float), np.asarray(radii, dtype=float)
    supported = np.zeros(len(centers), dtype=bool)
    minimum = min_area_for(scene)
    for name, view in scene.views.items():
        remaining = np.flatnonzero(~supported)
        if not len(remaining):
            break
        mask = recovery_pixels(scene, name)
        x, y, width, height = cv2.boundingRect(mask.view(np.uint8))
        if not width:
            continue
        boxes = _search_boxes(view.camera, centers[remaining], radii[remaining])
        boxes[:, :2] = np.maximum(boxes[:, :2], [x, y])
        boxes[:, 2:] = np.minimum(boxes[:, 2:], [x + width, y + height])
        areas = np.maximum(0, boxes[:, 2:] - boxes[:, :2]).prod(axis=1)
        possible = areas >= minimum
        rows = remaining[possible]
        if areas[possible].sum() > width * height:
            crop = np.s_[y:y + height, x:x + width]
            tree = cKDTree(view.world[crop][mask[crop]])
            supported[rows] = tree.query_ball_point(centers[rows], radii[rows], return_length=True) >= minimum
        else:
            for row, (left, top, right, bottom) in zip(rows, boxes[possible]):
                crop = np.s_[top:bottom, left:right]
                cand = mask[crop]
                if np.count_nonzero(cand) >= minimum:
                    delta = view.world[crop][cand] - centers[row]
                    supported[row] = np.count_nonzero(np.sum(delta * delta, axis=1) <= radii[row] ** 2) >= minimum
    return supported


def _appearance(colors, uniform_hue=None):
    lo, hi = (len(colors) - 1) // 2, len(colors) // 2
    ordered = colors.T.copy(order='C')
    ordered.partition((lo, hi), axis=-1)
    ordered = ordered.T
    rgb = .5 * (ordered[lo].astype(float) + ordered[hi])
    lab = rgb_to_lab_unit(rgb)
    if uniform_hue is None:
        hues = hue_bins(colors[None, :, :])[0]
        hist = np.bincount(hues, minlength=HUE_SECTORS + 1) / len(colors)
    else:
        hist = np.zeros(HUE_SECTORS + 1)
        hist[uniform_hue] = 1.
    return rgb, lab, hist, color_name(rgb)


def _yaw(cloud, fold, pitch, min_area, coplanar_sigma):
    if fold == 'inf':
        return None, False
    top = cloud[cloud[:, 2] >= np.quantile(cloud[:, 2], UPPER_QUARTILE) - pitch]
    xy = (top if len(top) >= min_area else cloud)[:, :2]
    _, (a, b), angle = cv2.minAreaRect(xy.astype(np.float32))
    yaw = np.deg2rad(angle) + (.5 * pi if b > a else 0.)
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    axial = (xy - xy.mean(0)) @ axis
    skew = np.mean(axial ** 3) / max(np.std(axial) ** 3, 1e-27)
    if fold == 1 and skew > 0:
        yaw += pi
    skew_se = sqrt(6.0 / max(len(xy), 1))
    verified = fold == 4 or (abs(a - b) > coplanar_sigma * pitch and (fold == 2 or abs(skew) > coplanar_sigma * skew_se))
    return float(yaw % (2 * pi / fold)), bool(verified)


def _make_measurement(scene, name, mask, source, kind='object', *, x0=0, y0=0, foreground=False,
                      bounds_out=None, valid_pixels=None, geometry=None, uniform_hue=None,
                      contour_xy=None, normal=None, z_top_center=False):
    v, spec = scene.views[name], scene.spec
    coplanar = spec.coplanar_sigma
    cloud_lim = spec.cloud_sample_points
    h, w = mask.shape
    if valid_pixels is None:
        y, x = np.nonzero(mask & v.valid[y0:y0 + h, x0:x0 + w])
        y += y0
        x += x0
    else:
        y, x = valid_pixels
    min_area = min_area_for(scene, v)
    if len(x) < min_area:
        return None
    if geometry is None:
        cloud = v.world[y, x]
        clutter = foreground and spec.manipulated_targets and scene.held_roi is None
        shape = cloud_statistics(cloud, clutter, coplanar_sigma=coplanar, cloud_limit=cloud_lim)
    else:
        cloud, shape = geometry
    center, size, middle_extent, bottom_z, top_z, covariance, bounds = shape
    if spec.geometry_mode in ('volumetric', 'hybrid') and source not in ('planar_surface', 'aperture_rim'):
        if middle_extent < coplanar * v.pixel_pitch:
            return None
        if scene.support is not None and not foreground:
            floor = .5 * scene.height_floor
            if size[2] < floor and fast_quantile_1d(v.height[y, x], 1. - two_sided_tail(coplanar)) < floor:
                return None
    if z_top_center:
        center = np.array([center[0], center[1], top_z], dtype=float)
    rgb, lab, hist, color = _appearance(v.camera.rgb[y, x], uniform_hue)
    box = (int(x.min()), int(y[0]), int(x.max()) + 1, int(y[-1]) + 1)
    pose_dof = pose_dof_of(spec.pose_symmetry)
    yaw, verified = (_yaw(cloud, symmetry_fold_of(spec.pose_symmetry), v.pixel_pitch, min_area, coplanar)
                     if pose_dof == 'planar_se2' else (None, False))
    points = cloud if len(cloud) <= cloud_lim and cloud.dtype == np.float64 else sample(cloud, cloud_lim)
    surface = cloud if len(scene.views) > 1 and len(cloud) > cloud_lim else points
    if bounds_out is not None:
        bounds_out.extend(bounds)
    c_xy = None if contour_xy is None else sample(contour_xy, contour_points_of(spec))
    return Measurement(scene.obs.ref, center, size, covariance, rgb, hist,
                       color, kind, top_z, bottom_z, len(x), points, {name: box},
                       source, lab=lab, contour_xy=c_xy, yaw_rad=yaw,
                       pose_rpy=None if yaw is None else np.array([0., 0., yaw]),
                       pose_dof=pose_dof, pose_verified=verified, normal=normal,
                       view_clouds={name: surface},
                       saturation_ratio=float(1 - hist[-1]), pixel_pitch=v.pixel_pitch)


def _merge_enclosed_depth_parts(view, parts, x, y, h, w, surface_sigma):
    """Rejoin a monochromatic elevated step strictly enclosed inside one surrounding surface."""
    if len(parts) <= 1:
        return parts
    labels = np.zeros((h, w), dtype=np.int32)
    for idx, (part, px, py) in enumerate(parts, 1):
        ph, pw = part.shape
        labels[py - y:py - y + ph, px - x:px - x + pw][part] = idx
    padded = np.pad(labels, 1, mode='constant', constant_values=0)
    lab_crop = view.lab[y:y + h, x:x + w]
    z_map = view.camera.depth_m[y:y + h, x:x + w]
    focal = float(sqrt(view.camera.intrinsics[0, 0] * view.camera.intrinsics[1, 1]))
    parent = list(range(len(parts) + 1))

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for idx in range(1, len(parts) + 1):
        inner = labels == idx
        if not inner.any():
            continue
        nbrs = np.concatenate((padded[:-2, 1:-1][inner], padded[2:, 1:-1][inner],
                               padded[1:-1, :-2][inner], padded[1:-1, 2:][inner]))
        ext = nbrs[nbrs != idx]
        if not ext.size:
            continue
        host = int(ext[0])
        if host <= 0 or not np.all(ext == host):
            continue
        outer = labels == host
        med_in, med_out = np.median(lab_crop[inner], axis=0), np.median(lab_crop[outer], axis=0)
        mad_comb = float(np.linalg.norm(np.maximum(np.median(np.abs(lab_crop[inner] - med_in), axis=0),
                                                   np.median(np.abs(lab_crop[outer] - med_out), axis=0))))
        if float(np.linalg.norm(med_in - med_out)) > max(HUE_SECTOR_STEP, surface_sigma * MAD_TO_SIGMA * mad_comb):
            continue
        z_in, z_out = float(np.median(z_map[inner])), float(np.median(z_map[outer]))
        step = z_out - z_in
        if step <= 0.:
            continue
        hy, hx = np.nonzero(outer)
        outer_span = float(np.hypot(int(hx.max() - hx.min()) + 1, int(hy.max() - hy.min()) + 1)) * (z_out / focal)
        if step + step <= outer_span:
            parent[find(idx)] = find(host)

    groups = defaultdict(list)
    for idx in range(1, len(parts) + 1):
        groups[find(idx)].append(idx)
    if len(groups) == len(parts):
        return parts
    merged = []
    for members in groups.values():
        if len(members) == 1:
            merged.append(parts[members[0] - 1])
        else:
            combined = np.isin(labels, members)
            ys, xs = np.nonzero(combined)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            merged.append((combined[y0:y1, x0:x1], x + x0, y + y0))
    return merged


def _depth_regions(view, region, x, y, min_area, spec, plane_rms):
    """Split a foreground mask into depth-continuous surfaces with grazing-slope preservation."""
    camera = view.camera
    h, w = region.shape
    depth = camera.depth_m[y:y + h, x:x + w]
    valid = region & np.isfinite(depth) & (depth > 0)
    values = depth[valid]
    if not len(values):
        return []
    low = values.min()
    spread = values.max() - low
    min_pitch = low / sqrt(camera.intrinsics[0, 0] * camera.intrinsics[1, 1])
    whole = region if len(values) == np.count_nonzero(region) else valid
    snr = spec.foreground_snr
    surf_sig = spec.surface_depth_sigma
    threshold = depth_jump(snr, plane_rms, min_pitch, surf_sig)
    if spread >= threshold:
        threshold = depth_jump(snr, plane_rms, pixel_pitch(camera, values), surf_sig)
    filled = len(values) == region.size
    if spread < threshold and (filled or cv2.connectedComponents(valid.view(np.uint8), connectivity=4)[0] == 2):
        return [(whole, x, y)]
    horizontal, vertical, dx, dy, step_x, step_y = surface_steps(depth, valid, threshold)
    if (spread >= threshold and np.array_equal(step_x, horizontal) and np.array_equal(step_y, vertical)
            and (filled or cv2.connectedComponents(valid.view(np.uint8), connectivity=4)[0] == 2)):
        return [(whole, x, y)]
    same_x = horizontal[:, :-1] & horizontal[:, 1:] & (abs(dx[:, :-1] - dx[:, 1:]) < threshold)
    same_y = vertical[:-1] & vertical[1:] & (abs(dy[:-1] - dy[1:]) < threshold)
    step_x[:, :-1] |= same_x
    step_x[:, 1:] |= same_x
    step_y[:-1] |= same_y
    step_y[1:] |= same_y
    count, labels = depth_labels(valid, step_x, step_y)
    if count == 1:
        return [(whole, x, y)]
    areas = np.bincount(labels.ravel())
    kept = np.flatnonzero(areas[1:] >= min_area) + 1
    if len(kept) > 1:
        centers = _patch_centers(labels, x, y, camera.depth_m.shape, labeled=True)
        kept = kept[np.bincount(labels[centers], minlength=count + 1)[kept] > 0]
    if not len(kept):
        return []
    box_labels = labels
    if len(kept) != count:
        lookup = np.zeros(count + 1, dtype=labels.dtype)
        lookup[kept] = np.arange(1, len(kept) + 1)
        box_labels = lookup[labels]
    boxes = find_objects(box_labels, max_label=len(kept))
    regions = [(labels[ys, xs] == i, x + xs.start, y + ys.start) for i, (ys, xs) in zip(kept, boxes)]
    return _merge_enclosed_depth_parts(view, regions, x, y, h, w, surf_sig)


def _aperture_rim(view, hole, cloud, spec):
    fit = plane(cloud, tolerance=spec.coplanar_sigma * view.pixel_pitch, trials=MAX_PLANE_TRIALS)
    if fit['inliers'].mean() < spec.min_visible_fraction:
        raise NeedObservation('Visible aperture rim is not a coherent plane')
    x, y, w, h = cv2.boundingRect(hole)
    corners = np.array([[x + 1, y + 1, 1], [x + w - 2, y + 1, 1], [x + w - 2, y + h - 2, 1], [x + 1, y + h - 2, 1]])
    cam = view.camera
    rays = corners @ np.linalg.inv(cam.intrinsics).T @ cam.camera_to_world[:3, :3].T
    origin = cam.camera_to_world[:3, 3]
    normal = fit['normal']
    den = rays @ normal
    if np.any(abs(den) <= MIN_SCALE):
        raise NeedObservation('Aperture rays are parallel to the rim')
    depth = ((fit['center'] - origin) @ normal) / den
    if np.any(depth <= 0):
        raise NeedObservation('Invalid rim intersection')
    corners = origin + depth[:, None] * rays
    return corners.mean(0), normal, fit['rms'], corners


def extract_volumetric_regions(scene, name, mask, source, split_depth=False, *, priors=None,
                               x_offset=0, y_offset=0, depth_parts=None, surface_parts=None,
                               foreground=False, uniform_hue=None):
    out = []
    view = scene.views[name]
    spec = scene.spec
    camera = view.camera
    rms = scene.support['rms'] if scene.support is not None else 0.
    min_area = min_area_for(scene, view)
    prim_min = min_area_for(scene) if surface_parts is not None else min_area
    clutter = foreground and spec.manipulated_targets and scene.held_roi is None
    can_split = bool(priors and len(priors) >= 2 and spec.geometry_mode not in ('planar', 'aperture'))
    min_split = min(p.diameter for p in priors) if can_split else np.inf
    patch_bounds = (x_offset, y_offset, camera.depth_m.shape) if source == 'hsv_segments' else None
    for region, x, y in _components(mask, min_area, patch_bounds=patch_bounds):
        x, y = x + x_offset, y + y_offset
        regions = (_depth_regions(view, region, x, y, min_area, spec, rms)
                   if split_depth else [(region, x, y)])
        reuse = surface_parts is not None and (min_area == prim_min or (len(regions) == 1 and regions[0][0] is region))
        surfaces = [] if reuse else None
        for part, left, top in regions:
            key = left, top, part.shape
            if source != 'depth_clusters' and depth_parts is not None and key in depth_parts:
                pixels, measurements = depth_parts[key]
                if np.array_equal(part, pixels):
                    out.extend(replace(m, source_extractor=source) for m in measurements)
                    continue
            bounds = [] if can_split else None
            indices = geometry = None
            if reuse:
                iy, ix = np.nonzero(part)
                if len(ix) < min_area:
                    continue
                indices = iy + top, ix + left
                cloud = view.world[indices]
                shape = cloud_statistics(cloud, clutter, coplanar_sigma=spec.coplanar_sigma,
                                         cloud_limit=spec.cloud_sample_points)
                geometry = cloud, shape
                if shape[1][2] <= spec.planar_max_thickness_ratio * max(shape[1][0], shape[1][1]):
                    surfaces.append((part, left, top, indices, geometry))
            m = _make_measurement(scene, name, part, source, x0=left, y0=top, foreground=foreground,
                                  bounds_out=bounds, valid_pixels=indices, geometry=geometry, uniform_hue=uniform_hue)
            measurements = []
            if m is not None:
                split = []
                if can_split and diameter(m) >= min_split and m.points >= min_area + min_area:
                    if indices is not None:
                        iy, ix = indices[0] - top, indices[1] - left
                    else:
                        iy, ix = np.nonzero(part & view.valid[top:top + part.shape[0], left:left + part.shape[1]])
                    cloud = m.cloud_sample if len(m.cloud_sample) == m.points else view.world[top + iy, left + ix]
                    check_mid = spec.geometry_mode in ('volumetric', 'hybrid')
                    groups = solve_union_shapes(
                        cloud, priors, view.pixel_pitch, min_area_for(scene), spec=spec, planar=False,
                        bounds=bounds, extent=diameter(m),
                        min_middle=spec.coplanar_sigma * view.pixel_pitch if check_mid else 0.,
                        camera=camera, part_mask=part, origin=(left, top),
                    )
                    for _, _, idx, geom, _ in groups:
                        px, py = ix[idx], iy[idx]
                        l0, t0 = int(px.min()), int(py[0])
                        crop = part[t0:py[-1] + 1, l0:px.max() + 1]
                        sm = _make_measurement(scene, name, crop, source, x0=left + l0, y0=top + t0,
                                               foreground=foreground, valid_pixels=(top + py, left + px),
                                               geometry=geom, uniform_hue=uniform_hue)
                        if sm is None:
                            split = []
                            break
                        split.append(sm)
                measurements = split or [m]
                out.extend(measurements)
            if source == 'depth_clusters' and depth_parts is not None:
                depth_parts[key] = part, measurements
        if surface_parts is not None and (surfaces is None or surfaces):
            surface_parts.append((region, x, y, surfaces))
    return out


def _dist3(a, b) -> float:
    dx = float(a[0]) - float(b[0])
    dy = float(a[1]) - float(b[1])
    dz = float(a[2]) - float(b[2])
    return sqrt(dx * dx + dy * dy + dz * dz)


def _unoccluded_contour_xy(v, contour_pts, occluders, *, occ_dil=None):
    """Retain outer boundary pixels that are not adjacent to elevated/manipulator occluders or FOV edges."""
    vh, vw = v.valid.shape
    cx, cy = contour_pts[:, 0], contour_pts[:, 1]
    interior = (cx > 1) & (cx < vw - 2) & (cy > 1) & (cy < vh - 2)
    if occluders is None and occ_dil is None:
        keep = interior
    else:
        if occ_dil is None:
            occ_dil = cv2.dilate(occluders.view(np.uint8), np.ones((5, 5), np.uint8)).view(bool)
        keep = interior & ~occ_dil[cy, cx]
    if np.count_nonzero(keep) < 3:
        return v.world[cy, cx, :2]
    return v.world[cy[keep], cx[keep], :2]


def _extract_planar_or_aperture(scene, name, mask, *, split_depth=False, priors=None, surface_parts=None):
    """Shape-agnostic planar lamina & topological aperture extractor (disks, squares, polygons unified)."""
    v, spec = scene.views[name], scene.spec
    geom = spec.geometry_mode
    planar = geom in ('planar', 'hybrid')
    clutter = split_depth and geom == 'hybrid' and spec.manipulated_targets and scene.held_roi is None
    arm_mask = scene.manipulator_mask(name) if clutter else None
    pitch = v.pixel_pitch
    min_area = min_area_for(scene)
    view_min_area = min_area_for(scene, v)
    incidence = abs(v.camera.camera_to_world[:3, 2] @ scene.support['normal']) if scene.support is not None else 1.
    out, occluders, occ_dil = [], None, None
    rms = scene.support['rms'] if scene.support is not None else 0.

    if surface_parts is None:
        if arm_mask is not None:
            mask = mask & ~arm_mask
        regions = _components(mask, view_min_area, patch_bounds=(0, 0, v.valid.shape),
                              patch_size=2 if geom == 'planar' else 3)
        if split_depth:
            regions = (p for r, x, y in regions
                       for p in _depth_regions(v, r, x, y, view_min_area, spec, rms))
        parts = ((r, x, y, None, None) for r, x, y in regions)
    else:
        def _iter_retained():
            for region, x, y, sub in surface_parts:
                if arm_mask is not None:
                    h, w = region.shape
                    arm = arm_mask[y:y + h, x:x + w]
                    if np.any(region & arm):
                        region = region & ~arm
                        if np.count_nonzero(region) < min_area:
                            continue
                        sub = None
                if not _patch_centers(region, x, y, v.valid.shape).any():
                    continue
                if sub is None:
                    for p, lx, ty in _depth_regions(v, region, x, y, min_area, spec, rms):
                        yield p, lx, ty, None, None
                else:
                    yield from sub
        parts = _iter_retained()

    normal_sup = scene.support['normal'] if scene.support is not None else np.array([0., 0., 1.])
    for region, x, y, indices, shape_data in parts:
        h, w = region.shape
        if (w - 1) * (h - 1) < min_area:
            continue
        contours, tree = cv2.findContours(region.view(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE, offset=(x, y))
        contour = max(contours, key=cv2.contourArea)
        if len(contour) < min_area:
            continue
        hull_2d = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull_2d)
        if hull_area < min_area:
            continue
        contour_area = cv2.contourArea(contour)
        if planar:
            width, length = sorted(cv2.minAreaRect(hull_2d)[1])
            if width * spec.max_apparent_scale_ratio < incidence * length:
                continue
        if geom == 'aperture':
            holes = [c for c, node in zip(contours, tree[0]) if node[3] >= 0 and cv2.contourArea(c) >= min_area]
            if not holes:
                continue
        if indices is None:
            py, px = np.nonzero(region & v.valid[y:y + h, x:x + w])
            py += y
            px += x
        else:
            py, px = indices
        if len(px) < view_min_area:
            continue

        if geom == 'aperture':
            m = _make_measurement(scene, name, region, 'aperture_rim', valid_pixels=(py, px))
            if m is None:
                continue
            for cont in holes:
                try:
                    center, normal, rms_r, corners = _aperture_rim(v, cont, m.cloud_sample, spec)
                except (NeedObservation, ValueError):
                    continue
                if abs(center[2] - m.top_z) <= spec.coplanar_sigma * pitch:
                    out.append(replace(m, xyz=center, kind='aperture', normal=normal, size=np.ptp(corners, axis=0),
                                       radius_m=float(np.linalg.norm(corners[0] - corners[1]) / 2),
                                       registration_score={'rim_rms_m': rms_r}))
            continue

        cloud, shape = (v.world[py, px], None) if shape_data is None else shape_data
        if shape is None:
            shape = cloud_statistics(cloud, clutter, coplanar_sigma=spec.coplanar_sigma,
                                     cloud_limit=spec.cloud_sample_points)
        size = shape[1]
        _, s_major = planar_principal_extents(cloud, shape[5], coplanar_sigma=spec.coplanar_sigma)
        if size[2] > spec.planar_max_thickness_ratio * s_major:
            continue
        if planar and scene.support is not None and float(np.min(v.height[py, px])) > s_major:
            continue

        contour_pts = contour[:, 0]
        xy = v.world[contour_pts[:, 1], contour_pts[:, 0], :2]

        # 1. Multi-body CSG Union-SDF decomposition for overlapping/touching planar bodies of ANY shape
        if planar and priors and len(priors) >= 2:
            union = solve_union_shapes(cloud, priors, pitch, view_min_area, spec=spec, planar=True,
                                       contour_xy=xy, allow_single=False)
            if union:
                for ck, _, idx, sdata, tmpl in union:
                    m = _make_measurement(scene, name, region, 'planar_surface',
                                          valid_pixels=(py[idx], px[idx]), geometry=sdata,
                                          contour_xy=tmpl, normal=normal_sup, z_top_center=True)
                    if m is not None:
                        out.append(replace(m, xyz=np.r_[ck, m.top_z]))
                continue

        # 2. Single-body partial-occlusion completion via visible-boundary template alignment (K=1)
        left_b, top_b, right_b, bottom_b = x - 2, y - 2, x + w + 2, y + h + 2
        interior = left_b > 0 and top_b > 0 and bottom_b < v.valid.shape[0] and right_b < v.valid.shape[1]
        obstructed = not interior
        if not obstructed:
            if occluders is None:
                occluders = ~v.valid | foreground_mask(scene, name) | scene.manipulator_mask(name)
            obstructed = bool(occluders[top_b:bottom_b, left_b:right_b].any())
        if planar and obstructed and priors:
            if occluders is not None and occ_dil is None:
                occ_dil = cv2.dilate(occluders.view(np.uint8), np.ones((5, 5), np.uint8)).view(bool)
            free_xy = _unoccluded_contour_xy(v, contour_pts, occluders, occ_dil=occ_dil)
            aligned = solve_union_shapes(cloud, priors, pitch, view_min_area, spec=spec, planar=True,
                                         contour_xy=free_xy, allow_single=True)
            if aligned:
                ck, _, _, sdata, tmpl = aligned[0]
                m = _make_measurement(scene, name, region, 'planar_surface', valid_pixels=(py, px),
                                      geometry=sdata, contour_xy=tmpl, normal=normal_sup, z_top_center=True)
                if m is not None:
                    out.append(replace(m, xyz=np.r_[ck, m.top_z]))
                continue

        # 3. Unoccluded general planar lamina (accepts disks, squares, rectangles, polygons uniformly)
        if not obstructed and contour_area < spec.min_visible_fraction * hull_area:
            continue
        centered_contour = xy - shape[0][:2]
        m = _make_measurement(scene, name, region, 'planar_surface', valid_pixels=(py, px),
                              geometry=(cloud, shape), contour_xy=centered_contour,
                              normal=normal_sup, z_top_center=True)
        if m is not None:
            out.append(m)
    return out


def _extract_surfaces(scene, name, roi=None, *, priors=None, surface_parts=None):
    geom = scene.spec.geometry_mode
    v = scene.views[name]
    if geom == 'planar' and surface_parts is None and scene.support is not None:
        band = scene.elevated_band
        floor_min = scene.spec.coplanar_sigma * scene.height_sigma
        floor = min(scene.height_floor, max(floor_min, .5 * band[0])) if band is not None else floor_min
        raised = scene.eligible(name) & (v.height >= floor)
        if band is not None and band[1] is not None:
            raised &= v.height <= band[1]
        if roi is not None:
            raised &= roi
        rows = _extract_planar_or_aperture(scene, name, raised, split_depth=True, priors=priors)
        if band is None and not (roi is not None and rows):
            flat = _flat_contrast(scene, name, roi)
            if flat.any():
                if rows:
                    flat = flat.copy()
                    for m in rows:
                        x0, y0, x1, y1 = m.views[name]
                        flat[y0:y1, x0:x1] &= ~raised[y0:y1, x0:x1]
                if flat.any():
                    rows.extend(_extract_planar_or_aperture(scene, name, flat, priors=priors))
        return rows
    split_depth = geom in ('planar', 'hybrid')
    fg = foreground_mask(scene, name, roi) if surface_parts is None else None
    rows = _extract_planar_or_aperture(scene, name, fg, split_depth=split_depth, priors=priors,
                                       surface_parts=surface_parts)
    if scene.support is not None and geom in ('planar', 'aperture', 'hybrid'):
        rows.extend(_extract_planar_or_aperture(scene, name, _flat_contrast(scene, name, roi), priors=priors))
    return rows


def _chromatic_refinement(depth_rows, hsv_rows):
    """Replace a merged depth surface only when it contains perceptually distinct chromatic bodies."""
    if not hsv_rows:
        return list(depth_rows)
    ux, uy, _ = opponent_chromaticity([r.rgb for r in hsv_rows])
    labs = np.array([r.lab if r.lab is not None else rgb_to_lab_unit(r.rgb) for r in hsv_rows])
    centers = np.array([m.xyz for m in hsv_rows])
    diameters = np.array([diameter(m) for m in hsv_rows])
    used = np.zeros(len(hsv_rows), dtype=bool)
    covered = np.zeros_like(used)
    rows = []
    pair_d = cdist(np.asarray([m.xyz for m in depth_rows]).reshape(-1, 3), centers)
    for m, dists in zip(depth_rows, pair_d):
        overlaps = dists < .5 * np.maximum(diameter(m), diameters)
        covered |= overlaps
        matches = []
        for j in sorted(np.flatnonzero(overlaps & ~used), key=lambda j: hsv_rows[j].points, reverse=True):
            c = hsv_rows[j]
            if all(np.argmax(c.hsv_hist) != np.argmax(hsv_rows[k].hsv_hist)
                   and _dist3(c.xyz, centers[k]) >= .5 * min(diameters[j], diameters[k])
                   and (_dist3(labs[j], labs[k]) >= HUE_SECTOR_STEP
                         or ux[j] * ux[k] + uy[j] * uy[k] <= HUE_HALF_SECTOR_COS)
                   for k in matches):
                matches.append(j)
        if len(matches) < 2:
            rows.append(m)
            used |= overlaps
        else:
            rows.extend(hsv_rows[j] for j in sorted(matches))
            cd = cdist(centers[matches], centers)
            used |= np.any(cd < .5 * np.maximum(diameters[matches, None], diameters), axis=0)
    for j in np.flatnonzero(~(used | covered)):
        if not any(_dist3(hsv_rows[j].xyz, m.xyz) < .5 * max(diameter(hsv_rows[j]), diameter(m)) for m in rows):
            rows.append(hsv_rows[j])
    return rows


def extract_view(scene, name, roi=None, priors=None):
    spec = scene.spec
    if spec.geometry_mode in ('planar', 'aperture'):
        return _extract_surfaces(scene, name, roi, priors=priors)
    depth_parts = {} if spec.appearance_weight > 0. else None
    surface_parts = [] if spec.geometry_mode == 'hybrid' else None
    rows = extract_volumetric_regions(scene, name, foreground_mask(scene, name, roi), 'depth_clusters', True,
                                      priors=priors, depth_parts=depth_parts, surface_parts=surface_parts,
                                      foreground=True)
    if depth_parts is not None:
        v = scene.views[name]
        fg = foreground_mask(scene, name, roi)
        min_area = min_area_for(scene, v)
        for (left, top, (hh, ww)), (part, rlist) in depth_parts.items():
            if len(rlist) == 1 and np.count_nonzero(np.rint(rlist[0].hsv_hist * rlist[0].points) >= min_area) <= 1:
                fg[top:top + hh, left:left + ww] &= ~part
        x0, y0, w, h = cv2.boundingRect(fg.view(np.uint8))
        if w:
            fg_crop = fg[y0:y0 + h, x0:x0 + w]
            bins = hue_bins(v.camera.rgb[y0:y0 + h, x0:x0 + w])
            counts = np.bincount(bins[fg_crop])
            chromatic = [m for k in np.flatnonzero(counts)
                         for m in extract_volumetric_regions(scene, name, fg_crop & (bins == k), 'hsv_segments',
                                                             True, priors=priors, x_offset=x0, y_offset=y0,
                                                             depth_parts=depth_parts, foreground=True, uniform_hue=k)]
            rows = _chromatic_refinement(rows, chromatic)
    if surface_parts is not None:
        for m in _extract_surfaces(scene, name, roi, priors=priors, surface_parts=surface_parts):
            if not any(_dist3(m.xyz, o.xyz) < .5 * max(diameter(m), diameter(o)) for o in rows):
                rows.append(m)
    return rows


def extract_scene(scene, priors=None):
    clean_priors = sanitize_priors(priors, scene.spec) if priors else None
    rows = [m for name in scene.views for m in extract_view(scene, name, priors=clean_priors)]
    return fuse_multiview(rows, scene.spec, scene=scene)


def extract_roi(scene, xyz, radius, *, color=None, model=None, prior=None, recovery=False):
    """Local ROI extraction with optional rigid template ICP registration."""
    surfaces = scene.spec.geometry_mode in ('aperture', 'planar', 'hybrid')
    rows = []
    for name, v in scene.views.items():
        box, = _search_boxes(v.camera, np.asarray([xyz]), np.asarray([radius]))
        x, y, right, bottom = box
        if right <= x or bottom <= y:
            continue
        if surfaces:
            if not recovery_pixels(scene, name)[y:bottom, x:right].any():
                continue
            cands = [m for m in extract_view(scene, name, bbox_mask(v.camera, box))
                     if _dist3(m.xyz, xyz) <= radius]
        else:
            crop = np.s_[y:bottom, x:right]
            elig = foreground_mask(scene, name) if scene.support is not None else scene.eligible(name)
            within = np.sum((v.world[crop] - xyz) ** 2, axis=2) <= radius * radius
            cands = extract_volumetric_regions(scene, name, elig[crop] & within, 'depth_clusters', True,
                                               x_offset=x, y_offset=y, foreground=True)
        rows.extend(m for m in cands if color is None or m.color == color)
    fused = fuse_multiview(rows, scene.spec)
    if model is None:
        return fused
    return [r for m in fused if (r := register_measurement(m, model, scene.spec, prior, recovery)) is not None]
