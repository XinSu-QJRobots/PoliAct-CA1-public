"""Public TargetSeed grounding, candidate binding and deferred multi-frame disambiguation."""
from dataclasses import replace
from math import log, sqrt
import numpy as np
from scipy.spatial.distance import cdist

from ...contracts import Detection, NeedObservation
from ...perception.geometry import bbox_mask, project
from .perception import (extract_roi, extract_scene, extract_view, extract_volumetric_regions,
                         foreground_mask, min_area_for)
from .scene import depth_tolerance
from .shapes import reference_model, sampled_view, touches_camera_edge, unique_unclipped_host
from .types import diameter


class CompetingMeasurements(NeedObservation):
    def __init__(self, rows):
        super().__init__(f'Seed has {len(rows)} competing measured components')
        self.rows = rows


def _seed_region(scene, name, box, mask):
    if name is None and len(scene.views) == 1:
        name = next(iter(scene.views))
    if name not in scene.views:
        raise NeedObservation('Seed camera unavailable')
    cam = scene.views[name].camera
    region = bbox_mask(cam, box) if box is not None else np.ones(cam.depth_m.shape, bool)
    if mask is not None:
        if np.shape(mask) != region.shape:
            raise ValueError('Seed mask shape mismatch')
        region &= np.asarray(mask, bool)
    return name, region


def _projects_to_seed(camera, xyz, box, mask):
    (u, v), = project(camera, xyz)[0]
    h, w = camera.depth_m.shape
    if not (0 <= u < w and 0 <= v < h):
        return False
    if mask is not None:
        return bool(mask[int(v), int(u)])
    x0, y0, x1, y1 = box
    return x0 <= u < x1 and y0 <= v < y1


def _seed_selection(scene, seed):
    box, mask, name = seed.bbox, seed.mask, seed.camera
    if seed.detection is not None:
        d = seed.detection
        if not isinstance(d, Detection) or d.ref != scene.obs.ref or not d.views:
            raise NeedObservation('Seed detection requires current RGB-D view evidence')
        name = name or next(iter(d.views))
        box = d.views.get(name)
        if box is None:
            raise NeedObservation('Detection lacks selected view')
    return name, box, mask


def _is_seed_glint(m, dominant, pitch, spec):
    return (m.points < .5 * dominant.points
            and float(np.min(m.size)) < depth_tolerance(pitch, spec.surface_depth_sigma) + spec.coplanar_sigma * pitch
            and float(np.linalg.norm(m.xyz - dominant.xyz)) < .5 * diameter(dominant))


def _seed_components(scene, name, region, rows, *, unclipped=None):
    spec = scene.spec
    coplanar = spec.coplanar_sigma
    max_ratio = spec.max_apparent_scale_ratio
    reg_area = int(np.count_nonzero(region))
    bounded = 0 < reg_area < region.size
    pitch = scene.pixel_pitch

    def effective_box(m):
        if name not in m.views:
            return None
        x, y, right, bottom = m.views[name]
        if unclipped and bounded and len(m.cloud_sample):
            if not region[max(0, y - 1):bottom + 1, max(0, x - 1):right + 1].all():
                m_area = max(1, (right - x) * (bottom - y))
                best_box, best_area = (x, y, right, bottom), m_area
                for fc in unclipped:
                    if name not in fc.views or not len(fc.cloud_sample):
                        continue
                    fx0, fy0, fx1, fy1 = fc.views[name]
                    fa = (fx1 - fx0) * (fy1 - fy0)
                    if fa <= best_area:
                        continue
                    ix, iy = min(right, fx1) - max(x, fx0), min(bottom, fy1) - max(y, fy0)
                    if (ix > 0 and iy > 0 and ix * iy >= .5 * m_area
                            and float(cdist(m.cloud_sample, fc.cloud_sample).min())
                            <= max(coplanar * pitch, spec.centroid_jitter_ratio * diameter(fc))):
                        best_box, best_area = (fx0, fy0, fx1, fy1), fa
                return best_box
        return x, y, right, bottom

    boxes = {id(m): effective_box(m) for m in rows}

    def support(m):
        box = boxes[id(m)]
        if box is None:
            return 0., 0., 0, 0
        x, y, right, bottom = box
        inter = int(np.count_nonzero(region[y:bottom, x:right]))
        box_area = max(1, (right - x) * (bottom - y))
        return inter / max(1, box_area + reg_area - inter), inter / box_area, inter, box_area

    ranked = (sorted(rows, key=lambda m: (support(m)[0], m.points), reverse=True) if bounded
              else sorted(rows, key=lambda m: m.points, reverse=True))
    dominant, *others = ranked
    dom_iou, dom_in, _, _ = support(dominant)
    size = diameter(dominant)
    kept = [dominant]
    for m in others:
        if any(float(np.linalg.norm(m.xyz - o.xyz)) <= coplanar * pitch for o in kept) or _is_seed_glint(m, dominant, pitch, spec):
            continue
        m_iou, _, m_inter, m_box = support(m)
        if bounded and dom_in >= .5 and m_inter > 0 and m_box > max_ratio * reg_area and .5 * dom_iou > m_iou:
            continue
        if m.points * max_ratio < dominant.points and diameter(m) < .5 * size and name in m.views:
            x, y, right, bottom = m.views[name]
            if not region[max(0, y - 1):bottom + 1, max(0, x - 1):right + 1].all():
                continue
            if name in dominant.views:
                x0, y0, x1, y1 = dominant.views[name]
                if max(x, x0) < min(right, x1) and max(y, y0) < min(bottom, y1):
                    continue
        kept.append(m)
    return kept


def extract_seed(scene, seed, candidates=None, *, tracks=None):
    """Ground a public TargetSeed to a unique rigid-body Measurement and ReferenceModel."""
    if seed.track_id is not None:
        m = tracks.get(seed.track_id) if tracks is not None else None
        if m is None:
            raise NeedObservation('Source track absent at seed frame')
        return m, reference_model(m, scene)

    spec = scene.spec
    coplanar = spec.coplanar_sigma
    surf_sig = spec.surface_depth_sigma

    def matches_color(m):
        return seed.color_hint is None or m.color == seed.color_hint

    fused = [m for m in (candidates if candidates is not None else extract_scene(scene)) if matches_color(m)]
    rows = fused
    name, box, mask = _seed_selection(scene, seed)
    if box is not None or mask is not None:
        name, region = _seed_region(scene, name, box, mask)
        cam = scene.views[name].camera
        seed_mask = region if mask is not None else None
        rows = [m for m in extract_view(scene, name, region) if matches_color(m)]
        if not rows:
            rows = [m for m in fused if _projects_to_seed(cam, m.xyz, box, seed_mask)]
        if not rows and np.count_nonzero(foreground_mask(scene, name, region)) >= min_area_for(scene):
            rows = [m for m in extract_volumetric_regions(scene, name, foreground_mask(scene, name, region),
                                                          'depth_clusters', True, foreground=True)
                    if matches_color(m)]
        if not rows and candidates is not None:
            view = scene.views[name]
            hh, ww = view.valid.shape
            ys, xs = np.nonzero(region)
            if len(xs) and (xs.min() <= 1 or ys.min() <= 1 or xs.max() >= ww - 2 or ys.max() >= hh - 2):
                fg = region & view.valid & foreground_mask(scene, name, region)
                fg = fg if fg.any() else (region & view.valid)
                if fg.any():
                    p_med = np.median(view.world[fg], axis=0)
                    hosts = [c for c in fused if name not in c.views and not touches_camera_edge(c, scene.obs)
                             and float(np.linalg.norm(p_med - c.xyz))
                             <= .5 * diameter(c) + depth_tolerance(max(view.pixel_pitch, c.pixel_pitch), surf_sig)]
                    if len(hosts) == 1:
                        rows = hosts
        if len(rows) > 1:
            rows = _seed_components(scene, name, region, rows, unclipped=fused if candidates is not None else None)
        if len(rows) > 1 and candidates is not None:
            pitch = scene.pixel_pitch
            fused_hits = [m for m in fused if _projects_to_seed(cam, m.xyz, box, seed_mask)
                          or any(float(np.linalg.norm(m.xyz - r.xyz)) < .5 * max(diameter(m), diameter(r)) + coplanar * pitch for r in rows)]
            if len(fused_hits) > 1:
                fused_hits = _seed_components(scene, name, region, fused_hits)
            if len(fused_hits) == 1:
                body, = fused_hits
                if all(float(np.linalg.norm(r.xyz - body.xyz)) < .5 * diameter(body) + coplanar * pitch for r in rows):
                    rows = fused_hits
    elif seed.world_xyz is not None:
        xyz = np.asarray(seed.world_xyz)
        radius = seed.radius_m
        if radius is None:
            radius = float(np.median([diameter(m) for m in rows])) if rows else depth_tolerance(scene.pixel_pitch, surf_sig)
        rows = [m for m in rows if float(np.linalg.norm(m.xyz - xyz)) <= radius]
        if not rows and radius > 0:
            rows = extract_roi(scene, xyz, radius, color=seed.color_hint)
    if len(rows) > 1:
        raise CompetingMeasurements(rows)
    if not rows:
        raise NeedObservation('No measured seed component')
    m = sampled_view(rows[0], spec.cloud_sample_points) if len(rows[0].views) == 1 else rows[0]
    return replace(m, target_hint=seed.seed_id), reference_model(m, scene)


def bind_seed_to_candidates(scene, seed, candidates, measured):
    """Map a grounded seed measurement onto the current frame's candidate indices."""
    spec = scene.spec
    coplanar = spec.coplanar_sigma
    single_scale = sqrt(spec.max_apparent_scale_ratio)
    pitch = scene.pixel_pitch
    d = diameter(measured)
    hits = [i for i, c in enumerate(candidates)
            if c.kind == measured.kind and float(np.linalg.norm(c.xyz - measured.xyz)) < .5 * d + coplanar * pitch
            and (d / single_scale) <= diameter(c) <= (single_scale * d)]
    if len(hits) > 1:
        dom = max(hits, key=lambda i: candidates[i].points)
        hits = [i for i in hits if i == dom or not _is_seed_glint(candidates[i], candidates[dom], pitch, spec)]
    if len(hits) == 1:
        return hits
    name, box, mask = _seed_selection(scene, seed)
    cropped = box is not None or mask is not None
    region = _seed_region(scene, name, box, mask)[1] if cropped else None
    choices = [candidates[i] for i in hits]
    if not choices and (cropped or seed.world_xyz is not None):
        cam = scene.views[name].camera if cropped else None
        seed_mask = region if mask is not None else None
        for c in candidates:
            if c.kind != measured.kind or (seed.color_hint is not None and c.color != seed.color_hint):
                continue
            if cropped:
                ov_view = any(
                    vname in c.views and max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])
                    for vname, a in measured.views.items() for b in (c.views.get(vname),) if b is not None
                )
                if not (ov_view or _projects_to_seed(cam, c.xyz, box, seed_mask)):
                    continue
            reach = .5 * max(d, diameter(c)) + coplanar * pitch
            close = float(np.linalg.norm(c.xyz - measured.xyz)) <= reach
            if not close and len(measured.cloud_sample) and len(c.cloud_sample):
                close = float(c.surface_tree().query(measured.cloud_sample)[0].min()) <= coplanar * pitch
            if close:
                choices.append(c)
    if cropped and len(choices) > 1:
        choices = _seed_components(scene, name, region, choices)
    if len(choices) > 1:
        raise CompetingMeasurements(choices)
    if choices:
        return [candidates.index(choices[0])]
    if seed.bbox is not None:
        host = unique_unclipped_host(scene, measured, candidates, color_hint=seed.color_hint, check_surface=True)
        if host is not None:
            return [host]
    return []


def seed_fallback_anchor(scene, seed):
    """Compute a 3D median anchor for a seed whose bbox/mask initially yielded no extracted component."""
    if seed.bbox is None and seed.mask is None:
        return None
    try:
        name, box, mask = _seed_selection(scene, seed)
        name, region = _seed_region(scene, name, box, mask)
        v = scene.views[name]
        fg = region & v.valid & foreground_mask(scene, name, region)
        fg = fg if fg.any() else (region & view_valid_fallback(v))
        if fg.any():
            return np.median(v.world[fg], axis=0), name
    except (ValueError, NeedObservation):
        pass
    return None


def view_valid_fallback(view):
    return view.valid


def resolve_competing_seed_node(scene, seed, frame, unclaimed, tracklets):
    """Pick a uniquely dominant candidate among competing seed nodes via 2D IoU or tracklet persistence."""
    if seed.bbox is None and seed.mask is None:
        return None
    try:
        vname, box, mask = _seed_selection(scene, seed)
        vname, region = _seed_region(scene, vname, box, mask)
    except (ValueError, NeedObservation):
        return None
    reg_area = int(np.count_nonzero(region))
    scored = []
    for n in unclaimed:
        m = next((c for cn, c in zip(frame.nodes, frame.candidates) if cn == n), tracklets[n].samples[0][1])
        if vname in m.views:
            x0, y0, x1, y1 = m.views[vname]
            inter = int(np.count_nonzero(region[y0:y1, x0:x1]))
            barea = max(1, (x1 - x0) * (y1 - y0))
            iou = inter / max(1, barea + reg_area - inter)
            in_f = inter / barea
            scored.append((iou, in_f, len(tracklets[n].samples), n, m))
    scored.sort(reverse=True)
    if (len(scored) >= 2 and scored[0][0] >= .5 and scored[0][1] >= .5
            and scored[1][0] <= .5 * scored[0][0]):
        return scored[0][3], scored[0][4]
    ranked = sorted(((len(tracklets[n].samples), n) for n in unclaimed), reverse=True)
    purity = scene.spec.tracklet_purity_margin
    if len(ranked) >= 2 and ranked[0][0] >= 2 and log(ranked[0][0] / max(1, ranked[1][0])) >= max(purity, 1e-6):
        n = ranked[0][1]
        return n, tracklets[n].samples[0][1]
    return None


def compatible_seed_kind(cand_kind, seed_kind):
    """Solid/planar measurements carry uniform kind='object' and match any non-aperture semantic seed kind."""
    return cand_kind == seed_kind or (cand_kind == 'object' and seed_kind != 'aperture')
