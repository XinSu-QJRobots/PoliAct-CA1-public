"""Calibrated sparse bidirectional 3D rigid optical flow with static-patch shortcut."""
from functools import lru_cache
from itertools import combinations
import cv2
from cv2 import calcOpticalFlowPyrLK as _native_lk
import numpy as np
from scipy.spatial.distance import cdist

from .scene import depth_tolerance, fast_median_1d
from .types import diameter

FLOW_FEATURE_CAP = 36
FLOW_WINDOW_CAP = 32
FLOW_PYRAMID_LEVELS = 2
FLOW_BORDER_PX = 3
MIN_FLOW_INLIERS = 3
CORNER_QUALITY = 1e-3


@lru_cache(maxsize=1)
def _lk_accepts_pyramids():
    img = np.zeros((FLOW_WINDOW_CAP, FLOW_WINDOW_CAP), dtype=np.uint8)
    win = (3, 3)
    pyr = cv2.buildOpticalFlowPyramid(img, win, FLOW_PYRAMID_LEVELS)[1]
    try:
        _native_lk(pyr, pyr, np.zeros((1, 1, 2), dtype=np.float32), None, winSize=win, maxLevel=FLOW_PYRAMID_LEVELS)
        return True
    except cv2.error:
        return False


def _flow_image(view, width):
    if not _lk_accepts_pyramids():
        return view.gray
    if view.flow_pyramids is None:
        view.flow_pyramids = {}
    if width not in view.flow_pyramids:
        view.flow_pyramids[width] = cv2.buildOpticalFlowPyramid(view.gray, (width, width), FLOW_PYRAMID_LEVELS)[1]
    return view.flow_pyramids[width]


def _median_xyz(rows):
    if len(rows) == 1:
        return np.asarray(rows[0]) + 0.
    lo, hi = (len(rows) - 1) // 2, len(rows) // 2
    ordered = np.partition(rows, (lo, hi), axis=0)
    return ordered[hi] + 0. if lo == hi else .5 * (ordered[lo] + ordered[hi])


def _static_patch(previous, current, name, old, new):
    a, b = previous.views.get(name), current.views.get(name)
    if (a is None or b is None or a.valid.shape != b.valid.shape
            or max(abs(x - y) for x, y in zip(old, new)) > 1
            or not np.array_equal(a.camera.camera_to_world, b.camera.camera_to_world)
            or not np.array_equal(a.camera.intrinsics, b.camera.intrinsics)):
        return False
    x, y, right, bottom = max(old[0], new[0]), max(old[1], new[1]), min(old[2], new[2]), min(old[3], new[3])
    crop = np.s_[y:bottom, x:right]
    valid = b.valid[crop]
    if not valid.any() or not np.array_equal(a.valid[crop], valid):
        return False
    spec = current.spec
    read_noise = spec.coplanar_sigma * spec.surface_depth_sigma
    prior, now = a.camera.rgb[crop], b.camera.rgb[crop]
    delta = cv2.absdiff(prior, now)
    complete = valid.all()
    if (delta if complete else delta[valid]).any():
        vals = cv2.cvtColor(delta, cv2.COLOR_RGB2GRAY)
        vals = vals.ravel() if complete else vals[valid]
        if vals.mean() > read_noise or np.count_nonzero(vals <= spec.coplanar_sigma * read_noise) < .5 * vals.size:
            return False
    old_r, new_r = a.camera.depth_m[crop], b.camera.depth_m[crop]
    if not complete:
        old_r, new_r = old_r[valid], new_r[valid]
    return cv2.norm(old_r, new_r, cv2.NORM_INF) <= b.pixel_pitch


def _view_flow(name, a, b, candidates, dt, coplanar_sigma):
    batches, slices, spans = [], [], []
    offset = 0
    h, w = b.valid.shape
    for i, m in enumerate(candidates):
        if name not in m.views:
            continue
        x0, y0, x1, y1 = m.views[name]
        crop = np.s_[y0:y1, x0:x1]
        valid = b.valid[crop]
        if np.count_nonzero(valid) < MIN_FLOW_INLIERS:
            continue
        delta = b.world[crop] - m.xyz
        radius = m.radius_m if m.radius_m is not None else .5 * diameter(m) + coplanar_sigma * b.pixel_pitch
        mask = valid & (np.sum(delta * delta, axis=2) < radius * radius)
        pad = FLOW_BORDER_PX
        left, top, right, bottom = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        sub_mask = np.zeros((bottom - top, right - left), dtype=np.uint8)
        sub_mask[y0 - top:y1 - top, x0 - left:x1 - left] = mask
        pts = cv2.goodFeaturesToTrack(b.gray[top:bottom, left:right], FLOW_FEATURE_CAP, CORNER_QUALITY, 2, mask=sub_mask)
        if pts is not None and len(pts) >= MIN_FLOW_INLIERS:
            batches.append(pts + np.array([left, top], dtype=np.float32))
            slices.append((i, slice(offset, offset + len(pts))))
            spans.append(max(x1 - x0, y1 - y0))
            offset += len(pts)
    if not batches:
        return
    pts = np.concatenate(batches)
    width = 2 * int(np.clip(np.median(spans) / 2, 1, FLOW_WINDOW_CAP // 2 - 1)) + 1
    padding = width << FLOW_PYRAMID_LEVELS
    stride = 1 << FLOW_PYRAMID_LEVELS
    locs = pts[:, 0]
    corner = np.maximum(0, stride * ((np.floor(locs.min(axis=0)).astype(int) - padding) // stride))
    stop = np.minimum([w, h], np.ceil(locs.max(axis=0)).astype(int) + padding + 1)
    origin = 0
    if int(np.prod(stop - corner)) * 2 < w * h:
        crop = np.s_[corner[1]:stop[1], corner[0]:stop[0]]
        origin = corner
        pts -= corner.astype(pts.dtype)
        before, after = a.gray[crop], b.gray[crop]
        if _lk_accepts_pyramids():
            before, after = (cv2.buildOpticalFlowPyramid(im, (width, width), FLOW_PYRAMID_LEVELS)[1] for im in (before, after))
    else:
        before, after = _flow_image(a, width), _flow_image(b, width)
    old, ok, _ = cv2.calcOpticalFlowPyrLK(after, before, pts, None, winSize=(width, width), maxLevel=FLOW_PYRAMID_LEVELS)
    if old is None:
        return
    finite = ok.ravel().astype(bool) & np.isfinite(old[:, 0]).all(axis=1)
    rounded = np.rint(old[:, 0])
    fwd = finite & ((rounded >= -origin) & (rounded < np.array([w, h]) - origin)).all(axis=1)
    q = np.zeros((len(pts), 2), dtype=np.intp)
    q[fwd] = rounded[fwd].astype(np.intp) + origin
    fwd[fwd] = a.valid[q[fwd, 1], q[fwd, 0]]
    for _, part in slices:
        if np.count_nonzero(fwd[part]) < MIN_FLOW_INLIERS:
            fwd[part] = False
    if not fwd.any():
        return
    ret, back, _ = cv2.calcOpticalFlowPyrLK(before, after, old[fwd], None, winSize=(width, width), maxLevel=FLOW_PYRAMID_LEVELS)
    if ret is None:
        return
    good = np.zeros_like(fwd)
    good[fwd] = back.ravel().astype(bool) & (np.linalg.norm(ret[:, 0] - pts[fwd, 0], axis=1) < 1.)
    px, qx = np.rint(pts[good, 0]).astype(np.intp) + origin, q[good]
    vels = (b.world[px[:, 1], px[:, 0]] - a.world[qx[:, 1], qx[:, 0]]) / dt
    ends = np.cumsum(good)[[part.stop - 1 for _, part in slices]]
    start = 0
    for (i, _), end in zip(slices, ends):
        grp, pix = vels[start:end], qx[start:end]
        start = end
        if len(grp) < MIN_FLOW_INLIERS:
            continue
        med = _median_xyz(grp)
        res = np.linalg.norm(grp - med, axis=1)
        keep = res <= coplanar_sigma * max(a.pixel_pitch, b.pixel_pitch) / dt
        if keep.sum() >= max(MIN_FLOW_INLIERS, .5 * len(grp)):
            yield i, med, pix[keep], fast_median_1d(res[keep])


def compute_rgbd_flow(previous, current, before, after):
    """Sparse bidirectional LK with calibrated static shortcut and 3D rigid consistency."""
    if previous.obs.ref.key[:3] != current.obs.ref.key[:3]:
        return
    dt = current.obs.ref.time_s - previous.obs.ref.time_s
    if dt <= 0 or current.obs.ref.index != previous.obs.ref.index + 1 or not before or not after:
        return
    spec = current.spec
    coplanar_sigma = spec.coplanar_sigma
    dists = cdist([m.xyz for m in after], [m.xyz for m in before])
    sizes = np.array([diameter(m) for m in after])[:, None] + [diameter(m) for m in before]
    pitch = current.pixel_pitch
    near = dists <= pitch
    close = dists <= .5 * sizes + coplanar_sigma * pitch
    iso = (near.sum(1) == 1)[:, None] & (near.sum(0) == 1) & (close.sum(1) == 1)[:, None] & (close.sum(0) == 1)
    stationary, claims = {}, {}
    pad = FLOW_BORDER_PX
    for i, j in zip(*np.nonzero(iso & near)):
        m, prior = after[i], before[j]
        if not m.views or m.views.keys() != prior.views.keys():
            continue
        nbrs = (o for rows, idx in ((before, j), (after, i)) for k, o in enumerate(rows) if k != idx)
        if any(x0 - pad < u1 and u0 < x1 + pad and y0 - pad < t1 and t0 < y1 + pad
               for o in nbrs for n, (x0, y0, x1, y1) in m.views.items() if n in o.views
               for u0, t0, u1, t1 in (o.views[n],)):
            continue
        if any(_static_patch(previous, current, n, prior.views[n], box) for n, box in m.views.items()):
            stationary[i] = j
            claims[j] = [(m, None, 0.)]
    moving = [m for i, m in enumerate(after) if i not in stationary]
    flows = [[] for _ in moving]
    for name, b in current.views.items():
        a = previous.views.get(name)
        if moving and a is not None and a.valid.shape == b.valid.shape:
            for i, vel, pix, res in _view_flow(name, a, b, moving, dt, coplanar_sigma):
                flows[i].append((vel, name, pix, res))
    prior_boxes = {}
    surf_tol = depth_tolerance(pitch, spec.surface_depth_sigma)
    for m, flist in zip(moving, flows):
        if not flist:
            continue
        ests, cams, pix_list, ress = zip(*flist)
        med = _median_xyz(ests)
        if np.max(np.linalg.norm(ests - med, axis=1)) > surf_tol / dt:
            continue
        sources = set()
        for name, pixels in zip(cams, pix_list):
            if name not in prior_boxes:
                idxs = [j for j, p in enumerate(before) if name in p.views]
                boxes = np.array([before[j].views[name] for j in idxs], dtype=int).reshape(-1, 4)
                prior_boxes[name] = np.array(idxs, dtype=np.intp), boxes
            idxs, boxes = prior_boxes[name]
            lo, hi = pixels.min(axis=0), pixels.max(axis=0)
            ov = (boxes[:, 0] <= hi[0]) & (lo[0] < boxes[:, 2]) & (boxes[:, 1] <= hi[1]) & (lo[1] < boxes[:, 3])
            if ov.any():
                x0, y0, x1, y1 = boxes[ov].T[:, :, None]
                px, py = pixels.T
                inside = (x0 <= px) & (px < x1) & (y0 <= py) & (py < y1)
                sources.update(idxs[ov][inside.sum(axis=1) >= max(MIN_FLOW_INLIERS, .5 * len(pixels))].tolist())
        if len(sources) > 1:
            cands = [j for j in sorted(sources) if len(before[j].cloud_sample)]
            if len(cands) >= 2 and all(float(np.linalg.norm(before[a].xyz - before[b].xyz)) > coplanar_sigma * pitch
                                       for a, b in combinations(cands, 2)):
                pts = np.concatenate([previous.views[n].world[p[:, 1], p[:, 0]]
                                      for n, p in zip(cams, pix_list) if n in previous.views])
                dmat = np.stack([before[j].surface_tree().query(pts)[0] for j in cands])
                own = dmat.argmin(axis=0)
                d1, d2 = np.partition(dmat, 1, axis=0)[:2]
                uniq = (d1 <= surf_tol) & (d2 > d1 + coplanar_sigma * pitch)
                cnts = np.bincount(own[uniq], minlength=len(cands))
                supp = np.flatnonzero(cnts >= MIN_FLOW_INLIERS)
                if len(supp) == 1 and cnts[supp[0]] >= .5 * len(pts):
                    sources = {cands[supp[0]]}
        if len(sources) == 1:
            claims.setdefault(sources.pop(), []).append((m, med, max(ress)))
    for j, matches in claims.items():
        if len(matches) == 1:
            m, vel, res = matches[0]
            if vel is not None:
                prior = before[j]
                if float(np.linalg.norm(vel * dt - (m.xyz - prior.xyz))) > surf_tol + .5 * abs(diameter(m) - diameter(prior)):
                    continue
            m.flow_prev_index = j
            m.flow_velocity_m_s, m.flow_residual_m_s = vel, res
