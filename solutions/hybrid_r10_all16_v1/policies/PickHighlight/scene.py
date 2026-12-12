"""Scene perception, instruction parsing, button localization, and highlight detection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from poliact.contracts import Camera, Detection, Observation
from poliact.perception import Perception

from .spec import PolicyConfig


@dataclass(frozen=True)
class TaskIntent:
    """Parsed semantic intent from an open-phrasing task instruction."""

    press_start: bool = True
    press_stop: bool = True
    pick_highlighted: bool = True
    raw_goal: str = ""


def parse_instruction(goal: str | None) -> TaskIntent:
    """Parse task intent robustly across paraphrases, clause orderings, and exclusion clauses."""
    text = (goal or "").strip()
    if not text:
        return TaskIntent(raw_goal="")
    low = re.sub(r"\s+", " ", text.lower())

    press_verb = r"(?:press(?:ing|ed)?|push(?:ing|ed)?|hit(?:ting)?|tap(?:ping|ped)?|click(?:ing|ed)?|depress(?:ing|ed)?)"
    btn_noun = r"(?:button|switch|pad|trigger|key)"
    pick_verb = r"(?:pick(?:ing|ed)?|lift(?:ing|ed)?|grasp(?:ing|ed)?|grab(?:bing|bed)?|collect(?:ing|ed)?|select(?:ing|ed)?)"
    excl_noun = r"(?:other|non[- ]?highlight\w*|unhighlight\w*|unmarked|wrong|distractor\w*|remaining|incorrect|unlit|plain)"
    neg_word = r"(?:no|not|never|don't|do\s+not|without|skip(?:ping)?|avoid(?:ing)?)"

    # Detect conjoined paired-press expressions BEFORE splitting on "and"
    # (e.g., "press the button before and after picking...", "press the button to start and stop").
    paired_press_phrase = bool(
        re.search(
            rf"\b{press_verb}\b[^.;,]{{0,45}}\b("
            r"before\s+and\s+after|start\s+and\s+stop|begin\s+and\s+end|beginning\s+and\s+end|first\s+and\s+last"
            r")\b",
            low,
        )
        or re.search(
            rf"\b(before\s+and\s+after|start\s+and\s+stop|begin\s+and\s+end|first\s+and\s+last)\b[^.;,]{{0,35}}\b{press_verb}\b",
            low,
        )
    )

    clauses = [c.strip() for c in re.split(r"[,;.]|\band\b|\bthen\b|\bbut\b", low) if c.strip()]

    # Clause-scoped button press intent: distinguish positive presses, temporal delays ("do not press until..."),
    # incidental collision warnings ("without bumping the button"), and true button prohibitions.
    positive_press_clauses = 0
    prohibitive_btn_press = False
    has_start_press = paired_press_phrase
    has_stop_press = paired_press_phrase

    for idx, cl in enumerate(clauses):
        has_btn = bool(re.search(rf"\b{btn_noun}\b", cl))
        has_press = bool(re.search(rf"\b{press_verb}\b", cl))
        if not (has_btn or has_press):
            continue

        # Temporal ordering delay like "do not press the button until all highlighted cubes are picked"
        # means DO press AFTER picking (stop press), NOT never press!
        is_until_delay = bool(
            re.search(rf"\b{neg_word}\b[^.;,]{{0,24}}\b{press_verb}\b[^.;,]{{0,32}}\b(until|before|while)\b", cl)
        )
        if is_until_delay:
            has_stop_press = True
            continue

        # Incidental contact avoidance ("without bumping the button") is not a press prohibition.
        is_bump_warning = bool(
            re.search(rf"\b{neg_word}\b[^.;,]{{0,20}}\b(bump(?:ing)?|knock(?:ing)?|touch(?:ing)?|disturb(?:ing)?)\b[^.;,]{{0,24}}\b{btn_noun}\b", cl)
        )
        if is_bump_warning and not has_press:
            continue

        is_neg_press = bool(
            re.search(rf"\b{neg_word}\b[^.;,]{{0,24}}\b({press_verb}\b[^.;,]{{0,24}}\b{btn_noun}|{btn_noun})\b", cl)
        )
        if is_neg_press and not re.search(rf"\b(first|start|begin|finally|finish|stop|again|twice)\b", cl):
            prohibitive_btn_press = True
            continue

        if has_press:
            positive_press_clauses += 1
            if re.search(r"\b(first|begin|start|initially|before|once\s+before)\b", cl) or (
                idx == 0 and len(clauses) >= 2 and not re.search(r"\b(finally|last|end|finish|stop|after|again)\b", cl)
            ):
                has_start_press = True
            if re.search(r"\b(finally|last|end|finish|stop|after|again|to\s+(stop|end|finish|complete))\b", cl) or (
                idx == len(clauses) - 1 and len(clauses) >= 2 and not re.search(r"\b(first|begin|start|initially)\b", cl)
            ):
                has_stop_press = True
            if re.search(r"\b(twice|two\s+times|both)\b", cl):
                has_start_press = True
                has_stop_press = True

    mentions_button = bool(re.search(rf"\b{btn_noun}\b", low))
    if prohibitive_btn_press and positive_press_clauses == 0 and not (has_start_press or has_stop_press):
        press_start = False
        press_stop = False
    elif mentions_button:
        if positive_press_clauses >= 2 or (has_start_press and has_stop_press):
            press_start = True
            press_stop = True
        elif has_start_press or has_stop_press:
            press_start = has_start_press
            press_stop = has_stop_press
        else:
            press_start = True
            press_stop = True
    else:
        press_start = True
        press_stop = True

    # Clause-scoped pick intent: exclusion clauses like "do not pick the other blocks" or
    # "avoid picking non-highlighted cubes" reinforce target picking and must NEVER disable picking!
    has_positive_pick = False
    negates_target_pick = False
    for cl in clauses:
        if not re.search(rf"\b{pick_verb}\b", cl):
            continue
        is_neg_cl = bool(re.search(rf"\b{neg_word}\b[^.;,]{{0,24}}\b{pick_verb}\b", cl))
        if is_neg_cl:
            # Check whether negation applies to distractors/other blocks vs highlighted targets.
            if re.search(rf"\b{excl_noun}\b", cl):
                continue
            if re.search(r"\b(highlight\w*|marked|cued|indicated|target\w*|any\s+(cube|block|object)s?)\b", cl):
                negates_target_pick = True
        else:
            has_positive_pick = True

    pick_hl = has_positive_pick or (not negates_target_pick)
    return TaskIntent(
        press_start=press_start,
        press_stop=press_stop,
        pick_highlighted=pick_hl,
        raw_goal=text,
    )


def backproject_grid(cam: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized backprojection returning (H, W, 3) world coordinates and (H, W) valid mask."""
    depth = np.asarray(cam.depth_m, dtype=np.float64)
    h, w = depth.shape
    k = np.asarray(cam.intrinsics, dtype=np.float64)
    t_wc = np.asarray(cam.camera_to_world, dtype=np.float64)
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    valid = np.isfinite(depth) & (depth > 0.04) & (depth < 3.5)
    x_c = (u - k[0, 2]) * depth / max(abs(k[0, 0]), 1e-9)
    y_c = (v - k[1, 2]) * depth / max(abs(k[1, 1]), 1e-9)
    pts_c = np.stack([x_c, y_c, depth], axis=-1)
    pts_w = pts_c @ t_wc[:3, :3].T + t_wc[:3, 3]
    return pts_w, valid


def oriented_xy_extents(pts_xy: np.ndarray) -> tuple[float, float]:
    """Compute SO(2)-invariant (short_side, long_side) extents via minimum-area bounding box."""
    xy = np.asarray(pts_xy, dtype=np.float64)
    if xy.ndim != 2 or len(xy) < 3:
        return 0.0, 0.0
    if len(xy) >= 6:
        try:
            hull = xy[ConvexHull(xy).vertices]
            edges = np.roll(hull, -1, axis=0) - hull
            q_lo, q_hi = (0.01, 0.99) if len(xy) >= 200 else (0.0, 1.0)
            best_area = float("inf")
            best_spans = (0.0, 0.0)
            for edge in edges:
                nrm = float(np.hypot(edge[0], edge[1]))
                if nrm < 1e-9:
                    continue
                c, s = float(edge[0] / nrm), float(edge[1] / nrm)
                rot = np.array([[c, -s], [s, c]], dtype=np.float64)
                proj = xy @ rot
                if q_lo == 0.0:
                    sp = np.ptp(proj, axis=0)
                else:
                    sp = np.quantile(proj, q_hi, axis=0) - np.quantile(proj, q_lo, axis=0)
                area = float(sp[0] * sp[1])
                if area < best_area:
                    best_area = area
                    best_spans = (float(min(sp[0], sp[1])), float(max(sp[0], sp[1])))
            if best_area < float("inf"):
                return best_spans
        except QhullError:
            pass

    # Fallback: 2D PCA principal-axis extents (also strictly SO(2)-invariant).
    centered = xy - np.mean(xy, axis=0)
    cov = np.cov(centered.T)
    if cov.shape == (2, 2) and np.isfinite(cov).all():
        _, vecs = np.linalg.eigh(cov)
        proj = centered @ vecs
        sp = np.quantile(proj, 0.98, axis=0) - np.quantile(proj, 0.02, axis=0)
        return float(min(sp[0], sp[1])), float(max(sp[0], sp[1]))
    sp = np.ptp(xy, axis=0)
    return float(min(sp[0], sp[1])), float(max(sp[0], sp[1]))


@dataclass
class SupportFrame:
    """Support-plane coordinate basis for E(3)-equivariant tabletop geometry."""

    center: np.ndarray
    normal: np.ndarray
    z0: float
    origin_xy: np.ndarray
    axes_xy: np.ndarray  # (2, 2) orthonormal tabletop axes (SO(2)-equivariant workspace frame)
    uv_min: np.ndarray
    uv_max: np.ndarray

    def height_grid(self, pts_w: np.ndarray) -> np.ndarray:
        """Signed perpendicular height above the fitted support plane."""
        rel = pts_w - self.center
        return rel[..., 0] * self.normal[0] + rel[..., 1] * self.normal[1] + rel[..., 2] * self.normal[2]

    def height_point(self, xyz: np.ndarray) -> float:
        return float(np.dot(np.asarray(xyz, dtype=np.float64) - self.center, self.normal))

    def in_workspace_mask(self, pts_w: np.ndarray, margin_m: float = 0.0) -> np.ndarray:
        rel_xy = pts_w[..., :2] - self.origin_xy
        u = rel_xy[..., 0] * self.axes_xy[0, 0] + rel_xy[..., 1] * self.axes_xy[1, 0]
        v = rel_xy[..., 0] * self.axes_xy[0, 1] + rel_xy[..., 1] * self.axes_xy[1, 1]
        return (
            (u >= self.uv_min[0] - margin_m)
            & (u <= self.uv_max[0] + margin_m)
            & (v >= self.uv_min[1] - margin_m)
            & (v <= self.uv_max[1] + margin_m)
        )


@dataclass
class BlockCandidate:
    """Initial localized tabletop block before tracking starts."""

    index: int
    xyz: np.ndarray
    top_z: float
    size_xy: float
    height_m: float
    views: tuple[str, ...] = ()


@dataclass
class InitialScene:
    """Structured scene summary extracted from frame 0 at clear home vantage."""

    support: SupportFrame
    button_target: dict[str, Any] | None
    button_detection: Detection | None
    blocks: list[BlockCandidate]
    median_block_size_m: float
    median_block_height_m: float


def fit_support_frame(obs: Observation, perception: Perception) -> SupportFrame:
    """Estimate the support plane and symmetric tabletop XY bounds from live RGB-D."""
    sup = perception.estimate_support(obs)
    if sup is not None:
        center = np.asarray(sup["center"], dtype=np.float64)
        normal = np.asarray(sup["normal"], dtype=np.float64)
        nrm = float(np.linalg.norm(normal))
        if nrm > 1e-9:
            normal = normal / nrm
        if normal[2] < 0.0:
            normal = -normal
    else:
        center = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    cam_name = "front" if "front" in obs.cameras else next(iter(obs.cameras))
    pts_w, valid = backproject_grid(obs.cameras[cam_name])
    rel = pts_w - center
    heights = rel[..., 0] * normal[0] + rel[..., 1] * normal[1] + rel[..., 2] * normal[2]
    on_plane = valid & (np.abs(heights) < 0.015)
    tcp_xy = np.asarray(obs.tcp[:2], dtype=np.float64)
    if int(on_plane.sum()) >= 50:
        xy = pts_w[on_plane, :2]
        near_reach = np.linalg.norm(xy - tcp_xy, axis=1) < 0.65
        if int(near_reach.sum()) >= 50:
            xy = xy[near_reach]
        origin_xy = np.median(xy, axis=0)
        centered = xy - origin_xy
        cov = np.cov(centered.T)
        if cov.shape == (2, 2) and np.isfinite(cov).all():
            _, vecs = np.linalg.eigh(cov)
            axes_xy = vecs
        else:
            axes_xy = np.eye(2, dtype=np.float64)
        uv = centered @ axes_xy
        uv_min = np.percentile(uv, 2, axis=0)
        uv_max = np.percentile(uv, 98, axis=0)
    else:
        origin_xy = tcp_xy.copy()
        axes_xy = np.eye(2, dtype=np.float64)
        uv_min = np.array([-0.45, -0.45], dtype=np.float64)
        uv_max = np.array([0.45, 0.45], dtype=np.float64)

    return SupportFrame(
        center=center,
        normal=normal,
        z0=float(center[2]),
        origin_xy=origin_xy,
        axes_xy=axes_xy,
        uv_min=uv_min,
        uv_max=uv_max,
    )


def _tabletop_detections(dets: list[Detection], support: SupportFrame) -> list[Detection]:
    """Filter Perception detections to physically plausible tabletop objects (excluding arm & robot pillar)."""
    out: list[Detection] = []
    for d in dets:
        xyz = np.asarray(d.xyz, dtype=np.float64)
        size = np.asarray(d.size, dtype=np.float64)
        if not (np.isfinite(xyz).all() and np.isfinite(size).all()):
            continue
        h_ctr = support.height_point(xyz)
        top_z = float(d.features.get("top_z", xyz[2] + size[2] / 2.0))
        h_top = top_z - support.z0
        if h_ctr < -0.015 or h_ctr > 0.14 or h_top < 0.008 or h_top > 0.14:
            continue
        max_xy = float(max(size[0], size[1]))
        min_xy = float(min(size[0], size[1]))
        if max_xy < 0.018 or max_xy > 0.16 or min_xy < 0.012 or float(size[2]) > 0.11:
            continue
        if not bool(support.in_workspace_mask(xyz.reshape(1, 1, 3), margin_m=0.05)[0, 0]):
            continue
        out.append(d)
    return out


def locate_button(
    obs: Observation,
    perception: Perception,
    support: SupportFrame,
    dets: list[Detection] | None = None,
) -> tuple[dict[str, Any] | None, Detection | None]:
    """Scale-relative multi-cue button localization with RGB-D depth+achromatic fallback."""
    all_dets = dets if dets is not None else perception.detect(obs)
    tbl_dets = _tabletop_detections(all_dets, support)

    # Estimate population statistics (median XY size, median height, dominant color) to spot
    # the unique static button relative to the movable block population without rigid absolute cutoffs.
    sizes_xy = [0.5 * (float(d.size[0]) + float(d.size[1])) for d in tbl_dets]
    heights_top = [float(d.features.get("top_z", float(d.xyz[2]) + float(d.size[2]) / 2.0)) - support.z0 for d in tbl_dets]
    med_xy = float(np.median(sizes_xy)) if sizes_xy else 0.044
    med_h = float(np.median(heights_top)) if heights_top else 0.040
    color_counts = Counter(d.color for d in tbl_dets)
    dominant_color = color_counts.most_common(1)[0][0] if color_counts else None

    def _build_button_target(btn_det: Detection) -> tuple[dict[str, Any], Detection]:
        cap_xyz = np.asarray(btn_det.xyz, dtype=np.float64).copy()
        cap_top_z = float(btn_det.features.get("top_z", cap_xyz[2] + float(btn_det.size[2]) / 2.0))
        try:
            anchor = perception.top_surface_anchor(obs, btn_det)
            if anchor is not None and "xyz_m" in anchor:
                ax = np.asarray(anchor["xyz_m"], dtype=np.float64)
                max_shift = max(0.035, 0.55 * float(max(btn_det.size[0], btn_det.size[1])))
                if ax.shape == (3,) and np.isfinite(ax).all() and float(np.linalg.norm(ax[:2] - cap_xyz[:2])) < max_shift:
                    cap_xyz = ax
                    cap_top_z = float(ax[2])
        except Exception:
            pass
        return (
            {
                "id": "task_button",
                "xyz": np.array([cap_xyz[0], cap_xyz[1], cap_top_z], dtype=np.float64),
                "top_z": cap_top_z,
                "bottom_z": support.z0,
                "size": np.asarray(btn_det.size, dtype=np.float64).copy(),
                "detection": btn_det,
            },
            btn_det,
        )

    candidates: list[tuple[float, Detection]] = []
    all_scored: list[tuple[float, Detection]] = []
    for d in tbl_dets:
        xyz = np.asarray(d.xyz, dtype=np.float64)
        size = np.asarray(d.size, dtype=np.float64)
        top_z = float(d.features.get("top_z", xyz[2] + size[2] / 2.0))
        h_top = top_z - support.z0
        max_xy = float(max(size[0], size[1]))
        min_xy = float(min(size[0], size[1]))
        aspect_xy = max_xy / max(min_xy, 1e-6)
        if aspect_xy > 2.4:
            continue

        is_achromatic = d.color in ("gray", "white", "black", "silver")
        flatness = float(size[2]) / max(max_xy, 1e-6)
        rel_xy = max_xy / max(med_xy, 1e-6)
        rel_h = h_top / max(med_h, 1e-6)

        score = -0.6 * flatness
        if is_achromatic:
            score += 3.5
        if dominant_color is not None and d.color != dominant_color and color_counts[dominant_color] >= 2:
            score += 2.0
        if flatness < 0.72:
            score += 1.8
        if rel_xy >= 1.25:
            score += 2.0
        elif rel_xy >= 0.80:
            score += 0.5
        if 0.45 <= rel_h <= 0.96:
            score += 1.5
        if len(d.views) >= 2:
            score += 0.8
        score -= 0.8 * abs(aspect_xy - 1.0)
        all_scored.append((score, d))
        # Strong primary button signal (achromatic, distinct color, or flatter wider housing).
        if is_achromatic or (flatness < 0.65 and rel_xy >= 1.20) or (dominant_color is not None and d.color != dominant_color and flatness < 0.78):
            candidates.append((score, d))

    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return _build_button_target(candidates[0][1])

    # Fallback 1: direct RGB-D search for an achromatic low-profile elevated component on the support plane
    # (handles e.g. white button base blending into a light tabletop so only the gray cap segments in depth).
    cam_order = [v for v in ("wrist", "front") if v in obs.cameras] + [
        v for v in obs.cameras if v not in ("wrist", "front")
    ]
    best_fb: tuple[float, dict[str, Any]] | None = None
    best_any_rgbd: tuple[float, dict[str, Any]] | None = None
    for vname in cam_order:
        cam = obs.cameras[vname]
        pts_w, valid = backproject_grid(cam)
        heights = support.height_grid(pts_w)
        rgb = cam.rgb.astype(np.float32)
        sat = rgb.max(axis=-1) - rgb.min(axis=-1)
        base_m = valid & (heights >= 0.010) & (heights <= 0.11) & support.in_workspace_mask(pts_w, margin_m=0.04)
        for require_achrom in (True, False):
            m = base_m & (sat < 42.0) if require_achrom else base_m
            m = ndimage.binary_opening(m)
            lbl, n_c = ndimage.label(m)
            for cid in range(1, n_c + 1):
                cm = lbl == cid
                if int(cm.sum()) < 16:
                    continue
                pts = pts_w[cm & valid]
                if len(pts) < 12:
                    continue
                s_min, s_max = oriented_xy_extents(pts[:, :2])
                if s_min < 0.018 or s_max > 0.15:
                    continue
                hs = heights[cm & valid]
                top_z = float(np.percentile(pts[:, 2], 92))
                h_top = top_z - support.z0
                top_pts = pts[hs >= float(np.percentile(hs, 65))]
                ctr = np.median(top_pts, axis=0) if len(top_pts) >= 5 else np.median(pts, axis=0)
                flatness_r = h_top / max(s_max, 1e-6)
                fb_score = (
                    float(len(pts)) * 0.01
                    - 2.0 * flatness_r
                    - 1.5 * abs((s_max / max(s_min, 1e-6)) - 1.0)
                )
                cand = {
                    "id": "task_button",
                    "xyz": np.array([ctr[0], ctr[1], top_z], dtype=np.float64),
                    "top_z": top_z,
                    "bottom_z": support.z0,
                    "size": np.array([s_max, s_min, max(0.012, h_top)], dtype=np.float64),
                    "detection": None,
                }
                if require_achrom:
                    if best_fb is None or fb_score > best_fb[0]:
                        best_fb = (fb_score, cand)
                else:
                    if best_any_rgbd is None or fb_score > best_any_rgbd[0]:
                        best_any_rgbd = (fb_score, cand)
    if best_fb is not None:
        return best_fb[1], None

    # Fallback 2 (MAP): never silently skip button press when valid tabletop detections exist
    # (e.g., chromatic compact button under unseen appearance variations).
    if all_scored:
        all_scored.sort(key=lambda item: item[0], reverse=True)
        return _build_button_target(all_scored[0][1])

    # Fallback 3 (MAP RGB-D): color-agnostic elevated tabletop candidate if detector returned nothing.
    if best_any_rgbd is not None:
        return best_any_rgbd[1], None
    return None, None


def _extract_view_block_blobs(
    cam: Camera,
    support: SupportFrame,
    button_xy: np.ndarray | None,
    button_radius_m: float,
    h_min_m: float,
    h_max_m: float,
) -> list[dict[str, Any]]:
    """Extract tabletop block top-surface blobs from one calibrated view with SO(2)-invariant sizing."""
    H_img, W_img = cam.depth_m.shape
    pts_w, valid = backproject_grid(cam)
    heights = support.height_grid(pts_w)
    mask = (
        valid
        & (heights >= h_min_m)
        & (heights <= h_max_m)
        & support.in_workspace_mask(pts_w, margin_m=0.0)
    )
    if button_xy is not None:
        dist_btn = np.hypot(pts_w[..., 0] - button_xy[0], pts_w[..., 1] - button_xy[1])
        mask = mask & (dist_btn > button_radius_m)

    # Preserve true cube edges (avoid eroding 1px off 9x9 cube tops): fill 1px depth holes and filter small speckles.
    raw_lbl, raw_n = ndimage.label(mask)
    if raw_n > 0:
        raw_sz = np.bincount(raw_lbl.ravel())
        keep_r = raw_sz >= 6
        keep_r[0] = False
        mask = keep_r[raw_lbl]
    mask = ndimage.binary_closing(mask)
    lbl, n_comp = ndimage.label(mask)
    raw_blobs: list[dict[str, Any]] = []
    for cid in range(1, n_comp + 1):
        cm = lbl == cid
        n_px = int(cm.sum())
        if n_px < 12:
            continue
        pts = pts_w[cm & valid]
        hs = heights[cm & valid]
        if len(pts) < 10:
            continue
        short_s, long_s = oriented_xy_extents(pts[:, :2])
        if long_s > 0.30 or short_s < 0.010:
            continue
        # Reject robot mount / base pillars clipped against the extreme image border.
        vs_c, us_c = np.where(cm)
        at_border = int(vs_c.min()) == 0 or int(vs_c.max()) == H_img - 1 or int(us_c.min()) == 0 or int(us_c.max()) == W_img - 1
        if at_border and long_s > 0.085:
            continue
        h_cut = float(np.percentile(hs, 45))
        top_sel = hs >= h_cut
        top_pts = pts[top_sel] if int(top_sel.sum()) >= 5 else pts
        t_short, t_long = oriented_xy_extents(top_pts[:, :2])
        raw_blobs.append(
            {
                "mask": cm,
                "pts": pts,
                "top_pts": top_pts,
                "xyz": np.median(top_pts, axis=0),
                "top_z": float(np.percentile(pts[:, 2], 95)),
                "height_m": float(np.percentile(hs, 95)),
                "short_s": t_short if t_short > 0.008 else short_s,
                "long_s": t_long if t_long > 0.008 else long_s,
                "px": n_px,
            }
        )

    if not raw_blobs:
        return []

    # Rotation-invariant single-block scale estimation from compact components.
    compact_sizes = [
        0.5 * (b["short_s"] + b["long_s"])
        for b in raw_blobs
        if 0.015 <= b["short_s"] <= 0.095 and (b["long_s"] / max(b["short_s"], 1e-6)) < 1.50
    ]
    unit_size = float(np.median(compact_sizes)) if compact_sizes else 0.044

    out: list[dict[str, Any]] = []
    for b in raw_blobs:
        if b["long_s"] <= 1.55 * unit_size:
            out.append(b)
            continue

        # Split touching/merged blocks via distance-transform local peaks (SO(2)-invariant trigger!).
        cm = b["mask"]
        dist_img = ndimage.distance_transform_edt(cm)
        px_per_m = np.sqrt(b["px"] / max(b["short_s"] * b["long_s"], 1e-6))
        peak_win = max(3, int(round(0.65 * unit_size * px_per_m)))
        local_max = (dist_img == ndimage.maximum_filter(dist_img, size=peak_win)) & (dist_img >= 2.0)
        p_lbl, n_peaks = ndimage.label(local_max)
        if n_peaks <= 1:
            out.append(b)
            continue
        peaks_rc = np.array([ndimage.center_of_mass(local_max, p_lbl, i) for i in range(1, n_peaks + 1)])
        ys, xs = np.where(cm)
        coords = np.stack([ys, xs], axis=1)
        d2 = np.linalg.norm(coords[:, None, :] - peaks_rc[None, :, :], axis=-1)
        assign = np.argmin(d2, axis=1)
        for pi in range(n_peaks):
            sel = assign == pi
            if int(sel.sum()) < 8:
                continue
            ys_p = ys[sel]
            xs_p = xs[sel]
            v_p = valid[ys_p, xs_p]
            if int(v_p.sum()) < 8:
                continue
            sub_pts = pts_w[ys_p[v_p], xs_p[v_p]]
            sub_hs = heights[ys_p[v_p], xs_p[v_p]]
            h_cut = float(np.percentile(sub_hs, 45))
            top_pts = sub_pts[sub_hs >= h_cut] if int((sub_hs >= h_cut).sum()) >= 5 else sub_pts
            s_sh, s_lg = oriented_xy_extents(top_pts[:, :2])
            out.append(
                {
                    "xyz": np.median(top_pts, axis=0),
                    "top_z": float(np.percentile(sub_pts[:, 2], 95)),
                    "height_m": float(np.percentile(sub_hs, 95)),
                    "short_s": s_sh,
                    "long_s": s_lg,
                    "px": int(v_p.sum()),
                }
            )
    return out


def analyze_initial_scene(obs: Observation, perception: Perception) -> InitialScene:
    """Extract support plane, static button cap, and all frame-0 tabletop blocks."""
    support = fit_support_frame(obs, perception)
    dets = perception.detect(obs)
    btn_target, btn_det = locate_button(obs, perception, support, dets)

    btn_xy = btn_target["xyz"][:2] if btn_target is not None else None
    btn_radius = 0.050
    if btn_target is not None:
        btn_size = np.asarray(btn_target["size"], dtype=np.float64)
        btn_radius = max(0.032, 0.72 * float(max(btn_size[0], btn_size[1])))

    # Estimate typical block height from non-button tabletop detections (supports heterogeneous heights).
    det_heights: list[float] = []
    for d in _tabletop_detections(dets, support):
        xyz = np.asarray(d.xyz, dtype=np.float64)
        size = np.asarray(d.size, dtype=np.float64)
        h_top = float(d.features.get("top_z", xyz[2] + size[2] / 2.0)) - support.z0
        if h_top < 0.010 or h_top > 0.13:
            continue
        if btn_xy is not None and float(np.linalg.norm(xyz[:2] - btn_xy)) < btn_radius:
            continue
        det_heights.append(h_top)

    est_block_h = float(np.median(det_heights)) if det_heights else 0.040
    h_min = max(0.010, 0.42 * est_block_h)
    h_max = max(0.095, 2.20 * est_block_h)

    view_order = [v for v in ("wrist", "front") if v in obs.cameras] + [
        v for v in obs.cameras if v not in ("wrist", "front")
    ]
    fused: list[dict[str, Any]] = []
    for vname in view_order:
        blobs = _extract_view_block_blobs(obs.cameras[vname], support, btn_xy, btn_radius, h_min, h_max)
        for b in blobs:
            b_size = 0.5 * (float(b["short_s"]) + float(b["long_s"]))
            matched = None
            best_d = float("inf")
            for ex in fused:
                merge_r = max(0.022, 0.70 * min(b_size, ex["size_xy"]))
                d_xy = float(np.linalg.norm(ex["xyz"][:2] - b["xyz"][:2]))
                if d_xy < merge_r and d_xy < best_d:
                    best_d = d_xy
                    matched = ex
            if matched is None:
                fused.append(
                    {
                        "xyz": b["xyz"].copy(),
                        "top_z": b["top_z"],
                        "height_m": b["height_m"],
                        "size_xy": b_size,
                        "views": [vname],
                        "has_wrist": vname == "wrist",
                    }
                )
            else:
                matched["views"].append(vname)
                if vname == "wrist" and not matched["has_wrist"]:
                    matched["xyz"][:2] = b["xyz"][:2]
                    matched["size_xy"] = b_size
                    matched["has_wrist"] = True
                elif not matched["has_wrist"]:
                    matched["xyz"][:2] = 0.5 * (matched["xyz"][:2] + b["xyz"][:2])
                    matched["size_xy"] = 0.5 * (matched["size_xy"] + b_size)
                matched["top_z"] = max(matched["top_z"], b["top_z"])
                matched["height_m"] = max(matched["height_m"], b["height_m"])

    # Gentle outlier filter preserving mixed-height object sets (0.35x..2.4x median height).
    if len(fused) >= 3:
        med_h = float(np.median([f["height_m"] for f in fused]))
        fused = [f for f in fused if 0.35 * med_h <= f["height_m"] <= 2.40 * med_h]

    fused.sort(key=lambda item: (round(float(item["xyz"][0]), 3), round(float(item["xyz"][1]), 3)))

    blocks: list[BlockCandidate] = []
    for i, item in enumerate(fused):
        h_m = float(item["height_m"])
        s_xy = float(np.clip(item["size_xy"], 0.015, 0.110))
        xyz_ctr = np.array(
            [float(item["xyz"][0]), float(item["xyz"][1]), support.z0 + 0.5 * h_m],
            dtype=np.float64,
        )
        blocks.append(
            BlockCandidate(
                index=i,
                xyz=xyz_ctr,
                top_z=float(item["top_z"]),
                size_xy=s_xy,
                height_m=h_m,
                views=tuple(item["views"]),
            )
        )

    med_size = float(np.median([b.size_xy for b in blocks])) if blocks else 0.044
    med_height = float(np.median([b.height_m for b in blocks])) if blocks else 0.040
    return InitialScene(
        support=support,
        button_target=btn_target,
        button_detection=btn_det,
        blocks=blocks,
        median_block_size_m=med_size,
        median_block_height_m=med_height,
    )


def _split_merged_centroids_xy(
    cm: np.ndarray,
    pts_w: np.ndarray,
    valid: np.ndarray,
    pts_xy: np.ndarray,
    unit_size: float,
) -> list[np.ndarray]:
    """Split a merged touching-block component into individual SO(2)-invariant block centroids."""
    short_s, long_s = oriented_xy_extents(pts_xy)
    aspect = long_s / max(short_s, 1e-6)
    if long_s <= 1.72 * unit_size or (aspect < 1.48 and short_s <= 1.65 * unit_size):
        return [np.median(pts_xy, axis=0)]

    # Primary: distance-transform local-maxima watershed splitting.
    dist_img = ndimage.distance_transform_edt(cm)
    n_px = int(cm.sum())
    px_per_m = np.sqrt(n_px / max(short_s * long_s, 1e-6))
    peak_win = max(3, int(round(0.65 * unit_size * px_per_m)))
    local_max = (dist_img == ndimage.maximum_filter(dist_img, size=peak_win)) & (dist_img >= 1.5)
    p_lbl, n_peaks = ndimage.label(local_max)
    if n_peaks >= 2:
        peaks_rc = np.array([ndimage.center_of_mass(local_max, p_lbl, i) for i in range(1, n_peaks + 1)])
        ys, xs = np.where(cm)
        coords = np.stack([ys, xs], axis=1)
        assign = np.argmin(np.linalg.norm(coords[:, None, :] - peaks_rc[None, :, :], axis=-1), axis=1)
        out: list[np.ndarray] = []
        for pi in range(n_peaks):
            sel = assign == pi
            if int(sel.sum()) < 6:
                continue
            ys_p, xs_p = ys[sel], xs[sel]
            vp = valid[ys_p, xs_p]
            if int(vp.sum()) >= 6:
                out.append(np.median(pts_w[ys_p[vp], xs_p[vp], :2], axis=0))
        if len(out) >= 2:
            return out

    # Fallback: SO(2)-invariant major-PCA-axis partitioning for low-res flat-plateau touching blocks.
    centered = pts_xy - np.mean(pts_xy, axis=0)
    cov = np.cov(centered.T)
    if cov.shape == (2, 2) and np.isfinite(cov).all():
        _, vecs = np.linalg.eigh(cov)
        proj = centered @ vecs[:, 1]
        n_est = max(2, min(6, int(round(long_s / max(unit_size, 0.015)))))
        edges = np.linspace(float(np.min(proj)), float(np.max(proj)), n_est + 1)
        out = []
        for k in range(n_est):
            lo, hi = edges[k], edges[k + 1]
            sel = (proj >= lo) & (proj <= hi if k == n_est - 1 else proj < hi)
            if int(sel.sum()) >= 5:
                out.append(np.median(pts_xy[sel], axis=0))
        if len(out) >= 2:
            return out
    return [np.median(pts_xy, axis=0)]


def _extract_fast_block_centroids(
    cam: Camera,
    support: SupportFrame,
    btn_xy: np.ndarray | None,
    btn_r: float,
    h_min: float,
    h_max: float,
    unit_size: float | None = None,
) -> np.ndarray:
    """Noise-resistant top-surface block centroid extractor with touching-block splitting."""
    pts_w, valid = backproject_grid(cam)
    h = support.height_grid(pts_w)
    m = valid & (h >= h_min) & (h <= h_max) & support.in_workspace_mask(pts_w, margin_m=0.0)
    if btn_xy is not None:
        m = m & (np.hypot(pts_w[..., 0] - btn_xy[0], pts_w[..., 1] - btn_xy[1]) > btn_r)
    m = ndimage.binary_opening(m)
    lbl, n = ndimage.label(m)
    ctrs: list[np.ndarray] = []
    for cid in range(1, n + 1):
        cm = lbl == cid
        if int(cm.sum()) < 14:
            continue
        pts = pts_w[cm & valid]
        if len(pts) < 12:
            continue
        pts_xy = pts[:, :2]
        if unit_size is not None and unit_size > 0.012:
            # Fast SO(2)-safe prefilter: max(dx, dy) >= long_s / sqrt(2) > 1.07 * unit_size whenever long_s > 1.52 * unit_size.
            if float(np.max(np.ptp(pts_xy, axis=0))) > 1.05 * unit_size:
                ctrs.extend(_split_merged_centroids_xy(cm, pts_w, valid, pts_xy, unit_size))
                continue
        ctrs.append(np.median(pts_xy, axis=0))
    return np.asarray(ctrs, dtype=np.float64) if ctrs else np.zeros((0, 2), dtype=np.float64)


def max_centroid_displacement_m(prev_ctrs: np.ndarray, cur_ctrs: np.ndarray, max_match_m: float) -> float:
    """Compute maximum mutual nearest-neighbor centroid shift (immune to spurious noise blobs)."""
    if len(prev_ctrs) == 0 or len(cur_ctrs) == 0:
        return 0.0
    dmat = np.linalg.norm(prev_ctrs[:, None, :] - cur_ctrs[None, :, :], axis=-1)  # (P, C)
    best_c_for_p = np.argmin(dmat, axis=1)
    best_p_for_c = np.argmin(dmat, axis=0)
    disps: list[float] = []
    for p_idx, c_idx in enumerate(best_c_for_p):
        if best_p_for_c[c_idx] == p_idx:
            d = float(dmat[p_idx, c_idx])
            if d <= max_match_m:
                disps.append(d)
    return max(disps) if disps else 0.0


class HighlightAccumulator:
    """Color-agnostic, multi-view, scale-relative temporal highlight observer.

    Uses background-drift-compensated vector RGB change ||dRGB||_2 across all
    strictly stationary cameras so both white and chromatic cues—as well as
    turn-ON and turn-OFF of already-on frame-0 cues—are detected identically
    while canceling static table texture, lighting drift, and the static button.
    """

    def __init__(self, f0: Observation, scene: InitialScene, cfg: PolicyConfig) -> None:
        self.scene = scene
        self.cfg = cfg
        self.support = scene.support
        self.cameras: list[str] = list(f0.cameras.keys())
        self.base_rgb: dict[str, np.ndarray] = {}
        self.base_t_wc: dict[str, np.ndarray] = {}
        self.base_ctrs: dict[str, np.ndarray] = {}
        self.prev_ctrs: dict[str, np.ndarray] = {}
        self.hl_pts_by_cam: dict[str, list[np.ndarray]] = {c: [] for c in self.cameras}
        self.active_frames: int = 0
        self.on_streak: int = 0
        self.ever_seen_highlight: bool = False
        self.off_streak: int = 0
        self.motion_streak: int = 0
        self.motion_started: bool = False

        btn_xy = scene.button_target["xyz"][:2] if scene.button_target is not None else None
        btn_r = 0.050
        if scene.button_target is not None:
            bs = np.asarray(scene.button_target["size"], dtype=np.float64)
            btn_r = max(0.032, 0.72 * float(max(bs[0], bs[1])))
        self.btn_xy = btn_xy
        self.btn_r = btn_r

        self.h_min_top = max(0.016, 0.62 * scene.median_block_height_m)
        self.h_max_top = max(0.085, 1.80 * scene.median_block_height_m)
        # Scale-relative highlight elevation band captures both tabletop rings and upper-body cues.
        self.h_hl_max = max(0.030, 1.35 * scene.median_block_height_m)

        for cname in self.cameras:
            cam0 = f0.cameras[cname]
            self.base_rgb[cname] = cam0.rgb.astype(np.float32)
            self.base_t_wc[cname] = np.asarray(cam0.camera_to_world, dtype=np.float64).copy()
            ctrs0 = _extract_fast_block_centroids(
                cam0, self.support, btn_xy, btn_r, self.h_min_top, self.h_max_top, unit_size=scene.median_block_size_m
            )
            self.base_ctrs[cname] = ctrs0
            self.prev_ctrs[cname] = ctrs0

    def update(self, obs: Observation) -> tuple[float, float]:
        """Ingest one stationary vantage frame; return (highlight_area_ratio, max_centroid_shift_m)."""
        s = max(self.scene.median_block_size_m, 0.020)
        cell_m = max(0.003, 0.10 * s)
        block_area = s * s
        max_match_m = max(0.035, 0.90 * s)

        # Step 1: Noise-immune centroid-based motion detection across all stationary cameras.
        max_step_shift = 0.0
        max_total_shift = 0.0
        stationary_cams: list[str] = []
        for cname in self.cameras:
            if cname not in obs.cameras:
                continue
            cam = obs.cameras[cname]
            cam_moved = float(np.max(np.abs(np.asarray(cam.camera_to_world, dtype=np.float64) - self.base_t_wc[cname]))) > 0.0015
            if cam_moved:
                continue
            stationary_cams.append(cname)
            ctrs = _extract_fast_block_centroids(
                cam, self.support, self.btn_xy, self.btn_r, self.h_min_top, self.h_max_top, unit_size=s
            )
            step_disp = max_centroid_displacement_m(self.prev_ctrs[cname], ctrs, max_match_m)
            base_disp = max_centroid_displacement_m(self.base_ctrs[cname], ctrs, max_match_m * 1.5)
            max_step_shift = max(max_step_shift, step_disp)
            max_total_shift = max(max_total_shift, base_disp)
            self.prev_ctrs[cname] = ctrs

        # Declare real block motion only on sustained physical centroid displacement (>= 2 consecutive frames).
        moved_this_frame = (max_step_shift >= max(0.005, 0.12 * s)) or (max_total_shift >= max(0.012, 0.28 * s))
        if moved_this_frame:
            self.motion_streak += 1
        else:
            self.motion_streak = 0
        if self.ever_seen_highlight and self.motion_streak >= 2:
            self.motion_started = True

        # Step 2: Color-agnostic, multi-view temporal highlight detection (ONLY while blocks are strictly static!).
        frame_pts_by_cam: dict[str, np.ndarray] = {}
        union_pts: list[np.ndarray] = []
        blocks_static_now = (not self.motion_started) and (max_step_shift < max(0.0035, 0.08 * s)) and (max_total_shift < max(0.007, 0.16 * s))
        if blocks_static_now:
            for cname in stationary_cams:
                cam = obs.cameras[cname]
                rgb = cam.rgb.astype(np.float32)
                pts, val = backproject_grid(cam)
                h = self.support.height_grid(pts)
                band = (
                    val
                    & (h >= -0.015)
                    & (h <= self.h_hl_max)
                    & self.support.in_workspace_mask(pts, margin_m=0.05)
                )
                if self.btn_xy is not None:
                    band = band & (np.hypot(pts[..., 0] - self.btn_xy[0], pts[..., 1] - self.btn_xy[1]) > self.btn_r)

                drgb = rgb - self.base_rgb[cname]
                table_band = band & (h <= 0.015)
                ref_mask = table_band if int(table_band.sum()) >= 50 else band
                if int(ref_mask.sum()) >= 50:
                    med_drift = np.median(drgb[ref_mask], axis=0)
                    drgb_c = drgb - med_drift
                    dnorm_ref = np.linalg.norm(drgb_c[ref_mask], axis=-1)
                    bg_med = float(np.median(dnorm_ref))
                    bg_mad = float(np.median(np.abs(dnorm_ref - bg_med)))
                    bg_sigma = 1.4826 * bg_mad
                else:
                    drgb_c = drgb
                    bg_med = 0.0
                    bg_sigma = 5.0

                delta_norm = np.linalg.norm(drgb_c, axis=-1)
                max_ch = np.max(np.abs(drgb_c), axis=-1)
                norm_thr = max(38.0, bg_med + 5.5 * max(bg_sigma, 3.0))
                raw_hl = band & (delta_norm >= norm_thr) & (max_ch >= 22.0)
                # Remove isolated 1-3px speckles without eroding thin oblique far-field ring arcs!
                hl_lbl, n_hl = ndimage.label(raw_hl)
                if n_hl > 0:
                    sizes_hl = np.bincount(hl_lbl.ravel())
                    keep_hl = sizes_hl >= 4
                    keep_hl[0] = False
                    hl_mask = keep_hl[hl_lbl]
                else:
                    hl_mask = raw_hl

                if int(hl_mask.sum()) >= 8:
                    pts_xy = pts[hl_mask & val, :2].copy()
                    if len(pts_xy) >= 8:
                        frame_pts_by_cam[cname] = pts_xy
                        union_pts.append(pts_xy)

        hl_area_ratio = 0.0
        if union_pts:
            all_xy = np.vstack(union_pts)
            cells = set(
                zip(
                    np.floor(all_xy[:, 0] / cell_m).astype(int).tolist(),
                    np.floor(all_xy[:, 1] / cell_m).astype(int).tolist(),
                )
            )
            hl_area_ratio = (len(cells) * (cell_m * cell_m)) / block_area

        # Scale-relative multi-view gating (works for k=1 small/far target and single-view occlusion!).
        if hl_area_ratio >= 0.18:
            for cname, pts_xy in frame_pts_by_cam.items():
                self.hl_pts_by_cam[cname].append(pts_xy)
            self.on_streak += 1
            self.active_frames += 1
            self.off_streak = 0
            if self.on_streak >= 2 or hl_area_ratio >= 0.45:
                self.ever_seen_highlight = True
        else:
            self.on_streak = 0
            if self.ever_seen_highlight:
                self.off_streak += 1

        return hl_area_ratio, max(max_step_shift, max_total_shift)

    def _collect_persistent_cells(
        self,
        cell_m: float,
        fallback_obs: Observation | None = None,
    ) -> np.ndarray:
        """Fuse accumulated 3D highlight points onto a persistent 3D grid (suppresses 1-frame motion glitches)."""
        cell_counts: Counter[tuple[int, int]] = Counter()
        total_frames = 0

        for plist in self.hl_pts_by_cam.values():
            if not plist:
                continue
            if len(plist) <= 12:
                chosen = plist
            else:
                idxs = np.linspace(0, len(plist) - 1, 12, dtype=int)
                chosen = [plist[i] for i in idxs]
            total_frames += len(chosen)
            for pts_xy in chosen:
                if len(pts_xy) == 0:
                    continue
                gx = np.floor(pts_xy[:, 0] / cell_m).astype(int)
                gy = np.floor(pts_xy[:, 1] / cell_m).astype(int)
                for cell in set(zip(gx.tolist(), gy.tolist())):
                    cell_counts[cell] += 1

        if cell_counts:
            # Require >= 2 frame hits when >= 3 highlight frames exist (kills 1-frame motion glitches
            # while keeping 100% of sequential/staggered cues lasting >= 2 frames!).
            min_hits = 2 if total_frames >= 3 else 1
            kept = [c for c, cnt in cell_counts.items() if cnt >= min_hits]
            if not kept:
                kept = list(cell_counts.keys())
            return np.array([[(gx + 0.5) * cell_m, (gy + 0.5) * cell_m] for gx, gy in kept], dtype=np.float64)

        # Exposure- and hue-invariant static fallback if highlight was ALREADY ON at frame 0 and never turned off.
        fb_pts = self._collect_static_fallback_points(fallback_obs)
        if len(fb_pts) > 0:
            gx = np.floor(fb_pts[:, 0] / cell_m).astype(int)
            gy = np.floor(fb_pts[:, 1] / cell_m).astype(int)
            kept = list(set(zip(gx.tolist(), gy.tolist())))
            return np.array([[(x + 0.5) * cell_m, (y + 0.5) * cell_m] for x, y in kept], dtype=np.float64)
        return np.zeros((0, 2), dtype=np.float64)

    def _collect_static_fallback_points(self, fallback_obs: Observation | None) -> np.ndarray:
        """Compare low support-plane ring pixels against surrounding bare tabletop color in RGB vector space."""
        if fallback_obs is None:
            return np.zeros((0, 2), dtype=np.float64)
        s = max(self.scene.median_block_size_m, 0.020)
        block_xys = np.array([b.xyz[:2] for b in self.scene.blocks], dtype=np.float64) if self.scene.blocks else np.zeros((0, 2))
        fb_chunks: list[np.ndarray] = []
        for cam in fallback_obs.cameras.values():
            pts, val = backproject_grid(cam)
            h = self.support.height_grid(pts)
            ring_band = (
                val
                & (h >= -0.012)
                & (h <= max(0.028, 0.72 * self.scene.median_block_height_m))
                & self.support.in_workspace_mask(pts, margin_m=0.05)
            )
            if self.btn_xy is not None:
                ring_band = ring_band & (np.hypot(pts[..., 0] - self.btn_xy[0], pts[..., 1] - self.btn_xy[1]) > self.btn_r)
            if int(ring_band.sum()) < 50:
                continue

            bare_table = ring_band & (np.abs(h) <= 0.010)
            if len(block_xys) > 0:
                ys_b, xs_b = np.where(bare_table)
                if len(ys_b) > 0:
                    bpts = pts[ys_b, xs_b, :2]
                    min_d = np.min(np.linalg.norm(bpts[:, None, :] - block_xys[None, :, :], axis=-1), axis=1)
                    far = min_d > 1.65 * s
                    if int(far.sum()) >= 50:
                        tbl_rgb = cam.rgb[ys_b[far], xs_b[far]].astype(np.float32)
                    else:
                        tbl_rgb = cam.rgb[bare_table].astype(np.float32)
                else:
                    tbl_rgb = cam.rgb[ring_band].astype(np.float32)
            else:
                tbl_rgb = cam.rgb[ring_band].astype(np.float32)

            tbl_med = np.median(tbl_rgb, axis=0)
            tbl_dev = np.linalg.norm(tbl_rgb - tbl_med, axis=-1)
            tbl_mad = float(np.median(np.abs(tbl_dev - float(np.median(tbl_dev)))))
            thr = max(36.0, float(np.median(tbl_dev)) + 5.0 * max(1.4826 * tbl_mad, 3.5))

            rgb = cam.rgb.astype(np.float32)
            dev = np.linalg.norm(rgb - tbl_med, axis=-1)
            near_ring_h = (h >= -0.008) & (h <= max(0.025, 0.55 * self.scene.median_block_height_m))
            raw_m = ring_band & near_ring_h & (dev >= thr)
            # Exclude inner block body footprints so colored lower block faces never trigger static ring fallback!
            if len(block_xys) > 0 and raw_m.any():
                ys_r, xs_r = np.where(raw_m)
                rpts = pts[ys_r, xs_r, :2]
                d_blk = np.min(np.linalg.norm(rpts[:, None, :] - block_xys[None, :, :], axis=-1), axis=1)
                inside_core = d_blk < 0.50 * s
                raw_m[ys_r[inside_core], xs_r[inside_core]] = False
            mlbl, n_ml = ndimage.label(raw_m)
            if n_ml > 0:
                msz = np.bincount(mlbl.ravel())
                keep_m = msz >= 4
                keep_m[0] = False
                m = keep_m[mlbl]
            else:
                m = raw_m
            if int(m.sum()) >= 10:
                fb_chunks.append(pts[m & val, :2])
        return np.vstack(fb_chunks) if fb_chunks else np.zeros((0, 2), dtype=np.float64)

    def classify_targets(self, fallback_obs: Observation | None = None) -> tuple[list[int], list[dict[str, Any]]]:
        """Attribute persistent 3D highlight cells to frame-0 blocks via Voronoi 3D-area + angular coverage."""
        blocks = self.scene.blocks
        if not blocks:
            return [], []

        s = max(self.scene.median_block_size_m, 0.020)
        cell_m = max(0.003, 0.10 * s)
        block_area = s * s
        r_max = self.cfg.highlight_ring_radius_scale * s

        hl_xy = self._collect_persistent_cells(cell_m, fallback_obs=fallback_obs)
        if len(hl_xy) == 0:
            return [], [{"index": b.index, "area_ratio": 0.0, "sectors": 0, "cells": 0, "selected": False} for b in blocks]

        xys = np.array([b.xyz[:2] for b in blocks], dtype=np.float64)
        dmat = np.linalg.norm(hl_xy[:, None, :] - xys[None, :, :], axis=-1)
        nearest = np.argmin(dmat, axis=1)
        ndist = dmat[np.arange(len(hl_xy)), nearest]

        raw_stats: list[dict[str, Any]] = []
        for idx, blk in enumerate(blocks):
            vm = (nearest == idx) & (ndist <= r_max)
            vpts = hl_xy[vm]
            if len(vpts) > 0:
                area_m2 = len(vpts) * (cell_m * cell_m)
                area_ratio = area_m2 / block_area
                vrel = vpts - xys[idx]
                ang = np.arctan2(vrel[:, 1], vrel[:, 0])
                sectors = len(set((((ang + np.pi) / (2.0 * np.pi)) * 8.0).astype(int) % 8))
            else:
                area_ratio = 0.0
                sectors = 0
            raw_stats.append(
                {
                    "index": blk.index,
                    "area_ratio": round(float(area_ratio), 3),
                    "sectors": int(sectors),
                    "cells": int(len(vpts)),
                    "selected": False,
                }
            )

        peak_area = max((d["area_ratio"] for d in raw_stats), default=0.0)
        rel_floor = 0.25 * peak_area if peak_area > 0.0 else 0.0
        selected: list[int] = []
        for d in raw_stats:
            ar = d["area_ratio"]
            sec = d["sectors"]
            is_hl = (
                (ar >= max(self.cfg.highlight_min_area_ratio, rel_floor) and sec >= self.cfg.highlight_min_sectors)
                or (ar >= max(self.cfg.highlight_strong_area_ratio, 0.20 * peak_area) and sec >= self.cfg.highlight_strong_sectors)
            )
            d["selected"] = bool(is_hl)
            if is_hl:
                selected.append(d["index"])

        # Adaptive MAP fallback if severe dimming or heavy partial occlusion reduced scores below primary gate.
        if not selected and peak_area > 0.0:
            strong = [d for d in raw_stats if d["sectors"] >= 2 and d["area_ratio"] >= max(0.08, 0.45 * peak_area)]
            if not strong:
                strong = [d for d in raw_stats if d["area_ratio"] == peak_area and d["cells"] >= 1]
            for d in strong:
                d["selected"] = True
                selected.append(d["index"])

        return selected, raw_stats


def extract_live_block_centroids(
    obs: Observation,
    scene: InitialScene,
    *,
    cameras: tuple[str, ...] | None = None,
    exclude_near_xy: np.ndarray | None = None,
    exclude_r_m: float = 0.0,
) -> np.ndarray:
    """Fast (~3ms) multi-view RGB-D tabletop block centroid extractor for live gating & clearance."""
    support = scene.support
    s = max(scene.median_block_size_m, 0.020)
    h_min = max(0.015, 0.58 * scene.median_block_height_m)
    h_max = max(0.085, 1.80 * scene.median_block_height_m)
    btn_xy = scene.button_target["xyz"][:2] if scene.button_target is not None else None
    btn_r = 0.050
    if scene.button_target is not None:
        bs = np.asarray(scene.button_target["size"], dtype=np.float64)
        btn_r = max(0.032, 0.72 * float(max(bs[0], bs[1])))

    cam_names = (
        list(cameras)
        if cameras is not None
        else [v for v in ("front", "wrist") if v in obs.cameras] + [v for v in obs.cameras if v not in ("front", "wrist")]
    )
    fused: list[np.ndarray] = []
    merge_r = max(0.022, 0.65 * s)
    for cname in cam_names:
        if cname not in obs.cameras:
            continue
        ctrs = _extract_fast_block_centroids(obs.cameras[cname], support, btn_xy, btn_r, h_min, h_max, unit_size=s)
        for c in ctrs:
            if exclude_near_xy is not None and exclude_r_m > 0.0:
                if float(np.linalg.norm(c - exclude_near_xy)) < exclude_r_m:
                    continue
            if not any(float(np.linalg.norm(c - ex)) < merge_r for ex in fused):
                fused.append(c)
    return np.asarray(fused, dtype=np.float64) if fused else np.zeros((0, 2), dtype=np.float64)


def measure_tabletop_motion_m(
    prev_obs: Observation,
    cur_obs: Observation,
    scene: InitialScene,
) -> float:
    """Measure noise-immune max block-centroid displacement across stationary cameras."""
    support = scene.support
    s = max(scene.median_block_size_m, 0.020)
    h_min = max(0.016, 0.62 * scene.median_block_height_m)
    h_max = max(0.085, 1.80 * scene.median_block_height_m)
    btn_xy = scene.button_target["xyz"][:2] if scene.button_target is not None else None
    btn_r = 0.050
    if scene.button_target is not None:
        bs = np.asarray(scene.button_target["size"], dtype=np.float64)
        btn_r = max(0.032, 0.72 * float(max(bs[0], bs[1])))

    max_disp = 0.0
    for cname in prev_obs.cameras:
        if cname not in cur_obs.cameras:
            continue
        c0 = prev_obs.cameras[cname]
        c1 = cur_obs.cameras[cname]
        if float(np.max(np.abs(np.asarray(c0.camera_to_world, dtype=np.float64) - np.asarray(c1.camera_to_world, dtype=np.float64)))) > 0.0015:
            continue
        p0 = _extract_fast_block_centroids(c0, support, btn_xy, btn_r, h_min, h_max, unit_size=s)
        p1 = _extract_fast_block_centroids(c1, support, btn_xy, btn_r, h_min, h_max, unit_size=s)
        max_disp = max(max_disp, max_centroid_displacement_m(p0, p1, max(0.035, 0.90 * s)))
    return max_disp
