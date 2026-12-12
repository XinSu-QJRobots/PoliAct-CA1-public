"""Calibrated multi-view RGB-D perception: scale-adaptive layout, entities, color, and close-up boss geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy import ndimage

from poliact.contracts import Observation
from poliact.perception.color import hsv
from poliact.perception.geometry import backproject, plane, top_rectangle_yaw


@dataclass(frozen=True)
class StaticObstacle:
    """Tall static environmental obstacle (e.g., occluding pillar or barrier) detected from live RGB-D."""

    center_xy: np.ndarray
    xy_min: np.ndarray
    xy_max: np.ndarray
    top_z: float
    radius_m: float


@dataclass(frozen=True)
class ButtonAnchor:
    """Measured 3D geometry of the fixed button."""

    xyz: np.ndarray
    cap_xy: np.ndarray
    top_z: float
    size: np.ndarray
    radius_m: float


@dataclass(frozen=True)
class SceneStaticLayout:
    """Calibrated support plane, workspace bounds, fixed button, tall obstacles, and static exclusions."""

    support_center: np.ndarray
    support_normal: np.ndarray
    support_sigma_z: float
    workspace_xy_min: np.ndarray
    workspace_xy_max: np.ndarray
    button: ButtonAnchor | None
    obstacles: tuple[StaticObstacle, ...]
    excluded_static: tuple[tuple[np.ndarray, float], ...]
    robot_base_xy: np.ndarray
    home_tcp: np.ndarray

    @property
    def support_z(self) -> float:
        return float(self.support_center[2])

    def support_z_at(self, xy: np.ndarray) -> float:
        """Evaluate the tilted/shifted support plane Z at horizontal position xy."""
        nz = float(self.support_normal[2])
        if abs(nz) < 1e-6:
            return float(self.support_center[2])
        dxy = np.asarray(xy[:2], dtype=np.float64) - self.support_center[:2]
        return float(self.support_center[2] - np.dot(dxy, self.support_normal[:2]) / nz)

    def height_above_support(self, pts: np.ndarray) -> np.ndarray:
        """Signed orthogonal height of world 3D points above the calibrated support plane."""
        return (pts - self.support_center) @ self.support_normal


@dataclass
class EntityObs:
    """Single-frame calibrated 3D observation of a tabletop entity (cube or cover)."""

    xy: np.ndarray
    top_h: float  # height above support plane
    bot_h: float
    span_xy: np.ndarray  # base/overall horizontal span
    top_span_xy: np.ndarray  # upper-band horizontal span
    radius_m: float
    step_ratio: float  # top_span / base_span (< 0.80 indicates stepped cover/boss)
    views: tuple[str, ...]
    rgb_samples: np.ndarray  # (M, 3) float
    sample_weights: np.ndarray  # (M,) float
    point_count: int
    mean_saturation: float
    v_bright: float


_HUE_CENTERS: dict[str, float] = {
    "red": 0.00,
    "orange": 0.105,
    "yellow": 0.17,
    "green": 0.333,
    "cyan": 0.50,
    "blue": 0.667,
    "purple": 0.80,
}


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s)
    total = float(cdf[-1])
    if total <= 0.0:
        return float(np.median(values))
    idx = int(np.searchsorted(cdf, q * total))
    return float(v_s[min(idx, len(v_s) - 1)])


def classify_rgb_samples(
    rgb: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    v_white_ref: float = 0.90,
) -> tuple[str, dict[str, float]]:
    """Classify RGB samples into a canonical color + rich HSV stats (never zeroing real hue!)."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, 3)
    if len(arr) == 0:
        return "unknown", {"h": 0.0, "h_valid": 0.0, "s": 0.0, "v": 0.0, "v_hi": 0.0, "v_norm": 0.0}

    w = np.ones(len(arr), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 1e-6)
    h, s, v = hsv(arr)

    s_med = _weighted_quantile(s, w, 0.50)
    s_hi = _weighted_quantile(s, w, 0.78)
    v_med = _weighted_quantile(v, w, 0.50)
    v_hi = _weighted_quantile(v, w, 0.85)
    v_scale = max(float(v_white_ref), 0.25)
    v_norm_hi = float(np.clip(v_hi / v_scale, 0.0, 1.0))
    v_norm_med = float(np.clip(v_med / v_scale, 0.0, 1.0))

    # ALWAYS compute circular weighted mean hue from all pixels with measurable chromaticity (> 0.03)
    chroma_mask = s > 0.03
    if np.any(chroma_mask):
        sat_sel = s >= max(0.06, s_med * 0.6)
        if not np.any(sat_sel):
            sat_sel = chroma_mask
        hw = w[sat_sel] * (0.05 + s[sat_sel])
        angles = 2.0 * np.pi * h[sat_sel]
        mean_ang = float(np.arctan2(np.sum(hw * np.sin(angles)), np.sum(hw * np.cos(angles))))
        h_mean = (mean_ang / (2.0 * np.pi)) % 1.0
        h_valid = 1.0
    else:
        h_mean = 0.0
        h_valid = 0.0

    stats = {
        "h": float(h_mean),
        "h_valid": float(h_valid),
        "s": float(s_med),
        "s_hi": float(s_hi),
        "v": float(v_med),
        "v_hi": float(v_hi),
        "v_norm": float(v_norm_hi if v_norm_hi > 0.62 else v_norm_med),
    }

    if s_med < 0.20 and s_hi < 0.28:
        v_ref = stats["v_norm"]
        if v_ref < 0.34:
            return "black", stats
        if v_ref < 0.72:
            return "gray", stats
        return "white", stats

    if (h_mean >= 0.88 or h_mean < 0.03) and s_med < 0.50 and v_norm_hi > 0.68:
        return "pink", stats
    if 0.035 <= h_mean < 0.135 and v_norm_hi < 0.52:
        return "brown", stats

    if h_mean < 0.048 or h_mean >= 0.92:
        return "red", stats
    if h_mean < 0.140:
        return "orange", stats
    if h_mean < 0.230:
        return "yellow", stats
    if h_mean < 0.460:
        return "green", stats
    if h_mean < 0.560:
        return "cyan", stats
    if h_mean < 0.735:
        return "blue", stats
    return "purple", stats


def color_distance(stats: dict[str, float], target_color: str) -> float:
    """Continuous perceptual distance in [0, 1] using preserved hue and scene-normalized brightness."""
    s = float(stats.get("s", 0.0))
    s_hi = float(stats.get("s_hi", s))
    v_norm = float(stats.get("v_norm", stats.get("v_hi", stats.get("v", 0.0))))
    h = float(stats.get("h", 0.0))
    h_valid = float(stats.get("h_valid", 1.0))

    if target_color in ("white", "gray", "black"):
        v_goal = {"black": 0.14, "gray": 0.52, "white": 0.92}[target_color]
        return float(min(1.0, 0.75 * s + 0.80 * abs(v_norm - v_goal)))

    if h_valid < 0.5:
        # Purely achromatic surface (S <= 0.03) has high distance to every chromatic target
        return 0.95

    if target_color == "pink":
        dh = min(abs(h - 0.94), 1.0 - abs(h - 0.94))
        return float(min(1.0, 2.4 * dh + 0.45 * abs(s - 0.36) + 0.35 * max(0.0, 0.65 - v_norm)))
    if target_color == "brown":
        dh = min(abs(h - 0.08), 1.0 - abs(h - 0.08))
        return float(min(1.0, 2.4 * dh + 0.45 * max(0.0, v_norm - 0.54) + 0.4 * max(0.0, 0.22 - s)))

    center = _HUE_CENTERS.get(target_color)
    if center is None:
        return 1.0
    dh = min(abs(h - center), 1.0 - abs(h - center))
    # Gentle saturation penalty so glare-washed / pastel chromatic cubes stay recoverable via hue!
    sat_pen = max(0.0, 0.22 - max(s, 0.8 * s_hi)) * 1.1
    return float(min(1.0, 2.8 * dh + sat_pen))


def _cluster_xy_points(
    pts: np.ndarray,
    cell_m: float,
    min_points: int,
) -> list[np.ndarray]:
    """2D grid connected-component clustering returning boolean masks into pts."""
    if len(pts) < min_points:
        return []
    xy = pts[:, :2]
    mn = xy.min(axis=0)
    ix = np.floor((xy[:, 0] - mn[0]) / cell_m).astype(np.int32)
    iy = np.floor((xy[:, 1] - mn[1]) / cell_m).astype(np.int32)
    gx = int(ix.max()) + 3
    gy = int(iy.max()) + 3
    if gx > 600 or gy > 600:
        return []
    grid = np.zeros((gx, gy), dtype=np.int32)
    grid[ix + 1, iy + 1] = 1
    labels, n = ndimage.label(grid, structure=np.ones((3, 3), dtype=np.int32))
    if n == 0:
        return []
    pt_lbl = labels[ix + 1, iy + 1]
    counts = np.bincount(pt_lbl)
    return [pt_lbl == cid for cid in range(1, n + 1) if counts[cid] >= min_points]


def _dist_point_to_segment_3d(pts: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Euclidean distance from each 3D point in pts to segment [p0, p1]."""
    v = p1 - p0
    v_sq = float(np.dot(v, v))
    if v_sq < 1e-9:
        return np.linalg.norm(pts - p0, axis=1)
    t = np.clip(((pts - p0) @ v) / v_sq, 0.0, 1.0)
    closest = p0 + np.outer(t, v)
    return np.linalg.norm(pts - closest, axis=1)


def _backproject_view_filtered(
    obs: Observation,
    view: str,
    support_center: np.ndarray,
    support_normal: np.ndarray,
    *,
    h_min: float,
    h_max: float,
    stride: int = 1,
    mask_arm: bool = True,
    robot_base_xy: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backproject one calibrated camera, removing mounted gripper fingers and robot wrist/forearm capsule."""
    if view not in obs.cameras:
        e3 = np.empty((0, 3), dtype=np.float64)
        e2 = np.empty((0, 2), dtype=np.int32)
        return e3, e3, e2
    cam = obs.cameras[view]
    pts, uv = backproject(cam, stride=stride)
    if len(pts) == 0:
        e3 = np.empty((0, 3), dtype=np.float64)
        e2 = np.empty((0, 2), dtype=np.int32)
        return e3, e3, e2

    depths = cam.depth_m[uv[:, 1], uv[:, 0]]
    rgb = cam.rgb[uv[:, 1], uv[:, 0]].astype(np.float64)
    h_rel = (pts - support_center) @ support_normal
    keep = np.isfinite(pts).all(axis=1) & (depths < 2.8) & (h_rel >= h_min) & (h_rel <= h_max)

    # Mounted wrist camera always sees its own gripper fingers at short range
    if view == "wrist":
        keep &= depths >= 0.115

    # Mask robot wrist shaft AND forearm capsule when arm enters tabletop height zone
    if mask_arm and np.any(keep):
        tcp = np.asarray(obs.tcp[:3], dtype=np.float64)
        tcp_h = float(np.dot(tcp - support_center, support_normal))
        if tcp_h < h_max + 0.25:
            p_sub = pts[keep]
            # Vertical wrist/gripper shaft extending upward from TCP
            d_xy = np.linalg.norm(p_sub[:, :2] - tcp[:2], axis=1)
            in_wrist = (d_xy < 0.088) & (p_sub[:, 2] > tcp[2] - 0.025)
            # Forearm capsule extending from wrist back toward measured robot base
            if robot_base_xy is not None:
                p_wrist = tcp + support_normal * 0.09
                p_elbow = np.array(
                    [
                        0.45 * tcp[0] + 0.55 * float(robot_base_xy[0]),
                        0.45 * tcp[1] + 0.55 * float(robot_base_xy[1]),
                        max(float(tcp[2]) + 0.26, float(support_center[2]) + 0.34),
                    ],
                    dtype=np.float64,
                )
                in_arm = (_dist_point_to_segment_3d(p_sub, p_wrist, p_elbow) < 0.095) & (
                    p_sub[:, 2] > tcp[2] + 0.025
                )
                in_wrist = in_wrist | in_arm
            keep_idx = np.flatnonzero(keep)
            keep[keep_idx[in_wrist]] = False

    return pts[keep], rgb[keep], uv[keep]


def _estimate_support_plane(obs: Observation, perception: Any) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit calibrated support plane, measure empirical Z noise floor, and measure tabletop XY bounds."""
    sup = perception.estimate_support(obs)
    if sup is not None:
        center = np.asarray(sup["center"], dtype=np.float64)
        normal = np.asarray(sup["normal"], dtype=np.float64)
        sigma = float(sup.get("rms", 0.001))
    else:
        all_pts = []
        for cam in obs.cameras.values():
            p, _ = backproject(cam, stride=3)
            if len(p):
                all_pts.append(p)
        cloud = np.vstack(all_pts) if all_pts else np.zeros((0, 3))
        fit = plane(cloud, tolerance=0.006, trials=160, normal=[0, 0, 1], min_alignment=0.95)
        center = np.asarray(fit["center"], dtype=np.float64)
        normal = np.asarray(fit["normal"], dtype=np.float64)
        sigma = float(fit.get("rms", 0.001))

    if normal[2] < 0:
        normal = -normal
    normal = normal / max(float(np.linalg.norm(normal)), 1e-9)

    # Measure empirical plane noise and physical tabletop extent directly from support inliers
    table_xy: list[np.ndarray] = []
    near_h: list[np.ndarray] = []
    for cam in obs.cameras.values():
        p, _ = backproject(cam, stride=3)
        if len(p) == 0:
            continue
        h = (p - center) @ normal
        m = np.isfinite(h) & (np.abs(h) < 0.016)
        if np.any(m):
            near_h.append(h[m])
            table_xy.append(p[m, :2])
    if near_h:
        all_h = np.concatenate(near_h)
        mad_sigma = float(1.4826 * np.median(np.abs(all_h - np.median(all_h))))
        sigma = max(sigma, mad_sigma, 0.0005)
    sigma = min(sigma, 0.008)

    if table_xy:
        txy = np.vstack(table_xy)
        ws_min = np.quantile(txy, 0.005, axis=0) - 0.04
        ws_max = np.quantile(txy, 0.995, axis=0) + 0.04
    else:
        home_xy = np.asarray(obs.tcp[:2], dtype=np.float64)
        ws_min = home_xy - 0.65
        ws_max = home_xy + 0.65
    return center, normal, sigma, ws_min, ws_max


def estimate_static_layout(
    obs: Observation,
    perception: Any,
    *,
    prior_layout: SceneStaticLayout | None = None,
) -> SceneStaticLayout:
    """Measure calibrated support plane, fixed button (via dimensionless aspect/step), and tall/wide obstacles."""
    if prior_layout is None:
        sup_center, sup_normal, sigma, ws_min, ws_max = _estimate_support_plane(obs, perception)
        home_tcp = np.asarray(obs.tcp, dtype=np.float64).copy()
    else:
        sup_center = prior_layout.support_center
        sup_normal = prior_layout.support_normal
        sigma = prior_layout.support_sigma_z
        ws_min = prior_layout.workspace_xy_min
        ws_max = prior_layout.workspace_xy_max
        home_tcp = prior_layout.home_tcp

    h_floor = max(0.010, 3.8 * sigma)
    pts_list: list[np.ndarray] = []
    is_front_top: list[np.ndarray] = []
    is_wrist_pt: list[np.ndarray] = []
    for view in ("front", "wrist"):
        p, _, uv = _backproject_view_filtered(
            obs,
            view,
            sup_center,
            sup_normal,
            h_min=h_floor,
            h_max=0.55,
            stride=1,
            mask_arm=False,
        )
        if len(p):
            in_ws = (
                (p[:, 0] >= ws_min[0])
                & (p[:, 0] <= ws_max[0])
                & (p[:, 1] >= ws_min[1])
                & (p[:, 1] <= ws_max[1])
            )
            p, uv = p[in_ws], uv[in_ws]
        if len(p):
            pts_list.append(p)
            is_front_top.append((uv[:, 1] <= 2) if view == "front" else np.zeros(len(p), dtype=bool))
            is_wrist_pt.append(np.full(len(p), view == "wrist", dtype=bool))

    default_base = np.array([float(ws_min[0]), float(home_tcp[1])], dtype=np.float64)
    if not pts_list:
        return SceneStaticLayout(
            sup_center, sup_normal, sigma, ws_min, ws_max, None, (), (), default_base, home_tcp
        )

    all_p = np.vstack(pts_list)
    all_top = np.concatenate(is_front_top)
    all_w = np.concatenate(is_wrist_pt)
    # Exclude gripper/hand points near current elevated TCP
    cur_tcp = np.asarray(obs.tcp[:3], dtype=np.float64)
    d_tcp = np.linalg.norm(all_p[:, :2] - cur_tcp[:2], axis=1)
    keep = ~((d_tcp < 0.14) & (all_p[:, 2] > cur_tcp[2] - 0.12))
    all_p, all_top, all_w = all_p[keep], all_top[keep], all_w[keep]

    masks = _cluster_xy_points(all_p, cell_m=0.014, min_points=28)
    obstacles: list[StaticObstacle] = []
    excluded_static: list[tuple[np.ndarray, float]] = []
    robot_base_xy = default_base.copy()
    button_candidates: list[tuple[float, ButtonAnchor, float]] = []
    fallback_low_candidates: list[tuple[float, ButtonAnchor, float]] = []

    for m in masks:
        cp = all_p[m]
        ch = (cp - sup_center) @ sup_normal
        xy_min = np.quantile(cp[:, :2], 0.02, axis=0)
        xy_max = np.quantile(cp[:, :2], 0.98, axis=0)
        span = xy_max - xy_min
        center_xy = 0.5 * (xy_min + xy_max)
        top_h = float(np.quantile(ch, 0.97))
        top_z = float(np.quantile(cp[:, 2], 0.97))
        radius = float(0.5 * np.hypot(span[0], span[1]))
        touches_top = bool(np.any(all_top[m]))
        has_wrist = bool(np.any(all_w[m]))

        # Identify robot pedestal/base: clipped at the top border of front camera at pedestal height
        # (interior tall pillars reach higher and/or sit cleanly inside the workspace away from top border)
        if touches_top and top_h < 0.16:
            robot_base_xy = center_xy.copy()
            if radius <= 0.25:
                excluded_static.append((center_xy.copy(), max(radius + 0.040, 0.080)))
            continue
        near_table_edge = bool(
            center_xy[0] < ws_min[0] + 0.14
            or center_xy[0] > ws_max[0] - 0.04
            or center_xy[1] < ws_min[1] + 0.04
            or center_xy[1] > ws_max[1] - 0.04
        )
        if touches_top and near_table_edge and not has_wrist:
            robot_base_xy = center_xy.copy()
            if radius <= 0.25:
                excluded_static.append((center_xy.copy(), max(radius + 0.040, 0.080)))
            continue

        # Tall or wide static environmental obstacle (pillar, tall post, or wide partition/wall!)
        # Masked tightly via exact padded XY AABB in extract_frame_entities (no circular radius dead-zone!).
        if top_h >= 0.115:
            obstacles.append(
                StaticObstacle(
                    center_xy=center_xy.copy(),
                    xy_min=xy_min.copy(),
                    xy_max=xy_max.copy(),
                    top_z=top_z,
                    radius_m=max(radius, 0.025),
                )
            )
            continue

        # Dimensionless geometric signature of a fixed button vs cubes & covers (Sim(3) scale-invariant!):
        # Button is wider than it is tall (height / mean_span < 0.72) AND stepped (cap narrower than base),
        # whereas cubes (~1.0 aspect, unstepped) and covers (~1.05+ aspect) are taller relative to footprint.
        mean_span = float(0.5 * (span[0] + span[1]))
        if mean_span < 0.018 or top_h < 0.010 or top_h > 0.115:
            continue

        aspect_h_w = top_h / max(mean_span, 1e-6)
        cap_band = max(0.0045, 2.0 * sigma)
        cap_m = ch >= top_h - cap_band
        cap_pts = cp[cap_m] if int(cap_m.sum()) >= 10 else cp
        cap_xy = 0.5 * (np.quantile(cap_pts[:, :2], 0.05, axis=0) + np.quantile(cap_pts[:, :2], 0.95, axis=0))
        cap_span = np.quantile(cap_pts[:, :2], 0.95, axis=0) - np.quantile(cap_pts[:, :2], 0.05, axis=0)
        cap_top = float(np.median(cap_pts[:, 2]))
        step_ratio = float(np.mean(cap_span)) / max(mean_span, 1e-6)
        sq_pen = abs(float(span[0]) - float(span[1])) / max(mean_span, 1e-6)

        anchor = ButtonAnchor(
            xyz=np.array([cap_xy[0], cap_xy[1], 0.5 * (float(sup_center[2]) + cap_top)], dtype=np.float64),
            cap_xy=cap_xy.copy(),
            top_z=cap_top,
            size=np.array([span[0], span[1], top_h], dtype=np.float64),
            radius_m=max(radius, 0.022),
        )
        ex_rad = max(radius + 0.012, 0.042)

        # Primary button signature: low flat/stepped profile (aspect < 0.74, roughly square footprint)
        if aspect_h_w < 0.74 and sq_pen < 0.45:
            # Prefer stepped plunger (step_ratio ~0.5-0.8) and flatter profile over cubic/merged blobs
            score = 2.0 * aspect_h_w + 1.2 * step_ratio + 0.8 * sq_pen
            button_candidates.append((score, anchor, ex_rad))
        elif top_h < 0.090 and sq_pen < 0.45:
            # Keep only as sole-object fallback (never exclude Frame-0 cubes!)
            fallback_low_candidates.append((aspect_h_w + sq_pen, anchor, ex_rad))

    button: ButtonAnchor | None = None
    if button_candidates:
        _, button, btn_ex_rad = min(button_candidates, key=lambda x: x[0])
        excluded_static.append((button.cap_xy.copy(), btn_ex_rad))
    elif len(fallback_low_candidates) == 1:
        _, button, btn_ex_rad = fallback_low_candidates[0]
        excluded_static.append((button.cap_xy.copy(), btn_ex_rad))

    # Preserve previously found button/obstacles when re-observing later frames
    if prior_layout is not None:
        if button is None:
            button = prior_layout.button
        if not obstacles and prior_layout.obstacles:
            obstacles = list(prior_layout.obstacles)

    return SceneStaticLayout(
        support_center=sup_center,
        support_normal=sup_normal,
        support_sigma_z=sigma,
        workspace_xy_min=ws_min,
        workspace_xy_max=ws_max,
        button=button,
        obstacles=tuple(obstacles),
        excluded_static=tuple(excluded_static),
        robot_base_xy=robot_base_xy,
        home_tcp=home_tcp,
    )


def _summarize_entity_cluster(
    cp: np.ndarray,
    cr: np.ndarray,
    cv: np.ndarray,
    ch: np.ndarray,
    sigma: float,
) -> EntityObs | None:
    """Build a scale-adaptive EntityObs from one segmented 3D tabletop point cluster."""
    if len(cp) < 12:
        return None
    top_h = float(np.quantile(ch, 0.95))
    bot_h = float(np.quantile(ch, 0.05))
    if top_h < 0.012:
        return None
    xy_min = np.quantile(cp[:, :2], 0.02, axis=0)
    xy_max = np.quantile(cp[:, :2], 0.98, axis=0)
    span = xy_max - xy_min
    if float(np.min(span)) < 0.008 or float(np.max(span)) > 0.16:
        return None

    # Measure upper-surface horizontal span vs overall span to quantify stepped cover geometry
    upper_m = ch >= max(top_h * 0.72, top_h - max(0.010, 3.0 * sigma))
    up = cp[upper_m] if int(upper_m.sum()) >= 8 else cp
    top_span = np.quantile(up[:, :2], 0.97, axis=0) - np.quantile(up[:, :2], 0.03, axis=0)
    cxy = 0.5 * (np.quantile(up[:, :2], 0.03, axis=0) + np.quantile(up[:, :2], 0.97, axis=0))
    step_ratio = float(np.mean(top_span)) / max(float(np.mean(span)), 1e-6)
    radius = float(0.5 * np.hypot(span[0], span[1]))
    vset = tuple(v for vid, v in enumerate(("front", "wrist")) if np.any(cv == vid))

    # Extract clean interior top-face pixels for color estimation
    top_face = ch >= top_h - max(0.008, 2.5 * sigma)
    dist_c = np.linalg.norm(cp[:, :2] - cxy, axis=1)
    r_lim = max(0.008, 0.42 * float(np.min(top_span)))
    core = top_face & (dist_c <= r_lim)
    if int(core.sum()) < 10:
        core = top_face if int(top_face.sum()) >= 10 else np.ones(len(cp), dtype=bool)

    sel_rgb = cr[core]
    sel_vid = cv[core]
    sel_w = np.where(sel_vid == 1, 2.0, 1.0)
    if len(sel_rgb) > 64:
        idx = np.linspace(0, len(sel_rgb) - 1, 64, dtype=np.int32)
        sel_rgb = sel_rgb[idx]
        sel_w = sel_w[idx]

    _, s_arr, v_arr = hsv(sel_rgb)
    mean_sat = float(np.median(s_arr)) if len(s_arr) else 0.0
    v_bright = float(np.quantile(v_arr, 0.85)) if len(v_arr) else 0.0

    return EntityObs(
        xy=cxy.astype(np.float64),
        top_h=top_h,
        bot_h=bot_h,
        span_xy=span.astype(np.float64),
        top_span_xy=top_span.astype(np.float64),
        radius_m=radius,
        step_ratio=step_ratio,
        views=vset,
        rgb_samples=sel_rgb,
        sample_weights=sel_w,
        point_count=int(len(cp)),
        mean_saturation=mean_sat,
        v_bright=v_bright,
    )


def extract_frame_entities(
    obs: Observation,
    layout: SceneStaticLayout,
) -> list[EntityObs]:
    """Segment all live calibrated tabletop entities (cubes & covers) with scale-invariant merged-skirt splitting."""
    sig = layout.support_sigma_z
    h_floor = max(0.009, 3.8 * sig)
    # Wide vertical range (up to 0.22m above support) handles scaled covers/cups without clipping!
    h_ceil = 0.22

    pts_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    vid_list: list[np.ndarray] = []
    for vid, view in enumerate(("front", "wrist")):
        p, r, _ = _backproject_view_filtered(
            obs,
            view,
            layout.support_center,
            layout.support_normal,
            h_min=h_floor,
            h_max=h_ceil,
            stride=1,
            mask_arm=True,
            robot_base_xy=layout.robot_base_xy,
        )
        if len(p) == 0:
            continue
        # Restrict to measured tabletop support extent (E(3)/Sim(3) equivariant, zero hardcoded home radius)
        keep = (
            (p[:, 0] >= layout.workspace_xy_min[0])
            & (p[:, 0] <= layout.workspace_xy_max[0])
            & (p[:, 1] >= layout.workspace_xy_min[1])
            & (p[:, 1] <= layout.workspace_xy_max[1])
        )
        # Mask static button, obstacles, and robot base using exact AABBs/radii
        for ex_xy, ex_rad in layout.excluded_static:
            keep &= np.linalg.norm(p[:, :2] - ex_xy, axis=1) > ex_rad
        for ob in layout.obstacles:
            pad = 0.015
            in_ob = (
                (p[:, 0] >= ob.xy_min[0] - pad)
                & (p[:, 0] <= ob.xy_max[0] + pad)
                & (p[:, 1] >= ob.xy_min[1] - pad)
                & (p[:, 1] <= ob.xy_max[1] + pad)
            )
            keep &= ~in_ob
        if np.any(keep):
            pts_list.append(p[keep])
            rgb_list.append(r[keep])
            vid_list.append(np.full(int(keep.sum()), vid, dtype=np.int32))

    if not pts_list:
        return []

    all_p = np.vstack(pts_list)
    all_r = np.vstack(rgb_list)
    all_v = np.concatenate(vid_list)
    all_h = layout.height_above_support(all_p)

    # Stage 1: coarse 3D XY connected components
    raw_masks = _cluster_xy_points(all_p, cell_m=0.008, min_points=14)
    entities: list[EntityObs] = []

    for m in raw_masks:
        cp, cr, cv, ch = all_p[m], all_r[m], all_v[m], all_h[m]
        span = np.quantile(cp[:, :2], 0.98, axis=0) - np.quantile(cp[:, :2], 0.02, axis=0)
        local_top = float(np.quantile(ch, 0.96))

        # Check if multiple covers/objects are touching at their lower skirts (oversized or multi-peak XY blob)
        if float(np.max(span)) > 0.095:
            # Scale-invariant upper-fraction split: cluster the top 28% height band of THIS blob!
            upper_cut = max(h_floor + 0.005, 0.72 * local_top)
            up_m = ch >= upper_cut
            up_masks = _cluster_xy_points(cp[up_m], cell_m=0.008, min_points=12) if int(up_m.sum()) >= 12 else []
            if len(up_masks) >= 1:
                up_pts = cp[up_m]
                centers = [
                    0.5 * (np.quantile(up_pts[um, :2], 0.05, axis=0) + np.quantile(up_pts[um, :2], 0.95, axis=0))
                    for um in up_masks
                ]
                # Assign every point in the merged blob to its nearest upper-peak center (Voronoi split)
                c_arr = np.vstack(centers)
                dists = np.linalg.norm(cp[:, None, :2] - c_arr[None, :, :], axis=2)
                assign = np.argmin(dists, axis=1)
                min_d = np.min(dists, axis=1)
                assigned_any = np.zeros(len(cp), dtype=bool)
                for ci in range(len(centers)):
                    # Limit Voronoi cell to plausible single-object radius around peak
                    sub = (assign == ci) & (min_d < 0.075)
                    if int(sub.sum()) >= 14:
                        assigned_any |= sub
                        ent = _summarize_entity_cluster(cp[sub], cr[sub], cv[sub], ch[sub], sig)
                        if ent is not None:
                            entities.append(ent)
                # Also salvage any shorter uncovered cube sitting right beside a touching cover!
                rem = ~assigned_any
                if int(rem.sum()) >= 14:
                    for rm in _cluster_xy_points(cp[rem], cell_m=0.008, min_points=14):
                        idx = np.flatnonzero(rem)[rm]
                        ent = _summarize_entity_cluster(cp[idx], cr[idx], cv[idx], ch[idx], sig)
                        if ent is not None:
                            entities.append(ent)
                continue

        ent = _summarize_entity_cluster(cp, cr, cv, ch, sig)
        if ent is not None:
            # Reject mid-air floating robot arm/wrist fragments near the TCP/forearm corridor
            d_tcp = float(np.linalg.norm(ent.xy - obs.tcp[:2]))
            if ent.bot_h > 0.055 and (d_tcp < 0.16 or ent.top_h > 0.14):
                continue
            entities.append(ent)

    return entities


def _choose_clearance_yaw(
    base_yaw: float,
    current_yaw: float,
    target_xy: np.ndarray,
    neighbors: list[tuple[np.ndarray, float]],
    obstacles: tuple[StaticObstacle, ...],
) -> float:
    """Pick the C4-equivalent square grasp yaw maximizing Minkowski open-jaw clearance from neighbors/obstacles."""
    best_axis_yaw = base_yaw
    best_score = -1e9
    # Panda open gripper half-width along jaw axis (~4.8cm) and finger thickness perpendicular (~1.5cm)
    jaw_half_m = 0.048
    perp_half_m = 0.015

    for k in (0, 1):
        cand = base_yaw + k * (np.pi / 2.0)
        jaw_dir = np.array([-np.sin(cand), np.cos(cand)], dtype=np.float64)
        min_clear = 1.0
        for nxy, nrad in neighbors:
            rel = nxy - target_xy
            dist = float(np.linalg.norm(rel))
            if dist < 0.020 or dist > nrad + 0.14:
                continue
            proj_jaw = abs(float(np.dot(rel, jaw_dir)))
            proj_perp = float(np.sqrt(max(0.0, dist * dist - proj_jaw * proj_jaw)))
            eff = max(proj_jaw - (jaw_half_m + nrad), proj_perp - (perp_half_m + nrad))
            min_clear = min(min_clear, eff)
        for obs in obstacles:
            # Exact closest point on obstacle XY AABB so wide thin barriers don't distort jaw clearance
            closest = np.clip(target_xy, obs.xy_min, obs.xy_max)
            rel = closest - target_xy
            dist = float(np.linalg.norm(rel))
            if dist < 0.16:
                proj_jaw = abs(float(np.dot(rel, jaw_dir)))
                proj_perp = float(np.sqrt(max(0.0, dist * dist - proj_jaw * proj_jaw)))
                eff = max(proj_jaw - jaw_half_m, proj_perp - perp_half_m)
                min_clear = min(min_clear, eff)
        nearest_equiv = min(
            (cand + m * np.pi for m in (-2, -1, 0, 1, 2)),
            key=lambda y: abs(np.arctan2(np.sin(y - current_yaw), np.cos(y - current_yaw))),
        )
        rot_cost = abs(float(np.arctan2(np.sin(nearest_equiv - current_yaw), np.cos(nearest_equiv - current_yaw))))
        score = min(min_clear, 0.025) - 0.002 * rot_cost
        if score > best_score:
            best_score = score
            best_axis_yaw = nearest_equiv

    return float(
        current_yaw + np.arctan2(np.sin(best_axis_yaw - current_yaw), np.cos(best_axis_yaw - current_yaw))
    )


def measure_cover_boss_closeup(
    obs: Observation,
    approx_xy: np.ndarray,
    layout: SceneStaticLayout,
    current_yaw: float,
    neighbors: list[tuple[np.ndarray, float]],
    *,
    expected_radius_m: float = 0.042,
    expected_height_m: float = 0.075,
) -> dict[str, Any] | None:
    """Re-anchor a cover's upper grasp boss live from close-up RGB-D; returns None if unmeasured (never fabricates!)."""
    search_rad = float(np.clip(max(expected_radius_m * 1.15, 0.048), 0.042, 0.085))
    h_ceil = float(max(0.14, expected_height_m + 0.06))
    sig = layout.support_sigma_z
    sup_z = layout.support_z_at(approx_xy)

    pts_w, _, uv_w = _backproject_view_filtered(
        obs,
        "wrist",
        layout.support_center,
        layout.support_normal,
        h_min=max(0.010, 3.5 * sig),
        h_max=h_ceil,
        stride=1,
        mask_arm=False,
    )
    pts_f, _, uv_f = _backproject_view_filtered(
        obs,
        "front",
        layout.support_center,
        layout.support_normal,
        h_min=max(0.010, 3.5 * sig),
        h_max=h_ceil,
        stride=1,
        mask_arm=True,
        robot_base_xy=layout.robot_base_xy,
    )

    mw = (np.linalg.norm(pts_w[:, :2] - approx_xy, axis=1) < search_rad) if len(pts_w) else np.zeros(0, dtype=bool)
    mf = (np.linalg.norm(pts_f[:, :2] - approx_xy, axis=1) < search_rad) if len(pts_f) else np.zeros(0, dtype=bool)
    near_w, uvw = (pts_w[mw], uv_w[mw]) if np.any(mw) else (np.empty((0, 3)), np.empty((0, 2), dtype=np.int32))
    near_f, _ = (pts_f[mf], uv_f[mf]) if np.any(mf) else (np.empty((0, 3)), np.empty((0, 2), dtype=np.int32))

    # Prefer clean non-truncated wrist view when available; otherwise fuse both calibrated views
    wrist_clean = False
    if len(near_w) >= 100 and "wrist" in obs.cameras:
        h_w, w_w = obs.cameras["wrist"].depth_m.shape
        margin = 6
        z_top_w = float(np.quantile(near_w[:, 2], 0.98))
        top_w = near_w[:, 2] >= z_top_w - max(0.005, 2.0 * sig)
        if np.any(top_w):
            uv_top = uvw[top_w]
            touches_edge = bool(
                np.any(uv_top[:, 0] <= margin)
                or np.any(uv_top[:, 0] >= w_w - 1 - margin)
                or np.any(uv_top[:, 1] <= margin)
                or np.any(uv_top[:, 1] >= h_w - 1 - margin)
            )
            wrist_clean = not touches_edge and int(top_w.sum()) >= 50

    if wrist_clean:
        cloud = near_w
    elif len(near_w) + len(near_f) >= 24:
        cloud = np.vstack([near_w, near_f]) if len(near_w) and len(near_f) else (near_w if len(near_w) else near_f)
    else:
        return None

    # Isolate the top boss connected component closest to approx_xy
    z_top = float(np.quantile(cloud[:, 2], 0.98))
    band = max(0.005, 2.2 * sig)
    top_band = cloud[cloud[:, 2] >= z_top - band]
    masks = _cluster_xy_points(top_band, cell_m=0.005, min_points=10)
    if masks:
        best_m = min(
            masks,
            key=lambda m: float(np.linalg.norm(np.mean(top_band[m, :2], axis=0) - approx_xy)),
        )
        top_pts = top_band[best_m]
    else:
        top_pts = top_band

    if len(top_pts) < 10:
        top_pts = cloud[cloud[:, 2] >= z_top - max(0.012, 3.0 * sig)]
    if len(top_pts) < 10:
        return None

    top_z = float(np.median(top_pts[:, 2]))
    cover_h = top_z - sup_z
    if cover_h < 0.015:
        return None
    boss_xy = 0.5 * (np.quantile(top_pts[:, :2], 0.03, axis=0) + np.quantile(top_pts[:, :2], 0.97, axis=0))
    boss_span = np.quantile(top_pts[:, :2], 0.97, axis=0) - np.quantile(top_pts[:, :2], 0.03, axis=0)

    # Adaptively locate lower shoulder shelf (Sim(3) scale-equivariant grasp depth!)
    local = cloud[np.linalg.norm(cloud[:, :2] - boss_xy, axis=1) < search_rad]
    below = local[(local[:, 2] < top_z - 0.007) & (local[:, 2] > sup_z + 0.012)]
    # Default scale-proportional grasp depth (15% of measured cover height, clamped to sensible finger length)
    contact_depth_m = float(np.clip(0.15 * cover_h, 0.007, 0.018))
    if len(below) >= 35:
        bins = np.arange(sup_z + 0.012, top_z - 0.005, 0.003)
        if len(bins) >= 2:
            hist, edges = np.histogram(below[:, 2], bins=bins)
            peak_i = int(np.argmax(hist))
            if hist[peak_i] >= max(18, 0.14 * len(below)):
                shoulder_z = float(0.5 * (edges[peak_i] + edges[peak_i + 1]))
                boss_h = top_z - shoulder_z
                if 0.010 <= boss_h <= 0.060:
                    contact_depth_m = float(np.clip(0.48 * boss_h, 0.006, 0.022))

    # Estimate square boss orientation via framework top_rectangle_yaw + C4 Minkowski clearance
    try:
        base_yaw = top_rectangle_yaw(obs, {"points_world_m": top_pts}, current_yaw)
        chosen_yaw = _choose_clearance_yaw(base_yaw, current_yaw, boss_xy, neighbors, layout.obstacles)
    except Exception:
        chosen_yaw = current_yaw

    return {
        "id": f"cover_{boss_xy[0]:+.3f}_{boss_xy[1]:+.3f}",
        "xyz": np.array([boss_xy[0], boss_xy[1], 0.5 * (sup_z + top_z)], dtype=np.float64),
        "top_z": top_z,
        "bottom_z": sup_z,
        "size": np.array([float(boss_span[0]), float(boss_span[1]), cover_h], dtype=np.float64),
        "yaw": chosen_yaw,
        "contact_depth_m": contact_depth_m,
        "measured": True,
    }
