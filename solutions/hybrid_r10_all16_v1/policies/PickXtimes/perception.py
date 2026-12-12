"""Rotation-invariant, color-agnostic, geometry-grounded RGB-D scene perception for PickXtimes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import ConvexHull

from poliact.contracts import Detection, NeedObservation, Observation
from poliact.perception import color as pcolor
from poliact.perception import geometry as pgeom
from poliact.perception.scene import Perception, PerceptionConfig


_CANONICAL_HUE_CENTER: dict[str, float] = {
    "red": 0.0,
    "orange": 0.065,
    "yellow": 0.145,
    "green": 0.33,
    "cyan": 0.50,
    "blue": 0.65,
    "purple": 0.80,
    "pink": 0.94,
}


def _color_match_components(rgb: np.ndarray, target_color: str) -> tuple[float, float]:
    """Return (overall_score, chromatic_compat) in [0, 1], with smooth falloffs under shadow & glare."""
    arr = np.asarray(rgb, dtype=np.float64).reshape(1, 1, 3)
    h, s, v = pcolor.hsv(np.clip(arr, 0, 255).astype(np.uint8))
    hv, sv, vv = float(h[0, 0]), float(s[0, 0]), float(v[0, 0])

    if target_color == "black":
        # Smooth darkness & achromaticity curves (glared black v=0.43 stays clearly positive)
        val_sim = float(np.exp(-0.5 * (vv / 0.38) ** 2))
        achrom = float(np.exp(-0.5 * (sv / 0.35) ** 2))
        sc = val_sim * achrom
        return sc, sc
    if target_color == "white":
        # Smooth lightness & achromaticity curves (shadowed white v=0.47 stays clearly positive)
        val_sim = float(np.exp(-0.5 * ((1.0 - vv) / 0.44) ** 2))
        achrom = float(np.exp(-0.5 * (sv / 0.30) ** 2))
        sc = val_sim * achrom
        return sc, sc
    if target_color == "gray":
        val_sim = float(np.exp(-0.5 * ((vv - 0.55) / 0.38) ** 2))
        achrom = float(np.exp(-0.5 * (sv / 0.30) ** 2))
        sc = val_sim * achrom
        return sc, sc

    if target_color == "pink":
        dh = min(abs(hv - 0.95), 1.0 - abs(hv - 0.95))
        hue_sim = float(np.exp(-0.5 * (dh / 0.095) ** 2))
        sat_fac = float(np.clip(sv / 0.22, 0.12, 1.0)) if sv >= 0.015 else 0.0
        val_fac = float(np.clip((vv - 0.20) / 0.40, 0.15, 1.0)) if vv >= 0.08 else 0.0
        return hue_sim * sat_fac * val_fac, hue_sim * (1.0 if sv >= 0.015 and vv >= 0.08 else 0.0)

    center = _CANONICAL_HUE_CENTER.get(target_color)
    if center is None:
        return 0.0, 0.0
    dh = abs(hv - center)
    dh = min(dh, 1.0 - dh)
    hue_sim = float(np.exp(-0.5 * (dh / 0.090) ** 2))
    # Smooth illumination/glare attenuation: stays clearly positive under shadows or heavy glare (s >= 0.015)
    sat_fac = float(np.clip(sv / 0.25, 0.10, 1.0)) if sv >= 0.015 else 0.0
    val_fac = float(np.clip(vv / 0.22, 0.12, 1.0)) if vv >= 0.03 else 0.0
    return hue_sim * sat_fac * val_fac, hue_sim * (1.0 if (sv >= 0.015 and vv >= 0.03) else 0.0)


def _oriented_footprint(det: Detection, obs: Observation | None = None, support_z: float | None = None) -> tuple[float, float]:
    """SO(2)-rotation-invariant (major_m, minor_m) planar extent via 2D PCA of observed points."""
    if obs is not None and det.views:
        # Pick best available view for planar footprint (wrist overhead preferred over oblique front)
        for cname in ("wrist", "front"):
            if cname in det.views and cname in obs.cameras:
                cam = obs.cameras[cname]
                pts, _ = pgeom.backproject(cam, pgeom.bbox_mask(cam, det.views[cname]))
                if len(pts) >= 12:
                    if support_z is not None:
                        m = (pts[:, 2] - support_z) > 0.0025
                        if m.sum() >= 12:
                            pts = pts[m]
                    xy = pts[:, :2]
                    c = xy - np.median(xy, axis=0)
                    # Reject far outliers (> 1.2 * diagonal of AABB)
                    max_r = float(np.hypot(det.size[0], det.size[1])) * 0.85 + 0.015
                    in_r = np.hypot(c[:, 0], c[:, 1]) <= max_r
                    if in_r.sum() >= 12:
                        xy = xy[in_r]
                        c = xy - np.mean(xy, axis=0)
                    cov = (c.T @ c) / max(len(c) - 1, 1)
                    if np.isfinite(cov).all():
                        _, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
                        proj = c @ vecs
                        lo = np.quantile(proj, 0.02, axis=0)
                        hi = np.quantile(proj, 0.98, axis=0)
                        spans = hi - lo
                        major, minor = float(max(spans[0], spans[1])), float(min(spans[0], spans[1]))
                        if major > 1e-4:
                            return major, max(minor, 1e-4)
    # Fallback when obs is not supplied: use AABB projected onto principal axis if available, else isotropic diag
    cov = getattr(det, "covariance", None)
    if cov is not None and np.asarray(cov).shape == (3, 3):
        c2 = np.asarray(cov, dtype=float)[:2, :2]
        if np.isfinite(c2).all():
            vals = np.linalg.eigvalsh(0.5 * (c2 + c2.T))
            vals = np.maximum(vals, 0.0)
            ext = 2.0 * np.sqrt(3.0 * vals)
            # Only trust covariance directly when it represents point variance (not centroid variance / N)
            if float(max(ext)) >= 0.35 * float(max(det.size[0], det.size[1])):
                return float(max(ext)), max(float(min(ext)), 1e-4)
    sx, sy = float(det.size[0]), float(det.size[1])
    return max(sx, sy), max(min(sx, sy), 1e-4)


@dataclass
class CubeEstimate:
    xyz: np.ndarray
    top_z: float
    size: np.ndarray
    color: str | None
    rgb: np.ndarray
    detection: Detection | None = None
    surface: dict[str, Any] | None = None
    yaw: float | None = None


@dataclass
class ButtonEstimate:
    xyz: np.ndarray
    top_z: float
    base_size: np.ndarray
    cap_span: np.ndarray
    detection: Detection | None = None
    surface: dict[str, Any] | None = None


@dataclass
class RingMeasurement:
    xyz: np.ndarray
    radius: float
    span_xy: np.ndarray
    visibility: float
    occluded: bool
    n_points: int
    mode: str
    time_s: float


def _fit_disc_center(
    pts_xy: np.ndarray,
    radius: float,
    occluder_xy: np.ndarray | None = None,
    occluder_r: float = 0.024,
    hint_xy: np.ndarray | None = None,
) -> tuple[np.ndarray, float, bool]:
    """Occlusion-robust known-radius disc center estimator (<1 ms)."""
    if len(pts_xy) < 6:
        c = np.median(pts_xy, axis=0) if len(pts_xy) else np.zeros(2)
        return c, 0.1, True

    lo = np.quantile(pts_xy, 0.01, axis=0)
    hi = np.quantile(pts_xy, 0.99, axis=0)
    span = hi - lo
    diam = 2.0 * radius
    in_box = (
        (pts_xy[:, 0] >= lo[0] - 0.002)
        & (pts_xy[:, 0] <= hi[0] + 0.002)
        & (pts_xy[:, 1] >= lo[1] - 0.002)
        & (pts_xy[:, 1] <= hi[1] + 0.002)
    )
    clean = pts_xy[in_box] if in_box.sum() >= 6 else pts_xy

    try:
        hull = ConvexHull(clean)
        hpts = clean[hull.vertices]
    except Exception:
        hpts = clean

    vis_ratio = float(np.clip(min(span[0], span[1]) / max(diam, 1e-4), 0.0, 1.0))
    occluded = bool(vis_ratio < 0.86)

    if occluder_xy is not None and len(hpts) >= 6:
        d_occ = np.hypot(hpts[:, 0] - occluder_xy[0], hpts[:, 1] - occluder_xy[1])
        arc_pts = hpts[d_occ > occluder_r]
        if len(arc_pts) < 4:
            arc_pts = hpts
    else:
        arc_pts = hpts

    c_mid = 0.5 * (lo + hi)
    if not occluded and max(span[0], span[1]) <= 1.16 * diam:
        def loss_full(c: np.ndarray) -> float:
            d = np.hypot(hpts[:, 0] - c[0], hpts[:, 1] - c[1])
            over = np.maximum(0.0, d - radius)
            return float(np.mean((d - radius) ** 2) + 8.0 * np.mean(over ** 2))
        res = minimize(loss_full, c_mid, method="Nelder-Mead", options={"xatol": 2e-4, "fatol": 1e-8, "maxiter": 80})
        return np.asarray(res.x, dtype=float), vis_ratio, False

    starts = [c_mid]
    if hint_xy is not None and np.linalg.norm(hint_xy - c_mid) < 1.5 * radius:
        starts.append(hint_xy.copy())
    if occluder_xy is not None and np.linalg.norm(occluder_xy - c_mid) < 2.0 * radius:
        v = occluder_xy - c_mid
        vn = float(np.linalg.norm(v))
        if vn > 1e-4:
            starts.append(c_mid + v / vn * min(0.5 * radius, vn))

    def loss_occ(c: np.ndarray) -> float:
        d_all = np.hypot(hpts[:, 0] - c[0], hpts[:, 1] - c[1])
        over = np.maximum(0.0, d_all - (radius + 0.0015))
        d_arc = np.hypot(arc_pts[:, 0] - c[0], arc_pts[:, 1] - c[1])
        k = max(3, int(0.6 * len(d_arc)))
        outer = np.sort(d_arc)[-k:]
        val = 30.0 * float(np.mean(over ** 2)) + float(np.mean((outer - radius) ** 2))
        if hint_xy is not None:
            dh = float(np.linalg.norm(c - hint_xy))
            val += 0.015 * (dh ** 2)
        return val

    best_x = c_mid
    best_val = float("inf")
    for s in starts:
        res = minimize(loss_occ, s, method="Nelder-Mead", options={"xatol": 2e-4, "fatol": 1e-8, "maxiter": 100})
        if res.fun < best_val:
            best_val = float(res.fun)
            best_x = np.asarray(res.x, dtype=float)
    return best_x, vis_ratio, True


def _backproject_grid(cam: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return full (H,W,3) world coordinate array and valid mask."""
    h, w = cam.depth_m.shape
    pts, uv = pgeom.backproject(cam, stride=1)
    grid = np.full((h, w, 3), np.nan, dtype=np.float64)
    if len(pts):
        grid[uv[:, 1], uv[:, 0]] = pts
    valid = np.isfinite(grid[..., 2])
    return grid, valid


def _top_plateau_anchor(
    obs: Observation,
    det: Detection,
    perception: Perception,
    band_m: float = 0.004,
) -> tuple[np.ndarray, float, dict[str, Any] | None]:
    """Compute top-surface center via framework top_surface_anchor with robust multi-view plateau fallback."""
    try:
        surf = perception.top_surface_anchor(obs, det, band_m=min(0.003, band_m))
        xyz = np.asarray(surf["xyz_m"], dtype=float)
        return xyz, float(xyz[2]), surf
    except NeedObservation:
        pass

    top_z = float(det.features.get("top_z", det.xyz[2] + det.size[2] * 0.5))
    major, _ = _oriented_footprint(det, obs)
    radius_xy = float(major * 0.65 + 0.015)
    best_pts = None
    best_span = -1.0
    for cname in ("wrist", "front"):
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        pts, _ = pgeom.backproject(cam, stride=1)
        if not len(pts):
            continue
        m = (
            (np.abs(pts[:, 2] - top_z) <= band_m)
            & (np.hypot(pts[:, 0] - det.xyz[0], pts[:, 1] - det.xyz[1]) <= radius_xy)
        )
        if m.sum() >= 10:
            sel = pts[m]
            sp = float(np.prod(np.quantile(sel[:, :2], 0.95, axis=0) - np.quantile(sel[:, :2], 0.05, axis=0)))
            if sp > best_span:
                best_span = sp
                best_pts = sel
    if best_pts is not None:
        lo = np.quantile(best_pts[:, :2], 0.05, axis=0)
        hi = np.quantile(best_pts[:, :2], 0.95, axis=0)
        xy = 0.5 * (lo + hi)
        z = float(np.median(best_pts[:, 2]))
        return np.array([xy[0], xy[1], z], dtype=float), z, None
    return np.array([det.xyz[0], det.xyz[1], top_z], dtype=float), top_z, None


def _measure_two_tier_profile(obs: Observation, det: Detection, support_z: float) -> tuple[float, float]:
    """Measure stepped two-tier button geometry: (cap_to_base_ratio, lower_shelf_fraction)."""
    top_z = float(det.features.get("top_z", det.xyz[2] + det.size[2] * 0.5))
    h = max(top_z - support_z, 1e-4)
    major, _ = _oriented_footprint(det, obs, support_z)
    search_r = max(0.04, 0.72 * major)
    cam_name = "wrist" if "wrist" in det.views and "wrist" in obs.cameras else ("front" if "front" in obs.cameras else next(iter(obs.cameras)))
    cam = obs.cameras[cam_name]
    pts, _ = pgeom.backproject(cam, stride=1)
    if not len(pts):
        return 1.0, 0.0
    z_rel = pts[:, 2] - support_z
    in_obj = (z_rel > 0.004) & (z_rel <= h + 0.006) & (np.hypot(pts[:, 0] - det.xyz[0], pts[:, 1] - det.xyz[1]) <= search_r)
    if in_obj.sum() < 25:
        return 1.0, 0.0
    p_obj = pts[in_obj]
    zr_obj = z_rel[in_obj]
    top_m = zr_obj >= 0.80 * h
    low_m = (zr_obj >= 0.15 * h) & (zr_obj <= 0.68 * h)
    if top_m.sum() < 8:
        return 1.0, 0.0
    full_span = np.quantile(p_obj[:, :2], 0.95, axis=0) - np.quantile(p_obj[:, :2], 0.05, axis=0)
    top_span = np.quantile(p_obj[top_m, :2], 0.95, axis=0) - np.quantile(p_obj[top_m, :2], 0.05, axis=0)
    full_d = float(max(np.linalg.norm(full_span), 1e-4))
    top_d = float(np.linalg.norm(top_span))
    cap_ratio = float(np.clip(top_d / full_d, 0.0, 1.2))
    low_frac = float(low_m.sum() / len(zr_obj))
    return cap_ratio, low_frac


@dataclass
class SceneModel:
    """Learned physical parameters and live perception engine for a PickXtimes episode."""

    target_color: str | None
    color_perception: Perception = field(default_factory=lambda: Perception(PerceptionConfig(min_height_m=0.004)))
    geom_perception: Perception = field(
        default_factory=lambda: Perception(PerceptionConfig(geometry_components=True, min_height_m=0.003))
    )

    support_z: float = 0.0
    support_center_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    support_normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))

    # Learned physical geometry from live observations
    cube_height: float = 0.040
    cube_width: float = 0.040
    target_cube_rgb: np.ndarray | None = None
    last_cube_xy: np.ndarray | None = None

    button: ButtonEstimate | None = None
    button_height: float | None = None
    button_rgb: np.ndarray | None = None

    # Ring physical model (self-healing dual mode: "elevated_disc" <-> "flush_disc")
    ring_mode: str = "elevated_disc"
    ring_z_rel: float = 0.008
    ring_radius: float = 0.036
    ring_initialized: bool = False
    ring_last_xy: np.ndarray | None = None
    table_rgb_med: np.ndarray = field(default_factory=lambda: np.array([180.0, 180.0, 180.0]))
    table_rgb_mad: np.ndarray = field(default_factory=lambda: np.array([25.0, 25.0, 25.0]))
    ring_palette_rgb: np.ndarray | None = None

    def initialize(self, obs: Observation) -> None:
        """Analyze initial unobstructed frame to learn support plane, button, cube, and target ring."""
        sup = self.color_perception.estimate_support(obs)
        if sup is None:
            raise NeedObservation("Unable to resolve tabletop support plane")
        self.support_z = float(sup["center"][2])
        self.support_center_xy = np.asarray(sup["center"][:2], dtype=float)
        self.support_normal = np.asarray(sup["normal"], dtype=float)
        self.geom_perception.support = sup

        self._estimate_table_appearance(obs)

        color_dets = self.color_perception.detect(obs)
        geom_dets = self.geom_perception.detect(obs)

        # 1) Identify fixed stop button via rotation-invariant stepped two-tier geometry
        self.button = self._find_button(obs, color_dets, geom_dets)
        if self.button is not None:
            self.button_height = float(self.button.top_z - self.support_z)
            if self.button.detection is not None:
                self.button_rgb = self.button.detection.rgb.copy()

        # 2) Identify target cube & measure true scale
        cube = self._select_target_cube(obs, color_dets, geom_dets, hint_xy=None)
        if cube is not None:
            self.cube_height = float(np.clip(cube.top_z - self.support_z, 0.012, 0.140))
            major, minor = (
                _oriented_footprint(cube.detection, obs, self.support_z)
                if cube.detection is not None
                else (float(cube.size[0]), float(cube.size[1]))
            )
            self.cube_width = float(np.clip(0.5 * (major + minor), 0.012, 0.120))
            self.target_cube_rgb = cube.rgb.copy()
            self.last_cube_xy = cube.xyz[:2].copy()

        # 3) Probe target ring (reversible dual-mode; can always self-heal if frame 0 was occluded/noisy)
        self._probe_ring_init(obs, geom_dets)

    def _estimate_table_appearance(self, obs: Observation) -> None:
        cam = obs.cameras.get("front") or next(iter(obs.cameras.values()))
        pts, uv = pgeom.backproject(cam, stride=2)
        if not len(pts):
            return
        z_rel = pts[:, 2] - self.support_z
        m = np.abs(z_rel) < 0.004
        if m.sum() > 50:
            rgb = cam.rgb[uv[m, 1], uv[m, 0]].astype(float)
            med = np.median(rgb, axis=0)
            mad = np.median(np.abs(rgb - med), axis=0)
            self.table_rgb_med = med
            self.table_rgb_mad = np.maximum(mad, 8.0)

    def _is_tabletop_object(
        self,
        det: Detection,
        obs: Observation | None = None,
        max_h: float = 0.15,
        max_major: float = 0.18,
    ) -> bool:
        top_z = float(det.features.get("top_z", det.xyz[2] + det.size[2] * 0.5))
        h = top_z - self.support_z
        if h < 0.002 or h > max_h:
            return False
        major, minor = _oriented_footprint(det, obs, self.support_z)
        if major > max_major or minor < 0.007:
            return False
        if det.xyz[2] - self.support_z > max_h:
            return False
        return True

    def _find_button(
        self,
        obs: Observation,
        color_dets: list[Detection],
        geom_dets: list[Detection],
        hint_xy: np.ndarray | None = None,
        allow_relaxed: bool = False,
    ) -> ButtonEstimate | None:
        """Locate the stop button via SO(2)-invariant stepped two-tier geometry & relative scale."""
        compact_majors: list[float] = []
        for d in color_dets:
            if self._is_tabletop_object(d, obs, max_h=0.14, max_major=0.14):
                top_z = float(d.features.get("top_z", d.xyz[2] + d.size[2] * 0.5))
                h = top_z - self.support_z
                maj, mn = _oriented_footprint(d, obs, self.support_z)
                if h >= 0.012 and float(d.size[2]) >= 0.008 and maj / mn <= 2.2:
                    compact_majors.append(maj)
        med_obj_size = float(np.median(compact_majors)) if compact_majors else 0.040

        candidates: list[tuple[float, Detection]] = []
        # Identify thin color-segmented flat ring patches (h <= 14mm, thickness <= 6mm) so a cube
        # resting on the ring is never mistaken for a stop button without affecting thicker two-color button bases.
        flat_ring_xys = [
            d.xyz[:2]
            for d in color_dets
            if self._is_tabletop_object(d, obs, max_h=0.014, max_major=0.18)
            and float(d.size[2]) <= 0.006
            and _oriented_footprint(d, obs, self.support_z)[0] >= 0.032
        ]

        max_h_lim = 0.14 if allow_relaxed else 0.10
        max_maj_lim = 0.20 if allow_relaxed else 0.15
        min_h_lim = 0.007 if allow_relaxed else 0.014
        min_sz_lim = 0.004 if allow_relaxed else 0.009
        max_aspect_lim = 2.6 if allow_relaxed else 1.85

        for is_geom, source_bonus, dets in ((False, 1.0, color_dets), (True, 0.3, geom_dets)):
            for d in dets:
                if not self._is_tabletop_object(d, obs, max_h=max_h_lim, max_major=max_maj_lim):
                    continue
                top_z = float(d.features.get("top_z", d.xyz[2] + d.size[2] * 0.5))
                h = top_z - self.support_z
                maj, mn = _oriented_footprint(d, obs, self.support_z)
                sz = float(d.size[2])
                aspect = maj / mn
                if h < min_h_lim or sz < min_sz_lim or aspect > max_aspect_lim:
                    continue

                # Exclude composite cube-on-ring blobs:
                near_cube = self.last_cube_xy is not None and float(np.linalg.norm(d.xyz[:2] - self.last_cube_xy)) < max(0.045, 1.15 * self.cube_width)
                near_ring = self.ring_last_xy is not None and float(np.linalg.norm(d.xyz[:2] - self.ring_last_xy)) < max(0.045, 1.15 * self.ring_radius)
                near_hint = hint_xy is not None and float(np.linalg.norm(d.xyz[:2] - hint_xy)) < 0.045
                if (near_cube or near_ring) and not near_hint:
                    continue
                if any(float(np.linalg.norm(d.xyz[:2] - rxy)) < 0.035 for rxy in flat_ring_xys) and not near_hint:
                    continue

                cap_ratio, low_frac = _measure_two_tier_profile(obs, d, self.support_z)
                is_stepped = (0.30 <= cap_ratio <= 0.80 and low_frac >= 0.22)
                is_wider = maj >= max(0.045, 1.25 * med_obj_size)

                # Strict mode requires stepped geometry, wider footprint, or hint proximity;
                # post-recovery relaxed MAP mode considers all remaining live non-cube/non-ring objects.
                if not allow_relaxed and not is_stepped and not is_wider and (hint_xy is None or np.linalg.norm(d.xyz[:2] - hint_xy) > 0.04):
                    continue

                score = source_bonus
                if is_stepped:
                    score += 4.0
                if is_wider:
                    score += 2.5
                if d.color in ("gray", "white", "black"):
                    score += 1.5
                if self.button_height is not None:
                    score -= 12.0 * abs(h - self.button_height)
                if self.button_rgb is not None:
                    score -= 2.5 * (float(np.linalg.norm(d.rgb - self.button_rgb)) / 255.0)
                if hint_xy is not None:
                    dist = float(np.linalg.norm(d.xyz[:2] - hint_xy))
                    if dist < 0.08:
                        score += max(0.0, 2.0 - 20.0 * dist)
                candidates.append((score, d))

        if not candidates:
            return None
        candidates.sort(key=lambda x: -x[0])
        best_det = candidates[0][1]

        xyz_top, top_z, surf = _top_plateau_anchor(obs, best_det, self.color_perception, band_m=0.004)
        cap_span = (
            np.asarray(surf["span_xy_m"], dtype=float)
            if surf is not None and "span_xy_m" in surf
            else np.array([0.55 * float(best_det.size[0]), 0.55 * float(best_det.size[1])])
        )
        return ButtonEstimate(
            xyz=xyz_top,
            top_z=top_z,
            base_size=best_det.size.copy(),
            cap_span=cap_span,
            detection=best_det,
            surface=surf,
        )

    def refresh_button(self, obs: Observation, *, allow_relaxed: bool = False) -> ButtonEstimate:
        """Re-observe stop button live before pressing; never execute contact on stale coordinates."""
        hint = self.button.xyz[:2] if self.button is not None else None
        color_dets = self.color_perception.detect(obs)
        geom_dets = self.geom_perception.detect(obs)
        live = self._find_button(obs, color_dets, geom_dets, hint_xy=hint, allow_relaxed=allow_relaxed)
        if live is None:
            raise NeedObservation("Stop button not visible in live RGB-D; clear sightline before pressing")

        if self.button is not None and float(np.linalg.norm(live.xyz[:2] - self.button.xyz[:2])) < 0.015:
            live.xyz[:2] = 0.70 * live.xyz[:2] + 0.30 * self.button.xyz[:2]
            live.top_z = 0.70 * live.top_z + 0.30 * self.button.top_z
            live.xyz[2] = live.top_z
        self.button = live
        return self.button

    def _is_button_detection(self, det: Detection, top_z: float, obs: Observation | None = None) -> bool:
        """Strictly exclude the identified stop button even if it shares target_color."""
        if self.button is None:
            return False
        btn_xy = self.button.xyz[:2]
        btn_cap_r = float(0.5 * max(self.button.cap_span))
        btn_base_r = float(0.5 * max(self.button.base_size[0], self.button.base_size[1]))
        d_xy = float(np.linalg.norm(det.xyz[:2] - btn_xy))
        if d_xy <= max(0.024, 0.70 * btn_cap_r) and abs(top_z - self.button.top_z) <= 0.014:
            return True
        maj, _ = _oriented_footprint(det, obs, self.support_z)
        if d_xy <= max(0.030, 0.75 * btn_base_r) and maj >= 0.80 * float(max(self.button.base_size[:2])) and abs(top_z - self.button.top_z) <= 0.014:
            return True
        return False

    def _select_target_cube(
        self,
        obs: Observation,
        color_dets: list[Detection],
        geom_dets: list[Detection],
        hint_xy: np.ndarray | None = None,
        allow_relaxed: bool = False,
    ) -> CubeEstimate | None:
        """Locate the target cube using SO(2)/Sim(3)-invariant geometry and relative color ranking."""
        def gather(dets: list[Detection]) -> list[tuple[float, float, Detection]]:
            scored: list[tuple[float, float, Detection]] = []
            for d in dets:
                if not self._is_tabletop_object(d, obs, max_h=0.145, max_major=0.13):
                    continue
                top_z = float(d.features.get("top_z", d.xyz[2] + d.size[2] * 0.5))
                h = top_z - self.support_z
                maj, mn = _oriented_footprint(d, obs, self.support_z)
                sz = float(d.size[2])
                aspect = maj / mn
                if h < 0.011 or sz < 0.008 or maj > 0.125 or mn < 0.009 or aspect > 3.0:
                    continue
                if self._is_button_detection(d, top_z, obs):
                    continue

                score = 0.0
                compat = 1.0
                if self.target_color:
                    c_sc, c_compat = _color_match_components(d.rgb, self.target_color)
                    if d.color == self.target_color:
                        score += 5.0
                        c_compat = max(c_compat, 1.0)
                    score += 5.0 * c_sc
                    compat = c_compat
                if self.target_cube_rgb is not None:
                    rgb_dist = float(np.linalg.norm(d.rgb - self.target_cube_rgb)) / 255.0
                    score -= 2.5 * rgb_dist
                    if rgb_dist < 0.25:
                        compat = max(compat, 1.0 - rgb_dist)
                if self.target_cube_rgb is not None:
                    score -= 3.5 * abs(h - self.cube_height)
                if hint_xy is not None:
                    dist = float(np.linalg.norm(d.xyz[:2] - hint_xy))
                    score -= 3.5 * min(dist, 0.25)
                scored.append((score, compat, d))
            scored.sort(key=lambda x: -x[0])
            return scored

        scored = gather(color_dets)
        geo_scored = gather(geom_dets)
        if not scored or (geo_scored and geo_scored[0][0] > scored[0][0] + 0.5):
            scored = geo_scored
        if not scored:
            return None

        best_score, best_compat, best = scored[0]
        # Strict pass guards against grabbing a wrong-hue distractor while target is occluded;
        # post-recovery MAP pass (allow_relaxed=True) picks the highest-posterior visible block
        # rather than surrendering into 0-pick abstention under extreme glare/chromatic shift.
        if not allow_relaxed and self.target_color and best.color != self.target_color:
            min_compat = 0.05 if len(scored) == 1 else 0.15
            if best_compat < min_compat:
                if self.target_cube_rgb is None or float(np.linalg.norm(best.rgb - self.target_cube_rgb)) > 95.0:
                    return None

        xyz_top, top_z, surf = _top_plateau_anchor(obs, best, self.color_perception, band_m=0.003)
        yaw = None
        if surf is not None:
            try:
                yaw = float(pgeom.top_rectangle_yaw(obs, surf, float(obs.tcp[5])))
            except NeedObservation:
                yaw = None
        if yaw is None:
            yaw = float(pgeom.grasp_yaw(best, float(obs.tcp[5])))

        cur_h = self.cube_height if self.target_cube_rgb is not None else max(top_z - self.support_z, 0.012)
        return CubeEstimate(
            xyz=np.array([xyz_top[0], xyz_top[1], top_z - 0.5 * cur_h], dtype=float),
            top_z=top_z,
            size=best.size.copy(),
            color=best.color,
            rgb=best.rgb.copy(),
            detection=best,
            surface=surf,
            yaw=yaw,
        )

    def detect_target_cube(
        self,
        obs: Observation,
        hint_xy: np.ndarray | None = None,
        *,
        allow_relaxed: bool = False,
    ) -> CubeEstimate | None:
        """Detect the target cube live from RGB-D observations."""
        use_hint = hint_xy if hint_xy is not None else self.last_cube_xy
        color_dets = self.color_perception.detect(obs)
        geom_dets = self.geom_perception.detect(obs)
        cube = self._select_target_cube(obs, color_dets, geom_dets, hint_xy=use_hint, allow_relaxed=allow_relaxed)
        if cube is not None:
            self.last_cube_xy = cube.xyz[:2].copy()
            if self.target_cube_rgb is None:
                self.target_cube_rgb = cube.rgb.copy()
                self.cube_height = float(np.clip(cube.top_z - self.support_z, 0.012, 0.140))
        return cube

    def _find_elevated_disc_candidate(self, obs: Observation, geom_dets: list[Detection]) -> Detection | None:
        """Find a flat circular elevated disc candidate in geom_dets (noise-tolerant trimmed thickness)."""
        disc_cands: list[tuple[float, Detection]] = []
        for d in geom_dets:
            if not self._is_tabletop_object(d, obs, max_h=0.032, max_major=0.19):
                continue
            top_z = float(d.features.get("top_z", d.xyz[2] + d.size[2] * 0.5))
            h = top_z - self.support_z
            maj, mn = _oriented_footprint(d, obs, self.support_z)
            sz = float(d.size[2])
            aspect = maj / mn
            if not (0.0025 <= h <= 0.026 and sz <= 0.020):
                continue
            if not (0.026 <= mn and maj <= 0.175 and aspect <= 1.75):
                continue
            if self._is_button_detection(d, top_z, obs):
                continue
            if h >= 0.024 and sz > 0.015 and maj < 0.055:
                continue
            score = float(d.points) / 100.0 - 2.0 * abs(aspect - 1.0)
            disc_cands.append((score, d))

        if not disc_cands:
            return None
        disc_cands.sort(key=lambda x: -x[0])
        return disc_cands[0][1]

    def _probe_ring_init(self, obs: Observation, geom_dets: list[Detection]) -> bool:
        """Attempt to initialize elevated flat disc geometry; falls back softly without irreversible lock."""
        ring_det = self._find_elevated_disc_candidate(obs, geom_dets)
        if ring_det is not None:
            self.ring_mode = "elevated_disc"
            self.ring_z_rel = float(np.clip(ring_det.xyz[2] - self.support_z, 0.003, 0.024))
            rpts, rgbs = self._collect_elevated_ring_points(obs, ring_det.xyz[:2], search_r=0.105)
            if len(rpts) >= 18:
                lo = np.quantile(rpts, 0.01, axis=0)
                hi = np.quantile(rpts, 0.99, axis=0)
                span = hi - lo
                self.ring_radius = float(np.clip(0.25 * (span[0] + span[1]), 0.018, 0.090))
                self.ring_last_xy = 0.5 * (lo + hi)
                if len(rgbs) >= 20:
                    self.ring_palette_rgb = rgbs[:: max(1, len(rgbs) // 64)].astype(float)
            else:
                maj, mn = _oriented_footprint(ring_det, obs, self.support_z)
                self.ring_radius = float(np.clip(0.25 * (maj + mn), 0.018, 0.090))
                self.ring_last_xy = ring_det.xyz[:2].copy()
            self.ring_initialized = True
            return True

        # Soft fallback to flush_disc (reversible whenever elevated disc becomes visible later!)
        self.ring_mode = "flush_disc"
        flush = self._find_flush_ring(obs, hint_xy=None)
        if flush is not None:
            self.ring_radius = flush.radius
            self.ring_last_xy = flush.xyz[:2].copy()
            self.ring_z_rel = 0.001
            self.ring_initialized = True
            return True
        return False

    def _collect_elevated_ring_points(
        self,
        obs: Observation,
        hint_xy: np.ndarray | None,
        search_r: float | None = None,
        cube_rgb_exclude: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Collect 2D XY ring-band points across cameras, robust to depth noise & dynamic obstacles."""
        z_lo = self.support_z + max(0.0026, self.ring_z_rel - 0.0050)
        z_hi = self.support_z + self.ring_z_rel + 0.0050
        elev_hi = self.support_z + self.ring_z_rel + 0.0085

        all_xy: list[np.ndarray] = []
        all_rgb: list[np.ndarray] = []
        tcp_xy = obs.tcp[:2]
        tcp_z = float(obs.tcp[2])

        cam_names = ["front"]
        if "wrist" in obs.cameras and tcp_z > self.support_z + 0.025:
            cam_names.append("wrist")

        for cname in cam_names:
            cam = obs.cameras[cname]
            grid, valid = _backproject_grid(cam)
            z = grid[..., 2]
            band = valid & (z >= z_lo) & (z <= z_hi)
            if not band.any():
                continue

            # Exclude solid elevated objects (cubes, button, robot arm/gripper) dynamically at every frame.
            # Apply binary_opening BEFORE dilation so isolated 3-4mm Gaussian depth noise spikes do NOT erase the disc!
            higher = valid & (z > elev_hi)
            if higher.any():
                higher_clean = ndimage.binary_opening(higher, iterations=1)
                if higher_clean.any():
                    dil_iters = 2 if cname == "front" else 3
                    higher_dil = ndimage.binary_dilation(higher_clean, iterations=dil_iters)
                    band = band & (~higher_dil)

            if not band.any():
                continue

            pts = grid[band]
            rgbs = cam.rgb[band]

            keep = np.ones(len(pts), dtype=bool)
            # Exclude live button footprint
            if self.button is not None:
                r_btn = 0.5 * float(max(self.button.base_size[0], self.button.base_size[1])) + 0.008
                keep &= np.hypot(pts[:, 0] - self.button.xyz[0], pts[:, 1] - self.button.xyz[1]) > r_btn

            # Exclude low-hanging gripper fingers near TCP when TCP is very close to the ring height
            if tcp_z < self.support_z + self.ring_z_rel + 0.035:
                keep &= np.hypot(pts[:, 0] - tcp_xy[0], pts[:, 1] - tcp_xy[1]) > 0.012

            # Exclude target cube color pixels if ring doesn't share that color
            if cube_rgb_exclude is not None and self.ring_palette_rgb is not None:
                d_ring = float(np.min(np.linalg.norm(self.ring_palette_rgb - cube_rgb_exclude[None, :], axis=1)))
                if d_ring > 65.0:
                    d_cube = np.linalg.norm(rgbs.astype(float) - cube_rgb_exclude[None, :], axis=1)
                    keep &= d_cube > 45.0

            if hint_xy is not None and search_r is not None:
                keep &= np.hypot(pts[:, 0] - hint_xy[0], pts[:, 1] - hint_xy[1]) <= search_r

            if keep.any():
                sel_xy = pts[keep, :2]
                sel_rgb = rgbs[keep]
                if cname == "wrist" and len(sel_xy) > 600:
                    stride = max(1, len(sel_xy) // 600)
                    sel_xy = sel_xy[::stride]
                    sel_rgb = sel_rgb[::stride]
                all_xy.append(sel_xy)
                all_rgb.append(sel_rgb)

        if not all_xy:
            return np.empty((0, 2), dtype=float), np.empty((0, 3), dtype=np.uint8)
        return np.vstack(all_xy), np.vstack(all_rgb)

    def _find_flush_ring(
        self,
        obs: Observation,
        hint_xy: np.ndarray | None = None,
        occluder_xy: np.ndarray | None = None,
    ) -> RingMeasurement | None:
        """Multi-view fallback detector for truly flush (<3mm) circular target markers on tabletop."""
        cam_names = [c for c in ("front", "wrist") if c in obs.cameras]
        if not cam_names:
            return None

        best_pts_list: list[np.ndarray] = []
        best_center: np.ndarray | None = None
        best_cnt = 0

        for cname in cam_names:
            cam = obs.cameras[cname]
            grid, valid = _backproject_grid(cam)
            z_rel = grid[..., 2] - self.support_z
            on_table = valid & (np.abs(z_rel) < 0.0055)
            higher = valid & (z_rel >= 0.0065)
            if higher.any():
                higher_clean = ndimage.binary_opening(higher, iterations=1)
                if higher_clean.any():
                    on_table = on_table & (~ndimage.binary_dilation(higher_clean, iterations=2))
            if not on_table.any():
                continue

            rgb = cam.rgb.astype(float)
            rgb_sum = np.maximum(rgb.sum(axis=-1, keepdims=True), 1.0)
            chroma = rgb / rgb_sum
            tbl_chroma = self.table_rgb_med / max(float(self.table_rgb_med.sum()), 1.0)
            chroma_dist = np.linalg.norm(chroma - tbl_chroma[None, None, :], axis=-1)

            # Luminance difference (normalize against table value; reject mild neutral robot shadows)
            lum = rgb.mean(axis=-1)
            tbl_lum = float(self.table_rgb_med.mean())
            lum_diff = np.abs(lum - tbl_lum)
            _, sat, val = pcolor.hsv(cam.rgb)
            tbl_sat_p90 = float(np.percentile(sat[on_table], 90)) if on_table.sum() > 50 else 0.25

            # Shadow-resistant foreground: chromaticity shift OR saturation jump OR sharp bright/very-dark pattern
            strong_lum = (lum_diff > max(48.0, 3.8 * float(self.table_rgb_mad.mean()))) & (
                (lum > tbl_lum + 30.0) | (val < 0.25)
            )
            fg = on_table & (
                (chroma_dist > 0.078)
                | ((sat > max(0.28, tbl_sat_p90 + 0.14)) & (val > 0.14))
                | strong_lum
            )
            fg = ndimage.binary_closing(fg, iterations=1) & on_table

            lab, n_comp = ndimage.label(fg)
            if n_comp == 0:
                continue

            best_cam = None
            best_score = -1e9
            for i, sl in enumerate(ndimage.find_objects(lab), 1):
                if sl is None:
                    continue
                cmask = lab[sl] == i
                cnt = int(cmask.sum())
                if cnt < 18:
                    continue
                pts = grid[sl][cmask][:, :2]
                lo = np.quantile(pts, 0.02, axis=0)
                hi = np.quantile(pts, 0.98, axis=0)
                span = hi - lo
                smax, smin = float(max(span)), float(min(span))
                if smax > 0.18 or smin < 0.022:
                    continue
                center = 0.5 * (lo + hi)
                if self.button is not None:
                    r_btn = 0.5 * float(max(self.button.base_size[0], self.button.base_size[1])) + 0.010
                    if np.linalg.norm(center - self.button.xyz[:2]) < r_btn:
                        continue
                aspect = smax / max(smin, 1e-4)
                if aspect > 1.85:
                    continue
                # Score circularity + high internal appearance variance (concentric rings vs flat shadows)
                rgbs_c = cam.rgb[sl][cmask].astype(float)
                internal_std = float(np.mean(rgbs_c.std(axis=0)))
                sc = min(cnt, 400) * 0.01 + 0.03 * min(internal_std, 60.0) - 2.0 * abs(aspect - 1.0)
                ref_hint = best_center if best_center is not None else hint_xy
                if ref_hint is not None:
                    sc -= 12.0 * float(np.linalg.norm(center - ref_hint))
                if sc > best_score:
                    best_score = sc
                    best_cam = (pts, center, cnt, sl, cmask)

            if best_cam is not None:
                pts, center, cnt, sl, cmask = best_cam
                if best_center is None or float(np.linalg.norm(center - best_center)) < 0.06:
                    sel = pts[:: max(1, len(pts) // 500)] if len(pts) > 500 else pts
                    best_pts_list.append(sel)
                    best_cnt += cnt
                    if best_center is None:
                        best_center = center
                    if self.ring_palette_rgb is None and cnt >= 40:
                        rgbs = cam.rgb[sl][cmask]
                        self.ring_palette_rgb = rgbs[:: max(1, len(rgbs) // 64)].astype(float)

        if not best_pts_list:
            return None
        pts_all = np.vstack(best_pts_list)
        lo = np.quantile(pts_all, 0.02, axis=0)
        hi = np.quantile(pts_all, 0.98, axis=0)
        span = hi - lo
        rad = self.ring_radius if self.ring_last_xy is not None else float(np.clip(0.25 * (span[0] + span[1]), 0.018, 0.090))
        c_fit, vis, occ = _fit_disc_center(pts_all, radius=rad, occluder_xy=occluder_xy, hint_xy=hint_xy)
        self.ring_last_xy = c_fit.copy()
        return RingMeasurement(
            xyz=np.array([c_fit[0], c_fit[1], self.support_z + 0.001], dtype=float),
            radius=rad,
            span_xy=span,
            visibility=vis,
            occluded=occ,
            n_points=best_cnt,
            mode="flush_disc",
            time_s=float(obs.ref.time_s),
        )

    def _measure_elevated_ring(
        self,
        obs: Observation,
        use_hint: np.ndarray | None,
        occluder_xy: np.ndarray | None,
        search_r: float | None,
    ) -> RingMeasurement | None:
        pts_xy, _ = self._collect_elevated_ring_points(
            obs,
            hint_xy=use_hint,
            search_r=search_r,
            cube_rgb_exclude=self.target_cube_rgb,
        )
        if len(pts_xy) < 12 and search_r is not None:
            pts_xy, _ = self._collect_elevated_ring_points(
                obs,
                hint_xy=None,
                search_r=None,
                cube_rgb_exclude=self.target_cube_rgb,
            )
        if len(pts_xy) < 10:
            return None

        if use_hint is not None and len(pts_xy) > 15:
            d_hint = np.hypot(pts_xy[:, 0] - use_hint[0], pts_xy[:, 1] - use_hint[1])
            near = d_hint <= max(0.14, 3.2 * self.ring_radius)
            if near.sum() >= 12:
                pts_xy = pts_xy[near]

        med = np.median(pts_xy, axis=0)
        d_med = np.hypot(pts_xy[:, 0] - med[0], pts_xy[:, 1] - med[1])
        in_disc = d_med <= max(0.065, 1.45 * self.ring_radius)
        if in_disc.sum() >= 10:
            pts_xy = pts_xy[in_disc]

        c_fit, vis, occ = _fit_disc_center(
            pts_xy,
            radius=self.ring_radius,
            occluder_xy=occluder_xy,
            occluder_r=max(0.020, 0.65 * self.cube_width),
            hint_xy=use_hint,
        )

        lo = np.quantile(pts_xy, 0.02, axis=0)
        hi = np.quantile(pts_xy, 0.98, axis=0)
        span = hi - lo

        if not occ and 0.85 * 2 * self.ring_radius <= min(span) <= max(span) <= 1.15 * 2 * self.ring_radius:
            r_meas = 0.25 * float(span[0] + span[1])
            self.ring_radius = 0.9 * self.ring_radius + 0.1 * r_meas

        self.ring_last_xy = c_fit.copy()
        return RingMeasurement(
            xyz=np.array([c_fit[0], c_fit[1], self.support_z + self.ring_z_rel], dtype=float),
            radius=self.ring_radius,
            span_xy=span,
            visibility=vis,
            occluded=occ,
            n_points=len(pts_xy),
            mode="elevated_disc",
            time_s=float(obs.ref.time_s),
        )

    def measure_ring(
        self,
        obs: Observation,
        hint_xy: np.ndarray | None = None,
        occluder_xy: np.ndarray | None = None,
        search_r: float | None = None,
    ) -> RingMeasurement | None:
        """Fast per-tick self-healing dual-mode measurement of the target ring center."""
        use_hint = hint_xy if hint_xy is not None else self.ring_last_xy

        if self.ring_mode == "elevated_disc":
            # Once an elevated disc is physically confirmed, brief arm occlusion simply returns None
            # (never fall back to flush_disc on an occluded elevated disc, which would pick up shadows).
            return self._measure_elevated_ring(obs, use_hint, occluder_xy, search_r)

        # In flush_disc mode: periodically or on miss, re-probe elevated disc via geom_perception so an
        # occluded/noisy/cluttered frame 0 never permanently traps an elevated ring in flush_disc mode!
        flush_res = self._find_flush_ring(obs, hint_xy=use_hint, occluder_xy=occluder_xy)
        should_reprobe = (not self.ring_initialized) or (flush_res is None) or (obs.ref.index % 15 == 0)
        if should_reprobe:
            geom_dets = self.geom_perception.detect(obs)
            if self._probe_ring_init(obs, geom_dets) and self.ring_mode == "elevated_disc":
                return self._measure_elevated_ring(obs, use_hint=self.ring_last_xy, occluder_xy=occluder_xy, search_r=None)
        return flush_res
