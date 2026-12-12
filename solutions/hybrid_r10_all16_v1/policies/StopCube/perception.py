"""E(3)-equivariant, color-agnostic, distractor- & occlusion-robust RGB-D perception for StopCube."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from poliact.contracts import Camera, Observation
from poliact.perception import Perception, PerceptionConfig, backproject, depth_components, hsv, project


@dataclass
class Component3D:
    """Rotation-invariant geometric summary of a tabletop 3D depth component."""

    xy_med: np.ndarray
    xy_mid: np.ndarray
    obb_major: float
    obb_minor: float
    radius: float
    h_min: float
    h_med: float
    h_p85: float
    h_p95: float
    h_max: float
    top_xy_mid: np.ndarray
    top_xy_med: np.ndarray
    top_obb_major: float
    top_obb_minor: float
    top_radius: float
    top_z_world: float
    pixels: int
    stepped_ratio: float
    touches_border: bool


@dataclass
class _CandidateTrack:
    """Multi-candidate 2D tabletop tracker with occlusion-tolerant re-acquisition."""

    track_id: int
    init_xy: np.ndarray
    last_xy: np.ndarray
    last_time_s: float
    vel_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, float))
    max_disp: float = 0.0
    cum_path: float = 0.0
    h_med: float = 0.030
    radius: float = 0.024
    hits: int = 1
    init_history: list[tuple[int, float, np.ndarray]] = field(default_factory=list)


@dataclass
class _TargetCandidate:
    """Stationary target marker candidate refined across unoccluded frames and visit-verified."""

    cand_id: int
    xy: np.ndarray
    radius: float
    top_h: float
    is_flush: bool
    pixels: int
    samples_xy: list[np.ndarray] = field(default_factory=list)
    samples_rad: list[float] = field(default_factory=list)
    samples_h: list[float] = field(default_factory=list)
    hits: int = 1
    last_seen_frame: int = 0
    clear_missing_streak: int = 0
    visit_count: int = 0
    _cube_inside: bool = False
    min_cube_dist: float = float("inf")

    def add_sample(self, xy: np.ndarray, radius: float, top_h: float, pixels: int, frame_idx: int) -> None:
        if pixels > int(1.35 * max(self.pixels, 1)) and len(self.samples_xy) < 10:
            self.samples_xy.clear()
            self.samples_rad.clear()
            self.samples_h.clear()
        self.samples_xy.append(np.asarray(xy, float).copy())
        self.samples_rad.append(float(radius))
        self.samples_h.append(float(top_h))
        if len(self.samples_xy) > 25:
            self.samples_xy = self.samples_xy[-25:]
            self.samples_rad = self.samples_rad[-25:]
            self.samples_h = self.samples_h[-25:]
        self.xy = np.median(np.asarray(self.samples_xy, float), axis=0)
        self.radius = float(np.median(self.samples_rad))
        self.top_h = float(np.median(self.samples_h))
        self.pixels = max(self.pixels, int(pixels))
        self.hits += 1
        self.last_seen_frame = int(frame_idx)
        self.clear_missing_streak = 0


@dataclass
class SceneState:
    """Continuously refined geometric state of the StopCube workspace."""

    support_center: np.ndarray | None = None
    support_normal: np.ndarray | None = None

    button_xy: np.ndarray | None = None
    button_cap_xy: np.ndarray | None = None
    button_top_z: float | None = None
    button_radius: float = 0.042
    button_cap_radius: float = 0.022
    button_wrist_refined: bool = False
    button_missing_streak: int = 0
    rejected_button_xys: list[np.ndarray] = field(default_factory=list)

    target_xy: np.ndarray | None = None
    target_top_h: float = 0.0
    target_radius: float = 0.030
    target_is_flush: bool = False
    active_target_id: int | None = None

    cube_radius: float = 0.024
    cube_top_h: float = 0.030
    cube_last_xy: np.ndarray | None = None
    cube_track_id: int | None = None
    cube_locked_by_motion: bool = False


def _tcp_robot_mask(points: np.ndarray, obs: Observation, *, z_below_tcp: float = 0.015) -> np.ndarray:
    """Mask 3D points lying inside the gripper/wrist/forearm envelope in the TCP local frame (E(3)-equivariant)."""
    if len(points) == 0:
        return np.zeros(0, bool)
    rot = Rotation.from_euler("xyz", obs.tcp[3:6]).as_matrix()
    local = (points - obs.tcp[:3]) @ rot
    in_hand = (
        (np.abs(local[:, 0]) < 0.085)
        & (np.abs(local[:, 1]) < 0.115)
        & (local[:, 2] > -0.18)
        & (local[:, 2] < z_below_tcp)
    )
    in_arm = (
        (np.abs(local[:, 0]) < 0.16)
        & (np.abs(local[:, 1]) < 0.16)
        & (local[:, 2] > -0.55)
        & (local[:, 2] <= -0.15)
    )
    return in_hand | in_arm


_OBB_ANGLES = np.linspace(0.0, 0.5 * np.pi, 18, endpoint=False)
_OBB_COS = np.cos(_OBB_ANGLES)
_OBB_SIN = np.sin(_OBB_ANGLES)


def _obb_extents_and_mid(xy: np.ndarray, q_lo_p: float = 0.03, q_hi_p: float = 0.97) -> tuple[np.ndarray, float, float]:
    """Compute SO(2)-rotation-invariant minimum-area quantile OBB midpoint and (major, minor) extents."""
    if len(xy) < 4:
        med = np.median(xy, axis=0)
        return med, 0.01, 0.01
    if len(xy) > 256:
        xy = xy[:: max(1, len(xy) // 256)]
    mean = np.mean(xy, axis=0)
    c = xy - mean  # (N, 2)
    # Project onto 18 orthogonal axis pairs in [0, pi/2) — exact for isotropic shapes (squares/circles) where PCA degenerates
    proj_u = c[:, 0:1] * _OBB_COS[None, :] + c[:, 1:2] * _OBB_SIN[None, :]
    proj_v = -c[:, 0:1] * _OBB_SIN[None, :] + c[:, 1:2] * _OBB_COS[None, :]
    u_lo = np.quantile(proj_u, q_lo_p, axis=0)
    u_hi = np.quantile(proj_u, q_hi_p, axis=0)
    v_lo = np.quantile(proj_v, q_lo_p, axis=0)
    v_hi = np.quantile(proj_v, q_hi_p, axis=0)
    du = np.maximum(0.0, u_hi - u_lo)
    dv = np.maximum(0.0, v_hi - v_lo)
    k = int(np.argmin(du * dv))
    mu = 0.5 * (u_lo[k] + u_hi[k])
    mv = 0.5 * (v_lo[k] + v_hi[k])
    ck, sk = float(_OBB_COS[k]), float(_OBB_SIN[k])
    mid_xy = mean + np.array([mu * ck - mv * sk, mu * sk + mv * ck], float)
    major = float(max(du[k], dv[k]))
    minor = float(min(du[k], dv[k]))
    return mid_xy, major, minor


def _denoise_camera(cam: Camera) -> Camera:
    """Apply lightweight 3x3 hole-safe median filter to depth to suppress noise and isolated dropouts."""
    depth = np.asarray(cam.depth_m, np.float32)
    valid = np.isfinite(depth) & (depth > 0.02) & (depth < 4.0)
    if not np.any(valid):
        return cam
    filled = np.where(valid, depth, 0.0)
    med = ndimage.median_filter(filled, size=3)
    clean_depth = np.where(med > 0.02, med, np.where(valid, depth, 0.0)).astype(cam.depth_m.dtype)
    return Camera(
        rgb=cam.rgb,
        depth_m=clean_depth,
        intrinsics=cam.intrinsics,
        camera_to_world=cam.camera_to_world,
    )


def _summarize_component(
    cam: Camera,
    mask: np.ndarray,
    sup_center: np.ndarray,
    sup_normal: np.ndarray,
) -> Component3D | None:
    pts, uv = backproject(cam, mask)
    if len(pts) < 10:
        return None
    h = (pts - sup_center) @ sup_normal
    h_min = float(np.quantile(h, 0.05))
    h_med = float(np.median(h))
    h_p85 = float(np.quantile(h, 0.85))
    h_p95 = float(np.quantile(h, 0.95))
    h_max = float(np.quantile(h, 0.98))

    xy_mid, obb_major, obb_minor = _obb_extents_and_mid(pts[:, :2], 0.03, 0.97)
    xy_med = np.median(pts[:, :2], axis=0)
    radius = 0.25 * (obb_major + obb_minor)

    # Top flat surface (reduces front-view side-wall perspective bias; median z is unbiased under depth noise)
    top_band_lo = max(h_p95 - 0.004, h_p85 - 0.003)
    top_mask = h >= top_band_lo
    if int(top_mask.sum()) < 8:
        top_mask = h >= (h_p85 - 0.004)
    tp = pts[top_mask] if int(top_mask.sum()) >= 5 else pts
    top_xy_mid, top_major, top_minor = _obb_extents_and_mid(tp[:, :2], 0.05, 0.95)
    top_xy_med = np.median(tp[:, :2], axis=0)
    top_radius = 0.25 * (top_major + top_minor)
    top_z_world = float(np.median(tp[:, 2]))

    H_img, W_img = mask.shape
    touches_border = bool(
        np.any(uv[:, 0] <= 1) or np.any(uv[:, 0] >= W_img - 2)
        or np.any(uv[:, 1] <= 1) or np.any(uv[:, 1] >= H_img - 2)
    )
    stepped_ratio = h_med / max(h_p95, 1e-6)
    return Component3D(
        xy_med=xy_med,
        xy_mid=xy_mid,
        obb_major=obb_major,
        obb_minor=obb_minor,
        radius=radius,
        h_min=h_min,
        h_med=h_med,
        h_p85=h_p85,
        h_p95=h_p95,
        h_max=h_max,
        top_xy_mid=top_xy_mid,
        top_xy_med=top_xy_med,
        top_obb_major=top_major,
        top_obb_minor=top_minor,
        top_radius=top_radius,
        top_z_world=top_z_world,
        pixels=int(mask.sum()),
        stepped_ratio=stepped_ratio,
        touches_border=touches_border,
    )


class StopCubePerception:
    """Color-agnostic, E(3)-equivariant, distractor-, occlusion-, and noise-robust perception for StopCube."""

    def __init__(self, support_perception: Perception | None = None) -> None:
        self._support_estimator = support_perception or Perception(
            PerceptionConfig(views=("front",), geometry_components=True, min_height_m=0.004, min_pixels=12)
        )
        self.state = SceneState()
        self._frame_count = 0
        self._tracks: list[_CandidateTrack] = []
        self._next_track_id = 1
        self._target_candidates: list[_TargetCandidate] = []
        self._next_target_id = 1
        # Set True ONLY when initial pre-motion-lock guess switches from a stationary distractor to the moving cube
        self.initial_cube_track_switched = False
        # Set True when button is re-selected after initial candidate moved or became invalid
        self.button_relocalized = False
        # Set True when visit-verification switches target_xy to a better candidate
        self.target_switched = False

    def _ensure_support(self, obs: Observation) -> tuple[np.ndarray, np.ndarray]:
        if self.state.support_center is None or self.state.support_normal is None:
            sup = self._support_estimator.estimate_support(obs)
            self.state.support_center = np.asarray(sup["center"], float).copy()
            normal = np.asarray(sup["normal"], float).copy()
            if normal[2] < 0:
                normal = -normal
            self.state.support_normal = normal / max(float(np.linalg.norm(normal)), 1e-9)
        return self.state.support_center, self.state.support_normal

    @staticmethod
    def _is_non_tabletop_structure(comp: Component3D) -> bool:
        """Identify robot pedestal / arm / oversized background structure on the LIVE frame (no permanent baking!)."""
        # Robot pedestal sits on the image edge with large height/footprint, or arm links extend far above tabletop
        if comp.touches_border and (comp.h_max > 0.080 or comp.obb_major > 0.135):
            return True
        if comp.h_max > 0.16 or comp.obb_major > 0.24:
            return True
        return False

    def _build_live_non_tabletop_mask(
        self,
        cam: Camera,
        pts: np.ndarray,
        uv: np.ndarray,
        h: np.ndarray,
        depth: np.ndarray,
        not_tcp: np.ndarray,
        c0: np.ndarray,
        n0: np.ndarray,
    ) -> tuple[np.ndarray, list[Component3D]]:
        """Run ONE unclipped live depth segmentation to identify tabletop components AND mask live robot/pedestal pixels.

        Evaluating unclipped components per-frame prevents sliced-pedestal leakage without EVER permanently
        baking a frame-0 arm projection or touching-object blob into a 2D blind spot!
        """
        keep = (h > 0.004) & (h < 0.45) & (depth > 0.03) & (depth < 2.2) & not_tcp
        valid = np.zeros(cam.depth_m.shape, bool)
        valid[uv[keep, 1], uv[keep, 0]] = True
        valid = ndimage.binary_opening(valid, structure=np.ones((2, 2), bool))

        excluded_img_mask = np.zeros(cam.depth_m.shape, bool)
        tabletop_comps: list[Component3D] = []
        for mask in depth_components(cam, valid, 0.016):
            if int(mask.sum()) < 14:
                continue
            comp = _summarize_component(cam, mask, c0, n0)
            if comp is None:
                continue
            if self._is_non_tabletop_structure(comp):
                excluded_img_mask |= mask
                continue
            tabletop_comps.append(comp)
        # Slightly dilate live excluded structure mask (1px) to avoid boundary flying pixels
        if np.any(excluded_img_mask):
            excluded_img_mask = ndimage.binary_dilation(excluded_img_mask, iterations=1)
        return excluded_img_mask, tabletop_comps

    def _button_score(self, comp: Component3D) -> float:
        """Rotation- and scale-flexible score for a stationary push-button."""
        # Reject tiny noise specks
        if comp.obb_minor < 0.018 or comp.pixels < 20:
            return -10.0
        score = 0.0
        # Stepped profile (wider flange/base + narrower raised cap)
        if comp.stepped_ratio < 0.82:
            score += 3.0 * (0.82 - comp.stepped_ratio)
        # Reasonable raised control height (1.2cm .. 10cm)
        if 0.012 <= comp.h_p95 <= 0.10:
            score += 1.0
        # Compact tabletop control footprint (2.5cm .. 18cm, rotation-invariant OBB)
        if 0.025 <= comp.obb_major <= 0.18:
            aspect = comp.obb_minor / max(comp.obb_major, 1e-6)
            if aspect >= 0.45:
                score += 0.8 + 0.4 * aspect
        # Raised cap smaller than base (flexible ratio)
        top_area = comp.top_obb_major * comp.top_obb_minor
        full_area = max(comp.obb_major * comp.obb_minor, 1e-6)
        if 0.06 <= top_area / full_area <= 0.85:
            score += 1.0
        # Exclude known moving cube position
        if self.state.cube_locked_by_motion and self.state.cube_last_xy is not None:
            if float(np.linalg.norm(comp.xy_mid - self.state.cube_last_xy)) < (comp.radius + self.state.cube_radius + 0.015):
                score -= 10.0
        # Exclude known visit-verified target
        if self.state.target_xy is not None:
            if float(np.linalg.norm(comp.xy_mid - self.state.target_xy)) < (comp.radius + self.state.target_radius):
                score -= 5.0
        return score

    def _select_button_from_components(self, comps: list[Component3D], obs: Observation) -> bool:
        """Select best stationary button candidate from live tabletop components."""
        if not comps:
            return False
        # Exclude components overlapping genuinely moving multi-hit tracks (active cube)
        moving_tracks = [
            t for t in self._tracks
            if t.hits >= 3 and (t.max_disp > 0.012 or t.cum_path > 0.018)
        ]
        moving_xys = [t.last_xy for t in moving_tracks]
        moving_inits = [t.init_xy for t in moving_tracks]
        candidates = []
        for c in comps:
            if any(float(np.linalg.norm(c.xy_mid - mxy)) < c.radius + 0.02 for mxy in moving_xys):
                continue
            if any(float(np.linalg.norm(c.xy_mid - ixy)) < 0.015 for ixy in moving_inits):
                continue
            if any(float(np.linalg.norm(c.xy_mid - rxy)) < max(0.035, c.radius + 0.015) for rxy in self.state.rejected_button_xys):
                continue
            candidates.append(c)
        if not candidates:
            return False
        best = max(candidates, key=self._button_score)
        if self._button_score(best) < 0.0:
            return False
        self.state.button_xy = best.xy_mid.copy()
        self.state.button_cap_xy = best.top_xy_mid.copy()
        self.state.button_top_z = best.top_z_world
        self.state.button_radius = max(0.022, best.radius)
        self.state.button_cap_radius = max(0.010, best.top_radius)
        self.state.button_wrist_refined = False
        self.state.button_missing_streak = 0
        if "wrist" in obs.cameras:
            self._try_refine_button_from_wrist(obs, require_approach_window=False)
        return True

    def _try_refine_button_from_wrist(self, obs: Observation, *, require_approach_window: bool = True) -> bool:
        """Refine button cap center & top_z from overhead wrist camera (supports circular, rectangular, domed caps)."""
        if "wrist" not in obs.cameras or self.state.button_cap_xy is None or self.state.button_top_z is None:
            return False
        dist_xy = float(np.linalg.norm(obs.tcp[:2] - self.state.button_cap_xy))
        dz = float(obs.tcp[2] - self.state.button_top_z)
        if require_approach_window:
            if dz < 0.08 or dz > 0.48 or dist_xy > 0.28:
                return False
        c0, n0 = self._ensure_support(obs)
        cam = _denoise_camera(obs.cameras["wrist"])
        pts, _ = backproject(cam)
        if len(pts) == 0:
            return False
        h = (pts - c0) @ n0
        search_r = max(0.045, self.state.button_radius + 0.015)
        near = (
            (np.linalg.norm(pts[:, :2] - self.state.button_cap_xy, axis=1) < search_r)
            & (h > 0.008)
            & (h < 0.12)
            & (~_tcp_robot_mask(pts, obs, z_below_tcp=0.004))
        )
        if int(near.sum()) < 35:
            return False
        bp = pts[near]
        bh = h[near]
        top_h = float(np.quantile(bh, 0.95))
        cap = bh >= (top_h - 0.0045)
        if int(cap.sum()) < 30:
            return False
        cp = bp[cap]
        cap_mid, obb_major, obb_minor = _obb_extents_and_mid(cp[:, :2], 0.04, 0.96)
        # Flexible shape bounds: allows compact, scaled, rectangular, or circular caps while rejecting finger-clipped slivers
        if obb_minor < 0.014 or obb_major > 0.12:
            return False
        if obb_minor / max(obb_major, 1e-6) < 0.45:
            return False
        # Reject finger-clipped truncation where wrist cap shrinks dramatically below expected cap diameter
        if self.state.button_cap_radius > 0.012 and obb_minor < 0.55 * (2.0 * self.state.button_cap_radius):
            return False
        if float(np.linalg.norm(cap_mid - self.state.button_cap_xy)) > max(0.035, self.state.button_radius):
            return False
        self.state.button_cap_xy = cap_mid
        self.state.button_top_z = float(np.quantile(cp[:, 2], 0.80))
        self.state.button_cap_radius = 0.25 * (obb_major + obb_minor)
        if require_approach_window and dz <= 0.34:
            self.state.button_wrist_refined = True
        return True

    def _detect_flush_target_candidates(
        self,
        cam: Camera,
        pts: np.ndarray,
        uv: np.ndarray,
        h: np.ndarray,
        depth: np.ndarray,
        not_robot: np.ndarray,
        cube_xy: np.ndarray | None,
    ) -> list[tuple[np.ndarray, float, int]]:
        """Detect compact flush (h ~ 0) markers on the tabletop using BOTH chromatic AND luminance contrast.

        Handles colored, white, gray, black, and dark-shadowed markers while excluding specular glare,
        button footprint, and the moving cube (Advisory #4 + Blocker #3C).
        """
        on_table = (np.abs(h) < 0.0065) & (depth > 0.05) & (depth < 2.0) & not_robot
        if self.state.button_xy is not None:
            on_table &= np.linalg.norm(pts[:, :2] - self.state.button_xy, axis=1) > (self.state.button_radius + 0.025)
        if cube_xy is not None:
            on_table &= np.linalg.norm(pts[:, :2] - cube_xy, axis=1) > (self.state.cube_radius + 0.035)
        if int(on_table.sum()) < 200:
            return []
        table_mask = np.zeros(cam.depth_m.shape, bool)
        table_mask[uv[on_table, 1], uv[on_table, 0]] = True
        H, S, V = hsv(cam.rgb)
        med_h = float(np.median(H[table_mask]))
        med_s = float(np.median(S[table_mask]))
        med_v = float(np.median(V[table_mask]))
        mad_v = float(np.median(np.abs(V[table_mask] - med_v))) + 0.03

        h_diff = np.minimum(np.abs(H - med_h), 1.0 - np.abs(H - med_h))
        # Chromatic anomaly (colored markers)
        chroma_anom = (S > 0.16) & (V > 0.10) & ((h_diff > 0.10) | (np.abs(S - med_s) > 0.28))
        # Achromatic / luminance anomaly (white, gray, black, or dark markers); suppresses bright glare on bright tables
        lum_anom = (np.abs(V - med_v) > max(0.20, 4.0 * mad_v)) & (~((V > 0.95) & (med_v > 0.65)))
        low_sat_contrast = (S < 0.18) & (med_s > 0.25) & (V < 0.94) & (np.abs(V - med_v) > max(0.10, 2.0 * mad_v))
        anom_mask = table_mask & (chroma_anom | lum_anom | low_sat_contrast)
        anom_mask = ndimage.binary_opening(anom_mask, structure=np.ones((2, 2), bool))
        anom_mask = ndimage.binary_closing(anom_mask, iterations=1)

        lab, nlab = ndimage.label(anom_mask)
        out: list[tuple[np.ndarray, float, int]] = []
        for idx in range(1, nlab + 1):
            m = lab == idx
            cnt = int(m.sum())
            if cnt < 22 or cnt > 2200:
                continue
            cp, _ = backproject(cam, m)
            if len(cp) < 16:
                continue
            xy_mid, obb_major, obb_minor = _obb_extents_and_mid(cp[:, :2], 0.05, 0.95)
            if obb_major > 0.22 or obb_minor < 0.015:
                continue
            if obb_minor / max(obb_major, 1e-6) < 0.45:
                continue
            out.append((xy_mid, 0.25 * (obb_major + obb_minor), cnt))
        return out

    def _upsert_target_candidate(
        self,
        xy: np.ndarray,
        radius: float,
        top_h: float,
        is_flush: bool,
        pixels: int,
    ) -> None:
        # Match existing target candidate within generous capture radius (handles crescent -> full expansion!)
        for cand in self._target_candidates:
            gate = max(0.032, 1.4 * max(cand.radius, radius))
            if float(np.linalg.norm(cand.xy - xy)) <= gate:
                if cand.is_flush and not is_flush:
                    # Upgrade flush candidate to 3D raised measurement
                    cand.is_flush = False
                    cand.samples_xy.clear()
                    cand.samples_rad.clear()
                    cand.samples_h.clear()
                cand.add_sample(xy, radius, top_h, pixels, self._frame_count)
                return
        cid = self._next_target_id
        self._next_target_id += 1
        cand = _TargetCandidate(
            cand_id=cid,
            xy=np.asarray(xy, float).copy(),
            radius=float(radius),
            top_h=float(top_h),
            is_flush=bool(is_flush),
            pixels=int(pixels),
            last_seen_frame=self._frame_count,
        )
        cand.add_sample(xy, radius, top_h, pixels, self._frame_count)
        self._target_candidates.append(cand)

    def _update_target_candidates_and_select(
        self,
        cam: Camera,
        pts: np.ndarray,
        uv: np.ndarray,
        h: np.ndarray,
        depth: np.ndarray,
        not_robot: np.ndarray,
        not_btn: np.ndarray,
        cube_xy: np.ndarray | None,
    ) -> None:
        """Continuously maintain multi-candidate stationary targets and select by geometry + cube visit verification."""
        self.target_switched = False

        # 1. Discover/refine 3D low-profile flat discs (every frame early on, then every 4th frame once stable)
        active_cand = next((c for c in self._target_candidates if c.cand_id == self.state.active_target_id), None)
        target_stable = active_cand is not None and active_cand.hits >= 12 and (not active_cand.is_flush or active_cand.visit_count >= 1)
        run_3d_scan = (not target_stable) or (self._frame_count % 4 == 0)

        low_max_h = (self.state.cube_top_h - 0.004) if self.state.cube_locked_by_motion else 0.026
        if run_3d_scan and low_max_h > 0.006:
            not_cube = np.ones(len(pts), bool)
            if cube_xy is not None:
                not_cube = np.linalg.norm(pts[:, :2] - cube_xy, axis=1) > (self.state.cube_radius + 0.045)
            keep_t = (h > 0.0035) & (h < low_max_h) & (depth > 0.05) & (depth < 2.2) & not_robot & not_btn & not_cube
            valid_t = np.zeros(cam.depth_m.shape, bool)
            valid_t[uv[keep_t, 1], uv[keep_t, 0]] = True
            valid_t = ndimage.binary_opening(valid_t, structure=np.ones((2, 2), bool))
            for mask in depth_components(cam, valid_t, 0.016):
                if int(mask.sum()) < 28:
                    continue
                comp = _summarize_component(cam, mask, self.state.support_center, self.state.support_normal)
                if comp is None or self._is_non_tabletop_structure(comp):
                    continue
                if comp.h_med > low_max_h or comp.obb_major > 0.22 or comp.obb_minor < 0.018:
                    continue
                if comp.obb_minor / max(comp.obb_major, 1e-6) < 0.45:
                    continue
                if comp.stepped_ratio > 0.68:
                    if cube_xy is not None and float(np.linalg.norm(comp.xy_mid - cube_xy)) < (comp.radius + self.state.cube_radius + 0.025):
                        continue
                    self._upsert_target_candidate(comp.xy_mid, comp.radius, comp.h_med, False, comp.pixels)

        # 2. Opportunistically discover flush planar candidates (runs periodically even if a 3D distractor exists!)
        run_flush_scan = (self._frame_count <= 10) or (not self._target_candidates) or (self._frame_count % 10 == 0)
        if run_flush_scan:
            for fxy, frad, fpx in self._detect_flush_target_candidates(cam, pts, uv, h, depth, not_robot, cube_xy):
                if any((not c.is_flush) and float(np.linalg.norm(c.xy - fxy)) < max(c.radius, frad) + 0.02 for c in self._target_candidates):
                    continue
                self._upsert_target_candidate(fxy, frad, 0.0, True, fpx)

        # 3. Prune ONLY candidates that overlap the button OR vanished while completely CLEAR of cube & robot!
        pruned: list[_TargetCandidate] = []
        for cand in self._target_candidates:
            if self.state.button_xy is not None and float(np.linalg.norm(cand.xy - self.state.button_xy)) < (self.state.button_radius + 0.015):
                continue
            cube_clear = cube_xy is None or float(np.linalg.norm(cand.xy - cube_xy)) > (cand.radius + self.state.cube_radius + 0.045)
            if run_3d_scan and not cand.is_flush and cube_clear and cand.last_seen_frame < self._frame_count:
                cand.clear_missing_streak += 1
            if not cand.is_flush and cand.clear_missing_streak >= 4:
                continue
            pruned.append(cand)
        self._target_candidates = pruned

        # 4. Update cube visit statistics for EVERY candidate in the pool (disambiguates distractors!)
        if cube_xy is not None and self.state.cube_locked_by_motion:
            for cand in self._target_candidates:
                d = float(np.linalg.norm(cube_xy - cand.xy))
                cand.min_cube_dist = min(cand.min_cube_dist, d)
                r_in = max(0.016, cand.radius * 0.95)
                r_out = max(r_in * 1.45, cand.radius + self.state.cube_radius)
                if not cand._cube_inside and d <= r_in:
                    cand._cube_inside = True
                    cand.visit_count += 1
                elif cand._cube_inside and d >= r_out:
                    cand._cube_inside = False

        if not self._target_candidates:
            return

        # 5. Select the best target candidate:
        #    Visit-verified candidates strongly outrank unvisited distractors; before first visit,
        #    prefer flat 3D raised discs strictly below cube height, then flush markers.
        def _target_rank(c: _TargetCandidate) -> tuple[int, int, int, float]:
            # Strongly prefer candidates that have actually been visited by the moving cube!
            visited_tier = 2 if c.visit_count >= 1 else (1 if c.min_cube_dist < max(0.045, c.radius * 1.5) else 0)
            # Prefer flat 3D discs below cube height over flush markers (only before visits disambiguate)
            below_cube = 1 if ((not c.is_flush) and c.top_h < self.state.cube_top_h - 0.004) else 0
            # Prefer persistent stationary candidates seen multiple frames
            stable = 1 if c.hits >= 2 else 0
            return (visited_tier, c.visit_count, below_cube + stable, float(min(c.pixels, 600)))

        best = max(self._target_candidates, key=_target_rank)
        if self.state.active_target_id is not None and best.cand_id != self.state.active_target_id:
            self.target_switched = True
        self.state.active_target_id = best.cand_id
        self.state.target_xy = best.xy.copy()
        self.state.target_radius = best.radius
        self.state.target_top_h = best.top_h
        self.state.target_is_flush = best.is_flush

    def _update_cube_tracks(
        self,
        obs: Observation,
        cube_comps: list[Component3D],
    ) -> np.ndarray | None:
        """Associate elevated candidates across frames with occlusion-tolerant re-acquisition (Blocker #1 fix)."""
        self.initial_cube_track_switched = False
        now_t = float(obs.ref.time_s)
        f_idx = int(obs.ref.index)

        # Pass 1: Velocity-predicted nearest-neighbor association.
        # Associate ALREADY-MOVING tracks strictly BEFORE stationary tracks so a stationary object/target
        # underneath the moving cube can NEVER hijack the moving cube's live detection!
        used_comp: set[int] = set()
        used_trk: set[int] = set()
        updated_ids: set[int] = set()

        for mover_stage in (True, False):
            pairs: list[tuple[float, int, int]] = []
            for ti, trk in enumerate(self._tracks):
                if ti in used_trk:
                    continue
                is_mover = (trk.max_disp > 0.012 or trk.cum_path > 0.018)
                if is_mover != mover_stage:
                    continue
                dt_actual = max(0.0, now_t - trk.last_time_s)
                dt_pred = min(0.25, dt_actual)
                pred = trk.last_xy + trk.vel_xy * dt_pred
                # Only already-moving tracks expand gate across occlusion; stationary tracks stay tightly local
                gate = min(0.65, max(0.065, 1.35 * max(dt_actual, 0.05))) if mover_stage else 0.065
                for ci, comp in enumerate(cube_comps):
                    if ci in used_comp:
                        continue
                    d = float(np.linalg.norm(comp.top_xy_mid - pred))
                    if d <= gate:
                        pairs.append((d, ti, ci))
            pairs.sort(key=lambda x: x[0])
            for _, ti, ci in pairs:
                if ti in used_trk or ci in used_comp:
                    continue
                used_trk.add(ti)
                used_comp.add(ci)
                self._apply_track_match(self._tracks[ti], cube_comps[ci], f_idx, now_t)
                updated_ids.add(self._tracks[ti].track_id)

        # Pass 2: Occlusion / sharp-reversal re-acquisition for the active moving cube track!
        # If the locked moving cube wasn't matched in Pass 1 (e.g. long occlusion + direction reversal),
        # re-acquire any unmatched component with compatible height/size rather than deadlocking on a ghost track.
        if self.state.cube_locked_by_motion and self.state.cube_track_id is not None and self.state.cube_track_id not in updated_ids:
            active_trk = next((t for t in self._tracks if t.track_id == self.state.cube_track_id), None)
            unmatched_cis = [ci for ci in range(len(cube_comps)) if ci not in used_comp]
            if active_trk is not None and unmatched_cis:
                # Filter out unmatched components that match height/scale of the cube
                compat = [
                    ci for ci in unmatched_cis
                    if abs(cube_comps[ci].h_med - active_trk.h_med) <= max(0.015, 0.45 * active_trk.h_med)
                ]
                reacq_pool = compat if compat else unmatched_cis
                best_ci = min(reacq_pool, key=lambda ci: float(np.linalg.norm(cube_comps[ci].top_xy_mid - active_trk.last_xy)))
                used_comp.add(best_ci)
                self._apply_track_match(active_trk, cube_comps[best_ci], f_idx, now_t)
                updated_ids.add(active_trk.track_id)

        # Spawn tracks for remaining unmatched components
        for ci, comp in enumerate(cube_comps):
            if ci in used_comp:
                continue
            tid = self._next_track_id
            self._next_track_id += 1
            xy = comp.top_xy_mid.copy()
            self._tracks.append(
                _CandidateTrack(
                    track_id=tid,
                    init_xy=xy.copy(),
                    last_xy=xy.copy(),
                    last_time_s=now_t,
                    h_med=comp.h_med,
                    radius=max(0.012, comp.top_radius),
                    hits=1,
                    init_history=[(f_idx, now_t, xy.copy())],
                )
            )
            updated_ids.add(tid)

        # Prune stale unobserved non-active tracks (and expire even an inactive ghost after 1.5s if another moving track is active)
        has_active_other_mover = any(
            (t.track_id != self.state.cube_track_id)
            and (t.track_id in updated_ids)
            and (t.max_disp > 0.012 or t.cum_path > 0.018)
            for t in self._tracks
        )
        kept_tracks: list[_CandidateTrack] = []
        for t in self._tracks:
            age = now_t - t.last_time_s
            if t.track_id == self.state.cube_track_id:
                if has_active_other_mover and age > 0.40:
                    continue
                kept_tracks.append(t)
            elif age <= 0.60:
                kept_tracks.append(t)
        self._tracks = kept_tracks

        if not self._tracks:
            return None

        # Select moving cube: ALWAYS prioritize recently observed moving tracks (prevents ghost-track deadlock!)
        moving_tracks = [t for t in self._tracks if t.max_disp > 0.012 or t.cum_path > 0.018]
        prev_tid = self.state.cube_track_id
        was_locked = self.state.cube_locked_by_motion
        if moving_tracks:
            def _mover_key(t: _CandidateTrack) -> tuple[int, float, int]:
                recent = 1 if (now_t - t.last_time_s) <= 0.35 else 0
                return (recent, t.max_disp + 0.3 * t.cum_path, t.hits)

            chosen = max(moving_tracks, key=_mover_key)
            # Only trigger full trajectory replacement during initial startup disambiguation (before motion lock)!
            # After motion lock, preserve all previously counted passes across any re-acquisition!
            if (not was_locked) and chosen.track_id != prev_tid and prev_tid is not None:
                self.initial_cube_track_switched = True
            self.state.cube_track_id = chosen.track_id
            self.state.cube_locked_by_motion = True
        else:
            existing = next((t for t in self._tracks if t.track_id == prev_tid and (now_t - t.last_time_s) <= 0.35), None)
            chosen = existing if existing is not None else max(self._tracks, key=lambda t: (int(t.track_id in updated_ids), t.hits))
            self.state.cube_track_id = chosen.track_id

        self.state.cube_top_h = chosen.h_med
        self.state.cube_radius = chosen.radius
        if chosen.track_id in updated_ids:
            self.state.cube_last_xy = chosen.last_xy.copy()
            return chosen.last_xy.copy()
        return None

    def _apply_track_match(self, trk: _CandidateTrack, comp: Component3D, f_idx: int, now_t: float) -> None:
        dt = max(now_t - trk.last_time_s, 1e-4)
        step_disp = float(np.linalg.norm(comp.top_xy_mid - trk.last_xy))
        if dt <= 0.25:
            inst_v = (comp.top_xy_mid - trk.last_xy) / dt
            trk.vel_xy = 0.4 * trk.vel_xy + 0.6 * inst_v
        else:
            # Reset stale velocity across long occlusion so it doesn't corrupt next-frame prediction
            trk.vel_xy = np.zeros(2, float)
        trk.last_xy = comp.top_xy_mid.copy()
        trk.last_time_s = now_t
        trk.cum_path += step_disp
        trk.max_disp = max(trk.max_disp, float(np.linalg.norm(trk.last_xy - trk.init_xy)))
        trk.h_med = 0.8 * trk.h_med + 0.2 * comp.h_med
        trk.radius = 0.8 * trk.radius + 0.2 * max(0.012, comp.top_radius)
        trk.hits += 1
        # Keep startup history only while pre-lock disambiguation is still possible
        if not self.state.cube_locked_by_motion:
            trk.init_history.append((f_idx, now_t, trk.last_xy.copy()))

    def active_cube_init_history(self) -> list[tuple[int, float, np.ndarray]]:
        """Return startup (frame_index, time_s, xy) history of the selected track for pre-lock replay."""
        for trk in self._tracks:
            if trk.track_id == self.state.cube_track_id:
                return list(trk.init_history)
        return []

    def try_find_button_from_wrist(self, obs: Observation) -> bool:
        """Fallback button discovery directly in wrist camera if front view is occluded."""
        if "wrist" not in obs.cameras:
            return False
        c0, n0 = self._ensure_support(obs)
        cam = _denoise_camera(obs.cameras["wrist"])
        pts, uv = backproject(cam)
        if len(pts) == 0:
            return False
        h = (pts - c0) @ n0
        depth = cam.depth_m[uv[:, 1], uv[:, 0]]
        not_tcp = ~_tcp_robot_mask(pts, obs, z_below_tcp=0.008)
        _, comps = self._build_live_non_tabletop_mask(cam, pts, uv, h, depth, not_tcp, c0, n0)
        return self._select_button_from_components(comps, obs)

    def _is_button_sightline_occluded(
        self,
        cam: Camera,
        obs: Observation,
        live_excluded_img: np.ndarray,
    ) -> bool:
        """Check whether the front-camera sightline to the known button is occluded by arm/occluder/dropout."""
        if self.state.button_xy is None or self.state.button_top_z is None:
            return False
        pt3 = np.array([[self.state.button_xy[0], self.state.button_xy[1], self.state.button_top_z]], float)
        uv_proj, expected_z = project(cam, pt3)
        u0, v0 = int(round(float(uv_proj[0, 0]))), int(round(float(uv_proj[0, 1])))
        H_img, W_img = cam.depth_m.shape
        if u0 < 0 or u0 >= W_img or v0 < 0 or v0 >= H_img or expected_z[0] <= 0.05:
            return True
        r = 8
        v_lo, v_hi = max(0, v0 - r), min(H_img, v0 + r + 1)
        u_lo, u_hi = max(0, u0 - r), min(W_img, u0 + r + 1)
        patch_d = cam.depth_m[v_lo:v_hi, u_lo:u_hi]
        patch_ex = live_excluded_img[v_lo:v_hi, u_lo:u_hi]
        total = max(int(patch_d.size), 1)
        # Foreground occlusion (arm/occluder closer than button), robot-masked pixels, or depth holes
        occluded = (~np.isfinite(patch_d)) | (patch_d <= 0.02) | (patch_d < float(expected_z[0]) - 0.035) | patch_ex
        if float(np.sum(occluded)) / total >= 0.30:
            return True
        # Also treat as occluded if TCP XY is directly close to the button
        if float(np.linalg.norm(obs.tcp[:2] - self.state.button_xy)) < (self.state.button_radius + 0.06):
            return True
        return False

    def reject_current_button_and_select_next(self, obs: Observation) -> bool:
        """Mark current button location as non-actuating and select the next-ranked static candidate (Advisory #1)."""
        if self.state.button_xy is not None:
            self.state.rejected_button_xys.append(self.state.button_xy.copy())
        self.state.button_xy = None
        self.state.button_cap_xy = None
        self.state.button_top_z = None
        self.state.button_wrist_refined = False
        self.state.button_missing_streak = 0
        c0, n0 = self._ensure_support(obs)
        for cname in ("front", "wrist"):
            if cname not in obs.cameras:
                continue
            cam = _denoise_camera(obs.cameras[cname])
            pts, uv = backproject(cam)
            if len(pts) == 0:
                continue
            h = (pts - c0) @ n0
            depth = cam.depth_m[uv[:, 1], uv[:, 0]]
            not_tcp = ~_tcp_robot_mask(pts, obs, z_below_tcp=0.010)
            _, comps = self._build_live_non_tabletop_mask(cam, pts, uv, h, depth, not_tcp, c0, n0)
            if self._select_button_from_components(comps, obs):
                self.button_relocalized = True
                return True
        return False

    def update(self, obs: Observation, *, allow_button_relocalize: bool = True) -> np.ndarray | None:
        """Process one live Observation, refine static scene entities, and return measured cube 2D XY (or None)."""
        self._frame_count += 1
        self.button_relocalized = False
        self.target_switched = False
        self.initial_cube_track_switched = False

        c0, n0 = self._ensure_support(obs)
        cam = _denoise_camera(obs.cameras["front"])
        pts, uv = backproject(cam)
        if len(pts) == 0:
            return None
        h = (pts - c0) @ n0
        depth = cam.depth_m[uv[:, 1], uv[:, 0]]
        not_tcp = ~_tcp_robot_mask(pts, obs, z_below_tcp=0.015)

        # 1. Per-frame unclipped segmentation: excludes live robot pedestal/arm without permanent baking!
        live_excluded_img, all_comps = self._build_live_non_tabletop_mask(cam, pts, uv, h, depth, not_tcp, c0, n0)
        not_robot = not_tcp & (~live_excluded_img[uv[:, 1], uv[:, 0]])

        # 2. Initialize button on first valid frame (or whenever currently unknown)
        if self.state.button_xy is None:
            self._select_button_from_components(all_comps, obs)

        # 3. Overhead wrist refinement for button cap during approach
        if not self.state.button_wrist_refined:
            self._try_refine_button_from_wrist(obs, require_approach_window=True)

        # 4. Sightline-aware continuous button self-consistency check prior to plunge (Blocker #1 R2 fix):
        #    - If a confirmed moving cube originated at button_xy, immediately invalidate and replace (or wait safely if occluded).
        #    - Otherwise, ONLY treat button as missing when front sightline is genuinely UNOCCLUDED (seeing empty table),
        #      and atomically replace ONLY when a valid replacement is found (never wiping valid button during occlusion!).
        if allow_button_relocalize and self.state.button_xy is not None:
            button_originated_mover = any(
                t.hits >= 3 and t.max_disp > 0.025
                and float(np.linalg.norm(t.init_xy - self.state.button_xy)) < max(0.025, self.state.button_radius)
                for t in self._tracks
            )
            if button_originated_mover:
                # Proven false button (was a moving cube): invalidate and attempt immediate replacement
                self.state.button_xy = None
                self.state.button_cap_xy = None
                self.state.button_top_z = None
                self.state.button_wrist_refined = False
                self.state.button_missing_streak = 0
                if self._select_button_from_components(all_comps, obs):
                    self.button_relocalized = True
            elif not self._is_button_sightline_occluded(cam, obs, live_excluded_img):
                near_btn = (
                    (np.linalg.norm(pts[:, :2] - self.state.button_xy, axis=1) < self.state.button_radius + 0.015)
                    & (h > 0.008)
                    & (h < 0.14)
                    & not_robot
                )
                if int(near_btn.sum()) < 15:
                    self.state.button_missing_streak += 1
                else:
                    self.state.button_missing_streak = 0
                if self.state.button_missing_streak >= 2:
                    # Atomic swap: preserve existing button if no replacement candidate is visible right now
                    saved = (
                        self.state.button_xy.copy(),
                        None if self.state.button_cap_xy is None else self.state.button_cap_xy.copy(),
                        self.state.button_top_z,
                        self.state.button_radius,
                        self.state.button_cap_radius,
                        self.state.button_wrist_refined,
                    )
                    self.state.button_xy = None
                    self.state.button_cap_xy = None
                    self.state.button_top_z = None
                    self.state.button_wrist_refined = False
                    if self._select_button_from_components(all_comps, obs):
                        self.button_relocalized = True
                    else:
                        (
                            self.state.button_xy,
                            self.state.button_cap_xy,
                            self.state.button_top_z,
                            self.state.button_radius,
                            self.state.button_cap_radius,
                            self.state.button_wrist_refined,
                        ) = saved
                        self.state.button_missing_streak = 0
            else:
                # Sightline occluded (arm/occluder/dropout): preserve valid button state cleanly
                self.state.button_missing_streak = 0

        not_btn = np.ones(len(pts), bool)
        if self.state.button_xy is not None:
            not_btn = np.linalg.norm(pts[:, :2] - self.state.button_xy, axis=1) > (self.state.button_radius + 0.020)

        # 5. Segment elevated volumetric objects strictly above any confirmed lower 3D target disc
        #    Only slice above target_top_h when target is confirmed shorter than the cube!
        has_lower_3d_target = (
            self.state.target_xy is not None
            and (not self.state.target_is_flush)
            and self.state.target_top_h > 0.004
            and ((not self.state.cube_locked_by_motion) or self.state.target_top_h < self.state.cube_top_h - 0.004)
        )
        if has_lower_3d_target:
            cube_min_h = max(0.006, self.state.target_top_h + 0.0045)
        else:
            cube_min_h = max(0.006, min(0.016, self.state.cube_top_h * 0.45))

        keep_cube = (h > cube_min_h) & (h < 0.15) & (depth > 0.05) & (depth < 2.2) & not_robot & not_btn
        valid_cube = np.zeros(cam.depth_m.shape, bool)
        valid_cube[uv[keep_cube, 1], uv[keep_cube, 0]] = True
        valid_cube = ndimage.binary_opening(valid_cube, structure=np.ones((2, 2), bool))

        cube_comps: list[Component3D] = []
        for mask in depth_components(cam, valid_cube, 0.016):
            if int(mask.sum()) < 14:
                continue
            comp = _summarize_component(cam, mask, c0, n0)
            if comp is None or self._is_non_tabletop_structure(comp):
                continue
            if comp.obb_major > 0.18 or comp.obb_minor < 0.012:
                continue
            cube_comps.append(comp)

        cube_xy = self._update_cube_tracks(obs, cube_comps)

        # 6. Maintain multi-candidate stationary target pool (3D raised + flush chroma/luminance) & visit-verify!
        self._update_target_candidates_and_select(cam, pts, uv, h, depth, not_robot, not_btn, cube_xy)

        return cube_xy
