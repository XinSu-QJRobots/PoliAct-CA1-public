"""Scale-equivariant, kinematic-masked, occlusion-aware closed-population cover tracker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from poliact.contracts import Observation
from poliact.perception import backproject, project

from .scene_init import InitialScene


@dataclass
class TrackedCover:
    index: int
    cube_id: str
    color: str
    xyz: np.ndarray             # [x, y, cover_top_z]
    velocity_xy: np.ndarray     # [vx, vy] m/s
    speed_m_s: float
    miss_count: int
    miss_time_s: float
    visibility: str             # "observed" | "occluded" | "predicted" | "held" | "uncovered"
    actionable: bool
    is_stationary: bool


def robot_points_mask(
    pts: np.ndarray,
    obs: Observation,
    robot_base_xy: np.ndarray | None,
    *,
    held_cover_h: float | None = None,
    held_cover_r: float = 0.065,
) -> np.ndarray:
    """Exact kinematic mask of Panda fingers, hand palm, wrist, arm corridor, and any held cover."""
    tcp = np.asarray(obs.tcp[:3], float)
    rpy = np.asarray(obs.tcp[3:6], float)
    R = Rotation.from_euler("xyz", rpy).as_matrix()
    rel = (pts - tcp[None, :]) @ R

    f0 = float(obs.fingers_m[0]) if len(obs.fingers_m) >= 1 else 0.04
    f1 = float(obs.fingers_m[1]) if len(obs.fingers_m) >= 2 else f0

    in_x = np.abs(rel[:, 0]) < 0.022
    in_z_finger = (rel[:, 2] > -0.058) & (rel[:, 2] < 0.022)
    if f0 + f1 < 0.015:
        # Closed Panda fingers (~4cm wide total) kept tight so nearby passing covers remain visible
        in_finger = in_x & in_z_finger & (np.abs(rel[:, 1]) < 0.034)
    else:
        # Exclude ONLY finger bodies outside the inner gap so objects between open jaws remain visible!
        in_finger = in_x & in_z_finger & (
            ((rel[:, 1] > f0 - 0.003) & (rel[:, 1] < f0 + 0.032))
            | ((rel[:, 1] < -(f1 - 0.003)) & (rel[:, 1] > -(f1 + 0.032)))
        )

    # Panda hand palm housing above finger roots (bottom flange sits at rel_z ~ -0.041m;
    # -0.036m covers the full flange with margin so zero robot points leak into tall obstacles)
    in_palm = (
        (rel[:, 2] > -0.45)
        & (rel[:, 2] < -0.036)
        & (np.abs(rel[:, 0]) < 0.075)
        & (np.abs(rel[:, 1]) < 0.115)
    )
    mask = in_finger | in_palm

    # Upper wrist/forearm column above TCP
    d_tcp_xy = np.linalg.norm(pts[:, :2] - tcp[None, :2], axis=1)
    mask |= (d_tcp_xy < 0.125) & (pts[:, 2] > tcp[2] + 0.038)

    # When actively holding a cover, mask the lifted cover body hanging below TCP so it cannot
    # pollute the tall-obstacle map or tabletop boss detections!
    if held_cover_h is not None:
        in_held = (d_tcp_xy < held_cover_r) & (rel[:, 2] > -0.025) & (rel[:, 2] < held_cover_h + 0.025)
        mask |= in_held

    if robot_base_xy is not None:
        db = np.linalg.norm(pts[:, :2] - robot_base_xy[None, :], axis=1)
        mask |= db < 0.16
        v = tcp[:2] - robot_base_xy
        L = float(np.linalg.norm(v))
        if L > 1e-3:
            t = np.clip(((pts[:, :2] - robot_base_xy[None, :]) @ v) / (L * L), 0.0, 1.05)
            cl = robot_base_xy[None, :] + t[:, None] * v[None, :]
            d_arm = np.linalg.norm(pts[:, :2] - cl, axis=1)
            mask |= (d_arm < 0.100) & (pts[:, 2] > tcp[2] + 0.038)
    return mask


def point_free_space(obs: Observation, xyz: np.ndarray, *, clearance_m: float = 0.032) -> bool:
    """Return True if at least one calibrated camera clearly sees empty space THROUGH xyz."""
    pt = np.asarray(xyz, float).reshape(1, 3)
    margin = max(0.008, float(clearance_m))
    for cam in obs.cameras.values():
        uv, depth = project(cam, pt)
        u, v, z = float(uv[0, 0]), float(uv[0, 1]), float(depth[0])
        H, W = cam.depth_m.shape
        if z <= 0.03 or not (3 <= u < W - 3 and 3 <= v < H - 3):
            continue
        ui, vi = int(round(u)), int(round(v))
        patch = cam.depth_m[vi - 1 : vi + 2, ui - 1 : ui + 2]
        valid = patch[np.isfinite(patch) & (patch > 0.02)]
        if len(valid) >= 5 and float(np.min(valid)) > z + margin:
            return True
    return False


def point_occluded(obs: Observation, xyz: np.ndarray) -> bool:
    """Return True if world point xyz is occluded or out-of-FOV in all calibrated cameras."""
    pt = np.asarray(xyz, float).reshape(1, 3)
    for cam in obs.cameras.values():
        uv, depth = project(cam, pt)
        u, v, z = float(uv[0, 0]), float(uv[0, 1]), float(depth[0])
        H, W = cam.depth_m.shape
        if z <= 0.03 or not (2 <= u < W - 2 and 2 <= v < H - 2):
            continue
        ui, vi = int(round(u)), int(round(v))
        patch = cam.depth_m[vi - 1 : vi + 2, ui - 1 : ui + 2]
        valid = patch[np.isfinite(patch) & (patch > 0.02)]
        if len(valid) == 0:
            continue
        if float(np.max(valid)) >= z - 0.025:
            return False
    return True


def estimate_boss_pose_and_yaw(
    obs: Observation,
    center_xy: np.ndarray,
    sup_z: float,
    cover_top_h: float,
    boss_w: float,
    current_yaw: float,
    robot_base_xy: np.ndarray | None,
) -> tuple[np.ndarray, float, float, int]:
    """Measure live top-boss center [x, y, top_z], flush grasp yaw (C4 square or C2 narrow-axis rect), and span."""
    z_lo = sup_z + cover_top_h - max(0.008, 0.14 * cover_top_h)
    z_hi = sup_z + cover_top_h + 0.010
    search_r = max(0.028, 0.90 * boss_w)

    pts_list: list[np.ndarray] = []
    for cname in ("wrist", "front"):
        cam = obs.cameras.get(cname)
        if cam is None:
            continue
        pts, _ = backproject(cam, stride=1)
        pts = pts[np.isfinite(pts[:, 2])]
        if len(pts) == 0:
            continue
        pts = pts[~robot_points_mask(pts, obs, robot_base_xy)]
        if len(pts) == 0:
            continue
        dxy = np.linalg.norm(pts[:, :2] - center_xy[None, :], axis=1)
        m = (dxy <= search_r) & (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
        if m.any():
            pts_list.append(pts[m])
            if cname == "wrist" and int(np.sum(m)) >= 80:
                break

    if not pts_list:
        fallback_xyz = np.array([float(center_xy[0]), float(center_xy[1]), sup_z + cover_top_h], float)
        return fallback_xyz, float(current_yaw), float(boss_w), 0

    pts = np.vstack(pts_list)
    z_top = float(np.percentile(pts[:, 2], 90))
    top_pts = pts[pts[:, 2] >= z_top - 0.0045]
    if len(top_pts) < 16:
        top_pts = pts

    xy = top_pts[:, :2]
    mean_xy = np.mean(xy, axis=0)
    centered = xy - mean_xy

    # Scan [0, 90) degrees for minimum-area bounding box of the top face
    best_deg = 0.0
    best_area = float("inf")
    best_spans = (boss_w, boss_w)  # (span_along_u, span_along_v)
    best_center = mean_xy
    for deg in np.linspace(0.0, 90.0, 91, endpoint=False):
        rad = float(np.radians(deg))
        c, s = float(np.cos(rad)), float(np.sin(rad))
        u_proj = centered[:, 0] * c + centered[:, 1] * s
        v_proj = -centered[:, 0] * s + centered[:, 1] * c
        u_lo, u_hi = np.quantile(u_proj, [0.02, 0.98])
        v_lo, v_hi = np.quantile(v_proj, [0.02, 0.98])
        su = float(u_hi - u_lo)
        sv = float(v_hi - v_lo)
        if min(su, sv) < 0.010:
            continue
        area = su * sv
        if area < best_area:
            best_area = area
            best_deg = float(deg)
            best_spans = (su, sv)
            u_mid = 0.5 * (u_lo + u_hi)
            v_mid = 0.5 * (v_lo + v_hi)
            best_center = mean_xy + np.array([u_mid * c - v_mid * s, u_mid * s + v_mid * c], float)

    # Under top_down(yaw) = [pi, 0, yaw], hand finger-opening axis (local Y) is along [sin(yaw), -cos(yaw)]
    # which is perpendicular to [cos(yaw), sin(yaw)] (the u-axis at angle=yaw).
    # So yaw = best_deg aligns hand local Y (jaw opening) across the v-axis (span sv)!
    su, sv = best_spans
    angle_rad = float(np.radians(best_deg))
    if max(su, sv) / max(min(su, sv), 1e-4) > 1.22:
        # Noticeably rectangular top: C2 (180-deg) symmetry aligning jaws across the NARROW axis!
        narrow_yaw = angle_rad if sv <= su else (angle_rad + np.pi / 2.0)
        choices = [narrow_yaw + k * np.pi for k in range(-3, 4)]
    else:
        # Square top: C4 (90-deg) symmetry minimizes wrist rotation
        choices = [angle_rad + k * (np.pi / 2.0) for k in range(-6, 7)]

    chosen = min(
        choices,
        key=lambda y: abs(float(np.arctan2(np.sin(y - current_yaw), np.cos(y - current_yaw)))),
    )
    aligned_yaw = float(current_yaw + np.arctan2(np.sin(chosen - current_yaw), np.cos(chosen - current_yaw)))
    boss_xyz = np.array([float(best_center[0]), float(best_center[1]), z_top], float)
    measured_w = float(min(su, sv))
    return boss_xyz, aligned_yaw, measured_w, int(len(top_pts))


class TopBossClosedTracker:
    """Scale-equivariant closed-population tracker for visually identical moving covers."""

    def __init__(self, scene: InitialScene) -> None:
        self.scene = scene
        self.sup_z = scene.support_z
        self.robot_base_xy = scene.robot_base_xy
        self.cube_ids = [c.cube_id for c in scene.cubes]
        self.colors = [c.color for c in scene.cubes]
        self.n = len(scene.cubes)

        self.pos = np.array([c.xyz[:2] for c in scene.cubes], dtype=float) if self.n else np.zeros((0, 2))
        self.vel = np.zeros((self.n, 2), dtype=float)
        self.miss = np.zeros(self.n, dtype=int)
        self.miss_time_s = np.zeros(self.n, dtype=float)
        self.speed_ema = np.zeros(self.n, dtype=float)

        self.covers_dropped = False
        self.drop_frame_index: int | None = None
        self._pending_drop_h: float | None = None
        self._empty_boss_streak = 0

        self.cover_top_h = scene.median_cube_h * 2.1
        self.shoulder_h = scene.median_cube_h * 1.45
        self.boss_w = scene.median_cube_w * 1.15
        self.held_idx: int | None = None

        # Rotation-equivariant tall-obstacle representation: subsampled surface points (M, 3)
        self.obstacle_points: np.ndarray = np.zeros((0, 3), dtype=float)
        self._last_unmatched_bosses: np.ndarray = np.zeros((0, 3), dtype=float)
        self._last_time_s: float | None = None
        self._last_obs: Observation | None = None
        self._frames_ingested = 0

    def set_held(self, idx: int | None, obs: Observation | None = None) -> None:
        """Explicitly conserve identity when robot grasps or releases a cover."""
        if idx is None and self.held_idx is not None and obs is not None:
            self.pos[self.held_idx] = np.asarray(obs.tcp[:2], float).copy()
            self.vel[self.held_idx] = 0.0
            self.speed_ema[self.held_idx] = 0.0
            self.miss[self.held_idx] = 0
            self.miss_time_s[self.held_idx] = 0.0
        self.held_idx = idx
        if idx is not None and obs is not None:
            self.pos[idx] = np.asarray(obs.tcp[:2], float).copy()
            self.vel[idx] = 0.0
            self.speed_ema[idx] = 0.0
            self.miss[idx] = 0
            self.miss_time_s[idx] = 0.0

    def _workspace_center_and_radius(self) -> tuple[np.ndarray, float]:
        """Compute translation-invariant workspace center and generous physical radius from scene entities."""
        pts = []
        if self.n > 0:
            pts.append(self.pos)
        if self.scene.buttons:
            pts.append(np.array([b.base_xyz[:2] for b in self.scene.buttons], float))
        if not pts:
            return np.zeros(2, dtype=float), 0.75
        all_xy = np.vstack(pts)
        center = np.median(all_xy, axis=0)
        spread = float(np.max(np.linalg.norm(all_xy - center[None, :], axis=1))) if len(all_xy) > 1 else 0.25
        return center, max(0.65, spread + 0.45)

    def _gather_non_robot_points(self, obs: Observation) -> np.ndarray:
        """Backproject both cameras, remove robot/held-cover points, and reject distant flying-pixel outliers."""
        ws_center, ws_radius = self._workspace_center_and_radius()
        held_h = self.cover_top_h if self.held_idx is not None else None
        held_r = max(0.068, self.boss_w * 1.65)
        pts_l: list[np.ndarray] = []
        for cname in ("wrist", "front"):
            cam = obs.cameras.get(cname)
            if cam is None:
                continue
            p, _ = backproject(cam, stride=1)
            p = p[np.isfinite(p[:, 2])]
            if len(p) == 0:
                continue
            # Reject distant background walls / flying pixels well outside workspace
            d_ws = np.linalg.norm(p[:, :2] - ws_center[None, :], axis=1)
            p = p[(d_ws <= ws_radius) & (p[:, 2] >= self.sup_z - 0.02) & (p[:, 2] <= self.sup_z + 0.50)]
            if len(p) == 0:
                continue
            p = p[~robot_points_mask(p, obs, self.robot_base_xy, held_cover_h=held_h, held_cover_r=held_r)]
            if len(p):
                pts_l.append(p)
        return np.vstack(pts_l) if pts_l else np.zeros((0, 3), dtype=float)

    def _probe_cover_height(self, pts: np.ndarray) -> float | None:
        """Probe settled cover top height above initial cube sites (or foreground tabletop objects)."""
        if len(pts) == 0 or self.n == 0:
            return None
        hs: list[float] = []
        r_probe = max(0.024, self.scene.median_cube_w * 0.85)
        max_h = max(0.16, self.scene.median_cube_h * 4.5)
        for i in range(self.n):
            d = np.linalg.norm(pts[:, :2] - self.pos[i], axis=1)
            p = pts[(d < r_probe) & (pts[:, 2] > self.sup_z + 0.010) & (pts[:, 2] < self.sup_z + max_h)]
            if len(p) >= 8:
                hs.append(float(np.percentile(p[:, 2], 95) - self.sup_z))
        if len(hs) < max(1, self.n // 2):
            return None
        return float(np.median(hs))

    def _check_cover_drop(self, obs: Observation, pts: np.ndarray) -> bool:
        """Detect settled cover drop across consecutive frames so mid-air falling frames never latch."""
        med_h = self._probe_cover_height(pts)
        if med_h is None:
            return False

        min_delta = max(0.008, 0.25 * self.scene.median_cube_h)
        if med_h <= self.scene.median_cube_h + min_delta:
            self._pending_drop_h = None
            return False

        # Require height stability across 2 consecutive frames (settled on table, not falling mid-air!)
        if self._pending_drop_h is None or abs(med_h - self._pending_drop_h) > 0.006:
            self._pending_drop_h = med_h
            return False

        self.covers_dropped = True
        self.drop_frame_index = obs.ref.index
        self.cover_top_h = 0.5 * (self._pending_drop_h + med_h)
        self._calibrate_cover_profile(pts)
        # Enroll any empty distractor covers (covers dropped over empty table with no cube underneath)
        # so the closed population size equals the TRUE total number of covers on the table!
        self._enroll_empty_covers(pts)
        return True

    def _enroll_empty_covers(self, pts: np.ndarray) -> None:
        """Add any settled tabletop covers that dropped without an underlying cube as 'empty' distractors."""
        bosses = self._detect_bosses(pts)
        if len(bosses) == 0:
            return
        min_sep = self.boss_w * 1.25
        added_xy: list[np.ndarray] = []
        for b in bosses:
            bxy = b[:2]
            if self.n > 0 and float(np.min(np.linalg.norm(self.pos - bxy[None, :], axis=1))) < min_sep:
                continue
            if any(float(np.linalg.norm(bxy - p)) < min_sep for p in added_xy):
                continue
            if any(
                float(np.linalg.norm(bxy - btn.base_xyz[:2])) < max(0.045, 0.75 * btn.intrinsic_span[1])
                for btn in self.scene.buttons
            ):
                continue
            added_xy.append(bxy.copy())
        if not added_xy:
            return
        k_new = len(added_xy)
        start_i = self.n
        self.pos = np.vstack([self.pos, np.array(added_xy, dtype=float)]) if self.n > 0 else np.array(added_xy, dtype=float)
        self.vel = np.vstack([self.vel, np.zeros((k_new, 2), dtype=float)])
        self.miss = np.concatenate([self.miss, np.zeros(k_new, dtype=int)])
        self.miss_time_s = np.concatenate([self.miss_time_s, np.zeros(k_new, dtype=float)])
        self.speed_ema = np.concatenate([self.speed_ema, np.zeros(k_new, dtype=float)])
        for j in range(k_new):
            self.cube_ids.append(f"empty_{start_i + j}")
            self.colors.append("empty")
        self.n += k_new

    def _calibrate_cover_profile(self, pts: np.ndarray) -> None:
        """Measure actual top-boss width and lower shoulder height on settled cover-drop frame."""
        if len(pts) == 0:
            return
        boss_widths = []
        shoulder_hs = []
        r_body = max(0.052, self.scene.median_cube_w * 1.6)
        z_top_band = self.sup_z + self.cover_top_h - max(0.006, 0.10 * self.cover_top_h)
        for i in range(min(self.n, 6)):
            d = np.linalg.norm(pts[:, :2] - self.pos[i], axis=1)
            near = pts[(d < r_body) & (pts[:, 2] > self.sup_z + 0.008) & (pts[:, 2] < self.sup_z + self.cover_top_h + 0.010)]
            top = near[near[:, 2] >= z_top_band]
            if len(top) >= 20:
                xy = top[:, :2] - top[:, :2].mean(axis=0)
                best_s = None
                best_a = float("inf")
                for deg in np.linspace(0.0, 90.0, 37, endpoint=False):
                    rad = float(np.radians(deg))
                    c, s = float(np.cos(rad)), float(np.sin(rad))
                    u = xy[:, 0] * c + xy[:, 1] * s
                    v = -xy[:, 0] * s + xy[:, 1] * c
                    su = float(np.ptp(np.quantile(u, [0.03, 0.97])))
                    sv = float(np.ptp(np.quantile(v, [0.03, 0.97])))
                    if su * sv < best_a and min(su, sv) > 0.012:
                        best_a = su * sv
                        best_s = 0.5 * (su + sv)
                if best_s is not None:
                    boss_widths.append(best_s)
                    for frac in np.linspace(0.85, 0.45, 9):
                        zh = self.cover_top_h * frac
                        sl = near[(near[:, 2] >= self.sup_z + zh - 0.004) & (near[:, 2] <= self.sup_z + zh + 0.004)]
                        if len(sl) >= 15:
                            r_max = float(np.percentile(np.linalg.norm(sl[:, :2] - top[:, :2].mean(axis=0), axis=1), 90))
                            if r_max > best_s * 0.90:
                                shoulder_hs.append(zh + 0.003)
                                break
        if boss_widths:
            self.boss_w = float(np.clip(np.median(boss_widths), 0.022, 0.075))
        if shoulder_hs:
            self.shoulder_h = float(np.clip(np.median(shoulder_hs), 0.35 * self.cover_top_h, 0.82 * self.cover_top_h))
        else:
            self.shoulder_h = 0.70 * self.cover_top_h

    def recommended_contact_depth_m(self) -> float:
        """Safe grip depth into upper square boss, staying clearly above the wider lower shoulder."""
        boss_height = max(0.014, self.cover_top_h - self.shoulder_h)
        return float(np.clip(0.52 * boss_height, 0.0085, min(0.0135, boss_height - 0.005)))

    def _detect_bosses(self, pts: np.ndarray) -> np.ndarray:
        """Detect cover top bosses robustly using cKDTree obstacle filtering and outlier-clipped grids."""
        if len(pts) == 0:
            self.obstacle_points = np.zeros((0, 3), dtype=float)
            return np.zeros((0, 3), dtype=float)

        boss_slice = max(0.006, 0.13 * self.cover_top_h)
        z_lo = self.sup_z + self.cover_top_h - boss_slice
        z_hi = self.sup_z + self.cover_top_h + 0.008
        z_tall = self.sup_z + self.cover_top_h + 0.045

        tall_m = (pts[:, 2] > z_tall) & (pts[:, 2] < self.sup_z + 0.45)
        if int(np.sum(tall_m)) >= 60:
            tall_pts = pts[tall_m]
            # Keep compact subsampled 3D obstacle points (rotation-equivariant, supports diagonal & multiple baffles!)
            stride = max(1, len(tall_pts) // 400)
            self.obstacle_points = tall_pts[::stride].copy()
        else:
            tall_pts = None
            self.obstacle_points = np.zeros((0, 3), dtype=float)

        bm = (pts[:, 2] >= z_lo) & (pts[:, 2] <= z_hi)
        if not bm.any():
            return np.zeros((0, 3), dtype=float)
        bpts = pts[bm]

        # Exclude tall-obstacle (baffle) XY footprint via exact Euclidean cKDTree (zero grid-overflow risk!)
        if tall_pts is not None and len(tall_pts) >= 60:
            tree = cKDTree(self.obstacle_points[:, :2])
            dists, _ = tree.query(bpts[:, :2], k=1)
            bpts = bpts[dists > 0.022]

        if len(bpts) == 0:
            return np.zeros((0, 3), dtype=float)

        # Clip isolated flying-pixel outliers to [0.5%, 99.5%] padded bounding box before rasterization
        if len(bpts) >= 40:
            lo_q = np.percentile(bpts[:, :2], 0.5, axis=0) - 0.04
            hi_q = np.percentile(bpts[:, :2], 99.5, axis=0) + 0.04
            in_box = (
                (bpts[:, 0] >= lo_q[0]) & (bpts[:, 0] <= hi_q[0])
                & (bpts[:, 1] >= lo_q[1]) & (bpts[:, 1] <= hi_q[1])
            )
            bpts = bpts[in_box]
            if len(bpts) == 0:
                return np.zeros((0, 3), dtype=float)

        res = float(np.clip(0.095 * self.boss_w, 0.003, 0.006))
        xy_min = bpts[:, :2].min(axis=0) - 0.01
        xy_max = bpts[:, :2].max(axis=0) + 0.01
        span_xy = xy_max - xy_min
        # Adapt resolution upward gracefully if workspace is unusually wide (never zero out detections!)
        max_dim = 450
        if max(span_xy[0], span_xy[1]) / res > max_dim - 4:
            res = float(max(span_xy[0], span_xy[1]) / (max_dim - 4))
        shape = np.ceil(span_xy / res).astype(int) + 2
        ij = np.floor((bpts[:, :2] - xy_min) / res).astype(int)
        ij[:, 0] = np.clip(ij[:, 0], 0, shape[0] - 1)
        ij[:, 1] = np.clip(ij[:, 1], 0, shape[1] - 1)
        grid = np.zeros((shape[0], shape[1]), dtype=np.int32)
        np.add.at(grid, (ij[:, 0], ij[:, 1]), 1)
        lbl, n_comp = label(grid >= 1)
        max_span = max(0.072, self.boss_w * 1.95)
        pt_lbl = lbl[ij[:, 0], ij[:, 1]]
        centers = []
        weights = []
        for k in range(1, n_comp + 1):
            cells = np.argwhere(lbl == k)
            if len(cells) < 5:
                continue
            span = (cells.max(axis=0) - cells.min(axis=0) + 1) * res
            if span[0] > max_span or span[1] > max_span:
                continue
            cpts = bpts[pt_lbl == k]
            if len(cpts) < 12:
                continue
            centers.append(cpts.mean(axis=0))
            weights.append(float(len(cpts)))
        if not centers:
            return np.zeros((0, 3), dtype=float)
        arr = np.array(centers, dtype=float)
        w_arr = np.array(weights, dtype=float)
        # Merge oblique-view boss slivers closer than 0.55 * boss_w using point-count weighting
        # (strictly within one single boss, preventing small edge slivers from biasing the centroid).
        if len(arr) > 1:
            merge_r = 0.55 * self.boss_w
            order = np.argsort(-w_arr)
            used = np.zeros(len(arr), dtype=bool)
            merged = []
            for idx_i in order:
                if used[idx_i]:
                    continue
                d = np.linalg.norm(arr[:, :2] - arr[idx_i, :2], axis=1)
                m = (~used) & (d < merge_r)
                used[m] = True
                wm = w_arr[m]
                merged.append(np.average(arr[m], axis=0, weights=wm))
            arr = np.array(merged, dtype=float)
        return arr

    def _try_recalibrate_cover_height(self, pts: np.ndarray) -> None:
        """If zero bosses are detected for several frames, re-estimate cover_top_h from live tabletop heights."""
        if len(pts) < 50:
            return
        max_h = max(0.16, self.scene.median_cube_h * 4.5)
        low = pts[(pts[:, 2] > self.sup_z + self.scene.median_cube_h + 0.008) & (pts[:, 2] < self.sup_z + max_h)]
        if len(low) < 40:
            return
        new_h = float(np.percentile(low[:, 2], 95) - self.sup_z)
        if abs(new_h - self.cover_top_h) > 0.012:
            self.cover_top_h = new_h
            self._calibrate_cover_profile(pts)

    def _update_obstacle_points(self, pts: np.ndarray) -> None:
        """Update rotation-equivariant tall-obstacle point set even prior to cover drop."""
        if len(pts) == 0:
            self.obstacle_points = np.zeros((0, 3), dtype=float)
            return
        z_tall = self.sup_z + max(self.cover_top_h, self.scene.median_cube_h * 2.1) + 0.045
        tall_m = (pts[:, 2] > z_tall) & (pts[:, 2] < self.sup_z + 0.45)
        if int(np.sum(tall_m)) >= 60:
            tall_pts = pts[tall_m]
            stride = max(1, len(tall_pts) // 400)
            self.obstacle_points = tall_pts[::stride].copy()
        else:
            self.obstacle_points = np.zeros((0, 3), dtype=float)

    def ingest(self, obs: Observation) -> None:
        """Ingest one live RGB-D observation (registered via ctx.register_observer)."""
        self._frames_ingested += 1
        self._last_obs = obs
        dt = float(obs.control_dt) if obs.control_dt > 0 else 0.05
        if self._last_time_s is not None and obs.ref.time_s > self._last_time_s:
            dt = float(np.clip(obs.ref.time_s - self._last_time_s, 0.01, 0.25))
        self._last_time_s = float(obs.ref.time_s)

        if self.n == 0:
            return

        pts = self._gather_non_robot_points(obs)

        if not self.covers_dropped:
            self._update_obstacle_points(pts)
            if not self._check_cover_drop(obs, pts):
                return

        if self.held_idx is not None:
            self.pos[self.held_idx] = np.asarray(obs.tcp[:2], float).copy()
            self.vel[self.held_idx] = 0.0
            self.speed_ema[self.held_idx] = 0.0
            self.miss[self.held_idx] = 0
            self.miss_time_s[self.held_idx] = 0.0

        bosses = self._detect_bosses(pts)
        if len(bosses) == 0:
            self._empty_boss_streak += 1
            if self._empty_boss_streak >= 6:
                self._try_recalibrate_cover_height(pts)
                self._empty_boss_streak = 0
        else:
            self._empty_boss_streak = 0

        # Real-time (dt-parameterized) velocity prediction & damping (cadence-invariant!)
        damp = np.where(
            self.miss_time_s <= 0.06,
            float(np.exp(-dt / 0.48)),
            np.where(self.miss_time_s < 0.60, float(np.exp(-dt / 0.60)), float(np.exp(-dt / 0.12))),
        )[:, None]
        pred = self.pos + self.vel * dt * damp

        cover_z = self.sup_z + self.cover_top_h
        is_occ = np.array(
            [point_occluded(obs, np.array([pred[r, 0], pred[r, 1], cover_z])) for r in range(self.n)]
        )

        free_tracks = [r for r in range(self.n) if r != self.held_idx]
        matched_r: set[int] = set()
        matched_c: set[int] = set()

        # Scale- and cadence-equivariant gating in physical units (m and m/s)
        max_phys_speed = max(0.65, self.boss_w * 17.0)
        gate1 = self.boss_w * 0.95 + max(0.0, (dt - 0.05) * 0.35)
        gate2_base = self.boss_w * 1.00
        gate2_rate_m_s = self.boss_w * 1.80  # ~0.075 m/s expansion
        gate2_cap = self.boss_w * 2.00
        non_interp = self.boss_w * 1.25
        ema_alpha = float(1.0 - np.exp(-dt / 0.12))

        def _update_matched(r: int, c_i: int, vel_blend: float) -> None:
            new_p = bosses[c_i, :2]
            elapsed = max(dt, self.miss_time_s[r] + dt)
            iv = (new_p - self.pos[r]) / elapsed
            spd = float(np.linalg.norm(iv))
            if spd < max_phys_speed:
                self.vel[r] = (1.0 - vel_blend) * self.vel[r] + vel_blend * iv
                self.speed_ema[r] = (1.0 - ema_alpha) * self.speed_ema[r] + ema_alpha * spd
            else:
                self.vel[r] *= 0.25
            self.pos[r] = new_p
            self.miss[r] = 0
            self.miss_time_s[r] = 0.0
            matched_r.add(r)
            matched_c.add(c_i)

        if len(bosses) > 0:
            # Stage 1: tight assignment for actively observed tracks (miss_time_s <= 0.12s)
            active = [r for r in free_tracks if self.miss_time_s[r] <= 0.12]
            if active:
                dmat = np.linalg.norm(pred[active, None, :] - bosses[None, :, :2], axis=2)
                cg = np.where(dmat <= gate1, dmat, 10.0)
                ri, ci = linear_sum_assignment(cg)
                for r_l, c_i in zip(ri, ci):
                    if cg[r_l, c_i] < 10.0:
                        _update_matched(active[r_l], int(c_i), vel_blend=0.50)

            def _unoccupied_bosses() -> list[int]:
                occupied = [self.pos[r] for r in matched_r]
                if self.held_idx is not None and float(obs.tcp[2]) < cover_z + 0.045:
                    occupied.append(self.pos[self.held_idx])
                out_c = []
                for c_i in range(len(bosses)):
                    if c_i in matched_c:
                        continue
                    if occupied and min(float(np.linalg.norm(bosses[c_i, :2] - p)) for p in occupied) < non_interp:
                        continue
                    out_c.append(c_i)
                return out_c

            # Stage 2: freshness-tiered local occlusion re-acquisition enforcing physical non-interpenetration.
            # Match recently missed tracks (Stage 2a, miss_time_s <= 0.75s, low kinematic uncertainty)
            # before long-stale tracks (Stage 2b, miss_time_s > 0.75s, high uncertainty) so a multi-second
            # stale ghost can never hijack a cover freshly emerging from brief baffle/arm occlusion!
            fresh_horizon_s = 0.75

            def _run_stage2(cand_r: list[int]) -> None:
                rem_c = _unoccupied_bosses()
                if not cand_r or not rem_c:
                    return
                dmat2 = np.linalg.norm(pred[cand_r, None, :] - bosses[None, rem_c, :2], axis=2)
                gates2 = np.array(
                    [min(gate2_base + gate2_rate_m_s * self.miss_time_s[r], gate2_cap) for r in cand_r]
                )[:, None]
                # Mild scale-equivariant freshness preference within each tier
                age_pen = np.array(
                    [0.10 * self.boss_w * min(self.miss_time_s[r], 2.0) for r in cand_r]
                )[:, None]
                cg2 = np.where(dmat2 <= gates2, dmat2 + age_pen, 10.0)
                ri, ci = linear_sum_assignment(cg2)
                for r_l, c_l in zip(ri, ci):
                    if cg2[r_l, c_l] < 10.0:
                        _update_matched(cand_r[r_l], rem_c[int(c_l)], vel_blend=0.70)

            _run_stage2([r for r in free_tracks if r not in matched_r and self.miss_time_s[r] <= fresh_horizon_s])
            _run_stage2([r for r in free_tracks if r not in matched_r and self.miss_time_s[r] > fresh_horizon_s])

            # Stage 3: departure-verified closed-population conservation beyond gate2_cap!
            # NEVER teleport a track whose predicted pose is still occluded behind a baffle/arm.
            # Re-link only after miss_time_s >= 0.80s when pred[r] is NOT occluded AND departure is
            # physically proven by EITHER:
            #   (a) scale-equivariant empty free space at pred[r], OR
            #   (b) physical non-interpenetration: another ALREADY-MATCHED track (e.g. a swap partner)
            #       now occupies pred[r] within non_interp, proving track r cannot still reside there!
            rem_r3 = [r for r in free_tracks if r not in matched_r]
            rem_c3 = _unoccupied_bosses()
            if rem_r3 and rem_c3:
                free_margin = float(np.clip(0.45 * self.cover_top_h, 0.012, 0.035))
                matched_pts = [self.pos[m] for m in matched_r]
                if self.held_idx is not None and float(obs.tcp[2]) < cover_z + 0.045:
                    matched_pts.append(self.pos[self.held_idx])

                def _pred_vacated(r_idx: int) -> bool:
                    if is_occ[r_idx]:
                        return False
                    if point_free_space(
                        obs,
                        np.array([pred[r_idx, 0], pred[r_idx, 1], cover_z], float),
                        clearance_m=free_margin,
                    ):
                        return True
                    if matched_pts and min(float(np.linalg.norm(pred[r_idx] - mp)) for mp in matched_pts) < non_interp:
                        return True
                    return False

                elig_r = [
                    r for r in rem_r3
                    if self.miss_time_s[r] >= 0.80 and _pred_vacated(r)
                ]
                if elig_r:
                    dmat3 = np.linalg.norm(pred[elig_r, None, :] - bosses[None, rem_c3, :2], axis=2)
                    _, ws_rad = self._workspace_center_and_radius()
                    is_unique_pair = (len(rem_r3) == 1 and len(rem_c3) == 1)
                    max_r3 = max(0.36, 0.75 * ws_rad) if is_unique_pair else max(0.22, self.boss_w * 5.6)
                    gates3 = np.array(
                        [min(max_phys_speed * self.miss_time_s[r] + self.boss_w, max_r3) for r in elig_r]
                    )[:, None]
                    cg3 = np.where(dmat3 <= gates3, dmat3, 10.0)
                    ri, ci = linear_sum_assignment(cg3)
                    for r_l, c_l in zip(ri, ci):
                        if cg3[r_l, c_l] < 10.0:
                            _update_matched(elig_r[r_l], rem_c3[int(c_l)], vel_blend=0.50)

            rem_c_final = _unoccupied_bosses()
            self._last_unmatched_bosses = (
                bosses[rem_c_final].copy() if rem_c_final else np.zeros((0, 3), dtype=float)
            )
        else:
            self._last_unmatched_bosses = np.zeros((0, 3), dtype=float)

        decay_occ = float(np.exp(-dt / 0.60))
        decay_vis = float(np.exp(-dt / 0.10))
        spd_decay = float(np.exp(-dt / 0.45))
        for r in free_tracks:
            if r not in matched_r:
                self.miss[r] += 1
                self.miss_time_s[r] += dt
                if is_occ[r]:
                    self.pos[r] = pred[r]
                    self.vel[r] *= decay_occ
                else:
                    self.pos[r] = self.pos[r] + self.vel[r] * dt * 0.20
                    self.vel[r] *= decay_vis
                self.speed_ema[r] *= spd_decay

    def query(self, idx: int) -> TrackedCover:
        """Query physical tracking state of cover `idx` (strictly non-actionable before settled cover drop)."""
        cover_z = self.sup_z + self.cover_top_h
        xyz = np.array([float(self.pos[idx, 0]), float(self.pos[idx, 1]), cover_z], float)
        vel = self.vel[idx].copy()
        spd = max(float(np.linalg.norm(vel)), float(self.speed_ema[idx]))
        miss = int(self.miss[idx])
        miss_t = float(self.miss_time_s[idx])

        if not self.covers_dropped:
            return TrackedCover(
                index=idx,
                cube_id=self.cube_ids[idx],
                color=self.colors[idx],
                xyz=xyz,
                velocity_xy=np.zeros(2, dtype=float),
                speed_m_s=0.0,
                miss_count=miss,
                miss_time_s=miss_t,
                visibility="uncovered",
                actionable=False,
                is_stationary=False,
            )

        if idx == self.held_idx:
            vis = "held"
            actionable = False
        elif miss == 0:
            vis = "observed"
            actionable = True
        elif self._last_obs is not None and point_occluded(self._last_obs, xyz):
            vis = "occluded"
            actionable = False
        else:
            vis = "predicted"
            actionable = False
        is_stat = (miss == 0) and (spd < 0.018)
        return TrackedCover(
            index=idx,
            cube_id=self.cube_ids[idx],
            color=self.colors[idx],
            xyz=xyz,
            velocity_xy=vel,
            speed_m_s=spd,
            miss_count=miss,
            miss_time_s=miss_t,
            visibility=vis,
            actionable=actionable,
            is_stationary=is_stat,
        )

    def map_visible_candidate(self, target_idx: int, exclude_indices: set[int] | None = None) -> int | None:
        """Last-resort MAP recovery grounded on live RGB-D observations.

        Priority:
          1. If an unclaimed live boss detection is visible right now (highest posterior for a lost track),
             re-bind `target_idx` to the nearest unclaimed live boss so we never hijack an already-matched cover.
          2. Otherwise, pick the nearest currently observed track, strictly prioritizing colored tracks
             over enrolled `"empty"` distractors.
        """
        if not self.covers_dropped or self.n == 0:
            return None
        excl = exclude_indices or set()
        ref_xy = self.pos[target_idx]

        # Priority 1: nearest currently visible unclaimed live boss detection
        if len(self._last_unmatched_bosses) > 0 and target_idx not in excl and target_idx != self.held_idx:
            dists = np.linalg.norm(self._last_unmatched_bosses[:, :2] - ref_xy[None, :], axis=1)
            k = int(np.argmin(dists))
            self.pos[target_idx] = self._last_unmatched_bosses[k, :2].copy()
            self.vel[target_idx] = 0.0
            self.speed_ema[target_idx] = 0.0
            self.miss[target_idx] = 0
            self.miss_time_s[target_idx] = 0.0
            return target_idx

        # Priority 2: nearest currently observed track (colored tracks strictly before "empty" distractors)
        cands = []
        for i in range(self.n):
            if i == self.held_idx or i in excl:
                continue
            if self.miss[i] == 0:
                is_empty = 1 if self.colors[i] == "empty" else 0
                cands.append((is_empty, float(np.linalg.norm(self.pos[i] - ref_xy)), i))
        if not cands:
            return None
        cands.sort(key=lambda item: (item[0], item[1]))
        return cands[0][2]
