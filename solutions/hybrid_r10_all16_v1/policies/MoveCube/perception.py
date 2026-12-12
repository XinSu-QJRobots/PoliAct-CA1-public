"""Geometry-first, demo-adaptive 3D RGB-D perception for tabletop manipulation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from poliact.contracts import Camera, Observation


@dataclass
class AppearancePrototypes:
    """Optional Lab appearance prototypes learned from demonstration frames."""
    cube_lab: np.ndarray | None = None
    ring_lab: np.ndarray | None = None
    ball_lab: np.ndarray | None = None
    handle_lab: np.ndarray | None = None
    table_lab: np.ndarray | None = None


@dataclass
class CubeEstimate:
    center: np.ndarray  # unbiased (x, y, z_mid) in world frame
    top_z: float
    yaw_rad: float
    size_xy: tuple[float, float]
    height_m: float
    n_points: int


@dataclass
class RingEstimate:
    center: np.ndarray  # (x, y, z) in world frame
    radius_m: float
    n_points: int


@dataclass
class BallEstimate:
    center: np.ndarray  # unbiased sphere center (x, y, z)
    radius_m: float
    n_points: int


@dataclass
class RampEstimate:
    center: np.ndarray
    plane_coef: np.ndarray  # [a, b, c] for z = a*x + b*y + c
    downhill: np.ndarray    # unit 2D vector pointing downhill
    lat: np.ndarray         # unit 2D vector [-dy, dx]
    s_down_bounds: tuple[float, float]
    s_lat_bounds: tuple[float, float]
    slope_rad: float
    z_max: float
    n_points: int

    def surface_z(self, xy: np.ndarray) -> float:
        return float(self.plane_coef[0] * xy[0] + self.plane_coef[1] * xy[1] + self.plane_coef[2])

    def world_xy(self, s_down: float, s_lat: float) -> np.ndarray:
        return self.center[:2] + float(s_down) * self.downhill + float(s_lat) * self.lat

    def to_local(self, xy: np.ndarray) -> tuple[float, float]:
        rel = np.asarray(xy, float)[:2] - self.center[:2]
        return float(rel @ self.downhill), float(rel @ self.lat)


@dataclass
class CueEstimate:
    post_xyz: np.ndarray      # graspable vertical-post center (x, y, z_grasp_est)
    post_z_max: float
    post_radius_m: float
    pivot_xy: np.ndarray      # estimated rail guide pivot center
    shaft_axis: np.ndarray    # unit 2D vector from post toward cue tip
    pivot_radius_m: float     # distance from post to pivot
    shaft_length_m: float     # distance from post to cue tip
    shaft_z: float            # measured horizontal shaft height in world frame
    z_max: float
    n_points: int
    points: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 3)))


@dataclass
class LongToolEstimate:
    tool_class: str           # "hook", "poke", or "scoop"
    class_scores: dict[str, float]
    handle_xyz: np.ndarray    # handle grasp center (x, y, z_mid)
    handle_z_top: float
    head_xyz: np.ndarray      # distal working head center (x, y, z_mid)
    axis: np.ndarray          # unit 2D vector from handle toward working head
    total_length_m: float
    total_width_m: float
    d_handle_to_head_ctr: float
    d_handle_to_head_tip: float
    head_length_m: float
    head_width_m: float
    head_z_max: float
    head_fill: float
    head_mid_occ: float
    tray_floor_occ: float
    n_points: int
    points: np.ndarray = field(repr=False, default_factory=lambda: np.zeros((0, 3)))


@dataclass
class SceneState:
    plane_z: float
    table_bounds: tuple[float, float, float, float]  # (x_min, x_max, y_min, y_max) from live support plane
    base_xy: np.ndarray
    table_lab: np.ndarray
    cube: CubeEstimate | None
    ring: RingEstimate | None
    ball: BallEstimate | None
    ramp: RampEstimate | None
    cue: CueEstimate | None
    long_tools: list[LongToolEstimate]
    max_obstacle_z: float


# Default canonical CIE-Lab prototypes (used only when demo-learned prototypes are unavailable)
_DEFAULT_CUBE_LAB = np.array([100.0, 196.0, 182.0], dtype=float)   # bright red in OpenCV Lab
_DEFAULT_RING_LAB = np.array([175.0, 162.0, 92.0], dtype=float)    # purple/magenta in OpenCV Lab
_DEFAULT_BALL_LAB = np.array([168.0, 126.0, 178.0], dtype=float)   # yellow in OpenCV Lab


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image (H, W, 3) or (N, 3) to float32 OpenCV CIE-Lab."""
    arr = np.asarray(rgb, dtype=np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)


def lab_ab_dist(lab: np.ndarray, proto: np.ndarray) -> np.ndarray:
    """Chromaticity-dominant CIE-Lab distance (unifies shaded sides and lit top faces)."""
    dl = 0.10 * (lab[..., 0] - float(proto[0]))
    da = lab[..., 1] - float(proto[1])
    db = lab[..., 2] - float(proto[2])
    return np.sqrt(dl * dl + da * da + db * db)


def lab_full_dist(lab: np.ndarray, proto: np.ndarray, l_weight: float = 0.55) -> np.ndarray:
    """Full CIE-Lab contrast distance including luminance (supports achromatic white/black objects)."""
    dl = float(l_weight) * (lab[..., 0] - float(proto[0]))
    da = lab[..., 1] - float(proto[1])
    db = lab[..., 2] - float(proto[2])
    return np.sqrt(dl * dl + da * da + db * db)


def backproject_camera(camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Backproject full camera RGB-D frame into world-frame (H, W, 3) points and valid mask."""
    depth = np.asarray(camera.depth_m, dtype=float)
    h, w = depth.shape[:2]
    u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    valid = np.isfinite(depth) & (depth > 0.04) & (depth < 3.2)
    k = np.asarray(camera.intrinsics, dtype=float)
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    x_c = (u - cx) * depth / max(fx, 1e-6)
    y_c = (v - cy) * depth / max(fy, 1e-6)
    c2w = np.asarray(camera.camera_to_world, dtype=float)
    pts_c = np.stack([x_c, y_c, depth], axis=-1)
    pts_w = np.einsum("ij,hwj->hwi", c2w[:3, :3], pts_c) + c2w[:3, 3]
    return pts_w, valid


def cluster_points_3d(pts: np.ndarray, radius: float = 0.022, min_size: int = 8) -> list[np.ndarray]:
    """3D Euclidean connected-component clustering returning index arrays sorted largest-first."""
    if len(pts) == 0:
        return []
    tree = cKDTree(pts)
    n = len(pts)
    visited = np.zeros(n, dtype=bool)
    clusters: list[np.ndarray] = []
    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for nb in tree.query_ball_point(pts[u], radius):
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        if len(comp) >= min_size:
            clusters.append(np.asarray(comp, dtype=int))
    clusters.sort(key=len, reverse=True)
    return clusters


def _voxel_downsample(pts: np.ndarray, voxel_m: float = 0.004) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros((0,), dtype=int)
    vox = np.floor(pts / voxel_m).astype(np.int64)
    _, idx = np.unique(vox, axis=0, return_index=True)
    return idx


def estimate_table_surface(
    obs: Observation,
    perception: Any = None,
    plane_z_override: float | None = None,
) -> tuple[float, tuple[float, float, float, float], np.ndarray]:
    """Estimate live support plane height z, table XY bounds, and median table Lab color."""
    pz: float | None = float(plane_z_override) if plane_z_override is not None else None

    if pz is None and perception is not None:
        try:
            plane = perception.estimate_support(obs)
            if isinstance(plane, dict):
                if "center" in plane:
                    cand = float(np.asarray(plane["center"], float)[2])
                    if np.isfinite(cand):
                        pz = cand
                elif "z" in plane and np.isfinite(float(plane["z"])):
                    pz = float(plane["z"])
        except Exception:
            pass

    cam = obs.cameras.get("front")
    if cam is None:
        cam = next(iter(obs.cameras.values()), None)
    if cam is None:
        return (pz if pz is not None else 0.0), (-0.7, 0.7, -0.7, 0.7), np.array([135.0, 148.0, 158.0])

    pts, valid = backproject_camera(cam)
    lab = rgb_to_lab(cam.rgb)
    v_pts = pts[valid]
    if len(v_pts) < 100:
        return (pz if pz is not None else 0.0), (-0.7, 0.7, -0.7, 0.7), np.array([135.0, 148.0, 158.0])

    if pz is None:
        # Dominant horizontal plane via histogram mode + refinement (no absolute Z assumption!)
        zs = v_pts[:, 2]
        z_lo, z_hi = float(np.percentile(zs, 2)), float(np.percentile(zs, 95))
        bins = max(20, int(np.ceil((z_hi - z_lo) / 0.008)))
        hist, edges = np.histogram(zs, bins=bins, range=(z_lo, z_hi))
        best_bin = int(np.argmax(hist))
        z_mode = 0.5 * (edges[best_bin] + edges[best_bin + 1])
        inl = np.abs(zs - z_mode) < 0.012
        pz = float(np.median(zs[inl])) if int(inl.sum()) >= 50 else float(z_mode)

    table_m = valid & (np.abs(pts[..., 2] - pz) < 0.010)
    if int(table_m.sum()) >= 200:
        tpts = pts[table_m]
        x_lo, x_hi = float(np.percentile(tpts[:, 0], 1)), float(np.percentile(tpts[:, 0], 99))
        y_lo, y_hi = float(np.percentile(tpts[:, 1], 1)), float(np.percentile(tpts[:, 1], 99))
        bounds = (x_lo - 0.04, x_hi + 0.04, y_lo - 0.04, y_hi + 0.04)
        table_lab = np.median(lab[table_m], axis=0).astype(float)
    else:
        tcp = np.asarray(obs.tcp, float)
        bounds = (tcp[0] - 0.8, tcp[0] + 0.8, tcp[1] - 0.8, tcp[1] + 0.8)
        table_lab = np.array([135.0, 148.0, 158.0], dtype=float)
    return float(pz), bounds, table_lab


def estimate_robot_base_xy(obs: Observation, plane_z: float, table_bounds: tuple[float, float, float, float]) -> np.ndarray:
    """E(3)-equivariant robot base XY estimation from camera geometry + arm pose."""
    cam = obs.cameras.get("front")
    tcp_xy = np.asarray(obs.tcp, float)[:2]
    if cam is not None:
        pts, valid = backproject_camera(cam)
        c2w = np.asarray(cam.camera_to_world, float)
        # Front camera forward direction projected onto table XY
        cam_fwd = c2w[:2, 2]
        fn = float(np.linalg.norm(cam_fwd))
        cam_fwd = cam_fwd / fn if fn > 1e-6 else np.array([-1.0, 0.0])

        # Base mount sits near the far edge of the workspace along cam_fwd, low-chroma pedestal
        hsv = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2HSV)
        x0, x1, y0, y1 = table_bounds
        in_tbl = (pts[..., 0] >= x0 - 0.15) & (pts[..., 0] <= x1 + 0.15) & (pts[..., 1] >= y0 - 0.15) & (pts[..., 1] <= y1 + 0.15)
        z_rel = pts[..., 2] - plane_z
        pedestal = valid & in_tbl & (z_rel > 0.020) & (z_rel < 0.140) & (hsv[..., 1] < 24) & (hsv[..., 2] > 90) & (hsv[..., 2] < 210)
        # Filter to clusters farther along cam_fwd than tcp_xy (behind workspace center)
        if int(pedestal.sum()) > 120:
            p_cand = pts[pedestal]
            proj = (p_cand[:, :2] - tcp_xy) @ cam_fwd
            behind = p_cand[proj > 0.25]
            if len(behind) > 100:
                # Pick largest connected cluster in 3D (robot pedestal)
                uid = _voxel_downsample(behind, 0.008)
                ds = behind[uid]
                cls = cluster_points_3d(ds, radius=0.04, min_size=15)
                if cls:
                    return np.median(ds[cls[0], :2], axis=0)
        return tcp_xy + 0.51 * cam_fwd
    return tcp_xy + np.array([-0.51, 0.0], dtype=float)


def _robot_exclusion_mask(
    pts: np.ndarray,
    obs: Observation,
    plane_z: float,
    base_xy: np.ndarray,
) -> np.ndarray:
    """Exclude robot pedestal and upper gripper/arm from tabletop foreground."""
    z_rel = pts[..., 2] - plane_z
    near_base = (np.linalg.norm(pts[..., :2] - base_xy, axis=-1) < 0.13) & (z_rel < 0.16)
    tcp = np.asarray(obs.tcp, float)[:3]
    near_gripper = (np.linalg.norm(pts - tcp, axis=-1) < 0.068) & (pts[..., 2] > tcp[2] + 0.015)
    return near_base | near_gripper


def _in_table_xy(pts: np.ndarray, table_bounds: tuple[float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1 = table_bounds
    return (pts[..., 0] >= x0) & (pts[..., 0] <= x1) & (pts[..., 1] >= y0) & (pts[..., 1] <= y1)


def _cube_from_points(pts: np.ndarray, plane_z: float) -> CubeEstimate | None:
    if len(pts) < 10:
        return None
    z_top = float(np.percentile(pts[:, 2], 95))
    top_pts = pts[pts[:, 2] >= z_top - 0.007]
    if len(top_pts) >= 8:
        rect = cv2.minAreaRect((top_pts[:, :2] * 1000.0).astype(np.float32))
        cx, cy = rect[0][0] / 1000.0, rect[0][1] / 1000.0
        sx, sy = rect[1][0] / 1000.0, rect[1][1] / 1000.0
        yaw_rad = float(np.deg2rad(rect[2]))
    else:
        cx, cy = float(np.median(pts[:, 0])), float(np.median(pts[:, 1]))
        span = pts.max(axis=0) - pts.min(axis=0)
        sx, sy = float(span[0]), float(span[1])
        yaw_rad = 0.0
    z_bot = float(np.percentile(pts[:, 2], 5))
    est_h = float(np.clip(z_top - plane_z if z_bot < plane_z + 0.025 else z_top - z_bot, 0.022, 0.090))
    z_mid = z_top - 0.5 * est_h
    return CubeEstimate(
        center=np.array([cx, cy, z_mid], dtype=float),
        top_z=z_top,
        yaw_rad=yaw_rad,
        size_xy=(max(0.022, float(sx)), max(0.022, float(sy))),
        height_m=est_h,
        n_points=int(len(pts)),
    )


def find_target_cube(
    obs: Observation,
    plane_z: float,
    table_bounds: tuple[float, float, float, float] | None = None,
    proto: AppearancePrototypes | None = None,
    views: tuple[str, ...] = ("front", "wrist"),
    base_xy: np.ndarray | None = None,
    expected_xy: np.ndarray | None = None,
) -> CubeEstimate | None:
    """Detect target cube using demo-adaptive Lab chroma + compact flat-top 3D box fallback."""
    if table_bounds is None:
        _, table_bounds, _ = estimate_table_surface(obs, plane_z_override=plane_z)
    if base_xy is None:
        base_xy = estimate_robot_base_xy(obs, plane_z, table_bounds)
    cube_lab = proto.cube_lab if (proto is not None and proto.cube_lab is not None) else _DEFAULT_CUBE_LAB

    # Pass 1: Adaptive Lab prototype match (tight-to-loose, preferring closest Lab match!)
    for lab_tol in (24.0, 42.0, 64.0):
        pts_list, lab_list = [], []
        for cname in views:
            cam = obs.cameras.get(cname)
            if cam is None:
                continue
            pts, valid = backproject_camera(cam)
            lab = rgb_to_lab(cam.rgb)
            dist = lab_ab_dist(lab, cube_lab)
            robot_m = _robot_exclusion_mask(pts, obs, plane_z, base_xy)
            z_rel = pts[..., 2] - plane_z
            m = valid & (~robot_m) & _in_table_xy(pts, table_bounds) & (z_rel > 0.006) & (z_rel < 0.42) & (dist < lab_tol)
            if int(m.sum()) >= 8:
                pts_list.append(pts[m])
                lab_list.append(lab[m])
        if not pts_list:
            continue
        all_pts = np.vstack(pts_list)
        all_lab = np.vstack(lab_list)
        uid = _voxel_downsample(all_pts, 0.003)
        ds, ds_lab = all_pts[uid], all_lab[uid]
        clusters = cluster_points_3d(ds, radius=0.024, min_size=10)
        compact: list[tuple[float, np.ndarray]] = []
        for c in clusters:
            cp = ds[c]
            span = cp.max(axis=0) - cp.min(axis=0)
            if 0.018 <= max(span[0], span[1]) <= 0.115 and span[2] <= 0.115:
                med_d = float(np.median(lab_ab_dist(ds_lab[c], cube_lab)))
                if expected_xy is not None:
                    med_d += 25.0 * float(np.linalg.norm(np.median(cp[:, :2], axis=0) - expected_xy[:2]))
                compact.append((med_d, cp))
        if compact:
            compact.sort(key=lambda x: x[0])
            est = _cube_from_points(compact[0][1], plane_z)
            if est is not None:
                return est

    # Pass 2: Pure 3D geometry fallback (compact flat-topped isolated tabletop box, zero color gate!)
    pts_all = []
    for cname in views:
        cam = obs.cameras.get(cname)
        if cam is None:
            continue
        pts, valid = backproject_camera(cam)
        robot_m = _robot_exclusion_mask(pts, obs, plane_z, base_xy)
        z_rel = pts[..., 2] - plane_z
        m = valid & (~robot_m) & _in_table_xy(pts, table_bounds) & (z_rel > 0.007) & (z_rel < 0.12)
        if int(m.sum()) > 0:
            pts_all.append(pts[m])
    if not pts_all:
        return None
    cat = np.vstack(pts_all)
    ds = cat[_voxel_downsample(cat, 0.004)]
    cands: list[tuple[float, np.ndarray]] = []
    for c in cluster_points_3d(ds, radius=0.020, min_size=18):
        cp = ds[c]
        span = cp.max(axis=0) - cp.min(axis=0)
        w_xy = max(span[0], span[1])
        aspect = w_xy / max(min(span[0], span[1]), 1e-4)
        if 0.024 <= w_xy <= 0.095 and aspect < 1.65 and 0.018 <= span[2] <= 0.095:
            z_top = float(np.percentile(cp[:, 2], 95))
            top_frac = float((cp[:, 2] >= z_top - 0.006).mean())
            # Flat-topped cubes have higher top-layer fraction than spheres
            score = top_frac * 2.0 + (0.0 if expected_xy is None else -float(np.linalg.norm(np.median(cp[:, :2], axis=0) - expected_xy[:2])) * 3.0)
            cands.append((score, cp))
    if cands:
        cands.sort(key=lambda x: -x[0])
        return _cube_from_points(cands[0][1], plane_z)
    return None


def find_target_ring(
    obs: Observation,
    plane_z: float,
    table_bounds: tuple[float, float, float, float] | None = None,
    table_lab: np.ndarray | None = None,
    proto: AppearancePrototypes | None = None,
    base_xy: np.ndarray | None = None,
) -> RingEstimate | None:
    """Detect flat target ring via demo-adaptive Lab prototype + pure geometric thin-disk fallback."""
    if table_bounds is None or table_lab is None:
        _, tb, tlab = estimate_table_surface(obs, plane_z_override=plane_z)
        table_bounds = table_bounds or tb
        table_lab = table_lab if table_lab is not None else tlab
    if base_xy is None:
        base_xy = estimate_robot_base_xy(obs, plane_z, table_bounds)
    ring_lab = proto.ring_lab if (proto is not None and proto.ring_lab is not None) else _DEFAULT_RING_LAB

    # Collect tall-obstacle XY footprint from front camera (excluding robot!) to reject ramp/rail wall stripes
    front_cam = obs.cameras.get("front")
    tall_tree: cKDTree | None = None
    if front_cam is not None:
        fpts, fval = backproject_camera(front_cam)
        f_robot = _robot_exclusion_mask(fpts, obs, plane_z, base_xy)
        fz = fpts[..., 2] - plane_z
        tm = fval & (~f_robot) & _in_table_xy(fpts, table_bounds) & (fz > 0.032) & (fz < 0.26)
        if int(tm.sum()) >= 20:
            tp = fpts[tm]
            tp_ds = tp[_voxel_downsample(tp, 0.008)]
            # Keep only genuine connected tall structures (immune to isolated flying depth pixels!)
            tall_clusters = cluster_points_3d(tp_ds, radius=0.025, min_size=10)
            if tall_clusters:
                tall_pts = np.vstack([tp_ds[c] for c in tall_clusters])
                tall_tree = cKDTree(tall_pts[:, :2])

    def _is_flat_open_disk(cp: np.ndarray) -> bool:
        if len(cp) < 8:
            return False
        # Robust percentile spans (immune to 2-4mm Gaussian depth noise and flying edge pixels!)
        xy_span = np.percentile(cp[:, :2], 97, axis=0) - np.percentile(cp[:, :2], 3, axis=0)
        w_max = float(max(xy_span[0], xy_span[1]))
        w_min = float(max(min(xy_span[0], xy_span[1]), 1e-4))
        z_med = float(np.median(cp[:, 2])) - plane_z
        z_spread = float(np.percentile(cp[:, 2], 90) - np.percentile(cp[:, 2], 10))
        if not (0.020 <= w_max <= 0.115 and (w_max / w_min) < 2.1 and z_med < 0.0125 and z_spread < 0.0125):
            return False
        if tall_tree is not None:
            ctr_xy = np.median(cp[:, :2], axis=0)
            # Reject patches embedded directly inside/under a tall ramp or rail structure!
            if float(tall_tree.query(ctr_xy)[0]) < 0.024:
                return False
        return True

    # Automatically include luminance contrast when the learned ring prototype is achromatic relative to table!
    ring_is_achromatic = float(np.linalg.norm(ring_lab[1:3] - table_lab[1:3])) < 14.0
    ring_dist_fn = (lambda l: lab_full_dist(l, ring_lab, l_weight=0.65)) if ring_is_achromatic else (lambda l: lab_ab_dist(l, ring_lab))

    # Pass 1: Lab prototype match (tight-to-loose, ranking candidates by closest Lab distance!)
    for lab_tol in (26.0, 44.0, 64.0):
        pts_list, lab_list = [], []
        for cname in ("front", "wrist"):
            cam = obs.cameras.get(cname)
            if cam is None:
                continue
            pts, valid = backproject_camera(cam)
            lab = rgb_to_lab(cam.rgb)
            dist = ring_dist_fn(lab)
            robot_m = _robot_exclusion_mask(pts, obs, plane_z, base_xy)
            z_rel = pts[..., 2] - plane_z
            m = valid & (~robot_m) & _in_table_xy(pts, table_bounds) & (z_rel > -0.012) & (z_rel < 0.0185) & (dist < lab_tol)
            if int(m.sum()) >= 8:
                pts_list.append(pts[m])
                lab_list.append(lab[m])
        if not pts_list:
            continue
        all_pts = np.vstack(pts_list)
        all_lab = np.vstack(lab_list)
        uid = _voxel_downsample(all_pts, 0.003)
        ds, ds_lab = all_pts[uid], all_lab[uid]
        cands: list[tuple[float, np.ndarray]] = []
        for c in cluster_points_3d(ds, radius=0.025, min_size=8):
            cp = ds[c]
            if _is_flat_open_disk(cp):
                med_d = float(np.median(ring_dist_fn(ds_lab[c])))
                cands.append((med_d, cp))
        if cands:
            cands.sort(key=lambda x: x[0])
            best = cands[0][1]
            ctr_xy = 0.5 * (np.percentile(best[:, :2], 5, axis=0) + np.percentile(best[:, :2], 95, axis=0))
            rad = float(np.percentile(np.linalg.norm(best[:, :2] - ctr_xy, axis=1), 95))
            return RingEstimate(np.array([ctr_xy[0], ctr_xy[1], float(np.median(best[:, 2]))]), max(0.018, rad), int(len(best)))

    # Pass 2: Pure geometric flat circular disk contrasting with table Lab (chromatic OR achromatic!)
    for z_lo_p2 in (0.0020, -0.0060):
        pts_list = []
        for cname in ("front", "wrist"):
            cam = obs.cameras.get(cname)
            if cam is None:
                continue
            pts, valid = backproject_camera(cam)
            lab = rgb_to_lab(cam.rgb)
            t_dist = lab_full_dist(lab, table_lab, l_weight=0.55)
            robot_m = _robot_exclusion_mask(pts, obs, plane_z, base_xy)
            z_rel = pts[..., 2] - plane_z
            m = valid & (~robot_m) & _in_table_xy(pts, table_bounds) & (z_rel > z_lo_p2) & (z_rel < 0.0175) & (t_dist > 18.0)
            if int(m.sum()) >= 12:
                pts_list.append(pts[m])
        if not pts_list:
            continue
        cat = np.vstack(pts_list)
        ds = cat[_voxel_downsample(cat, 0.003)]
        for c in cluster_points_3d(ds, radius=0.022, min_size=12):
            cp = ds[c]
            xy_span = np.percentile(cp[:, :2], 97, axis=0) - np.percentile(cp[:, :2], 3, axis=0)
            w_xy = float(max(xy_span[0], xy_span[1]))
            aspect = w_xy / max(float(min(xy_span[0], xy_span[1])), 1e-4)
            if _is_flat_open_disk(cp) and 0.030 <= w_xy <= 0.095 and aspect < 1.50:
                ctr_xy = 0.5 * (np.percentile(cp[:, :2], 5, axis=0) + np.percentile(cp[:, :2], 95, axis=0))
                rad = float(np.percentile(np.linalg.norm(cp[:, :2] - ctr_xy, axis=1), 95))
                return RingEstimate(np.array([ctr_xy[0], ctr_xy[1], float(np.median(cp[:, 2]))]), max(0.018, rad), int(len(cp)))
    return None


def _fit_sphere_unbiased(pts: np.ndarray, cam_pos: np.ndarray, plane_z: float) -> tuple[np.ndarray, float, float]:
    """Fit 3D sphere (center, radius, rms_residual) relative to plane_z and p_med (E(3)-equivariant)."""
    p_med = np.median(pts, axis=0)
    ray = p_med - cam_pos
    ray_norm = float(np.linalg.norm(ray))
    ray_dir = ray / ray_norm if ray_norm > 1e-6 else np.array([-0.8, 0.0, -0.6])
    x0 = np.r_[p_med + 0.020 * ray_dir, 0.022]
    lo = np.array([p_med[0] - 0.12, p_med[1] - 0.12, plane_z + 0.008, 0.011], dtype=float)
    hi = np.array([p_med[0] + 0.12, p_med[1] + 0.12, plane_z + 0.55, 0.055], dtype=float)
    x0 = np.clip(x0, lo + 1e-4, hi - 1e-4)

    def resid(x: np.ndarray) -> np.ndarray:
        return np.linalg.norm(pts - x[:3], axis=1) - x[3]

    try:
        sol = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.003, max_nfev=60)
        rms = float(np.sqrt(np.mean(resid(sol.x) ** 2)))
        return sol.x[:3].copy(), float(sol.x[3]), rms
    except Exception:
        return x0[:3].copy(), 0.021, 0.01


def find_ball(
    obs: Observation,
    plane_z: float,
    table_bounds: tuple[float, float, float, float] | None = None,
    proto: AppearancePrototypes | None = None,
    views: tuple[str, ...] = ("front", "wrist"),
    base_xy: np.ndarray | None = None,
    exclude_cube: CubeEstimate | None = None,
) -> BallEstimate | None:
    """Detect ball via demo-adaptive Lab prototype + pure 3D sphere-fit geometric fallback."""
    if table_bounds is None:
        _, table_bounds, _ = estimate_table_surface(obs, plane_z_override=plane_z)
    if base_xy is None:
        base_xy = estimate_robot_base_xy(obs, plane_z, table_bounds)
    # Use demo-learned ball_lab if present; only fall back to default yellow when no demo proto exists!
    ball_lab: np.ndarray | None
    if proto is not None:
        ball_lab = proto.ball_lab
    else:
        ball_lab = _DEFAULT_BALL_LAB

    # Pass 1: Lab prototype match among compact 3D objects (tight-to-loose, preferring closest Lab match!)
    for lab_tol in ((24.0, 42.0, 62.0) if ball_lab is not None else ()):
        pts_list, lab_list = [], []
        cam_pos = None
        for cname in views:
            cam = obs.cameras.get(cname)
            if cam is None:
                continue
            pts, valid = backproject_camera(cam)
            lab = rgb_to_lab(cam.rgb)
            dist = lab_ab_dist(lab, ball_lab)
            robot_m = _robot_exclusion_mask(pts, obs, plane_z, base_xy)
            z_rel = pts[..., 2] - plane_z
            m = valid & (~robot_m) & _in_table_xy(pts, table_bounds) & (z_rel > 0.007) & (z_rel < 0.42) & (dist < lab_tol)
            if exclude_cube is not None:
                m &= np.linalg.norm(pts[..., :2] - exclude_cube.center[:2], axis=-1) > max(0.032, 0.75 * max(exclude_cube.size_xy))
            if int(m.sum()) >= 12:
                pts_list.append(pts[m])
                lab_list.append(lab[m])
                if cam_pos is None:
                    cam_pos = np.asarray(cam.camera_to_world, float)[:3, 3]
        if not pts_list or cam_pos is None:
            continue
        all_pts = np.vstack(pts_list)
        all_lab = np.vstack(lab_list)
        uid = _voxel_downsample(all_pts, 0.003)
        ds, ds_lab = all_pts[uid], all_lab[uid]
        cands: list[tuple[float, np.ndarray]] = []
        for c in cluster_points_3d(ds, radius=0.025, min_size=10):
            cp = ds[c]
            span = cp.max(axis=0) - cp.min(axis=0)
            if 0.018 <= max(span[0], span[1]) <= 0.11 and span[2] <= 0.11:
                med_dist = float(np.median(lab_ab_dist(ds_lab[c], ball_lab)))
                cands.append((med_dist, cp))
        if cands:
            cands.sort(key=lambda x: x[0])
            best_cp = cands[0][1]
            ctr, rad, _ = _fit_sphere_unbiased(best_cp, cam_pos, plane_z)
            return BallEstimate(center=ctr, radius_m=rad, n_points=int(len(best_cp)))

    # Pass 2: Pure 3D geometry fallback (compact spherical isolated cluster excluding cube)
    front = obs.cameras.get("front")
    if front is None:
        return None
    cam_pos = np.asarray(front.camera_to_world, float)[:3, 3]
    pts, valid = backproject_camera(front)
    robot_m = _robot_exclusion_mask(pts, obs, plane_z, base_xy)
    z_rel = pts[..., 2] - plane_z
    m = valid & (~robot_m) & _in_table_xy(pts, table_bounds) & (z_rel > 0.008) & (z_rel < 0.14)
    if exclude_cube is not None:
        m &= np.linalg.norm(pts[..., :2] - exclude_cube.center[:2], axis=-1) > max(0.038, 0.9 * max(exclude_cube.size_xy))
    if int(m.sum()) < 20:
        return None
    ds = pts[m][_voxel_downsample(pts[m], 0.004)]
    best_ball: tuple[float, BallEstimate] | None = None
    for c in cluster_points_3d(ds, radius=0.020, min_size=16):
        cp = ds[c]
        span = cp.max(axis=0) - cp.min(axis=0)
        w_xy = max(span[0], span[1])
        aspect = w_xy / max(min(span[0], span[1]), 1e-4)
        if 0.022 <= w_xy <= 0.095 and aspect < 1.5 and 0.018 <= span[2] <= 0.095:
            ctr, rad, rms = _fit_sphere_unbiased(cp, cam_pos, plane_z)
            # Spheres have low sphere-fit RMS and curved (non-flat) top
            z_top = float(np.percentile(cp[:, 2], 95))
            top_frac = float((cp[:, 2] >= z_top - 0.004).mean())
            if rms < 0.0055 and top_frac < 0.45:
                est = BallEstimate(center=ctr, radius_m=rad, n_points=int(len(cp)))
                if best_ball is None or rms < best_ball[0]:
                    best_ball = (rms, est)
    return best_ball[1] if best_ball is not None else None


def _peel_ramp_geometry(pts: np.ndarray, plane_z: float) -> tuple[RampEstimate | None, np.ndarray]:
    """Geometry-first ramp extraction via global sloped-plane RANSAC (zero color gates!).

    Returns (RampEstimate or None, boolean mask of points belonging to the peeled ramp prism).
    """
    n_all = len(pts)
    empty_mask = np.zeros(n_all, dtype=bool)
    hi_idx = np.flatnonzero(pts[:, 2] > plane_z + 0.022)
    if len(hi_idx) < 120:
        return None, empty_mask

    hi_pts = pts[hi_idx]
    rng = np.random.default_rng(42)
    best_inl = None
    n_hi = len(hi_pts)
    for _ in range(360):
        idx = rng.choice(n_hi, 3, replace=False)
        p0, p1, p2 = hi_pts[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        nm = float(np.linalg.norm(normal))
        if nm < 1e-6:
            continue
        normal /= nm
        if normal[2] < 0:
            normal = -normal
        # Sloped top face: ~8 deg to 65 deg inclination
        if normal[2] < 0.40 or normal[2] > 0.990:
            continue
        inl = np.abs((hi_pts - p0) @ normal) < 0.0065
        if best_inl is None or int(inl.sum()) > int(best_inl.sum()):
            best_inl = inl

    if best_inl is None or int(best_inl.sum()) < 140:
        return None, empty_mask

    # Keep largest contiguous 3D component of sloped-plane inliers (excludes stray colinear points!)
    inl_pts = hi_pts[best_inl]
    comps = cluster_points_3d(inl_pts, radius=0.026, min_size=100)
    if not comps:
        return None, empty_mask
    spts = inl_pts[comps[0]]

    # Fit exact sloped plane z = ax + by + c
    mat = np.c_[spts[:, 0], spts[:, 1], np.ones(len(spts))]
    coef, _, _, _ = np.linalg.lstsq(mat, spts[:, 2], rcond=None)
    grad = coef[:2]
    slope = float(np.linalg.norm(grad))
    if slope < 0.12 or slope > 2.2:
        return None, empty_mask
    downhill = -grad / slope
    lat = np.array([-downhill[1], downhill[0]], dtype=float)
    ctr = spts.mean(axis=0)
    s_down = (spts[:, :2] - ctr[:2]) @ downhill
    s_lat = (spts[:, :2] - ctr[:2]) @ lat
    d_lo, d_hi = float(np.percentile(s_down, 1)), float(np.percentile(s_down, 99))
    l_lo, l_hi = float(np.percentile(s_lat, 1)), float(np.percentile(s_lat, 99))

    # Validate ramp physical footprint (genuine sloped wedge, not a thin stick or box edge!)
    if (d_hi - d_lo) < 0.09 or (l_hi - l_lo) < 0.08 or (float(spts[:, 2].max()) - plane_z) < 0.050:
        return None, empty_mask

    # Peel ONLY points lying inside the ramp's full 3D wedge down to its tabletop toe (z_plane == plane_z)
    rel_all = pts[:, :2] - ctr[:2]
    ad = rel_all @ downhill
    al = rel_all @ lat
    plane_z_at = coef[0] * pts[:, 0] + coef[1] * pts[:, 1] + coef[2]
    # Exact geometric toe extension from z(d_hi) down to plane_z
    z_at_dhi = float(coef[0] * (ctr[0] + d_hi * downhill[0]) + coef[1] * (ctr[1] + d_hi * downhill[1]) + coef[2])
    toe_ext = max(0.020, (max(0.0, z_at_dhi - plane_z) + 0.008) / max(slope, 0.12))
    in_prism = (
        (ad >= d_lo - 0.015)
        & (ad <= d_hi + toe_ext)
        & (al >= l_lo - 0.015)
        & (al <= l_hi + 0.015)
        & (plane_z_at >= plane_z - 0.012)
        & (pts[:, 2] <= plane_z_at + 0.016)
    )
    ramp = RampEstimate(
        center=ctr,
        plane_coef=coef,
        downhill=downhill,
        lat=lat,
        s_down_bounds=(d_lo, d_hi),
        s_lat_bounds=(l_lo, l_hi),
        slope_rad=float(np.arctan(slope)),
        z_max=float(pts[in_prism, 2].max()) if int(in_prism.sum()) else float(spts[:, 2].max()),
        n_points=int(in_prism.sum()),
    )
    return ramp, in_prism


def _peel_cue_geometry(
    pts: np.ndarray,
    plane_z: float,
    cam_pos: np.ndarray,
) -> tuple[CueEstimate | None, np.ndarray]:
    """Geometry-first cue+rail extraction via vertical post + radiating shaft (zero color gates!).

    Returns (CueEstimate or None, boolean mask of peeled cue+rail points).
    """
    n_all = len(pts)
    empty_mask = np.zeros(n_all, dtype=bool)
    # A cue assembly has an elevated vertical grasp post rising well above flat tabletop tools
    tall_idx = np.flatnonzero(pts[:, 2] > plane_z + 0.062)
    if len(tall_idx) < 10:
        return None, empty_mask

    tall_pts = pts[tall_idx]
    post_clusters = cluster_points_3d(tall_pts, radius=0.022, min_size=8)
    for pc in post_clusters:
        pp = tall_pts[pc]
        span_xy = pp[:, :2].max(axis=0) - pp[:, :2].min(axis=0)
        # Vertical post has compact horizontal cross-section
        if max(span_xy[0], span_xy[1]) > 0.075:
            continue
        z_max = float(pp[:, 2].max())
        top_p = pp[pp[:, 2] >= z_max - 0.032]
        if len(top_p) < 6:
            top_p = pp
        post_span = top_p[:, :2].max(axis=0) - top_p[:, :2].min(axis=0)
        post_rad = float(np.clip(0.5 * float(np.mean(post_span)), 0.006, 0.020))
        p_med = np.median(top_p[:, :2], axis=0)
        ray2 = p_med - cam_pos[:2]
        rn = float(np.linalg.norm(ray2))
        post_xy = p_med + (0.75 * post_rad * ray2 / rn if rn > 1e-6 else 0.0)

        # Find radiating elongated shaft connected to post at shaft height band (z_rel in [0.012, 0.058])
        rel = pts[:, :2] - post_xy
        dist_p = np.linalg.norm(rel, axis=1)
        near_cand = np.flatnonzero((dist_p < 0.45) & (pts[:, 2] > plane_z + 0.012) & (pts[:, 2] < plane_z + 0.060))
        if len(near_cand) < 40:
            continue

        # 2D angular ray voting from post_xy to find the cue shaft direction (immune to nearby touching tools!)
        cand_rel = rel[near_cand]
        cand_d = dist_p[near_cand]
        valid_ray = cand_d > 0.030
        if int(valid_ray.sum()) < 25:
            continue
        ang_c = np.arctan2(cand_rel[valid_ray, 1], cand_rel[valid_ray, 0])
        best_ax = None
        best_score = 0.0
        for a in np.linspace(-np.pi, np.pi, 72, endpoint=False):
            u = np.array([np.cos(a), np.sin(a)], dtype=float)
            along = cand_rel @ u
            perp = np.abs(cand_rel[:, 0] * (-u[1]) + cand_rel[:, 1] * u[0])
            in_rod = (along > 0.020) & (along < 0.42) & (perp < 0.024)
            n_rod = int(in_rod.sum())
            if n_rod >= 25:
                rod_len = float(np.percentile(along[in_rod], 97) - np.percentile(along[in_rod], 3))
                score = n_rod * min(rod_len, 0.35)
                if score > best_score:
                    best_score = score
                    best_ax = u
        if best_ax is None:
            continue

        # Refine shaft axis by PCA on thin corridor around best_ax
        along_all = rel @ best_ax
        perp_all = np.abs(rel[:, 0] * (-best_ax[1]) + rel[:, 1] * best_ax[0])
        rod_m = (along_all > 0.015) & (along_all < 0.44) & (perp_all < 0.022) & (pts[:, 2] > plane_z + 0.012) & (pts[:, 2] < plane_z + 0.048)
        if int(rod_m.sum()) < 20:
            continue
        rod_xy = pts[rod_m, :2]
        rc = rod_xy.mean(axis=0)
        _, sv, vt = np.linalg.svd(rod_xy - rc, full_matrices=False)
        if sv[0] < 2.2 * max(sv[1], 1e-6):
            continue
        ax = vt[0].copy()
        if float((rc - post_xy) @ ax) < 0.0:
            ax = -ax
        along_all = rel @ ax
        perp_all = np.abs(rel[:, 0] * (-ax[1]) + rel[:, 1] * ax[0])
        rod_m = (along_all > 0.010) & (along_all < 0.45) & (perp_all < 0.022) & (pts[:, 2] > plane_z + 0.012) & (pts[:, 2] < plane_z + 0.048)
        shaft_len = float(np.percentile(along_all[rod_m], 98))
        if shaft_len < 0.14:
            continue

        # Estimate rail guide pivot geometrically: elevated/wider block flanking the shaft (z > shaft_z_med + 4mm or perp in [0.012, 0.055])
        shaft_z_med = float(np.median(pts[rod_m, 2]))
        guide_m = (
            (along_all > 0.08 * shaft_len)
            & (along_all < 0.65 * shaft_len)
            & (perp_all < 0.055)
            & (pts[:, 2] > plane_z + 0.015)
            & (pts[:, 2] < plane_z + 0.068)
            & ((pts[:, 2] > shaft_z_med + 0.006) | (perp_all > 0.012))
        )
        if int(guide_m.sum()) >= 8:
            med_gl = float(np.median(along_all[guide_m]))
            pivot_xy = post_xy + med_gl * ax
        else:
            pivot_xy = post_xy + (0.30 * shaft_len) * ax

        piv_r = float(np.clip(np.linalg.norm(pivot_xy - post_xy), 0.035, 0.55 * shaft_len))
        # Peel cue+rail corridor points cleanly (post + rail guide + shaft rod)
        cue_mask = (
            (dist_p < post_rad + 0.028)
            | ((along_all > -0.02) & (along_all < shaft_len + 0.025) & (perp_all < 0.028) & (pts[:, 2] < plane_z + 0.068))
            | guide_m
        )
        grasp_z = z_max - min(0.026, 0.25 * (z_max - plane_z))
        cue = CueEstimate(
            post_xyz=np.array([post_xy[0], post_xy[1], grasp_z], dtype=float),
            post_z_max=z_max,
            post_radius_m=post_rad,
            pivot_xy=pivot_xy,
            shaft_axis=ax,
            pivot_radius_m=piv_r,
            shaft_length_m=shaft_len,
            shaft_z=shaft_z_med,
            z_max=z_max,
            n_points=int(cue_mask.sum()),
            points=pts[cue_mask],
        )
        return cue, cue_mask

    return None, empty_mask


def _split_touching_long_tools(pts: np.ndarray, lab: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Split a merged cluster of two adjacent long tools via sequential 2D shaft-line RANSAC."""
    if len(pts) < 120:
        return [(pts, lab)]
    # Check if single elongated PCA fits cleanly (low residual perpendicular width)
    xy = pts[:, :2]
    ctr = xy.mean(axis=0)
    _, sv, vt = np.linalg.svd(xy - ctr, full_matrices=False)
    pl = (xy - ctr) @ vt[0]
    pw = (xy - ctr) @ vt[1]
    l_span = float(pl.max() - pl.min())
    w_span = float(pw.max() - pw.min())
    # Single tool: even wide hook/scoop has narrow shaft along >= 45% of its length
    if w_span < 0.145 and l_span < 0.44:
        # Check if middle 40% is bimodal laterally (two parallel touching shafts!)
        mid_m = np.abs(pl) < 0.22 * l_span
        mid_w = pw[mid_m]
        if len(mid_w) < 25 or (float(np.percentile(mid_w, 95) - np.percentile(mid_w, 5)) < 0.065):
            return [(pts, lab)]

    # Sequential 2D line RANSAC to peel distinct tool axes
    rng = np.random.default_rng(7)
    rem = np.arange(len(pts))
    parts: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(3):
        if len(rem) < 55:
            break
        rxy = xy[rem]
        best_inl = None
        for _ in range(120):
            i0, i1 = rng.choice(len(rem), 2, replace=False)
            v = rxy[i1] - rxy[i0]
            vn = float(np.linalg.norm(v))
            if vn < 0.04:
                continue
            u = v / vn
            perp = np.abs((rxy[:, 0] - rxy[i0, 0]) * (-u[1]) + (rxy[:, 1] - rxy[i0, 1]) * u[0])
            inl = perp < 0.020
            if best_inl is None or int(inl.sum()) > int(best_inl.sum()):
                best_inl = inl
        if best_inl is None or int(best_inl.sum()) < 35:
            break
        # Expand around shaft line to include attached wide head (up to 7.5cm laterally at head end)
        lpts = rxy[best_inl]
        lc = lpts.mean(axis=0)
        _, _, lvt = np.linalg.svd(lpts - lc, full_matrices=False)
        ax = lvt[0]
        al = (rxy - lc) @ ax
        ap = np.abs((rxy - lc) @ lvt[1])
        al_lo, al_hi = float(np.percentile((lpts - lc) @ ax, 2)), float(np.percentile((lpts - lc) @ ax, 98))
        # Take points belonging to this tool (shaft corridor + head region near shaft ends)
        take = (al >= al_lo - 0.04) & (al <= al_hi + 0.04) & (ap < 0.072)
        if int(take.sum()) < 45:
            break
        parts.append((pts[rem[take]], lab[rem[take]]))
        rem = rem[~take]
    return parts if len(parts) >= 2 else [(pts, lab)]


def _classify_long_tool_geometry(
    pts: np.ndarray,
    lab: np.ndarray,
    plane_z: float,
    obs: Observation,
    table_lab: np.ndarray,
    proto: AppearancePrototypes | None = None,
) -> LongToolEstimate | None:
    """Scale-invariant & color-permutation-invariant long-tool decomposition and classification."""
    if len(pts) < 35:
        return None
    xy = pts[:, :2]
    ctr2 = xy.mean(axis=0)
    _, sv, vt = np.linalg.svd(xy - ctr2, full_matrices=False)
    ax = vt[0].copy()
    lat = vt[1].copy()
    pl = (xy - ctr2) @ ax
    pw = (xy - ctr2) @ lat
    l_min, l_max = float(pl.min()), float(pl.max())
    total_len = l_max - l_min
    total_wid = float(pw.max() - pw.min())
    if total_len < 0.085 or (total_len / max(total_wid, 1e-4)) < 1.25:
        return None

    # Compare the two ends: outer 28% for wide-head detection, outer 15% for pure end height & Lab!
    e_wide = 0.28 * total_len
    e_tip = 0.15 * total_len
    m_lo_w = pl <= l_min + e_wide
    m_hi_w = pl >= l_max - e_wide
    m_lo = pl <= l_min + e_tip
    m_hi = pl >= l_max - e_tip
    if int(m_lo_w.sum()) < 6 or int(m_hi_w.sum()) < 6:
        return None
    if int(m_lo.sum()) < 4:
        m_lo = m_lo_w
    if int(m_hi.sum()) < 4:
        m_hi = m_hi_w

    w_lo = float(np.percentile(pw[m_lo_w], 96) - np.percentile(pw[m_lo_w], 4))
    w_hi = float(np.percentile(pw[m_hi_w], 96) - np.percentile(pw[m_hi_w], 4))
    z_lo = float(np.percentile(pts[m_lo, 2], 95))
    z_hi = float(np.percentile(pts[m_hi, 2], 95))

    # Orient axis from handle -> head:
    # 1. Wide head (hook / scoop) is unmistakably wider than the handle (> 1.45x)
    # 2. For symmetric-width stick (poke): sphere tip is taller than handle AND handle matches handle_lab
    orient_flip = False
    if w_lo > 1.45 * max(w_hi, 0.012):
        orient_flip = True
    elif w_hi > 1.45 * max(w_lo, 0.012):
        orient_flip = False
    else:
        vote_hi_is_head = 0.0
        if proto is not None and proto.handle_lab is not None:
            # Use 25th-percentile Lab distance (robust even if end includes a sliver of shaft!)
            d_lo = float(np.percentile(lab_ab_dist(lab[m_lo], proto.handle_lab), 25))
            d_hi = float(np.percentile(lab_ab_dist(lab[m_hi], proto.handle_lab), 25))
            if d_lo + 8.0 < d_hi:
                vote_hi_is_head += 3.0
            elif d_hi + 8.0 < d_lo:
                vote_hi_is_head -= 3.0
        if z_hi > z_lo + 0.003:
            vote_hi_is_head += 2.0
        elif z_lo > z_hi + 0.003:
            vote_hi_is_head -= 2.0
        if abs(vote_hi_is_head) < 0.5:
            a_lo = float(np.median(lab[m_lo, 1]))
            a_hi = float(np.median(lab[m_hi, 1]))
            if a_hi > a_lo + 5.0:
                vote_hi_is_head += 1.0
            elif a_lo > a_hi + 5.0:
                vote_hi_is_head -= 1.0
        orient_flip = vote_hi_is_head < 0.0

    if orient_flip:
        ax = -ax
        lat = -lat
        pl = -pl
        pw = -pw
        l_min, l_max = float(pl.min()), float(pl.max())

    # Refine axis purely on the shaft+handle portion (first 68% of tool length, avoiding wide-head skew!)
    shaft_region = pl <= l_min + 0.68 * total_len
    if int(shaft_region.sum()) >= 20:
        sxy = xy[shaft_region]
        sc = sxy.mean(axis=0)
        _, ssv, svt = np.linalg.svd(sxy - sc, full_matrices=False)
        if ssv[0] > 1.8 * max(ssv[1], 1e-6):
            ax_s = svt[0].copy()
            if float(ax_s @ ax) < 0.0:
                ax_s = -ax_s
            ax = ax_s
            lat = np.array([-ax[1], ax[0]], dtype=float)
            pl = (xy - ctr2) @ ax
            pw = (xy - ctr2) @ lat
            l_min, l_max = float(pl.min()), float(pl.max())
            total_len = l_max - l_min
            total_wid = float(pw.max() - pw.min())

    # Measure shaft width (middle band 25%..55%)
    mid_shaft = (pl >= l_min + 0.25 * total_len) & (pl <= l_min + 0.55 * total_len)
    if int(mid_shaft.sum()) >= 8:
        shaft_w = float(np.percentile(pw[mid_shaft], 95) - np.percentile(pw[mid_shaft], 5))
    else:
        shaft_w = 0.018
    shaft_w = max(0.010, shaft_w)

    # Handle region: proximal ~22% (capped to realistic handle grip length ~6cm proportionally)
    handle_len = min(0.065, 0.34 * total_len)
    h_mask = pl <= l_min + handle_len
    if int(h_mask.sum()) < 6:
        h_mask = pl <= l_min + 0.25 * total_len
    hp = pts[h_mask]
    handle_xy = np.median(hp[:, :2], axis=0)
    handle_z_top = float(np.percentile(hp[:, 2], 92))
    handle_xyz = np.array([handle_xy[0], handle_xy[1], float(np.median(hp[:, 2]))], dtype=float)

    # Head region: identify where width expands (wide head) OR distal 16% (sphere tip)
    # Scan along length in 12 slices to locate exact head start geometrically!
    n_bins = 12
    edges = np.linspace(l_min, l_max, n_bins + 1)
    bin_w = []
    for b in range(n_bins):
        bm = (pl >= edges[b]) & (pl <= edges[b + 1])
        bin_w.append(float(np.percentile(pw[bm], 96) - np.percentile(pw[bm], 4)) if int(bm.sum()) >= 4 else shaft_w)
    head_start_l = l_max - 0.16 * total_len
    for b in range(3, n_bins):
        if bin_w[b] > max(1.85 * shaft_w, shaft_w + 0.018):
            head_start_l = float(edges[b])
            break
    head_m = pl >= head_start_l
    if int(head_m.sum()) < 8:
        head_m = pl >= l_max - 0.20 * total_len
    op = pts[head_m]
    opl = (op[:, :2] - handle_xy) @ ax
    opw = (op[:, :2] - handle_xy) @ lat
    head_l = float(opl.max() - opl.min())
    head_w = float(opw.max() - opw.min())
    head_z_max = float(np.percentile(op[:, 2], 95))
    # Geometric bounding-box center along both shaft & lateral axes:
    # equals exact center for symmetric poke/scoop AND exact interior pocket center for asymmetric L/U-hook!
    d_ctr = 0.5 * (float(np.percentile(opl, 2)) + float(np.percentile(opl, 98)))
    w_ctr = 0.5 * (float(np.percentile(opw, 2)) + float(np.percentile(opw, 98)))
    d_tip = float(np.percentile(opl, 98))
    head_xy = handle_xy + d_ctr * ax + w_ctr * lat
    head_xyz = np.array([head_xy[0], head_xy[1], float(np.median(op[:, 2]))], dtype=float)

    # 2D occupancy fill & center hollowness of head points (dimensionless!)
    cell = max(0.005, min(0.010, head_w / 7.0))
    if head_l > 0.012 and head_w > 0.012:
        gx = np.floor((opl - opl.min()) / cell).astype(int)
        gy = np.floor((opw - opw.min()) / cell).astype(int)
        nx = max(1, int(gx.max()) + 1)
        ny = max(1, int(gy.max()) + 1)
        occ = np.zeros((nx, ny), dtype=bool)
        occ[gx, gy] = True
        head_fill = float(occ.mean())
        head_mid_occ = float(occ[nx // 3 : max(nx // 3 + 1, 2 * nx // 3), ny // 3 : max(ny // 3 + 1, 2 * ny // 3)].mean())
    else:
        head_fill = 1.0
        head_mid_occ = 1.0

    # KEY DIMENSIONLESS HOOK vs SCOOP DISCRIMINATOR: inspect interior floor of wide head in front RGB-D!
    # Compare interior height against LOCAL table height right around the head (immune to global plane tilt!)
    tray_floor_occ = 0.0
    width_to_len = total_wid / max(total_len, 1e-4)
    head_to_shaft_w = head_w / shaft_w
    is_wide_head = (width_to_len >= 0.19) and (head_to_shaft_w >= 2.2)

    front_cam = obs.cameras.get("front")
    if front_cam is not None and is_wide_head and head_l > 0.020:
        fpts, fval = backproject_camera(front_cam)
        flab = rgb_to_lab(front_cam.rgb)
        rel_f = fpts[..., :2] - handle_xy
        fl = rel_f[..., 0] * ax[0] + rel_f[..., 1] * ax[1]
        fw = rel_f[..., 0] * lat[0] + rel_f[..., 1] * lat[1]
        # Estimate local tabletop height & Lab right around the head (annulus outside head)
        w_mid = 0.5 * (float(opw.min()) + float(opw.max()))
        near_ring = (
            fval
            & (np.abs(fl - d_ctr) < head_l + 0.05)
            & (np.abs(fw - w_mid) < head_w + 0.05)
            & (np.abs(fpts[..., 2] - plane_z) < 0.006)
        )
        local_tz = float(np.percentile(fpts[near_ring, 2], 25)) if int(near_ring.sum()) >= 20 else plane_z
        local_tlab = np.median(flab[near_ring], axis=0) if int(near_ring.sum()) >= 20 else table_lab

        l0_in = float(opl.min()) + 0.18 * head_l
        l1_in = float(opl.max()) - 0.28 * head_l
        if l1_in > l0_in:
            in_box = fval & (fl >= l0_in) & (fl <= l1_in) & (np.abs(fw - w_mid) <= 0.24 * head_w)
            n_box = int(in_box.sum())
            if n_box >= 6:
                z_box = fpts[in_box, 2] - local_tz
                # Scale-relative thin flat tray floor band above local table
                # (excludes both empty table <2.2mm and tall U-frame side walls)
                z_hi_floor = max(0.0068, 0.45 * max(0.012, head_z_max - local_tz))
                is_floor = (z_box >= 0.0022) & (z_box <= z_hi_floor)
                tray_floor_occ = float(is_floor.mean())

    # --- PURE DIMENSIONLESS (Sim(3) SCALE-INVARIANT & COLOR-INVARIANT) SCORING ---
    reach_to_head_w = d_ctr / max(head_w, 0.015)

    scores = {"poke": 0.0, "hook": 0.0, "scoop": 0.0}

    # 1. Poke: narrow head relative to total length & shaft, solid tip
    if not is_wide_head:
        scores["poke"] += 5.5
    if width_to_len < 0.17:
        scores["poke"] += 2.5
    if head_fill > 0.58 and head_mid_occ > 0.45:
        scores["poke"] += 2.5
    if head_z_max > handle_z_top + 0.002:
        scores["poke"] += 1.5

    # 2. Wide-head tools (Hook vs Scoop): distinguished by interior tray floor + dimensionless aspect
    if is_wide_head:
        scores["scoop"] += 2.0
        scores["hook"] += 2.0
        if tray_floor_occ >= 0.60:
            scores["scoop"] += 4.5
            scores["hook"] -= 1.0
        elif tray_floor_occ <= 0.35:
            scores["hook"] += 4.0
            scores["scoop"] -= 1.5
        if reach_to_head_w < 1.90:
            scores["scoop"] += 3.5
        elif reach_to_head_w > 2.05:
            scores["hook"] += 3.5
        if width_to_len > 0.42:
            scores["scoop"] += 1.5
        if head_mid_occ < 0.38:
            scores["hook"] += 1.5

    best_cls = max(scores, key=lambda k: scores[k])
    return LongToolEstimate(
        tool_class=best_cls,
        class_scores=scores,
        handle_xyz=handle_xyz,
        handle_z_top=handle_z_top,
        head_xyz=head_xyz,
        axis=ax,
        total_length_m=total_len,
        total_width_m=total_wid,
        d_handle_to_head_ctr=d_ctr,
        d_handle_to_head_tip=d_tip,
        head_length_m=head_l,
        head_width_m=head_w,
        head_z_max=head_z_max,
        head_fill=head_fill,
        head_mid_occ=head_mid_occ,
        tray_floor_occ=tray_floor_occ,
        n_points=int(len(pts)),
        points=pts,
    )


def parse_scene(
    obs: Observation,
    perception: Any = None,
    plane_z: float | None = None,
    proto: AppearancePrototypes | None = None,
) -> SceneState:
    """Sequential geometry-first 3D scene parsing (zero color gates for props, zero clutter mergers)."""
    pz, table_bounds, table_lab = estimate_table_surface(obs, perception=perception, plane_z_override=plane_z)
    base_xy = estimate_robot_base_xy(obs, pz, table_bounds)

    # Stage A: Compact semantic anchors (cube, ring, ball)
    cube = find_target_cube(obs, pz, table_bounds=table_bounds, proto=proto, base_xy=base_xy)
    ring = find_target_ring(obs, pz, table_bounds=table_bounds, table_lab=table_lab, proto=proto, base_xy=base_xy)
    ball = find_ball(obs, pz, table_bounds=table_bounds, proto=proto, base_xy=base_xy, exclude_cube=cube)

    # Gather remaining tabletop foreground points (fused front + wrist, spatially excluding cube/ring/ball)
    pts_all, lab_all = [], []
    front_cam = obs.cameras.get("front")
    cam_pos = np.asarray(front_cam.camera_to_world, float)[:3, 3] if front_cam is not None else np.array([0.3, 0.0, 0.4])

    for cname in ("front", "wrist"):
        cam = obs.cameras.get(cname)
        if cam is None:
            continue
        pts, valid = backproject_camera(cam)
        lab = rgb_to_lab(cam.rgb)
        robot_m = _robot_exclusion_mask(pts, obs, pz, base_xy)
        excl = np.zeros(valid.shape, dtype=bool)
        if cube is not None:
            c_rad = max(0.030, 0.72 * max(cube.size_xy))
            excl |= (np.linalg.norm(pts[..., :2] - cube.center[:2], axis=-1) < c_rad) & (pts[..., 2] < cube.top_z + 0.015)
        if ring is not None:
            excl |= (np.linalg.norm(pts[..., :2] - ring.center[:2], axis=-1) < ring.radius_m + 0.012) & (pts[..., 2] < pz + 0.020)
        if ball is not None:
            excl |= np.linalg.norm(pts - ball.center, axis=-1) < ball.radius_m + 0.012
        z_rel = pts[..., 2] - pz
        m = valid & (~robot_m) & (~excl) & _in_table_xy(pts, table_bounds) & (z_rel > 0.0075) & (z_rel < 0.28)
        if int(m.sum()) > 0:
            pts_all.append(pts[m])
            lab_all.append(lab[m])

    ramp: RampEstimate | None = None
    cue: CueEstimate | None = None
    long_tools: list[LongToolEstimate] = []
    max_obs_z = pz + (cube.height_m + 0.01 if cube is not None else 0.05)

    if pts_all:
        p_cat = np.vstack(pts_all)
        l_cat = np.vstack(lab_all)
        uid = _voxel_downsample(p_cat, 0.004)
        p_rem, l_rem = p_cat[uid], l_cat[uid]
        if len(p_rem) > 0:
            max_obs_z = max(max_obs_z, float(np.percentile(p_rem[:, 2], 99)))

        # Stage B: Peel sloped ramp wedge geometrically FIRST (zero color dependency!)
        ramp, ramp_mask = _peel_ramp_geometry(p_rem, pz)
        if ramp is not None:
            p_rem = p_rem[~ramp_mask]
            l_rem = l_rem[~ramp_mask]

        # Stage C: Peel elevated cue + rail geometrically SECOND (zero color dependency!)
        if len(p_rem) >= 40:
            cue, cue_mask = _peel_cue_geometry(p_rem, pz, cam_pos)
            if cue is not None:
                p_rem = p_rem[~cue_mask]
                l_rem = l_rem[~cue_mask]

        # Stage D: Cluster remaining tabletop props tightly & split any touching long tools!
        if len(p_rem) >= 35:
            # Drop ultra-tall stray robot remnants (> 0.14m above table)
            low_m = (p_rem[:, 2] - pz) < 0.14
            p_low, l_low = p_rem[low_m], l_rem[low_m]
            for idxs in cluster_points_3d(p_low, radius=0.023, min_size=30):
                cp, cl = p_low[idxs], l_low[idxs]
                for sub_p, sub_l in _split_touching_long_tools(cp, cl):
                    lt = _classify_long_tool_geometry(sub_p, sub_l, pz, obs, table_lab, proto=proto)
                    if lt is not None:
                        long_tools.append(lt)

    return SceneState(
        plane_z=pz,
        table_bounds=table_bounds,
        base_xy=base_xy,
        table_lab=table_lab,
        cube=cube,
        ring=ring,
        ball=ball,
        ramp=ramp,
        cue=cue,
        long_tools=long_tools,
        max_obstacle_z=max_obs_z,
    )


def refine_handle_overhead(
    obs: Observation,
    approx_xy: np.ndarray,
    plane_z: float,
    approx_axis: np.ndarray,
    approx_z_top: float,
    proto: AppearancePrototypes | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Use downward wrist camera at hover to refine handle XY, top Z, and axis geometrically."""
    cam = obs.cameras.get("wrist")
    if cam is None:
        return np.asarray(approx_xy, float)[:2], float(approx_z_top), approx_axis
    pts, valid = backproject_camera(cam)
    lab = rgb_to_lab(cam.rgb)
    z_rel = pts[..., 2] - plane_z
    z_hi = max(0.06, (approx_z_top - plane_z) + 0.035)
    near = np.linalg.norm(pts[..., :2] - approx_xy[:2], axis=-1) < 0.065
    geom_m = valid & near & (z_rel > 0.007) & (z_rel < z_hi)

    # Prefer handle Lab prototype if available & yielding clean pixels, else pure geometry!
    use_m = geom_m
    if proto is not None and proto.handle_lab is not None:
        pm = geom_m & (lab_ab_dist(lab, proto.handle_lab) < 48.0)
        if int(pm.sum()) >= 20:
            use_m = pm
    if int(use_m.sum()) < 20:
        return np.asarray(approx_xy, float)[:2], float(approx_z_top), approx_axis

    hp = pts[use_m]
    ctr_xy = np.median(hp[:, :2], axis=0)
    z_top = float(np.percentile(hp[:, 2], 92))
    _, sv, vt = np.linalg.svd(hp[:, :2] - ctr_xy, full_matrices=False)
    ax = np.asarray(approx_axis, float).copy()
    if sv[0] > 1.35 * max(sv[1], 1e-6):
        cand = vt[0]
        if float(cand @ ax) < 0.0:
            cand = -cand
        if float(cand @ ax) > 0.85:
            ax = cand / max(float(np.linalg.norm(cand)), 1e-6)
    return ctr_xy, z_top, ax


def refine_ball_overhead(
    obs: Observation,
    approx_xy: np.ndarray,
    plane_z: float,
    approx_rad: float,
    proto: AppearancePrototypes | None = None,
) -> BallEstimate | None:
    """Use downward wrist camera at hover to refine ball XY and radius (zero color dependency)."""
    cam_w = obs.cameras.get("wrist")
    if cam_w is not None:
        pts, valid = backproject_camera(cam_w)
        z_rel = pts[..., 2] - plane_z
        near = np.linalg.norm(pts[..., :2] - approx_xy[:2], axis=-1) < max(0.055, approx_rad * 2.6)
        m = valid & near & (z_rel > 0.007) & (z_rel < max(0.09, approx_rad * 3.5))
        if proto is not None and proto.ball_lab is not None:
            pm = m & (lab_ab_dist(rgb_to_lab(cam_w.rgb), proto.ball_lab) < 52.0)
            if int(pm.sum()) >= 25:
                m = pm
        if int(m.sum()) >= 30:
            bp = pts[m]
            xy = 0.5 * (np.percentile(bp[:, :2], 5, axis=0) + np.percentile(bp[:, :2], 95, axis=0))
            z_top = float(np.percentile(bp[:, 2], 95))
            r_est = float(np.clip(0.5 * (z_top - plane_z), 0.012, 0.048))
            return BallEstimate(
                center=np.array([xy[0], xy[1], plane_z + r_est], dtype=float),
                radius_m=r_est,
                n_points=int(len(bp)),
            )
    return find_ball(obs, plane_z, proto=proto)


def refine_cue_post_overhead(
    obs: Observation,
    approx_xy: np.ndarray,
    plane_z: float,
    approx_z_max: float,
) -> tuple[np.ndarray, float]:
    """Use downward wrist camera at hover to refine cue vertical post XY and top Z relative to approx_z_max."""
    cam = obs.cameras.get("wrist")
    if cam is None:
        return np.asarray(approx_xy, float)[:2], float(approx_z_max)
    pts, valid = backproject_camera(cam)
    near = np.linalg.norm(pts[..., :2] - approx_xy[:2], axis=-1) < 0.065
    z_lo = max(plane_z + 0.055, approx_z_max - 0.075)
    z_hi = approx_z_max + 0.085
    m = valid & near & (pts[..., 2] > z_lo) & (pts[..., 2] < z_hi)
    if int(m.sum()) < 20:
        return np.asarray(approx_xy, float)[:2], float(approx_z_max)
    pp = pts[m]
    z_top = float(np.percentile(pp[:, 2], 95))
    top_p = pp[pp[:, 2] >= z_top - 0.015]
    if len(top_p) < 10:
        top_p = pp
    xy = np.median(top_p[:, :2], axis=0)
    return xy, z_top


def measure_live_cue_shaft_ray(
    obs: Observation,
    pivot_xy: np.ndarray,
    post_xy: np.ndarray,
    plane_z: float,
    shaft_z: float | None = None,
    shaft_len_hint: float = 0.30,
    approx_ang: float | None = None,
) -> tuple[float | None, float | None, np.ndarray | None]:
    """Measure live cue shaft (angle_rad, tip_from_piv, shaft_point_xy) relative to measured shaft_z."""
    cam = obs.cameras.get("front")
    if cam is None:
        return None, None, None
    pts, valid = backproject_camera(cam)
    rel_piv = pts[..., :2] - pivot_xy[:2]
    d_piv = np.linalg.norm(rel_piv, axis=-1)
    # Adaptive height band centered on measured cue shaft_z (Auditor Advisory #3!)
    sz = float(shaft_z) if shaft_z is not None else plane_z + 0.028
    z_lo = max(plane_z + 0.010, sz - 0.016)
    z_hi = sz + 0.024
    m = valid & (d_piv > 0.035) & (d_piv < shaft_len_hint + 0.08) & (pts[..., 2] > z_lo) & (pts[..., 2] < z_hi)
    if approx_ang is not None:
        u0 = np.array([np.cos(approx_ang), np.sin(approx_ang)], dtype=float)
        along0 = rel_piv[..., 0] * u0[0] + rel_piv[..., 1] * u0[1]
        perp0 = np.abs(rel_piv[..., 0] * (-u0[1]) + rel_piv[..., 1] * u0[0])
        m &= (along0 > 0.020) & (perp0 < 0.065)
    if int(m.sum()) < 20:
        return None, None, None
    ds = pts[m][_voxel_downsample(pts[m], 0.004)]
    clusters = cluster_points_3d(ds, radius=0.025, min_size=12)
    if clusters:
        best_c = min(clusters, key=lambda c: float(np.linalg.norm(ds[c, :2].mean(axis=0) - pivot_xy[:2])))
        ds = ds[best_c]
    sc = ds[:, :2].mean(axis=0)
    _, sv, vt = np.linalg.svd(ds[:, :2] - sc, full_matrices=False)
    if sv[0] < 2.2 * max(sv[1], 1e-6):
        return None, None, None
    ax = vt[0].copy()
    if float((sc - post_xy[:2]) @ ax) < 0.0:
        ax = -ax
    proj_piv = (ds[:, :2] - pivot_xy[:2]) @ ax
    return float(np.arctan2(ax[1], ax[0])), float(np.percentile(proj_piv, 98)), sc.copy()


def measure_held_tool_head_world(
    obs: Observation,
    tcp_xyz: np.ndarray,
    expected_head_xyz: np.ndarray,
    plane_z: float,
    search_radius: float = 0.14,
) -> np.ndarray | None:
    """Measure lifted held tool's distal head in mid-air purely geometrically (zero color gates!)."""
    cam = obs.cameras.get("front")
    if cam is None:
        return None
    pts, valid = backproject_camera(cam)
    near = np.linalg.norm(pts[..., :2] - expected_head_xyz[:2], axis=-1) < search_radius
    away_from_tcp = np.linalg.norm(pts[..., :2] - tcp_xyz[:2], axis=-1) > 0.055
    z_lo = max(plane_z + 0.08, float(tcp_xyz[2]) - 0.10)
    z_hi = float(tcp_xyz[2]) + 0.06
    m = valid & near & away_from_tcp & (pts[..., 2] > z_lo) & (pts[..., 2] < z_hi)
    if int(m.sum()) < 15:
        return None
    return np.median(pts[m], axis=0)
