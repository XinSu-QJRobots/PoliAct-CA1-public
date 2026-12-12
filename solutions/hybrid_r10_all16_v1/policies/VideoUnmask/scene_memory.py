"""3D dual-view scene perception, per-object elevation segmentation, and demo-to-exec memory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from poliact.contracts import Observation
from poliact.perception.color import hsv
from poliact.perception.geometry import backproject

from .color_model import ColorEstimate, FrameColorSample, classify_cube_observations


@dataclass(frozen=True)
class ObstacleBox:
    """Static scene obstacle (e.g., occluding pillar, wall, pedestal) in world coordinates."""

    x0: float
    x1: float
    y0: float
    y1: float
    z_min: float
    z_max: float

    @property
    def center_xy(self) -> np.ndarray:
        return np.array([0.5 * (self.x0 + self.x1), 0.5 * (self.y0 + self.y1)], dtype=float)

    def contains_xy(self, pts_xy: np.ndarray, margin: float = 0.0) -> np.ndarray:
        return (
            (pts_xy[:, 0] >= self.x0 - margin)
            & (pts_xy[:, 0] <= self.x1 + margin)
            & (pts_xy[:, 1] >= self.y0 - margin)
            & (pts_xy[:, 1] <= self.y1 + margin)
        )


@dataclass
class CoverRecord:
    """Registered container in the frozen demonstration-to-execution scene memory."""

    cover_id: int
    xy: np.ndarray  # (2,) world XY center of upper grasp boss
    top_z: float
    height_m: float  # individual cover height (top_z - z_table)
    cap_wh: tuple[float, float]  # (long_m, short_m)
    yaw_rad: float
    shoulder_z: float
    boss_height_m: float
    color_est: ColorEstimate
    cover_views: tuple[str, ...]
    needs_live_discovery: bool = False
    cube_frames: tuple[int, int] | None = None
    cover_appear_frame: int | None = None


@dataclass
class SceneMemory:
    """Immutable episode scene representation built before execution begins."""

    z_table: float
    support_bounds_xy: tuple[float, float, float, float]  # (x_min, x_max, y_min, y_max)
    cover_height_m: float  # median container height across scene (for default transit clearance)
    obstacles: tuple[ObstacleBox, ...]
    covers: tuple[CoverRecord, ...]
    v_ref_exec0: float

    def covers_by_color(self, color: str) -> list[CoverRecord]:
        return [c for c in self.covers if c.color_est.color == color]


def mask_robot_kinematic(pts: np.ndarray, obs: Observation) -> np.ndarray:
    """Return boolean mask marking world points that belong to the robot gripper/hand/arm.

    Transforms points into TCP local coordinates using measured obs.tcp and obs.fingers_m,
    keeping the space between the open fingers unmasked so covers remain visible even at low tcp_z.
    """
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    rot = Rotation.from_euler("xyz", np.asarray(obs.tcp[3:6], dtype=float)).as_matrix()
    # Local TCP frame: in top_down (rx=pi), local +Z points down, local -Z points up along wrist/arm
    local = (pts - np.asarray(obs.tcp[:3], dtype=float)) @ rot
    lx, ly, lz = local[:, 0], local[:, 1], local[:, 2]

    f0 = float(obs.fingers_m[0]) if len(obs.fingers_m) > 0 else 0.04
    f1 = float(obs.fingers_m[1]) if len(obs.fingers_m) > 1 else f0

    # Left & right finger pads (leaving inter-finger gap unmasked)
    in_z_finger = (lz >= -0.070) & (lz <= 0.018)
    in_x_finger = np.abs(lx) <= 0.026
    left_finger = in_z_finger & in_x_finger & (ly >= f0 - 0.013) & (ly <= f0 + 0.026)
    right_finger = in_z_finger & in_x_finger & (ly >= -f1 - 0.026) & (ly <= -f1 + 0.013)

    # Palm body & wrist camera mount strictly above finger cavity (lz <= -0.046)
    in_palm = (lz >= -0.23) & (lz <= -0.046) & (lx >= -0.080) & (lx <= 0.110) & (np.abs(ly) <= 0.120)

    # Upper wrist / forearm extending above palm
    in_arm = (lz >= -0.65) & (lz <= -0.15) & (np.hypot(lx, ly) <= 0.20)

    return left_finger | right_finger | in_palm | in_arm


def cluster_xy_2d(pts_xy: np.ndarray, radius_m: float, cell_m: float = 0.005) -> list[np.ndarray]:
    """Fast deterministic 2D Euclidean grid-connected clustering returning boolean masks."""
    n = len(pts_xy)
    if n == 0:
        return []
    cell = max(float(cell_m), 1e-4)
    grid = np.floor(pts_xy / cell).astype(np.int64)
    uniq, inv = np.unique(grid, axis=0, return_inverse=True)
    cell_to_idx = {(int(c[0]), int(c[1])): i for i, c in enumerate(uniq)}
    visited = np.zeros(len(uniq), dtype=bool)
    step = max(1, int(np.ceil(radius_m / cell)))

    masks: list[np.ndarray] = []
    for i in range(len(uniq)):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            gx, gy = int(uniq[cur, 0]), int(uniq[cur, 1])
            for dx in range(-step, step + 1):
                for dy in range(-step, step + 1):
                    if dx * dx + dy * dy > step * step + 1:
                        continue
                    nb = cell_to_idx.get((gx + dx, gy + dy))
                    if nb is not None and not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
        masks.append(np.isin(inv, comp))
    return masks


def fit_min_area_rect_2d(xy: np.ndarray) -> tuple[np.ndarray, tuple[float, float], float]:
    """Fit an outlier-robust minimum-area oriented rectangle to 2D points.

    Returns (center_xy, (w_long, h_short), long_axis_angle_rad).
    """
    pts = np.asarray(xy, dtype=float)
    if len(pts) < 4:
        c = pts.mean(axis=0) if len(pts) else np.zeros(2, dtype=float)
        span = (pts.max(axis=0) - pts.min(axis=0)) if len(pts) else np.zeros(2, dtype=float)
        return c, (float(max(span)), float(min(span))), 0.0

    angles: list[float] = list(np.linspace(0.0, np.pi / 2.0, 90, endpoint=False))
    try:
        hull = pts[ConvexHull(pts).vertices]
        edges = np.roll(hull, -1, axis=0) - hull
        for e in edges:
            if float(np.hypot(e[0], e[1])) > 1e-5:
                angles.append(float(np.arctan2(e[1], e[0]) % (np.pi / 2.0)))
    except QhullError:
        pass

    q_lo, q_hi = (0.01, 0.99) if len(pts) >= 150 else (0.0, 1.0)
    best_area = float("inf")
    best_center = pts.mean(axis=0)
    best_wh = (0.0, 0.0)
    best_ang = 0.0

    for ang in angles:
        ca, sa = np.cos(ang), np.sin(ang)
        rx = pts[:, 0] * ca + pts[:, 1] * sa
        ry = -pts[:, 0] * sa + pts[:, 1] * ca
        x0, x1 = float(np.quantile(rx, q_lo)), float(np.quantile(rx, q_hi))
        y0, y1 = float(np.quantile(ry, q_lo)), float(np.quantile(ry, q_hi))
        wx = max(x1 - x0, 1e-5)
        wy = max(y1 - y0, 1e-5)
        area = wx * wy
        if area < best_area:
            best_area = area
            cx_r = 0.5 * (x0 + x1)
            cy_r = 0.5 * (y0 + y1)
            best_center = np.array([cx_r * ca - cy_r * sa, cx_r * sa + cy_r * ca], dtype=float)
            if wx >= wy:
                best_wh = (wx, wy)
                best_ang = ang
            else:
                best_wh = (wy, wx)
                best_ang = (ang + np.pi / 2.0) % np.pi

    return best_center, best_wh, float(best_ang)


def select_grasp_yaw(long_axis_rad: float, cap_wh: tuple[float, float], reference_yaw: float = 0.0) -> float:
    """Choose closest equivalent gripper yaw to reference_yaw (fingers open along local Y)."""
    w_long, h_short = cap_wh
    is_square = (h_short <= 1e-5) or (w_long / h_short < 1.18)
    step = (np.pi / 2.0) if is_square else np.pi
    candidates = [long_axis_rad + k * step for k in range(-6, 7)]
    best = min(
        candidates,
        key=lambda y: abs(float(np.arctan2(np.sin(y - reference_yaw), np.cos(y - reference_yaw)))),
    )
    delta = float(np.arctan2(np.sin(best - reference_yaw), np.cos(best - reference_yaw)))
    return float(reference_yaw + delta)


def _voronoi_keep_mask(
    pts_xy: np.ndarray,
    center_xy: np.ndarray,
    neighbor_xys: Sequence[np.ndarray],
    margin: float = 0.003,
) -> np.ndarray:
    """Keep points strictly closer to center_xy than to any neighbor_xy (minus margin)."""
    if not neighbor_xys or len(pts_xy) == 0:
        return np.ones(len(pts_xy), dtype=bool)
    d_self = np.hypot(pts_xy[:, 0] - center_xy[0], pts_xy[:, 1] - center_xy[1])
    keep = np.ones(len(pts_xy), dtype=bool)
    for nb in neighbor_xys:
        if float(np.hypot(nb[0] - center_xy[0], nb[1] - center_xy[1])) < 0.015:
            continue
        d_nb = np.hypot(pts_xy[:, 0] - nb[0], pts_xy[:, 1] - nb[1])
        keep &= d_self <= (d_nb - margin)
    return keep


def estimate_shoulder_z(
    pts_near: np.ndarray,
    center_xy: np.ndarray,
    top_z: float,
    cap_wh: tuple[float, float],
    z_table: float,
    neighbor_xys: Sequence[np.ndarray] = (),
) -> tuple[float, float]:
    """Detect lower wider hood shoulder below the upper grasp boss with strict neighbor isolation.

    Returns (shoulder_z, boss_height_m).
    """
    if len(pts_near) == 0:
        return float(z_table), max(0.012, float(top_z - z_table))

    # Strict Voronoi ownership prevents neighboring covers from bleeding into the shoulder Z-profile
    v_keep = _voronoi_keep_mask(pts_near[:, :2], center_xy, neighbor_xys, margin=0.004)
    p_own = pts_near[v_keep]
    if len(p_own) == 0:
        return float(z_table), max(0.012, float(top_z - z_table))

    cap_half_diag = 0.5 * float(np.hypot(cap_wh[0], cap_wh[1]))
    rad_thresh = max(cap_half_diag + 0.005, 0.55 * max(cap_wh) + 0.007)
    # Cap outer radius to plausible lower-hood skirt around this boss (rejects detached background)
    rad_outer = max(rad_thresh + 0.025, 1.55 * cap_half_diag + 0.012)

    r_all = np.hypot(p_own[:, 0] - center_xy[0], p_own[:, 1] - center_xy[1])
    p_own = p_own[r_all <= rad_outer]
    r_own = r_all[r_all <= rad_outer]
    if len(p_own) == 0:
        return float(z_table), max(0.012, float(top_z - z_table))

    # Walk downward starting strictly below the top rim noise band (min 9mm below top_z)
    h_obj = max(0.020, float(top_z - z_table))
    start_drop = max(0.009, min(0.012, 0.13 * h_obj))
    shoulder_z = float(z_table)
    z_cur = top_z - start_drop
    while z_cur > z_table + 0.010:
        m = (p_own[:, 2] <= z_cur) & (p_own[:, 2] > z_cur - 0.006)
        if int(m.sum()) >= 10:
            r_sl = r_own[m]
            # Require genuine wider skirt connected around the boss (not a few isolated outlier points)
            wide_pts = r_sl > rad_thresh
            inner_pts = r_sl <= rad_thresh + 0.004
            if int(wide_pts.sum()) >= 8 and float(np.percentile(r_sl, 82)) > rad_thresh:
                # Confirm the wider shelf has real angular/radial presence near the boss
                if int(inner_pts.sum()) >= 2 or float(np.percentile(r_sl, 50)) <= rad_thresh + 0.014:
                    shoulder_z = float(np.percentile(p_own[m, 2], 80))
                    break
        z_cur -= 0.004

    boss_height = max(0.012, float(top_z - shoulder_z))
    return float(shoulder_z), float(boss_height)


def _exclude_obstacles(pts: np.ndarray, obstacles: Sequence[ObstacleBox], margin: float = 0.014) -> np.ndarray:
    if not obstacles or len(pts) == 0:
        return np.ones(len(pts), dtype=bool)
    keep = np.ones(len(pts), dtype=bool)
    for box in obstacles:
        keep &= ~box.contains_xy(pts[:, :2], margin=margin)
    return keep


def _estimate_support_and_bounds(
    perception: Any,
    exec_obs: Observation,
    demo_frames: Sequence[Observation],
) -> tuple[float, tuple[float, float, float, float], float]:
    """Estimate tabletop height z_table, E(3)-equivariant XY bounds, and sensor depth noise sigma."""
    z_table = 0.0
    found = False
    for obs in (exec_obs, *(demo_frames[:1])):
        try:
            sup = perception.estimate_support(obs)
            if sup is not None and "center" in sup:
                z_table = float(sup["center"][2])
                found = True
                break
        except Exception:
            continue
    if not found:
        pts_f, _ = backproject(exec_obs.cameras["front"], stride=2)
        z_table = float(np.percentile(pts_f[:, 2], 15)) if len(pts_f) else 0.0

    # Derive workspace XY bounds and empirical tabletop depth noise directly from support-plane inliers
    tbl_xys: list[np.ndarray] = []
    tbl_dzs: list[np.ndarray] = []
    for cname in ("wrist", "front"):
        if cname not in exec_obs.cameras:
            continue
        pts, _ = backproject(exec_obs.cameras[cname], stride=2)
        if len(pts) == 0:
            continue
        dz = np.abs(pts[:, 2] - z_table)
        on_tbl = dz < 0.015
        if on_tbl.any():
            tbl_xys.append(pts[on_tbl, :2])
            tbl_dzs.append(dz[on_tbl])
    if tbl_xys:
        all_tbl = np.concatenate(tbl_xys, axis=0)
        x0, y0 = np.quantile(all_tbl, 0.005, axis=0)
        x1, y1 = np.quantile(all_tbl, 0.995, axis=0)
        bounds = (float(x0 - 0.05), float(x1 + 0.05), float(y0 - 0.05), float(y1 + 0.05))
        all_dz = np.concatenate(tbl_dzs)
        noise_sigma = float(np.clip(1.4826 * np.median(all_dz), 0.0005, 0.010))
    else:
        cx, cy = float(exec_obs.tcp[0]), float(exec_obs.tcp[1])
        bounds = (cx - 0.80, cx + 0.80, cy - 0.80, cy + 0.80)
        noise_sigma = 0.001
    return z_table, bounds, noise_sigma


def _in_support_bounds(pts: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    x0, x1, y0, y1 = bounds
    return (pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1)


def _filter_non_robot_tabletop(
    pts: np.ndarray,
    obs: Observation,
    z_table: float,
    bounds_xy: tuple[float, float, float, float],
    z_max_above_table: float = 0.55,
) -> np.ndarray:
    """Exclude robot kinematic volumes and keep tabletop foreground inside support bounds."""
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    keep = (pts[:, 2] > z_table + 0.010) & (pts[:, 2] < z_table + z_max_above_table)
    keep &= _in_support_bounds(pts, bounds_xy)
    if keep.any():
        idx = np.nonzero(keep)[0]
        is_robot = mask_robot_kinematic(pts[idx], obs)
        keep[idx[is_robot]] = False
    return keep


def _estimate_frame_illumination(obs: Observation, z_table: float) -> tuple[float, tuple[float, float, float]]:
    """Estimate cover-albedo-agnostic scene white point v_ref and RGB white-balance gain.

    Uses bright non-clipped low-saturation scene pixels (e.g., neutral background/arm/surfaces)
    for illuminant chromaticity and high-percentile non-glare luminance for v_ref, scaling
    cleanly down to very dim lighting (v_ref >= 0.08) without assuming white container albedo.
    """
    all_v: list[np.ndarray] = []
    neutral_rgb: list[np.ndarray] = []
    for cname in ("front", "wrist"):
        if cname not in obs.cameras:
            continue
        cam = obs.cameras[cname]
        rgb = cam.rgb[::4, ::4].reshape(-1, 3).astype(np.float32)
        if len(rgb) == 0:
            continue
        _, s, v = hsv(rgb.reshape(-1, 1, 3))
        s = s[:, 0]
        v = v[:, 0]
        non_glare = (v > 0.04) & (v < 0.97)
        if non_glare.any():
            all_v.append(v[non_glare])
            # Low-saturation bright surfaces reflect illuminant chromaticity (excludes colored wood/cubes)
            neut = non_glare & (s < 0.30) & (v > float(np.percentile(v[non_glare], 60)))
            if int(neut.sum()) >= 15:
                neutral_rgb.append(rgb[neut])

    if not all_v:
        return 0.75, (1.0, 1.0, 1.0)

    v_cat = np.concatenate(all_v)
    v_ref = float(np.clip(np.percentile(v_cat, 90), 0.08, 1.0))

    if neutral_rgb:
        n_cat = np.concatenate(neutral_rgb, axis=0)
        # Estimate illuminant RGB from bright neutral surfaces
        ill = np.percentile(n_cat, 80, axis=0).astype(float)
        mean_ill = float(np.mean(ill))
        if mean_ill > 10.0:
            gain = np.clip(mean_ill / np.maximum(ill, 1e-3), 0.75, 1.35)
            wb_gain = (float(gain[0]), float(gain[1]), float(gain[2]))
        else:
            wb_gain = (1.0, 1.0, 1.0)
    else:
        wb_gain = (1.0, 1.0, 1.0)

    return v_ref, wb_gain


def _extract_elevation_plateaus(
    pts_exec: np.ndarray,
    border_flags: np.ndarray,
    wrist_flags: np.ndarray,
    z_table: float,
    pts_demo0: np.ndarray | None,
    cell_m: float = 0.006,
) -> list[dict[str, Any]]:
    """Segment distinct tabletop objects of arbitrary individual heights via downhill plateau extraction.

    Handles mixed cover heights, stepped hoods, touching lower skirts, and flat-topped static
    obstacles simultaneously without assuming a single global cover height.
    """
    if len(pts_exec) < 15:
        return []

    h_exec = pts_exec[:, 2] - z_table
    valid = h_exec > 0.014
    if not valid.any():
        return []
    pts = pts_exec[valid]
    h_vals = h_exec[valid]
    b_flags = border_flags[valid]
    w_flags = wrist_flags[valid]

    x_min, y_min = pts[:, 0].min() - cell_m, pts[:, 1].min() - cell_m
    ix = np.floor((pts[:, 0] - x_min) / cell_m).astype(np.int32)
    iy = np.floor((pts[:, 1] - y_min) / cell_m).astype(np.int32)
    nx = int(ix.max()) + 3
    ny = int(iy.max()) + 3

    h_grid = np.zeros((nx, ny), dtype=np.float32)
    b_grid = np.zeros((nx, ny), dtype=bool)
    w_grid = np.zeros((nx, ny), dtype=bool)
    np.maximum.at(h_grid, (ix, iy), h_vals.astype(np.float32))
    np.logical_or.at(b_grid, (ix, iy), b_flags)
    np.logical_or.at(w_grid, (ix, iy), w_flags)

    # Fill 1-cell Moire aliasing stripes inside flat wrist-only surfaces without dilating outer borders:
    # an empty cell surrounded on >= 2 opposite sides by occupied cells inherits their median height.
    occ = h_grid > 0.014
    if nx >= 3 and ny >= 3:
        horiz_bridge = (~occ[1:-1, 1:-1]) & occ[0:-2, 1:-1] & occ[2:, 1:-1]
        vert_bridge = (~occ[1:-1, 1:-1]) & occ[1:-1, 0:-2] & occ[1:-1, 2:]
        bridge = horiz_bridge | vert_bridge
        if bridge.any():
            h_fill = np.where(
                horiz_bridge,
                0.5 * (h_grid[0:-2, 1:-1] + h_grid[2:, 1:-1]),
                0.5 * (h_grid[1:-1, 0:-2] + h_grid[1:-1, 2:]),
            )
            h_grid[1:-1, 1:-1] = np.where(bridge, h_fill, h_grid[1:-1, 1:-1])
            occ = h_grid > 0.014

    # Mild 3x3 median filter on occupied cells suppresses single-pixel depth spikes
    h_smooth = np.where(occ, median_filter(h_grid, size=3), 0.0)
    h_work = np.where(h_smooth > 0.014, h_smooth, 0.0)

    # Build demo[0] elevation grid on the exact same grid coordinates for persistence check (intersection only!)
    h_demo0_grid: np.ndarray | None = None
    if pts_demo0 is not None and len(pts_demo0) > 0:
        hd = pts_demo0[:, 2] - z_table
        md = hd > 0.014
        if md.any():
            pd = pts_demo0[md]
            hd = hd[md]
            dix = np.floor((pd[:, 0] - x_min) / cell_m).astype(np.int32)
            diy = np.floor((pd[:, 1] - y_min) / cell_m).astype(np.int32)
            in_g = (dix >= 0) & (dix < nx) & (diy >= 0) & (diy < ny)
            h_demo0_grid = np.zeros((nx, ny), dtype=np.float32)
            np.maximum.at(h_demo0_grid, (dix[in_g], diy[in_g]), hd[in_g].astype(np.float32))

    assigned = np.zeros((nx, ny), dtype=bool)
    plateaus: list[dict[str, Any]] = []
    # 8-connected offsets
    nbrs8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    for _ in range(60):
        rem = np.where(~assigned, h_work, 0.0)
        flat_idx = int(np.argmax(rem))
        h_peak = float(rem.ravel()[flat_idx])
        if h_peak < 0.022:
            break
        sx, sy = divmod(flat_idx, ny)

        # 1. Flood-fill top cap plateau around this object's OWN peak height h_peak
        cap_tol = max(0.011, min(0.020, 0.16 * h_peak))
        cap_lo = h_peak - cap_tol
        cap_cells: list[tuple[int, int]] = []
        cap_visited = {(sx, sy)}
        q = [(sx, sy)]
        while q:
            cx, cy = q.pop()
            cap_cells.append((cx, cy))
            for dx, dy in nbrs8:
                nx_, ny_ = cx + dx, cy + dy
                if 0 <= nx_ < nx and 0 <= ny_ < ny and not assigned[nx_, ny_] and (nx_, ny_) not in cap_visited:
                    if h_work[nx_, ny_] >= cap_lo:
                        cap_visited.add((nx_, ny_))
                        q.append((nx_, ny_))

        # 2. Downhill watershed expansion to claim this object's own lower shoulder/skirt
        # Stops automatically at valleys where elevation rises toward a neighboring object!
        own_cells = set(cap_visited)
        dq = list(cap_cells)
        while dq:
            cx, cy = dq.pop()
            h_cur = float(h_work[cx, cy])
            for dx, dy in nbrs8:
                nx_, ny_ = cx + dx, cy + dy
                if 0 <= nx_ < nx and 0 <= ny_ < ny and not assigned[nx_, ny_] and (nx_, ny_) not in own_cells:
                    h_nb = float(h_work[nx_, ny_])
                    if h_nb > 0.014 and h_nb <= h_cur + 0.004:
                        own_cells.add((nx_, ny_))
                        dq.append((nx_, ny_))

        for cx, cy in own_cells:
            assigned[cx, cy] = True

        if len(cap_cells) < 3:
            continue

        cap_arr = np.array(cap_cells, dtype=np.int32)
        own_arr = np.array(list(own_cells), dtype=np.int32)

        cap_xy = np.c_[x_min + (cap_arr[:, 0] + 0.5) * cell_m, y_min + (cap_arr[:, 1] + 0.5) * cell_m]
        own_xy = np.c_[x_min + (own_arr[:, 0] + 0.5) * cell_m, y_min + (own_arr[:, 1] + 0.5) * cell_m]
        cap_h = h_grid[cap_arr[:, 0], cap_arr[:, 1]]
        h_top = float(np.percentile(cap_h, 85))

        # Check static persistence in demo[0] (intersection: already at ~same height in demo[0]!)
        static_frac = 0.0
        if h_demo0_grid is not None:
            hd_vals = h_demo0_grid[cap_arr[:, 0], cap_arr[:, 1]]
            tol_st = max(0.016, 0.22 * h_top)
            static_frac = float(np.mean(hd_vals >= (h_top - tol_st)))

        touches_border = bool(b_grid[own_arr[:, 0], own_arr[:, 1]].any())
        seen_in_wrist = bool(w_grid[own_arr[:, 0], own_arr[:, 1]].any())
        span_cap = cap_xy.max(axis=0) - cap_xy.min(axis=0)
        span_own = own_xy.max(axis=0) - own_xy.min(axis=0)

        plateaus.append(
            {
                "xy": cap_xy.mean(axis=0),
                "cap_xy": cap_xy,
                "own_xy": own_xy,
                "h_top": h_top,
                "x0": float(own_xy[:, 0].min()),
                "x1": float(own_xy[:, 0].max()),
                "y0": float(own_xy[:, 1].min()),
                "y1": float(own_xy[:, 1].max()),
                "cap_span_max": float(max(span_cap)),
                "own_span_min": float(min(span_own)),
                "own_span_max": float(max(span_own)),
                "n_cap_cells": len(cap_cells),
                "static_frac": static_frac,
                "touches_border": touches_border,
                "seen_in_wrist": seen_in_wrist,
            }
        )

    return plateaus


def _split_merged_plateau_seeds(cap_xy: np.ndarray, expected_span: float) -> list[np.ndarray]:
    """Split a wide merged plateau cap into distinct seed XY centers if span exceeds 1.75x expected."""
    if len(cap_xy) < 16 or expected_span <= 0.015:
        return [cap_xy.mean(axis=0)]
    centered = cap_xy - cap_xy.mean(axis=0)
    cov = np.cov(centered.T)
    _, vecs = np.linalg.eigh(cov)
    axis = vecs[:, -1]
    proj = centered @ axis
    span = float(proj.max() - proj.min())
    if span <= 1.75 * expected_span:
        return [cap_xy.mean(axis=0)]
    med = float(np.median(proj))
    left = cap_xy[proj < med]
    right = cap_xy[proj >= med]
    if len(left) >= 6 and len(right) >= 6:
        return _split_merged_plateau_seeds(left, expected_span) + _split_merged_plateau_seeds(right, expected_span)
    return [cap_xy.mean(axis=0)]


def fit_cover_cap_from_views(
    obs: Observation,
    approx_xy: np.ndarray,
    z_table: float,
    expected_height_m: float,
    obstacles: Sequence[ObstacleBox],
    search_radius_m: float,
    *,
    neighbor_xys: Sequence[np.ndarray] = (),
    prefer_wrist: bool = True,
) -> dict[str, Any] | None:
    """Measure one cover's exact top boss (xy, top_z, cap_wh, yaw, shoulder_z) from live views.

    Uses per-object height expected_height_m, strict Voronoi neighbor isolation (preventing
    neighbor bleed & split-remerge), and noise-adaptive cap band slicing.
    """
    view_candidates: list[dict[str, Any]] = []
    near_all_pts: list[np.ndarray] = []

    h_exp = max(0.025, float(expected_height_m))
    z_cap_lo = z_table + max(0.018, h_exp - max(0.016, 0.25 * h_exp))
    z_cap_hi = z_table + h_exp + max(0.018, 0.28 * h_exp)

    for cname in ("wrist", "front"):
        if cname not in obs.cameras:
            continue
        pts, _ = backproject(obs.cameras[cname])
        if len(pts) == 0:
            continue
        dxy = np.hypot(pts[:, 0] - approx_xy[0], pts[:, 1] - approx_xy[1])
        m_near = (dxy < search_radius_m) & (pts[:, 2] > z_table + 0.008) & (pts[:, 2] < z_cap_hi)
        if not m_near.any():
            continue
        p_near = pts[m_near]
        p_near = p_near[~mask_robot_kinematic(p_near, obs)]
        if len(p_near) == 0:
            continue
        p_near = p_near[_exclude_obstacles(p_near, obstacles, margin=0.012)]
        if len(p_near) == 0:
            continue
        # Strict Voronoi ownership relative to neighboring covers prevents re-merging & neighbor bleed!
        p_near = p_near[_voronoi_keep_mask(p_near[:, :2], approx_xy, neighbor_xys, margin=0.003)]
        if len(p_near) == 0:
            continue
        near_all_pts.append(p_near)

        p_hi = p_near[p_near[:, 2] >= z_cap_lo]
        if len(p_hi) < 10:
            continue
        comps = cluster_xy_2d(p_hi[:, :2], radius_m=max(0.010, 0.14 * h_exp))
        best_comp = None
        best_dist = float("inf")
        for cm in comps:
            if int(cm.sum()) < 10:
                continue
            c_xy = p_hi[cm, :2].mean(axis=0)
            dist = float(np.linalg.norm(c_xy - approx_xy))
            if dist < best_dist:
                best_dist = dist
                best_comp = p_hi[cm]
        if best_comp is None:
            continue

        # Noise-adaptive robust top surface elevation & band width (handles 0..5mm depth noise)
        z_sorted = np.sort(best_comp[:, 2])
        top_slice = z_sorted[-max(12, int(0.35 * len(z_sorted))) :]
        local_top_z = float(np.median(top_slice))
        mad_z = float(np.median(np.abs(top_slice - local_top_z)))
        cap_band = float(np.clip(max(0.0055, 2.6 * mad_z), 0.0055, 0.014))

        cap = best_comp[np.abs(best_comp[:, 2] - local_top_z) <= cap_band]
        if len(cap) < 10:
            cap = best_comp
        center_xy, cap_wh, long_ang = fit_min_area_rect_2d(cap[:, :2])
        w_long, h_short = cap_wh
        area = w_long * h_short
        aspect = h_short / max(w_long, 1e-5)
        view_bonus = 1.30 if (prefer_wrist and cname == "wrist") else 1.0
        score = area * (0.35 + 0.65 * aspect) * view_bonus * (1.0 + 0.05 * np.log1p(len(cap)))
        view_candidates.append(
            {
                "view": cname,
                "xy": center_xy,
                "top_z": local_top_z,
                "cap_wh": cap_wh,
                "long_ang": long_ang,
                "n_cap": len(cap),
                "score": float(score),
            }
        )

    if not view_candidates:
        return None

    best = max(view_candidates, key=lambda d: d["score"])
    p_comb = np.concatenate(near_all_pts, axis=0) if near_all_pts else np.empty((0, 3))
    shoulder_z, boss_height = estimate_shoulder_z(
        p_comb, best["xy"], best["top_z"], best["cap_wh"], z_table, neighbor_xys=neighbor_xys
    )
    yaw_rad = select_grasp_yaw(best["long_ang"], best["cap_wh"], reference_yaw=0.0)
    return {
        "xy": best["xy"],
        "top_z": float(best["top_z"]),
        "cap_wh": best["cap_wh"],
        "long_ang": float(best["long_ang"]),
        "yaw_rad": float(yaw_rad),
        "shoulder_z": float(shoulder_z),
        "boss_height_m": float(boss_height),
        "view": best["view"],
        "views": tuple(sorted({d["view"] for d in view_candidates})),
        "n_cap": int(best["n_cap"]),
    }


def build_scene_memory(
    demo_frames: Sequence[Observation],
    exec_obs: Observation,
    perception: Any,
) -> SceneMemory:
    """Build immutable 3D scene memory from demonstration frames + initial execution frame."""
    z_table, bounds_xy, depth_noise_sigma = _estimate_support_and_bounds(perception, exec_obs, demo_frames)
    # Adaptive height floor strictly above measured tabletop depth-noise tail (4.5 sigma)
    table_noise_floor = max(0.011, 4.5 * depth_noise_sigma)

    # 1. Backproject exec_obs (with image-border & wrist flags) & demo[0]
    e0_pts_list: list[np.ndarray] = []
    e0_border_list: list[np.ndarray] = []
    e0_wrist_list: list[np.ndarray] = []
    for cname in ("wrist", "front"):
        if cname not in exec_obs.cameras:
            continue
        cam = exec_obs.cameras[cname]
        pts, pix = backproject(cam)
        keep = _filter_non_robot_tabletop(pts, exec_obs, z_table, bounds_xy, z_max_above_table=0.55)
        if keep.any():
            e0_pts_list.append(pts[keep])
            n_k = int(keep.sum())
            e0_border_list.append((pix[keep, 1] <= 8) if cname == "front" else np.zeros(n_k, dtype=bool))
            e0_wrist_list.append(np.full(n_k, cname == "wrist", dtype=bool))

    pts_exec_all = np.concatenate(e0_pts_list, axis=0) if e0_pts_list else np.empty((0, 3))
    border_exec_all = np.concatenate(e0_border_list, axis=0) if e0_border_list else np.zeros(0, dtype=bool)
    wrist_exec_all = np.concatenate(e0_wrist_list, axis=0) if e0_wrist_list else np.zeros(0, dtype=bool)

    pts_demo0_all: np.ndarray | None = None
    if demo_frames:
        d0_pts_list: list[np.ndarray] = []
        d0 = demo_frames[0]
        for cname in ("wrist", "front"):
            if cname not in d0.cameras:
                continue
            pts, _ = backproject(d0.cameras[cname])
            keep = _filter_non_robot_tabletop(pts, d0, z_table, bounds_xy, z_max_above_table=0.55)
            if keep.any():
                d0_pts_list.append(pts[keep])
        if d0_pts_list:
            pts_demo0_all = np.concatenate(d0_pts_list, axis=0)

    # 2. Per-object elevation-plateau segmentation at exec_obs (handles mixed heights & static obstacles!)
    plateaus = _extract_elevation_plateaus(
        pts_exec_all, border_exec_all, wrist_exec_all, z_table, pts_demo0_all, cell_m=0.006
    )

    # Reference height from newly-appeared non-border compact containers (zero circularity with static obstacles!)
    new_compact = [
        p
        for p in plateaus
        if p["static_frac"] < 0.50 and not p["touches_border"] and p["cap_span_max"] < 0.16
    ]
    if new_compact:
        h_new_med = float(np.median([p["h_top"] for p in new_compact]))
    else:
        compact_any = [p for p in plateaus if not p["touches_border"] and p["cap_span_max"] < 0.16]
        h_new_med = float(np.median([p["h_top"] for p in compact_any])) if compact_any else 0.073

    obstacles: list[ObstacleBox] = []
    cover_plateaus: list[dict[str, Any]] = []
    for p in plateaus:
        is_tall_over_covers = p["h_top"] > max(1.45 * h_new_med, h_new_med + 0.048)
        is_slender_pillar = (p["own_span_min"] > 0.005) and (p["h_top"] / max(p["own_span_min"], 0.01) > 2.4) and (p["h_top"] > 0.12)
        is_border_mount = p["touches_border"] and not p["seen_in_wrist"]
        is_static_occluder = (p["static_frac"] >= 0.55) and (
            p["h_top"] > max(1.25 * h_new_med, h_new_med + 0.028)
            or p["own_span_max"] > 0.125
            or p["touches_border"]
        )
        if is_tall_over_covers or is_slender_pillar or is_static_occluder or is_border_mount:
            # Exclude background robot base mount truncated at rear border from transit obstacle list,
            # while registering genuine workspace tall obstacles/pillars for collision avoidance.
            if not is_border_mount:
                in_box = (
                    (pts_exec_all[:, 0] >= p["x0"] - 0.01)
                    & (pts_exec_all[:, 0] <= p["x1"] + 0.01)
                    & (pts_exec_all[:, 1] >= p["y0"] - 0.01)
                    & (pts_exec_all[:, 1] <= p["y1"] + 0.01)
                )
                z_min_o = float(pts_exec_all[in_box, 2].min()) if in_box.any() else z_table
                z_max_o = float(pts_exec_all[in_box, 2].max()) if in_box.any() else (z_table + p["h_top"])
                obstacles.append(
                    ObstacleBox(
                        x0=p["x0"], x1=p["x1"], y0=p["y0"], y1=p["y1"], z_min=z_min_o, z_max=z_max_o
                    )
                )
        else:
            cover_plateaus.append(p)

    # Split any accidentally merged cover plateaus before Voronoi-isolated cap fitting
    med_cap_span = (
        float(np.median([p["cap_span_max"] for p in cover_plateaus])) if cover_plateaus else 0.045
    )
    cover_seeds: list[tuple[np.ndarray, float]] = []
    for p in cover_plateaus:
        for s_xy in _split_merged_plateau_seeds(p["cap_xy"], med_cap_span):
            cover_seeds.append((s_xy, float(p["h_top"])))

    all_seed_xys = [s[0] for s in cover_seeds]
    exec_covers_raw: list[dict[str, Any]] = []
    for idx_s, (seed_xy, seed_h) in enumerate(cover_seeds):
        other_xys = [xy for j, xy in enumerate(all_seed_xys) if j != idx_s]
        search_r = max(0.048, 0.72 * seed_h)
        fit = fit_cover_cap_from_views(
            exec_obs,
            seed_xy,
            z_table,
            seed_h,
            obstacles,
            search_radius_m=search_r,
            neighbor_xys=other_xys,
            prefer_wrist=True,
        )
        if fit is None:
            continue
        # Deduplicate overlapping cap fits of the same boss (two distinct solid bosses cannot overlap)
        dup_r = max(0.030, 0.80 * min(fit["cap_wh"]))
        if any(float(np.linalg.norm(fit["xy"] - prev["xy"])) < dup_r for prev in exec_covers_raw):
            continue
        fit["height_m"] = float(fit["top_z"] - z_table)
        exec_covers_raw.append(fit)

    exec_covers_raw.sort(key=lambda d: (round(float(d["xy"][0]), 3), round(float(d["xy"][1]), 3)))
    h_cover_med = (
        float(np.median([c["height_m"] for c in exec_covers_raw])) if exec_covers_raw else h_new_med
    )

    v_ref_exec0, _ = _estimate_frame_illumination(exec_obs, z_table)

    # 3. Full-cadence dual-view demonstration analysis (NO temporal frame dropping, NO irreversible latch!)
    n_cov = len(exec_covers_raw)
    # Per-cover timeline entries: (frame_index, state: "empty"|"cube"|"cover", samples_list)
    cover_timelines: list[list[tuple[int, str, list[FrameColorSample]]]] = [[] for _ in range(n_cov)]
    forward_tracks: list[dict[str, Any]] = []

    if demo_frames:
        n_demo = len(demo_frames)
        # Spatial pixel stride=2 on long demos keeps full temporal cadence (every frame!) under ~2.5s
        px_stride = 2 if n_demo > 90 else 1
        min_cube_pts = 4 if px_stride == 2 else 6
        min_cover_pts = 4 if px_stride == 2 else 8

        for fi, obs in enumerate(demo_frames):
            v_ref_f, wb_gain_f = _estimate_frame_illumination(obs, z_table)
            view_fg: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            active_cover_pts: list[np.ndarray] = []

            h_max_all = max([c["height_m"] for c in exec_covers_raw] + [h_cover_med]) + 0.045
            for cname in ("front", "wrist"):
                if cname not in obs.cameras:
                    continue
                cam = obs.cameras[cname]
                pts, pix = backproject(cam, stride=px_stride)
                keep = _filter_non_robot_tabletop(pts, obs, z_table, bounds_xy, z_max_above_table=h_max_all)
                if not keep.any():
                    continue
                p = pts[keep]
                r = cam.rgb[pix[keep, 1], pix[keep, 0]]
                ok = _exclude_obstacles(p, obstacles, margin=0.014)
                p, r = p[ok], r[ok]
                if len(p) == 0:
                    continue
                view_fg[cname] = (p, r)

            if not view_fg:
                continue

            # --- Path 1: Reversible per-cover timeline using each cover's OWN individual height_m ---
            for ci, cfit in enumerate(exec_covers_raw):
                cxy = cfit["xy"]
                h_i = float(cfit["height_m"])
                h_cube_min_i = max(table_noise_floor, 0.16 * h_i)
                h_cube_max_i = 0.68 * h_i
                h_cov_thresh_i = 0.72 * h_i
                r_probe = max(0.024, 0.56 * max(cfit["cap_wh"]))

                is_cover_frame = False
                has_any_high = False
                frame_samples: list[FrameColorSample] = []

                for cname, (p, r) in view_fg.items():
                    dxy = np.hypot(p[:, 0] - cxy[0], p[:, 1] - cxy[1])
                    m = dxy < r_probe
                    if int(m.sum()) < min_cube_pts:
                        continue
                    pm = p[m]
                    rm = r[m]
                    n_hi = int((pm[:, 2] > z_table + h_cov_thresh_i).sum())
                    if n_hi >= min_cover_pts:
                        is_cover_frame = True
                        break
                    if n_hi > 0:
                        has_any_high = True
                        continue
                    h95 = float(np.percentile(pm[:, 2], 95) - z_table)
                    if h_cube_min_i < h95 < h_cube_max_i:
                        top_m = pm[:, 2] > z_table + max(0.008, 0.35 * h95)
                        if int(top_m.sum()) >= min_cube_pts:
                            pc = pm[top_m]
                            rc = rm[top_m]
                            c_cent = pc[:, :2].mean(axis=0)
                            rad = np.hypot(pc[:, 0] - c_cent[0], pc[:, 1] - c_cent[1])
                            if len(pc) >= 10:
                                inner = rad <= float(np.percentile(rad, 85)) + 1e-4
                                rc = rc[inner]
                            if len(rc) >= min_cube_pts:
                                frame_samples.append(
                                    FrameColorSample(
                                        frame_index=fi,
                                        view=cname,
                                        rgb=rc,
                                        v_ref=v_ref_f,
                                        wb_gain=wb_gain_f,
                                    )
                                )

                if is_cover_frame:
                    cover_timelines[ci].append((fi, "cover", []))
                    active_cover_pts.append(cxy.reshape(1, 2))
                elif frame_samples and not has_any_high:
                    cover_timelines[ci].append((fi, "cube", frame_samples))
                else:
                    cover_timelines[ci].append((fi, "empty", []))

            # --- Path 2: Forward uncovered cube discovery (for shifted or exec[0]-hidden covers) ---
            # Exclude all currently-covered exec[0] positions AND any high cover points in this frame
            h_min_cov_all = min([c["height_m"] for c in exec_covers_raw] + [h_cover_med])
            for cname, (p, _) in view_fg.items():
                hi_any = p[:, 2] > z_table + 0.72 * h_min_cov_all
                if hi_any.any():
                    active_cover_pts.append(p[hi_any, :2])

            active_centers: list[np.ndarray] = []
            if active_cover_pts:
                act_xy = np.concatenate(active_cover_pts, axis=0)
                for cm in cluster_xy_2d(act_xy, radius_m=max(0.015, 0.20 * h_cover_med)):
                    if int(cm.sum()) >= 2:
                        active_centers.append(act_xy[cm].mean(axis=0))

            h_cube_min_g = max(table_noise_floor, 0.16 * h_min_cov_all)
            h_cube_max_g = 0.68 * h_min_cov_all
            cover_skirt_clear = max(0.052, 0.74 * h_cover_med)

            cube_pts_l: list[np.ndarray] = []
            cube_rgb_l: list[np.ndarray] = []
            cube_view_l: list[np.ndarray] = []
            for cname, (p, r) in view_fg.items():
                h_rel = p[:, 2] - z_table
                mc = (h_rel > h_cube_min_g) & (h_rel < h_cube_max_g)
                if not mc.any():
                    continue
                pc = p[mc]
                rc = r[mc]
                if active_centers:
                    keep_c = np.ones(len(pc), dtype=bool)
                    for ac in active_centers:
                        keep_c &= np.hypot(pc[:, 0] - ac[0], pc[:, 1] - ac[1]) > cover_skirt_clear
                    pc, rc = pc[keep_c], rc[keep_c]
                if len(pc):
                    cube_pts_l.append(pc)
                    cube_rgb_l.append(rc)
                    cube_view_l.append(np.full(len(pc), 0 if cname == "front" else 1, dtype=np.int8))

            if cube_pts_l:
                all_cp = np.concatenate(cube_pts_l, axis=0)
                all_cr = np.concatenate(cube_rgb_l, axis=0)
                all_cv = np.concatenate(cube_view_l, axis=0)
                for cm in cluster_xy_2d(all_cp[:, :2], radius_m=max(0.016, 0.25 * h_cover_med)):
                    if int(cm.sum()) < max(6, min_cube_pts):
                        continue
                    pc = all_cp[cm]
                    # Reject diffuse tabletop depth-noise speckles: require genuine raised solid top surface
                    if float(np.median(pc[:, 2] - z_table)) < max(table_noise_floor + 0.004, 0.22 * h_min_cov_all):
                        continue
                    rc = all_cr[cm]
                    vc = all_cv[cm]
                    xy_c = pc[:, :2].mean(axis=0)
                    matched_tr = None
                    best_d = max(0.030, 0.45 * h_cover_med)
                    for tr in forward_tracks:
                        d = float(np.linalg.norm(tr["xy"] - xy_c))
                        if d < best_d:
                            best_d = d
                            matched_tr = tr
                    if matched_tr is None:
                        matched_tr = {
                            "xy": xy_c.copy(),
                            "xy_list": [xy_c.copy()],
                            "frames": [],
                            "samples": [],
                        }
                        forward_tracks.append(matched_tr)
                    else:
                        matched_tr["xy_list"].append(xy_c.copy())
                        matched_tr["xy"] = np.mean(matched_tr["xy_list"], axis=0)
                    matched_tr["frames"].append(fi)
                    for vid, cname in ((0, "front"), (1, "wrist")):
                        vm = vc == vid
                        if int(vm.sum()) >= min_cube_pts:
                            matched_tr["samples"].append(
                                FrameColorSample(
                                    frame_index=fi,
                                    view=cname,
                                    rgb=rc[vm],
                                    v_ref=v_ref_f,
                                    wb_gain=wb_gain_f,
                                )
                            )

    # 4. Extract clean pre-cover cube samples via BACKWARD permanent-cover plateau detection
    anchored_samples: list[list[FrameColorSample]] = [[] for _ in range(n_cov)]
    cover_appear: list[int | None] = [None] * n_cov
    cube_frame_bounds: list[list[int]] = [[] for _ in range(n_cov)]
    n_demo_total = len(demo_frames)

    for ci in range(n_cov):
        tl = cover_timelines[ci]
        if not tl:
            continue
        # Scan backward from end of demo to locate the start of the final permanent cover plateau
        t_cover_final: int | None = None
        if any(st == "cover" for _, st, _ in tl[-max(3, min(8, len(tl))) :]):
            # Walk backward while in "cover" state (allowing at most 1 single-frame dropout)
            idx_k = len(tl) - 1
            while idx_k >= 0 and tl[idx_k][1] != "cover":
                idx_k -= 1
            dropouts = 0
            start_k = idx_k
            while idx_k >= 0:
                if tl[idx_k][1] == "cover":
                    start_k = idx_k
                    dropouts = 0
                else:
                    dropouts += 1
                    if dropouts > 1:
                        break
                idx_k -= 1
            if start_k >= 0:
                t_cover_final = tl[start_k][0]
        cover_appear[ci] = t_cover_final

        # Collect clean cube frames strictly before t_cover_final (always trimming <=2 transition frames!)
        cutoff = (t_cover_final - 2) if t_cover_final is not None else (n_demo_total + 1)
        clean_cube_entries = [
            (fi, smps) for (fi, st, smps) in tl if st == "cube" and fi <= cutoff and smps
        ]
        # Require sustained cube evidence (>=2 frames, or >=1 high-pixel frame on ultra-short demos)
        min_req_frames = 2 if n_demo_total >= 8 else 1
        if len(clean_cube_entries) >= min_req_frames:
            for fi, smps in clean_cube_entries:
                anchored_samples[ci].extend(smps)
                cube_frame_bounds[ci].append(fi)
        elif len(clean_cube_entries) == 1 and sum(len(s.rgb) for s in clean_cube_entries[0][1]) >= 25:
            fi, smps = clean_cube_entries[0]
            anchored_samples[ci].extend(smps)
            cube_frame_bounds[ci].append(fi)

    # 5. Merge Path 2 forward tracks for shifted or exec[0]-hidden covers
    min_tr_frames = 2 if n_demo_total >= 8 else 1
    valid_tracks = [
        tr for tr in forward_tracks if len(set(tr["frames"])) >= min_tr_frames and len(tr["samples"]) >= min_tr_frames
    ]
    track_used = [False] * len(valid_tracks)
    for ci, cfit in enumerate(exec_covers_raw):
        if anchored_samples[ci]:
            for ti, tr in enumerate(valid_tracks):
                if float(np.linalg.norm(tr["xy"] - cfit["xy"])) < max(0.045, 0.65 * cfit["height_m"]):
                    track_used[ti] = True

    empty_cover_indices = [ci for ci in range(n_cov) if not anchored_samples[ci]]
    if empty_cover_indices:
        pairs: list[tuple[float, int, int]] = []
        for ci in empty_cover_indices:
            max_shift = max(0.060, 0.85 * exec_covers_raw[ci]["height_m"])
            for ti, tr in enumerate(valid_tracks):
                if track_used[ti]:
                    continue
                d = float(np.linalg.norm(tr["xy"] - exec_covers_raw[ci]["xy"]))
                if d < max_shift:
                    pairs.append((d, ci, ti))
        pairs.sort(key=lambda t: t[0])
        matched_empty: set[int] = set()
        for _, ci, ti in pairs:
            if ci in matched_empty or track_used[ti]:
                continue
            anchored_samples[ci] = list(valid_tracks[ti]["samples"])
            cube_frame_bounds[ci] = list(valid_tracks[ti]["frames"])
            matched_empty.add(ci)
            track_used[ti] = True

    records: list[CoverRecord] = []
    for ci, cfit in enumerate(exec_covers_raw):
        color_est = classify_cube_observations(anchored_samples[ci])
        fbounds = (min(cube_frame_bounds[ci]), max(cube_frame_bounds[ci])) if cube_frame_bounds[ci] else None
        records.append(
            CoverRecord(
                cover_id=len(records),
                xy=np.asarray(cfit["xy"], dtype=float),
                top_z=float(cfit["top_z"]),
                height_m=float(cfit["height_m"]),
                cap_wh=tuple(cfit["cap_wh"]),
                yaw_rad=float(cfit["yaw_rad"]),
                shoulder_z=float(cfit["shoulder_z"]),
                boss_height_m=float(cfit["boss_height_m"]),
                color_est=color_est,
                cover_views=tuple(cfit["views"]),
                needs_live_discovery=False,
                cube_frames=fbounds,
                cover_appear_frame=cover_appear[ci],
            )
        )

    # Preserve any forward track completely outside exec[0] FOV for live hover discovery
    for ti, tr in enumerate(valid_tracks):
        if track_used[ti]:
            continue
        if len(set(tr["frames"])) < max(3, min_tr_frames):
            continue
        total_tr_px = sum(len(s.rgb) for s in tr["samples"])
        if total_tr_px < 25:
            continue
        if any(float(np.linalg.norm(tr["xy"] - r.xy)) < max(0.055, 0.75 * h_cover_med) for r in records):
            continue
        color_est = classify_cube_observations(tr["samples"])
        if color_est.color in ("empty", "unknown"):
            continue
        records.append(
            CoverRecord(
                cover_id=len(records),
                xy=np.asarray(tr["xy"], dtype=float),
                top_z=float(z_table + h_cover_med),
                height_m=float(h_cover_med),
                cap_wh=(0.04, 0.04),
                yaw_rad=0.0,
                shoulder_z=float(z_table + 0.72 * h_cover_med),
                boss_height_m=float(0.28 * h_cover_med),
                color_est=color_est,
                cover_views=(),
                needs_live_discovery=True,
                cube_frames=(min(tr["frames"]), max(tr["frames"])),
                cover_appear_frame=None,
            )
        )

    return SceneMemory(
        z_table=float(z_table),
        support_bounds_xy=bounds_xy,
        cover_height_m=float(h_cover_med),
        obstacles=tuple(obstacles),
        covers=tuple(records),
        v_ref_exec0=float(v_ref_exec0),
    )
