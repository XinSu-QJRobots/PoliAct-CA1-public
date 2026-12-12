"""Demonstration route parsing, planar transfer, pillar-clearance shaping, and 6-DoF yaw/lift planning."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from poliact.contracts import NeedObservation, Observation
from poliact.perception.geometry import backproject, unit

from .scene import Pillar, SceneLayout, SceneRegistration
from .tool import HandCollisionModel, ToolModel, compute_base_rotation


@dataclass
class DemoRoute:
    xy_ep: np.ndarray              # (N, 2) resampled active drawing path of visible stick endpoint
    z_draw_ep: float               # median visible-endpoint world Z during active drawing
    z_first_contact_ep: float | None
    demo_nominal_rot: Rotation     # SO(3) mean TCP rotation during drawing (branch-cut free!)
    start_idx: int
    end_idx: int


@dataclass
class PlannedAction:
    kind: str                      # "draw" | "lift_turn"
    endpoint_xy: np.ndarray        # (2,)
    yaw_world: float               # target world yaw
    lift_z_ep: float | None = None # for lift_turn: endpoint world Z to clear pillars
    yaw_from: float | None = None  # for lift_turn: starting yaw
    delta_yaw: float | None = None # for lift_turn: preferred signed rotation (respects Panda j7 range)


@dataclass
class ExecutionPlan:
    actions: list[PlannedAction]
    xy_path: np.ndarray            # (M, 2) shaped execution endpoint XY path
    z_draw_ep_nom: float           # nominal endpoint world Z for drawing
    base_rot: Rotation
    uses_yaw_avoidance: bool
    is_symmetric_pi: bool          # True when hand footprint is 180-deg symmetric (allows ±pi j7 unwind)
    lift_turn_count: int
    min_3d_clearance_m: float


def detect_tabletop_contact_pixels(
    baseline_obs: Observation,
    obs: Observation,
    *,
    plane_c: np.ndarray | None = None,
    plane_n: np.ndarray | None = None,
    focus_xy: np.ndarray | None = None,
    focus_radius_m: float = 0.08,
    camera_name: str = "front",
) -> int:
    """Count surface-grounded pixels near focus_xy whose color/brightness jumped (shadow-immune & color-agnostic).

    Rejects pure darkening (arm shadows: dL < -8 with small chroma shift dAB < 14) and strictly requires
    surface-depth grounding (|d - d0| < 0.010 m and height < 0.026 m) so midair sticks cannot false-trigger.
    """
    cam0 = baseline_obs.cameras.get(camera_name)
    cam = obs.cameras.get(camera_name)
    if cam0 is None or cam is None:
        return 0
    d0 = cam0.depth_m
    d = cam.depth_m
    on_tbl = np.isfinite(d) & np.isfinite(d0) & (d > 0.05) & (np.abs(d - d0) < 0.010)
    if not np.any(on_tbl):
        return 0

    lab0 = cv2.cvtColor(cam0.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab = cv2.cvtColor(cam.rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    dl = lab[:, :, 0] - lab0[:, :, 0]
    dab = np.linalg.norm(lab[:, :, 1:] - lab0[:, :, 1:], axis=2)
    # Shadow-immune change score: keep chroma jumps (any hue activation!) and positive brightening (white trails!),
    # while suppressing pure darkening (arm shadows over the tabletop)
    de = np.hypot(np.maximum(dl, 0.0), dab)

    tbl_de = de[on_tbl]
    med_de = float(np.median(tbl_de))
    mad_de = float(1.4826 * np.median(np.abs(tbl_de - med_de)))
    thresh = max(20.0, med_de + 5.0 * max(mad_de, 2.0))
    changed = on_tbl & (de > thresh)
    if not np.any(changed):
        return 0

    pts, _ = backproject(cam, changed)
    if len(pts) == 0:
        return 0
    keep = np.ones(len(pts), dtype=bool)
    if plane_c is not None and plane_n is not None:
        h = (pts - plane_c[None, :]) @ plane_n
        keep &= (h > -0.012) & (h < 0.026)
    if focus_xy is not None:
        keep &= np.linalg.norm(pts[:, :2] - focus_xy[None, :], axis=1) <= focus_radius_m
    return int(keep.sum())


def detect_wrist_dot_activation(
    baseline_obs: Observation,
    obs: Observation,
    *,
    plane_c: np.ndarray,
    plane_n: np.ndarray,
    focus_xy: np.ndarray,
    focus_radius_m: float = 0.036,
    tool_endpoint_tcp: np.ndarray | None = None,
    tool_top_tcp: np.ndarray | None = None,
    tool_radius_m: float = 0.008,
    cell_m: float = 0.0025,
) -> int:
    """Detect genuine tabletop color/brightness CHANGE in wrist view via baseline-subtracted world-XY grid.

    Projects both baseline_obs and obs onto identical physical world-XY tabletop cells (strictly grounded
    within h in [-0.008, +0.016] m with 3D stick-cylinder masking). Completely invariant to camera zoom/motion,
    static colored unlit dots, nearby colored pillar bases, shadows, and descending colored sticks in midair.
    Returns count of physical 2.5mm x 2.5mm tabletop cells whose CIELAB change exceeded adaptive threshold.
    """
    cam0 = baseline_obs.cameras.get("wrist")
    cam = obs.cameras.get("wrist")
    if cam0 is None or cam is None:
        return 0

    def _grid_lab(frame: Observation, cam_obj: Any) -> tuple[np.ndarray, np.ndarray]:
        pts, uv = backproject(cam_obj)
        n_g = max(4, int(np.ceil(2.0 * focus_radius_m / cell_m)))
        grid_sum = np.zeros((n_g, n_g, 3), dtype=np.float32)
        grid_cnt = np.zeros((n_g, n_g), dtype=np.int32)
        if len(pts) == 0:
            return grid_sum, grid_cnt
        h = (pts - plane_c[None, :]) @ plane_n
        rel_xy = pts[:, :2] - focus_xy[None, :]
        keep = (h > -0.008) & (h < 0.024) & (np.linalg.norm(rel_xy, axis=1) < focus_radius_m)
        if int(keep.sum()) < 10:
            return grid_sum, grid_cnt
        pts_k, uv_k, rel_k = pts[keep], uv[keep], rel_xy[keep]

        # Mask out the descending robot stick cylinder in 3D TCP frame so colored sticks never false-trigger!
        if tool_endpoint_tcp is not None and tool_top_tcp is not None:
            rot = Rotation.from_euler("xyz", frame.tcp[3:6]).as_matrix()
            pts_tcp = (pts_k - frame.tcp[:3][None, :]) @ rot
            ep_t = np.asarray(tool_endpoint_tcp, float)
            top_t = np.asarray(tool_top_tcp, float)
            seg = ep_t - top_t
            seg_len2 = float(np.dot(seg, seg)) + 1e-9
            t_proj = np.clip(((pts_tcp - top_t[None, :]) @ seg) / seg_len2, -0.3, 1.3)
            closest = top_t[None, :] + t_proj[:, None] * seg[None, :]
            not_stick = np.linalg.norm(pts_tcp - closest, axis=1) > (tool_radius_m + 0.014)
            pts_k, uv_k, rel_k = pts_k[not_stick], uv_k[not_stick], rel_k[not_stick]
            if len(pts_k) < 10:
                return grid_sum, grid_cnt

        rgb = cam_obj.rgb[uv_k[:, 1], uv_k[:, 0]].reshape(-1, 1, 3)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32).reshape(-1, 3)
        ix = np.floor((rel_k[:, 0] + focus_radius_m) / cell_m).astype(np.int32)
        iy = np.floor((rel_k[:, 1] + focus_radius_m) / cell_m).astype(np.int32)
        valid = (ix >= 0) & (ix < n_g) & (iy >= 0) & (iy < n_g)
        ix, iy, lab = ix[valid], iy[valid], lab[valid]
        np.add.at(grid_sum, (iy, ix), lab)
        np.add.at(grid_cnt, (iy, ix), 1)
        return grid_sum, grid_cnt

    sum0, cnt0 = _grid_lab(baseline_obs, cam0)
    sum1, cnt1 = _grid_lab(obs, cam)
    valid0 = cnt0 > 0
    valid1 = cnt1 > 0
    if int((valid0 & valid1).sum()) < 16:
        return 0
    lab0_grid = np.zeros_like(sum0)
    lab1_grid = np.zeros_like(sum1)
    lab0_grid[valid0] = sum0[valid0] / cnt0[valid0, None]
    lab1_grid[valid1] = sum1[valid1] / cnt1[valid1, None]

    # 3x3 neighborhood min-difference on the world-XY grid:
    # Eliminates 100% of sub-cell quantization / zoom edge-shift artifacts on static high-contrast patterns
    # (concentric dot rings, static colored dots, wood grain), while preserving true activation (dot/trail)!
    n_g = sum0.shape[0]
    min_de = np.full((n_g, n_g), np.inf, dtype=np.float32)
    for dy in (-1, 0, 1):
        y0_s = max(0, -dy)
        y0_e = min(n_g, n_g - dy)
        y1_s = max(0, dy)
        y1_e = min(n_g, n_g + dy)
        for dx in (-1, 0, 1):
            x0_s = max(0, -dx)
            x0_e = min(n_g, n_g - dx)
            x1_s = max(0, dx)
            x1_e = min(n_g, n_g + dx)
            m_pair = valid0[y0_s:y0_e, x0_s:x0_e] & valid1[y1_s:y1_e, x1_s:x1_e]
            if not np.any(m_pair):
                continue
            l0_sub = lab0_grid[y0_s:y0_e, x0_s:x0_e]
            l1_sub = lab1_grid[y1_s:y1_e, x1_s:x1_e]
            dl = l1_sub[:, :, 0] - l0_sub[:, :, 0]
            dab = np.linalg.norm(l1_sub[:, :, 1:] - l0_sub[:, :, 1:], axis=2)
            # Shadow-immune differential score: brightening + chromatic shift, rejecting pure darkening
            de_pair = np.hypot(np.maximum(dl, 0.0), dab)
            cur = min_de[y1_s:y1_e, x1_s:x1_e]
            min_de[y1_s:y1_e, x1_s:x1_e] = np.where(m_pair, np.minimum(cur, de_pair), cur)

    finite = np.isfinite(min_de)
    if int(finite.sum()) < 16:
        return 0
    de_vals = min_de[finite]
    med_de = float(np.median(de_vals))
    mad_de = float(1.4826 * np.median(np.abs(de_vals - med_de)))
    thresh = max(22.0, med_de + 5.0 * max(mad_de, 2.0))
    return int(np.sum(de_vals > thresh))


def _resample_polyline(xy: np.ndarray, step_m: float = 0.005) -> np.ndarray:
    """Clean micro-dwells and resample a 2D curve at uniform arc-length intervals."""
    if len(xy) < 2:
        return xy.copy()
    cleaned = [xy[0]]
    for pt in xy[1:]:
        if float(np.linalg.norm(pt - cleaned[-1])) >= 0.0015:
            cleaned.append(pt)
    if float(np.linalg.norm(xy[-1] - cleaned[-1])) > 1e-4:
        cleaned.append(xy[-1])
    arr = np.asarray(cleaned, float)
    if len(arr) < 2:
        return arr
    seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    total = float(cum[-1])
    if total < step_m:
        return arr
    n_out = max(2, int(np.ceil(total / step_m)) + 1)
    s_grid = np.linspace(0.0, total, n_out)
    return np.c_[np.interp(s_grid, cum, arr[:, 0]), np.interp(s_grid, cum, arr[:, 1])]


def extract_demo_route(
    demo_frames: list[Observation],
    demo_tool: ToolModel,
    demo_scene: SceneLayout,
) -> DemoRoute:
    """Extract the full curved 2D drawing route and branch-cut-free SO(3) nominal rotation from demo frames."""
    if len(demo_frames) < 5:
        raise NeedObservation("Too few demonstration frames to extract route")

    f0 = demo_frames[0]
    ep_xyz = np.zeros((len(demo_frames), 3), dtype=float)
    rots: list[Rotation] = []
    for i, f in enumerate(demo_frames):
        rot = Rotation.from_euler("xyz", f.tcp[3:6])
        rots.append(rot)
        ep_xyz[i] = f.tcp[:3] + rot.apply(demo_tool.endpoint_tcp)

    zs = ep_xyz[:, 2]
    z_q10 = float(np.quantile(zs, 0.10))
    low_mask = zs < z_q10 + 0.015
    if int(low_mask.sum()) < 5:
        raise NeedObservation("Demonstration never descended to a drawing plateau")
    z_draw = float(np.median(zs[low_mask]))
    low_ids = np.flatnonzero(zs < z_draw + 0.015)
    start_kin = int(low_ids[0])
    end_kin = int(low_ids[-1])

    # Confirm initial visual tabletop contact during descent (surface-grounded & color-agnostic)
    first_vis_idx: int | None = None
    z_first_contact: float | None = None
    scan_end = min(len(demo_frames), start_kin + max(40, len(demo_frames) // 5))
    for i in range(max(1, start_kin - 25), scan_end):
        if zs[i] > z_draw + 0.030:
            continue
        n_chg = detect_tabletop_contact_pixels(
            f0,
            demo_frames[i],
            plane_c=demo_scene.plane_c,
            plane_n=demo_scene.plane_n,
            focus_xy=ep_xyz[i, :2],
            focus_radius_m=0.08,
        )
        if n_chg >= 8:
            first_vis_idx = i
            z_first_contact = float(zs[i])
            break

    start_idx = start_kin
    if first_vis_idx is not None:
        if first_vis_idx > start_kin and zs[first_vis_idx] < z_draw + 0.015:
            if float(np.max(zs[start_kin : first_vis_idx + 1])) > z_draw + 0.04:
                start_idx = first_vis_idx
        elif first_vis_idx < start_kin:
            start_idx = first_vis_idx

    active_xy = []
    for i in range(start_idx, end_kin + 1):
        if zs[i] <= z_draw + 0.020:
            active_xy.append(ep_xyz[i, :2])
        elif active_xy and float(np.linalg.norm(ep_xyz[i, :2] - active_xy[-1])) < 0.015:
            active_xy.append(ep_xyz[i, :2])

    if len(active_xy) < 3:
        raise NeedObservation("Active drawing trajectory too short")

    xy_arr = np.asarray(active_xy, float)
    # Trim initial diagonal approach edge onto the start dot so touchdown lands cleanly on the start dot
    if demo_scene.dots:
        dot_xys = np.array([d.xy for d in demo_scene.dots], float)
        d0 = np.linalg.norm(dot_xys - xy_arr[0], axis=1)
        j_start = int(np.argmin(d0))
        if d0[j_start] < 0.032:
            cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy_arr, axis=0), axis=1))]
            win = np.flatnonzero(cum <= 0.035)
            if len(win) > 1:
                best_k = int(win[int(np.argmin(np.linalg.norm(xy_arr[win] - dot_xys[j_start], axis=1)))])
                if best_k > 0 and float(np.linalg.norm(xy_arr[best_k] - dot_xys[j_start])) < d0[j_start] - 0.002:
                    xy_arr = xy_arr[best_k:]

    xy_resampled = _resample_polyline(xy_arr, step_m=0.005)
    # Branch-cut-free SO(3) mean rotation during initial drawing plateau (immune to ±pi Euler discontinuity!)
    sample_ids = low_ids[: max(5, min(30, len(low_ids)))]
    nom_rot = Rotation.concatenate([rots[int(i)] for i in sample_ids]).mean()

    return DemoRoute(
        xy_ep=xy_resampled,
        z_draw_ep=z_draw,
        z_first_contact_ep=z_first_contact,
        demo_nominal_rot=nom_rot,
        start_idx=start_idx,
        end_idx=end_kin,
    )


def pillar_box_signed_dist_and_grad(pt_xy: np.ndarray, p: Pillar) -> tuple[float, np.ndarray]:
    """Signed distance from 2D point to oriented pillar box + outward unit normal."""
    rel = pt_xy - p.xy
    pu = float(rel @ p.u_axis)
    pv = float(rel @ p.v_axis)
    du = abs(pu) - p.half_u
    dv = abs(pv) - p.half_v
    if du <= 0.0 and dv <= 0.0:
        if du > dv:
            sign = 1.0 if pu >= 0 else -1.0
            return du, sign * p.u_axis
        sign = 1.0 if pv >= 0 else -1.0
        return dv, sign * p.v_axis
    gu = (1.0 if pu >= 0 else -1.0) * max(du, 0.0)
    gv = (1.0 if pv >= 0 else -1.0) * max(dv, 0.0)
    dist = float(np.hypot(gu, gv))
    grad = (gu * p.u_axis + gv * p.v_axis) / max(dist, 1e-9)
    return dist, grad


_pillar_box_signed_dist_and_grad = pillar_box_signed_dist_and_grad


def reroute_local_segment(
    actions: list[PlannedAction],
    start_idx: int,
    live_pillars: list[Pillar],
    z_draw_ep: float,
    base_rot: Rotation,
    exec_tool: ToolModel,
    hand_model: HandCollisionModel,
    uses_yaw_avoidance: bool,
    *,
    horizon: int = 30,
    live_yaw_flip: float = 0.0,
) -> None:
    """In-place reshape of the next continuous draw segment around relocated live pillars.

    Unpins blocked endpoints, disables near-dot push tapering so head-on u-axis relocations clear cleanly,
    and checks live 3D hand height against live_pillars even if static pillars originally did not need yaw avoidance.
    """
    end_idx = start_idx
    while end_idx < min(len(actions), start_idx + horizon) and actions[end_idx].kind == "draw":
        end_idx += 1
    if end_idx - start_idx < 1:
        return
    xy_seg = np.array([a.endpoint_xy for a in actions[start_idx:end_idx]], float)
    # Always enable 3D hand check if hand dips below ANY live pillar (even if uses_yaw_avoidance started False!)
    hand_dips_live = False
    if live_pillars:
        max_top_z = max(p.top_z for p in live_pillars)
        hw0 = hand_model.hand_world_points(np.array([xy_seg[0, 0], xy_seg[0, 1], z_draw_ep]), 0.0, base_rot, exec_tool)
        hand_dips_live = float(np.min(hw0[:, 2])) < (max_top_z + 0.012)
    check_3d = bool(uses_yaw_avoidance or hand_dips_live)

    shaped = _shape_path_clearance(
        xy_seg,
        live_pillars,
        exec_tool.radius_m + 0.018,
        z_draw_ep=z_draw_ep,
        base_rot=base_rot,
        exec_tool=exec_tool,
        hand_model=hand_model,
        target_hand_clr_m=0.020,
        use_3d_hand_check=check_3d,
        pin_ends=False,
        taper_near_dots=False,
        n_iters=8,
    )
    for k, ai in enumerate(range(start_idx, end_idx)):
        actions[ai].endpoint_xy = shaped[k].copy()
        if check_3d:
            prev_y = _wrap_angle((actions[ai - 1].yaw_world if ai > 0 else actions[ai].yaw_world) + live_yaw_flip)
            cur_y = _wrap_angle(actions[ai].yaw_world + live_yaw_flip)
            c_cur = hand_model.min_clearance(np.r_[shaped[k], z_draw_ep], cur_y, base_rot, exec_tool, live_pillars)
            if c_cur < 0.015:
                best_y, best_c = cur_y, c_cur
                # Search local continuous neighborhood first, widening to full 360 if needed
                for span, n_s in ((np.radians(45.0), 19), (np.pi, 36)):
                    for dy in np.linspace(-span, span, n_s):
                        cand_y = _wrap_angle(prev_y + float(dy))
                        cc = hand_model.min_clearance(np.r_[shaped[k], z_draw_ep], cand_y, base_rot, exec_tool, live_pillars)
                        if cc > best_c:
                            best_c, best_y = cc, cand_y
                    if best_c >= 0.015:
                        break
                actions[ai].yaw_world = _wrap_angle(best_y - live_yaw_flip)


def _shape_path_clearance(
    xy_path: np.ndarray,
    pillars: list[Pillar],
    min_stick_clearance_m: float,
    *,
    z_draw_ep: float,
    base_rot: Rotation,
    exec_tool: ToolModel,
    hand_model: HandCollisionModel,
    target_hand_clr_m: float = 0.020,
    use_3d_hand_check: bool = False,
    pin_ends: bool = True,
    taper_near_dots: bool = True,
    n_iters: int = 4,
) -> np.ndarray:
    """Smoothly inflate ONLY curve points whose actual stick or 3D-hand clearance falls below target."""
    if not pillars or len(xy_path) == 0:
        return xy_path.copy()
    pts = xy_path.copy()
    probe_angles = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    i_start = 1 if (pin_ends and len(pts) >= 3) else 0
    i_end = (len(pts) - 1) if (pin_ends and len(pts) >= 3) else len(pts)
    for _ in range(n_iters):
        shifts = np.zeros_like(pts)
        best_hand_clr = (
            np.max(_clearance_table(pts, z_draw_ep, probe_angles, pillars, base_rot, exec_tool, hand_model), axis=1)
            if use_3d_hand_check
            else None
        )
        for i in range(i_start, i_end):
            # Nearest pillar and signed distance from stick center to pillar box
            best_sd = 1e9
            best_n = np.zeros(2)
            best_p: Pillar | None = None
            for p in pillars:
                sd, normal = _pillar_box_signed_dist_and_grad(pts[i], p)
                if sd < best_sd:
                    best_sd, best_n, best_p = sd, normal, p
            if best_p is None:
                continue
            push = max(0.0, min_stick_clearance_m - best_sd)
            if best_hand_clr is not None and best_hand_clr[i] < target_hand_clr_m:
                push = max(push, float(target_hand_clr_m - best_hand_clr[i]))
            if push > 1e-4:
                rel = pts[i] - best_p.xy
                pu_s = float(rel @ best_p.u_axis)
                pv_s = float(rel @ best_p.v_axis)
                # Smoothly taper radial push near inter-pillar dots ONLY during static planning when stick itself is clear
                if taper_near_dots and best_sd >= min_stick_clearance_m and abs(pu_s) > best_p.half_u + 0.015:
                    w = float(np.clip(abs(pv_s) / 0.030, 0.0, 1.0))
                else:
                    w = 1.0
                # If pushing head-on along ±u with pv≈0 during un-tapered rerouting, add gentle lateral bypass bias
                dir_n = best_n
                if (not taper_near_dots) and abs(pv_s) < 0.012 and abs(float(best_n @ best_p.u_axis)) > 0.85:
                    # Pick the ±v side matching the segment's mean offset from this pillar (or +v deterministically)
                    seg_pv = float(np.mean((pts - best_p.xy[None, :]) @ best_p.v_axis))
                    v_sign = 1.0 if seg_pv >= 0.0 else -1.0
                    dir_n = unit(best_n + 0.45 * v_sign * best_p.v_axis)
                shifts[i] = dir_n * push * w
        if float(np.max(np.linalg.norm(shifts, axis=1))) < 1e-4:
            break
        if len(pts) >= 9:
            k = np.array([0.06, 0.12, 0.20, 0.24, 0.20, 0.12, 0.06])
            sx = np.convolve(np.pad(shifts[:, 0], 3, mode="edge"), k, mode="valid")
            sy = np.convolve(np.pad(shifts[:, 1], 3, mode="edge"), k, mode="valid")
            shifts = np.c_[sx, sy]
            if pin_ends:
                shifts[0] = 0.0
                shifts[-1] = 0.0
        pts = pts + shifts
    return pts


def _wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def _wrap_mod_pi(a: float) -> float:
    """Signed angular difference modulo pi in [-pi/2, +pi/2)."""
    return float((a + 0.5 * np.pi) % np.pi - 0.5 * np.pi)


def _clearance_table(
    xy_path: np.ndarray,
    z_draw_ep: float,
    angles: np.ndarray,
    pillars: list[Pillar],
    base_rot: Rotation,
    exec_tool: ToolModel,
    hand_model: HandCollisionModel,
    z_margin_m: float = 0.012,
) -> np.ndarray:
    """Vectorized (N, K) 3D hand-to-pillar clearance matrix over yaw angles."""
    n = len(xy_path)
    k = len(angles)
    if not pillars:
        return np.ones((n, k), dtype=float)
    base_m = base_rot.as_matrix()
    hand_base = hand_model.hand_pts_tcp @ base_m.T
    ep_base = base_m @ exec_tool.endpoint_tcp
    rel_base = hand_base - ep_base[None, :]
    hand_z = z_draw_ep + rel_base[:, 2]

    c = np.cos(angles)
    s = np.sin(angles)
    rx = c[:, None] * rel_base[None, :, 0] - s[:, None] * rel_base[None, :, 1]
    ry = s[:, None] * rel_base[None, :, 0] + c[:, None] * rel_base[None, :, 1]

    clr = np.ones((n, k), dtype=float)
    for p in pillars:
        low = hand_z < (p.top_z + z_margin_m)
        if not np.any(low):
            continue
        ox = rx[:, low]
        oy = ry[:, low]
        ou = ox * p.u_axis[0] + oy * p.u_axis[1]
        ov = ox * p.v_axis[0] + oy * p.v_axis[1]
        dxy = xy_path - p.xy[None, :]
        pu = dxy @ p.u_axis
        pv = dxy @ p.v_axis
        for i0 in range(0, n, 64):
            i1 = min(n, i0 + 64)
            du = np.abs(pu[i0:i1, None, None] + ou[None, :, :]) - p.half_u
            dv = np.abs(pv[i0:i1, None, None] + ov[None, :, :]) - p.half_v
            outside = np.hypot(np.maximum(du, 0.0), np.maximum(dv, 0.0))
            inside = np.minimum(np.maximum(du, dv), 0.0)
            sd_min = np.min(outside + inside, axis=2)
            clr[i0:i1] = np.minimum(clr[i0:i1], sd_min)
    return clr


def _plan_dp_yaw_and_lifts(
    xy_shaped: np.ndarray,
    z_draw_ep: float,
    pillars: list[Pillar],
    base_rot: Rotation,
    exec_tool: ToolModel,
    hand_model: HandCollisionModel,
    *,
    init_j7_rad: float = 0.785,
) -> tuple[list[PlannedAction], bool, int, float]:
    """Globally optimal 3D-clearance yaw trajectory via Viterbi DP + physically feasible j7-unwind lift-turns."""
    n = len(xy_shaped)
    k_full = 72
    angles_full = np.linspace(0.0, 2.0 * np.pi, k_full, endpoint=False)
    clr_full = _clearance_table(xy_shaped, z_draw_ep, angles_full, pillars, base_rot, exec_tool, hand_model)
    half = k_full // 2
    sym_diff = float(np.max(np.abs(clr_full[:, :half] - clr_full[:, half:])))
    is_symmetric_pi = sym_diff < 0.004

    if is_symmetric_pi:
        k_bins = half
        angles = angles_full[:half]
        clr_mat = clr_full[:, :half]
        wrap_fn = _wrap_mod_pi
        diff = np.abs(((angles[:, None] - angles[None, :] + 0.5 * np.pi) % np.pi) - 0.5 * np.pi)
    else:
        k_bins = k_full
        angles = angles_full
        clr_mat = clr_full
        wrap_fn = _wrap_angle
        diff = np.abs(((angles[:, None] - angles[None, :] + np.pi) % (2.0 * np.pi)) - np.pi)

    unary = np.where(
        clr_mat < 0.016,
        200.0 * (0.016 - clr_mat) ** 2 + 8.0 * np.maximum(0.0, 0.016 - clr_mat) * 100.0,
        0.0,
    ) + 2.0 * np.maximum(0.0, 0.035 - clr_mat) * 10.0

    max_cont = np.radians(18.0)
    lift_cost = 6.0
    trans = np.where(diff <= max_cont, 4.0 * (diff ** 2), lift_cost + 0.5 * diff)

    dp = np.zeros((n, k_bins), dtype=float)
    back = np.zeros((n, k_bins), dtype=np.int32)
    dp[0] = unary[0]
    for i in range(1, n):
        scores = dp[i - 1, :, None] + trans
        best_prev = np.argmin(scores, axis=0)
        back[i] = best_prev
        dp[i] = scores[best_prev, np.arange(k_bins)] + unary[i]

    idx_seq = np.zeros(n, dtype=np.int32)
    idx_seq[-1] = int(np.argmin(dp[-1]))
    for i in range(n - 2, -1, -1):
        idx_seq[i] = back[i + 1, idx_seq[i + 1]]
    theta_opt = angles[idx_seq]

    seg_starts = [0]
    for i in range(1, n):
        d = abs(wrap_fn(float(theta_opt[i] - theta_opt[i - 1])))
        if d > np.radians(22.0):
            seg_starts.append(i)
    seg_starts.append(n)

    raw_segments: list[tuple[int, int, np.ndarray]] = []
    for s, e in zip(seg_starts, seg_starts[1:]):
        if e <= s:
            continue
        y = np.zeros(e - s, dtype=float)
        y[0] = float(theta_opt[s])
        for k in range(1, e - s):
            y[k] = y[k - 1] + wrap_fn(float(theta_opt[s + k] - theta_opt[s + k - 1]))
        if len(y) >= 5:
            ker = np.array([0.15, 0.2, 0.3, 0.2, 0.15])
            y_sm = np.convolve(np.pad(y, 2, mode="edge"), ker, mode="valid")
            for k in range(len(y)):
                c_sm = hand_model.min_clearance(np.r_[xy_shaped[s + k], z_draw_ep], float(y_sm[k]), base_rot, exec_tool, pillars)
                if c_sm >= 0.010:
                    y[k] = y_sm[k]
        raw_segments.append((s, e, y))

    # Split long continuous segments (> 230 deg sweep) at path cusps so symmetric sticks can unwind by ±pi cleanly
    max_seg_span = np.radians(230.0)
    segments: list[tuple[int, int, np.ndarray]] = []
    for s, e, y in raw_segments:
        stack = [(s, e, y)]
        while stack:
            cs, ce, cy = stack.pop(0)
            span = float(np.max(cy) - np.min(cy))
            if span <= max_seg_span or (ce - cs) < 12:
                segments.append((cs, ce, cy))
                continue
            best_k = (ce - cs) // 2
            best_score = -1e9
            for k in range(4, (ce - cs) - 4):
                gi = cs + k
                v1 = xy_shaped[gi] - xy_shaped[max(0, gi - 3)]
                v2 = xy_shaped[min(n - 1, gi + 3)] - xy_shaped[gi]
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                cos_t = float((v1 @ v2) / (n1 * n2)) if (n1 > 1e-5 and n2 > 1e-5) else 1.0
                left_span = float(np.max(cy[: k + 1]) - np.min(cy[: k + 1]))
                right_span = float(np.max(cy[k:]) - np.min(cy[k:]))
                bal = -max(left_span, right_span)
                score = (1.0 - cos_t) * 2.5 + bal
                if score > best_score:
                    best_score = score
                    best_k = k
            stack.insert(0, (cs + best_k, ce, cy[best_k:].copy()))
            stack.insert(0, (cs, cs + best_k, cy[:best_k].copy()))

    # Assign physically feasible Panda j7 transitions (respecting hard j7 limit ±2.80 rad < 2*pi!)
    j7_safe = 2.45
    j7_hard = 2.75
    actions: list[PlannedAction] = []
    lift_count = 0
    min_clr = 1.0
    cur_yaw: float | None = None
    cur_j7 = float(init_j7_rad)

    for s, e, y_rel in segments:
        sweep = y_rel - y_rel[0]
        # Candidate target orientations: {0, pi} when 180-deg symmetric; for asymmetric tilted sticks, allow pi ONLY if it preserves clearance
        cand_offsets = [0.0, np.pi] if is_symmetric_pi else [0.0]
        if not is_symmetric_pi:
            flip_clrs = [
                hand_model.min_clearance(np.r_[xy_shaped[s + k], z_draw_ep], float(y_rel[k] + np.pi), base_rot, exec_tool, pillars)
                for k in range(0, len(y_rel), max(1, len(y_rel) // 12))
            ]
            if min(flip_clrs) >= 0.014:
                cand_offsets.append(np.pi)

        best_choice: tuple[float, float, float, bool, float] | None = None  # (cost, y0, delta, needs_lift, next_j7)
        for off in cand_offsets:
            target_y0 = _wrap_angle(float(y_rel[0] + off))
            if cur_yaw is None:
                # At episode start (hovering freely), evaluate feasible initial j7 = init_j7 - delta
                for d_init in (_wrap_angle(target_y0), _wrap_angle(target_y0) + 2.0 * np.pi, _wrap_angle(target_y0) - 2.0 * np.pi):
                    j7_0 = init_j7_rad - d_init
                    if abs(j7_0) > j7_hard:
                        continue
                    j7_traj = j7_0 - sweep
                    peak = float(np.max(np.abs(j7_traj)))
                    if peak > j7_hard + 0.10:
                        continue
                    cost = max(0.0, peak - j7_safe) * 20.0 + float(np.mean(np.abs(j7_traj)))
                    if best_choice is None or cost < best_choice[0]:
                        best_choice = (cost, target_y0, d_init, False, j7_0)
            else:
                d_short = _wrap_angle(target_y0 - cur_yaw)
                d_alt = d_short - 2.0 * np.pi if d_short > 0 else d_short + 2.0 * np.pi
                mid_clr = hand_model.min_clearance(
                    np.r_[xy_shaped[s], z_draw_ep],
                    _wrap_angle(cur_yaw + 0.5 * d_short),
                    base_rot,
                    exec_tool,
                    pillars,
                )
                for d_cand in (d_short, d_alt):
                    j7_start = cur_j7 - d_cand
                    # Reject transitions whose landing j7 exceeds Panda's physical ±2.80 rad range!
                    if abs(j7_start) > j7_hard:
                        continue
                    j7_traj = j7_start - sweep
                    peak = float(np.max(np.abs(j7_traj)))
                    # Continuous (no-lift) only allowed for small d_short with safe mid-clearance
                    can_cont = (d_cand == d_short) and abs(d_short) <= np.radians(28.0) and mid_clr >= 0.008 and peak <= j7_safe
                    # Never execute a futile lift-turn (same yaw & no j7 improvement!)
                    if not can_cont and abs(d_cand) < np.radians(20.0):
                        continue
                    cost = (0.0 if can_cont else 5.0) + max(0.0, peak - j7_safe) * 25.0 + 0.2 * peak + 0.05 * abs(d_cand)
                    if best_choice is None or cost < best_choice[0]:
                        best_choice = (cost, target_y0, d_cand, not can_cont, j7_start)

        if best_choice is None:
            # Ultimate fallback: minimal continuous rotation (never emits a futile lift!)
            target_y0 = _wrap_angle(float(y_rel[0]))
            d_short = 0.0 if cur_yaw is None else _wrap_angle(target_y0 - cur_yaw)
            needs_lift = cur_yaw is not None and abs(d_short) > np.radians(28.0)
            next_j7 = (init_j7_rad - target_y0) if cur_yaw is None else (cur_j7 - d_short)
            best_choice = (0.0, target_y0, d_short, needs_lift, next_j7)

        _, chosen_y0, chosen_delta, needs_lift, next_j7 = best_choice
        seg_y = chosen_y0 + sweep

        if cur_yaw is not None and needs_lift:
            lift_z = hand_model.safe_lift_endpoint_z(xy_shaped[s], base_rot, exec_tool, pillars, z_margin_m=0.014)
            actions.append(
                PlannedAction(
                    kind="lift_turn",
                    endpoint_xy=xy_shaped[s].copy(),
                    yaw_world=_wrap_angle(seg_y[0]),
                    lift_z_ep=lift_z,
                    yaw_from=_wrap_angle(cur_yaw),
                    delta_yaw=float(chosen_delta),
                )
            )
            lift_count += 1
        cur_j7 = float(next_j7)

        for k in range(len(seg_y)):
            idx = s + k
            yk = _wrap_angle(float(seg_y[k]))
            clr = hand_model.min_clearance(np.r_[xy_shaped[idx], z_draw_ep], yk, base_rot, exec_tool, pillars)
            if clr < min_clr:
                min_clr = clr
            actions.append(PlannedAction(kind="draw", endpoint_xy=xy_shaped[idx].copy(), yaw_world=yk))
            if k > 0:
                cur_j7 -= _wrap_angle(yk - float(actions[-2].yaw_world))
        cur_yaw = float(actions[-1].yaw_world)

    return actions, is_symmetric_pi, lift_count, float(min_clr)


def plan_execution_trajectory(
    demo_route: DemoRoute,
    reg: SceneRegistration,
    demo_scene: SceneLayout,
    exec_scene: SceneLayout,
    demo_tool: ToolModel,
    exec_tool: ToolModel,
    hand_model: HandCollisionModel,
    *,
    init_j7_rad: float = 0.785,
) -> ExecutionPlan:
    """Transfer demo curve to execution scene, enforce pillar clearance, and plan 6-DoF yaw & lift-turns."""
    xy_exec = reg.transform_xy(demo_route.xy_ep)
    # Transfer vertical drawing height WITHOUT multiplying by planar scale!
    z_draw_ep_nom = float(demo_route.z_draw_ep + (exec_scene.plane_z - demo_scene.plane_z))
    base_rot = compute_base_rotation(demo_tool, exec_tool, demo_route.demo_nominal_rot)
    pillars = exec_scene.all_pillars

    const_min_clr = 1.0
    for pt in xy_exec:
        c = hand_model.min_clearance(np.array([pt[0], pt[1], z_draw_ep_nom]), 0.0, base_rot, exec_tool, pillars)
        if c < const_min_clr:
            const_min_clr = c

    hand_dips_below = False
    if pillars:
        max_top_z = max(p.top_z for p in pillars)
        hw0 = hand_model.hand_world_points(np.array([xy_exec[0, 0], xy_exec[0, 1], z_draw_ep_nom]), 0.0, base_rot, exec_tool)
        hand_dips_below = float(np.min(hw0[:, 2])) < (max_top_z + 0.012)

    uses_yaw = bool(hand_dips_below and const_min_clr < 0.014)

    # If the final demonstrated point terminates near an execution dot rim (early demo termination on contact),
    # extend smoothly right into that final dot's center so execution never stops a few millimeters short!
    if exec_scene.dots and len(xy_exec) >= 2:
        dot_xys = np.array([d.xy for d in exec_scene.dots], float)
        d_end = np.linalg.norm(dot_xys - xy_exec[-1], axis=1)
        j_end = int(np.argmin(d_end))
        if 0.002 < d_end[j_end] < 0.045:
            # Interpolate smoothly at 5mm spacing into final dot center
            n_ext = max(1, int(np.ceil(float(d_end[j_end]) / 0.005)))
            t_ext = np.linspace(1.0 / n_ext, 1.0, n_ext)[:, None]
            ext = xy_exec[-1][None, :] + t_ext * (dot_xys[j_end] - xy_exec[-1])[None, :]
            xy_exec = np.vstack([xy_exec, ext])

    # Enforce physical stick + 3D-hand clearance conservatively at nominal z_draw_ep_nom (safe both at nominal & high-band live Z!)
    xy_shaped = _shape_path_clearance(
        xy_exec,
        pillars,
        exec_tool.radius_m + 0.018,
        z_draw_ep=z_draw_ep_nom,
        base_rot=base_rot,
        exec_tool=exec_tool,
        hand_model=hand_model,
        target_hand_clr_m=0.020,
        use_3d_hand_check=uses_yaw,
    )

    if not uses_yaw:
        actions = [PlannedAction(kind="draw", endpoint_xy=pt.copy(), yaw_world=0.0) for pt in xy_shaped]
        return ExecutionPlan(
            actions=actions,
            xy_path=xy_shaped,
            z_draw_ep_nom=z_draw_ep_nom,
            base_rot=base_rot,
            uses_yaw_avoidance=False,
            is_symmetric_pi=True,
            lift_turn_count=0,
            min_3d_clearance_m=float(const_min_clr),
        )

    actions, is_sym_pi, lift_count, min_clr = _plan_dp_yaw_and_lifts(
        xy_shaped,
        z_draw_ep_nom,
        pillars,
        base_rot,
        exec_tool,
        hand_model,
        init_j7_rad=init_j7_rad,
    )
    return ExecutionPlan(
        actions=actions,
        xy_path=xy_shaped,
        z_draw_ep_nom=z_draw_ep_nom,
        base_rot=base_rot,
        uses_yaw_avoidance=True,
        is_symmetric_pi=is_sym_pi,
        lift_turn_count=lift_count,
        min_3d_clearance_m=min_clr,
    )
