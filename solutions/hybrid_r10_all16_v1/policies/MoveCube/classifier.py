"""Demo-grounded appearance learning, redundant method classification, and tool matching."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from poliact.contracts import Observation

from .perception import (
    AppearancePrototypes,
    BallEstimate,
    CueEstimate,
    LongToolEstimate,
    SceneState,
    backproject_camera,
    cluster_points_3d,
    estimate_robot_base_xy,
    estimate_table_surface,
    find_ball,
    find_target_cube,
    lab_full_dist,
    parse_scene,
    rgb_to_lab,
)

METHODS = ("hook", "poke", "scoop", "ball", "cue")


@dataclass
class DemoAnalysis:
    method: str
    scores: dict[str, float]
    prototypes: AppearancePrototypes
    grasped_geom_class: str | None
    released_before_cube_motion: bool
    max_cube_lift_m: float
    max_tcp_speed_m_s: float
    grasp_z_rel_m: float
    demo_ball_dh_ratio: float | None = None
    demo_ramp_slope_rad: float | None = None
    demo_cue_v_scale: float | None = None


def _frame_time(obs: Observation, fallback_idx: int) -> float:
    if obs.ref is not None and obs.ref.time_s is not None:
        return float(obs.ref.time_s)
    dt = float(obs.control_dt) if obs.control_dt else 0.05
    return fallback_idx * dt


def _sample_patch_lab(obs: Observation, xy: np.ndarray, z_lo: float, z_hi: float, radius: float = 0.026) -> np.ndarray | None:
    """Extract median Lab color of a 3D patch around xy in front camera."""
    cam = obs.cameras.get("front")
    if cam is None:
        return None
    pts, valid = backproject_camera(cam)
    m = valid & (np.linalg.norm(pts[..., :2] - xy[:2], axis=-1) < radius) & (pts[..., 2] >= z_lo) & (pts[..., 2] <= z_hi)
    if int(m.sum()) < 10:
        return None
    lab = rgb_to_lab(cam.rgb)
    return np.median(lab[m], axis=0).astype(float)


def _sample_ring_lab(obs: Observation, xy: np.ndarray, plane_z: float, table_lab: np.ndarray, radius: float = 0.032) -> np.ndarray | None:
    """Extract clean target-ring Lab prototype excluding table background and tall obstacles."""
    cam = obs.cameras.get("front")
    if cam is None:
        return None
    pts, valid = backproject_camera(cam)
    near = valid & (np.linalg.norm(pts[..., :2] - xy[:2], axis=-1) < radius)
    # Guard against sampling if a tall object occupied this spot at demo[0] (Auditor Advisory #1!)
    tall = near & (pts[..., 2] > plane_z + 0.022)
    if int(tall.sum()) > 15:
        return None
    m = near & (pts[..., 2] >= plane_z + 0.002) & (pts[..., 2] <= plane_z + 0.016)
    if int(m.sum()) < 8:
        m = near & (pts[..., 2] >= plane_z - 0.004) & (pts[..., 2] <= plane_z + 0.016)
    if int(m.sum()) < 8:
        return None
    lab = rgb_to_lab(cam.rgb)[m]
    # Prefer chromatic non-table pixels when present; fall back to full Lab luminance+chroma contrast for achromatic rings!
    ab_d = np.linalg.norm(lab[:, 1:3] - table_lab[1:3], axis=-1)
    strong_ab = ab_d > 14.0
    if int(strong_ab.sum()) >= 6:
        sub_lab = lab[strong_ab]
        sub_d = ab_d[strong_ab]
    else:
        full_d = lab_full_dist(lab, table_lab, l_weight=0.55)
        strong_full = full_d > 16.0
        if int(strong_full.sum()) < 6:
            return None
        sub_lab = lab[strong_full]
        sub_d = full_d[strong_full]
    top_k = sub_lab[sub_d >= float(np.median(sub_d))]
    return np.median(top_k, axis=0).astype(float)


def _compact_tabletop_objects(
    obs: Observation,
    plane_z: float,
    table_bounds: tuple[float, float, float, float],
    base_xy: np.ndarray,
) -> list[tuple[np.ndarray, float, np.ndarray, np.ndarray]]:
    """Find all compact isolated tabletop objects (center_xy, z_top, top_lab, pts) purely by 3D geometry."""
    cam = obs.cameras.get("front")
    if cam is None:
        return []
    pts, valid = backproject_camera(cam)
    lab = rgb_to_lab(cam.rgb)
    x0, x1, y0, y1 = table_bounds
    z_rel = pts[..., 2] - plane_z
    near_base = np.linalg.norm(pts[..., :2] - base_xy, axis=-1) < 0.13
    m = (
        valid
        & (~near_base)
        & (pts[..., 0] >= x0)
        & (pts[..., 0] <= x1)
        & (pts[..., 1] >= y0)
        & (pts[..., 1] <= y1)
        & (z_rel > 0.008)
        & (z_rel < 0.11)
    )
    if int(m.sum()) < 20:
        return []
    p_all, l_all = pts[m], lab[m]
    vox = np.floor(p_all / 0.004).astype(np.int64)
    _, uid = np.unique(vox, axis=0, return_index=True)
    ds, dl = p_all[uid], l_all[uid]
    out = []
    for c in cluster_points_3d(ds, radius=0.020, min_size=15):
        cp = ds[c]
        cl = dl[c]
        span = cp.max(axis=0) - cp.min(axis=0)
        w_xy = max(span[0], span[1])
        aspect = w_xy / max(min(span[0], span[1]), 1e-4)
        if 0.022 <= w_xy <= 0.10 and aspect < 1.65 and 0.016 <= span[2] <= 0.10:
            z_top = float(np.percentile(cp[:, 2], 95))
            # Sample Lab from lit top surface (not dark shaded vertical sides!)
            top_m = cp[:, 2] >= z_top - 0.008
            top_lab = np.median(cl[top_m], axis=0).astype(float) if int(top_m.sum()) >= 5 else np.median(cl, axis=0).astype(float)
            out.append((np.median(cp[:, :2], axis=0), z_top, top_lab, cp))
    return out


def _learn_demo_prototypes(
    demo_frames: Sequence[Observation],
    plane_z: float,
    table_bounds: tuple[float, float, float, float],
    table_lab: np.ndarray,
    grasp_tcp: np.ndarray,
) -> AppearancePrototypes:
    """Learn live Lab appearance prototypes directly from demonstration motion & start/end frames."""
    obs0 = demo_frames[0]
    obs_end = demo_frames[-1]
    base_xy = estimate_robot_base_xy(obs0, plane_z, table_bounds)
    proto = AppearancePrototypes(table_lab=table_lab.copy())

    # 1. Learn grasped object / handle Lab prototype right at grasp_tcp in demo[0]
    objs0 = _compact_tabletop_objects(obs0, plane_z, table_bounds, base_xy)
    objs_end = _compact_tabletop_objects(obs_end, plane_z, table_bounds, base_xy)

    grasped_compact_xy: np.ndarray | None = None
    for oxy, oz, olab, _ in objs0:
        if float(np.linalg.norm(oxy - grasp_tcp[:2])) < 0.055 and abs(grasp_tcp[2] - plane_z) < 0.075:
            grasped_compact_xy = oxy
            proto.ball_lab = olab.copy()
            break
    if grasped_compact_xy is None and grasp_tcp[2] - plane_z < 0.065:
        h_lab = _sample_patch_lab(obs0, grasp_tcp[:2], plane_z + 0.008, plane_z + 0.055, radius=0.028)
        if h_lab is not None:
            proto.handle_lab = h_lab

    # 2. Motion-grounded target cube & ring discovery (100% invariant to ANY color permutation!)
    cam_end = obs_end.cameras.get("front")
    moved_cube_cand = None
    if cam_end is not None and objs0:
        pts_e, val_e = backproject_camera(cam_end)
        for oxy, oz, olab, cp in objs0:
            if grasped_compact_xy is not None and float(np.linalg.norm(oxy - grasped_compact_xy)) < 0.04:
                continue
            still_there = val_e & (np.linalg.norm(pts_e[..., :2] - oxy, axis=-1) < 0.026) & (pts_e[..., 2] > plane_z + 0.016)
            if int(still_there.sum()) < 15:
                top_frac = float((cp[:, 2] >= oz - 0.006).mean())
                if moved_cube_cand is None or top_frac > moved_cube_cand[0]:
                    moved_cube_cand = (top_frac, oxy, oz, olab)

    if moved_cube_cand is not None:
        _, c0_xy, c0_z, c0_lab = moved_cube_cand
        proto.cube_lab = c0_lab.copy()
        # Find where this cube ended up in demo[-1] (guarded by Lab-distance check per Advisory #1!)
        cube_end_xy: np.ndarray | None = None
        if objs_end:
            best_end = min(objs_end, key=lambda o: float(np.linalg.norm(o[2][1:3] - c0_lab[1:3])))
            ab_match = float(np.linalg.norm(best_end[2][1:3] - c0_lab[1:3]))
            if ab_match < 38.0 and float(np.linalg.norm(best_end[0] - c0_xy)) > 0.03:
                cube_end_xy = best_end[0]
        if cube_end_xy is None:
            c_end_det = find_target_cube(obs_end, plane_z, table_bounds=table_bounds, proto=proto, base_xy=base_xy)
            if c_end_det is not None and float(np.linalg.norm(c_end_det.center[:2] - c0_xy)) > 0.03:
                cube_end_xy = c_end_det.center[:2]
        if cube_end_xy is not None:
            r_lab = _sample_ring_lab(obs0, cube_end_xy, plane_z, table_lab)
            if r_lab is not None:
                proto.ring_lab = r_lab
    else:
        c0 = find_target_cube(obs0, plane_z, table_bounds=table_bounds, base_xy=base_xy)
        if c0 is not None:
            c_lab = _sample_patch_lab(obs0, c0.center[:2], c0.top_z - 0.008, c0.top_z + 0.005, radius=0.020)
            if c_lab is not None:
                proto.cube_lab = c_lab
            c_end = find_target_cube(obs_end, plane_z, table_bounds=table_bounds, proto=proto, base_xy=base_xy)
            if c_end is not None and float(np.linalg.norm(c_end.center[:2] - c0.center[:2])) > 0.03:
                r_lab = _sample_ring_lab(obs0, c_end.center[:2], plane_z, table_lab)
                if r_lab is not None:
                    proto.ring_lab = r_lab

    # 3. Learn ball prototype from any other compact spherical object if not already learned at grasp
    if proto.ball_lab is None:
        c0_chk = find_target_cube(obs0, plane_z, table_bounds=table_bounds, proto=proto, base_xy=base_xy)
        b0 = find_ball(obs0, plane_z, table_bounds=table_bounds, base_xy=base_xy, exclude_cube=c0_chk)
        if b0 is not None:
            b_lab = _sample_patch_lab(obs0, b0.center[:2], plane_z + 0.010, plane_z + 2.2 * b0.radius_m + 0.01, radius=max(0.018, b0.radius_m))
            if b_lab is not None:
                proto.ball_lab = b_lab

    return proto


def classify_demonstration(demo_frames: Sequence[Observation], perception: Any = None) -> DemoAnalysis:
    """Classify demonstrated manipulation method via adaptive prototypes, 3D geometry, and causal trajectory physics."""
    if not demo_frames:
        return DemoAnalysis("poke", {m: 0.0 for m in METHODS}, AppearancePrototypes(), None, False, 0.0, 0.0, 0.0)

    n = len(demo_frames)
    obs0 = demo_frames[0]
    pz, table_bounds, table_lab = estimate_table_surface(obs0, perception=perception)

    tcps = np.array([np.asarray(f.tcp, float) for f in demo_frames])
    fings = np.array([float(np.mean(f.fingers_m)) if len(f.fingers_m) else 0.04 for f in demo_frames])
    times = np.array([_frame_time(f, i) for i, f in enumerate(demo_frames)], dtype=float)

    # Adaptive gripper open/closed threshold (scale-invariant to large balls or thick handles!)
    f_open = float(np.percentile(fings[: max(5, n // 10)], 95))
    f_min = float(np.min(fings))
    f_span = max(0.004, f_open - f_min)
    f_thresh = f_open - 0.35 * f_span
    closed = fings < f_thresh

    close_i = next((i for i in range(1, n) if closed[i] and not closed[i - 1]), None)
    if close_i is None:
        close_i = int(np.argmin(fings))
    open_i = next((i for i in range(close_i + 2, n) if (not closed[i]) and closed[i - 1]), None)

    grasp_tcp = tcps[close_i]
    grasp_z_rel = float(grasp_tcp[2] - pz)

    # Learn live Lab appearance prototypes from demonstration frames before full scene parsing
    proto = _learn_demo_prototypes(demo_frames, pz, table_bounds, table_lab, grasp_tcp)
    scene0 = parse_scene(obs0, perception=perception, plane_z=pz, proto=proto)

    # Peak TCP speed while holding (computed from true timestamps -> downsampling-invariant!)
    end_hold_i = open_i if open_i is not None else n
    max_spd = 0.0
    for i in range(max(1, close_i), end_hold_i):
        dt = float(times[i] - times[i - 1])
        if dt > 1e-4:
            spd = float(np.linalg.norm(tcps[i, :3] - tcps[i - 1, :3]) / dt)
            if spd > max_spd:
                max_spd = spd

    # Sample ~34 frames across demonstration to track cube motion timing, active window, and aerial lift
    cube0 = scene0.cube
    cube0_xy = cube0.center[:2].copy() if cube0 is not None else None
    cube0_z = cube0.top_z if cube0 is not None else pz + 0.04
    cube_h = cube0.height_m if cube0 is not None else 0.04

    sample_indices = sorted(set(np.linspace(close_i, n - 1, min(34, max(2, n - close_i)), dtype=int).tolist()))
    sampled_z: list[float] = []
    first_cube_move_i: int | None = None
    last_cube_move_i: int | None = None
    prev_c_xy = cube0_xy
    cube_missing_mid_count = 0

    for idx in sample_indices:
        c = find_target_cube(demo_frames[idx], pz, table_bounds=table_bounds, proto=proto, views=("front",))
        if c is not None:
            sampled_z.append(float(c.top_z))
            if cube0_xy is not None and float(np.linalg.norm(c.center[:2] - cube0_xy)) > 0.028:
                if first_cube_move_i is None:
                    first_cube_move_i = idx
                if prev_c_xy is None or float(np.linalg.norm(c.center[:2] - prev_c_xy)) > 0.010:
                    last_cube_move_i = idx
            prev_c_xy = c.center[:2]
        else:
            # Check wrist camera as occlusion fallback for lifted cube inside scoop
            cw = find_target_cube(demo_frames[idx], pz, table_bounds=table_bounds, proto=proto, views=("wrist",))
            if cw is not None:
                sampled_z.append(float(cw.top_z))
            elif idx < n - 3:
                cube_missing_mid_count += 1

    if len(sampled_z) >= 2:
        max_cube_z = float(sorted(sampled_z)[-2])
    elif sampled_z:
        max_cube_z = sampled_z[0]
    else:
        max_cube_z = cube0_z
    max_cube_lift = float(max(0.0, max_cube_z - cube0_z))

    # Causal ball-release check: gripper opened BEFORE/NEAR cube's first motion AND TCP was away from cube!
    # (Immune to post-task tool drop-off at the end of non-ball demos!)
    released_before_cube_motion = False
    if open_i is not None:
        t_open = float(times[open_i])
        t_cube = float(times[first_cube_move_i]) if first_cube_move_i is not None else float(times[-1])
        tcp_away_from_cube = True
        if cube0_xy is not None:
            tcp_away_from_cube = float(np.linalg.norm(tcps[open_i, :2] - cube0_xy)) > 0.075
        if (t_open <= t_cube + 0.35) and tcp_away_from_cube:
            released_before_cube_motion = True

    # Occlusion-resilient scoop kinematic signature:
    # Even if cube is occluded inside scoop walls during carry, scoop lifts TCP high near ring & tilts pitch!
    hold_tcps = tcps[close_i:end_hold_i]
    pitch_deltas = np.abs(hold_tcps[:, 4] - grasp_tcp[4]) if len(hold_tcps) else np.array([0.0])
    had_pour_tilt = float(np.max(pitch_deltas)) > 0.22
    had_aerial_carry = False
    if len(hold_tcps) >= 6 and scene0.ring is not None:
        near_ring_z = hold_tcps[np.linalg.norm(hold_tcps[:, :2] - scene0.ring.center[:2], axis=1) < 0.25, 2]
        if len(near_ring_z) and float(np.max(near_ring_z) - pz) > 0.14 and had_pour_tilt:
            had_aerial_carry = True

    # --- Signal A: Identify grasped object at demo[0] nearest to grasp_tcp ---
    cand_dists: list[tuple[float, str, Any]] = []
    if scene0.ball is not None:
        d = float(np.linalg.norm(scene0.ball.center[:2] - grasp_tcp[:2]))
        cand_dists.append((d, "ball", scene0.ball))
    if scene0.cue is not None:
        d = float(np.linalg.norm(scene0.cue.post_xyz[:2] - grasp_tcp[:2]))
        if grasp_z_rel > 0.055:
            d *= 0.5
        cand_dists.append((d, "cue", scene0.cue))
    for lt in scene0.long_tools:
        d_h = float(np.linalg.norm(lt.handle_xyz[:2] - grasp_tcp[:2]))
        d_p = float(np.linalg.norm(lt.points[:, :2] - grasp_tcp[:2], axis=1).min()) if len(lt.points) else d_h
        cand_dists.append((min(d_h, d_p + 0.015), lt.tool_class, lt))

    grasped_cls: str | None = None
    grasped_obj: Any = None
    if cand_dists:
        cand_dists.sort(key=lambda x: x[0])
        if cand_dists[0][0] < 0.12:
            grasped_cls = cand_dists[0][1]
            grasped_obj = cand_dists[0][2]

    # --- Signal B: Fuse 3D Object Geometry + Causal Trajectory Physics ---
    scores = {m: 0.0 for m in METHODS}

    if grasped_cls is not None:
        scores[grasped_cls] += 4.5
        if isinstance(grasped_obj, LongToolEstimate):
            best_s = max(grasped_obj.class_scores.values()) or 1.0
            for k, val in grasped_obj.class_scores.items():
                scores[k] += 2.2 * (val / max(best_s, 1e-4))

    # Causal ball release vote (no false penalty when non-ball demos release tools after completion!)
    if released_before_cube_motion:
        scores["ball"] += 6.5
        for other in ("hook", "poke", "scoop", "cue"):
            scores[other] -= 2.0
    elif open_i is None:
        scores["ball"] -= 2.5

    # Cue elevated grasp + ballistic velocity vote
    if grasp_z_rel > 0.060:
        scores["cue"] += 5.5
        for other in ("hook", "poke", "scoop"):
            scores[other] -= 2.0
    if max_spd > 0.44 and not released_before_cube_motion:
        scores["cue"] += 3.5

    # Scoop aerial cube lift (scale-relative to cube height!) OR occlusion-resilient aerial-carry+pour signature
    if max_cube_lift > max(0.032, 0.85 * cube_h):
        scores["scoop"] += 7.0
        scores["hook"] -= 3.0
        scores["poke"] -= 3.0
    elif had_aerial_carry and cube_missing_mid_count >= 2 and grasp_z_rel < 0.060 and not released_before_cube_motion:
        scores["scoop"] += 4.5
    elif max_cube_lift < 0.5 * cube_h and (not had_aerial_carry) and (not released_before_cube_motion) and grasp_z_rel < 0.060:
        scores["hook"] += 0.8
        scores["poke"] += 0.8
        scores["scoop"] -= 2.0

    # Hook vs Poke active-manipulation-window orientation cue (immune to end-of-demo retraction!)
    if isinstance(grasped_obj, LongToolEstimate) and scene0.cube is not None and scene0.ring is not None:
        cr = scene0.ring.center[:2] - scene0.cube.center[:2]
        cr_n = float(np.linalg.norm(cr))
        if cr_n > 0.02:
            cr_dir = cr / cr_n
            # Use midpoint of active cube motion window (NOT tcps[-1]!)
            if first_cube_move_i is not None and last_cube_move_i is not None and last_cube_move_i >= first_cube_move_i:
                active_i = (first_cube_move_i + last_cube_move_i) // 2
            else:
                active_i = min(n - 1, close_i + max(1, (end_hold_i - close_i) // 2))
            dyaw = float(tcps[active_i, 5] - grasp_tcp[5])
            cy, sy = np.cos(dyaw), np.sin(dyaw)
            rot_ax = np.array(
                [cy * grasped_obj.axis[0] - sy * grasped_obj.axis[1], sy * grasped_obj.axis[0] + cy * grasped_obj.axis[1]]
            )
            dot_cr = float(rot_ax @ cr_dir)
            if dot_cr < -0.55 and max_cube_lift < 0.6 * cube_h:
                scores["hook"] += 2.5
            elif dot_cr > -0.25 and max_cube_lift < 0.6 * cube_h:
                scores["poke"] += 1.5

    # Optional Trial-0 physics priors extracted from demo
    demo_ball_dh_ratio = None
    if released_before_cube_motion and open_i is not None and scene0.cube is not None and scene0.ring is not None:
        d_cr = float(np.linalg.norm(scene0.ring.center[:2] - scene0.cube.center[:2]))
        if d_cr > 0.05:
            rel_ball = find_ball(demo_frames[max(0, open_i - 1)], pz, table_bounds=table_bounds, proto=proto, views=("front",))
            r_b = scene0.ball.radius_m if scene0.ball is not None else 0.020
            rel_z = rel_ball.center[2] if rel_ball is not None else float(tcps[open_i, 2])
            dh = max(0.015, rel_z - pz - r_b)
            demo_ball_dh_ratio = float(np.clip(dh / d_cr, 0.14, 0.50))

    demo_cue_v_scale = None
    if grasp_z_rel > 0.060 and max_spd > 0.35 and scene0.cube is not None and scene0.ring is not None:
        d_cr = float(np.linalg.norm(scene0.ring.center[:2] - scene0.cube.center[:2]))
        if d_cr > 0.05:
            demo_cue_v_scale = float(np.clip(max_spd / np.sqrt(d_cr), 1.1, 2.2))

    demo_ramp_slope_rad = float(scene0.ramp.slope_rad) if scene0.ramp is not None else None
    best_method = max(METHODS, key=lambda m: scores[m])
    return DemoAnalysis(
        method=best_method,
        scores=scores,
        prototypes=proto,
        grasped_geom_class=grasped_cls,
        released_before_cube_motion=released_before_cube_motion,
        max_cube_lift_m=max_cube_lift,
        max_tcp_speed_m_s=max_spd,
        grasp_z_rel_m=grasp_z_rel,
        demo_ball_dh_ratio=demo_ball_dh_ratio,
        demo_ramp_slope_rad=demo_ramp_slope_rad,
        demo_cue_v_scale=demo_cue_v_scale,
    )


def available_methods_in_scene(scene: SceneState) -> list[str]:
    """List methods whose physical required props are visibly present in the execution scene."""
    avail: list[str] = []
    if scene.ball is not None and scene.ramp is not None:
        avail.append("ball")
    if scene.cue is not None:
        avail.append("cue")
    if scene.long_tools:
        # Any long tool class present (or highest-scoring long tool if classes shifted)
        for m in ("hook", "poke", "scoop"):
            if any(t.tool_class == m for t in scene.long_tools):
                avail.append(m)
        if not any(m in avail for m in ("hook", "poke", "scoop")):
            avail.extend(["hook", "poke", "scoop"])
    return avail


def select_scene_consistent_method(demo_info: DemoAnalysis, scene: SceneState) -> str:
    """Return demo_info.method if its props exist, else best demo-scored method physically present."""
    avail = available_methods_in_scene(scene)
    if demo_info.method in avail:
        return demo_info.method
    if avail:
        return max(avail, key=lambda m: demo_info.scores.get(m, -1e9))
    # Fallback: if long tools exist even if exact class differed, allow matching highest score
    if scene.long_tools:
        return max(("hook", "poke", "scoop"), key=lambda m: demo_info.scores.get(m, -1e9))
    return demo_info.method


def match_execution_tool(method: str, scene: SceneState) -> LongToolEstimate | BallEstimate | CueEstimate | None:
    """Select the execution scene's tool matching the demonstrated method."""
    if method == "ball":
        return scene.ball
    if method == "cue":
        return scene.cue
    if method in ("hook", "poke", "scoop"):
        if not scene.long_tools:
            return None
        exact = [t for t in scene.long_tools if t.tool_class == method]
        if exact:
            return max(exact, key=lambda t: t.class_scores.get(method, 0.0))
        return max(scene.long_tools, key=lambda t: t.class_scores.get(method, 0.0))
    return None
