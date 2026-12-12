"""Closed-loop grasping, in-hand 3D calibration, multi-face high-vantage hole measurement, and compliant insertion."""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from poliact.contracts import EpisodeEnded, NeedObservation, Observation
from poliact.perception.geometry import top_down, unit

from .demo_analysis import DemoSpec, ExecutionPlan, choose_protrude_direction, match_execution_scene
from .perception import (
    ApertureEstimate,
    HeldPegFrame,
    PegEstimate,
    measure_box_aperture,
    measure_box_face_position,
    measure_held_peg_in_tcp,
    measure_tip_vs_hole_error,
    refine_peg_closeup,
)


def _wrist_offset_in_tcp(obs: Observation) -> np.ndarray:
    """Measure wrist camera position in TCP-local frame directly from calibrated extrinsics."""
    cam = obs.cameras.get("wrist")
    if cam is None:
        return np.array([0.045, -0.020, -0.067], dtype=float)
    R_tcp = Rotation.from_euler("xyz", obs.tcp[3:]).as_matrix()
    return R_tcp.T @ (cam.camera_to_world[:3, 3] - obs.tcp[:3])


def _safe_move(
    ctx: Any,
    xyz: np.ndarray,
    rpy: np.ndarray,
    *,
    gripper: int,
    tolerance_m: float = 0.005,
    max_ticks: int = 120,
    max_step_m: float = 0.022,
    rotation_tolerance_rad: float = 0.06,
) -> bool:
    """Execute ctx.move, returning True if reached, False on non-fatal NeedObservation stall."""
    if ctx.current.terminal:
        raise EpisodeEnded(ctx.current.terminal)
    try:
        ctx.move(
            xyz,
            rpy,
            gripper=gripper,
            tolerance_m=tolerance_m,
            max_ticks=max_ticks,
            max_step_m=max_step_m,
            rotation_tolerance_rad=rotation_tolerance_rad,
        )
        return True
    except NeedObservation:
        if ctx.current.terminal:
            raise EpisodeEnded(ctx.current.terminal)
        return False


def _safe_move_yaw(
    ctx: Any,
    xyz: np.ndarray,
    target_rpy: np.ndarray,
    *,
    gripper: int,
    tolerance_m: float = 0.008,
    max_step_m: float = 0.025,
    rotation_tolerance_rad: float = 0.05,
) -> bool:
    """Move to (xyz, target_rpy) while routing large top-down yaw rotations away from Panda joint-7 limits."""
    if ctx.current.terminal:
        raise EpisodeEnded(ctx.current.terminal)
    R_cur = Rotation.from_euler("xyz", ctx.current.tcp[3:]).as_matrix()
    R_tgt = Rotation.from_euler("xyz", target_rpy).as_matrix()
    cur_yaw = float(np.arctan2(R_cur[1, 0], R_cur[0, 0]))
    tgt_yaw = float(np.arctan2(R_tgt[1, 0], R_tgt[0, 0]))
    d_pos = float((tgt_yaw - cur_yaw) % (2.0 * np.pi))
    d_neg = d_pos - 2.0 * np.pi

    q7_cur = float(ctx.current.joints[6]) if len(ctx.current.joints) >= 7 else 0.0
    q7_pos = q7_cur - d_pos
    q7_neg = q7_cur - d_neg
    safe_lim = 2.40
    if abs(q7_pos) <= safe_lim and abs(q7_neg) <= safe_lim:
        d_yaw = d_pos if abs(d_pos) <= abs(d_neg) else d_neg
    else:
        d_yaw = d_pos if abs(q7_pos) <= abs(q7_neg) else d_neg

    if abs(d_yaw) > 2.0:
        n_seg = max(2, int(np.ceil(abs(d_yaw) / 1.45)))
        start_xyz = ctx.current.tcp[:3].copy()
        for k in range(1, n_seg):
            frac = float(k) / float(n_seg)
            mid_xyz = start_xyz + frac * (xyz - start_xyz)
            mid_rpy = top_down(cur_yaw + frac * d_yaw)
            _safe_move(
                ctx,
                mid_xyz,
                mid_rpy,
                gripper=gripper,
                tolerance_m=max(0.015, tolerance_m),
                max_ticks=80,
                max_step_m=max_step_m,
                rotation_tolerance_rad=0.08,
            )

    return _safe_move(
        ctx,
        xyz,
        target_rpy,
        gripper=gripper,
        tolerance_m=tolerance_m,
        max_ticks=120,
        max_step_m=max_step_m,
        rotation_tolerance_rad=rotation_tolerance_rad,
    )


def _compute_insertion_rotation(inward_normal_xy: np.ndarray, held: HeldPegFrame | None) -> np.ndarray:
    """Compute world TCP rotation matrix R_insert such that R_insert @ held.axis_tcp == inward_normal."""
    n2 = unit(np.asarray(inward_normal_xy, dtype=float)[:2])
    ax_w = np.array([n2[0], n2[1], 0.0], dtype=float)
    u_w = np.array([n2[1], -n2[0], 0.0], dtype=float)
    z_down = np.array([0.0, 0.0, -1.0], dtype=float)
    R_nom = np.column_stack([ax_w, u_w, z_down])

    if held is None:
        return R_nom

    ax_t = max(0.5, float(held.axis_tcp[0]))
    ky = float(np.clip(held.axis_tcp[1] / ax_t, -0.18, 0.18))
    kz = float(np.clip(held.axis_tcp[2] / ax_t, -0.09, 0.09))
    a_clamped = unit(np.array([1.0, ky, kz], dtype=float))
    c2 = unit(np.array([0.0, 0.0, 1.0], dtype=float) - float(a_clamped[2]) * a_clamped)
    c1 = unit(np.cross(c2, a_clamped))
    R_peg_in_tcp = np.column_stack([a_clamped, c1, c2])
    return R_nom @ R_peg_in_tcp.T


def _tcp_pose_for_tip(
    aperture: ApertureEstimate,
    R_insert: np.ndarray,
    held: HeldPegFrame,
    s_tip_m: float,
    du_m: float = 0.0,
    dz_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute world TCP (xyz, rpy) placing the held peg's distal tip centerline at (s_tip, du, dz) in hole frame."""
    p_tip_w = (
        aperture.hole_center
        + float(s_tip_m) * aperture.inward_normal
        + float(du_m) * aperture.u_axis
        + np.array([0.0, 0.0, float(dz_m)], dtype=float)
    )
    r_tip_tcp = np.array([held.x_tip, held.y_at_tip, held.z_center_at_tip], dtype=float)
    p_tcp = p_tip_w - R_insert @ r_tip_tcp
    rpy = Rotation.from_matrix(R_insert).as_euler("xyz")
    return p_tcp, rpy


def _grasp_and_calibrate_peg(
    ctx: Any,
    demo: DemoSpec,
    plan: ExecutionPlan,
    z_transit: float,
) -> tuple[PegEstimate, HeldPegFrame]:
    """Perform close-up centered grasp on the target peg and calibrate its exact 3D pose in TCP frame."""
    peg = plan.target_peg
    protrude_dir = plan.protrude_dir_xy.copy()
    chroma_conf = plan.chroma_confidence

    for attempt_idx in range(2):
        if attempt_idx > 0:
            # Re-localize peg live in case previous grasp attempt nudged it slightly
            try:
                refreshed = match_execution_scene(ctx.current, demo)
                peg = refreshed.target_peg
                protrude_dir = refreshed.protrude_dir_xy.copy()
                chroma_conf = refreshed.chroma_confidence
            except NeedObservation:
                pass
        yaw = float(np.arctan2(protrude_dir[1], protrude_dir[0]))
        rpy_grasp = top_down(yaw)

        hover_z = float(peg.z_top + max(0.085, 0.8 * peg.length))
        hover_z = min(hover_z, float(plan.table_z + 0.16))
        hover_xy = peg.center[:2] - 0.025 * protrude_dir
        _safe_move_yaw(
            ctx,
            np.array([hover_xy[0], hover_xy[1], max(hover_z, plan.table_z + 0.14)]),
            rpy_grasp,
            gripper=1,
            tolerance_m=0.008,
            max_step_m=0.025,
        )
        _safe_move(
            ctx,
            np.array([hover_xy[0], hover_xy[1], hover_z]),
            rpy_grasp,
            gripper=1,
            tolerance_m=0.006,
            max_step_m=0.020,
        )
        ctx.hold(2, 1)

        try:
            refined = refine_peg_closeup(
                ctx.current,
                peg.center[:2],
                protrude_dir,
                plan.table_z,
                peg.length,
                approx_height=peg.height,
                box=plan.box,
            )
            peg = refined
            cand_dir, cand_conf = choose_protrude_direction(peg, demo)
            # Only wait for spotlight drift if pixels were actually sensor-clipped (chroma_quality < 0.5)
            if max(chroma_conf, cand_conf) < 0.25 and peg.chroma_quality < 0.50:
                for _ in range(3):
                    ctx.hold(6, 1)
                    try:
                        r2 = refine_peg_closeup(
                            ctx.current,
                            peg.center[:2],
                            protrude_dir,
                            plan.table_z,
                            peg.length,
                            approx_height=peg.height,
                            box=plan.box,
                        )
                        d2, c2 = choose_protrude_direction(r2, demo)
                        if c2 > cand_conf:
                            peg, cand_dir, cand_conf = r2, d2, c2
                    except Exception:
                        pass
            if cand_conf >= chroma_conf * 0.8 or chroma_conf < 0.35:
                protrude_dir = cand_dir
                chroma_conf = cand_conf
            else:
                protrude_dir = peg.major_xy if float(peg.major_xy @ protrude_dir) >= 0 else -peg.major_xy
        except Exception:
            pass

        yaw = float(np.arctan2(protrude_dir[1], protrude_dir[0]))
        rpy_grasp = top_down(yaw)

        # Proportional grasp offset along centerline toward grasped end (-protrude_dir)
        max_off = max(0.14 * peg.length, 0.5 * peg.length - 0.015)
        offset_m = float(np.clip(demo.grasp_offset_ratio * peg.length, 0.14 * peg.length, max_off))
        grasp_xy = peg.center[:2] - offset_m * protrude_dir
        grasp_z = float(max(plan.table_z + 0.0065, plan.table_z + 0.5 * peg.height - 0.001))

        _safe_move_yaw(
            ctx,
            np.array([grasp_xy[0], grasp_xy[1], peg.z_top + 0.055]),
            rpy_grasp,
            gripper=1,
            tolerance_m=0.003,
            max_step_m=0.018,
            rotation_tolerance_rad=0.03,
        )
        _safe_move(
            ctx,
            np.array([grasp_xy[0], grasp_xy[1], grasp_z]),
            rpy_grasp,
            gripper=1,
            tolerance_m=0.0025,
            max_step_m=0.008,
            rotation_tolerance_rad=0.03,
        )
        ctx.hold(14, -1)

        # Proportional finger half-gap check (supports slender pegs down to 4mm without false rejection!)
        min_finger_gap = float(min(0.0025, max(0.0010, 0.25 * peg.width)))
        if float(ctx.current.fingers_m.mean()) < min_finger_gap:
            ctx.hold(4, 1)
            _safe_move(
                ctx,
                np.array([grasp_xy[0], grasp_xy[1], hover_z]),
                rpy_grasp,
                gripper=1,
                tolerance_m=0.006,
                max_step_m=0.020,
            )
            continue

        _safe_move(
            ctx,
            np.array([grasp_xy[0], grasp_xy[1], z_transit]),
            rpy_grasp,
            gripper=-1,
            tolerance_m=0.006,
            max_step_m=0.012,
        )
        ctx.hold(2, -1)

        if float(ctx.current.fingers_m.mean()) < min_finger_gap:
            ctx.hold(4, 1)
            continue
        try:
            held = measure_held_peg_in_tcp(
                ctx.current,
                peg.height,
                plan.table_z,
                peg_length_m=peg.length,
                peg_width_m=peg.width,
            )
            return peg, held
        except NeedObservation:
            if float(ctx.current.fingers_m.mean()) >= min_finger_gap:
                x_tip_nom = float(0.5 * peg.length + offset_m)
                held_nom = HeldPegFrame(
                    axis_tcp=np.array([1.0, 0.0, 0.0], dtype=float),
                    x_tip=x_tip_nom,
                    y_at_0=0.0,
                    y_at_tip=0.0,
                    z_top_at_0=-0.5 * peg.height,
                    z_top_at_tip=-0.5 * peg.height,
                    z_center_at_tip=0.0,
                    width_m=float(2.0 * ctx.current.fingers_m.mean()),
                    height_m=peg.height,
                    n_points=0,
                )
                return peg, held_nom
            ctx.hold(4, 1)

    raise NeedObservation("Failed to grasp and verify target peg after retries")


def _observe_aperture_at_high_vantage(
    ctx: Any,
    plan: ExecutionPlan,
    held: HeldPegFrame,
    z_transit: float,
) -> tuple[ApertureEstimate, np.ndarray, float, float]:
    """Transit safely above box and inspect ranked candidate box faces until the true opening is verified."""
    p_wrist_tcp = _wrist_offset_in_tcp(ctx.current)
    cam_x_tcp = float(p_wrist_tcp[0])

    # Inspect candidate faces in priority order; automatically falls through solid walls on rotated/swapped boxes!
    for face_idx, (approx_inward, half_depth, half_width) in enumerate(plan.candidate_faces):
        if ctx.current.terminal:
            raise EpisodeEnded(ctx.current.terminal)
        if ctx.current.max_steps > 0 and ctx.current.steps_left < 40:
            break

        R_est = _compute_insertion_rotation(approx_inward, held)
        rpy_est = Rotation.from_matrix(R_est).as_euler("xyz")
        ax_est = np.array([approx_inward[0], approx_inward[1], 0.0], dtype=float)

        # Rotate safely in clear air at z_transit (joint-7-safe unwinding!)
        _safe_move_yaw(
            ctx,
            np.array([ctx.current.tcp[0], ctx.current.tcp[1], z_transit]),
            rpy_est,
            gripper=-1,
            tolerance_m=0.010,
            max_step_m=0.025,
            rotation_tolerance_rad=0.05,
        )

        face_est_xy = plan.box.center_xy - half_depth * approx_inward
        face_est_3d = np.array([face_est_xy[0], face_est_xy[1], 0.0], dtype=float)

        d_cam_face = float(max(0.088, held.x_tip - cam_x_tcp + 0.055))
        cam_z_vantage = float(plan.box.z_top + 0.062 - float(p_wrist_tcp[2]))
        cam_target = face_est_3d - d_cam_face * ax_est + np.array([0.0, 0.0, cam_z_vantage], dtype=float)
        tcp_vantage = cam_target - R_est @ p_wrist_tcp

        _safe_move(
            ctx,
            np.array([tcp_vantage[0], tcp_vantage[1], z_transit]),
            rpy_est,
            gripper=-1,
            tolerance_m=0.010,
            max_step_m=0.025,
            rotation_tolerance_rad=0.05,
        )
        _safe_move(
            ctx,
            tcp_vantage,
            rpy_est,
            gripper=-1,
            tolerance_m=0.005,
            max_step_m=0.020,
            rotation_tolerance_rad=0.04,
        )
        ctx.hold(2, -1)

        aperture: ApertureEstimate | None = None
        vantage_offsets = [(0.0, 0.0), (0.020, -0.015)] if face_idx > 0 else [(0.0, 0.0), (0.020, -0.015), (-0.020, 0.015)]
        for d_ax, d_z in vantage_offsets:
            if d_ax != 0.0 or d_z != 0.0:
                alt_tcp = tcp_vantage + d_ax * ax_est + np.array([0.0, 0.0, d_z], dtype=float)
                _safe_move(ctx, alt_tcp, rpy_est, gripper=-1, tolerance_m=0.005, max_step_m=0.018)
                ctx.hold(2, -1)
            for cam_cand in ("wrist", "front"):
                try:
                    aperture = measure_box_aperture(
                        ctx.current,
                        plan.box.center_xy,
                        approx_inward,
                        plan.box.z_top,
                        plan.table_z,
                        half_depth,
                        half_width,
                        camera_name=cam_cand,
                    )
                    break
                except NeedObservation:
                    continue
            if aperture is not None:
                break

        if aperture is None:
            ctx.log("box_face_no_aperture", face_idx=face_idx, approx_inward=np.round(approx_inward, 3).tolist())
            continue

        # Re-center wrist camera laterally on the measured hole center if off by >6mm for symmetric wall bounds
        R_exact = _compute_insertion_rotation(aperture.inward_normal[:2], held)
        rpy_exact = Rotation.from_matrix(R_exact).as_euler("xyz")
        cam_pos = ctx.current.cameras["wrist"].camera_to_world[:3, 3]
        u_err = float((aperture.hole_center - cam_pos) @ aperture.u_axis)
        ang_err = float(
            np.arccos(np.clip(float(aperture.inward_normal[:2] @ approx_inward), -1.0, 1.0))
        )
        if abs(u_err) > 0.006 or ang_err > np.radians(2.0):
            d_cam_ref = float(max(0.080, held.x_tip - cam_x_tcp + 0.048))
            cam_z_ref = float(plan.box.z_top + 0.055 - float(p_wrist_tcp[2]))
            cam_ref = (
                aperture.hole_center
                - d_cam_ref * aperture.inward_normal
                + np.array([0.0, 0.0, cam_z_ref - aperture.hole_center[2]], dtype=float)
            )
            tcp_ref = cam_ref - R_exact @ p_wrist_tcp
            _safe_move(
                ctx,
                tcp_ref,
                rpy_exact,
                gripper=-1,
                tolerance_m=0.004,
                max_step_m=0.015,
                rotation_tolerance_rad=0.025,
            )
            ctx.hold(2, -1)
            try:
                ap2 = measure_box_aperture(
                    ctx.current,
                    plan.box.center_xy,
                    aperture.inward_normal[:2],
                    plan.box.z_top,
                    plan.table_z,
                    half_depth,
                    half_width,
                )
                if ap2.height_m >= aperture.height_m - 0.0025:
                    aperture = ap2
                    R_exact = _compute_insertion_rotation(aperture.inward_normal[:2], held)
            except NeedObservation:
                pass

        return aperture, R_exact, half_depth, half_width

    # MAP geometric fallback (eliminates zero-EV abort if severe sensor noise/holes obscure depth recesses
    # across all 4 faces): build physically grounded front-face center estimate on top-ranked face.
    approx_inward, half_depth, half_width = plan.candidate_faces[0]
    ax_fb = np.array([approx_inward[0], approx_inward[1], 0.0], dtype=float)
    u_fb = np.array([approx_inward[1], -approx_inward[0], 0.0], dtype=float)
    face_xy = plan.box.center_xy - half_depth * approx_inward
    face_pt = np.array([face_xy[0], face_xy[1], 0.0], dtype=float)
    z_mid = float(plan.table_z + 0.55 * plan.box.height)
    hole_w = float(max(0.014, held.width_m + 0.003))
    hole_h = float(max(0.014, held.height_m + 0.003))
    ap_fb = ApertureEstimate(
        face_point=face_pt,
        inward_normal=ax_fb,
        u_axis=u_fb,
        hole_center=np.array([face_xy[0], face_xy[1], z_mid], dtype=float),
        width_m=hole_w,
        height_m=hole_h,
        z_top=z_mid + 0.5 * hole_h,
        z_floor=z_mid - 0.5 * hole_h,
        face_ax_from_origin=-half_depth,
        pixels=0,
    )
    R_fb = _compute_insertion_rotation(approx_inward, held)
    ctx.log("aperture_map_fallback", hole_center=np.round(ap_fb.hole_center, 4).tolist())
    return ap_fb, R_fb, half_depth, half_width


def _recalibrate_at_high_vantage(
    ctx: Any,
    plan: ExecutionPlan,
    peg: PegEstimate,
    held: HeldPegFrame,
    aperture: ApertureEstimate,
    half_depth: float,
    half_width: float,
    z_transit: float,
) -> tuple[HeldPegFrame, ApertureEstimate, np.ndarray]:
    """Lift unobstructed above the box to re-measure BOTH held-peg pose and live box aperture after repeated jams."""
    p_wrist_tcp = _wrist_offset_in_tcp(ctx.current)
    cam_x_tcp = float(p_wrist_tcp[0])
    R_cur = _compute_insertion_rotation(aperture.inward_normal[:2], held)
    rpy_cur = Rotation.from_matrix(R_cur).as_euler("xyz")

    d_cam = float(max(0.085, held.x_tip - cam_x_tcp + 0.052))
    cam_z = float(plan.box.z_top + 0.060 - float(p_wrist_tcp[2]))
    cam_tgt = (
        aperture.hole_center
        - d_cam * aperture.inward_normal
        + np.array([0.0, 0.0, cam_z - aperture.hole_center[2]], dtype=float)
    )
    tcp_hi = cam_tgt - R_cur @ p_wrist_tcp

    _safe_move(ctx, np.array([tcp_hi[0], tcp_hi[1], z_transit]), rpy_cur, gripper=-1, tolerance_m=0.008, max_step_m=0.020)
    ctx.hold(2, -1)
    try:
        held = measure_held_peg_in_tcp(
            ctx.current,
            peg.height,
            plan.table_z,
            peg_length_m=peg.length,
            peg_width_m=peg.width,
        )
    except NeedObservation:
        pass

    _safe_move(ctx, tcp_hi, rpy_cur, gripper=-1, tolerance_m=0.005, max_step_m=0.018)
    ctx.hold(2, -1)
    try:
        ap_new = measure_box_aperture(
            ctx.current,
            plan.box.center_xy,
            aperture.inward_normal[:2],
            plan.box.z_top,
            plan.table_z,
            half_depth,
            half_width,
        )
        aperture = ap_new
    except NeedObservation:
        pass

    R_new = _compute_insertion_rotation(aperture.inward_normal[:2], held)
    return held, aperture, R_new


def _visual_servo_pre_entry(
    ctx: Any,
    plan: ExecutionPlan,
    peg: PegEstimate,
    held: HeldPegFrame,
    aperture: ApertureEstimate,
    R_insert: np.ndarray,
    half_depth: float,
    half_width: float,
    s_pre: float,
) -> tuple[ApertureEstimate, np.ndarray, float, float]:
    """Closed-loop eye-in-hand wrist visual servoing at pre-entry (s_pre) to null live (du, dz, dyaw) errors."""
    u_bias = 0.0
    z_bias = 0.0

    for _it in range(2):
        if ctx.current.terminal:
            raise EpisodeEnded(ctx.current.terminal)
        try:
            ap_close = measure_box_aperture(
                ctx.current,
                plan.box.center_xy,
                aperture.inward_normal[:2],
                plan.box.z_top,
                plan.table_z,
                half_depth,
                half_width,
            )
            if (
                ap_close.height_m >= aperture.height_m - 0.0025
                and abs(ap_close.width_m - aperture.width_m) < 0.004
                and float(np.linalg.norm(ap_close.hole_center - aperture.hole_center)) < 0.010
            ):
                aperture = ap_close
        except NeedObservation:
            pass

        err = measure_tip_vs_hole_error(
            ctx.current,
            aperture,
            peg.height,
            peg_length_m=peg.length,
            peg_width_m=peg.width,
        )
        if err is None:
            break
        err_u, err_z, err_yaw = err
        ctx.log(
            "pre_entry_servo",
            iter=_it,
            err_u_mm=round(err_u * 1000.0, 2),
            err_z_mm=round(err_z * 1000.0, 2),
            err_yaw_deg=round(float(np.degrees(err_yaw)), 2),
        )
        if abs(err_u) < 0.00035 and abs(err_z) < 0.00035 and abs(err_yaw) < 0.0035:
            break

        # Apply yaw correction first (R_corr_w @ peg_axis == inward_normal) and accumulate live tip offset
        if abs(err_yaw) >= 0.003:
            R_corr = Rotation.from_euler("z", float(np.clip(err_yaw, -0.05, 0.05))).as_matrix()
            R_insert = R_corr @ R_insert
        u_bias = float(np.clip(u_bias + 0.85 * err_u, -0.008, 0.008))
        z_bias = float(np.clip(z_bias + 0.85 * err_z, -0.008, 0.008))

        p_adj, rpy_adj = _tcp_pose_for_tip(aperture, R_insert, held, s_pre, du_m=u_bias, dz_m=z_bias)
        _safe_move(
            ctx,
            p_adj,
            rpy_adj,
            gripper=-1,
            tolerance_m=0.0012,
            max_ticks=40,
            max_step_m=0.005,
            rotation_tolerance_rad=0.008,
        )
        ctx.hold(2, -1)

    return aperture, R_insert, u_bias, z_bias


def execute_peg_insertion(ctx: Any, demo: DemoSpec, plan: ExecutionPlan) -> dict[str, Any]:
    """Execute full closed-loop pick, calibrate, align, visual-servo, and compliant insertion."""
    z_transit = float(max(plan.box.z_top + 0.125, plan.table_z + 0.21))

    # Stage 1: Precision centered grasp & 3D in-hand peg calibration
    peg, held = _grasp_and_calibrate_peg(ctx, demo, plan, z_transit)
    ctx.log(
        "peg_calibrated",
        peg_dims=[round(peg.length, 4), round(peg.width, 4), round(peg.height, 4)],
        held_axis=np.round(held.axis_tcp, 4).tolist(),
        x_tip=round(held.x_tip, 4),
        y_tip=round(held.y_at_tip, 4),
        z_ctr_tip=round(held.z_center_at_tip, 4),
    )

    # Stage 2: High-vantage multi-face pure-depth box face & hole measurement
    aperture, R_insert, half_depth, half_width = _observe_aperture_at_high_vantage(ctx, plan, held, z_transit)
    ctx.log(
        "aperture_measured",
        hole_center=np.round(aperture.hole_center, 4).tolist(),
        inward_normal=np.round(aperture.inward_normal, 4).tolist(),
        hole_size=[round(aperture.width_m, 4), round(aperture.height_m, 4)],
        z_top=round(aperture.z_top, 4),
        z_floor=round(aperture.z_floor, 4),
    )

    # Stage 3: Coaxial staging in front of hole + same-frame eye-in-hand visual servoing
    s_standoff = -0.055
    p_stand, rpy_ins = _tcp_pose_for_tip(aperture, R_insert, held, s_standoff)
    p_stand_hi = p_stand.copy()
    p_stand_hi[2] = max(float(p_stand[2]), float(plan.box.z_top + 0.055))
    _safe_move(
        ctx,
        p_stand_hi,
        rpy_ins,
        gripper=-1,
        tolerance_m=0.005,
        max_step_m=0.018,
        rotation_tolerance_rad=0.025,
    )
    _safe_move(
        ctx,
        p_stand,
        rpy_ins,
        gripper=-1,
        tolerance_m=0.003,
        max_step_m=0.014,
        rotation_tolerance_rad=0.020,
    )

    s_pre = -0.016
    p_pre, rpy_ins = _tcp_pose_for_tip(aperture, R_insert, held, s_pre)
    _safe_move(
        ctx,
        p_pre,
        rpy_ins,
        gripper=-1,
        tolerance_m=0.0015,
        max_step_m=0.010,
        rotation_tolerance_rad=0.012,
    )
    ctx.hold(2, -1)

    aperture, R_insert, u_bias, z_bias = _visual_servo_pre_entry(
        ctx, plan, peg, held, aperture, R_insert, half_depth, half_width, s_pre
    )
    face_ref = measure_box_face_position(ctx.current, aperture, plan.table_z, plan.box.z_top, half_width)

    # Stage 4: Controlled axial insertion with strict finger-clearance guard, fine clearance-matched micro-search,
    # and post-recalibration center retry!
    finger_safe_s = max(0.005, float(held.x_tip) - 0.022)
    s_target = float(min(finger_safe_s, max(demo.tip_penetration_m + 0.012, 0.45 * peg.length)))

    # Estimate true radial clearance (avoid overestimating peg width from depth edge dilation)
    eff_peg_w = min(held.width_m, float(2.0 * ctx.current.fingers_m.mean()) + 0.0015)
    clear_u = max(0.0005, 0.5 * (aperture.width_m - eff_peg_w))
    clear_z = max(0.0005, 0.5 * (aperture.height_m - held.height_m))
    # Sub-clearance step size guarantees micro-search never jumps over tight +/-0.5mm openings!
    du_step = float(np.clip(0.85 * clear_u, 0.0006, 0.0020))
    dz_step = float(np.clip(0.85 * clear_z, 0.0006, 0.0020))

    offset_queue: list[tuple[float, float]] = [
        (0.0, 0.0),
        (du_step, 0.0),
        (-du_step, 0.0),
        (0.0, dz_step),
        (0.0, -dz_step),
        (du_step, dz_step),
        (-du_step, dz_step),
        (du_step, -dz_step),
        (-du_step, -dz_step),
        (2.0 * du_step, 0.0),
        (-2.0 * du_step, 0.0),
        (0.0, 2.0 * dz_step),
        (0.0, -2.0 * dz_step),
    ]

    consec_jams = 0
    recalibrated = False
    attempt_idx = 0

    while offset_queue:
        du, dz = offset_queue.pop(0)
        if ctx.current.terminal:
            raise EpisodeEnded(ctx.current.terminal)
        if ctx.current.max_steps > 0 and ctx.current.steps_left < 25:
            break

        tot_u = u_bias + du
        tot_z = z_bias + dz
        if attempt_idx > 0:
            p_stage, rpy_ins = _tcp_pose_for_tip(aperture, R_insert, held, s_pre, du_m=tot_u, dz_m=tot_z)
            _safe_move(
                ctx,
                p_stage,
                rpy_ins,
                gripper=-1,
                tolerance_m=0.0014,
                max_step_m=0.008,
                rotation_tolerance_rad=0.012,
            )
            face_ref = measure_box_face_position(ctx.current, aperture, plan.table_z, plan.box.z_top, half_width)

        # Gentle axial stepping across the hole lip (s <= 0.015), then steady push to s_target
        s_entry = np.linspace(-0.010, min(0.014, s_target), 5)
        if s_target > 0.016:
            s_deep = np.linspace(0.020, s_target, max(2, int(np.ceil((s_target - 0.014) / 0.008))))
            s_waypoints = np.concatenate([s_entry, s_deep])
        else:
            s_waypoints = s_entry

        jammed = False
        for s_wp in s_waypoints:
            if ctx.current.terminal:
                raise EpisodeEnded(ctx.current.terminal)
            p_wp, rpy_ins = _tcp_pose_for_tip(aperture, R_insert, held, float(s_wp), du_m=tot_u, dz_m=tot_z)
            is_lip = float(s_wp) <= 0.015
            ok = _safe_move(
                ctx,
                p_wp,
                rpy_ins,
                gripper=-1,
                tolerance_m=0.0018 if is_lip else 0.0025,
                max_ticks=32,
                max_step_m=0.0035 if is_lip else 0.0075,
                rotation_tolerance_rad=0.016,
            )
            if not ok:
                jammed = True
            elif face_ref is not None and is_lip:
                cur_face = measure_box_face_position(ctx.current, aperture, plan.table_z, plan.box.z_top, half_width)
                if cur_face is not None and (cur_face - face_ref) > 0.0032:
                    jammed = True

            if jammed:
                consec_jams += 1
                ctx.log("insertion_jam_detected", attempt=attempt_idx, s_wp=round(float(s_wp), 4), du=round(du, 4), dz=round(dz, 4))
                p_ret, rpy_ins = _tcp_pose_for_tip(aperture, R_insert, held, -0.024, du_m=u_bias, dz_m=z_bias)
                _safe_move(
                    ctx,
                    p_ret,
                    rpy_ins,
                    gripper=-1,
                    tolerance_m=0.003,
                    max_step_m=0.010,
                    rotation_tolerance_rad=0.020,
                )
                ctx.hold(2, -1)

                # After 3 consecutive jams, lift unobstructed to high vantage, re-measure held peg + aperture,
                # re-servo at s_pre, and prepend (0.0, 0.0) so the newly calibrated center is tested FIRST!
                if consec_jams >= 3 and not recalibrated and (ctx.current.max_steps == 0 or ctx.current.steps_left > 110):
                    recalibrated = True
                    held, aperture, R_insert = _recalibrate_at_high_vantage(
                        ctx, plan, peg, held, aperture, half_depth, half_width, z_transit
                    )
                    finger_safe_s = max(0.005, float(held.x_tip) - 0.022)
                    s_target = float(min(finger_safe_s, max(demo.tip_penetration_m + 0.012, 0.45 * peg.length)))
                    p_st, rpy_ins = _tcp_pose_for_tip(aperture, R_insert, held, s_standoff)
                    _safe_move(ctx, p_st, rpy_ins, gripper=-1, tolerance_m=0.003, max_step_m=0.015)
                    p_pr, rpy_ins = _tcp_pose_for_tip(aperture, R_insert, held, s_pre)
                    _safe_move(ctx, p_pr, rpy_ins, gripper=-1, tolerance_m=0.0015, max_step_m=0.010, rotation_tolerance_rad=0.012)
                    ctx.hold(2, -1)
                    aperture, R_insert, u_bias, z_bias = _visual_servo_pre_entry(
                        ctx, plan, peg, held, aperture, R_insert, half_depth, half_width, s_pre
                    )
                    offset_queue.insert(0, (0.0, 0.0))
                break

        attempt_idx += 1

        if not jammed:
            ctx.hold(4, -1)
            if ctx.current.terminal:
                raise EpisodeEnded(ctx.current.terminal)
            s_extra = min(max(0.005, float(held.x_tip) - 0.020), s_target + 0.010)
            if s_extra > s_target + 0.002:
                p_ex, rpy_ins = _tcp_pose_for_tip(aperture, R_insert, held, float(s_extra), du_m=tot_u, dz_m=tot_z)
                _safe_move(
                    ctx,
                    p_ex,
                    rpy_ins,
                    gripper=-1,
                    tolerance_m=0.003,
                    max_ticks=30,
                    max_step_m=0.006,
                )
                ctx.hold(4, -1)
            break

    return {
        "aperture_hole_center": aperture.hole_center.tolist(),
        "s_target": s_target,
    }
