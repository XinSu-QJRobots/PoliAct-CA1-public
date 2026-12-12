"""Workspace-aware motion control, Joint-7-safe yaw routing, obstacle clearance, and Trial-2 reset tracking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from poliact.contracts import NeedObservation
from poliact.perception.geometry import top_down

from .perception import (
    AppearancePrototypes,
    BallEstimate,
    CueEstimate,
    LongToolEstimate,
    SceneState,
    find_ball,
    measure_held_tool_head_world,
    parse_scene,
    refine_ball_overhead,
    refine_cue_post_overhead,
    refine_handle_overhead,
)


class TrialResetSignal(Exception):
    """Raised cleanly whenever the simulator resets the scene for a new trial."""

    def __init__(self, new_trial: int) -> None:
        super().__init__(f"Trial reset to trial={new_trial}")
        self.new_trial = new_trial


@dataclass
class TrialTracker:
    """Tracks native ref.trial increments AND multi-signal continuous-step Trial-2 scene resets."""
    home_tcp: np.ndarray
    home_joints: np.ndarray | None = None
    logical_trial: int = 0
    native_trial: int = 0
    last_tcp: np.ndarray | None = None
    last_joints: np.ndarray | None = None
    last_finger: float | None = None

    def sync(self, ctx: Any) -> None:
        obs = ctx.current
        if obs is not None:
            self.native_trial = obs.ref.trial
            self.last_tcp = np.asarray(obs.tcp, float)[:3].copy()
            if obs.joints is not None and len(obs.joints) >= 7:
                j7 = np.asarray(obs.joints, float)[:7].copy()
                if self.home_joints is None:
                    self.home_joints = j7.copy()
                self.last_joints = j7
            if obs.fingers_m is not None and len(obs.fingers_m) > 0:
                self.last_finger = float(np.mean(obs.fingers_m))

    def trigger_reset(self, ctx: Any) -> None:
        """Advance logical trial and raise TrialResetSignal from an external world-state reset signal."""
        obs = ctx.current
        if obs is not None:
            self.native_trial = obs.ref.trial
            self.last_tcp = np.asarray(obs.tcp, float)[:3].copy()
            if obs.joints is not None and len(obs.joints) >= 7:
                self.last_joints = np.asarray(obs.joints, float)[:7].copy()
            if obs.fingers_m is not None and len(obs.fingers_m) > 0:
                self.last_finger = float(np.mean(obs.fingers_m))
        self.logical_trial += 1
        raise TrialResetSignal(self.logical_trial)

    def check(self, ctx: Any, *, expect_stationary: bool = False, expected_gripper: int | None = None) -> None:
        obs = ctx.current
        if obs is None:
            return
        cur_tcp = np.asarray(obs.tcp, float)[:3]
        cur_j = np.asarray(obs.joints, float)[:7] if (obs.joints is not None and len(obs.joints) >= 7) else None
        cur_f = float(np.mean(obs.fingers_m)) if (obs.fingers_m is not None and len(obs.fingers_m) > 0) else None

        # Signal 1: Native ref.trial increment
        if obs.ref.trial != self.native_trial:
            self.trigger_reset(ctx)

        # Signal 2: TCP instantaneous snap back to home_tcp
        if self.last_tcp is not None:
            jump = float(np.linalg.norm(cur_tcp - self.last_tcp))
            near_home = float(np.linalg.norm(cur_tcp - self.home_tcp))
            was_away = float(np.linalg.norm(self.last_tcp - self.home_tcp))
            if (jump > 0.09 and near_home < 0.035 and was_away > 0.10) or (
                expect_stationary and jump > 0.022 and near_home < 0.015 and was_away > 0.022
            ):
                self.trigger_reset(ctx)

        # Signal 3: Joint-space instantaneous snap back to home_joints (works even if TCP XY/Z is near home!)
        if cur_j is not None and self.last_joints is not None and self.home_joints is not None:
            j_jump = float(np.linalg.norm(cur_j - self.last_joints))
            j_near_home = float(np.linalg.norm(cur_j - self.home_joints))
            j_was_away = float(np.linalg.norm(self.last_joints - self.home_joints))
            if (j_jump > 0.25 and j_near_home < 0.08 and j_was_away > 0.15) or (
                expect_stationary and j_jump > 0.075 and j_near_home < 0.035 and j_was_away > 0.075
            ):
                self.trigger_reset(ctx)

        # Signal 4: Gripper fingers instantaneously snap open to home while holding closed during wait
        if (
            expect_stationary
            and expected_gripper == -1
            and cur_f is not None
            and self.last_finger is not None
            and self.last_finger < 0.028
            and cur_f > 0.0365
            and float(np.linalg.norm(cur_tcp - self.home_tcp)) < 0.040
        ):
            self.trigger_reset(ctx)

        self.last_tcp = cur_tcp.copy()
        if cur_j is not None:
            self.last_joints = cur_j.copy()
        if cur_f is not None:
            self.last_finger = cur_f


@dataclass
class HeldToolModel:
    tool: LongToolEstimate
    tool_sign: float            # +1.0 if gripper local +X points handle->head, else -1.0
    grasp_z: float              # TCP z at grasp on flat table
    head_ctr_local: np.ndarray  # 3D head center in gripper local frame
    head_tip_local: np.ndarray  # 3D distal tip in gripper local frame
    d_head_ctr: float           # axial distance from TCP to head center
    d_head_tip: float           # axial distance from TCP to far working tip
    base_xy: np.ndarray         # estimated robot base XY
    table_bounds: tuple[float, float, float, float]


def wrap_angle(a: float) -> float:
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def steps_remaining(ctx: Any) -> int:
    obs = ctx.current
    if obs is None:
        return 0
    if obs.max_steps and obs.max_steps > 0:
        return int(obs.steps_left)
    return 9999


def tool_rpy(aim_yaw_rad: float, pitch_down_rad: float = 0.0, tool_sign: float = 1.0) -> np.ndarray:
    """World RPY ('xyz' extrinsic) pointing working head along aim_yaw_rad with pitch_down_rad."""
    yaw_cmd = wrap_angle(aim_yaw_rad if tool_sign >= 0.0 else aim_yaw_rad + np.pi)
    pitch_cmd = float(tool_sign * pitch_down_rad)
    return np.array([-np.pi, pitch_cmd, yaw_cmd], dtype=float)


def tcp_for_head_target(
    target_head_xy: np.ndarray,
    target_z_tcp: float,
    aim_yaw_rad: float,
    d_axial: float,
    pitch_down_rad: float = 0.0,
    lateral_local_y: float = 0.0,
    tool_sign: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute TCP (xyz, rpy) placing the tool point at (d_axial, lateral_local_y) onto target_head_xy."""
    rpy = tool_rpy(aim_yaw_rad, pitch_down_rad, tool_sign)
    rot = Rotation.from_euler("xyz", rpy).as_matrix()
    local_vec = np.array([tool_sign * d_axial, lateral_local_y, 0.0], dtype=float)
    world_off = rot @ local_vec
    tcp_xy = np.asarray(target_head_xy, float)[:2] - world_off[:2]
    return np.array([tcp_xy[0], tcp_xy[1], float(target_z_tcp)], dtype=float), rpy


def safe_act(ctx: Any, values: np.ndarray, tracker: TrialTracker) -> bool:
    """Execute one direct action with clean TrialResetSignal detection."""
    try:
        ctx.act(values)
        tracker.check(ctx)
        return True
    except NeedObservation:
        tracker.check(ctx)
        return False


def safe_hold(
    ctx: Any,
    ticks: int,
    gripper: int,
    tracker: TrialTracker,
    *,
    expect_stationary: bool = False,
) -> None:
    if ticks <= 0:
        return
    for _ in range(int(ticks)):
        if steps_remaining(ctx) <= 0:
            break
        try:
            ctx.hold(1, int(gripper))
        except NeedObservation:
            tracker.check(ctx, expect_stationary=expect_stationary, expected_gripper=int(gripper))
            return
        tracker.check(ctx, expect_stationary=expect_stationary, expected_gripper=int(gripper))


def _choose_j7_safe_yaw_delta(ctx: Any, target_yaw: float) -> float:
    """Choose CW vs CCW yaw delta keeping Panda Joint 7 (dq7/dyaw ~ -1) safely inside [-2.55, +2.55]."""
    cur_yaw = float(ctx.current.tcp[5])
    delta_short = wrap_angle(target_yaw - cur_yaw)
    if abs(delta_short) < 0.8:
        return delta_short
    delta_alt = delta_short - 2.0 * np.pi if delta_short > 0.0 else delta_short + 2.0 * np.pi
    joints = ctx.current.joints
    if joints is None or len(joints) < 7:
        return delta_short
    q7 = float(joints[6])
    # Measured empirically across Panda wrist kinematics: increasing tcp_yaw decreases q7
    q7_short = q7 - delta_short
    q7_alt = q7 - delta_alt
    lim = 2.55
    short_ok = abs(q7_short) <= lim
    alt_ok = abs(q7_alt) <= lim
    if short_ok and not alt_ok:
        return delta_short
    if alt_ok and not short_ok:
        return delta_alt
    if not short_ok and not alt_ok:
        return delta_short if abs(q7_short) <= abs(q7_alt) else delta_alt
    return delta_short


def safe_move(
    ctx: Any,
    xyz: Any,
    rpy: Any = None,
    *,
    gripper: int = 1,
    tolerance_m: float = 0.007,
    max_step_m: float = 0.025,
    max_ticks: int = 140,
    rotation_tolerance_rad: float = 0.075,
    tracker: TrialTracker | None = None,
    plane_z: float | None = None,
    yaw_safe: bool = False,
) -> bool:
    """Move TCP safely with table-relative Z floor, optional Joint-7-safe multi-step yaw, and reset checks."""
    target_xyz = np.asarray(xyz, dtype=float).copy()
    if plane_z is not None:
        target_xyz[2] = max(float(plane_z) + 0.007, float(target_xyz[2]))

    # If a large yaw rotation is requested, step through Joint-7-safe intermediate yaw waypoints!
    if yaw_safe and rpy is not None:
        tgt_rpy = np.asarray(rpy, dtype=float)
        delta_yaw = _choose_j7_safe_yaw_delta(ctx, float(tgt_rpy[2]))
        if abs(delta_yaw) > 1.15:
            cur_xyz = np.asarray(ctx.current.tcp[:3], float)
            cur_yaw = float(ctx.current.tcp[5])
            n_seg = max(2, int(np.ceil(abs(delta_yaw) / 0.95)))
            for k in range(1, n_seg):
                frac = k / n_seg
                mid_xyz = cur_xyz + frac * (target_xyz - cur_xyz)
                mid_yaw = wrap_angle(cur_yaw + frac * delta_yaw)
                mid_rpy = np.array([tgt_rpy[0], tgt_rpy[1], mid_yaw], dtype=float)
                try:
                    ctx.move(
                        mid_xyz,
                        mid_rpy,
                        gripper=int(gripper),
                        tolerance_m=max(0.012, float(tolerance_m)),
                        max_ticks=max(45, int(max_ticks // n_seg)),
                        max_step_m=float(max_step_m),
                        rotation_tolerance_rad=0.08,
                    )
                except NeedObservation:
                    if tracker is not None:
                        tracker.check(ctx)
                if tracker is not None:
                    tracker.check(ctx)

    try:
        ctx.move(
            target_xyz,
            rpy,
            gripper=int(gripper),
            tolerance_m=float(tolerance_m),
            max_ticks=int(max_ticks),
            max_step_m=float(max_step_m),
            rotation_tolerance_rad=float(rotation_tolerance_rad),
        )
        if tracker is not None:
            tracker.check(ctx)
        return True
    except NeedObservation:
        if tracker is not None:
            tracker.check(ctx)
        return False


def clear_sightline(ctx: Any, plane_z: float, tracker: TrialTracker) -> None:
    """Move an empty gripper up to high clearance to unblock front-camera sightline."""
    cur = ctx.current.tcp
    z_clear = max(float(cur[2]), plane_z + 0.48)
    safe_move(
        ctx,
        [cur[0], cur[1], z_clear],
        top_down(float(cur[5])),
        gripper=1,
        max_step_m=0.032,
        max_ticks=60,
        tracker=tracker,
        plane_z=plane_z,
    )
    safe_hold(ctx, 3, 1, tracker)


def reachability_score(
    xy: np.ndarray,
    base_xy: np.ndarray,
    table_bounds: tuple[float, float, float, float] | None = None,
) -> float:
    """E(3)-equivariant base-radial & live-table-bounds reachability score (higher is better)."""
    p = np.asarray(xy, float)[:2]
    r = float(np.linalg.norm(p - base_xy))
    # Panda base column extends to ~0.16m; tabletop poses below r=0.20m risk self-collision/IK stall
    if r < 0.20 or r > 0.80:
        return -12.0 - abs(r - 0.48) * 18.0
    pen = 0.0
    if r < 0.25:
        pen += (0.25 - r) * 16.0
    if r > 0.68:
        pen += (r - 0.68) * 18.0
    if table_bounds is not None:
        x0, x1, y0, y1 = table_bounds
        margin = 0.03
        if p[0] < x0 + margin:
            pen += (x0 + margin - p[0]) * 14.0
        if p[0] > x1 - margin:
            pen += (p[0] - (x1 - margin)) * 14.0
        if p[1] < y0 + margin:
            pen += (y0 + margin - p[1]) * 14.0
        if p[1] > y1 - margin:
            pen += (p[1] - (y1 - margin)) * 14.0
    return 1.0 - pen


def _point_to_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    ab2 = float(ab @ ab)
    if ab2 < 1e-8:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(((p - a) @ ab) / ab2, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def _segment_to_segment_dist(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> float:
    """Approximate 2D segment-to-segment distance via dense sampling along both segments."""
    ts = np.linspace(0.0, 1.0, 7)
    d_min = 1e9
    for t in ts:
        pa = a0 + t * (a1 - a0)
        d_min = min(d_min, _point_to_segment_dist(pa, b0, b1))
        pb = b0 + t * (b1 - b0)
        d_min = min(d_min, _point_to_segment_dist(pb, a0, a1))
    return d_min


def obstacle_clearance_penalty(
    tcp_xy: np.ndarray,
    head_xy: np.ndarray,
    scene: SceneState,
    *,
    ignore_tool_xy: np.ndarray | None = None,
    ignore_ball: bool = False,
    ignore_cue: bool = False,
    ignore_ramp: bool = False,
) -> float:
    """Compute smooth collision penalty against ALL unused tabletop props (ramp, cue, ball, unused tools).

    Protects both the robot gripper palm at tcp_xy AND the shaft segment tcp_xy -> head_xy so
    unused tools/props are NEVER bumped (MoveCube native rule: moving an unused tool fails!).
    """
    a = np.asarray(tcp_xy, float)[:2]
    b = np.asarray(head_xy, float)[:2]
    pen = 0.0

    # 1. Ramp wedge obstacle
    if not ignore_ramp and scene.ramp is not None:
        r_rad = 0.5 * max(
            scene.ramp.s_down_bounds[1] - scene.ramp.s_down_bounds[0],
            scene.ramp.s_lat_bounds[1] - scene.ramp.s_lat_bounds[0],
        )
        d_seg = _point_to_segment_dist(scene.ramp.center[:2], a, b)
        d_tcp = float(np.linalg.norm(scene.ramp.center[:2] - a))
        if d_seg < r_rad + 0.045:
            pen += 6.0 + 30.0 * (r_rad + 0.045 - d_seg)
        if d_tcp < r_rad + 0.075:
            pen += 6.0 + 30.0 * (r_rad + 0.075 - d_tcp)

    # 2. Cue + rail obstacle (post, pivot, AND shaft segment!)
    if not ignore_cue and scene.cue is not None:
        cue_tip = scene.cue.post_xyz[:2] + scene.cue.shaft_length_m * scene.cue.shaft_axis
        d_cue = _segment_to_segment_dist(a, b, scene.cue.post_xyz[:2], cue_tip)
        if d_cue < 0.065:
            pen += 6.0 + 40.0 * (0.065 - d_cue)
        d_piv_tcp = float(np.linalg.norm(scene.cue.pivot_xy[:2] - a))
        if d_piv_tcp < 0.11:
            pen += 5.0 + 35.0 * (0.11 - d_piv_tcp)

    # 3. Unused yellow ball obstacle (gripper palm clearance ~7.8cm, slender shaft clearance ~3.2cm)
    if not ignore_ball and scene.ball is not None:
        b_xy = scene.ball.center[:2]
        b_rad = float(scene.ball.radius_m)
        d_tcp_b = float(np.linalg.norm(b_xy - a))
        d_seg_b = _point_to_segment_dist(b_xy, a, b)
        if d_tcp_b < b_rad + 0.078:
            pen += 12.0 + 90.0 * (b_rad + 0.078 - d_tcp_b)
        if d_seg_b < b_rad + 0.032:
            pen += 8.0 + 60.0 * (b_rad + 0.032 - d_seg_b)

    # 4. All unused long tools on the table!
    for lt in scene.long_tools:
        if ignore_tool_xy is not None and float(np.linalg.norm(lt.handle_xyz[:2] - ignore_tool_xy[:2])) < 0.08:
            continue
        t_tip = lt.handle_xyz[:2] + lt.d_handle_to_head_tip * lt.axis
        d_tt = _segment_to_segment_dist(a, b, lt.handle_xyz[:2], t_tip)
        d_tcp_t = _point_to_segment_dist(a, lt.handle_xyz[:2], t_tip)
        if d_tcp_t < 0.075:
            pen += 9.0 + 60.0 * (0.075 - d_tcp_t)
        if d_tt < 0.035:
            pen += 6.0 + 45.0 * (0.035 - d_tt)

    return pen


def is_holding_object(ctx: Any, min_w: float = 0.004, max_w: float = 0.0365) -> bool:
    obs = ctx.current
    if obs is None or len(obs.fingers_m) == 0:
        return False
    w = float(np.mean(obs.fingers_m))
    return min_w < w < max_w


def grasp_long_tool(
    ctx: Any,
    tool: LongToolEstimate,
    scene: SceneState,
    tracker: TrialTracker,
    proto: AppearancePrototypes | None = None,
    max_retries: int = 2,
) -> HeldToolModel | None:
    """Grasp a tabletop long-tool handle with overhead wrist refinement, live re-localization, and verification."""
    pz = scene.plane_z
    z_transit = max(pz + 0.24, scene.max_obstacle_z + 0.065)
    cur_tool = tool

    for attempt in range(max_retries + 1):
        handle_xy = cur_tool.handle_xyz[:2].copy()
        ax = cur_tool.axis.copy()
        ax /= max(float(np.linalg.norm(ax)), 1e-6)
        z_top_est = float(cur_tool.handle_z_top)

        ax_ang = float(np.arctan2(ax[1], ax[0]))
        # Choose grasp yaw branch keeping Joint 7 closest to 0 (centered, maximum future rotation headroom!)
        cand_pos = wrap_angle(ax_ang)
        cand_neg = wrap_angle(ax_ang + np.pi)
        d_pos = _choose_j7_safe_yaw_delta(ctx, cand_pos)
        d_neg = _choose_j7_safe_yaw_delta(ctx, cand_neg)
        q7 = float(ctx.current.joints[6]) if (ctx.current.joints is not None and len(ctx.current.joints) >= 7) else 0.785
        if abs(q7 - d_pos) <= abs(q7 - d_neg):
            grasp_yaw = cand_pos
            tool_sign = 1.0
        else:
            grasp_yaw = cand_neg
            tool_sign = -1.0
        rpy_grasp = top_down(grasp_yaw)

        # 1. Safe transit & hover directly overhead for wrist refinement
        cur = ctx.current.tcp
        if cur[2] < z_transit - 0.02:
            safe_move(ctx, [cur[0], cur[1], z_transit], gripper=1, max_step_m=0.032, tracker=tracker, plane_z=pz)
        safe_move(ctx, [handle_xy[0], handle_xy[1], z_transit], rpy_grasp, gripper=1, max_step_m=0.032, tracker=tracker, plane_z=pz, yaw_safe=True)
        z_hover = max(z_top_est + 0.14, pz + 0.165)
        safe_move(ctx, [handle_xy[0], handle_xy[1], z_hover], rpy_grasp, gripper=1, max_step_m=0.026, tolerance_m=0.006, tracker=tracker, plane_z=pz)
        safe_hold(ctx, 2, 1, tracker)

        # 2. Overhead wrist refinement (~1-2mm precision)
        ref_xy, ref_z_top, ref_ax = refine_handle_overhead(ctx.current, handle_xy, pz, ax, z_top_est, proto=proto)
        if float(np.linalg.norm(ref_xy - handle_xy)) < 0.075:
            handle_xy = ref_xy
            z_top_est = ref_z_top
            ax = ref_ax
            ax_ang = float(np.arctan2(ax[1], ax[0]))
            grasp_yaw = wrap_angle(ax_ang if tool_sign > 0 else ax_ang + np.pi)
            rpy_grasp = top_down(grasp_yaw)

        handle_h = max(0.014, z_top_est - pz)
        z_grasp = max(pz + 0.011, z_top_est - 0.35 * handle_h - (0.002 if attempt > 0 else 0.0))
        safe_move(ctx, [handle_xy[0], handle_xy[1], z_top_est + 0.06], rpy_grasp, gripper=1, max_step_m=0.020, tolerance_m=0.004, tracker=tracker, plane_z=pz)
        ok_desc = safe_move(ctx, [handle_xy[0], handle_xy[1], z_grasp], rpy_grasp, gripper=1, max_step_m=0.012, tolerance_m=0.003, tracker=tracker, plane_z=pz)
        if not ok_desc and abs(float(ctx.current.tcp[2]) - z_grasp) > 0.015:
            safe_move(ctx, [handle_xy[0], handle_xy[1], z_grasp + 0.003], rpy_grasp, gripper=1, max_step_m=0.008, tolerance_m=0.005, max_ticks=60, tracker=tracker, plane_z=pz)
        safe_hold(ctx, 12, -1, tracker)

        tcp_at_grasp = ctx.current.tcp.copy()
        r_grasp = Rotation.from_euler("xyz", tcp_at_grasp[3:]).as_matrix()

        # 3. Lift straight up to transit clearance and verify rigid attachment
        safe_move(ctx, [tcp_at_grasp[0], tcp_at_grasp[1], z_transit], rpy_grasp, gripper=-1, max_step_m=0.020, tracker=tracker, plane_z=pz)
        safe_hold(ctx, 3, -1, tracker)

        if is_holding_object(ctx, min_w=0.004, max_w=0.036):
            head_w0 = np.array([cur_tool.head_xyz[0], cur_tool.head_xyz[1], cur_tool.head_xyz[2]], dtype=float)
            tip_xy0 = cur_tool.handle_xyz[:2] + cur_tool.d_handle_to_head_tip * cur_tool.axis
            tip_w0 = np.array([tip_xy0[0], tip_xy0[1], cur_tool.head_xyz[2]], dtype=float)
            head_ctr_local = r_grasp.T @ (head_w0 - tcp_at_grasp[:3])
            head_tip_local = r_grasp.T @ (tip_w0 - tcp_at_grasp[:3])

            r_now = Rotation.from_euler("xyz", ctx.current.tcp[3:]).as_matrix()
            exp_head = ctx.current.tcp[:3] + r_now @ head_ctr_local
            live_head = measure_held_tool_head_world(ctx.current, ctx.current.tcp[:3], exp_head, pz, search_radius=0.14)
            if live_head is not None and float(np.linalg.norm(live_head[:2] - exp_head[:2])) < 0.08:
                meas_local = r_now.T @ (live_head - ctx.current.tcp[:3])
                axial_meas = float(tool_sign * meas_local[0])
                axial_prior = float(tool_sign * head_ctr_local[0])
                if abs(axial_meas - axial_prior) < 0.04:
                    delta_ax = 0.4 * (axial_meas - axial_prior)
                    head_ctr_local[0] += tool_sign * delta_ax
                    head_tip_local[0] += tool_sign * delta_ax

            d_ctr = max(0.05, float(tool_sign * head_ctr_local[0]))
            d_tip = max(d_ctr + 0.015, float(tool_sign * head_tip_local[0]))
            return HeldToolModel(
                tool=cur_tool,
                tool_sign=tool_sign,
                grasp_z=float(tcp_at_grasp[2]),
                head_ctr_local=head_ctr_local,
                head_tip_local=head_tip_local,
                d_head_ctr=d_ctr,
                d_head_tip=d_tip,
                base_xy=scene.base_xy.copy(),
                table_bounds=scene.table_bounds,
            )

        safe_hold(ctx, 4, 1, tracker)
        if attempt < max_retries:
            clear_sightline(ctx, pz, tracker)
            fresh = parse_scene(ctx.current, perception=ctx.perception, plane_z=pz, proto=proto)
            exact = [t for t in fresh.long_tools if t.tool_class == tool.tool_class]
            cands = exact if exact else fresh.long_tools
            if cands:
                cur_tool = min(cands, key=lambda t: float(np.linalg.norm(t.handle_xyz[:2] - handle_xy)))
    return None


def grasp_ball(
    ctx: Any,
    ball: BallEstimate,
    scene: SceneState,
    tracker: TrialTracker,
    proto: AppearancePrototypes | None = None,
    max_retries: int = 2,
) -> tuple[bool, float]:
    """Grasp ball with overhead wrist refinement and live re-localization on retry."""
    pz = scene.plane_z
    z_transit = max(pz + 0.24, scene.max_obstacle_z + 0.065)
    b_xy = ball.center[:2].copy()
    b_rad = float(ball.radius_m)

    for attempt in range(max_retries + 1):
        rpy = top_down(float(ctx.current.tcp[5]))
        cur = ctx.current.tcp
        if cur[2] < z_transit - 0.02:
            safe_move(ctx, [cur[0], cur[1], z_transit], gripper=1, max_step_m=0.032, tracker=tracker, plane_z=pz)
        safe_move(ctx, [b_xy[0], b_xy[1], z_transit], rpy, gripper=1, max_step_m=0.032, tracker=tracker, plane_z=pz)
        safe_move(ctx, [b_xy[0], b_xy[1], pz + max(0.15, b_rad * 6.5)], rpy, gripper=1, max_step_m=0.028, tolerance_m=0.006, tracker=tracker, plane_z=pz)
        safe_hold(ctx, 2, 1, tracker)

        ref = refine_ball_overhead(ctx.current, b_xy, pz, b_rad, proto=proto)
        if ref is not None and float(np.linalg.norm(ref.center[:2] - b_xy)) < 0.08:
            b_xy = ref.center[:2].copy()
            b_rad = float(ref.radius_m)

        z_grasp = max(pz + 0.012, pz + b_rad + 0.001)
        safe_move(ctx, [b_xy[0], b_xy[1], z_grasp + 0.06], rpy, gripper=1, max_step_m=0.022, tolerance_m=0.004, tracker=tracker, plane_z=pz)
        safe_move(ctx, [b_xy[0], b_xy[1], z_grasp], rpy, gripper=1, max_step_m=0.012, tolerance_m=0.003, tracker=tracker, plane_z=pz)
        safe_hold(ctx, 10, -1, tracker)

        safe_move(ctx, [b_xy[0], b_xy[1], z_transit], rpy, gripper=-1, max_step_m=0.026, tracker=tracker, plane_z=pz)
        safe_hold(ctx, 2, -1, tracker)

        if is_holding_object(ctx, min_w=0.008, max_w=0.0385):
            live_b = find_ball(ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, views=("front",), base_xy=scene.base_xy, exclude_cube=scene.cube)
            if live_b is None or live_b.center[2] > pz + max(0.08, 3.0 * b_rad):
                return True, b_rad

        safe_hold(ctx, 4, 1, tracker)
        if attempt < max_retries:
            clear_sightline(ctx, pz, tracker)
            fresh = find_ball(ctx.current, pz, table_bounds=scene.table_bounds, proto=proto, base_xy=scene.base_xy, exclude_cube=scene.cube)
            if fresh is not None:
                b_xy = fresh.center[:2].copy()
                b_rad = float(fresh.radius_m)
    return False, b_rad


def grasp_cue_post(
    ctx: Any,
    cue: CueEstimate,
    scene: SceneState,
    tracker: TrialTracker,
    proto: AppearancePrototypes | None = None,
    max_retries: int = 2,
) -> tuple[bool, np.ndarray, float, float]:
    """Grasp elevated cue vertical post with overhead wrist refinement and live re-localization on retry."""
    pz = scene.plane_z
    cur_cue = cue

    for attempt in range(max_retries + 1):
        z_transit = max(pz + 0.28, cur_cue.post_z_max + 0.12)
        post_xy = cur_cue.post_xyz[:2].copy()
        post_z_max = float(cur_cue.post_z_max)
        ax_ang = float(np.arctan2(cur_cue.shaft_axis[1], cur_cue.shaft_axis[0]))

        cand_pos = wrap_angle(ax_ang)
        cand_neg = wrap_angle(ax_ang + np.pi)
        d_pos = _choose_j7_safe_yaw_delta(ctx, cand_pos)
        d_neg = _choose_j7_safe_yaw_delta(ctx, cand_neg)
        q7 = float(ctx.current.joints[6]) if (ctx.current.joints is not None and len(ctx.current.joints) >= 7) else 0.785
        if abs(q7 - d_pos) <= abs(q7 - d_neg):
            grasp_yaw = cand_pos
            tool_sign = 1.0
        else:
            grasp_yaw = cand_neg
            tool_sign = -1.0

        rpy = top_down(grasp_yaw)
        cur = ctx.current.tcp
        if cur[2] < z_transit - 0.02:
            safe_move(ctx, [cur[0], cur[1], z_transit], gripper=1, max_step_m=0.032, tracker=tracker, plane_z=pz)
        safe_move(ctx, [post_xy[0], post_xy[1], z_transit], rpy, gripper=1, max_step_m=0.032, tracker=tracker, plane_z=pz, yaw_safe=True)
        safe_move(ctx, [post_xy[0], post_xy[1], post_z_max + 0.10], rpy, gripper=1, max_step_m=0.024, tolerance_m=0.005, tracker=tracker, plane_z=pz)
        safe_hold(ctx, 2, 1, tracker)

        ref_xy, ref_z_max = refine_cue_post_overhead(ctx.current, post_xy, pz, post_z_max)
        if float(np.linalg.norm(ref_xy - post_xy)) < 0.065:
            post_xy = ref_xy
            post_z_max = ref_z_max

        post_h = max(0.05, post_z_max - pz)
        z_grasp = max(pz + 0.55 * post_h, post_z_max - min(0.026, 0.25 * post_h))
        safe_move(ctx, [post_xy[0], post_xy[1], z_grasp + 0.045], rpy, gripper=1, max_step_m=0.020, tolerance_m=0.004, tracker=tracker, plane_z=pz)
        safe_move(ctx, [post_xy[0], post_xy[1], z_grasp], rpy, gripper=1, max_step_m=0.012, tolerance_m=0.003, tracker=tracker, plane_z=pz)
        safe_hold(ctx, 10, -1, tracker)

        if is_holding_object(ctx, min_w=0.004, max_w=0.036):
            return True, np.array([post_xy[0], post_xy[1], z_grasp], dtype=float), grasp_yaw, tool_sign

        safe_hold(ctx, 4, 1, tracker)
        safe_move(ctx, [post_xy[0], post_xy[1], z_transit], rpy, gripper=1, max_step_m=0.028, tracker=tracker, plane_z=pz)
        if attempt < max_retries:
            fresh = parse_scene(ctx.current, perception=ctx.perception, plane_z=pz, proto=proto)
            if fresh.cue is not None:
                cur_cue = fresh.cue
    return False, np.array([cur_cue.post_xyz[0], cur_cue.post_xyz[1], cur_cue.post_xyz[2]], dtype=float), grasp_yaw, tool_sign
