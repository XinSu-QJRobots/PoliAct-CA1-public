"""Clearance-aware transit and stepped-cover top-boss grasp, reveal lift, and replace."""

from __future__ import annotations

from typing import Any, Sequence
import numpy as np

from poliact.contracts import ActionRejected, EpisodeEnded, NeedObservation
from poliact.perception.geometry import top_down

from .perception import (
    RevealAnalysis,
    StaticOccluder,
    canonical_grasp_yaw,
    get_robot_model,
    measure_top_boss,
)
from .tracking import TrackedCover


def _segment_dist_to_point_xy(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-9:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def _occluder_clearance_radius(occ: StaticOccluder, margin_m: float = 0.075) -> float:
    return 0.5 * float(np.hypot(occ.hi[0] - occ.lo[0], occ.hi[1] - occ.lo[1])) + margin_m


def _blocking_occluders(
    a_xy: np.ndarray,
    b_xy: np.ndarray,
    occluders: Sequence[StaticOccluder],
    transit_z: float,
) -> list[StaticOccluder]:
    out: list[StaticOccluder] = []
    for occ in occluders:
        if float(occ.hi[2]) + 0.04 <= transit_z:
            continue
        if _segment_dist_to_point_xy(a_xy, b_xy, occ.xyz[:2]) < _occluder_clearance_radius(occ):
            out.append(occ)
    return out


def move_with_clearance(
    ctx: Any,
    target_xy: np.ndarray,
    hover_z: float,
    analysis: RevealAnalysis,
    *,
    gripper: int = 1,
    rpy: np.ndarray | None = None,
) -> None:
    """Move TCP cleanly to (target_xy, hover_z) while avoiding all static occluders in C_free."""
    cur_xyz = np.asarray(ctx.current.tcp[:3], float)
    cur_xy = cur_xyz[:2]
    dst_xy = np.asarray(target_xy[:2], float)
    base_z = max(float(hover_z), float(cur_xyz[2]))

    blocking = _blocking_occluders(cur_xy, dst_xy, analysis.occluders, base_z)
    if blocking:
        max_occ_z = max(float(o.hi[2]) for o in blocking)
        clear_z = max_occ_z + 0.055

        # Strategy A: Rise vertically over all blocking occluders if kinematically reachable
        if clear_z <= 0.48:
            over_z = max(base_z, clear_z)
            try:
                if cur_xyz[2] < over_z - 0.015:
                    ctx.move([cur_xy[0], cur_xy[1], over_z], rpy, gripper=gripper, tolerance_m=0.012, max_step_m=0.03)
                ctx.move([dst_xy[0], dst_xy[1], over_z], rpy, gripper=gripper, tolerance_m=0.012, max_step_m=0.03)
                if abs(over_z - hover_z) > 0.01:
                    ctx.move([dst_xy[0], dst_xy[1], hover_z], rpy, gripper=gripper, tolerance_m=0.008, max_step_m=0.025)
                return
            except ActionRejected:
                cur_xyz = np.asarray(ctx.current.tcp[:3], float)
                cur_xy = cur_xyz[:2]

        # Strategy B: Lateral C_free bypass around the combined blocking occluder footprint
        if cur_xyz[2] < base_z - 0.015:
            ctx.move([cur_xy[0], cur_xy[1], base_z], rpy, gripper=gripper, tolerance_m=0.012, max_step_m=0.03)

        # Union XY bounding box of all blocking occluders (handles arbitrarily wide or multiple screens)
        blk_lo = np.min(np.array([o.lo[:2] for o in blocking], float), axis=0)
        blk_hi = np.max(np.array([o.hi[:2] for o in blocking], float), axis=0)
        blk_cen = 0.5 * (blk_lo + blk_hi)
        seg = dst_xy - cur_xy
        seg_n = float(np.linalg.norm(seg))
        if seg_n > 1e-4:
            perp = np.array([-seg[1], seg[0]], float) / seg_n
            # Project combined blocking box half-extent onto the perpendicular bypass direction + safety clearance
            half_ext = 0.5 * (blk_hi - blk_lo)
            proj_half = float(abs(perp[0]) * half_ext[0] + abs(perp[1]) * half_ext[1])
            lateral_offset = proj_half + 0.10
            wp_pos = blk_cen + lateral_offset * perp
            wp_neg = blk_cen - lateral_offset * perp

            # Score both sides by (blocking collisions, distance to E(3)-equivariant table center)
            def _side_score(wp: np.ndarray) -> tuple[int, float]:
                hits = len(_blocking_occluders(cur_xy, wp, analysis.occluders, base_z)) + len(
                    _blocking_occluders(wp, dst_xy, analysis.occluders, base_z)
                )
                return hits, float(np.linalg.norm(wp - analysis.table_center_xy))

            wp = wp_pos if _side_score(wp_pos) <= _side_score(wp_neg) else wp_neg
            ctx.move([wp[0], wp[1], base_z], rpy, gripper=gripper, tolerance_m=0.012, max_step_m=0.03)
        ctx.move([dst_xy[0], dst_xy[1], base_z], rpy, gripper=gripper, tolerance_m=0.008, max_step_m=0.028)
        if abs(base_z - hover_z) > 0.01:
            ctx.move([dst_xy[0], dst_xy[1], hover_z], rpy, gripper=gripper, tolerance_m=0.008, max_step_m=0.025)
        return

    # Clear straight path: rise to hover_z if below it, then traverse cleanly to dst_xy
    if cur_xyz[2] < hover_z - 0.015:
        ctx.move([cur_xy[0], cur_xy[1], hover_z], rpy, gripper=gripper, tolerance_m=0.010, max_step_m=0.03)
    ctx.move([dst_xy[0], dst_xy[1], hover_z], rpy, gripper=gripper, tolerance_m=0.008, max_step_m=0.028)


def operate_cover(
    ctx: Any,
    cover: TrackedCover,
    analysis: RevealAnalysis,
    neighbor_xys: Sequence[np.ndarray],
    *,
    is_final: bool,
    max_retries: int = 2,
) -> bool:
    """Grasp cover top boss, lift cleanly to reveal cube, and replace unless is_final."""
    robot_model = get_robot_model(ctx)
    hover_z = max(cover.top_z + 0.12, analysis.support_z + max(0.18, 2.5 * analysis.cover_height_m))

    for attempt in range(max_retries + 1):
        # 1. Move open gripper to overhead vantage directly above target cover (keeping wrist unwound)
        try:
            move_with_clearance(
                ctx,
                cover.xyz[:2],
                hover_z,
                analysis,
                gripper=1,
                rpy=top_down(canonical_grasp_yaw(float(ctx.current.tcp[5]))),
            )
        except (ActionRejected, NeedObservation):
            continue
        ctx.hold(2, 1)

        # 2. Measure live close-range top-boss geometry & neighbor-clear yaw from wrist RGB-D
        boss = measure_top_boss(
            ctx.current,
            cover.xyz[:2],
            analysis.support_z,
            robot_model=robot_model,
            neighbor_xys=neighbor_xys,
            occluders=analysis.occluders,
            cover_height_m=analysis.cover_height_m,
            cover_width_m=analysis.cover_width_m,
        )
        shoulder_floor = analysis.support_z + 0.010
        if boss is not None:
            target_xy = boss.center_xy.copy()
            top_z = float(boss.top_z)
            grasp_z = float(boss.grasp_z)
            if boss.shoulder_z is not None:
                shoulder_floor = float(boss.shoulder_z) + 0.004
            yaw = float(boss.yaw_rad)
            cover.xyz[0] = float(target_xy[0])
            cover.xyz[1] = float(target_xy[1])
            cover.top_z = top_z
        else:
            target_xy = cover.xyz[:2].copy()
            top_z = float(cover.top_z)
            grasp_z = float(top_z - np.clip(0.15 * analysis.cover_height_m, 0.008, 0.014))
            yaw = canonical_grasp_yaw(float(ctx.current.tcp[5]))

        # On retry after an empty close, preserve adaptive downward step strictly above the lower shoulder
        retry_dz = 0.002 * attempt
        if retry_dz > 0.0:
            grasp_z = max(shoulder_floor, grasp_z - retry_dz)

        rpy = top_down(yaw)
        pre_z = top_z + 0.075
        lift_z = min(0.46, max(top_z + 0.135, analysis.support_z + max(0.205, 2.8 * analysis.cover_height_m)))

        # 3. Align directly over the top boss and re-verify center while wrist view stays unobstructed
        try:
            ctx.move([target_xy[0], target_xy[1], pre_z], rpy, gripper=1, tolerance_m=0.004, max_step_m=0.022)
        except (ActionRejected, NeedObservation):
            continue

        if boss is not None:
            boss2 = measure_top_boss(
                ctx.current,
                target_xy,
                analysis.support_z,
                robot_model=robot_model,
                neighbor_xys=neighbor_xys,
                occluders=analysis.occluders,
                cover_height_m=analysis.cover_height_m,
                cover_width_m=analysis.cover_width_m,
            )
            if (
                boss2 is not None
                and float(np.linalg.norm(boss2.center_xy - target_xy)) <= 0.020
                and abs(float(boss2.top_z) - top_z) <= 0.008
            ):
                target_xy = boss2.center_xy.copy()
                top_z = float(boss2.top_z)
                if boss2.shoulder_z is not None:
                    shoulder_floor = float(boss2.shoulder_z) + 0.004
                grasp_z = float(boss2.grasp_z)
                if retry_dz > 0.0:
                    grasp_z = max(shoulder_floor, grasp_z - retry_dz)
                yaw = float(boss2.yaw_rad)
                rpy = top_down(yaw)
                cover.xyz[0] = float(target_xy[0])
                cover.xyz[1] = float(target_xy[1])
                cover.top_z = top_z

        # 4. Descend straight vertically onto the top grasp boss (strictly above lower shoulder)
        try:
            ctx.move(
                [target_xy[0], target_xy[1], grasp_z],
                rpy,
                gripper=1,
                tolerance_m=0.003,
                max_step_m=0.015,
            )
        except (ActionRejected, NeedObservation):
            cur_xy = np.asarray(ctx.current.tcp[:2], float)
            try:
                ctx.move([cur_xy[0], cur_xy[1], hover_z], rpy, gripper=1, tolerance_m=0.010, max_step_m=0.025)
            except (ActionRejected, NeedObservation):
                pass
            continue

        # 5. Close gripper firmly around the top boss and verify via proprioception
        ctx.hold(12, -1)
        finger_half_m = float(np.mean(ctx.current.fingers_m))
        if finger_half_m < 0.004:
            ctx.hold(6, 1)
            ctx.move([target_xy[0], target_xy[1], hover_z], rpy, gripper=1, tolerance_m=0.008, max_step_m=0.025)
            continue

        # 6. Lift straight vertically to reveal the hidden cube
        try:
            ctx.move(
                [target_xy[0], target_xy[1], lift_z],
                rpy,
                gripper=-1,
                tolerance_m=0.006,
                max_step_m=0.020,
            )
        except EpisodeEnded:
            cover.lifted = True
            return True
        except ActionRejected:
            # Clamp lift inside reach envelope if near upper kinematic boundary
            try:
                ctx.move(
                    [target_xy[0], target_xy[1], min(lift_z, float(ctx.current.tcp[2]) + 0.09)],
                    rpy,
                    gripper=-1,
                    tolerance_m=0.010,
                    max_step_m=0.020,
                )
            except EpisodeEnded:
                cover.lifted = True
                return True
            except ActionRejected:
                pass

        finger_after_lift = float(np.mean(ctx.current.fingers_m))
        if finger_after_lift < 0.004:
            ctx.hold(6, 1)
            continue

        cover.lifted = True

        # 7. Final container: hold at peak lift; if native EpisodeEnded did not fire, replace cleanly
        # so the caller can attempt any remaining legal candidate without leaving a held cover stranded
        if is_final:
            try:
                ctx.hold(10, -1)
                extra_z = min(0.48, lift_z + 0.04)
                if extra_z > float(ctx.current.tcp[2]) + 0.005:
                    ctx.move(
                        [target_xy[0], target_xy[1], extra_z],
                        rpy,
                        gripper=-1,
                        tolerance_m=0.008,
                        max_step_m=0.020,
                    )
                ctx.hold(10, -1)
            except EpisodeEnded:
                return True
            except ActionRejected:
                try:
                    ctx.hold(10, -1)
                except EpisodeEnded:
                    return True
            # Still non-terminal after peak dwell: place cleanly back and ALWAYS open jaws so the arm
            # never moves to a subsequent recovery candidate while still holding a previous cover
            try:
                ctx.move(
                    [target_xy[0], target_xy[1], grasp_z + 0.009],
                    rpy,
                    gripper=-1,
                    tolerance_m=0.004,
                    max_step_m=0.015,
                )
            except ActionRejected:
                pass
            try:
                ctx.hold(10, 1)
                cur_xy = np.asarray(ctx.current.tcp[:2], float)
                ctx.move(
                    [cur_xy[0], cur_xy[1], lift_z],
                    rpy,
                    gripper=1,
                    tolerance_m=0.008,
                    max_step_m=0.025,
                )
            except (EpisodeEnded, ActionRejected):
                pass
            return True

        # 8. Non-final container: brief peak dwell to reveal cube, then replace cleanly on origin
        ctx.hold(8, -1)
        release_z = grasp_z + 0.009
        ctx.move(
            [target_xy[0], target_xy[1], release_z],
            rpy,
            gripper=-1,
            tolerance_m=0.004,
            max_step_m=0.015,
        )
        ctx.hold(10, 1)
        ctx.move(
            [target_xy[0], target_xy[1], lift_z],
            rpy,
            gripper=1,
            tolerance_m=0.008,
            max_step_m=0.025,
        )
        return True

    return False
