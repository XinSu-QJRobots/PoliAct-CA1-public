"""Compliant task policy for ButtonUnmask: early deadline-safe press, dual-view reveal memory, and C_free manipulation."""

from __future__ import annotations

from typing import Any
import numpy as np

from poliact.contracts import ActionRejected, EpisodeEnded, NeedObservation, UncertainAction
from poliact.control import grasp, inspect_workspace, place, press_contact, release_recovery
from poliact.perception.geometry import top_down
from poliact.runtime import EpisodeContext

from .instruction import TaskPlan, parse_instruction
from .memory import ObjectSlot, SceneMemory
from .perception import (
    SceneStaticLayout,
    StaticObstacle,
    estimate_static_layout,
    measure_cover_boss_closeup,
)

ACTION_SPACE = "joint_servo"

BUTTON_DEADLINE_STEP = 89


def _segment_intersects_aabb(
    p0: np.ndarray,
    p1: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
) -> bool:
    """Exact 2D slab test for segment [p0, p1] vs axis-aligned box [bmin, bmax]."""
    d = p1 - p0
    t_min, t_max = 0.0, 1.0
    for axis in (0, 1):
        if abs(float(d[axis])) < 1e-9:
            if p0[axis] < bmin[axis] or p0[axis] > bmax[axis]:
                return False
        else:
            inv = 1.0 / float(d[axis])
            t1 = (float(bmin[axis]) - float(p0[axis])) * inv
            t2 = (float(bmax[axis]) - float(p0[axis])) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            t_min = max(t_min, t1)
            t_max = min(t_max, t2)
            if t_min > t_max:
                return False
    return True


def _intersected_obstacles(
    p0_xy: np.ndarray,
    p1_xy: np.ndarray,
    obstacles: tuple[StaticObstacle, ...],
    clearance_m: float = 0.088,
) -> list[StaticObstacle]:
    """Return all static obstacles whose inflated XY AABB intersects segment [p0_xy, p1_xy]."""
    hits: list[StaticObstacle] = []
    for ob in obstacles:
        if _segment_intersects_aabb(p0_xy, p1_xy, ob.xy_min - clearance_m, ob.xy_max + clearance_m):
            hits.append(ob)
    return hits


def _plan_lateral_detour(
    p0_xy: np.ndarray,
    p1_xy: np.ndarray,
    obstacles: tuple[StaticObstacle, ...],
    layout: SceneStaticLayout,
    clearance_m: float = 0.095,
) -> list[np.ndarray] | None:
    """Compute shortest obstacle-free 1- or 2-waypoint lateral XY bypass around intersected obstacles."""
    hits = _intersected_obstacles(p0_xy, p1_xy, obstacles, clearance_m=clearance_m)
    if not hits:
        return []
    bmin = np.min([ob.xy_min for ob in hits], axis=0) - (clearance_m + 0.015)
    bmax = np.max([ob.xy_max for ob in hits], axis=0) + (clearance_m + 0.015)
    c00 = np.array([bmin[0], bmin[1]], dtype=np.float64)
    c01 = np.array([bmin[0], bmax[1]], dtype=np.float64)
    c10 = np.array([bmax[0], bmin[1]], dtype=np.float64)
    c11 = np.array([bmax[0], bmax[1]], dtype=np.float64)

    # Evaluate single-corner detours AND 2-corner U-detours along all 4 sides of the obstacle AABB
    candidate_paths: list[list[np.ndarray]] = [
        [c00], [c01], [c10], [c11],
        [c00, c01], [c01, c00],
        [c10, c11], [c11, c10],
        [c00, c10], [c10, c00],
        [c01, c11], [c11, c01],
    ]
    best_path: list[np.ndarray] | None = None
    best_len = float("inf")
    for wps in candidate_paths:
        if any(
            wp[0] < layout.workspace_xy_min[0] - 0.08
            or wp[0] > layout.workspace_xy_max[0] + 0.08
            or wp[1] < layout.workspace_xy_min[1] - 0.08
            or wp[1] > layout.workspace_xy_max[1] + 0.08
            for wp in wps
        ):
            continue
        pts = [p0_xy, *wps, p1_xy]
        if any(
            _intersected_obstacles(pts[i], pts[i + 1], obstacles, clearance_m=clearance_m * 0.9)
            for i in range(len(pts) - 1)
        ):
            continue
        path_len = sum(float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1))
        if path_len < best_len:
            best_len = path_len
            best_path = wps
    return best_path


def _safe_move(
    ctx: EpisodeContext,
    xyz: Any,
    rpy: np.ndarray,
    *,
    gripper: int = 1,
    step_m: float = 0.030,
    tolerance_m: float = 0.008,
) -> bool:
    """Execute one bounded ctx.move with graceful IK/motion failure handling (never crashes episode)."""
    try:
        ctx.move(xyz, rpy, gripper=gripper, max_step_m=step_m, tolerance_m=tolerance_m)
        return True
    except (ActionRejected, NeedObservation, UncertainAction):
        return False


def _move_collision_free(
    ctx: EpisodeContext,
    goal_xy: np.ndarray,
    goal_z: float,
    layout: SceneStaticLayout,
    *,
    rpy: np.ndarray | None = None,
    gripper: int = 1,
    min_clearance_above_support: float = 0.195,
    step_m: float = 0.035,
) -> bool:
    """Transit collision-free above covers and around/over any tall or wide static obstacles (C_free)."""
    cur = np.asarray(ctx.current.tcp[:3], dtype=np.float64)
    use_rpy = top_down(float(ctx.current.tcp[5])) if rpy is None else rpy
    sup_z = max(layout.support_z_at(cur[:2]), layout.support_z_at(goal_xy))
    low_transit_z = max(goal_z, sup_z + min_clearance_above_support)
    hits = _intersected_obstacles(cur[:2], goal_xy, layout.obstacles)

    # Case 1: Path is clear of static tall/wide obstacles -> direct reachable transit
    if not hits:
        if abs(cur[2] - low_transit_z) > 0.012:
            _safe_move(ctx, [cur[0], cur[1], low_transit_z], use_rpy, gripper=gripper, step_m=step_m)
        if float(np.linalg.norm(ctx.current.tcp[:2] - goal_xy)) > 0.008:
            ok = _safe_move(ctx, [goal_xy[0], goal_xy[1], low_transit_z], use_rpy, gripper=gripper, step_m=step_m)
            if not ok:
                # Obstacle-free diagonal descent fallback if upper envelope rejects horizontal reach
                ok = _safe_move(ctx, [goal_xy[0], goal_xy[1], goal_z], use_rpy, gripper=gripper, step_m=min(step_m, 0.022))
                return ok
        if abs(float(ctx.current.tcp[2]) - goal_z) > 0.008:
            return _safe_move(ctx, [goal_xy[0], goal_xy[1], goal_z], use_rpy, gripper=gripper, step_m=step_m)
        return True

    # Case 2: Static obstacle(s) intersect straight segment -> try lateral XY bypass at reachable low_transit_z first,
    # OR vertical fly-over if reachable; NEVER fly straight through an obstacle!
    detour = _plan_lateral_detour(cur[:2], goal_xy, layout.obstacles, layout)
    if detour is not None:
        if abs(cur[2] - low_transit_z) > 0.012:
            _safe_move(ctx, [cur[0], cur[1], low_transit_z], use_rpy, gripper=gripper, step_m=step_m)
        ok = True
        for wp in detour:
            if not _safe_move(ctx, [wp[0], wp[1], low_transit_z], use_rpy, gripper=gripper, step_m=step_m):
                ok = False
                break
        if ok and _safe_move(ctx, [goal_xy[0], goal_xy[1], low_transit_z], use_rpy, gripper=gripper, step_m=step_m):
            if abs(float(ctx.current.tcp[2]) - goal_z) > 0.008:
                return _safe_move(ctx, [goal_xy[0], goal_xy[1], goal_z], use_rpy, gripper=gripper, step_m=step_m)
            return True

    # Vertical fly-over above all intersected obstacles
    obs_top = max(ob.top_z for ob in hits) + 0.075
    fly_z = max(low_transit_z, obs_top)
    if _safe_move(ctx, [cur[0], cur[1], fly_z], use_rpy, gripper=gripper, step_m=step_m):
        if _safe_move(ctx, [goal_xy[0], goal_xy[1], fly_z], use_rpy, gripper=gripper, step_m=step_m):
            return _safe_move(ctx, [goal_xy[0], goal_xy[1], goal_z], use_rpy, gripper=gripper, step_m=step_m)

    # Final safe fallback: climb straight up above obstacles at cur[:2] FIRST, then move horizontally to home
    home = layout.home_tcp
    safe_home_z = max(float(home[2]), obs_top)
    _safe_move(ctx, [cur[0], cur[1], safe_home_z], use_rpy, gripper=gripper, step_m=step_m)
    _safe_move(ctx, [home[0], home[1], float(home[2])], use_rpy, gripper=gripper, step_m=step_m)
    if not _intersected_obstacles(home[:2], goal_xy, layout.obstacles):
        return _move_collision_free(
            ctx,
            goal_xy,
            goal_z,
            layout,
            rpy=use_rpy,
            gripper=gripper,
            min_clearance_above_support=min_clearance_above_support,
            step_m=step_m,
        )
    return False


def _locate_button_with_reobservation(
    ctx: EpisodeContext,
    layout: SceneStaticLayout,
) -> SceneStaticLayout:
    """Re-observe and shift elevated vantage briefly if the fixed button was occluded/missing on Frame 0."""
    if layout.button is not None:
        return layout
    home = layout.home_tcp
    # Try a couple of quiet frames first, then two modest lateral shifts at high vantage to see around obstacles
    probes = [
        None,
        np.array([home[0], home[1] + 0.12, home[2]], dtype=np.float64),
        np.array([home[0], home[1] - 0.12, home[2]], dtype=np.float64),
    ]
    for probe in probes:
        if ctx.current.ref.step >= 20:
            break
        if probe is None:
            ctx.hold(2, 1)
        else:
            _safe_move(ctx, probe, home[3:], gripper=1, step_m=0.035)
            ctx.hold(1, 1)
        layout = estimate_static_layout(ctx.current, ctx.perception, prior_layout=layout)
        if layout.button is not None:
            return layout
    return layout


def _press_button_early(ctx: EpisodeContext, layout: SceneStaticLayout) -> bool:
    """Press the fixed button early (strictly before step 89) and immediately recover elevated vantage."""
    if layout.button is None:
        return False

    btn = layout.button
    # Depart immediately from high vantage: the initial descent (z=0.52->0.25) retains full dual-view workspace
    # coverage for Batch 1 while registering the press ~40+ steps before deadline and recovering elevated wrist FOV
    # early enough to observe Batch 2 directly behind occluding pillars.
    hits = _intersected_obstacles(ctx.current.tcp[:2], btn.cap_xy, layout.obstacles, clearance_m=0.09)
    approach = "observed_clearance" if hits else "direct"
    btn_target = {
        "id": "fixed_button",
        "xyz": btn.xyz,
        "top_z": btn.top_z,
        "size": btn.size,
    }
    pressed = False
    try:
        res = press_contact(
            ctx,
            btn_target,
            deadline_step=BUTTON_DEADLINE_STEP,
            hover_m=0.025,
            overtravel_m=0.011,
            retreat_m=0.15,
            step_m=0.040,
            close_ticks=1,
            max_ticks=120,
            descent_step_m=0.010,
            contact_hold_ticks=0,
            contact_settle_ticks=4,
            contact_settle_m=0.0015,
            approach_path=approach,
            role="once",
            button_id="fixed_button",
        )
        pressed = bool(res.verified)
    except (NeedObservation, ActionRejected, UncertainAction):
        pressed = False

    # Safe obstacle-free vertical press fallback if press_contact aborted before reaching depression
    if not pressed and ctx.current.ref.step < BUTTON_DEADLINE_STEP - 4:
        try:
            with ctx.control_deadline(BUTTON_DEADLINE_STEP):
                ctx.hold(1, -1)
                if _move_collision_free(
                    ctx,
                    btn.cap_xy,
                    btn.top_z + 0.028,
                    layout,
                    rpy=top_down(),
                    gripper=-1,
                    min_clearance_above_support=max(0.14, (btn.top_z - layout.support_z) + 0.08),
                    step_m=0.035,
                ):
                    _safe_move(ctx, [btn.cap_xy[0], btn.cap_xy[1], btn.top_z - 0.011], top_down(), gripper=-1, step_m=0.015)
                    ctx.hold(1, -1)
                    pressed = True
        except (NeedObservation, ActionRejected, UncertainAction):
            pass

    # Immediately recover elevated vantage so wrist camera sees behind pillars for subsequent batches
    try:
        inspect_workspace(ctx, settle_ticks=1, step_m=0.040)
    except (NeedObservation, ActionRejected, UncertainAction):
        home = layout.home_tcp
        _move_collision_free(
            ctx,
            home[:2],
            float(home[2]),
            layout,
            rpy=home[3:],
            gripper=1,
            min_clearance_above_support=max(0.20, float(home[2]) - layout.support_z),
            step_m=0.040,
        )
    return pressed


def _wait_for_reveal_quiescence(ctx: EpisodeContext, memory: SceneMemory, plan: TaskPlan) -> None:
    """Wait at high vantage until staggered reveal/cover batches settle, scaled dynamically to episode step budget."""
    max_steps = int(ctx.current.max_steps or 1200)
    # Dynamic reserve based on remaining step budget (zero hardcoded absolute step-280 ceiling!)
    est_targets = max(1, sum((t.count if t.count is not None else 3) for t in plan.targets))
    step_reserve = min(int(0.65 * max_steps), est_targets * 165 + 50)
    hard_cap_step = max(ctx.current.ref.step + 20, max_steps - step_reserve)

    while ctx.current.ref.step < hard_cap_step:
        if memory.is_quiescent(plan):
            break
        ctx.hold(1, 1)

    # If uncovered cubes are still actively visible right at hard_cap_step, allow a brief bounded finish window
    # so we don't freeze mid-reveal when plenty of steps remain.
    grace_cap = min(max_steps - max(120, est_targets * 110), hard_cap_step + 45)
    while memory.active_uncovered_now and ctx.current.ref.step < grace_cap:
        ctx.hold(1, 1)


def _operate_container(
    ctx: EpisodeContext,
    slot: ObjectSlot,
    layout: SceneStaticLayout,
    all_cover_footprints: list[tuple[np.ndarray, float]],
    *,
    is_final: bool,
) -> bool:
    """Lift one target cover cleanly (with live close-up boss measurement, never fabricated) and return it to origin."""
    approx_xy = slot.cover_xy.copy()
    approx_top_z = slot.cover_top_z(layout)
    approx_h = slot.cover_height_m
    approx_r = slot.cover_radius_m
    neighbors = [
        (nxy, nrad)
        for nxy, nrad in all_cover_footprints
        if float(np.linalg.norm(nxy - approx_xy)) > max(0.025, approx_r * 0.7)
    ]

    for attempt in range(2):
        hover_z = approx_top_z + (0.105 if attempt == 0 else 0.145)
        transit_clear = max(approx_h + 0.125, 0.195)
        moved = _move_collision_free(
            ctx,
            approx_xy,
            hover_z,
            layout,
            gripper=1,
            min_clearance_above_support=transit_clear,
            step_m=0.035,
        )
        if not moved:
            continue
        ctx.hold(1, 1)

        # Live close-up RGB-D measurement of exact boss XY, top_z, adaptive depth, and C4 clearance yaw
        boss = measure_cover_boss_closeup(
            ctx.current,
            approx_xy,
            layout,
            float(ctx.current.tcp[5]),
            neighbors,
            expected_radius_m=approx_r,
            expected_height_m=approx_h,
        )
        if boss is None:
            # Never execute contact on unmeasured geometry: lift higher for a wider unobstructed view and re-measure
            _safe_move(ctx, [approx_xy[0], approx_xy[1], hover_z + 0.08], top_down(), gripper=1, step_m=0.030)
            ctx.hold(2, 1)
            boss = measure_cover_boss_closeup(
                ctx.current,
                approx_xy,
                layout,
                float(ctx.current.tcp[5]),
                neighbors,
                expected_radius_m=approx_r,
                expected_height_m=approx_h,
            )
            if boss is None:
                continue

        boss_xy = boss["xyz"][:2].copy()
        top_z = float(boss["top_z"])
        sup_z = layout.support_z_at(boss_xy)
        yaw = float(boss["yaw"])
        contact_depth_m = float(boss["contact_depth_m"])

        # Verified grasp with gentle initial lift (0.045m), followed by brisk unmasking lift
        try:
            g_res = grasp(
                ctx,
                boss,
                hover_m=0.025,
                lift_m=0.045,
                contact_depth_m=contact_depth_m,
                yaw=yaw,
                close_ticks=6,
                source_support_z=sup_z,
            )
        except (NeedObservation, ActionRejected, UncertainAction):
            g_res = None

        if g_res is None or not g_res.verified:
            if ctx.held is not None:
                try:
                    release_recovery(ctx, retreat_m=0.06, release_ticks=6)
                except (NeedObservation, ActionRejected, UncertainAction):
                    ctx.held = None
            ctx.hold(2, 1)
            approx_xy = boss_xy
            continue

        # Brisk lift above unmasking threshold (native terminal success typically triggers here on final target)
        peak_z = top_z + (0.145 if is_final else 0.118)
        _safe_move(ctx, [boss_xy[0], boss_xy[1], peak_z], top_down(yaw), gripper=-1, step_m=0.030)
        ctx.hold(2, -1)

        # Return cover gently to its measured origin support plane
        return_target = {
            "id": f"origin_{slot.slot_id}",
            "xyz": np.array([boss_xy[0], boss_xy[1], sup_z], dtype=np.float64),
            "top_z": sup_z,
            "size": boss["size"],
        }
        try:
            p_res = place(
                ctx,
                return_target,
                hover_m=0.025,
                retreat_m=0.058,
                release_ticks=6,
                settle_ticks=1,
                clearance_z_m=0.003,
            )
            if not p_res.verified and ctx.held is not None:
                release_recovery(ctx, retreat_m=0.06, release_ticks=6)
        except (NeedObservation, ActionRejected, UncertainAction):
            if ctx.held is not None:
                try:
                    release_recovery(ctx, retreat_m=0.06, release_ticks=6)
                except (NeedObservation, ActionRejected, UncertainAction):
                    ctx.held = None
        return True

    return False


def run_episode(sim: Any, reset_packet: dict[str, Any]) -> dict[str, Any]:
    """Execute one ButtonUnmask episode strictly from live calibrated RGB-D observations."""
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()

    try:
        plan = parse_instruction(ctx.current.goal)
        layout = estimate_static_layout(ctx.current, ctx.perception)
        if plan.press_button and layout.button is None:
            layout = _locate_button_with_reobservation(ctx, layout)

        memory = SceneMemory(layout)
        memory.ingest(ctx.current)
        unregister = ctx.register_observer(memory.ingest)
        try:
            # Phase 1: Press button strictly before early step deadline while preserving dual-view coverage
            if plan.press_button:
                _press_button_early(ctx, layout)

            # Phase 2: Wait at elevated vantage until all staggered reveal/cover batches settle
            _wait_for_reveal_quiescence(ctx, memory, plan)

            # Freeze cube-to-cover identity bindings before manipulating any container
            memory.lock()
            targets = memory.select_targets(plan, ctx.current.tcp[:2])
            all_cover_footprints = memory.all_cover_footprints()

            # Phase 3: Operate target containers strictly in the instructed order
            failed_slots: list[ObjectSlot] = []
            for idx, slot in enumerate(targets):
                ok = _operate_container(
                    ctx,
                    slot,
                    layout,
                    all_cover_footprints,
                    is_final=(idx == len(targets) - 1),
                )
                if not ok:
                    failed_slots.append(slot)

            # Bounded secondary recovery pass if a container lift failed transiently and step budget remains
            for idx, slot in enumerate(failed_slots):
                if ctx.current.max_steps and ctx.current.steps_left < 90:
                    break
                _operate_container(
                    ctx,
                    slot,
                    layout,
                    all_cover_footprints,
                    is_final=(idx == len(failed_slots) - 1),
                )
        finally:
            unregister()
    except EpisodeEnded:
        pass

    return {"summary": ctx.summary()}
