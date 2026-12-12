"""Entrypoint policy for RoboMME-Plus task SwingXtimes."""

from __future__ import annotations

import numpy as np

from poliact.contracts import EpisodeEnded, NeedObservation
from poliact.control import inspect_workspace
from poliact.perception.geometry import top_down
from poliact.runtime import EpisodeContext

from .instruction import parse_swing_goal
from .manipulation import (
    choose_safe_place_xy,
    pick_target_cube,
    press_stop_button,
    put_down_cube_safely,
    visit_target_ring,
)
from .ring_tracker import DualRingTracker
from .scene_perception import (
    InitialScene,
    WorkspaceFrame,
    capture_ring_baseline,
    classify_initial_scene,
    detect_live_volumetric,
    detect_map_button_candidate,
    select_target_cube,
)

ACTION_SPACE = "joint_servo"


def _merge_ring_pool(
    pool: list[dict],
    new_rings: list[dict],
) -> None:
    """Merge newly observed target ring candidates into a deduplicated cross-vantage pool."""
    for r in new_rings:
        rxy = np.asarray(r["xyz"], float)[:2]
        rad = float(r.get("radius_m", 0.036))
        merged = False
        for i, existing in enumerate(pool):
            exy = np.asarray(existing["xyz"], float)[:2]
            erad = float(existing.get("radius_m", 0.036))
            if float(np.linalg.norm(rxy - exy)) <= max(0.045, 0.85 * (rad + erad)):
                if float(r.get("score", 0.0)) > float(existing.get("score", 0.0)):
                    pool[i] = r
                merged = True
                break
        if not merged:
            pool.append(r)


def _finalize_merged_rings(
    obs,
    frame: WorkspaceFrame,
    ring_pool: list[dict],
) -> dict[str, dict]:
    """Select the 2 best distinct rings from cross-vantage pool and assign left/right."""
    if len(ring_pool) < 2:
        return {}
    ranked = sorted(ring_pool, key=lambda r: float(r.get("score", 0.0)), reverse=True)
    chosen: list[dict] = []
    for rc in ranked:
        if all(
            float(np.linalg.norm(np.asarray(rc["xyz"], float)[:2] - np.asarray(x["xyz"], float)[:2]))
            > max(0.045, 0.85 * (float(rc.get("radius_m", 0.036)) + float(x.get("radius_m", 0.036))))
            for x in chosen
        ):
            chosen.append(rc)
        if len(chosen) == 2:
            break
    if len(chosen) < 2:
        return {}
    p0 = float(np.dot(np.asarray(chosen[0]["xyz"], float) - frame.support_center, frame.left_axis))
    p1 = float(np.dot(np.asarray(chosen[1]["xyz"], float) - frame.support_center, frame.left_axis))
    left_r, right_r = (chosen[0], chosen[1]) if p0 >= p1 else (chosen[1], chosen[0])
    out: dict[str, dict] = {}
    for side, rdict in (("left", left_r), ("right", right_r)):
        if rdict.get("baseline") is None:
            rdict = dict(rdict)
            rdict["baseline"] = capture_ring_baseline(
                obs,
                np.asarray(rdict["xyz"], float)[:2],
                frame,
                ring_top_z=float(rdict["top_z"]),
                radius_m=float(rdict.get("radius_m", 0.036)),
            )
        out[side] = rdict
    return out


def _ground_initial_scene_with_recovery(
    ctx: EpisodeContext,
    target_color: str | None,
) -> InitialScene | None:
    """Ground rings, target cube, and stop button with cross-vantage merging & non-destructive recovery."""
    tcp0 = np.asarray(ctx.current.tcp, float).copy()
    merged_frame: WorkspaceFrame | None = None
    ring_pool: list[dict] = []
    best_button: dict | None = None
    merged_cubes: list[dict] = []
    best_target_cube: dict | None = None
    best_target_score: float = -1e9

    for attempt in range(5):
        try:
            sc = classify_initial_scene(ctx, ctx.current, target_color=target_color)
            if merged_frame is None:
                merged_frame = sc.frame
            ring_list = list(sc.rings.values()) if sc.rings else list(sc.ring_candidates or [])
            _merge_ring_pool(ring_pool, ring_list)
            if sc.button is not None:
                if best_button is None or float(sc.button.get("score", 0.0)) > float(best_button.get("score", 0.0)):
                    best_button = sc.button
            if sc.cubes:
                for c in sc.cubes:
                    cxy = np.asarray(c["xyz"], float)[:2]
                    if all(float(np.linalg.norm(cxy - np.asarray(e["xyz"], float)[:2])) > 0.03 for e in merged_cubes):
                        merged_cubes.append(c)
            if sc.target_cube is not None:
                cand_score = float(sc.target_cube.get("color_match_score", 0.0))
                # Retain highest target-color match score across vantages so a later partial vantage
                # showing only a distractor cannot overwrite an earlier strong color match.
                if best_target_cube is None or cand_score > best_target_score + 0.05:
                    best_target_cube = sc.target_cube
                    best_target_score = cand_score

            merged_rings = _finalize_merged_rings(ctx.current, merged_frame, ring_pool)
            if best_target_cube is None and merged_cubes:
                best_target_cube = select_target_cube(ctx.current, merged_cubes, target_color, merged_frame)
            if len(merged_rings) == 2 and best_target_cube is not None:
                return InitialScene(
                    frame=merged_frame,
                    rings=merged_rings,
                    button=best_button,
                    cubes=merged_cubes,
                    target_cube=best_target_cube,
                )
        except Exception:
            pass

        # Non-destructive multi-vantage shifts (all SE(3)-equivariant via support_normal & left_axis)
        if attempt == 0:
            ctx.hold(2, 1)
        elif attempt == 1:
            up = merged_frame.support_normal if merged_frame is not None else np.array([0.0, 0.0, 1.0])
            p = tcp0[:3] + 0.045 * up
            try:
                ctx.move(p, top_down(0.0), gripper=1, max_step_m=0.025, max_ticks=30)
                ctx.hold(2, 1)
            except NeedObservation:
                ctx.hold(2, 1)
        elif attempt == 2 and merged_frame is not None:
            p = tcp0[:3] + 0.07 * merged_frame.left_axis + 0.04 * merged_frame.support_normal
            try:
                ctx.move(p, top_down(0.0), gripper=1, max_step_m=0.025, max_ticks=35)
                ctx.hold(2, 1)
            except NeedObservation:
                ctx.hold(2, 1)
        elif attempt == 3 and merged_frame is not None:
            p = tcp0[:3] - 0.07 * merged_frame.left_axis + 0.04 * merged_frame.support_normal
            try:
                ctx.move(p, top_down(0.0), gripper=1, max_step_m=0.025, max_ticks=35)
                ctx.hold(2, 1)
            except NeedObservation:
                ctx.hold(2, 1)
        else:
            try:
                inspect_workspace(ctx, settle_ticks=2, max_ticks=40, step_m=0.025)
            except NeedObservation:
                ctx.hold(2, 1)

    if merged_frame is None:
        return None
    merged_rings = _finalize_merged_rings(ctx.current, merged_frame, ring_pool)
    if best_target_cube is None and merged_cubes:
        best_target_cube = select_target_cube(ctx.current, merged_cubes, target_color, merged_frame)
    return InitialScene(
        frame=merged_frame,
        rings=merged_rings,
        button=best_button,
        cubes=merged_cubes,
        target_cube=best_target_cube,
    )


def run_episode(sim, reset_packet: dict) -> dict:
    """Execute one SwingXtimes episode from live calibrated RGB-D observations."""
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    ctx.enable_motion_recovery()
    tracker: DualRingTracker | None = None

    try:
        plan = parse_swing_goal(ctx.current.goal)
        ctx.log(
            "plan",
            cube_color=plan.cube_color,
            swing_order=list(plan.swing_order),
            repetitions=plan.repetitions,
        )

        tcp0_xy = np.asarray(ctx.current.tcp[:2], float).copy()
        scene = _ground_initial_scene_with_recovery(ctx, target_color=plan.cube_color)
        if scene is None or len(scene.rings) != 2 or scene.target_cube is None:
            ctx.log(
                "grounding_incomplete",
                rings=len(scene.rings) if scene else 0,
                has_cube=bool(scene and scene.target_cube is not None),
            )
            return {"summary": ctx.summary()}

        obstacle_top_z = max(
            [scene.frame.support_z + 0.04]
            + [float(c["top_z"]) for c in scene.cubes]
            + ([float(scene.button["top_z"])] if scene.button is not None else [])
        )
        ring_top_z = max(float(r["top_z"]) for r in scene.rings.values())

        # Start O(1) multi-view closed-population dual-ring tracker
        tracker = DualRingTracker(ctx, scene.frame, scene.rings)

        # Grasp target cube with top-surface anchoring and retry recovery
        grasp_state = pick_target_cube(
            ctx,
            scene.target_cube,
            scene.frame,
            target_color=plan.cube_color,
            obstacle_top_z=obstacle_top_z,
            ring_top_z=ring_top_z,
            tracker=tracker,
        )

        # Execute N full alternating round-trip swing cycles (2N verified target visits)
        visit_sequence: list[str] = []
        for _ in range(plan.repetitions):
            visit_sequence.append(plan.swing_order[0])
            visit_sequence.append(plan.swing_order[1])

        completed_visits = 0
        max_steps = int(ctx.current.max_steps or 0)
        finish_reserve = 95
        aborted_swings = False

        for visit_idx, side in enumerate(visit_sequence):
            remaining_visits = len(visit_sequence) - visit_idx
            ok = False
            for retry in range(3):
                if max_steps > 0 and (max_steps - int(ctx.current.ref.step)) <= finish_reserve:
                    aborted_swings = True
                    break
                if max_steps > 0:
                    avail = max(40, max_steps - int(ctx.current.ref.step) - finish_reserve)
                    visit_cap = int(min(260, max(60, avail // max(1, remaining_visits) + 80)))
                else:
                    visit_cap = 240

                try:
                    ok, grasp_state = visit_target_ring(
                        ctx,
                        tracker,
                        side,
                        grasp_state,
                        scene.frame,
                        target_color=plan.cube_color,
                        obstacle_top_z=obstacle_top_z,
                        max_visit_steps=visit_cap,
                    )
                except NeedObservation:
                    ok = False

                if ok:
                    completed_visits += 1
                    break

                # Clear occlusion briefly above high SE(3)-equivariant vantage before retrying the SAME side
                if retry < 2:
                    vantage = (
                        scene.frame.support_center
                        + max(grasp_state.transit_z + 0.14 - scene.frame.support_z, 0.28) * scene.frame.support_normal
                    )
                    try:
                        ctx.move(vantage, top_down(grasp_state.grasp_yaw), gripper=-1, max_step_m=0.026, max_ticks=60)
                        ctx.hold(2, -1)
                    except NeedObservation:
                        pass

            ctx.log("visit", index=visit_idx, side=side, ok=ok, completed=completed_visits)
            if not ok or aborted_swings:
                # Never break left/right alternation by silently skipping an uncompleted visit
                break

        # Safely put down the cube away from the stop button, rings, and live distractor cubes
        placed_xy: np.ndarray | None = None
        if plan.put_down:
            ring_pos = tracker.latest_known_positions()
            live_btn, live_cubes = detect_live_volumetric(ctx, ctx.current, scene.frame, target_color=plan.cube_color)
            active_button = scene.button if scene.button is not None else live_btn
            other_cubes = [
                c
                for c in (live_cubes if live_cubes else scene.cubes)
                if c is not scene.target_cube
                and float(np.linalg.norm(np.asarray(c["xyz"], float)[:2] - np.asarray(ctx.current.tcp[:2], float))) > 0.05
            ]
            reachable_anchors = (
                [tcp0_xy]
                + [np.asarray(r["xyz"], float)[:2] for r in scene.rings.values()]
                + [np.asarray(c["xyz"], float)[:2] for c in scene.cubes]
            )
            place_xy = choose_safe_place_xy(
                scene.frame,
                grasp_state,
                button_info=active_button,
                ring_positions=ring_pos,
                ring_radii=tracker.radii,
                other_cubes=other_cubes,
                reachable_anchor_xys=reachable_anchors,
            )
            placed_xy = place_xy.copy()
            put_down_cube_safely(ctx, place_xy, scene.frame, grasp_state)

        # Press stop button with empty closed hand (with late re-detection & MAP fallback to avoid 0-EV abstention)
        if plan.press_button:
            button_info = scene.button
            if button_info is None:
                try:
                    inspect_workspace(ctx, settle_ticks=2, max_ticks=80, step_m=0.028)
                except NeedObservation:
                    pass
                button_info, _ = detect_live_volumetric(
                    ctx, ctx.current, scene.frame, target_color=plan.cube_color, allow_sole_button=True
                )
            if button_info is None:
                # MAP fallback: press the highest-posterior remaining non-placed-cube volumetric candidate
                excl = [placed_xy] if placed_xy is not None else []
                button_info = detect_map_button_candidate(
                    ctx, ctx.current, scene.frame, exclude_xys=excl, target_color=plan.cube_color
                )
            if button_info is not None:
                press_stop_button(ctx, button_info, scene.frame)

    except (EpisodeEnded, NeedObservation):
        pass
    finally:
        if tracker is not None:
            tracker.stop()

    return {"summary": ctx.summary()}
