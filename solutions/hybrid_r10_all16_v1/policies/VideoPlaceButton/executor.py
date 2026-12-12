"""Closed-loop pick-and-place execution with live ring re-grounding and upward retreat."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from poliact.contracts import (
    ActionRejected,
    Detection,
    EpisodeEnded,
    NeedObservation,
    SkillStatus,
    UncertainAction,
)
from poliact.control import grasp, inspect_workspace, place, release_recovery

from .ring_tracker import fit_live_ring_motion_model, query_live_target_ring
from .scene_perception import (
    detect_volumetric_objects,
    estimate_support_z,
    match_cube_by_color,
)


def _cube_on_target(
    cube_det: Detection | None,
    target_xy: np.ndarray,
    ring_diameter_m: float,
) -> bool:
    if cube_det is None:
        return False
    dist = float(np.linalg.norm(np.asarray(cube_det.xyz[:2], dtype=float) - target_xy))
    return dist <= max(0.032, 0.50 * ring_diameter_m)


def _find_live_cube(
    ctx: Any,
    target_color: str,
    support_z: float,
    *,
    excluded_button_xys: Sequence[np.ndarray] | None = None,
    reference_rgb: np.ndarray | None = None,
    allow_map_fallback: bool = False,
) -> Detection | None:
    cubes, _ = detect_volumetric_objects(
        ctx.perception,
        ctx.current,
        support_z,
        excluded_button_xys=excluded_button_xys,
    )
    return match_cube_by_color(
        cubes,
        target_color,
        reference_rgb=reference_rgb,
        allow_map_fallback=allow_map_fallback,
    )


def _safe_inspect(ctx: Any, *, step_reserve: int = 30) -> str | None:
    """Run inspect_workspace while handling all runtime control exceptions cleanly."""
    try:
        inspect_workspace(ctx, settle_ticks=2, step_reserve=step_reserve)
        return None
    except EpisodeEnded:
        return "terminal"
    except UncertainAction as exc:
        ctx.log("inspect_uncertain_action", reason=str(exc))
        return "uncertain_action"
    except (ActionRejected, NeedObservation) as exc:
        ctx.log("inspect_rejected", reason=str(exc))
        return None


def _safe_release_recovery(ctx: Any, *, retreat_m: float) -> str | None:
    """Run release_recovery while handling all runtime control exceptions cleanly."""
    try:
        release_recovery(ctx, retreat_m=retreat_m)
        return None
    except EpisodeEnded:
        return "terminal"
    except UncertainAction as exc:
        ctx.log("release_uncertain_action", reason=str(exc))
        return "uncertain_action"
    except (ActionRejected, NeedObservation) as exc:
        ctx.log("release_rejected", reason=str(exc))
        return None


def _acquire_observed_target_ring(
    ctx: Any,
    session_name: str,
    track_id: str,
    *,
    support_z: float,
    gripper_state: int,
    max_wait_cycles: int = 3,
) -> tuple[Any | None, str | None]:
    """Wait/re-observe until the live tracked target ring is freshly observed & actionable."""
    for cycle in range(max_wait_cycles):
        ent = query_live_target_ring(ctx, session_name, track_id, observed_only=True)
        if ent is not None:
            return ent, None
        if ctx.current.terminal is not None:
            return None, "terminal"
        if ctx.current.steps_left is not None and ctx.current.steps_left < 20:
            return None, "low_step_budget"
        try:
            if cycle == 0:
                ctx.hold(3, gripper_state)
            else:
                # Lift relative to support_z or return to vantage to clear self-occlusion.
                if gripper_state >= 0:
                    inspect_workspace(ctx, settle_ticks=2, step_reserve=25)
                else:
                    lifted = ctx.current.tcp[:3].copy()
                    lifted[2] = max(float(lifted[2]) + 0.08, support_z + 0.28)
                    ctx.move(lifted, ctx.current.tcp[3:], gripper=-1, max_step_m=0.020)
                    ctx.hold(2, -1)
        except EpisodeEnded:
            return None, "terminal"
        except UncertainAction as exc:
            ctx.log("reobserve_uncertain_action", reason=str(exc))
            return None, "uncertain_action"
        except (ActionRejected, NeedObservation) as exc:
            ctx.log("reobserve_rejected", reason=str(exc))
            break

    ent = query_live_target_ring(ctx, session_name, track_id, observed_only=True)
    return ent, None


def execute_pick_and_place(
    ctx: Any,
    *,
    target_color: str,
    ring_session_name: str,
    target_track_id: str | None,
    ring_diameter_m: float,
    support_z: float,
    excluded_button_xys: Sequence[np.ndarray] | None = None,
    reference_rgb: np.ndarray | None = None,
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Execute verified pick, live target re-grounding, placement, release, and upward retreat."""
    ctx.enable_motion_recovery()

    if not target_track_id:
        return {"status": "aborted", "reason": "no_target_track_id"}

    outcome: dict[str, Any] = {"attempts": 0, "status": "incomplete"}

    for attempt in range(1, max_attempts + 1):
        if ctx.current.terminal is not None:
            outcome["status"] = "terminal"
            break
        if ctx.current.steps_left is not None and ctx.current.steps_left < 25:
            outcome["status"] = "low_step_budget"
            break

        outcome["attempts"] = attempt
        live_support_z = estimate_support_z(ctx.perception, ctx.current)
        eff_support_z = live_support_z if abs(live_support_z - support_z) < 0.03 else support_z

        # 1. Detect the live target cube (excluding physically identified button locations).
        cube_det = _find_live_cube(
            ctx,
            target_color,
            eff_support_z,
            excluded_button_xys=excluded_button_xys,
            reference_rgb=reference_rgb,
            allow_map_fallback=False,
        )
        if cube_det is None:
            stop = _safe_inspect(ctx, step_reserve=30)
            if stop is not None:
                outcome["status"] = stop
                break
            cube_det = _find_live_cube(
                ctx,
                target_color,
                eff_support_z,
                excluded_button_xys=excluded_button_xys,
                reference_rgb=reference_rgb,
                allow_map_fallback=True,
            )
            if cube_det is None:
                outcome["status"] = "cube_not_found"
                break

        # Query LIVE target ring position (never stale exec[0] snapshot).
        live_ring, stop = _acquire_observed_target_ring(
            ctx, ring_session_name, target_track_id, support_z=eff_support_z, gripper_state=1
        )
        if stop is not None:
            outcome["status"] = stop
            break

        if attempt > 1 and live_ring is not None:
            live_target_xy = np.asarray(live_ring.xyz[:2], dtype=float)
            if _cube_on_target(cube_det, live_target_xy, ring_diameter_m):
                outcome["status"] = "verified_on_target"
                break

        # Scale clearances dynamically to observed object height for C_free & Sim(3) equivariance.
        cube_top = float(cube_det.features.get("top_z", cube_det.xyz[2] + 0.5 * cube_det.size[2]))
        cube_h = max(0.020, cube_top - eff_support_z)
        contact_depth = float(np.clip(0.50 * cube_h, 0.010, 0.028))
        hover_m = float(np.clip(2.4 * cube_h, 0.08, 0.13))
        lift_m = float(np.clip(2.6 * cube_h, 0.09, 0.14))
        retreat_m = float(np.clip(2.4 * cube_h, 0.08, 0.13))

        # 2. Grasp with calibrated top-surface anchor and rectangle-aligned jaw yaw.
        try:
            g_res = grasp(
                ctx,
                cube_det,
                hover_m=hover_m,
                lift_m=lift_m,
                contact_depth_m=contact_depth,
                yaw_mode="top_rectangle",
                position_reference="top_surface",
                close_ticks=12,
                source_support_z=eff_support_z,
            )
        except EpisodeEnded:
            outcome["status"] = "terminal"
            break
        except UncertainAction as exc:
            ctx.log("grasp_uncertain_action", attempt=attempt, reason=str(exc))
            outcome["status"] = "uncertain_action"
            break
        except (NeedObservation, ActionRejected) as exc:
            ctx.log("grasp_recover", attempt=attempt, reason=str(exc))
            stop = _safe_release_recovery(ctx, retreat_m=retreat_m) or _safe_inspect(ctx, step_reserve=35)
            if stop is not None:
                outcome["status"] = stop
                break
            continue

        ctx.log("grasp_result", attempt=attempt, status=g_res.status.value, reason=g_res.reason, steps=g_res.steps_used)
        if g_res.status != SkillStatus.VERIFIED:
            stop = _safe_release_recovery(ctx, retreat_m=retreat_m) or _safe_inspect(ctx, step_reserve=35)
            if stop is not None:
                outcome["status"] = stop
                break
            continue

        # 3. Re-ground target ring LIVE after grasp (handles rings that moved/swapped during grasp!).
        live_ring, stop = _acquire_observed_target_ring(
            ctx, ring_session_name, target_track_id, support_z=eff_support_z, gripper_state=-1
        )
        if stop is not None:
            outcome["status"] = stop
            break
        if live_ring is None:
            ctx.log("live_ring_unobserved_after_grasp", attempt=attempt, track_id=target_track_id)
            stop = _safe_release_recovery(ctx, retreat_m=retreat_m) or _safe_inspect(ctx, step_reserve=35)
            if stop is not None:
                outcome["status"] = stop
                break
            continue

        # Fit live MotionModel if the tracked target ring is moving during execution.
        motion_model = fit_live_ring_motion_model(ctx, ring_session_name, target_track_id)

        def _live_ring_measure(_obs: Any) -> Any:
            fresh = query_live_target_ring(ctx, ring_session_name, target_track_id, observed_only=True)
            if fresh is None:
                raise NeedObservation(f"Target ring {target_track_id!r} temporarily unobserved during hover")
            return fresh

        # 4. Place onto LIVE observed target ring, release, and retreat upward (Official Public Rule).
        try:
            p_res = place(
                ctx,
                live_ring,
                hover_m=hover_m,
                retreat_m=retreat_m,
                settle_ticks=5,
                release_ticks=10,
                position_tolerance_m=0.006,
                clearance_z_m=0.002,
                motion_model=motion_model,
                measure_fn=_live_ring_measure,
            )
        except EpisodeEnded:
            outcome["status"] = "terminal"
            break
        except UncertainAction as exc:
            ctx.log("place_uncertain_action", attempt=attempt, reason=str(exc))
            outcome["status"] = "uncertain_action"
            break
        except (NeedObservation, ActionRejected) as exc:
            ctx.log("place_recover", attempt=attempt, reason=str(exc))
            stop = _safe_release_recovery(ctx, retreat_m=retreat_m)
            if stop is not None:
                outcome["status"] = stop
                break
            continue

        ctx.log("place_result", attempt=attempt, status=p_res.status.value, reason=p_res.reason, steps=p_res.steps_used)

        if ctx.current.terminal is not None:
            outcome["status"] = "terminal"
            break

        # 5. Ensure clear upward retreat and post-release settling for native evaluation.
        try:
            min_clear_z = eff_support_z + max(0.10, 2.8 * cube_h)
            if float(ctx.current.tcp[2]) < min_clear_z:
                retreat_pose = ctx.current.tcp[:3].copy()
                retreat_pose[2] = min_clear_z
                ctx.move(retreat_pose, ctx.current.tcp[3:], gripper=1, max_step_m=0.015)
            ctx.hold(6, 1)
        except EpisodeEnded:
            outcome["status"] = "terminal"
            break
        except UncertainAction as exc:
            ctx.log("retreat_uncertain_action", attempt=attempt, reason=str(exc))
            outcome["status"] = "uncertain_action"
            break
        except (ActionRejected, NeedObservation) as exc:
            ctx.log("retreat_rejected", attempt=attempt, reason=str(exc))

        if ctx.current.terminal is not None:
            outcome["status"] = "terminal"
            break

        # 6. Verify placement against the CURRENT LIVE tracked ring position (never stale exec[0]).
        post_cube = _find_live_cube(
            ctx,
            target_color,
            eff_support_z,
            excluded_button_xys=excluded_button_xys,
            reference_rgb=reference_rgb,
            allow_map_fallback=True,
        )
        post_ring = query_live_target_ring(ctx, ring_session_name, target_track_id, observed_only=False)
        live_check_xy = (
            np.asarray(post_ring.xyz[:2], dtype=float)
            if (post_ring is not None and getattr(post_ring, "xyz", None) is not None)
            else np.asarray(live_ring.xyz[:2], dtype=float)
        )
        if _cube_on_target(post_cube, live_check_xy, ring_diameter_m):
            outcome["status"] = "verified_on_target"
            break

        ctx.log("post_place_off_target", attempt=attempt, live_target_xy=np.round(live_check_xy, 4).tolist())
        if attempt < max_attempts:
            stop = _safe_inspect(ctx, step_reserve=45)
            if stop is not None:
                outcome["status"] = stop
                break

    outcome["terminal"] = ctx.current.terminal
    return outcome
