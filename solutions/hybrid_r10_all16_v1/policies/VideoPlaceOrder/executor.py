"""Collision-aware execution with continuous live target tracking, release, and upward retreat."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from poliact.contracts import Detection, EpisodeEnded, NeedObservation, Observation
from poliact.control import MotionModel, grasp, inspect_workspace, place, release_recovery
from poliact.perception.geometry import grasp_yaw, top_rectangle_yaw
from poliact.perception.scene import Perception
import poliact.tracker as trk

from .instruction import ParsedGoal
from .perception_utils import (
    SupportPlane,
    detect_cubes,
    detect_obstacles,
    detect_rings_on_frame,
    front_view_obs,
    match_cube_by_color,
)


def _wrap_angle(rad: float) -> float:
    return float(math.atan2(math.sin(rad), math.cos(rad)))


def _choose_collision_free_yaw(
    base_yaw: float,
    current_yaw: float,
    pick_xy: np.ndarray,
    place_xy: np.ndarray,
    obstacles: Sequence[Detection],
    finger_half_span_m: float = 0.055,
) -> float:
    """Choose between the two C4-equivalent cube grasp yaws (base_yaw and base_yaw + pi/2)
    to maximize open-finger clearance from nearby obstacles at both pick and place sites."""
    raw_candidates = [base_yaw, base_yaw + 0.5 * math.pi]
    candidates = [current_yaw + _wrap_angle(c - current_yaw) for c in raw_candidates]

    def _clearance_cost(yaw: float) -> tuple[float, float]:
        finger_axis = np.array([-math.sin(yaw), math.cos(yaw)], dtype=float)
        penalty = 0.0
        for site_xy in (pick_xy, place_xy):
            for obs_det in obstacles:
                obs_xy = np.asarray(obs_det.xyz[:2], dtype=float)
                vec = obs_xy - site_xy
                dist = float(np.linalg.norm(vec))
                obs_rad = 0.5 * max(float(obs_det.size[0]), float(obs_det.size[1]), 0.04)
                if dist < 0.02 or dist > obs_rad + finger_half_span_m + 0.045:
                    continue
                align = abs(float(np.dot(vec / dist, finger_axis)))
                margin = max(1e-3, dist - obs_rad)
                penalty += (align ** 2) / margin
        rot_cost = abs(_wrap_angle(yaw - current_yaw))
        return (penalty, rot_cost)

    return min(candidates, key=_clearance_cost)


def _compute_cube_grasp_yaw(
    ctx: Any,
    cube_det: Detection,
    place_xy: np.ndarray,
    obstacles: Sequence[Detection],
) -> float:
    """Estimate cube face-aligned yaw and pick the obstacle-clearing 90-degree symmetry branch."""
    current_yaw = float(ctx.current.tcp[5])
    base_yaw = current_yaw
    try:
        surf = ctx.perception.top_surface_anchor(ctx.current, cube_det)
        base_yaw = top_rectangle_yaw(ctx.current, surf, current_yaw)
    except Exception:
        try:
            base_yaw = grasp_yaw(cube_det, current_yaw)
        except Exception:
            base_yaw = current_yaw
    return _choose_collision_free_yaw(
        base_yaw,
        current_yaw,
        np.asarray(cube_det.xyz[:2], dtype=float),
        place_xy,
        obstacles,
    )


def _find_live_target_cube(
    perception: Perception,
    obs: Observation,
    parsed_goal: ParsedGoal,
    support_plane: SupportPlane,
    reference_rgb: np.ndarray | None = None,
) -> Detection:
    """Locate the instructed colored cube in the supplied live RGB-D observation."""
    cubes = detect_cubes(perception, obs, support_plane)
    cube = match_cube_by_color(
        cubes,
        parsed_goal.target_color,
        excluded_colors=parsed_goal.excluded_colors,
        reference_rgb=reference_rgb,
    )
    if cube is None:
        raise NeedObservation(f"Target {parsed_goal.target_color} cube not visible in live observation")
    return cube


class LiveTargetRingMonitor:
    """Continuously tracks the target ring across live execution steps and fits MotionModel if non-stationary."""

    def __init__(
        self,
        ctx: Any,
        live_session: trk.TrackingSession | None,
        target_label: str,
        initial_xyz: np.ndarray,
        ring_diam_m: float,
        support_plane: SupportPlane,
        allow_flush: bool,
    ) -> None:
        self.ctx = ctx
        self.session = live_session
        self.target_label = target_label
        self.ring_diam_m = float(ring_diam_m)
        self.support_plane = support_plane
        self.allow_flush = bool(allow_flush)
        self._last_ingested_idx: int = int(ctx.current.ref.index)
        self._motion = MotionModel()
        self._last_xyz: np.ndarray = np.asarray(initial_xyz, dtype=float).copy()
        self._last_obs_t: float = float(ctx.current.ref.time_s)
        self._motion.add(self._last_obs_t, self._last_xyz)
        self._unsub = ctx.register_observer(self._on_observation)

    def close(self) -> None:
        if self._unsub is not None:
            try:
                self._unsub()
            except Exception:
                pass
            self._unsub = None

    def _on_observation(self, obs: Observation) -> None:
        if obs.ref.phase != "execution":
            return
        # Ingest at ~5 Hz during live motion so execution tracking & MotionModel fitting stay fast and continuous.
        if self.session is not None and (obs.ref.step % 4 == 0):
            if int(obs.ref.index) > self._last_ingested_idx:
                try:
                    self.session.ingest(front_view_obs(obs))
                    self._last_ingested_idx = int(obs.ref.index)
                except Exception:
                    pass

    def _record_sample(self, time_s: float, xyz: np.ndarray) -> None:
        t = float(time_s)
        p = np.asarray(xyz, dtype=float)
        self._last_xyz = p.copy()
        if t > self._last_obs_t + 1e-4:
            self._last_obs_t = t
            try:
                self._motion.add(t, p)
            except ValueError:
                pass

    def _sync_motion_history(self, track_id: str) -> None:
        if self.session is None:
            return
        try:
            hr = self.session.history(track_id)
            for s in hr.samples:
                if s.xyz is not None and s.visibility == "observed" and float(s.time_s) > self._last_obs_t + 1e-4:
                    self._record_sample(float(s.time_s), np.asarray(s.xyz, dtype=float))
        except Exception:
            pass

    def measure_live_target(self, obs: Observation, *, require_fresh: bool = True) -> dict[str, Any]:
        """Measure the target ring directly from live RGB-D + continuous tracker state (no stale fallback)."""
        if self.session is not None and int(obs.ref.index) > self._last_ingested_idx:
            try:
                self.session.ingest(front_view_obs(obs))
                self._last_ingested_idx = int(obs.ref.index)
            except Exception:
                pass

        # 1. Query the live continuous TrackingSession first (maintains identity even if rings move!).
        if self.session is not None and self.target_label:
            try:
                q = self.session.query(labels=[self.target_label])
                for e in list(q.entities) + list(q.unresolved):
                    if e.label != self.target_label:
                        continue
                    self._sync_motion_history(e.track_id)
                    if (
                        e.actionable
                        and e.visibility == "observed"
                        and e.xyz is not None
                        and (not require_fresh or int(e.last_seen_index) >= int(obs.ref.index) - 4)
                    ):
                        xyz = np.asarray(e.xyz, dtype=float)
                        size = np.asarray(e.size, dtype=float) if e.size is not None else np.array([self.ring_diam_m, self.ring_diam_m, 0.003])
                        self._record_sample(obs.ref.time_s, xyz)
                        return {
                            "id": self.target_label,
                            "xyz": xyz,
                            "top_z": float(xyz[2]),
                            "bottom_z": float(self.support_plane.z),
                            "size": size,
                        }
            except Exception:
                pass

        # 2. Direct live RGB-D ring check anchored near the most recent live-tracked coordinate.
        rings, plane = detect_rings_on_frame(
            obs,
            perception=self.ctx.perception,
            support=self.support_plane,
            expected_diam_m=self.ring_diam_m,
            allow_flush=self.allow_flush,
        )
        tol = max(0.038, 0.55 * self.ring_diam_m)
        if rings:
            best = min(rings, key=lambda r: float(np.linalg.norm(np.asarray(r.xyz[:2], float) - self._last_xyz[:2])))
            dist = float(np.linalg.norm(np.asarray(best.xyz[:2], float) - self._last_xyz[:2]))
            if dist <= tol:
                xyz = np.asarray(best.xyz, dtype=float)
                size = np.asarray(best.size, dtype=float)
                self._record_sample(obs.ref.time_s, xyz)
                return {
                    "id": self.target_label or "target_ring",
                    "xyz": xyz,
                    "top_z": float(xyz[2]),
                    "bottom_z": float(plane.z),
                    "size": size,
                }

        raise NeedObservation("Target ring is currently occluded or unconfirmed in live RGB-D")

    def active_motion_model(self) -> MotionModel | None:
        """Return fitted MotionModel if the target ring has exhibited non-stationary motion during execution."""
        if not self._motion.fit:
            return None
        kind = self._motion.fit.get("kind", "static")
        if kind == "periodic":
            return self._motion
        if kind == "linear":
            vel = np.asarray(self._motion.fit.get("velocity", np.zeros(3)), dtype=float)
            if float(np.linalg.norm(vel[:2])) > 0.015:
                return self._motion
        return None


def execute_pick_and_place(
    ctx: Any,
    parsed_goal: ParsedGoal,
    *,
    tracked_ring_xyz: np.ndarray,
    ring_diam_m: float,
    support_plane: SupportPlane,
    allow_flush_rings: bool = False,
    target_cube_rgb: np.ndarray | None = None,
    live_session: trk.TrackingSession | None = None,
    target_label: str = "target_ring",
    max_attempts: int = 2,
) -> dict[str, Any]:
    """Pick the instructed cube, place it on the live-tracked target ring, release, and retreat upward.

    Only native terminal feedback (ctx.current.terminal) establishes episode success; never exits
    early on proxy distance heuristics while steps remain.
    """
    ctx.enable_motion_recovery(max_backoffs=3, min_translation_m=0.002, min_rotation_rad=0.01)

    monitor = LiveTargetRingMonitor(
        ctx=ctx,
        live_session=live_session,
        target_label=target_label,
        initial_xyz=tracked_ring_xyz,
        ring_diam_m=ring_diam_m,
        support_plane=support_plane,
        allow_flush=allow_flush_rings,
    )
    last_reason = "unexecuted"

    try:
        for attempt in range(1, max_attempts + 1):
            if ctx.current.terminal is not None:
                return {"status": "terminal", "terminal": ctx.current.terminal, "attempts": attempt - 1}

            if ctx.current.max_steps > 0 and ctx.current.steps_left < 45:
                return {"status": "budget_exhausted", "reason": last_reason, "attempts": attempt - 1}

            if attempt > 1:
                if ctx.held is not None:
                    try:
                        release_recovery(ctx, retreat_m=0.08, release_ticks=8)
                    except EpisodeEnded:
                        return {"status": "terminal", "terminal": ctx.current.terminal, "attempts": attempt - 1}
                try:
                    inspect_workspace(ctx, settle_ticks=3, max_ticks=90)
                except EpisodeEnded:
                    return {"status": "terminal", "terminal": ctx.current.terminal, "attempts": attempt - 1}

            # Re-measure target ring LIVE on current execution frame (clearing sightline if transiently occluded).
            try:
                target_geom = monitor.measure_live_target(ctx.current, require_fresh=True)
            except NeedObservation:
                try:
                    inspect_workspace(ctx, settle_ticks=3, max_ticks=90)
                    target_geom = monitor.measure_live_target(ctx.current, require_fresh=True)
                except EpisodeEnded:
                    return {"status": "terminal", "terminal": ctx.current.terminal, "attempts": attempt}
                except NeedObservation as exc:
                    last_reason = str(exc)
                    continue

            place_xy = np.asarray(target_geom["xyz"][:2], dtype=float)

            try:
                cube_det = _find_live_target_cube(
                    ctx.perception, ctx.current, parsed_goal, support_plane, reference_rgb=target_cube_rgb
                )
            except NeedObservation as exc:
                last_reason = str(exc)
                continue

            cube_xy = np.asarray(cube_det.xyz[:2], dtype=float)
            cube_h = float(cube_det.size[2])
            obstacles = detect_obstacles(
                ctx.perception,
                ctx.current,
                support_plane,
                exclude_xy=[cube_xy],
                exclude_radius_m=max(0.030, 0.75 * float(max(cube_det.size[0], cube_det.size[1]))),
            )
            chosen_yaw = _compute_cube_grasp_yaw(ctx, cube_det, place_xy, obstacles)

            contact_depth_m = float(np.clip(0.50 * cube_h, 0.010, 0.022))
            hover_m = max(0.085, cube_h + 0.055)
            lift_m = max(0.095, cube_h + 0.065)

            try:
                grasp_res = grasp(
                    ctx,
                    cube_det,
                    hover_m=hover_m,
                    lift_m=lift_m,
                    contact_depth_m=contact_depth_m,
                    yaw=chosen_yaw,
                    close_ticks=12,
                    position_reference="top_surface",
                    source_support_z=support_plane.z,
                )
            except EpisodeEnded:
                return {"status": "terminal", "terminal": ctx.current.terminal, "attempts": attempt}
            except Exception as exc:
                last_reason = f"grasp_error: {exc}"
                if ctx.held is not None:
                    try:
                        release_recovery(ctx, retreat_m=0.07, release_ticks=8)
                    except Exception:
                        pass
                continue

            if ctx.current.terminal is not None:
                return {"status": "terminal", "terminal": ctx.current.terminal, "attempts": attempt}

            if not ctx.held or ctx.held.get("state") != "verified":
                last_reason = f"grasp_not_verified: {getattr(grasp_res, 'reason', '')}"
                if ctx.held is not None:
                    try:
                        release_recovery(ctx, retreat_m=0.07, release_ticks=8)
                    except Exception:
                        pass
                continue

            # Re-measure target ring POST-GRASP to account for any motion during grasp/lift!
            try:
                live_target = monitor.measure_live_target(ctx.current, require_fresh=False)
            except NeedObservation:
                # Ring may be momentarily occluded by lifted arm; keep pre-grasp live measurement from this attempt.
                live_target = target_geom

            mm = monitor.active_motion_model()

            def _live_place_measure(obs: Observation) -> dict[str, Any]:
                try:
                    return monitor.measure_live_target(obs, require_fresh=False)
                except NeedObservation:
                    return live_target

            retreat_m = max(0.085, 2.2 * cube_h)
            try:
                place(
                    ctx,
                    live_target,
                    hover_m=hover_m,
                    retreat_m=retreat_m,
                    settle_ticks=5,
                    release_ticks=10,
                    position_tolerance_m=0.005,
                    clearance_z_m=0.002,
                    motion_model=mm,
                    measure_fn=_live_place_measure if mm is not None else None,
                    object_measure_fn=lambda obs: _find_live_target_cube(
                        ctx.perception, obs, parsed_goal, support_plane, reference_rgb=target_cube_rgb
                    ),
                )
            except EpisodeEnded:
                return {"status": "terminal", "terminal": ctx.current.terminal, "attempts": attempt}
            except Exception as exc:
                last_reason = f"place_error: {exc}"
                if ctx.held is not None:
                    try:
                        release_recovery(ctx, retreat_m=0.08, release_ticks=8)
                    except Exception:
                        pass
                continue

            if ctx.current.terminal is not None:
                return {"status": "terminal", "terminal": ctx.current.terminal, "attempts": attempt}

            # If native terminal hasn't fired yet, retreat slightly higher and settle to satisfy upward-retreat rule.
            try:
                cur_tcp = ctx.current.tcp
                ctx.move(cur_tcp[:3] + np.array([0.0, 0.0, 0.04]), cur_tcp[3:], gripper=1, max_step_m=0.01)
                ctx.hold(6, 1)
            except EpisodeEnded:
                return {"status": "terminal", "terminal": ctx.current.terminal, "attempts": attempt}

            if ctx.current.terminal is not None:
                return {"status": "terminal", "terminal": ctx.current.terminal, "attempts": attempt}

            # Do NOT exit early on proxy distance heuristics: loop to attempt 2 for re-observation & re-centering.
            last_reason = "non_terminal_after_place"

        return {"status": "incomplete", "reason": last_reason, "attempts": max_attempts}
    finally:
        monitor.close()
