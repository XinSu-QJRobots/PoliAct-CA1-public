"""Unified static and moving-stream multi-cube RGB-D tracker."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from poliact.contracts import Observation

from .perception import CubeObs, SceneModel, detect_cubes


@dataclass
class CubeTrack:
    """Short-horizon kinematic track for one physical cube."""

    track_id: int
    color: str
    last_obs: CubeObs
    last_time_s: float
    last_step: int
    history: deque[tuple[float, np.ndarray]] = field(default_factory=lambda: deque(maxlen=16))
    velocity_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=float))
    vel_rms_m: float = 0.02
    age: int = 1
    missed: int = 0
    seen_now: bool = True

    def predict_xy(
        self,
        time_s: float,
        stream_vel: np.ndarray | None = None,
        stream_coherent: bool = False,
    ) -> np.ndarray:
        dt = max(0.0, float(time_s) - self.last_time_s)
        v = self.effective_velocity(stream_vel, stream_coherent)
        return self.last_obs.xyz[:2] + v * dt

    def effective_velocity(
        self,
        stream_vel: np.ndarray | None = None,
        stream_coherent: bool = False,
    ) -> np.ndarray:
        """Return track velocity; only use coherent stream prior for young/noisy agreeing tracks."""
        has_stream = (
            stream_coherent
            and stream_vel is not None
            and float(np.linalg.norm(stream_vel)) >= 0.008
        )
        if not has_stream or stream_vel is None:
            return self.velocity_xy
        # Mature track with a clean independent fit: preserve its own motion (handles mixed/opposite lanes!)
        if self.age >= 4 and self.vel_rms_m <= 0.009:
            if float(np.linalg.norm(self.velocity_xy - stream_vel)) <= 0.022:
                return 0.55 * stream_vel + 0.45 * self.velocity_xy
            return self.velocity_xy
        # Newly born or noisy track on a coherent stream: warm-start with stream prior
        if self.last_obs.on_platform or self.age < 3:
            return stream_vel
        return self.velocity_xy


class CubeStreamTracker:
    """Multi-cube RGB-D tracker with online coherent stream velocity & platform corridor bounds."""

    def __init__(self, *, achromatic_targets: set[str] | None = None) -> None:
        self.tracks: dict[int, CubeTrack] = {}
        self._next_id: int = 1
        self.last_time_s: float | None = None
        self.last_step: int = -1
        self.stream_velocity: np.ndarray = np.zeros(2, dtype=float)
        self.stream_confirmed: bool = False
        self.stream_coherent: bool = False
        self.achromatic_targets: set[str] = set(achromatic_targets or ())
        self._prev_axis: np.ndarray | None = None
        self._obs_s_min: float | None = None
        self._obs_s_max: float | None = None

    @property
    def stream_speed(self) -> float:
        return float(np.linalg.norm(self.stream_velocity))

    def stream_unit_axis(self) -> np.ndarray | None:
        sp = self.stream_speed
        if sp < 0.008:
            return None
        return self.stream_velocity / sp

    def platform_stream_bounds(self, scene: SceneModel, axis_unit: np.ndarray | None = None) -> tuple[float, float] | None:
        """Return measured (s_upstream, s_downstream) ONLY when grounded in an observed platform OBB.

        Returns None when scene.platform is None so moving flush-table scenes never deadlock on
        raw running max projections (downstream exit is guarded via kinematic reachability + FOV).
        """
        u = axis_unit if axis_unit is not None else self.stream_unit_axis()
        if u is None or scene.platform is None:
            return None
        proj = scene.platform.corners_xy() @ u
        return float(proj.min()), float(proj.max())

    def update(
        self,
        obs: Observation,
        scene: SceneModel,
        *,
        views: tuple[str, ...] | None = None,
        detections: list[CubeObs] | None = None,
        allow_bin_rim: bool = False,
    ) -> list[CubeTrack]:
        """Ingest one live RGB-D frame, associate tracks, and update kinematic models."""
        t_now = float(obs.ref.time_s)
        step_now = int(obs.ref.step)
        if self.last_step == step_now and self.last_time_s == t_now and not allow_bin_rim:
            return [tr for tr in self.tracks.values() if tr.seen_now]

        dt = max(0.0, t_now - self.last_time_s) if self.last_time_s is not None else 0.0
        dets = (
            detections
            if detections is not None
            else detect_cubes(
                obs,
                scene,
                views=views,
                include_achromatic=self.achromatic_targets,
                allow_bin_rim=allow_bin_rim,
            )
        )

        active_ids = list(self.tracks.keys())
        for tid in active_ids:
            self.tracks[tid].seen_now = False

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        colors = sorted({d.color for d in dets} | {self.tracks[tid].color for tid in active_ids})
        max_gate = max(0.038, self.stream_speed * max(dt, 0.05) * 2.5 + 0.028)

        for col in colors:
            tids = [tid for tid in active_ids if self.tracks[tid].color == col]
            dids = [i for i, d in enumerate(dets) if d.color == col]
            if not tids or not dids:
                continue
            cost = np.full((len(tids), len(dids)), 1e3, dtype=float)
            for ti, tid in enumerate(tids):
                pred = self.tracks[tid].predict_xy(t_now, self.stream_velocity, self.stream_coherent)
                for di, did in enumerate(dids):
                    dist = float(np.linalg.norm(dets[did].xyz[:2] - pred))
                    if dist <= max_gate:
                        cost[ti, di] = dist
            rows, cols_idx = linear_sum_assignment(cost)
            for r, c in zip(rows, cols_idx):
                if cost[r, c] > max_gate:
                    continue
                tid = tids[r]
                did = dids[c]
                matched_tracks.add(tid)
                matched_dets.add(did)
                self._update_track(self.tracks[tid], dets[did], t_now, step_now)

        for i, d in enumerate(dets):
            if i in matched_dets:
                continue
            tid = self._next_id
            self._next_id += 1
            tr = CubeTrack(
                track_id=tid,
                color=d.color,
                last_obs=d,
                last_time_s=t_now,
                last_step=step_now,
            )
            tr.history.append((t_now, d.xyz[:2].copy()))
            if d.on_platform and self.stream_coherent:
                tr.velocity_xy = self.stream_velocity.copy()
            self.tracks[tid] = tr

        for tid in active_ids:
            if tid not in matched_tracks:
                self.tracks[tid].missed += 1
                if self.tracks[tid].missed > 8 or (t_now - self.tracks[tid].last_time_s) > 0.8:
                    del self.tracks[tid]

        self._update_stream_velocity()
        self._update_corridor(dets)
        self.last_time_s = t_now
        self.last_step = step_now
        return [tr for tr in self.tracks.values() if tr.seen_now]

    def _update_track(self, tr: CubeTrack, det: CubeObs, t_now: float, step_now: int) -> None:
        tr.last_obs = det
        tr.last_time_s = t_now
        tr.last_step = step_now
        tr.age += 1
        tr.missed = 0
        tr.seen_now = True
        if not tr.history or t_now > tr.history[-1][0] + 1e-6:
            tr.history.append((t_now, det.xyz[:2].copy()))

        if len(tr.history) >= 3:
            ts = np.array([h[0] for h in tr.history], dtype=float)
            ps = np.array([h[1] for h in tr.history], dtype=float)
            span_t = float(ts[-1] - ts[0])
            if span_t >= 0.12:
                x = ts - ts[-1]
                w = np.exp(x / 0.5)
                a = np.column_stack([np.ones_like(x), x])
                aw = a * w[:, None]
                pw = ps * w[:, None]
                coef = np.linalg.lstsq(aw, pw, rcond=None)[0]
                vel = coef[1]
                resid = np.linalg.norm(a @ coef - ps, axis=1)
                rms = float(np.sqrt(np.mean(resid**2)))
                if float(np.linalg.norm(vel)) < 0.40:
                    tr.velocity_xy = vel
                    tr.vel_rms_m = rms

    def _update_stream_velocity(self) -> None:
        samples: list[np.ndarray] = []
        any_plat = any(t.last_obs.on_platform for t in self.tracks.values() if t.seen_now)
        for tr in self.tracks.values():
            if not tr.seen_now or len(tr.history) < 4:
                continue
            span_t = float(tr.history[-1][0] - tr.history[0][0])
            if span_t < 0.18 or tr.vel_rms_m > 0.012:
                continue
            if tr.last_obs.on_platform or not any_plat:
                samples.append(tr.velocity_xy)
        if not samples:
            return
        arr = np.asarray(samples, dtype=float)
        med = np.median(arr, axis=0)
        inliers = arr[np.linalg.norm(arr - med, axis=1) <= 0.020]
        if len(inliers) == 0:
            self.stream_coherent = False
            return
        inlier_ratio = len(inliers) / max(len(samples), 1)
        v_est = np.median(inliers, axis=0)
        sp = float(np.linalg.norm(v_est))
        if sp < 0.007:
            self.stream_velocity = 0.7 * self.stream_velocity
            if self.stream_speed < 0.005:
                self.stream_velocity[:] = 0.0
                self.stream_confirmed = False
                self.stream_coherent = False
            return
        # Mark coherent only when a clear majority of moving tracks share the same velocity vector
        self.stream_coherent = bool(inlier_ratio >= 0.65 and (len(inliers) >= 2 or (len(samples) == 1 and sp >= 0.015)))
        if self.stream_coherent:
            if not self.stream_confirmed:
                self.stream_velocity = v_est
                self.stream_confirmed = True
            else:
                self.stream_velocity = 0.75 * self.stream_velocity + 0.25 * v_est

    def _update_corridor(self, dets: list[CubeObs]) -> None:
        u = self.stream_unit_axis()
        if u is None:
            return
        # Reset scalar projection accumulator cleanly whenever stream axis rotates or reverses!
        if self._prev_axis is None or float(u @ self._prev_axis) < 0.85:
            self._obs_s_min = None
            self._obs_s_max = None
            self._prev_axis = u.copy()
        for d in dets:
            if d.on_platform or self.stream_coherent:
                s = float(d.xyz[:2] @ u)
                self._obs_s_min = s if self._obs_s_min is None else min(self._obs_s_min, s)
                self._obs_s_max = s if self._obs_s_max is None else max(self._obs_s_max, s)

    def get_track(self, track_id: int) -> CubeTrack | None:
        return self.tracks.get(track_id)

    def clear(self) -> None:
        self.tracks.clear()
