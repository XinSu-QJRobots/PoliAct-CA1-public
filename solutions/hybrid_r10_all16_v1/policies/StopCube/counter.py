"""Continuous-time 2D pass counting and curvature-aware arrival prediction for StopCube."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _segment_closest_point(
    p0: np.ndarray,
    p1: np.ndarray,
    target: np.ndarray,
) -> tuple[float, float]:
    """Return (min_dist_m, frac_s in [0, 1]) from line segment [p0, p1] to target."""
    d = p1 - p0
    denom = float(d @ d)
    if denom < 1e-12:
        return float(np.linalg.norm(p0 - target)), 1.0
    s = float(np.clip(((target - p0) @ d) / denom, 0.0, 1.0))
    closest = p0 + s * d
    return float(np.linalg.norm(closest - target)), s


def predict_se2_arc_points(
    times: np.ndarray,
    pts: np.ndarray,
    horizon_s: float,
    n_steps: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict future 2D trajectory over [0, horizon_s] using damped osculating SE(2) arc.

    Reduces smoothly to linear motion when curvature is small, reversing (sharp corners/bounces),
    or rapidly changing (figure-8 inflection points), while tracking tight circular/curved paths
    accurately when turning rate is consistent.
    """
    n = len(pts)
    us = np.linspace(0.0, max(horizon_s, 1e-4), n_steps + 1)
    if n < 2:
        return us, np.repeat(pts[-1][None, :], len(us), axis=0)

    dts = np.diff(times)
    valid_dt = (dts > 1e-4) & (dts <= 0.35)
    if not np.any(valid_dt):
        return us, np.repeat(pts[-1][None, :], len(us), axis=0)
    # Only use contiguous recent samples after any long occlusion gap (> 0.35s)
    gap_indices = np.flatnonzero(~valid_dt)
    if len(gap_indices) > 0:
        start_pt = int(gap_indices[-1]) + 1
        times = times[start_pt:]
        pts = pts[start_pt:]
        if len(pts) < 2:
            return us, np.repeat(pts[-1][None, :], len(us), axis=0)
        dts = np.diff(times)

    vs = np.diff(pts, axis=0) / dts[:, None]
    t_mid = 0.5 * (times[:-1] + times[1:])
    speeds = np.linalg.norm(vs, axis=1)

    if speeds[-1] < 5e-3:
        return us, np.repeat(pts[-1][None, :], len(us), axis=0)

    k = min(len(vs), 4)
    vs_k = vs[-k:]
    sp_k = speeds[-k:]
    tm_k = t_mid[-k:]

    # Trim history at any sharp corner/bounce (> ~75 deg heading jump)
    start_i = len(vs_k) - 1
    while start_i > 0:
        if sp_k[start_i - 1] < 8e-3 or sp_k[start_i] < 8e-3:
            break
        u_prev = vs_k[start_i - 1] / sp_k[start_i - 1]
        u_cur = vs_k[start_i] / sp_k[start_i]
        if float(u_prev @ u_cur) < 0.25:
            break
        start_i -= 1
    vs_k = vs_k[start_i:]
    sp_k = sp_k[start_i:]
    tm_k = tm_k[start_i:]

    moving = sp_k > 8e-3
    if int(moving.sum()) < 2:
        p_out = pts[-1][None, :] + us[:, None] * vs[-1][None, :]
        return us, p_out

    thetas = np.unwrap(np.arctan2(vs_k[moving, 1], vs_k[moving, 0]))
    ts_m = tm_k[moving]
    sp_m = sp_k[moving]
    t_now = float(times[-1])
    tau_rel = ts_m - ts_m[-1]

    consistency = 1.0
    if len(ts_m) >= 3:
        step_omegas = np.diff(thetas) / np.maximum(np.diff(ts_m), 1e-4)
        omega_std = float(np.std(step_omegas))
        omega_fit = float(np.polyfit(tau_rel, thetas, 1)[0])
        consistency = 1.0 / (1.0 + (omega_std / 2.5) ** 2)
        omega_last = float(step_omegas[-1])
        if omega_last * omega_fit < 0:
            omega = 0.25 * omega_last
            consistency *= 0.3
        else:
            omega = float(np.clip(consistency * omega_fit, -14.0, 14.0))
    else:
        omega = float(np.clip((thetas[-1] - thetas[0]) / max(float(ts_m[-1] - ts_m[0]), 1e-4), -14.0, 14.0))

    dt_to_now = max(0.0, t_now - float(ts_m[-1]))
    theta0 = float(thetas[-1] + omega * dt_to_now)
    if len(ts_m) >= 2:
        a_raw = float(np.polyfit(tau_rel, sp_m, 1)[0])
        a_t = float(np.clip(consistency * a_raw, -1.6, 1.6))
    else:
        a_t = 0.0
    s0 = float(max(0.0, sp_m[-1] + a_t * dt_to_now))

    out = np.zeros((len(us), 2), float)
    out[0] = pts[-1]
    th = theta0
    s = s0
    for i in range(1, len(us)):
        h = float(us[i] - us[i - 1])
        th_mid = th + 0.5 * omega * h
        s_mid = max(0.0, s + 0.5 * a_t * h)
        out[i, 0] = out[i - 1, 0] + s_mid * np.cos(th_mid) * h
        out[i, 1] = out[i - 1, 1] + s_mid * np.sin(th_mid) * h
        th += omega * h
        s = max(0.0, s + a_t * h)
    return us, out


@dataclass
class PassEvent:
    index: int
    time_s: float
    min_dist_m: float
    frame_index: int


@dataclass
class PassTracker:
    """Tracks continuous cube-over-target passes with Sim(3)-scaled hysteresis and arrival prediction."""

    target_count: int
    control_dt: float = 0.05
    raw_times: list[float] = field(default_factory=list)
    raw_frames: list[int] = field(default_factory=list)
    raw_pts: list[np.ndarray] = field(default_factory=list)

    passes: list[PassEvent] = field(default_factory=list)
    inside_zone: bool = False
    _cur_min_dist: float = float("inf")
    _last_target_xy: np.ndarray | None = None
    _target_radius: float = 0.030
    _cube_radius: float = 0.024
    _max_excursion_m: float = 0.0

    def _radii(self) -> tuple[float, float]:
        """Compute Sim(3)-scale-equivariant enter/exit hysteresis radii from measured target & cube geometry."""
        r_enter = max(0.012, 0.92 * self._target_radius)
        r_exit_nom = max(r_enter * 1.45, self._target_radius + 0.85 * self._cube_radius)
        # If observed oscillation excursion is compact, ensure r_exit stays cleanly reachable
        if self._max_excursion_m > r_enter * 1.25:
            r_exit = min(r_exit_nom, max(r_enter * 1.25, 0.80 * self._max_excursion_m))
        else:
            r_exit = r_exit_nom
        return float(r_enter), float(r_exit)

    def replace_startup_trajectory(
        self,
        history: list[tuple[int, float, np.ndarray]],
        target_xy: np.ndarray | None,
    ) -> None:
        """Replace pre-lock startup buffer when switching off a stationary distractor onto the moving cube."""
        self.raw_frames = [int(f) for f, _, _ in history]
        self.raw_times = [float(t) for _, t, _ in history]
        self.raw_pts = [np.asarray(p, float).copy() for _, _, p in history]
        self._max_excursion_m = 0.0
        if target_xy is not None:
            self._reset_and_replay(target_xy)
        else:
            self.passes.clear()
            self.inside_zone = False
            self._cur_min_dist = float("inf")

    def replay_for_target(self, target_xy: np.ndarray) -> None:
        """Re-evaluate all buffered observations against a newly confirmed or visit-verified target."""
        self._reset_and_replay(target_xy)

    def _reset_and_replay(self, target_xy: np.ndarray) -> None:
        self.passes.clear()
        self.inside_zone = False
        self._cur_min_dist = float("inf")
        self._max_excursion_m = 0.0
        self._last_target_xy = target_xy.copy()
        for p in self.raw_pts:
            self._max_excursion_m = max(self._max_excursion_m, float(np.linalg.norm(p - target_xy)))
        for i in range(len(self.raw_pts)):
            self._consume_sample(i, target_xy)

    def _consume_sample(self, idx: int, target_xy: np.ndarray) -> None:
        p_cur = self.raw_pts[idx]
        t_cur = self.raw_times[idx]
        f_cur = self.raw_frames[idx]
        d_now = float(np.linalg.norm(p_cur - target_xy))
        self._max_excursion_m = max(self._max_excursion_m, d_now)
        r_enter, r_exit = self._radii()

        if idx > 0 and (t_cur - self.raw_times[idx - 1]) <= 0.35:
            d_seg, s_frac = _segment_closest_point(self.raw_pts[idx - 1], p_cur, target_xy)
            t_seg = self.raw_times[idx - 1] + s_frac * (t_cur - self.raw_times[idx - 1])
        else:
            d_seg = d_now
            t_seg = t_cur

        if not self.inside_zone:
            if d_seg <= r_enter:
                if not self.passes or (t_seg - self.passes[-1].time_s) >= 0.20:
                    self.inside_zone = True
                    self._cur_min_dist = d_seg
                    self.passes.append(
                        PassEvent(
                            index=len(self.passes) + 1,
                            time_s=float(t_seg),
                            min_dist_m=float(d_seg),
                            frame_index=f_cur,
                        )
                    )
                    if d_now >= r_exit:
                        self.inside_zone = False
        else:
            if d_seg < self._cur_min_dist:
                self._cur_min_dist = d_seg
                if self.passes:
                    self.passes[-1].min_dist_m = float(d_seg)
                    self.passes[-1].time_s = float(t_seg)
                    self.passes[-1].frame_index = f_cur
            if d_now >= r_exit:
                self.inside_zone = False

    def add_observation(
        self,
        *,
        frame_index: int,
        time_s: float,
        cube_xy: np.ndarray | None,
        target_xy: np.ndarray | None,
        target_radius: float,
        cube_radius: float,
    ) -> None:
        self._target_radius = float(target_radius)
        self._cube_radius = float(cube_radius)
        if cube_xy is not None:
            p = np.asarray(cube_xy, float).copy()
            if self.raw_pts:
                dt = max(time_s - self.raw_times[-1], self.control_dt)
                jump = float(np.linalg.norm(p - self.raw_pts[-1]))
                # Reject impossible single-frame depth teleportation (only for contiguous non-occluded frames)
                if dt < 0.25 and jump > max(0.14, 2.0 * dt):
                    return
            self.raw_times.append(float(time_s))
            self.raw_frames.append(int(frame_index))
            self.raw_pts.append(p)
            if target_xy is not None:
                if self._last_target_xy is None or float(np.linalg.norm(target_xy - self._last_target_xy)) > 0.005:
                    self._reset_and_replay(target_xy)
                else:
                    self._consume_sample(len(self.raw_pts) - 1, target_xy)
        elif target_xy is not None and self._last_target_xy is None and self.raw_pts:
            self._reset_and_replay(target_xy)

    @property
    def pass_count(self) -> int:
        return len(self.passes)

    def should_trigger_press(
        self,
        *,
        target_xy: np.ndarray | None,
        lead_time_s: float,
        now_time_s: float | None = None,
    ) -> tuple[bool, dict[str, float]]:
        """Decide whether to initiate the button plunge on this tick for target_count."""
        if target_xy is None or not self.raw_pts:
            return False, {}

        t_last = self.raw_times[-1]
        staleness = 0.0 if now_time_s is None else max(0.0, float(now_time_s) - t_last)
        # Never fire blindly on stale/occluded cube observations
        if staleness > 2.5 * self.control_dt:
            return False, {"stale_s": staleness, "passes": float(self.pass_count)}

        k = self.target_count
        p_now = self.raw_pts[-1]
        d_now = float(np.linalg.norm(p_now - target_xy))
        r_enter, _ = self._radii()

        # Already past K (e.g. missed during staging) -> fire immediately
        if self.pass_count > k or (self.pass_count == k and not self.inside_zone):
            return True, {"reason": 2.0, "d_now": d_now, "passes": float(self.pass_count)}

        # Waiting for earlier passes to complete & exit
        if self.pass_count < k - 1 or (self.pass_count == k - 1 and self.inside_zone):
            return False, {"d_now": d_now, "passes": float(self.pass_count)}

        in_kth_pass = (self.pass_count == k and self.inside_zone)
        u_target = staleness + float(lead_time_s)

        n_hist = min(len(self.raw_pts), 6)
        ts = np.asarray(self.raw_times[-n_hist:], float)
        ps = np.asarray(self.raw_pts[-n_hist:], float)
        horizon = max(u_target + 3.0 * self.control_dt, 0.25)
        us, pred_pts = predict_se2_arc_points(ts, ps, horizon, n_steps=24)
        pred_dists = np.linalg.norm(pred_pts - target_xy[None, :], axis=1)
        best_i = int(np.argmin(pred_dists))
        d_min = float(pred_dists[best_i])
        u_star = float(us[best_i])

        d_at_lead = float(np.interp(u_target, us, pred_dists))
        d_if_wait = float(np.interp(u_target + self.control_dt, us, pred_dists))
        pred_hit_r = max(r_enter, self._target_radius * 0.95)
        still_approaching = d_min < d_now - 0.002
        center_tol = max(0.005, 0.25 * self._target_radius)

        info = {
            "d_now": d_now,
            "d_min": d_min,
            "u_star": u_star,
            "u_target": u_target,
            "d_at_lead": d_at_lead,
            "d_if_wait": d_if_wait,
            "lead_s": float(lead_time_s),
            "passes": float(self.pass_count),
            "in_kth": 1.0 if in_kth_pass else 0.0,
        }

        if in_kth_pass:
            if not still_approaching or d_now <= center_tol or u_star <= u_target + 0.5 * self.control_dt or d_at_lead <= d_if_wait:
                info["reason"] = 1.0
                return True, info
            return False, info

        if (still_approaching or d_now <= pred_hit_r) and d_min <= pred_hit_r:
            if u_star <= u_target + 0.5 * self.control_dt or (d_at_lead <= pred_hit_r and d_at_lead <= d_if_wait):
                info["reason"] = 0.0
                return True, info

        return False, info
