"""Online dynamic target ring tracker with sustained-pause segmentation and isotropic prediction."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from poliact.control import MotionModel

from .perception import RingMeasurement


@dataclass
class TargetPrediction:
    xyz: np.ndarray
    uncertainty_m: float
    velocity_xy: np.ndarray
    is_moving: bool
    model_kind: str


@dataclass
class TargetMotionTracker:
    """Tracks static, linear, curved, periodic, or intermittently pausing targets in real seconds."""

    max_samples: int = 120
    model_min_dt_s: float = 0.095
    times: list[float] = field(default_factory=list)
    positions: list[np.ndarray] = field(default_factory=list)
    qualities: list[float] = field(default_factory=list)
    model: MotionModel = field(default_factory=lambda: MotionModel(max_samples=100, kind="auto", period_bounds=(1.2, 25.0)))
    _last_model_t: float = -1e9

    last_clean_xyz: np.ndarray | None = None
    last_clean_time_s: float = -1.0
    last_meas: RingMeasurement | None = None
    paused: bool = False
    pause_anchor_xy: np.ndarray | None = None
    _pending_jump: tuple[float, np.ndarray] | None = None

    def reset_segment(self, seed_time_s: float | None = None, seed_xyz: np.ndarray | None = None) -> None:
        """Start a fresh continuous motion segment."""
        self.times.clear()
        self.positions.clear()
        self.qualities.clear()
        self.model = MotionModel(max_samples=100, kind="auto", period_bounds=(1.2, 25.0))
        self._last_model_t = -1e9
        self.paused = False
        self.pause_anchor_xy = None
        self._pending_jump = None
        if seed_time_s is not None and seed_xyz is not None:
            self._append(float(seed_time_s), np.asarray(seed_xyz, dtype=float), 1.0)

    def _append(self, t: float, xyz: np.ndarray, quality: float) -> None:
        if self.times and t <= self.times[-1] + 1e-6:
            return
        self.times.append(t)
        self.positions.append(xyz.copy())
        self.qualities.append(float(quality))
        if len(self.times) > self.max_samples:
            self.times = self.times[-self.max_samples :]
            self.positions = self.positions[-self.max_samples :]
            self.qualities = self.qualities[-self.max_samples :]
        # Feed periodic MotionModel at ~10 Hz so 100 samples span ~10s at low compute cost
        if (t - self._last_model_t) >= self.model_min_dt_s:
            try:
                self.model.add(t, xyz)
                self._last_model_t = t
            except ValueError:
                pass

    def update(self, meas: RingMeasurement | None) -> None:
        """Ingest a live ring measurement with outlier gating and sustained-pause detection."""
        if meas is None:
            return
        t = float(meas.time_s)
        xyz = np.asarray(meas.xyz, dtype=float)
        if not np.isfinite(xyz).all():
            return

        # Gate physically implausible single-frame jumps (e.g., transient shadow/occlusion glitches)
        # while allowing confirmed real relocations after 2 consecutive consistent frames.
        if self.times and (t - self.times[-1]) < 0.45:
            dt_j = max(t - self.times[-1], 0.05)
            pred = self.predict(t)
            err = float(np.linalg.norm(xyz[:2] - pred.xyz[:2]))
            max_step_err = max(0.032, 0.9 * meas.radius) if meas.occluded else max(0.065, 0.55 * dt_j + 0.030)
            if err > max_step_err:
                if (
                    not meas.occluded
                    and self._pending_jump is not None
                    and (t - self._pending_jump[0]) < 0.30
                    and float(np.linalg.norm(xyz[:2] - self._pending_jump[1][:2])) < 0.035
                ):
                    # Confirmed real relocation across 2 consecutive frames -> reset segment cleanly
                    prev_t, prev_xyz = self._pending_jump
                    self.reset_segment()
                    self._append(prev_t, prev_xyz, 1.0)
                    self._append(t, xyz, meas.visibility)
                    return
                self._pending_jump = (t, xyz.copy())
                return
        self._pending_jump = None

        self.last_meas = meas
        if not meas.occluded:
            self.last_clean_xyz = xyz.copy()
            self.last_clean_time_s = t

        if meas.visibility < 0.45 and self.times and (t - self.times[-1]) < 0.5:
            return

        # Detect genuine sustained pause (>= 0.70s stationary) -> resume transition.
        # Longer 0.70s threshold avoids false pause triggers at 1D sinusoidal turnaround apexes!
        if self.times:
            dt_prev = t - self.times[-1]
            if dt_prev > 1.2:
                self.reset_segment(t, xyz)
                return

            recent_idx = [i for i, ti in enumerate(self.times) if (t - ti) <= 0.80]
            if len(recent_idx) >= 6 and (t - self.times[recent_idx[0]]) >= 0.70:
                rpts = np.asarray([self.positions[i][:2] for i in recent_idx], dtype=float)
                spread = float(np.max(np.linalg.norm(rpts - rpts[-1], axis=1)))
                if spread < 0.0045:
                    self.paused = True
                    self.pause_anchor_xy = np.median(rpts, axis=0)

            if self.paused and self.pause_anchor_xy is not None:
                disp = float(np.linalg.norm(xyz[:2] - self.pause_anchor_xy))
                if disp > 0.0085:
                    prev_t = self.times[-1]
                    prev_p = self.positions[-1].copy()
                    self.reset_segment()
                    self._append(prev_t, prev_p, 1.0)
                    self._append(t, xyz, meas.visibility)
                    return

        quality = 1.0 if not meas.occluded else max(0.3, meas.visibility)
        self._append(t, xyz, quality)

    def _local_kinematics(self, target_t: float) -> tuple[np.ndarray, np.ndarray, float, bool]:
        """Short-window isotropic causal velocity + damped curvature predictor."""
        t_arr = np.asarray(self.times, dtype=float)
        p_arr = np.asarray(self.positions, dtype=float)
        q_arr = np.asarray(self.qualities, dtype=float)
        t_now = float(t_arr[-1])
        dt_lead = float(np.clip(target_t - t_now, 0.0, 0.75))

        # Check stationarity over recent 0.50s window
        win_stat = t_arr >= (t_now - 0.55)
        if win_stat.sum() >= 4 and (t_now - float(t_arr[win_stat][0])) >= 0.30:
            p_win = p_arr[win_stat]
            disp = float(np.max(np.linalg.norm(p_win[:, :2] - p_win[-1, :2], axis=1)))
            if disp < 0.0045:
                med = np.median(p_win, axis=0)
                return med, np.zeros(2), 0.003, False

        # Short local velocity window: last 0.45s (at least 3 samples)
        win = t_arr >= (t_now - 0.45)
        if win.sum() < 3:
            win = np.zeros(len(t_arr), dtype=bool)
            win[-min(len(t_arr), 4) :] = True
        tw = t_arr[win] - t_now
        pw = p_arr[win]
        qw = np.sqrt(np.maximum(q_arr[win], 0.1))
        span_t = float(tw[-1] - tw[0])
        if len(tw) < 2 or span_t < 0.04:
            return p_arr[-1].copy(), np.zeros(2), 0.015, False

        A1 = np.column_stack([np.ones(len(tw)), tw])
        Aw1 = A1 * qw[:, None]
        pw_w = pw * qw[:, None]
        coef1, _, _, _ = np.linalg.lstsq(Aw1, pw_w, rcond=None)
        p0 = coef1[0]
        vel = coef1[1]
        vel_xy = vel[:2]
        speed = float(np.linalg.norm(vel_xy))
        is_moving = bool(speed >= 0.010)

        # Optional damped quadratic curvature term for smooth curves & turnaround apexes
        acc = np.zeros(3)
        if len(tw) >= 6 and span_t >= 0.30:
            A2 = np.column_stack([np.ones(len(tw)), tw, 0.5 * (tw ** 2)])
            coef2, _, _, _ = np.linalg.lstsq(A2 * qw[:, None], pw_w, rcond=None)
            res1 = float(np.sqrt(np.mean(np.sum((A1 @ coef1 - pw) ** 2, axis=1))))
            res2 = float(np.sqrt(np.mean(np.sum((A2 @ coef2 - pw) ** 2, axis=1))))
            if res2 < res1 * 0.85 and np.linalg.norm(coef2[2, :2]) < 2.0:
                p0 = coef2[0]
                vel = coef2[1]
                vel_xy = vel[:2]
                acc = 0.7 * coef2[2]
                if np.linalg.norm(vel_xy) >= 0.010 or np.linalg.norm(acc[:2]) >= 0.08:
                    is_moving = True

        pred = p0 + vel * dt_lead + 0.5 * acc * (dt_lead ** 2)
        # Isotropic physical speed-bound guard (E(3)-invariant; prevents noisy blow-up without axis bias)
        delta_xy = pred[:2] - p0[:2]
        max_disp = max(0.03, (max(speed, 0.25) * 1.6) * dt_lead + 0.015)
        dn = float(np.linalg.norm(delta_xy))
        if dn > max_disp:
            pred[:2] = p0[:2] + delta_xy * (max_disp / dn)
        pred[2] = float(np.median(pw[:, 2]))

        res_lin = float(np.sqrt(np.mean(np.sum((A1 @ coef1 - pw) ** 2, axis=1))))
        unc = res_lin + 0.003 + dt_lead * (0.04 if is_moving else 0.003)
        return pred, vel_xy, unc, is_moving

    def predict(self, time_s: float) -> TargetPrediction:
        """Predict target ring center at `time_s`, choosing best validated model (static / periodic / local)."""
        if not self.times:
            if self.last_clean_xyz is not None:
                return TargetPrediction(self.last_clean_xyz.copy(), 0.025, np.zeros(2), False, "fallback")
            raise ValueError("No target ring observations available")

        t_now = float(self.times[-1])
        dt_lead = max(0.0, float(time_s) - t_now)
        local_p, local_v, local_u, is_moving = self._local_kinematics(float(time_s))

        # Check periodic MotionModel even near turnaround apexes (where local speed momentarily dips!)
        fit = self.model.fit
        if fit and fit.get("kind") == "periodic" and float(fit.get("residual", 1.0)) < 0.010 and len(self.times) >= 16:
            recent_err = []
            for ti, pi in zip(self.times[-4:], self.positions[-4:]):
                pm, _ = self.model.predict(ti)
                recent_err.append(float(np.linalg.norm(pm[:2] - pi[:2])))
            if max(recent_err) < 0.012:
                pred_p, pred_u = self.model.predict(float(time_s))
                pred_p[2] = local_p[2]
                p_plus, _ = self.model.predict(t_now + 0.05)
                p_now, _ = self.model.predict(t_now)
                vel_xy = (p_plus[:2] - p_now[:2]) / 0.05
                # Confirm periodic orbit has non-trivial amplitude
                amp_ok = float(np.linalg.norm(fit["coef"][1:3, :2])) > 0.012
                if amp_ok:
                    return TargetPrediction(pred_p, min(pred_u, 0.015 + 0.01 * dt_lead), vel_xy, True, "periodic")

        if not is_moving:
            return TargetPrediction(local_p, local_u, np.zeros(2), False, "static")

        return TargetPrediction(local_p, local_u, local_v, True, "local")
