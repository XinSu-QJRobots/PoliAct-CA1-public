"""Continuous-time Ornstein-Uhlenbeck (CT-OU) + 2-Mode IMM rigid-body dynamics & RTS smoother."""
from functools import lru_cache
from math import exp, expm1, pi, sqrt
import numpy as np
from scipy.spatial.transform import Rotation
from .scene import UPPER_QUARTILE
from .spec import TrackerSpec, window_frames
from .types import HISTORY_WINDOW

PERIOD_TRIAL_CAP = 128
MIN_MOTION_SCALE = 1e-9
INV_SIX = 1.0 / 6.0
TWO_THIRDS = 2.0 / 3.0


def ou_travel_and_var(dt, tau, speed):
    """Exact Uhlenbeck-Ornstein (1930) integrated velocity travel T_OU and positional variance Var_OU.

    For dv = -(1/tau) v dt + speed * sqrt(2/tau) dW (stationary velocity variance = speed^2):
      T_OU(dt)   = tau * (1 - exp(-dt/tau))
      Var_OU(dt) = speed^2 * tau^2 * (2*dt/tau - 3 + 4*exp(-dt/tau) - exp(-2*dt/tau))
      e_vel(dt)  = exp(-dt/tau)
    Works identically on float scalars and NumPy arrays.
    """
    is_arr = isinstance(dt, np.ndarray) or isinstance(tau, np.ndarray)
    if is_arr:
        dt_a = np.asarray(dt, dtype=float)
        tau_a = np.asarray(tau, dtype=float)
        spd_a = np.asarray(speed, dtype=float)
        pos = tau_a > MIN_MOTION_SCALE
        safe_tau = np.where(pos, tau_a, 1.0)
        x = np.where(pos, np.maximum(0.0, dt_a) / safe_tau, 0.0)
        small = x < 1e-4
        em1 = np.where(small, x * (1.0 - 0.5 * x + INV_SIX * x * x), -np.expm1(-x))
        e1 = np.exp(-x)
        var_poly = np.where(small, TWO_THIRDS * (x ** 3) - 0.5 * (x ** 4),
                            np.maximum(0.0, 2.0 * x - 3 + 4 * e1 - e1 * e1))
        travel = np.where(pos, safe_tau * em1, 0.0)
        pos_var = np.where(pos, (spd_a * safe_tau) ** 2 * var_poly, 0.0)
        vel_decay = np.where(pos, e1, 0.0)
        vel_var = np.where(pos, (spd_a ** 2) * np.maximum(0.0, -np.expm1(-2.0 * x)), 0.0)
        return travel, pos_var, vel_decay, vel_var
    if tau <= MIN_MOTION_SCALE or dt <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    x = dt / tau
    if x < 1e-4:
        em1 = x * (1.0 - 0.5 * x + INV_SIX * x * x)
        var_poly = TWO_THIRDS * (x ** 3) - 0.5 * (x ** 4)
        e1 = exp(-x)
    else:
        em1 = -expm1(-x)
        e1 = exp(-x)
        var_poly = max(0.0, 2.0 * x - 3 + 4 * e1 - e1 * e1)
    return tau * em1, (speed * tau) ** 2 * var_poly, e1, (speed ** 2) * max(0.0, -expm1(-2.0 * x))


def predictive_position_std(dt, diam, noise, speed, persistence, *,
                            jitter_ratio=TrackerSpec.centroid_jitter_ratio,
                            workspace_span=None):
    """Exact workspace-conditioned 1-endpoint CT-OU predictive positional standard deviation (metres)."""
    sigma0_sq = max(float(noise) ** 2 + (float(jitter_ratio) * float(diam)) ** 2, MIN_MOTION_SCALE ** 2)
    if persistence <= 0.0 or dt <= 0.0:
        return sqrt(sigma0_sq)
    safe_speed = max(float(speed), MIN_MOTION_SCALE)
    ws_floor = max(2.0 * float(diam), 2.0 * float(noise))
    ws_len = max(float(workspace_span), ws_floor) if workspace_span is not None else ws_floor
    s_ws = (0.5 * ws_len) ** 2
    tau = float(persistence) * max(float(diam), float(noise)) / safe_speed
    travel, ou_var, _, _ = ou_travel_and_var(float(dt), tau, safe_speed)
    inc = ou_var + (safe_speed * travel) ** 2
    bounded = sigma0_sq + (inc * s_ws) / max(inc + s_ws, MIN_MOTION_SCALE ** 2)
    return sqrt(max(bounded, MIN_MOTION_SCALE ** 2))


def student_t_nll(sq_mahalanobis, dim=3, nu=TrackerSpec.heavy_tail_dof):
    """Heavy-tailed Student-t negative log-likelihood ratio relative to zero residual (nats)."""
    return 0.5 * (nu + dim) * np.log1p(np.maximum(0.0, sq_mahalanobis) / nu)


def imm_kinematic_nllr(pos_a, pos_b, vel_a, vel_b, p_vel_a, p_vel_b,
                       dt, diam, noise, speed, persistence, *,
                       jitter_ratio=TrackerSpec.centroid_jitter_ratio,
                       kinematic_weight=TrackerSpec.kinematic_weight,
                       velocity_continuity_weight=TrackerSpec.velocity_continuity_weight,
                       stationary_speed_ratio=TrackerSpec.stationary_speed_ratio,
                       heavy_tail_dof=TrackerSpec.heavy_tail_dof,
                       stationary_hint=None, workspace_span=None):
    """Vectorized 2-Mode IMM (Stationary + Workspace-Bounded CT-OU Moving) exact NLLR."""
    pos_a = np.asarray(pos_a, dtype=float)
    pos_b = np.asarray(pos_b, dtype=float)
    vel_a = np.asarray(vel_a, dtype=float)
    vel_b = np.asarray(vel_b, dtype=float)
    p_vel_a = np.asarray(p_vel_a, dtype=float)
    p_vel_b = np.asarray(p_vel_b, dtype=float)
    dt = np.asarray(dt, dtype=float)
    diam = np.asarray(diam, dtype=float)

    sigma0_sq = np.maximum(noise * noise + (jitter_ratio * diam) ** 2, MIN_MOTION_SCALE ** 2)
    s0 = 2.0 * sigma0_sq

    # Mode 0: Stationary rigid body (zero process diffusivity, zero volume dilution)
    d_stat = pos_b - pos_a
    sq_stat = np.sum(d_stat * d_stat, axis=-1)
    nllr_stat = student_t_nll(sq_stat / s0, dim=3, nu=heavy_tail_dof)

    if persistence <= 0.0:
        return kinematic_weight * nllr_stat, sq_stat, sq_stat

    # Mode 1: Continuous-Time Ornstein-Uhlenbeck (CT-OU) conditioned on finite workspace prior s_ws
    safe_speed = max(float(speed), MIN_MOTION_SCALE)
    ws_floor = np.maximum(2.0 * diam, 2.0 * noise)
    ws_len = np.maximum(float(workspace_span), ws_floor) if workspace_span is not None else ws_floor
    s_ws = (0.5 * ws_len) ** 2
    tau = persistence * np.maximum(diam, noise) / safe_speed
    travel, ou_var, e_vel, ou_vvar = ou_travel_and_var(dt, tau, safe_speed)

    has_a = np.isfinite(p_vel_a)
    has_b = np.isfinite(p_vel_b)
    raw_var_a = np.where(has_a, s0 + (travel ** 2) * np.where(has_a, p_vel_a, 0.0) + ou_var, s0 + ou_var + (safe_speed * travel) ** 2)
    raw_var_b = np.where(has_b, s0 + (travel ** 2) * np.where(has_b, p_vel_b, 0.0) + ou_var, s0 + ou_var + (safe_speed * travel) ** 2)
    var_a = s0 + ((raw_var_a - s0) * s_ws) / ((raw_var_a - s0) + s_ws)
    var_b = s0 + ((raw_var_b - s0) * s_ws) / ((raw_var_b - s0) + s_ws)
    err_a = np.sum((pos_b - (pos_a + np.where(has_a, travel, 0.0)[..., None] * vel_a)) ** 2, axis=-1)
    err_b = np.sum((pos_a - (pos_b - np.where(has_b, travel, 0.0)[..., None] * vel_b)) ** 2, axis=-1)
    prec_a, prec_b = 1.0 / var_a, 1.0 / var_b
    sq_ou_z = (prec_a * (err_a / var_a) + prec_b * (err_b / var_b)) / (prec_a + prec_b)
    s1_eff = 2.0 / (prec_a + prec_b)
    log_det_dilution = 0.5 * np.log(np.maximum(1.0, s1_eff / s0))

    both_v = has_a & has_b
    vel_floor_sq = (noise / np.maximum(tau, MIN_MOTION_SCALE)) ** 2
    s_vel = np.where(both_v, (e_vel ** 2) * np.where(has_a, p_vel_a, 0.0) + np.where(has_b, p_vel_b, 0.0) + ou_vvar + vel_floor_sq, 1.0)
    dv = vel_b - e_vel[..., None] * vel_a
    vel_z = np.where(both_v, np.sum(dv * dv, axis=-1) / np.maximum(s_vel, MIN_MOTION_SCALE ** 2), 0.0)
    nll_vel = np.where(both_v, velocity_continuity_weight * student_t_nll(vel_z, dim=3, nu=heavy_tail_dof), 0.0)

    nllr_ou = student_t_nll(sq_ou_z, dim=3, nu=heavy_tail_dof) + log_det_dilution + nll_vel

    # Exact Chapman-Kolmogorov 2-state continuous-time Markov IMM mode prior over gap dt
    v_ref_sq = (stationary_speed_ratio * safe_speed) ** 2
    spd_a_sq = np.where(has_a, np.sum(vel_a * vel_a, axis=-1), 0.0)
    spd_b_sq = np.where(has_b, np.sum(vel_b * vel_b, axis=-1), 0.0)
    p_stat_a = np.where(has_a, np.exp(-0.5 * spd_a_sq / (np.where(has_a, p_vel_a, 0.0) + v_ref_sq)), 0.5)
    p_stat_b = np.where(has_b, np.exp(-0.5 * spd_b_sq / (np.where(has_b, p_vel_b, 0.0) + v_ref_sq)), 0.5)
    p_end = p_stat_a * p_stat_b
    p_sw = 0.5 * (1.0 - e_vel)
    pi0 = np.clip((1.0 - p_sw) * p_end + p_sw * (1.0 - p_end), MIN_MOTION_SCALE, 1.0 - MIN_MOTION_SCALE)
    if stationary_hint is not None:
        pi0 = np.where(stationary_hint, np.maximum(pi0, 0.5), pi0)
    pi1 = 1.0 - pi0

    m_min = np.minimum(nllr_stat, nllr_ou)
    nllr = m_min - np.log(pi0 * np.exp(m_min - nllr_stat) + pi1 * np.exp(m_min - nllr_ou))
    return kinematic_weight * nllr, sq_stat, np.minimum(err_a, err_b)


def kinematic_attached(xyz, before, now):
    local = Rotation.from_euler('xyz', before[3:]).inv().apply(xyz - before[:3])
    return now[:3] + Rotation.from_euler('xyz', now[3:]).apply(local)


@lru_cache(maxsize=HISTORY_WINDOW)
def _cv_updates(intervals, sigma, speed, diameter):
    covariance = np.diag([sigma ** 2, speed ** 2])
    acceleration = speed ** 2 / max(diameter, sigma, MIN_MOTION_SCALE)
    updates = []
    for dt in intervals:
        transition = np.array([[1., dt], [0., 1.]])
        impulse = np.array([.5 * dt ** 2, dt]) * acceleration
        covariance = transition @ covariance @ transition.T + np.outer(impulse, impulse)
        gain = covariance[:, 0] / max(covariance[0, 0] + sigma ** 2, MIN_MOTION_SCALE ** 2)
        covariance -= np.outer(gain, covariance[0].copy())
        updates.append((transition, gain[:, None]))
    return updates


@lru_cache(maxsize=HISTORY_WINDOW)
def _cv_velocity(positions, intervals, sigma, speed, diameter):
    xyz = np.frombuffer(positions).reshape(-1, 3)
    state = np.stack((xyz[0], np.zeros(3)))
    for point, (transition, gain) in zip(xyz[1:], _cv_updates(intervals, sigma, speed, diameter)):
        state = transition @ state
        state += gain * (point - state[0])
    return state[1]


@lru_cache(maxsize=HISTORY_WINDOW)
def _fit_periodic_orbit(pos_bytes, time_bytes):
    """Batched 3x3 normal-equation harmonic orbit fit (cached purely by tracklet history)."""
    positions = np.frombuffer(pos_bytes, dtype=np.float64).reshape(-1, 3)
    times = np.frombuffer(time_bytes, dtype=np.float64)
    ptp = float(np.ptp(positions, axis=0).max())
    if ptp <= MIN_MOTION_SCALE:
        return None
    span = float(np.ptp(times))
    cadence = abs(float(np.median(np.diff(times))))
    if span <= 2.0 * cadence or cadence <= MIN_MOTION_SCALE:
        return None
    split = min(len(times) - 1, max(4, int(round(UPPER_QUARTILE * len(times)))))
    age = times - times[-1]
    periods = np.geomspace(2.0 * cadence, 2.0 * span, PERIOD_TRIAL_CAP)
    phase = 2.0 * pi * age / periods[:, None]
    bases = np.stack((np.ones_like(phase), np.sin(phase), np.cos(phase)), axis=-1)
    b_tr = bases[:, :split, :]
    ata = np.einsum('pni,pnj->pij', b_tr, b_tr) + 1e-12 * np.eye(3)[None, :, :]
    aty = np.einsum('pni,nd->pid', b_tr, positions[:split])
    fits = np.linalg.solve(ata, aty)
    errors = np.mean((bases[:, split:] @ fits - positions[split:]) ** 2, axis=(1, 2))
    best = int(np.argmin(errors))
    rmse = sqrt(float(errors[best]))
    b_all = bases[best]
    coef = np.linalg.solve(b_all.T @ b_all + 1e-12 * np.eye(3), b_all.T @ positions)
    return ptp, rmse, float(periods[best]), float(times[-1]), coef


def _predict_periodic(samples, time_s, spec, scales, time_at, filter_frames):
    """Automatic harmonic orbit forecast accepted only when held-out spectral residual is below sensor noise."""
    items = samples[-HISTORY_WINDOW:]
    if len(items) < 2 * filter_frames:
        return None
    times = np.array([time_at(r) for r, _ in items], dtype=np.float64)
    positions = np.array([m.xyz for _, m in items], dtype=np.float64)
    fit = _fit_periodic_orbit(positions.tobytes(), times.tobytes())
    if fit is None:
        return None
    ptp, rmse, period, t_last, coef = fit
    if ptp <= spec.surface_depth_sigma * scales.noise or rmse > spec.coplanar_sigma * scales.noise:
        return None
    p_angle = 2.0 * pi * (time_s - t_last) / period
    return np.array([1., np.sin(p_angle), np.cos(p_angle)]) @ coef


def predict(samples, time_s, spec, scales, *, time_at, tcp_pair=None, blind=False):
    """Unified physical point forecast: TCP rigid control -> CT-OU Kalman / optional harmonic resonance."""
    ref, m = samples[-1]
    dt = float(time_s - time_at(ref))
    if tcp_pair is not None:
        return kinematic_attached(m.xyz, *tcp_pair)
    if spec.motion_persistence <= 0.0:
        return m.xyz.copy()
    filter_frames = window_frames(2.0 * spec.concealment_window_s, scales.cadence, minimum=4)
    if blind and len(samples) >= 2 * filter_frames:
        harmonic = _predict_periodic(samples, time_s, spec, scales, time_at, filter_frames)
        if harmonic is not None:
            return harmonic
    safe_speed = max(scales.speed, MIN_MOTION_SCALE)
    tau = spec.motion_persistence * max(scales.diameter, scales.noise) / safe_speed
    travel, _, _, _ = ou_travel_and_var(abs(dt), tau, safe_speed)
    step_t = np.copysign(travel if blind else min(abs(dt), max(travel, abs(dt))), dt)
    if m.flow_velocity_m_s is not None and abs(dt) <= max(tau, scales.cadence):
        return m.xyz + m.flow_velocity_m_s * step_t
    if len(samples) == 1:
        return m.xyz.copy()
    if len(samples) == 2:
        r0, m0 = samples[0]
        d0 = time_at(ref) - time_at(r0)
        vel = (m.xyz - m0.xyz) / d0 if abs(d0) > MIN_MOTION_SCALE else np.zeros(3)
    else:
        items = samples[-filter_frames:]
        times = [time_at(r) for r, _ in items]
        intervals = tuple(b - a for a, b in zip(times, times[1:]))
        positions = np.asarray([p.xyz for _, p in items], dtype=float).tobytes()
        vel = _cv_velocity(positions, intervals, scales.noise, scales.speed, scales.diameter)
    return m.xyz + vel * step_t


def smooth_positions(refs, measured, scales, *, time_at):
    """Fixed-interval Rauch-Tung-Striebel smoother between measured endpoints."""
    use_key = any(isinstance(k, tuple) for k in measured)
    key_of = (lambda r: r.key) if use_key else (lambda r: r.index)
    supported = [i for i, r in enumerate(refs) if key_of(r) in measured]
    if len(supported) < 2:
        return {}
    refs = refs[supported[0]:supported[-1] + 1]
    first = measured[key_of(refs[0])]
    next_m = measured[next(key_of(r) for r in refs[1:] if key_of(r) in measured)]
    dt0 = time_at(next_m.ref) - time_at(first.ref)
    velocity = (next_m.xyz - first.xyz) / dt0 if abs(dt0) > MIN_MOTION_SCALE else np.zeros(3)
    state = np.stack((first.xyz, velocity))
    covariance = np.diag([max(scales.noise, MIN_MOTION_SCALE) ** 2, max(scales.speed, MIN_MOTION_SCALE) ** 2])
    acceleration = scales.speed ** 2 / max(scales.diameter, scales.noise, MIN_MOTION_SCALE)
    filtered = [(state, covariance)]
    forward = []
    for old, ref in zip(refs, refs[1:]):
        dt = time_at(ref) - time_at(old)
        F = np.array([[1., dt], [0., 1.]])
        impulse = np.array([.5 * dt ** 2, dt]) * acceleration
        predicted = F @ state
        uncertainty = F @ covariance @ F.T + np.outer(impulse, impulse)
        forward.append((F, predicted, uncertainty))
        m = measured.get(key_of(ref))
        if m is None:
            state, covariance = predicted, uncertainty
        else:
            variance = max(scales.noise ** 2, np.trace(m.covariance) / 3)
            gain = uncertainty[:, 0] / (uncertainty[0, 0] + variance)
            state = predicted + gain[:, None] * (m.xyz - predicted[0])
            covariance = uncertainty - np.outer(gain, uncertainty[0])
        filtered.append((state, covariance))
    positions = {key_of(refs[-1]): state[0].copy()}
    for i in reversed(range(len(forward))):
        F, predicted, uncertainty = forward[i]
        prior, covariance = filtered[i]
        gain = np.linalg.solve(uncertainty, F @ covariance).T
        state = prior + gain @ (state - predicted)
        positions[key_of(refs[i])] = state[0].copy()
    return positions
