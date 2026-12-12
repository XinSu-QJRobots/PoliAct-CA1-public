"""Online high-purity tracklet formation and trajectory-kink / hosted-prefix splitting."""
from collections import OrderedDict, defaultdict
from math import exp, fsum, log
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .factors import Frame, Scales, cyclic_hue_emd_batch, identity_nllr, surface_contained
from .motion import MIN_MOTION_SCALE, imm_kinematic_nllr, predict
from .scene import HUE_SECTORS, rgb_to_lab_unit
from .solver import INF
from .spec import window_frames
from .types import Tracklet, diameter


class TrackletBuilder:
    """Online high-purity tracklet formation & self-calibrating episode scale estimator."""
    def __init__(self, spec):
        self.spec = spec
        self.tracklets: list[Tracklet] = []
        self.frames: list[Frame] = []
        self.by_index: dict[int, int] = {}
        self.by_ref: dict[tuple, int] = {}
        self.phase_transitions: dict[int, float] = {}
        self.scales = Scales(spec)
        self.parents: dict[int, int] = {}
        self.links: dict[int, int] = {}
        self.heads: dict[int, int] = {}
        self.tails: dict[int, int] = {}
        self.shape_distances = OrderedDict()
        self.blackout_time = np.zeros(1, dtype=float)
        self.tight = 0
        self.tightest = None

    def frame_pos(self, ref):
        pos = self.by_ref.get((ref.phase, ref.index))
        return pos if pos is not None else self.by_index.get(ref.index)

    def time_at(self, ref):
        fi = self.frame_pos(ref)
        return self.frames[fi].continuous_time_s if fi is not None else float(ref.time_s)

    def add(self, obs, candidates, continuous_time_s, *, held=None, pitch=0., workspace_span=None):
        spec = self.spec
        coplanar = spec.coplanar_sigma
        surf_sig = spec.surface_depth_sigma
        frame_pos = len(self.frames)
        prev_frame = self.frames[-1] if self.frames else None
        dt = (continuous_time_s - prev_frame.continuous_time_s) if prev_frame is not None else 0.
        same_phase = prev_frame is not None and prev_frame.obs.ref.phase == obs.ref.phase
        is_blackout = same_phase and self.scales.cadence > 0. and dt > coplanar * self.scales.cadence

        matched = {}
        errors, speeds, lab_d, hue_d, logd_d = [], [], [], [], []
        if prev_frame is not None and prev_frame.nodes and candidates and same_phase:
            p_nodes = prev_frame.nodes
            nr, nc = len(p_nodes), len(candidates)
            cost = np.full((nr, nc), INF, dtype=float)
            pos_b = np.array([m.xyz for m in candidates], dtype=float)
            diam_b = np.array([diameter(m) for m in candidates], dtype=float)
            lab_b = np.array([m.lab if m.lab is not None else rgb_to_lab_unit(m.rgb) for m in candidates], dtype=float)
            hist_b = np.array([m.hsv_hist for m in candidates], dtype=float)
            kind_b = [m.kind for m in candidates]

            tcp_pair = (prev_frame.obs.tcp, obs.tcp) if (held and prev_frame.obs.tcp is not None and obs.tcp is not None) else None
            noise, speed = self.scales.noise, self.scales.speed
            vel_win = window_frames(spec.concealment_window_s, self.scales.cadence, minimum=3)
            min_ext_r = exp(-self.scales.sigma_logd)
            pos_a = np.empty((nr, 3), dtype=float)
            pred_a = np.empty((nr, 3), dtype=float)
            vel_a = np.zeros((nr, 3), dtype=float)
            p_vel_a = np.full(nr, np.inf, dtype=float)
            diam_a = np.empty(nr, dtype=float)
            lab_a = np.empty((nr, 3), dtype=float)
            hist_a = np.empty((nr, HUE_SECTORS + 1), dtype=float)
            meas_a = [None] * nr
            for i, tid in enumerate(p_nodes):
                trk = self.tracklets[tid]
                _, ma = trk.samples[-1]
                meas_a[i] = ma
                pos_a[i] = ma.xyz
                diam_a[i] = diameter(ma)
                pred_a[i] = predict(
                    trk.samples, continuous_time_s, spec, self.scales,
                    time_at=self.time_at,
                    tcp_pair=tcp_pair if (held and held.get('id') == trk.track_id) else None,
                )
                va, span_a = trk.velocity_and_span(
                    True, time_at=self.time_at, fit_frames=vel_win, min_extent_ratio=min_ext_r,
                )
                if span_a > MIN_MOTION_SCALE:
                    vel_a[i] = va
                    p_vel_a[i] = (coplanar * noise / span_a) ** 2
                lab_a[i] = ma.lab if ma.lab is not None else rgb_to_lab_unit(ma.rgb)
                hist_a[i] = ma.hsv_hist

            # Shared Factor 1 (identity_nllr) + Factor 2 (IMM dynamics) vectorized over (nr, nc)
            d_pred = cdist(pred_a, pos_b)
            step_lim = np.maximum(coplanar * diam_a, diam_a + coplanar * noise + surf_sig * speed * dt)[:, None]
            kin_c, _, _ = imm_kinematic_nllr(
                pos_a[:, None, :], pos_b[None, :, :],
                vel_a[:, None, :], np.zeros((1, nc, 3)),
                p_vel_a[:, None], np.full((1, nc), np.inf),
                np.full((nr, nc), dt), np.minimum(diam_a[:, None], diam_b[None, :]),
                noise, speed, spec.motion_persistence,
                jitter_ratio=spec.centroid_jitter_ratio,
                kinematic_weight=spec.kinematic_weight,
                velocity_continuity_weight=spec.velocity_continuity_weight,
                stationary_speed_ratio=spec.stationary_speed_ratio,
                heavy_tail_dof=spec.heavy_tail_dof,
                workspace_span=self.scales.workspace_span,
            )
            id_c, _, _, _ = identity_nllr(
                diam_a[:, None], diam_b[None, :],
                lab_a[:, None, :], lab_b[None, :, :],
                hist_a[:, None, :], hist_b[None, :, :],
                self.scales, spec,
            )
            tot_c = kin_c + id_c
            flow_odds = spec.optical_flow_log_odds
            for i, ma in enumerate(meas_a):
                for j, mb in enumerate(candidates):
                    if kind_b[j] != ma.kind:
                        continue
                    if d_pred[i, j] > step_lim[i, 0] and not surface_contained(ma, mb, noise, coplanar):
                        continue
                    total = float(tot_c[i, j])
                    if flow_odds > 0. and mb.flow_prev_index is not None:
                        total += -flow_odds if mb.flow_prev_index == i else flow_odds
                    if total < spec.birth_cost:
                        cost[i, j] = total

            aug = np.full((nr, nc + nr), INF, dtype=float)
            aug[:, :nc] = cost
            np.fill_diagonal(aug[:, nc:], spec.birth_cost)
            r_opt, c_opt = linear_sum_assignment(aug)
            opt_val = fsum(aug[r_opt, c_opt])
            finite_c = cost < 0.5 * INF
            col_counts = finite_c.sum(axis=0)
            row_counts = finite_c.sum(axis=1)
            for i, j in zip(r_opt, c_opt):
                if j >= nc:
                    continue
                if col_counts[j] > 1 or row_counts[i] > 1:
                    aug[i, j] = INF
                    ar, ac = linear_sum_assignment(aug)
                    margin = fsum(aug[ar, ac]) - opt_val
                    aug[i, j] = cost[i, j]
                    if margin <= spec.tracklet_purity_margin:
                        self.tight += 1
                        self.tightest = margin if self.tightest is None else min(self.tightest, margin)
                        continue
                tid = p_nodes[i]
                matched[j] = tid
                ma = self.tracklets[tid].samples[-1][1]
                mb = candidates[j]
                self.tracklets[tid].samples.append((obs.ref, mb))
                if not is_blackout and dt > MIN_MOTION_SCALE:
                    d_step = float(np.linalg.norm(mb.xyz - ma.xyz))
                    errors.append(min(d_step, diameter(mb)))
                    speeds.append(d_step / dt)
                    la = ma.lab if ma.lab is not None else rgb_to_lab_unit(ma.rgb)
                    lb = mb.lab if mb.lab is not None else rgb_to_lab_unit(mb.rgb)
                    lab_d.append(np.abs(la - lb))
                    hue_d.append(float(cyclic_hue_emd_batch(ma.hsv_hist[None], mb.hsv_hist[None])[0]))
                    logd_d.append(abs(log(max(diameter(ma), MIN_MOTION_SCALE) / max(diameter(mb), MIN_MOTION_SCALE))))

        nodes = []
        for j, m in enumerate(candidates):
            if j in matched:
                nodes.append(matched[j])
            else:
                tid = len(self.tracklets)
                self.tracklets.append(Tracklet(f'trk-{tid}', [(obs.ref, m)], m.color, m.kind))
                self.heads[tid] = tid
                self.tails[tid] = tid
                nodes.append(tid)

        frame = Frame(obs, list(candidates), nodes, continuous_time_s, held=held)
        self.frames.append(frame)
        self.by_index[obs.ref.index] = frame_pos
        self.by_ref[(obs.ref.phase, obs.ref.index)] = frame_pos
        prev_bt = float(self.blackout_time[-1])
        self.blackout_time = np.append(self.blackout_time, prev_bt + (dt if is_blackout else 0.0))
        live_span = float(np.sum(np.abs(obs.fingers_m))) if obs.fingers_m is not None else 0.0
        self.scales.update(
            pitch, [diameter(m) for m in candidates], errors, speeds, lab_d, hue_d, logd_d,
            dt=None if is_blackout or not same_phase else (dt if prev_frame is not None else None),
            centers=[m.xyz for m in candidates] if candidates else None,
            finger_span=live_span,
            scene_span=0.0 if workspace_span is None else float(workspace_span),
        )
        if prev_frame is not None and not same_phase:
            self.phase_transitions[frame_pos] = float(self.scales.workspace_span)
        return frame


def split_overlapping_tracklets(nodes, builder, owners):
    """Split tracklets at sharp trajectory kinks or multi-view hosted-prefix handoffs."""
    out_nodes = list(nodes)
    out_owners = dict(owners)
    spec = builder.spec
    coplanar = spec.coplanar_sigma
    noise, speed = builder.scales.noise, builder.scales.speed
    trans_win = window_frames(spec.concealment_window_s, builder.scales.cadence, minimum=2)

    ends_by_frame = defaultdict(list)
    for i, trk in enumerate(out_nodes):
        ends_by_frame[builder.frame_pos(trk.samples[-1][0])].append(i)

    b_idx = 0
    while b_idx < len(out_nodes):
        trk_b = out_nodes[b_idx]
        if len(trk_b.samples) < 3:
            b_idx += 1
            continue
        cut_k = None
        first_f = builder.frame_pos(trk_b.samples[0][0])
        for k in range(1, len(trk_b.samples) - 1):
            r_prev, m_prev = trk_b.samples[k - 1]
            r_cur, m_cur = trk_b.samples[k]
            f_cur = builder.frame_pos(r_cur)
            f_prev = builder.frame_pos(r_prev)
            dt_step = builder.frames[f_cur].continuous_time_s - builder.frames[f_prev].continuous_time_s
            jump = float(np.linalg.norm(m_cur.xyz - m_prev.xyz))
            preds = []
            for pf in range(max(0, f_cur - trans_win), f_cur):
                preds.extend(ends_by_frame.get(pf, ()))
            if not preds:
                continue
            d_cur = diameter(m_cur)
            for a_idx in preds:
                if a_idx == b_idx or out_nodes[a_idx].kind != trk_b.kind:
                    continue
                trk_a = out_nodes[a_idx]
                ra, ma = trk_a.samples[-1]
                fa = builder.frame_pos(ra)
                if fa >= f_cur or builder.frame_pos(trk_a.samples[0][0]) >= first_f:
                    continue
                need_case1 = jump > .5 * d_cur + coplanar * noise + speed * dt_step
                need_case2 = (b_idx not in out_owners) and (k <= trans_win) and (len(trk_a.samples) > k) and (fa >= first_f)
                if not (need_case1 or need_case2):
                    continue
                dt_a = builder.frames[f_cur].continuous_time_s - builder.frames[fa].continuous_time_s
                pred_a = predict(trk_a.samples, builder.frames[f_cur].continuous_time_s, spec, builder.scales, time_at=builder.time_at)
                err_a = float(np.linalg.norm(m_cur.xyz - pred_a))
                if need_case1 and err_a + coplanar * noise < jump:
                    cut_k = k
                    break
                if need_case2:
                    da = diameter(ma)
                    d_host = max(da, d_cur)
                    shared_v = set(ma.views) & set(m_cur.views)
                    reach = (.5 * d_host if shared_v else max(.5 * d_host, d_host - .5 * (da + d_cur))) + coplanar * noise
                    if err_a <= reach + speed * dt_a and float(np.linalg.norm(trk_b.samples[0][1].xyz - ma.xyz)) <= reach:
                        cut_k = k
                        break
            if cut_k is not None:
                break
        if cut_k is not None:
            old_end_f = builder.frame_pos(trk_b.samples[-1][0])
            if b_idx in ends_by_frame[old_end_f]:
                ends_by_frame[old_end_f].remove(b_idx)
            prefix = Tracklet(trk_b.track_id, trk_b.samples[:cut_k], trk_b.color, trk_b.kind,
                              seed_id=trk_b.seed_id, anonymous=trk_b.anonymous)
            tail_id = len(out_nodes)
            suffix = Tracklet(f'{trk_b.track_id}:s{tail_id}', trk_b.samples[cut_k:], trk_b.color, trk_b.kind)
            out_nodes[b_idx] = prefix
            out_nodes.append(suffix)
            ends_by_frame[builder.frame_pos(prefix.samples[-1][0])].append(b_idx)
            ends_by_frame[builder.frame_pos(suffix.samples[-1][0])].append(tail_id)
        b_idx += 1
    return out_nodes, out_owners
