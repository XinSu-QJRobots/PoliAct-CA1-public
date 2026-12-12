"""Thin parametric physical facade: online filtering, seed lifecycle, top-down gap recovery & global smoothing."""
from collections import defaultdict
from copy import copy, deepcopy
from dataclasses import replace
from math import exp
import time
import numpy as np

from ...contracts import NeedObservation, Visibility
from .factors import build_flow_matrix, endpoint_intrinsic_diam
from .flow import compute_rgbd_flow
from .motion import MIN_MOTION_SCALE, kinematic_attached, predict, predictive_position_std, smooth_positions
from .perception import extract_roi, extract_scene, recovery_support
from .scene import FrameContext, SceneCache, freeze_observation
from .seeding import (CompetingMeasurements, bind_seed_to_candidates, compatible_seed_kind,
                      extract_seed, resolve_competing_seed_node, seed_fallback_anchor)
from .shapes import reference_model, register_measurement
from .solver import chain, k_best_covers, resolve_chain
from .spec import TrackerSpec, symmetry_fold_of, validate_spec, window_frames
from .tracklets import TrackletBuilder, split_overlapping_tracklets
from .types import (ShapePrior, SolveResult, StepOutput, TargetSeed, TrackState,
                    TrackerDiagnostics, Tracklet, diameter)
from .visibility import (assess_visibility, assess_visibility_many,
                         fully_occluded_many, is_empty_clear, probe_indices)


def _entry(ref, measured, predicted, visibility):
    return {
        'ref': ref, 'measured': measured is not None,
        'xyz': measured.xyz.copy() if measured is not None else None,
        'views': dict(measured.views) if measured is not None else {},
        'predicted': None if predicted is None else {**predicted, 'actionable_for_contact': False},
        'visibility': visibility,
        'actionable_for_contact': measured is not None and visibility == Visibility.OBSERVED,
    }


def _provenance(ref):
    return f'{ref.episode}/{ref.trial}/{ref.phase}/{ref.index}'


def _parse_seeds(value):
    seeds = [s if isinstance(s, TargetSeed) else TargetSeed(**s) for s in (value or [])]
    seen = set()
    for s in seeds:
        if s.seed_id in seen:
            raise ValueError(f'Duplicate seed_id {s.seed_id}')
        seen.add(s.seed_id)
    return seeds


class _LazyStep:
    """Zero-cost lazy view of StepOutput returned by feed(); materializes only when inspected."""
    __slots__ = ('_tracker',)

    def __init__(self, tracker):
        self._tracker = tracker

    def __getattr__(self, name):
        return getattr(self._tracker.stream, name)


class ParameterizedTracker:
    """Unified parametric physical RGB-D multi-object tracker (forward filtering + global min-cost flow smoothing)."""

    def __init__(self, spec=None, *, cache=None):
        self.spec = validate_spec(spec if spec is not None else TrackerSpec())
        self._shared_cache = cache
        self.reset()

    def reset(self):
        self.scope = None
        self.archives = {}
        self.cache = self._shared_cache if self._shared_cache is not None else SceneCache()
        self.builder = TrackletBuilder(self.spec)
        self.seeds: dict[str, TargetSeed] = {}
        self.models: dict[str, object] = {}
        self.roots: dict[str, int] = {}
        self.failed: dict[str, str] = {}
        self.pending: dict[str, dict] = {}
        self.lineage = {'held': [], 'anchors': [], 'proofs': []}
        self.feed_seconds = 0.
        self._prev_scene = None
        self._time_offset_s = 0.0
        self._stream_cache = None
        self.output = None

    @property
    def stream(self):
        if self._stream_cache is None:
            self._stream_cache = self._build_stream_output()
        return self._stream_cache

    @stream.setter
    def stream(self, value):
        self._stream_cache = value

    def _search_radius(self, diam, dt):
        """Physical search radius derived from workspace-bounded CT-OU predictive uncertainty."""
        b = self.builder
        std = predictive_position_std(
            dt, diam, b.scales.noise, b.scales.speed, self.spec.motion_persistence,
            jitter_ratio=self.spec.centroid_jitter_ratio, workspace_span=b.scales.workspace_span,
        )
        return min(b.scales.workspace_span, .5 * float(diam) + self.spec.surface_depth_sigma * std)

    def _transition(self, ref):
        scope = ref.key[:3]
        if self.scope is None:
            self.scope = scope
            return
        if scope == self.scope:
            return
        if scope[:2] == self.scope[:2]:
            if self.scope[2] == 'execution' and scope[2] == 'demonstration':
                raise ValueError('Cannot transition from execution back to demonstration')
            if self.spec.phase_continuity:
                self.scope = scope
                return
            old_phase = self.scope[2]
            snap = copy(self)
            snap.archives = {}
            self.archives[old_phase] = snap
            finger_span = self.cache.max_finger_span
            future_seeds = {k: s for k, s in self.seeds.items() if s.phase == scope[2]}
            self.reset()
            self.scope = scope
            self.cache.max_finger_span = finger_span
            self.seeds.update(future_seeds)
            return
        self.reset()
        self.scope = scope

    def _frame_for(self, seed):
        if seed.frame_index is not None:
            if seed.phase is not None:
                fi = self.builder.by_ref.get((seed.phase, seed.frame_index))
                return self.builder.frames[fi] if fi is not None else None
            fi = self.builder.by_index.get(seed.frame_index)
            if fi is not None:
                return self.builder.frames[fi]
            return None
        return self.builder.frames[-1] if self.builder.frames else None

    def _bind_node(self, seed, frame, node, m, model):
        key = seed.seed_id
        self.roots[key] = node
        self.models[key] = model
        if seed.frame_index is None or seed.phase is None:
            self.seeds[key] = replace(seed, frame_index=frame.obs.ref.index, phase=frame.obs.ref.phase)
        trk = self.builder.tracklets[node]
        trk.seed_id = key
        trk.anonymous = False
        self.failed.pop(key, None)
        self.pending.pop(key, None)

    def _bind(self, seed, frame):
        key = seed.seed_id
        scene = FrameContext(frame.obs, self.spec, self.cache, replay_frame=frame)
        try:
            tracks = {self.builder.tracklets[n].track_id: c for n, c in zip(frame.nodes, frame.candidates)}
            m, model = extract_seed(scene, seed, frame.candidates, tracks=tracks)
            hits = ([frame.candidates.index(m)] if seed.track_id is not None
                    else bind_seed_to_candidates(scene, seed, frame.candidates, m))
            if not hits:
                node = len(self.builder.tracklets)
                self.builder.tracklets.append(Tracklet(f'trk-{node}', [(frame.obs.ref, m)], m.color, m.kind,
                                                       seed_id=key, anonymous=False))
                self.builder.heads[node] = node
                self.builder.tails[node] = node
                frame.nodes.append(node)
                frame.candidates.append(m)
                frame._geometry_cache = None
                self._bind_node(seed, frame, node, m, model)
                return
            node = frame.nodes[hits[0]]
            other_owners = [k for k, n in self.roots.items() if n == node and k != key]
            if other_owners:
                for ok in (*other_owners, key):
                    self.roots.pop(ok, None)
                    self.failed[ok] = 'Two seeds claim the same component'
                self.builder.tracklets[node].seed_id = None
                self.builder.tracklets[node].anonymous = True
                return
            self._bind_node(seed, frame, node, frame.candidates[hits[0]], model)
        except CompetingMeasurements as exc:
            self.failed[key] = str(exc)
            comp_nodes = []
            coplanar = self.spec.coplanar_sigma
            for rm in exc.rows:
                best_j = min(range(len(frame.candidates)),
                             key=lambda j: float(np.linalg.norm(frame.candidates[j].xyz - rm.xyz)),
                             default=None)
                if (best_j is not None
                        and float(np.linalg.norm(frame.candidates[best_j].xyz - rm.xyz))
                        <= .5 * max(diameter(rm), diameter(frame.candidates[best_j])) + coplanar * scene.pixel_pitch):
                    if frame.nodes[best_j] not in comp_nodes:
                        comp_nodes.append(frame.nodes[best_j])
            self.pending[key] = {'kind': 'competing', 'frame_pos': self.builder.frame_pos(frame.obs.ref),
                                 'nodes': comp_nodes}
        except (ValueError, NeedObservation) as exc:
            self.failed[key] = str(exc)
            anchor = seed_fallback_anchor(scene, seed)
            if anchor is not None:
                self.pending[key] = {
                    'kind': 'missing',
                    'frame_pos': self.builder.frame_pos(frame.obs.ref),
                    'anchor_xyz': anchor[0],
                    'camera': anchor[1],
                }

    def seed(self, seeds, observation=None):
        parsed = _parse_seeds(seeds)
        if observation is not None:
            if not self.builder.frames or self.builder.frames[-1].obs.ref != observation.ref:
                self.feed(observation)
        for s in parsed:
            if s.phase is not None and s.phase in self.archives and not self.spec.phase_continuity:
                self.archives[s.phase].seed([s])
                continue
            self.seeds[s.seed_id] = s
            old = self.roots.pop(s.seed_id, None)
            if old is not None and old < len(self.builder.tracklets):
                self.builder.tracklets[old].seed_id = None
                self.builder.tracklets[old].anonymous = True
            frame = self._frame_for(s)
            if frame is not None:
                self._bind(s, frame)
        self._stream_cache = None
        return self.stream

    def _active_priors(self, scene, continuous_time_s):
        """Project active and recently occluded tracklets into shape-agnostic rigid-body priors."""
        b = self.builder
        spec = self.spec
        if not b.frames or spec.geometry_mode == 'aperture':
            return None
        prev = b.frames[-1]
        noise, speed = b.scales.noise, b.scales.speed
        coplanar = spec.coplanar_sigma
        surf_sig = spec.surface_depth_sigma
        fold = symmetry_fold_of(spec.pose_symmetry)
        diam_win = window_frames(2.0 * spec.concealment_window_s, b.scales.cadence, minimum=4)
        seeded_by_node = {node: key for key, node in self.roots.items()}
        active_set = set(prev.nodes)
        recent = list(prev.nodes)
        tau_win = surf_sig * max(spec.motion_persistence, 1.0) * max(b.scales.diameter, noise) / max(speed, MIN_MOTION_SCALE)

        for tid in range(len(b.tracklets) - 1, -1, -1):
            if tid in active_set:
                continue
            trk = b.tracklets[tid]
            if len(trk.samples) < 2 and tid not in seeded_by_node:
                continue
            dt_g = continuous_time_s - b.time_at(trk.samples[-1][0])
            if 0. < dt_g <= tau_win or (tid in seeded_by_node and spec.geometry_mode in ('planar', 'hybrid')):
                recent.append(tid)

        def make_prior(tid, pred, d_stable, rad_p, is_active):
            key = seeded_by_node.get(tid)
            model = self.models.get(key) if key is not None else None
            trk = b.tracklets[tid]
            t_cloud = model.template_cloud if model is not None else None
            if spec.geometry_mode not in ('planar', 'hybrid'):
                t_cont, base_yaw = None, None
            elif model is not None and model.template_contour is not None:
                t_cont = model.template_contour
                base_yaw = model.yaw_rad
            else:
                t_cont, base_yaw = trk.best_contour_and_yaw
            last_m = trk.samples[-1][1]
            cur_yaw = last_m.yaw_rad if last_m.pose_verified else None
            rel_yaw = (float(cur_yaw - base_yaw)
                       if (fold != 'inf' and cur_yaw is not None and base_yaw is not None) else None)
            return ShapePrior(
                pred, d_stable, rad_p, template_cloud=t_cloud, template_contour=t_cont,
                yaw_rad=rel_yaw, symmetry_fold=fold, seeded=(key is not None), active=is_active,
            )

        priors = []
        gap_cands = []
        for tid in recent:
            trk = b.tracklets[tid]
            if len(trk.samples) < 2 and tid not in seeded_by_node and tid not in active_set:
                continue
            ref, m = trk.samples[-1]
            dt = continuous_time_s - b.time_at(ref)
            d_stable = endpoint_intrinsic_diam(trk, True, window=diam_win)
            pred = predict(trk.samples, continuous_time_s, spec, b.scales,
                           time_at=b.time_at, blind=(tid not in active_set))
            drift = 0. if spec.motion_persistence <= 0. else speed * max(0., dt)
            rad_p = drift + coplanar * noise
            if tid in active_set:
                priors.append(make_prior(tid, pred, d_stable, rad_p, True))
            elif noise + drift <= .5 * d_stable or (tid in seeded_by_node and spec.geometry_mode in ('planar', 'hybrid')):
                gap_cands.append((tid, pred, d_stable, rad_p, m.size))

        if gap_cands:
            g_xyz = np.array([g[1] for g in gap_cands], dtype=float)
            g_sz = np.array([g[4] for g in gap_cands], dtype=float)
            g_vis = assess_visibility_many(
                scene.obs, g_xyz, g_sz,
                surface_sigma=surf_sig, jitter_ratio=spec.centroid_jitter_ratio,
            )
            for (tid, pred, d_stable, rad_p, _), los in zip(gap_cands, g_vis):
                if is_empty_clear(los):
                    continue
                dup_tol = coplanar * scene.pixel_pitch if spec.geometry_mode == 'planar' else .5 * d_stable
                if any(float(np.linalg.norm(pred - p0.center)) < dup_tol for p0 in priors):
                    continue
                priors.append(make_prior(tid, pred, d_stable, rad_p, False))
        return priors if priors else None

    def feed(self, observation, external_proposals=None, held=None, action_lineage=None):
        t0 = time.monotonic()
        obs = freeze_observation(observation)
        ref = obs.ref
        self._transition(ref)
        b = self.builder
        spec = self.spec
        coplanar = spec.coplanar_sigma
        if b.frames and b.frames[-1].obs.ref == ref:
            return self.stream
        if b.frames:
            prev_t = b.frames[-1].continuous_time_s
            prev_ref = b.frames[-1].obs.ref
            raw_t = float(ref.time_s)
            if spec.phase_continuity and raw_t + self._time_offset_s <= prev_t:
                if ref.phase != prev_ref.phase or raw_t <= float(prev_ref.time_s):
                    self._time_offset_s = (prev_t + max(float(obs.control_dt), 1e-3)) - raw_t
            cont_t = raw_t + self._time_offset_s
            if cont_t <= prev_t:
                raise ValueError('Non-increasing observation timestamp')
        else:
            self._time_offset_s = 0.0
            cont_t = float(ref.time_s)

        held_roi = None
        if spec.manipulated_targets and held and b.frames and b.frames[-1].obs.tcp is not None and obs.tcp is not None:
            hid = held.get('id')
            st = self.stream.tracks.get(hid) if hid else None
            if st is not None and st.measured is not None:
                c_pred = kinematic_attached(st.measured.xyz, b.frames[-1].obs.tcp, obs.tcp)
                held_roi = (c_pred, .5 * diameter(st.measured) + coplanar * b.scales.noise)

        scene = FrameContext(obs, spec, self.cache, held_roi)
        if spec.geometry_mode == 'planar' and spec.population_mode == 'closed' and scene.support is not None and self.roots:
            heights = [self.models[k].height_above_support_m for k in self.roots if k in self.models]
            scene.set_elevation_band(heights, bounded=not spec.manipulated_targets)

        priors = self._active_priors(scene, cont_t)
        rows = extract_scene(scene, priors)

        if spec.pose_symmetry == 'se3_rigid' and self.roots:
            for key, rnode in self.roots.items():
                if key not in self.models:
                    continue
                trk = b.tracklets[rnode]
                last_ref, last_m = trk.samples[-1]
                pred = predict(trk.samples, cont_t, spec, b.scales, time_at=b.time_at)
                rad = self._search_radius(diameter(last_m), max(0., cont_t - b.time_at(last_ref)))
                if not any(float(np.linalg.norm(m.xyz - pred)) < .5 * diameter(m) for m in rows):
                    extra = extract_roi(scene, pred, rad, model=self.models[key], prior=last_m.pose_rpy)
                    if len(extra) == 1:
                        rows.append(extra[0])

        if external_proposals:
            for prop in external_proposals:
                if not any(float(np.linalg.norm(prop.xyz - m.xyz)) < .5 * diameter(m) for m in rows):
                    rows.append(prop)

        if b.frames and spec.motion_persistence > 0. and cont_t - b.frames[-1].continuous_time_s <= coplanar * max(b.scales.cadence, float(obs.control_dt)):
            prev_scene = (self._prev_scene if self._prev_scene is not None and self._prev_scene.obs.ref == b.frames[-1].obs.ref
                          else FrameContext(b.frames[-1].obs, spec, self.cache, replay_frame=b.frames[-1]))
            compute_rgbd_flow(prev_scene, scene, b.frames[-1].candidates, rows)
        self._prev_scene = scene

        if action_lineage:
            for k in ('held', 'anchors', 'proofs'):
                self.lineage[k].extend(action_lineage.get(k, ()))

        frame = b.add(obs, rows, cont_t, held=held, pitch=scene.pixel_pitch, workspace_span=scene.workspace_span)
        frame.support = scene.support
        frame.held_roi = held_roi
        frame.view_products = {
            name: (v.pixel_pitch,
                   None if v.foreground is None else np.packbits(v.foreground.ravel()),
                   None if v.flat_foreground is None else np.packbits(v.flat_foreground.ravel()))
            for name, v in scene.views.items()
        }

        for s in list(self.seeds.values()):
            if s.seed_id not in self.roots and (s.phase is None or s.phase == ref.phase) and (s.frame_index is None or s.frame_index == ref.index):
                self._bind(s, frame)

        if spec.pose_symmetry == 'se3_rigid':
            for j, (node, m) in enumerate(zip(frame.nodes, frame.candidates)):
                trk = b.tracklets[node]
                key = trk.seed_id or trk.track_id
                if key not in self.models:
                    self.models[key] = reference_model(m, scene)
                else:
                    prior_rpy = trk.samples[-2][1].pose_rpy if len(trk.samples) >= 2 else None
                    reg = register_measurement(m, self.models[key], spec, prior=prior_rpy)
                    if reg is not None:
                        frame.replace_candidate(j, reg)
                        trk.samples[-1] = (ref, reg)

        self.feed_seconds += time.monotonic() - t0
        self._stream_cache = None
        return _LazyStep(self)

    def _build_stream_output(self):
        """Lightweight causal forward-filter output reading directly from TrackletBuilder."""
        b = self.builder
        if not b.frames:
            return StepOutput(None, {}, TrackerDiagnostics())
        cur = b.frames[-1]
        ref = cur.obs.ref
        cur_t = cur.continuous_time_s
        tracks = {}
        active_map = {n: c for n, c in zip(cur.nodes, cur.candidates)}
        seen_nodes = set()
        for key, s in self.seeds.items():
            if key in self.roots:
                n = self.roots[key]
                seen_nodes.add(n)
                trk = b.tracklets[n]
                m = active_map.get(n)
                last_ref, last_m = trk.samples[-1]
                gap = max(0., cur_t - b.time_at(last_ref))
                vis = Visibility.OBSERVED if m is not None else Visibility.PREDICTED
                pred = None if m is not None else {'xyz': predict(trk.samples, cur_t, self.spec, b.scales, time_at=b.time_at, blind=True), 'ref': ref}
                tracks[key] = TrackState(
                    track_id=key, label=s.label, kind=s.kind, anonymous=False,
                    measured=m, last_seen=last_ref, predicted=pred, visibility=vis,
                    tentative=False, lost=False, confidence=1.0 - exp(-0.5 * len(trk.samples)),
                    gap_s=gap, unprotected_gap_s=gap, pose_verified=bool(last_m.pose_verified),
                    evidence_refs=[_provenance(last_ref)],
                )
            else:
                tracks[key] = TrackState(
                    track_id=key, label=s.label, kind=s.kind, anonymous=False,
                    visibility=Visibility.AMBIGUOUS if key in self.pending else Visibility.RETIRED,
                    tentative=False, lost=(key not in self.pending), confidence=0.0,
                )
        if self.spec.population_mode != 'single' or not self.seeds:
            for n, m in active_map.items():
                if n in seen_nodes:
                    continue
                trk = b.tracklets[n]
                tracks[trk.track_id] = TrackState(
                    track_id=trk.track_id, label=trk.track_id, kind=trk.kind, anonymous=True,
                    measured=m, last_seen=ref, visibility=Visibility.OBSERVED,
                    tentative=(len(trk.samples) < 2), confidence=1.0 - exp(-0.5 * len(trk.samples)),
                    pose_verified=bool(m.pose_verified), evidence_refs=[_provenance(ref)],
                )
        diag = TrackerDiagnostics(
            feed_ms_mean=1000. * self.feed_seconds / max(1, len(b.frames)),
            frame_count=len(b.frames), tracklet_count=len(b.tracklets),
            episode_stats=b.scales.summary(),
        )
        return StepOutput(ref, tracks, diag)

    def _resolve_pending_seeds(self):
        """Jointly resolve deferred competing/missing seeds using perception disambiguation."""
        b = self.builder
        if not self.pending or len(b.frames) <= 1:
            return
        trans_win = window_frames(self.spec.concealment_window_s, b.scales.cadence, minimum=2)
        changed = True
        while changed:
            changed = False
            claimed = set(self.roots.values())
            for key, info in list(self.pending.items()):
                seed = self.seeds[key]
                frame = b.frames[info['frame_pos']]
                scene = FrameContext(frame.obs, self.spec, self.cache, replay_frame=frame)
                if info['kind'] == 'competing':
                    unclaimed = [n for n in info['nodes'] if n not in claimed and n < len(b.tracklets)]
                    if len(unclaimed) == 1:
                        n = unclaimed[0]
                        m = b.tracklets[n].samples[0][1]
                        self._bind_node(seed, frame, n, m, reference_model(m, scene))
                        claimed.add(n)
                        changed = True
                        continue
                    if len(unclaimed) > 1:
                        picked = resolve_competing_seed_node(scene, seed, frame, unclaimed, b.tracklets)
                        if picked is not None:
                            n, m = picked
                            self._bind_node(seed, frame, n, m, reference_model(m, scene))
                            claimed.add(n)
                            changed = True
                elif info['kind'] == 'missing':
                    pos = info['frame_pos']
                    anchor = info['anchor_xyz']
                    t_pos = b.frames[pos].continuous_time_s
                    scan = ([pos] + [p for p in range(pos + 1, min(len(b.frames), pos + trans_win + 1))]
                            + ([pos - 1] if pos > 0 else []))
                    for fpos in scan:
                        fr = b.frames[fpos]
                        rad = self._search_radius(b.scales.diameter, abs(fr.continuous_time_s - t_pos))
                        close = [(n, c) for n, c in zip(fr.nodes, fr.candidates)
                                 if n not in claimed and compatible_seed_kind(c.kind, seed.kind)
                                 and (seed.color_hint is None or c.color == seed.color_hint)
                                 and float(np.linalg.norm(c.xyz - anchor)) <= rad]
                        if len(close) == 1:
                            n, m = close[0]
                            sc = FrameContext(fr.obs, self.spec, self.cache, replay_frame=fr)
                            self._bind_node(seed, fr, n, m, reference_model(m, sc))
                            claimed.add(n)
                            changed = True
                            break

    def _redetect(self, nodes, covers, owners, *, force=False):
        """Frame-batched top-down predictive-ellipsoid ROI recovery along interior and trailing gaps."""
        b = self.builder
        spec = self.spec
        if not covers:
            return 0
        links = covers[0][0]
        last_f = len(b.frames) - 1
        last_ref = b.frames[last_f].obs.ref
        if not force and len(covers) <= 1 and spec.pose_symmetry != 'se3_rigid':
            if owners and all(nodes[chain(links, rn)[-1]].samples[-1][0] == last_ref for rn in owners):
                return 0
        probe_limit = spec.ray_probes_per_gap
        preds = set(links.values())
        heads = [i for i in range(len(nodes)) if i not in preds]
        by_frame = defaultdict(list)
        models_by_gap = {}
        gap_id = 0
        for head in heads:
            path = chain(links, head)
            owned_key = next((owners[n] for n in path if n in owners), None)
            if owned_key is None:
                continue
            model = self.models.get(owned_key)
            if model is None:
                ref_m = nodes[path[0]].samples[0][1]
                fr0 = b.frames[b.frame_pos(ref_m.ref)]
                model = reference_model(ref_m, FrameContext(fr0.obs, spec, self.cache, replay_frame=fr0))
            for a, z in zip(path, path[1:]):
                fa = b.frame_pos(nodes[a].samples[-1][0])
                fz = b.frame_pos(nodes[z].samples[0][0])
                if fz - fa <= 1:
                    continue
                pa, pz = nodes[a].samples[-1][1].xyz, nodes[z].samples[0][1].xyz
                da = diameter(nodes[a].samples[-1][1])
                sz_a = nodes[a].samples[-1][1].size
                probes = list(probe_indices(fa + 1, fz, probe_limit))
                t0, t1 = b.frames[fa].continuous_time_s, b.frames[fz].continuous_time_s
                dt_s = max(t1 - t0, MIN_MOTION_SCALE)
                models_by_gap[gap_id] = model
                for fi in probes:
                    t_fi = b.frames[fi].continuous_time_s
                    alpha = (t_fi - t0) / dt_s
                    qxyz = pa + alpha * (pz - pa)
                    fr = b.frames[fi]
                    if any(float(np.linalg.norm(c.xyz - qxyz)) < .5 * diameter(c) for c in fr.candidates):
                        continue
                    rad = self._search_radius(da, max(0., min(t_fi - t0, t1 - t_fi)))
                    by_frame[fi].append((gap_id, qxyz, sz_a, rad))
                gap_id += 1
            tail_n = path[-1]
            f_tail = b.frame_pos(nodes[tail_n].samples[-1][0])
            if f_tail < last_f:
                m_tail = nodes[tail_n].samples[-1][1]
                da = diameter(m_tail)
                t_tail = b.frames[f_tail].continuous_time_s
                t_probes = sorted(set(probe_indices(f_tail + 1, last_f + 1, probe_limit)) | {last_f})
                models_by_gap[gap_id] = model
                for fi in t_probes:
                    fr = b.frames[fi]
                    qxyz = predict(nodes[tail_n].samples, fr.continuous_time_s, spec, b.scales,
                                   time_at=b.time_at, blind=True)
                    if any(float(np.linalg.norm(c.xyz - qxyz)) < .5 * diameter(c) for c in fr.candidates):
                        continue
                    rad = self._search_radius(da, max(0., fr.continuous_time_s - t_tail))
                    by_frame[fi].append((gap_id, qxyz, m_tail.size, rad))
                gap_id += 1
        if not by_frame:
            return 0
        recovered_by_gap = defaultdict(list)
        for fi in sorted(by_frame):
            items = by_frame[fi]
            fr = b.frames[fi]
            xyz_arr = np.array([it[1] for it in items], dtype=float)
            sz_arr = np.array([it[2] for it in items], dtype=float)
            occ = fully_occluded_many(
                fr.obs, xyz_arr, sz_arr,
                surface_sigma=spec.surface_depth_sigma, jitter_ratio=spec.centroid_jitter_ratio,
            )
            rem = np.flatnonzero(~occ)
            if not len(rem):
                continue
            sc = FrameContext(fr.obs, spec, self.cache, replay_frame=fr)
            rads = np.array([items[i][3] for i in rem], dtype=float)
            supp = recovery_support(sc, xyz_arr[rem], rads)
            for loc_i in np.flatnonzero(supp):
                gid, qxyz, _, rad = items[int(rem[loc_i])]
                hits = extract_roi(sc, qxyz, rad, model=models_by_gap[gid], recovery=True)
                if len(hits) == 1 and not any(float(np.linalg.norm(c.xyz - hits[0].xyz)) < .5 * diameter(hits[0]) for c in fr.candidates):
                    recovered_by_gap[gid].append((fr.obs.ref, hits[0]))
        added = 0
        for rec in recovered_by_gap.values():
            if rec:
                rec.sort(key=lambda pair: pair[0].index)
                tid = len(nodes)
                nodes.append(Tracklet(f'recovered-{tid}', rec, rec[0][1].color, rec[0][1].kind))
                added += len(rec)
        return added

    def _assemble_track(self, tid, label, kind, anonymous, root_node, nodes, covers, owners, use_dir, seed_obj=None):
        b = self.builder
        spec = self.spec
        last_frame = b.frames[-1]
        ref = last_frame.obs.ref
        orient = use_dir if seed_obj is not None else 'bidirectional'
        alt_paths = []
        for lnks, sc in covers:
            p = tuple(resolve_chain(lnks, root_node, orient))
            if not any(p == ap for ap, _ in alt_paths):
                alt_paths.append((p, sc))
        map_path, map_sc = alt_paths[0]
        meas_by_f = {r.key: m for n in map_path for r, m in nodes[n].samples}

        competing_final = []
        map_end_m = nodes[map_path[-1]].samples[-1][1]
        for ap, sc in alt_paths[1:]:
            if sc > map_sc + spec.decision_margin + 1e-9:
                continue
            end_m = nodes[ap[-1]].samples[-1][1]
            same_end = (end_m.ref == map_end_m.ref
                        and float(np.linalg.norm(end_m.xyz - map_end_m.xyz)) <= spec.coplanar_sigma * b.scales.noise)
            if not same_end:
                if spec.class_equivalence and seed_obj is not None:
                    other_k = next((owners[n] for n in ap if n in owners and owners[n] != tid), None)
                    if other_k is not None and self.seeds[other_k].label == seed_obj.label:
                        continue
                competing_final.append({'xyz': end_m.xyz.copy(), 'ref': end_m.ref, 'margin': float(sc - map_sc)})

        margin = None if not alt_paths[1:] else float(alt_paths[1][1] - map_sc)
        all_refs = [fr.obs.ref for fr in b.frames]
        smoothed = smooth_positions(all_refs, meas_by_f, b.scales, time_at=b.time_at)
        history, last_seen, last_m = [], None, None
        for fr in b.frames:
            fkey = fr.obs.ref.key
            m = meas_by_f.get(fkey)
            if m is not None:
                last_seen, last_m = fr.obs.ref, m
                history.append(_entry(fr.obs.ref, m, None, Visibility.OBSERVED))
            elif fkey in smoothed:
                history.append(_entry(fr.obs.ref, None, {'xyz': smoothed[fkey], 'ref': fr.obs.ref}, Visibility.OCCLUDED))
            elif last_m is not None:
                history.append(_entry(fr.obs.ref, None, {'xyz': last_m.xyz.copy(), 'ref': fr.obs.ref}, Visibility.PREDICTED))

        final_m = meas_by_f.get(ref.key)
        if spec.pose_symmetry == 'se3_rigid' and final_m is not None and tid in self.models:
            reg = register_measurement(final_m, self.models[tid], spec, prior=final_m.pose_rpy)
            if reg is not None:
                final_m = reg
        gap = 0. if final_m is not None else (max(0., last_frame.continuous_time_s - b.time_at(last_seen)) if last_seen else 0.)
        if competing_final:
            vis = Visibility.AMBIGUOUS
            pred = {'xyz': final_m.xyz.copy(), 'ref': ref} if final_m is not None else ({'xyz': last_m.xyz.copy(), 'ref': ref} if last_m else None)
            meas_out = None
        elif final_m is not None:
            vis, pred, meas_out = Visibility.OBSERVED, None, final_m
        elif last_m is not None:
            los = assess_visibility(
                last_frame.obs, last_m.xyz, last_m.size,
                surface_sigma=spec.surface_depth_sigma, jitter_ratio=spec.centroid_jitter_ratio,
            )
            vis = Visibility.OCCLUDED if los['state'] == 'occluded' else Visibility.PREDICTED
            pred = {'xyz': predict(nodes[map_path[-1]].samples, last_frame.continuous_time_s, spec, b.scales,
                                   time_at=b.time_at, blind=True), 'ref': ref}
            meas_out = None
        else:
            vis, pred, meas_out = Visibility.RETIRED, None, None

        denom = sum(exp(-max(0., sc - map_sc)) for _, sc in alt_paths)
        conf = (1.0 / denom) if vis == Visibility.OBSERVED else (0.5 / denom if vis == Visibility.OCCLUDED else 0.0)
        return TrackState(
            track_id=tid, label=label, kind=kind, anonymous=anonymous,
            measured=meas_out, last_seen=last_seen, predicted=pred, visibility=vis,
            tentative=False, lost=(vis == Visibility.RETIRED), confidence=float(conf),
            ambiguity_margin=margin, alternatives=competing_final,
            gap_s=gap, unprotected_gap_s=0. if vis == Visibility.OCCLUDED else gap,
            pose_verified=bool(meas_out.pose_verified) if meas_out else False,
            history=history, evidence_refs=[_provenance(last_seen)] if last_seen else [],
        )

    def solve(self, seeds=None, direction=None, redetect_gaps=None, action_lineage=None):
        t0 = time.monotonic()
        self.spec = validate_spec(self.spec)
        spec = self.spec
        use_dir = spec.direction if direction is None else direction
        if use_dir not in ('bidirectional', 'forward', 'backward'):
            raise ValueError('Invalid direction')
        if redetect_gaps is not None and type(redetect_gaps) is not bool:
            raise ValueError('redetect_gaps must be boolean or None')
        if seeds:
            self.seed(seeds)
        if action_lineage:
            for k in ('held', 'anchors', 'proofs'):
                self.lineage[k].extend(action_lineage.get(k, ()))

        b = self.builder
        if not b.frames:
            return SolveResult(None, {}, TrackerDiagnostics(), direction=use_dir)

        self._resolve_pending_seeds()
        owners = {node: key for key, node in self.roots.items() if node < len(b.tracklets)}
        nodes, owners = split_overlapping_tracklets(b.tracklets, b, owners)

        beam_k = spec.hypothesis_beam_width
        matrix = build_flow_matrix(nodes, b, owners)
        covers = k_best_covers(matrix, owners, k=beam_k, margin=spec.decision_margin)

        redetected = 0
        if redetect_gaps is not False:
            redetected = self._redetect(nodes, covers, owners, force=(redetect_gaps is True))
            if redetected:
                matrix = build_flow_matrix(nodes, b, owners)
                covers = k_best_covers(matrix, owners, k=beam_k, margin=spec.decision_margin)

        last_frame = b.frames[-1]
        ref = last_frame.obs.ref
        best_links, best_score = covers[0]
        second_score = covers[1][1] if len(covers) > 1 else None
        tracks = {}
        root_by_seed = {owner: node for node, owner in owners.items()}

        covered_nodes = set()
        for key, s in self.seeds.items():
            if key in root_by_seed:
                rn = root_by_seed[key]
                covered_nodes.update(resolve_chain(best_links, rn, use_dir))
                tracks[key] = self._assemble_track(key, s.label, s.kind, False, rn, nodes, covers, owners, use_dir, seed_obj=s)
            else:
                tracks[key] = TrackState(
                    track_id=key, label=s.label, kind=s.kind, anonymous=False,
                    visibility=Visibility.AMBIGUOUS if key in self.pending else Visibility.RETIRED,
                    tentative=False, lost=(key not in self.pending), confidence=0.0,
                )

        if spec.population_mode != 'single' or not self.seeds:
            preds = set(best_links.values())
            for h in range(len(nodes)):
                if h in preds or h in covered_nodes:
                    continue
                p = resolve_chain(best_links, h)
                if any(n in covered_nodes for n in p):
                    continue
                covered_nodes.update(p)
                tid = nodes[h].track_id
                tracks[tid] = self._assemble_track(tid, tid, nodes[h].kind, True, h, nodes, covers, owners, use_dir)

        diag = TrackerDiagnostics(
            min_margin=None if second_score is None else float(second_score - best_score),
            feed_ms_mean=1000. * self.feed_seconds / max(1, len(b.frames)),
            solve_ms=1000. * (time.monotonic() - t0),
            frame_count=len(b.frames), tracklet_count=len(nodes), beam_count=len(covers),
            episode_stats={**b.scales.summary(), 'redetected_measurements': redetected},
        )
        self.output = SolveResult(ref, tracks, diag, direction=use_dir)
        return self.output

    def query(self, selector=None, **filters):
        res = self.output if self.output is not None else self.stream
        return res.query(selector, **filters)

    def snapshot(self):
        return deepcopy(self.output if self.output is not None else self.stream)


def audit_robustness(tracker, *, seeds=None):
    return tracker.solve(seeds=seeds).diagnostics


def build_tracker(spec=None, *, cache=None, **kwargs):
    if spec is None:
        return ParameterizedTracker(TrackerSpec(**kwargs), cache=cache)
    validated = validate_spec(spec)
    if kwargs:
        validated = replace(validated, **kwargs)
    return ParameterizedTracker(validated, cache=cache)
