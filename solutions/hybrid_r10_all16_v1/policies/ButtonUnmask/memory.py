"""Scale-adaptive spatiotemporal scene memory binding revealed cubes to covers with optimal assignment."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import linear_sum_assignment

from poliact.contracts import Observation

from .instruction import TaskPlan
from .perception import (
    EntityObs,
    SceneStaticLayout,
    classify_rgb_samples,
    color_distance,
    extract_frame_entities,
)


@dataclass
class ObjectSlot:
    """Persistent tabletop location recording reversible height states, pre-cover cube identity, and cover geometry."""

    slot_id: int
    xy: np.ndarray
    radius_m: float = 0.035

    # Cube (uncovered lower-height state) evidence
    cube_xy_sum: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    cube_h_sum: float = 0.0
    cube_obs_count: int = 0
    cube_first_step: int | None = None
    cube_last_step: int | None = None
    rgb_chunks: list[np.ndarray] = field(default_factory=list)
    weight_chunks: list[np.ndarray] = field(default_factory=list)
    views_seen: set[str] = field(default_factory=set)

    # Cover (enclosing higher/stepped state) evidence
    cover_xy_sum: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    cover_h_sum: float = 0.0
    cover_rad_sum: float = 0.0
    cover_obs_count: int = 0
    cover_first_step: int | None = None
    cover_last_step: int | None = None
    covered_now: bool = False

    # Frozen identity fields populated at lock()
    locked_color: str = "empty"
    locked_hsv: dict[str, float] = field(default_factory=dict)

    @property
    def has_cube(self) -> bool:
        return self.cube_obs_count >= 2

    @property
    def has_cover(self) -> bool:
        return self.cover_obs_count >= 2

    @property
    def cover_xy(self) -> np.ndarray:
        if self.cover_obs_count > 0:
            return self.cover_xy_sum / float(self.cover_obs_count)
        return self.xy.copy()

    @property
    def cover_height_m(self) -> float:
        if self.cover_obs_count > 0:
            return self.cover_h_sum / float(self.cover_obs_count)
        if self.cube_obs_count > 0:
            return (self.cube_h_sum / float(self.cube_obs_count)) * 1.8
        return 0.075

    @property
    def cover_radius_m(self) -> float:
        if self.cover_obs_count > 0:
            return self.cover_rad_sum / float(self.cover_obs_count)
        return self.radius_m

    def cover_top_z(self, layout: SceneStaticLayout) -> float:
        """World Z of cover top evaluated on the calibrated support plane at this slot's XY."""
        return layout.support_z_at(self.cover_xy) + self.cover_height_m

    def compute_color(self, *, v_white_ref: float = 0.90) -> tuple[str, dict[str, float]]:
        if not self.rgb_chunks:
            return "empty", {"h": 0.0, "h_valid": 0.0, "s": 0.0, "v": 0.0, "v_hi": 0.0, "v_norm": 0.0}
        rgb = np.vstack(self.rgb_chunks)
        w = np.concatenate(self.weight_chunks)
        return classify_rgb_samples(rgb, w, v_white_ref=v_white_ref)


class SceneMemory:
    """Continuous observer tracking cubes, covers, adaptive inter-batch cadence, and scene white balance."""

    def __init__(self, layout: SceneStaticLayout) -> None:
        self.layout = layout
        self.slots: list[ObjectSlot] = []
        self.locked: bool = False
        self.frames_ingested: int = 0
        self.last_step: int = 0
        self.last_change_step: int = 0
        self.consecutive_no_uncovered: int = 0

        # Online scale-invariant height references (updated empirically from scene observations)
        self._cube_heights: list[float] = []
        self._cover_heights: list[float] = []
        self._cover_v_samples: list[float] = []

        # Adaptive temporal cadence tracking (for t -> a*t + b invariance)
        self._in_reveal_wave: bool = False
        self._last_wave_end_step: int | None = None
        self.observed_inter_batch_gaps: list[int] = []

    @property
    def v_white_ref(self) -> float:
        """Scene-relative white brightness reference from observed covers (adapts to global exposure/dimming)."""
        if len(self._cover_v_samples) >= 5:
            return float(np.clip(np.quantile(self._cover_v_samples, 0.88), 0.30, 1.0))
        return 0.90

    def _find_or_create_slot(self, ent: EntityObs) -> ObjectSlot:
        best: ObjectSlot | None = None
        best_d = float("inf")
        for sl in self.slots:
            # Adaptive association radius derived from observed entity & slot footprints
            gate = float(np.clip(0.85 * (ent.radius_m + sl.radius_m), 0.032, 0.070))
            d = float(np.linalg.norm(ent.xy - sl.xy))
            if d < gate and d < best_d:
                best_d = d
                best = sl
        if best is None:
            best = ObjectSlot(slot_id=len(self.slots), xy=ent.xy.copy(), radius_m=max(ent.radius_m, 0.025))
            self.slots.append(best)
        return best

    def _classify_entity_role(self, ent: EntityObs, slot: ObjectSlot) -> str:
        """Classify one EntityObs as 'cover' or 'cube' using scale-invariant bimodal height + within-slot transitions."""
        # 1. Scene-wide bimodal height separation once both classes have solid empirical samples
        if len(self._cube_heights) >= 4 and len(self._cover_heights) >= 4:
            h_cu = float(np.median(self._cube_heights))
            h_co = float(np.median(self._cover_heights))
            if h_co >= h_cu * 1.28:
                split = 0.5 * (h_cu + h_co)
                return "cover" if ent.top_h >= split else "cube"

        # 2. Within-slot temporal height jump (cube -> cover OR cover -> cube!)
        if slot.cube_obs_count >= 2:
            cube_h = slot.cube_h_sum / float(slot.cube_obs_count)
            if ent.top_h >= cube_h * 1.32:
                return "cover"
            if ent.top_h <= cube_h * 1.22:
                return "cube"
        if slot.cover_obs_count >= 2:
            cov_h = slot.cover_h_sum / float(slot.cover_obs_count)
            if ent.top_h <= cov_h * 0.72:
                return "cube"
            if ent.top_h >= cov_h * 0.82:
                return "cover"

        # 3. Single-class bootstrapping (e.g., Batch 1 before covers drop, OR covers present on Frame 0)
        if self._cube_heights:
            h_cu = float(np.median(self._cube_heights))
            if ent.top_h >= h_cu * 1.35:
                return "cover"
            if ent.top_h <= h_cu * 1.20:
                return "cube"
        if self._cover_heights:
            h_co = float(np.median(self._cover_heights))
            if ent.top_h <= h_co * 0.70:
                return "cube"
            if ent.top_h >= h_co * 0.82:
                return "cover"

        # Cold-start heuristic (zero height references yet): saturated -> cube; stepped achromatic -> cover
        if ent.mean_saturation >= 0.24:
            return "cube"
        if ent.step_ratio < 0.78 and float(np.max(ent.span_xy)) >= 0.048:
            return "cover"
        mean_span = float(np.mean(ent.span_xy))
        if ent.top_h > 0.056 and mean_span > 0.046:
            return "cover"
        return "cube"

    def ingest(self, obs: Observation) -> None:
        """Process one live Observation; updates reversible cube/cover state while unlocked."""
        self.frames_ingested += 1
        if self.locked:
            return
        step = int(obs.ref.step)
        self.last_step = step

        entities = extract_frame_entities(obs, self.layout)
        # Mark all slots uncovered until confirmed covered on THIS frame (reversible cover state!)
        for sl in self.slots:
            sl.covered_now = False

        changed = False
        active_uncovered = 0
        for ent in entities:
            sl = self._find_or_create_slot(ent)
            role = self._classify_entity_role(ent, sl)
            if role == "cover":
                # Ignore extreme height outliers (e.g. transient arm-link noise spikes) once real cover height is known
                if len(self._cover_heights) >= 6:
                    h_co_med = float(np.median(self._cover_heights))
                    if ent.top_h > h_co_med * 1.55:
                        continue
                was_covered = sl.has_cover
                sl.covered_now = True
                sl.cover_xy_sum += ent.xy
                sl.cover_h_sum += ent.top_h
                sl.cover_rad_sum += ent.radius_m
                sl.cover_obs_count += 1
                if sl.cover_first_step is None:
                    sl.cover_first_step = step
                sl.cover_last_step = step
                sl.radius_m = max(sl.radius_m, sl.cover_radius_m)
                # Anchor slot XY gently without letting a transient offset drag it away from an observed cube
                if 3 <= sl.cover_obs_count <= 20:
                    cov_xy = sl.cover_xy
                    if sl.cube_obs_count >= 3:
                        cu_xy = sl.cube_xy_sum / float(sl.cube_obs_count)
                        if float(np.linalg.norm(cov_xy - cu_xy)) < 0.032:
                            sl.xy = cov_xy
                    else:
                        sl.xy = cov_xy
                if len(self._cover_heights) < 200:
                    self._cover_heights.append(ent.top_h)
                if ent.mean_saturation < 0.22 and len(self._cover_v_samples) < 200:
                    self._cover_v_samples.append(ent.v_bright)
                if not was_covered and sl.has_cover:
                    changed = True
            else:
                # Reversible rule: record cube whenever NO cover is currently seated on this slot!
                # Works both for reveal-before-cover AND cover-present-then-unmask-then-recover!
                if sl.covered_now:
                    continue
                active_uncovered += 1
                sl.cube_xy_sum += ent.xy
                sl.cube_h_sum += ent.top_h
                sl.cube_obs_count += 1
                if sl.cube_first_step is None:
                    sl.cube_first_step = step
                sl.cube_last_step = step
                sl.views_seen.update(ent.views)
                if len(sl.rgb_chunks) < 24:
                    sl.rgb_chunks.append(ent.rgb_samples)
                    sl.weight_chunks.append(ent.sample_weights)
                if len(self._cube_heights) < 200:
                    self._cube_heights.append(ent.top_h)
                if not sl.has_cover:
                    sl.xy = sl.cube_xy_sum / float(sl.cube_obs_count)

        # Track reveal waves & empirical inter-batch gaps for temporal scaling invariance (t -> a*t + b)
        if active_uncovered > 0:
            if not self._in_reveal_wave:
                if self._last_wave_end_step is not None:
                    gap = step - self._last_wave_end_step
                    if 3 <= gap <= 120:
                        self.observed_inter_batch_gaps.append(gap)
                self._in_reveal_wave = True
            self.consecutive_no_uncovered = 0
            changed = True
        else:
            if self._in_reveal_wave and self.consecutive_no_uncovered == 2:
                self._in_reveal_wave = False
                self._last_wave_end_step = step
            self.consecutive_no_uncovered += 1

        if changed:
            self.last_change_step = step

    @property
    def covered_slots(self) -> list[ObjectSlot]:
        """Static covers confirmed present through the recent pre-lock observations."""
        return [
            s
            for s in self.slots
            if s.has_cover and (s.cover_last_step is not None and s.cover_last_step >= self.last_step - 15)
        ]

    @property
    def active_uncovered_now(self) -> bool:
        return self.consecutive_no_uncovered == 0

    def _has_planned_minimums(self, plan: TaskPlan) -> bool:
        """Check whether all fixed-count planned colors are present (never treats 'all' as satisfied at 1)."""
        if not plan.targets:
            return len(self.covered_slots) > 0
        # Any 'all' or wildcard quantifier requires waiting for the full adaptive inter-batch quiescence window
        if any(spec.quantifier == "all" or spec.color == "*" for spec in plan.targets):
            return False
        v_ref = self.v_white_ref
        available: dict[str, int] = {}
        for sl in self.covered_slots:
            if not sl.has_cube:
                continue
            col, _ = sl.compute_color(v_white_ref=v_ref)
            if col not in plan.excluded_colors:
                available[col] = available.get(col, 0) + 1
        needed: dict[str, int] = {}
        for spec in plan.targets:
            needed[spec.color] = needed.get(spec.color, 0) + max(1, int(spec.count or 1))
        return all(available.get(c, 0) >= n for c, n in needed.items())

    def is_quiescent(self, plan: TaskPlan) -> bool:
        """Adaptive quiescence test scaling automatically with empirically observed inter-batch gaps."""
        if self.consecutive_no_uncovered < 4:
            return False
        if not self.covered_slots:
            return False
        max_gap = max(self.observed_inter_batch_gaps) if self.observed_inter_batch_gaps else 14
        base_quiet = int(np.clip(round(2.4 * max_gap), 32, 80))
        extended_quiet = int(np.clip(round(3.0 * max_gap), 44, 96))
        required = base_quiet if self._has_planned_minimums(plan) else extended_quiet
        return (self.last_step - self.last_change_step) >= required

    def lock(self) -> None:
        """Freeze cube-to-cover identity table permanently before container execution begins."""
        self.locked = True
        v_ref = self.v_white_ref
        for sl in self.slots:
            if sl.has_cube:
                col, stats = sl.compute_color(v_white_ref=v_ref)
                sl.locked_color = col
                sl.locked_hsv = stats
            else:
                sl.locked_color = "empty"
                sl.locked_hsv = {"h": 0.0, "h_valid": 0.0, "s": 0.0, "v": 0.0, "v_hi": 0.0, "v_norm": 0.0}

    def all_cover_footprints(self) -> list[tuple[np.ndarray, float]]:
        """Return (xy, radius_m) for all known static covers (for adaptive C_free clearance planning)."""
        return [(sl.cover_xy, sl.cover_radius_m) for sl in self.covered_slots]

    def _slot_color_cost(self, sl: ObjectSlot, target_color: str) -> float:
        """Continuous match cost in [0, 1.2], rewarding exact taxonomy match while preserving smooth HSV ordering."""
        d = color_distance(sl.locked_hsv, target_color)
        if sl.locked_color == target_color:
            return max(0.0, d - 0.15)
        return d + 0.10

    def select_targets(self, plan: TaskPlan, start_xy: np.ndarray) -> list[ObjectSlot]:
        """Resolve ordered TaskPlan into concrete ObjectSlots via optimal global assignment + zero-abstention MAP."""
        if not self.locked:
            self.lock()

        ex_set = set(plan.excluded_colors)
        # Prefer covered slots with observed cubes; exclude any explicitly forbidden color
        covered_cubes = [sl for sl in self.covered_slots if sl.has_cube and sl.locked_color not in ex_set]
        all_legal_covered = [sl for sl in self.covered_slots if sl.locked_color not in ex_set]
        pool = covered_cubes if covered_cubes else (all_legal_covered if all_legal_covered else [sl for sl in self.slots if sl.has_cube and sl.locked_color not in ex_set])
        if not pool or not plan.targets:
            return []

        # Build list of individual fixed-count requests (for global optimal bipartite matching!)
        # and 'all'/wildcard group requests
        fixed_reqs: list[tuple[int, str]] = []  # (spec_idx, target_color)
        for si, spec in enumerate(plan.targets):
            if spec.quantifier != "all" and spec.color != "*":
                for _ in range(max(1, int(spec.count or 1))):
                    fixed_reqs.append((si, spec.color))

        assigned_by_spec: dict[int, list[ObjectSlot]] = {si: [] for si in range(len(plan.targets))}
        used_ids: set[int] = set()

        # 1. Solve optimal minimum-cost bipartite matching across all fixed-count target requests!
        #    Handles white-balance/hue boundary drift between adjacent planned colors AND partial-occlusion shortfalls.
        if fixed_reqs:
            match_pool = list(pool)
            if len(match_pool) < len(fixed_reqs):
                in_pool = {sl.slot_id for sl in match_pool}
                for extra in all_legal_covered:
                    if extra.slot_id not in in_pool:
                        match_pool.append(extra)
                        in_pool.add(extra.slot_id)
            if match_pool:
                n_req = len(fixed_reqs)
                n_cand = len(match_pool)
                cost = np.zeros((n_req, n_cand), dtype=np.float64)
                for r_i, (_, tcol) in enumerate(fixed_reqs):
                    for c_j, sl in enumerate(match_pool):
                        # Observed cubes always take priority; unmeasured legal covers serve only for shortfall recovery
                        cost[r_i, c_j] = self._slot_color_cost(sl, tcol) if sl.has_cube else 1.45
                row_ind, col_ind = linear_sum_assignment(cost)
                for r_i, c_j in zip(row_ind, col_ind):
                    spec_idx, _ = fixed_reqs[r_i]
                    sl = match_pool[c_j]
                    assigned_by_spec[spec_idx].append(sl)
                    used_ids.add(sl.slot_id)

        # 2. Resolve 'all' and wildcard ('*') specs from remaining non-excluded pool
        planned_named = {spec.color for spec in plan.targets if spec.color != "*"}
        for si, spec in enumerate(plan.targets):
            if spec.quantifier != "all" and spec.color != "*":
                continue
            rem = [sl for sl in pool if sl.slot_id not in used_ids]
            if not rem:
                continue
            if spec.color == "*":
                chosen = list(rem)
            else:
                exact = [sl for sl in rem if sl.locked_color == spec.color]
                # Also include near-boundary hue matches that are clearly closer to spec.color than any other planned color
                near = [
                    sl
                    for sl in rem
                    if sl.slot_id not in {e.slot_id for e in exact}
                    and color_distance(sl.locked_hsv, spec.color) < 0.26
                    and all(
                        color_distance(sl.locked_hsv, spec.color) < color_distance(sl.locked_hsv, oc)
                        for oc in planned_named
                        if oc != spec.color
                    )
                ]
                chosen = exact + near
                # Zero-EV abstention guard: if no exact/near match exists, pick best MAP candidate from remaining legal covers
                if not chosen:
                    best = min(rem, key=lambda sl: self._slot_color_cost(sl, spec.color))
                    chosen = [best]
            for sl in chosen:
                assigned_by_spec[si].append(sl)
                used_ids.add(sl.slot_id)

        # 3. Emit targets strictly in instructed clause order, ordering multi-target clauses via shortest path
        ordered: list[ObjectSlot] = []
        cur_xy = np.asarray(start_xy, dtype=np.float64).copy()
        for si in range(len(plan.targets)):
            group = list(assigned_by_spec[si])
            while group:
                nxt = min(group, key=lambda sl: float(np.linalg.norm(sl.cover_xy - cur_xy)))
                group.remove(nxt)
                ordered.append(nxt)
                cur_xy = nxt.cover_xy
        return ordered
