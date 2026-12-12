"""Physical demonstration event segmentation and temporal-anchor target resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from poliact.contracts import Detection, Observation
from poliact.perception import Perception

from .intent import TaskIntent
from .scene_perception import (
    detect_flat_rings,
    detect_tabletop_volumetric,
    detection_color_name,
    estimate_support_z,
    filter_graspable_objects,
    match_cube_by_color,
    rgb_color_score,
    rgb_matches_color,
)


@dataclass
class InteractionSegment:
    """Single low-Z robot interaction interval in the demonstration."""

    kind: str  # "PICK", "PLACE", "PRESS", "OTHER"
    start_idx: int
    end_idx: int
    min_idx: int
    time_s: float
    start_time_s: float
    end_time_s: float
    tcp_xyz: np.ndarray
    z_rel_m: float
    f_pre: float
    f_min: float
    f_post: float
    prev_bound_s: float
    next_bound_s: float


@dataclass
class ButtonPressEvent:
    """Verified button-press temporal anchor in the demonstration."""

    segment: InteractionSegment
    time_s: float
    xy: np.ndarray
    button_confirmed: bool


@dataclass
class PlaceEvent:
    """Paired (PICK -> PLACE) cube manipulation event in the demonstration."""

    pick_segment: InteractionSegment | None
    place_segment: InteractionSegment
    time_s: float
    pre_descent_time_s: float
    xy: np.ndarray
    cube_color: str
    cube_rgb: np.ndarray | None
    on_ring: bool
    ring_hits: int
    ring_probes: int
    unplace_time_s: float | None = None
    unplace_xy: np.ndarray | None = None


@dataclass
class DemoAnalysis:
    """Complete structured interpretation of the demonstration phase."""

    support_z: float
    ring_diameter_m: float
    button_presses: list[ButtonPressEvent]
    chosen_button: ButtonPressEvent | None
    button_xys: list[np.ndarray]
    place_events: list[PlaceEvent]
    matching_ring_places: list[PlaceEvent]
    target_event: PlaceEvent | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _window_median(
    values: np.ndarray,
    times: np.ndarray,
    t0: float,
    t1: float,
    fallback_idx: int,
) -> float:
    mask = (times >= t0) & (times <= t1)
    if np.any(mask):
        return float(np.median(values[mask]))
    idx = int(np.clip(fallback_idx, 0, len(values) - 1))
    return float(values[idx])


def _nearest_index(times: np.ndarray, target_t: float) -> int:
    return int(np.argmin(np.abs(times - target_t)))


def _adaptive_dip_threshold(z_rel: np.ndarray) -> float:
    """Derive low-Z contact threshold from the episode's own vertical trajectory profile."""
    z_low = float(np.percentile(z_rel, 5))
    upper = z_rel[z_rel > z_low + 0.03]
    if len(upper) >= 5:
        # Transit plateau sits around the lower-middle of elevated frames (below home park).
        z_transit = float(np.percentile(upper, 35))
        thresh = z_low + 0.48 * max(0.04, z_transit - z_low)
    else:
        thresh = z_low + 0.065
    return float(np.clip(thresh, z_low + 0.030, z_low + 0.085))


def _split_wide_interval(
    s: int,
    e: int,
    z_rel: np.ndarray,
    tcps: np.ndarray,
    fingers: np.ndarray,
    f_open: float,
) -> list[tuple[int, int]]:
    """Split a low-Z interval if a low-clearance horizontal carry joined two distinct dips."""
    if e - s < 4:
        return [(s, e)]
    seg_xy = tcps[s : e + 1, :2]
    xy_span = float(np.linalg.norm(seg_xy.max(axis=0) - seg_xy.min(axis=0)))
    if xy_span <= 0.055:
        return [(s, e)]

    # Split at the highest interior Z point (or midpoint of largest horizontal travel) recursively.
    interior = slice(s + 1, e)
    rel_peak = int(np.argmax(z_rel[interior])) + s + 1
    left_ok = (rel_peak - s) >= 2
    right_ok = (e - rel_peak) >= 2
    if left_ok and right_ok:
        # Trim the bridge frame if elevated, else split right at the peak.
        left = _split_wide_interval(s, rel_peak - 1, z_rel, tcps, fingers, f_open)
        right = _split_wide_interval(rel_peak + 1, e, z_rel, tcps, fingers, f_open)
        return left + right
    return [(s, e)]


def _segment_low_z_intervals(
    z_rel: np.ndarray,
    tcps: np.ndarray,
    times: np.ndarray,
    fingers: np.ndarray,
    f_open: float,
) -> list[tuple[int, int]]:
    """Extract contiguous low-Z TCP interaction intervals with low-carry splitting."""
    dip_thresh = _adaptive_dip_threshold(z_rel)
    low = z_rel < dip_thresh
    raw: list[tuple[int, int]] = []
    in_seg = False
    s = 0
    for i, flag in enumerate(low):
        if flag and not in_seg:
            s = i
            in_seg = True
        elif not flag and in_seg:
            raw.append((s, i - 1))
            in_seg = False
    if in_seg:
        raw.append((s, len(low) - 1))

    if not raw:
        return []

    # Merge tiny vertical jitter splits when gripper state and XY position barely changed.
    merged: list[tuple[int, int]] = [raw[0]]
    for s_next, e_next in raw[1:]:
        s_prev, e_prev = merged[-1]
        gap_s = float(times[s_next] - times[e_prev])
        f_diff = abs(float(fingers[s_next]) - float(fingers[e_prev]))
        xy_jump = float(np.linalg.norm(tcps[s_next, :2] - tcps[e_prev, :2]))
        if gap_s <= 0.28 and f_diff < 0.15 * f_open and xy_jump < 0.035:
            merged[-1] = (s_prev, e_next)
        else:
            merged.append((s_next, e_next))

    # Split any interval that merged two low-clearance interactions separated horizontally.
    result: list[tuple[int, int]] = []
    for s_i, e_i in merged:
        result.extend(_split_wide_interval(s_i, e_i, z_rel, tcps, fingers, f_open))
    return result


def _probe_volumetric_near(
    perception: Perception,
    demo_frames: Sequence[Observation],
    times: np.ndarray,
    probe_times: Sequence[float],
    target_xy: np.ndarray,
    support_z: float,
    max_dist_m: float,
    *,
    excluded_button_xys: Sequence[np.ndarray] | None = None,
    include_all_volumetric: bool = False,
) -> Detection | None:
    """Probe calibrated RGB-D frames near target_xy and return closest volumetric detection."""
    best_det: Detection | None = None
    best_dist = float("inf")
    seen_indices: set[int] = set()
    for pt in probe_times:
        idx = _nearest_index(times, pt)
        if idx in seen_indices:
            continue
        seen_indices.add(idx)
        all_vol = detect_tabletop_volumetric(perception, demo_frames[idx], support_z)
        pool = (
            all_vol
            if include_all_volumetric
            else filter_graspable_objects(all_vol, excluded_button_xys=excluded_button_xys)
        )
        for d in pool:
            dist = float(np.linalg.norm(np.asarray(d.xyz[:2], dtype=float) - target_xy))
            if dist <= max_dist_m and dist < best_dist:
                best_dist = dist
                best_det = d
    return best_det


def _clamped_probe_times(
    t_edge: float,
    bound_s: float,
    fractions: Sequence[float],
    max_offsets_s: Sequence[float],
    *,
    direction: int,
) -> list[float]:
    """Generate probe timestamps strictly clamped inside the gap to adjacent segments."""
    avail = max(0.0, (bound_s - t_edge) * direction)
    if avail <= 1e-4:
        return [t_edge]
    out: list[float] = []
    for frac, max_off in zip(fractions, max_offsets_s):
        off = min(max_off, frac * avail)
        out.append(t_edge + direction * off)
    return out


def _classify_segments(
    perception: Perception,
    demo_frames: Sequence[Observation],
    support_z: float,
) -> list[InteractionSegment]:
    """Segment and classify PICK, PLACE, and PRESS using scale-invariant grip deltas + RGB-D."""
    n = len(demo_frames)
    if n == 0:
        return []

    times = np.array([float(f.ref.time_s) for f in demo_frames], dtype=float)
    tcps = np.array([np.asarray(f.tcp[:3], dtype=float) for f in demo_frames], dtype=float)
    fingers = np.array(
        [float(np.mean(f.fingers_m)) if len(f.fingers_m) else 0.0 for f in demo_frames],
        dtype=float,
    )
    z_rel = tcps[:, 2] - support_z
    f_open = float(np.percentile(fingers, 95)) if n else 0.04
    if f_open < 0.01:
        f_open = 0.04

    intervals = _segment_low_z_intervals(z_rel, tcps, times, fingers, f_open)
    if not intervals:
        return []

    # Scale probe padding from observed inter-segment gaps (cadence/pacing invariant).
    gaps = [
        float(times[intervals[i + 1][0]] - times[intervals[i][1]])
        for i in range(len(intervals) - 1)
    ]
    med_gap = float(np.median(gaps)) if gaps else 1.2
    win_pad = float(np.clip(0.40 * med_gap, 0.15, 0.55))

    # Scale-invariant transition threshold: detects diagonal/scaled cubes (e.g. df = 8mm)
    # AND thin objects without hardcoding a narrow holding finger-width band.
    delta_thr = max(0.0035, 0.09 * f_open)
    empty_thr = 0.14 * f_open

    segments: list[InteractionSegment] = []
    t_first = float(times[0])
    t_last = float(times[-1])

    for idx_seg, (s, e) in enumerate(intervals):
        seg_slice = slice(s, e + 1)
        min_i = s + int(np.argmin(z_rel[seg_slice]))
        t_s = float(times[s])
        t_e = float(times[e])
        t_min = float(times[min_i])

        prev_bound = float(times[intervals[idx_seg - 1][1]]) if idx_seg > 0 else t_first
        next_bound = float(times[intervals[idx_seg + 1][0]]) if idx_seg + 1 < len(intervals) else t_last

        # Clamp pre/post finger windows strictly inside the inter-segment gap.
        t_pre_lo = max(prev_bound, t_s - win_pad)
        t_post_hi = min(next_bound, t_e + win_pad)
        f_pre = _window_median(fingers, times, t_pre_lo, t_s, max(0, s - 1))
        f_post = _window_median(fingers, times, t_e, t_post_hi, min(n - 1, e + 1))
        f_min = float(np.min(fingers[seg_slice]))
        df = f_post - f_pre

        xy = tcps[min_i, :2]
        if df <= -delta_thr:
            # Closing transition: PICK unless fingers closed empty onto a stationary object.
            if f_post <= empty_thr:
                # Disambiguate thin-object PICK (object vanishes) vs closing-on-button PRESS (object stays).
                pre_t = _clamped_probe_times(t_s, prev_bound, (0.35,), (0.5,), direction=-1)
                post_t = _clamped_probe_times(t_e, next_bound, (0.35,), (0.5,), direction=1)
                det_before = _probe_volumetric_near(
                    perception, demo_frames, times, pre_t, xy, support_z, 0.06, include_all_volumetric=True
                )
                det_after = _probe_volumetric_near(
                    perception, demo_frames, times, post_t, xy, support_z, 0.06, include_all_volumetric=True
                )
                kind = "PRESS" if (det_before is not None and det_after is not None) else "PICK"
            else:
                kind = "PICK"
        elif df >= delta_thr:
            # Opening transition: PLACE unless empty closed hand simply opened above stationary button.
            if f_pre <= empty_thr:
                pre_t = _clamped_probe_times(t_s, prev_bound, (0.35,), (0.5,), direction=-1)
                post_t = _clamped_probe_times(t_e, next_bound, (0.35,), (0.5,), direction=1)
                det_before = _probe_volumetric_near(
                    perception, demo_frames, times, pre_t, xy, support_z, 0.06, include_all_volumetric=True
                )
                det_after = _probe_volumetric_near(
                    perception, demo_frames, times, post_t, xy, support_z, 0.06, include_all_volumetric=True
                )
                kind = "PRESS" if (det_before is not None and det_after is not None) else "PLACE"
            else:
                kind = "PLACE"
        else:
            # No net grip change: empty-closed press or open-gripper press/touch.
            if f_min <= empty_thr and f_pre <= 0.25 * f_open:
                kind = "PRESS"
            else:
                kind = "OTHER"

        segments.append(
            InteractionSegment(
                kind=kind,
                start_idx=s,
                end_idx=e,
                min_idx=min_i,
                time_s=t_min,
                start_time_s=t_s,
                end_time_s=t_e,
                tcp_xyz=tcps[min_i].copy(),
                z_rel_m=float(z_rel[min_i]),
                f_pre=f_pre,
                f_min=f_min,
                f_post=f_post,
                prev_bound_s=prev_bound,
                next_bound_s=next_bound,
            )
        )
    return segments


def _check_place_on_ring(
    demo_frames: Sequence[Observation],
    times: np.ndarray,
    place_seg: InteractionSegment,
    place_xy: np.ndarray,
    support_z: float,
    ring_diameter_m: float,
    unplace_seg: InteractionSegment | None = None,
) -> tuple[bool, int, int]:
    """Determine physically whether a PLACE event landed on a flat target ring vs empty table."""
    tol = max(0.038, 0.68 * ring_diameter_m)
    probe_times = _clamped_probe_times(
        place_seg.start_time_s,
        place_seg.prev_bound_s,
        (0.12, 0.38, 0.65),
        (0.20, 0.65, 1.25),
        direction=-1,
    )
    probe_times.extend(
        _clamped_probe_times(
            place_seg.end_time_s,
            place_seg.next_bound_s,
            (0.35,),
            (0.55,),
            direction=1,
        )
    )
    if unplace_seg is not None:
        probe_times.extend(
            _clamped_probe_times(
                unplace_seg.end_time_s,
                unplace_seg.next_bound_s,
                (0.25, 0.55),
                (0.35, 0.75),
                direction=1,
            )
        )

    t_min = float(times[0])
    t_max = float(times[-1])
    seen: set[int] = set()
    hits = 0
    probes = 0
    min_dist = float("inf")

    for pt in probe_times:
        if pt < t_min - 0.05 or pt > t_max + 0.05:
            continue
        idx = _nearest_index(times, pt)
        if idx in seen:
            continue
        seen.add(idx)
        obs = demo_frames[idx]
        if (
            float(obs.tcp[2] - support_z) < 0.06
            and float(np.linalg.norm(np.asarray(obs.tcp[:2], dtype=float) - place_xy)) < 0.04
        ):
            continue
        rings = detect_flat_rings(obs, support_z=support_z, expected_diameter_m=ring_diameter_m)
        probes += 1
        dists = [float(np.linalg.norm(r.xyz[:2] - place_xy)) for r in rings]
        if dists:
            d0 = min(dists)
            min_dist = min(min_dist, d0)
            if d0 <= tol:
                hits += 1

    on_ring = (hits >= 2) or (hits >= 1 and min_dist <= 0.55 * ring_diameter_m)
    return on_ring, hits, probes


def analyze_demonstration(
    perception: Perception,
    demo_frames: Sequence[Observation],
    exec_obs: Observation,
    intent: TaskIntent,
) -> DemoAnalysis:
    """Extract button press(es), cube placements, and select the target placement event."""
    support_z = estimate_support_z(perception, exec_obs)
    exec_all_vol = detect_tabletop_volumetric(perception, exec_obs, support_z)
    vol_xys = [(np.asarray(v.xyz[:2], dtype=float), 0.5 * float(v.size[0] + v.size[1])) for v in exec_all_vol]
    exec_rings = detect_flat_rings(exec_obs, support_z=support_z, volumetric_xys=vol_xys)
    ring_diam = float(np.median([r.diameter_m for r in exec_rings])) if exec_rings else 0.073

    if not demo_frames:
        return DemoAnalysis(
            support_z=support_z,
            ring_diameter_m=ring_diam,
            button_presses=[],
            chosen_button=None,
            button_xys=[],
            place_events=[],
            matching_ring_places=[],
            target_event=None,
            diagnostics={"error": "empty_demo_frames"},
        )

    times = np.array([float(f.ref.time_s) for f in demo_frames], dtype=float)
    segments = _classify_segments(perception, demo_frames, support_z)

    # 1. Identify physical button presses (confirming against ALL volumetric objects, no dead zone).
    button_presses: list[ButtonPressEvent] = []
    btn_tol = max(0.06, 1.0 * ring_diam)
    for seg in segments:
        if seg.kind not in ("PRESS", "OTHER"):
            continue
        xy = seg.tcp_xyz[:2].copy()
        pre_t = _clamped_probe_times(seg.start_time_s, seg.prev_bound_s, (0.35,), (0.55,), direction=-1)
        post_t = _clamped_probe_times(seg.end_time_s, seg.next_bound_s, (0.35,), (0.55,), direction=1)
        det_pre = _probe_volumetric_near(
            perception, demo_frames, times, pre_t, xy, support_z, btn_tol, include_all_volumetric=True
        )
        det_post = _probe_volumetric_near(
            perception, demo_frames, times, post_t, xy, support_z, btn_tol, include_all_volumetric=True
        )
        exec_btn_match = any(
            float(np.linalg.norm(np.asarray(v.xyz[:2], dtype=float) - xy)) <= btn_tol
            for v in exec_all_vol
        )
        # Confirmed stationary object at press site before & after (or present in static exec_obs).
        stationary_confirmed = (det_pre is not None and det_post is not None) or (
            exec_btn_match and (det_pre is not None or det_post is not None)
        )
        if seg.kind == "PRESS" or stationary_confirmed:
            button_presses.append(
                ButtonPressEvent(
                    segment=seg,
                    time_s=seg.time_s,
                    xy=xy,
                    button_confirmed=stationary_confirmed,
                )
            )

    confirmed_presses = [b for b in button_presses if b.button_confirmed]
    if confirmed_presses:
        button_presses = confirmed_presses

    chosen_button: ButtonPressEvent | None = None
    if button_presses:
        b_idx = intent.button_ordinal
        if b_idx < 0:
            b_idx = max(0, len(button_presses) + b_idx)
        else:
            b_idx = min(len(button_presses) - 1, b_idx)
        chosen_button = button_presses[b_idx]

    button_xys = [b.xy.copy() for b in button_presses]

    # Now filter exec_cubes cleanly by excluding physically observed button location(s).
    exec_cubes = filter_graspable_objects(exec_all_vol, excluded_button_xys=button_xys)
    cube_height = (
        float(np.median([float(c.size[2]) for c in exec_cubes]))
        if exec_cubes
        else 0.036
    )

    # Record initial empty-tabletop resting positions of cubes in demo[0] (for physical origin check).
    demo0_vol = filter_graspable_objects(
        detect_tabletop_volumetric(perception, demo_frames[0], support_z),
        excluded_button_xys=button_xys,
    )
    demo0_rings = detect_flat_rings(demo_frames[0], support_z=support_z, expected_diameter_m=ring_diam)
    off_ring_origin_xys: list[np.ndarray] = []
    for c in demo0_vol:
        cxy = np.asarray(c.xyz[:2], dtype=float)
        if not any(float(np.linalg.norm(cxy - r.xyz[:2])) <= 0.65 * ring_diam for r in demo0_rings):
            off_ring_origin_xys.append(cxy)

    # 2. Pair each PLACE with its preceding PICK and next PICK-off-same-spot.
    place_events: list[PlaceEvent] = []
    cube_probe_tol = max(0.055, 1.5 * cube_height)
    active_pick: InteractionSegment | None = None
    pick_place_pairs: list[tuple[InteractionSegment | None, InteractionSegment]] = []
    for seg in segments:
        if seg.kind == "PICK":
            active_pick = seg
        elif seg.kind == "PLACE":
            pick_place_pairs.append((active_pick, seg))
            active_pick = None

    pick_segs = [s for s in segments if s.kind == "PICK"]
    for pick_seg, place_seg in pick_place_pairs:
        place_xy = place_seg.tcp_xyz[:2].copy()

        det_pre = None
        if pick_seg is not None:
            pre_t = _clamped_probe_times(
                pick_seg.start_time_s,
                pick_seg.prev_bound_s,
                (0.25, 0.55),
                (0.35, 0.80),
                direction=-1,
            )
            det_pre = _probe_volumetric_near(
                perception,
                demo_frames,
                times,
                pre_t,
                pick_seg.tcp_xyz[:2],
                support_z,
                cube_probe_tol,
                excluded_button_xys=button_xys,
            )

        post_t = _clamped_probe_times(
            place_seg.end_time_s,
            place_seg.next_bound_s,
            (0.25, 0.55),
            (0.35, 0.85),
            direction=1,
        )
        det_post = _probe_volumetric_near(
            perception,
            demo_frames,
            times,
            post_t,
            place_xy,
            support_z,
            cube_probe_tol,
            excluded_button_xys=button_xys,
        )

        chosen_det = det_post or det_pre
        if det_pre is not None and det_post is not None and pick_seg is not None:
            d_pre_err = float(np.linalg.norm(np.asarray(det_pre.xyz[:2]) - pick_seg.tcp_xyz[:2]))
            d_post_err = float(np.linalg.norm(np.asarray(det_post.xyz[:2]) - place_xy))
            chosen_det = det_post if d_post_err <= d_pre_err + 0.01 else det_pre

        cube_color = detection_color_name(chosen_det) if chosen_det is not None else "unknown"
        cube_rgb = np.asarray(chosen_det.rgb, dtype=float) if chosen_det is not None else None

        unplace_seg: InteractionSegment | None = None
        for ps in pick_segs:
            if ps.time_s > place_seg.time_s + 0.15:
                if float(np.linalg.norm(ps.tcp_xyz[:2] - place_xy)) <= max(0.055, 0.80 * ring_diam):
                    unplace_seg = ps
                    break

        on_ring, hits, probes = _check_place_on_ring(
            demo_frames,
            times,
            place_seg,
            place_xy,
            support_z,
            ring_diam,
            unplace_seg=unplace_seg,
        )

        place_events.append(
            PlaceEvent(
                pick_segment=pick_seg,
                place_segment=place_seg,
                time_s=place_seg.time_s,
                pre_descent_time_s=place_seg.start_time_s,
                xy=place_xy,
                cube_color=cube_color,
                cube_rgb=cube_rgb,
                on_ring=on_ring,
                ring_hits=hits,
                ring_probes=probes,
                unplace_time_s=unplace_seg.end_time_s if unplace_seg is not None else None,
                unplace_xy=unplace_seg.tcp_xyz[:2].copy() if unplace_seg is not None else None,
            )
        )

    # 3. Filter placements by demo_color cube, ring support, and button temporal anchor.
    ref_cube = match_cube_by_color(exec_cubes, intent.demo_color) if intent.demo_color else None
    ref_rgb = np.asarray(ref_cube.rgb, dtype=float) if ref_cube is not None else None

    def _matches_demo_cube(ev: PlaceEvent) -> bool:
        if not intent.demo_color:
            return True
        if ev.cube_rgb is not None:
            return rgb_matches_color(
                ev.cube_rgb,
                ev.cube_color,
                intent.demo_color,
                all_scene_cubes=exec_cubes,
                reference_rgb=ref_rgb,
            )
        return ev.cube_color == intent.demo_color

    def _in_temporal_window(ev: PlaceEvent) -> bool:
        if chosen_button is None:
            return True
        if intent.relation == "before":
            return ev.time_s < chosen_button.time_s
        return ev.time_s > chosen_button.time_s

    def _is_off_ring_origin(ev: PlaceEvent) -> bool:
        return any(
            float(np.linalg.norm(ev.xy - oxy)) <= max(0.042, 0.60 * ring_diam)
            for oxy in off_ring_origin_xys
        )

    color_places = [ev for ev in place_events if _matches_demo_cube(ev)]
    ring_color_places = [ev for ev in color_places if ev.on_ring]
    windowed = [ev for ev in ring_color_places if _in_temporal_window(ev)]

    fallback_reason: str | None = None

    # Physical fallback when ring probes missed due to heavy occlusion: exclude only physically
    # verified off-ring origin returns (never blindly slice [:-1]!).
    if not windowed:
        cand_pool = [ev for ev in color_places if _in_temporal_window(ev)]
        non_origin = [ev for ev in cand_pool if not _is_off_ring_origin(ev)]
        if non_origin:
            windowed = non_origin
            fallback_reason = "color_non_origin_in_window"
        elif cand_pool:
            windowed = cand_pool
            fallback_reason = "color_all_in_window"

    # MAP fallback across temporal/color relaxation so legal demonstrations do not abstain at 0-EV.
    if not windowed and ring_color_places:
        windowed = list(ring_color_places)
        fallback_reason = "map_ring_color_any_time"
    if not windowed and place_events:
        # Rank all ring placements in temporal window (or overall) by color compatibility.
        ring_in_win = [ev for ev in place_events if ev.on_ring and _in_temporal_window(ev)]
        pool = ring_in_win or [ev for ev in place_events if ev.on_ring] or list(place_events)
        if intent.demo_color:
            def _ev_color_score(ev: PlaceEvent) -> float:
                if ev.cube_rgb is None:
                    return 1.0 if ev.cube_color == intent.demo_color else -1.0
                return rgb_color_score(
                    ev.cube_rgb,
                    ev.cube_color,
                    intent.demo_color,
                    reference_rgb=ref_rgb,
                )
            best_score = max(_ev_color_score(ev) for ev in pool)
            windowed = [ev for ev in pool if _ev_color_score(ev) >= best_score - 0.5]
        else:
            windowed = pool
        fallback_reason = "map_relaxed_place"

    target_event: PlaceEvent | None = None
    if windowed:
        ord_idx = intent.ordinal
        if ord_idx < 0:
            sel = max(0, len(windowed) + ord_idx)
        else:
            sel = min(len(windowed) - 1, ord_idx)
        target_event = windowed[sel]

    diag = {
        "n_segments": len(segments),
        "segment_kinds": [s.kind for s in segments],
        "n_buttons": len(button_presses),
        "chosen_button_t": chosen_button.time_s if chosen_button else None,
        "n_places": len(place_events),
        "places_summary": [
            {
                "t": round(ev.time_s, 2),
                "xy": np.round(ev.xy, 3).tolist(),
                "color": ev.cube_color,
                "on_ring": ev.on_ring,
                "hits": f"{ev.ring_hits}/{ev.ring_probes}",
            }
            for ev in place_events
        ],
        "n_matching_ring_places": len(windowed),
        "fallback_reason": fallback_reason,
        "target_t": target_event.time_s if target_event else None,
        "target_xy": np.round(target_event.xy, 4).tolist() if target_event else None,
    }

    return DemoAnalysis(
        support_z=support_z,
        ring_diameter_m=ring_diam,
        button_presses=button_presses,
        chosen_button=chosen_button,
        button_xys=button_xys,
        place_events=place_events,
        matching_ring_places=windowed,
        target_event=target_event,
        diagnostics=diag,
    )
