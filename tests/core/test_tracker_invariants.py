"""Parametric tracker contracts, preset/JSON spec loading & synthetic occlusion invariants."""
import json
from pathlib import Path
import numpy as np
import pytest

from poliact.contracts import Camera, FrameRef, Observation, Visibility
from poliact.tracker.core import (
    PRESETS,
    TargetSeed,
    TrackerSpec,
    build_tracker,
    load_spec,
    spec_json_schema,
    validate_spec,
)
from poliact.tracker.core.visibility import assess_visibility, is_empty_clear


def _make_camera(h=64, w=64, z_cam=0.8):
    k = np.array([[60.0, 0.0, w / 2.0], [0.0, 60.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=float)
    c2w = np.eye(4, dtype=float)
    c2w[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    c2w[:3, 3] = np.array([0.0, 0.0, z_cam])
    return k, c2w


def _render_frame(
    idx,
    bodies,
    *,
    occluder=False,
    phase="demonstration",
    dt=0.1,
    gain=1.0,
    bias=0.0,
    depth_noise=0.0,
    rng=None,
    h=64,
    w=64,
    z_cam=0.8,
):
    k, c2w = _make_camera(h, w, z_cam)
    rgb = np.full((h, w, 3), 200.0, dtype=float)
    depth = np.full((h, w), z_cam, dtype=float)
    for cx, cy, cz, r, col in bodies:
        u0 = int(round(w / 2.0 + 60.0 * cx / (z_cam - cz)))
        v0 = int(round(h / 2.0 - 60.0 * cy / (z_cam - cz)))
        rp = max(3, int(round(60.0 * r / (z_cam - cz))))
        y0, y1 = max(0, v0 - rp), min(h, v0 + rp + 1)
        x0, x1 = max(0, u0 - rp), min(w, u0 + rp + 1)
        rgb[y0:y1, x0:x1] = col
        depth[y0:y1, x0:x1] = z_cam - cz
    if occluder:
        rgb[8 : h - 8, 8 : w - 8] = (45.0, 45.0, 45.0)
        depth[8 : h - 8, 8 : w - 8] = 0.35
    rgb = np.clip(np.rint(rgb * gain + bias), 0, 255).astype(np.uint8)
    if depth_noise > 0.0 and rng is not None:
        depth = np.maximum(0.05, depth + rng.normal(0.0, depth_noise, size=depth.shape))
    ref = FrameRef("syn_ep", 0, phase, idx, idx * dt, idx, idx)
    return Observation(
        ref,
        {"front": Camera(rgb, depth, k, c2w)},
        np.array([0.5, 0.5, 0.5, 0.0, 0.0, 0.0]),
        np.zeros(7),
        np.array([0.04, 0.04]),
        control_dt=dt,
    )


def test_spec_schema_presets_and_json_loader(tmp_path: Path):
    schema = spec_json_schema()
    assert len(schema["properties"]) == 44
    for name, preset in PRESETS.items():
        assert validate_spec(name) == preset
    spec_file = tmp_path / "custom_spec.json"
    spec_file.write_text(
        json.dumps({"population_mode": "closed", "appearance_weight": 0.0, "phase_continuity": True}),
        encoding="utf-8",
    )
    loaded = load_spec(spec_file)
    assert loaded.population_mode == "closed"
    assert loaded.appearance_weight == 0.0
    assert loaded.phase_continuity is True
    with pytest.raises(ValueError):
        validate_spec({"unknown_magic_knob": 1.0})


def test_visibility_detects_surface_and_empty_space():
    obs = _render_frame(0, [(-0.1, 0.0, 0.06, 0.04, (220, 40, 40))])
    vis_obj = assess_visibility(obs, np.array([-0.1, 0.0, 0.06]), np.array([0.04, 0.04, 0.04]))
    vis_empty = assess_visibility(obs, np.array([0.15, 0.1, 0.06]), np.array([0.04, 0.04, 0.04]))
    assert bool(vis_obj["surface_present"]) is True
    assert bool(is_empty_clear(vis_empty)) is True


def test_closed_population_long_occlusion_and_shadow_invariance():
    spec = TrackerSpec(
        population_mode="closed",
        appearance_outlier_prior=0.10,
    )
    trk = build_tracker(spec)
    b_red = (-0.12, 0.0, 0.06, 0.04, (210, 35, 35))
    b_blu = (0.12, 0.0, 0.06, 0.04, (35, 45, 210))
    frames = [
        _render_frame(0, [b_red, b_blu]),
        _render_frame(1, [b_red, b_blu]),
        *[_render_frame(k, [], occluder=True, dt=1.0) for k in range(2, 12)],
        _render_frame(12, [b_red, b_blu], dt=1.0, gain=0.65, bias=-15.0),
    ]
    seeds = [
        TargetSeed("red", "red", "object", "bbox", "front", (16, 26, 29, 38), frame_index=0, phase="demonstration"),
        TargetSeed("blue", "blue", "object", "bbox", "front", (35, 26, 48, 38), frame_index=0, phase="demonstration"),
    ]
    for i, ob in enumerate(frames):
        trk.feed(ob)
        if i == 0:
            trk.seed(seeds)
    res = trk.solve(seeds=seeds)
    assert res.get("red").visibility == Visibility.OBSERVED
    assert res.get("blue").visibility == Visibility.OBSERVED
    assert np.linalg.norm(res.get("red").measured.xyz[:2] - np.array([-0.12, 0.0])) < 0.02
    assert np.linalg.norm(res.get("blue").measured.xyz[:2] - np.array([0.12, 0.0])) < 0.02


def test_identical_occluded_objects_remain_resolved_when_stationary():
    spec = TrackerSpec(population_mode="closed", appearance_weight=0.0, decision_margin=0.02)
    trk = build_tracker(spec)
    col = (180, 180, 40)
    frames = [
        _render_frame(0, [(-0.10, 0.0, 0.06, 0.04, col), (0.10, 0.0, 0.06, 0.04, col)]),
        _render_frame(1, [], occluder=True),
        _render_frame(2, [(-0.10, 0.0, 0.06, 0.04, col), (0.10, 0.0, 0.06, 0.04, col)]),
    ]
    seeds = [
        TargetSeed("a", "yellow", "object", "bbox", "front", (18, 26, 30, 38), frame_index=0, phase="demonstration"),
        TargetSeed("b", "yellow", "object", "bbox", "front", (34, 26, 46, 38), frame_index=0, phase="demonstration"),
    ]
    for i, ob in enumerate(frames):
        trk.feed(ob)
        if i == 0:
            trk.seed(seeds)
    res = trk.solve(seeds=seeds)
    assert res.get("a").visibility == Visibility.OBSERVED
    assert np.linalg.norm(res.get("a").measured.xyz[:2] - np.array([-0.10, 0.0])) < 0.02
