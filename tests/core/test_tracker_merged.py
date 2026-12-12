"""Integration and negative-case tests for the merged poliact.tracker.{core,harness} package."""
from __future__ import annotations

import numpy as np
import pytest

from poliact.contracts import Camera, FrameRef, NeedObservation, Observation
from poliact.control.primitives import _extract_target_geometry
from poliact.runtime import EpisodeContext
from poliact.tracker import (
    EntityState,
    PRESETS,
    TrackerSpec,
    build_tracker,
    validate_spec,
)
from poliact.tracker.harness import register_poliact_backend


def _synthetic_camera(
    objects: list[tuple[tuple[float, float, float], float, tuple[int, int, int]]],
    *,
    width: int = 128,
    height: int = 128,
    cam_z: float = 0.80,
) -> Camera:
    """Render an orthographic-like pinhole top-down synthetic RGB-D tabletop view."""
    fx = fy = 180.0
    cx, cy = width / 2.0, height / 2.0
    intr = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)
    # Camera at (0, 0, cam_z) looking straight down (-Z world = +Z camera)
    c2w = np.eye(4, dtype=float)
    c2w[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    c2w[:3, 3] = [0.0, 0.0, cam_z]

    rgb = np.full((height, width, 3), (210, 210, 210), dtype=np.uint8)
    depth = np.full((height, width), cam_z, dtype=float)  # tabletop at z = 0

    yy, xx = np.mgrid[0:height, 0:width]
    wx = (xx - cx) * cam_z / fx
    wy = -(yy - cy) * cam_z / fy

    for (ox, oy, oz), half_w, color in objects:
        top_z = oz + half_w
        obj_d = cam_z - top_z
        # Project using object's depth
        owx = (xx - cx) * obj_d / fx
        owy = -(yy - cy) * obj_d / fy
        mask = (np.abs(owx - ox) <= half_w) & (np.abs(owy - oy) <= half_w) & (obj_d < depth)
        depth[mask] = obj_d
        rgb[mask] = color
    return Camera(rgb=rgb, depth_m=depth, intrinsics=intr, camera_to_world=c2w)


def _make_obs(
    index: int,
    phase: str,
    objects: list[tuple[tuple[float, float, float], float, tuple[int, int, int]]],
    *,
    dt: float = 0.05,
) -> Observation:
    cam = _synthetic_camera(objects)
    ref = FrameRef("ep0", 0, phase, index, index * dt, index if phase == "execution" else 0, index)
    return Observation(
        ref=ref,
        cameras={"front": cam},
        tcp=np.array([0.0, 0.0, 0.40, np.pi, 0.0, 0.0]),
        joints=np.zeros(7),
        fingers_m=np.array([0.04, 0.04]),
        goal="pick the target cube",
        max_steps=200,
        control_dt=dt,
    )


def test_tracker_presets_and_spec_validation() -> None:
    assert "closed_population_mht" in PRESETS
    assert "tabletop_3d" in PRESETS
    spec = validate_spec({"geometry_mode": "volumetric", "population_mode": "closed", "phase_continuity": True})
    assert isinstance(spec, TrackerSpec)
    assert spec.phase_continuity is True
    with pytest.raises(ValueError):
        validate_spec({"unknown_legacy_param": 1.0})


def test_merged_tracker_start_tag_query_history_render_stop() -> None:
    """Exercise poliact.tracker.{core,harness} end-to-end across demo->execution + historical render."""
    register_poliact_backend("poliact", overwrite=True)

    frames = [
        _make_obs(0, "demonstration", [((-0.08, 0.0, 0.025), 0.025, (220, 30, 30)), ((0.08, 0.0, 0.025), 0.025, (30, 80, 220))]),
        _make_obs(1, "demonstration", [((-0.06, 0.0, 0.025), 0.025, (220, 30, 30)), ((0.08, 0.0, 0.025), 0.025, (30, 80, 220))]),
        _make_obs(2, "demonstration", [((-0.04, 0.0, 0.025), 0.025, (220, 30, 30)), ((0.08, 0.0, 0.025), 0.025, (30, 80, 220))]),
        _make_obs(3, "execution", [((-0.04, 0.0, 0.025), 0.025, (220, 30, 30)), ((0.08, 0.0, 0.025), 0.025, (30, 80, 220))]),
        _make_obs(4, "execution", [((-0.04, 0.0, 0.025), 0.025, (220, 30, 30)), ((0.08, 0.0, 0.025), 0.025, (30, 80, 220))]),
    ]

    ctx = EpisodeContext.from_replay(frames)
    pack = ctx.trackers

    res_start = pack.start(
        "cubes",
        spec={"preset": "tabletop_3d", "phase_continuity": True},
        phase_continuity=True,
        seeds=[{"seed_id": "s_red", "label": "red_cube", "world_xyz": [-0.08, 0.0, 0.025], "frame_index": 0, "phase": "demonstration"}],
    )
    assert res_start.ok

    q = pack.query("cubes", labels=["red_cube"], observed_only=True)
    assert q.ok
    entities = q.data["result"].entities
    assert len(entities) == 1
    ent = entities[0]
    assert ent.visibility == "observed"
    assert ent.actionable is True
    assert ent.xyz is not None
    assert abs(ent.xyz[0] - (-0.04)) < 0.025
    assert "front" in ent.views

    # Tag the resolved track
    t_res = pack.tag("cubes", track_id=ent.track_id, tags=["target"])
    assert t_res.ok

    # History preserves views (regression check for _entry() views fix)
    h_res = pack.history("cubes", target=ent.track_id)
    assert h_res.ok
    hist = h_res.data["history"]
    assert len(hist.samples) >= 3
    assert any(s.views for s in hist.samples if s.visibility == "observed")

    # Historical frame rendering must succeed and return a valid RGB PIL Image
    img = pack.render("cubes", camera="front", frame_index=0, phase="demonstration")
    assert img.size == (128, 128)

    # Geometry extraction accepts actionable EntityState
    geom = _extract_target_geometry(ent)
    assert geom["xyz"].shape == (3,)

    # Stop cleanly
    assert pack.stop("cubes").ok


def test_phase_continuity_timestamp_reset_across_demo_to_execution() -> None:
    """Regression: execution frames restart time_s at 0.0 after demo ends at T > 0."""
    register_poliact_backend("poliact", overwrite=True)

    def _obs_t(idx: int, phase: str, time_s: float, x: float) -> Observation:
        cam = _synthetic_camera([((x, 0.0, 0.025), 0.025, (220, 30, 30))])
        ref = FrameRef("ep_phase", 0, phase, idx, time_s, int(round(time_s / 0.05)) if phase == "execution" else 0, idx)
        return Observation(ref, {"front": cam}, np.array([0.0, 0.0, 0.4, np.pi, 0.0, 0.0]), np.zeros(7), np.array([0.04, 0.04]), "goal", 200, 0.05)

    demo_and_init = [
        _obs_t(0, "demonstration", 0.00, -0.06),
        _obs_t(1, "demonstration", 0.05, -0.04),
        _obs_t(2, "demonstration", 0.10, -0.02),
        _obs_t(3, "execution", 0.00, -0.02),  # execution restarts at 0.0s!
    ]
    ctx = EpisodeContext.from_replay(demo_and_init)
    pack = ctx.trackers
    assert pack.start("obj", spec={"preset": "tabletop_3d", "phase_continuity": True}, phase_continuity=True).ok
    # Now stream live execution frames at time_s = 0.05, 0.10 (strictly < demo end 0.10? 0.05 < 0.10!)
    ctx.ingest(_obs_t(4, "execution", 0.05, -0.02))
    ctx.ingest(_obs_t(5, "execution", 0.10, -0.02))
    q = pack.query("obj", observed_only=True)
    assert q.ok and len(q.data["result"].entities) >= 1
    assert pack.stop("obj").ok


def test_non_actionable_entity_state_rejected_for_contact() -> None:
    """Negative test: occluded/predicted/ambiguous entities must never be accepted for physical contact."""
    for bad_vis in ("predicted", "occluded", "ambiguous", "retired"):
        ent = EntityState(
            track_id="t1",
            label="target",
            visibility=bad_vis,
            actionable=False,
            xyz=(0.0, 0.0, 0.02),
        )
        with pytest.raises(NeedObservation):
            _extract_target_geometry(ent)

    stale = EntityState(track_id="t2", label="target", visibility="observed", actionable=False, xyz=(0.0, 0.0, 0.02))
    with pytest.raises(NeedObservation):
        _extract_target_geometry(stale)
