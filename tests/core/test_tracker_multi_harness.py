"""Synthetic end-to-end verification for multi-species tracking harness & parametric physical tracker integration."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import numpy as np
import pytest

from poliact.contracts import Camera, FrameRef, Observation
from poliact.tracker import (
    EntitySeed,
    EntityState,
    FrameStamp,
    MultiSessionQueryResult,
    SessionManager,
    TrackerSpec,
    TrackingSkillPack,
    attach_to_context,
    build_shared_session_manager,
    load_spec,
    load_spec_bundle,
    register_poliact_backend,
    stationary_speed_of,
    validate_spec,
)


def _make_camera(h: int = 96, w: int = 128, z_cam: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    k = np.array([[140.0, 0.0, w / 2.0], [0.0, 140.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=float)
    c2w = np.eye(4, dtype=float)
    c2w[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    c2w[:3, 3] = np.array([0.0, 0.0, z_cam])
    return k, c2w


def _project_box(cx: float, cy: float, cz: float, rx: float, ry: float, h: int = 96, w: int = 128, z_cam: float = 0.75) -> tuple[int, int, int, int]:
    dz = z_cam - cz
    u0 = int(round(w / 2.0 + 140.0 * (cx - rx) / dz))
    u1 = int(round(w / 2.0 + 140.0 * (cx + rx) / dz))
    v0 = int(round(h / 2.0 - 140.0 * (cy + ry) / dz))
    v1 = int(round(h / 2.0 - 140.0 * (cy - ry) / dz))
    return (max(0, min(w - 1, u0)), max(0, min(h - 1, v0)), max(0, min(w, u1)), max(0, min(h, v1)))


def _render_heterogeneous_frame(
    idx: int,
    *,
    rings: list[tuple[float, float, tuple[int, int, int]]],
    cubes: list[tuple[float, float, float, tuple[int, int, int]]],
    phase: str = "demonstration",
    time_s: float | None = None,
    tcp_xyz: tuple[float, float, float] = (0.45, 0.45, 0.40),
    dt: float = 0.1,
) -> Observation:
    h, w, z_cam = 96, 128, 0.75
    k, c2w = _make_camera(h, w, z_cam)
    rgb = np.full((h, w, 3), 205, dtype=np.uint8)
    depth = np.full((h, w), z_cam, dtype=float)

    # 1. Coplanar tabletop rings (0.5 mm ink thickness -> strictly planar species!)
    for rx, ry, col in rings:
        x0, y0, x1, y1 = _project_box(rx, ry, 0.0005, 0.032, 0.032, h, w, z_cam)
        rgb[y0:y1, x0:x1] = col
        depth[y0:y1, x0:x1] = z_cam - 0.0005

    # 2. Volumetric 3D cargo blocks (4.2 cm height -> occludes ring when placed on top!)
    for cx, cy, cz, col in cubes:
        x0, y0, x1, y1 = _project_box(cx, cy, cz, 0.021, 0.021, h, w, z_cam)
        rgb[y0:y1, x0:x1] = col
        depth[y0:y1, x0:x1] = np.minimum(depth[y0:y1, x0:x1], z_cam - cz)

    t = idx * dt if time_s is None else float(time_s)
    ref = FrameRef("multi_ep", 0, phase, idx, t, idx, idx)
    tcp = np.array([tcp_xyz[0], tcp_xyz[1], tcp_xyz[2], 0.0, 0.0, 0.0], dtype=float)
    return Observation(ref, {"front": Camera(rgb, depth, k, c2w)}, tcp, np.zeros(7), np.array([0.04, 0.04]), dt)


class _DummyContext:
    def __init__(self) -> None:
        self.held: dict[str, Any] | None = None
        self._callbacks: list[Any] = []

    def register_observer(self, cb: Any) -> Any:
        self._callbacks.append(cb)
        return lambda: self._callbacks.remove(cb) if cb in self._callbacks else None

    def ingest(self, obs: Observation) -> Observation:
        for cb in list(self._callbacks):
            cb(obs)
        return obs


def test_preset_eight_domain_merge_and_multi_species_bundle_loader(tmp_path: Path) -> None:
    merged = validate_spec(
        {
            "preset": "closed_population_mht",
            "world": {"phase_continuity": True, "manipulated_targets": True},
            "dynamics": {"reference_speed_m_s": 0.60, "stationary_speed_ratio": 0.10},
        }
    )
    assert merged.population_mode == "closed"
    assert merged.appearance_weight == 0.0
    assert merged.phase_continuity is True
    assert merged.manipulated_targets is True
    assert math.isclose(stationary_speed_of(merged), 0.06, rel_tol=1e-6)

    bundle_dict = {
        "trackers": {
            "rings": {
                "preset": "flat_surface_marker",
                "world": {"phase_continuity": True, "manipulated_targets": False},
                "observation": {"appearance_weight": 0.0},
            },
            "cubes": {
                "preset": "tabletop_3d",
                "world": {"phase_continuity": True, "manipulated_targets": True},
                "dynamics": {"reference_speed_m_s": 0.50, "stationary_speed_ratio": 0.20},
            },
        }
    }
    spec_file = tmp_path / "tracker_spec.json"
    spec_file.write_text(json.dumps(bundle_dict), encoding="utf-8")

    bundle = load_spec_bundle(spec_file)
    assert set(bundle.keys()) == {"rings", "cubes"}
    assert bundle["rings"].geometry_mode == "planar"
    assert bundle["cubes"].geometry_mode == "volumetric"
    assert load_spec(spec_file, name="rings") == bundle["rings"]
    assert load_spec(spec_file, name="cubes") == bundle["cubes"]
    with pytest.raises(ValueError):
        load_spec(spec_file)
    with pytest.raises(KeyError):
        load_spec(spec_file, name="nonexistent")


def test_heterogeneous_two_species_tracking_and_shared_scene_cache(tmp_path: Path) -> None:
    register_poliact_backend("poliact", overwrite=True)
    ctx = _DummyContext()
    mgr = build_shared_session_manager()
    attach_to_context(ctx, mgr)
    pack = TrackingSkillPack(mgr, default_backend="poliact")

    bundle_path = tmp_path / "tracker_spec.json"
    bundle_path.write_text(
        json.dumps(
            {
                "trackers": {
                    "rings": {
                        "preset": "flat_surface_marker",
                        "world": {"population_mode": "closed", "phase_continuity": True, "manipulated_targets": False},
                        "observation": {"appearance_weight": 0.0},
                        "dynamics": {"reference_speed_m_s": 0.20, "stationary_speed_ratio": 0.15},
                    },
                    "cubes": {
                        "preset": "tabletop_3d",
                        "world": {"population_mode": "closed", "phase_continuity": True, "manipulated_targets": True},
                        "dynamics": {"reference_speed_m_s": 0.40, "stationary_speed_ratio": 0.25},
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    ring_col = (55, 55, 65)
    red_col = (215, 35, 35)
    blue_col = (35, 55, 220)

    ring_a, ring_b = (-0.11, 0.06, ring_col), (0.11, 0.06, ring_col)
    # Frame 0 (demo): rings visible at y=+0.06, cubes visible at y=-0.07
    f0 = _render_heterogeneous_frame(0, rings=[ring_a, ring_b], cubes=[(-0.11, -0.07, 0.042, red_col), (0.11, -0.07, 0.042, blue_col)], phase="demonstration", time_s=0.0)
    # Frame 1 (demo): red cube sits directly ON TOP of ring_a (occluding ring_a!), blue cube stationary
    f1 = _render_heterogeneous_frame(1, rings=[ring_a, ring_b], cubes=[(-0.11, 0.06, 0.042, red_col), (0.11, -0.07, 0.042, blue_col)], phase="demonstration", time_s=0.1)
    # Frame 2 (demo): red cube returns to y=-0.07, uncovering ring_a
    f2 = _render_heterogeneous_frame(2, rings=[ring_a, ring_b], cubes=[(-0.11, -0.07, 0.042, red_col), (0.11, -0.07, 0.042, blue_col)], phase="demonstration", time_s=0.2)
    # Frame 0 (execution): continuous across phase transition!
    f3 = _render_heterogeneous_frame(0, rings=[ring_a, ring_b], cubes=[(-0.11, -0.07, 0.042, red_col), (0.11, -0.07, 0.042, blue_col)], phase="execution", time_s=0.0)

    ctx.ingest(f0)
    ring_seeds = [
        EntitySeed("ring_left", "target_ring", camera="front", bbox=_project_box(-0.11, 0.06, 0.0005, 0.035, 0.035), frame_index=0, phase="demonstration"),
        EntitySeed("ring_right", "distractor_ring", camera="front", bbox=_project_box(0.11, 0.06, 0.0005, 0.035, 0.035), frame_index=0, phase="demonstration"),
    ]
    cube_seeds = [
        EntitySeed("cube_red", "red_cube", camera="front", bbox=_project_box(-0.11, -0.07, 0.042, 0.024, 0.024), frame_index=0, phase="demonstration"),
        EntitySeed("cube_blue", "blue_cube", camera="front", bbox=_project_box(0.11, -0.07, 0.042, 0.024, 0.024), frame_index=0, phase="demonstration"),
    ]

    out = pack.start_all(bundle_path, seeds_by_session={"rings": ring_seeds, "cubes": cube_seeds})
    assert out.ok
    assert pack.sessions() == ("rings", "cubes")

    # Verify zero-magic-number species-derived stationary speed thresholds & shared SceneCache
    s_rings = mgr.get("rings")
    s_cubes = mgr.get("cubes")
    assert math.isclose(s_rings.stationary_speed_m_s, 0.20 * 0.15, rel_tol=1e-6)
    assert math.isclose(s_cubes.stationary_speed_m_s, 0.40 * 0.25, rel_tol=1e-6)
    assert s_rings.backend.tracker.cache is s_cubes.backend.tracker.cache
    assert getattr(mgr.observations[0], "_frozen", False) is True

    for frame in (f1, f2, f3):
        ctx.ingest(frame)

    all_q = pack.query_all().data["result"]
    assert isinstance(all_q, MultiSessionQueryResult)
    assert set(all_q.sessions.keys()) == {"rings", "cubes"}

    ring_target = all_q.get("rings:ring_left")
    cube_target = all_q.get("cubes:cube_red")
    assert ring_target is not None and ring_target.actionable
    assert cube_target is not None and cube_target.actionable
    assert ring_target.object_handle == {"session": "rings", "track_id": "ring_left", "qualified_id": "rings:ring_left"}
    assert cube_target.object_handle == {"session": "cubes", "track_id": "cube_red", "qualified_id": "cubes:cube_red"}
    assert np.linalg.norm(np.asarray(ring_target.xyz)[:2] - np.array([-0.11, 0.06])) < 0.02
    assert np.linalg.norm(np.asarray(cube_target.xyz)[:2] - np.array([-0.11, -0.07])) < 0.02

    # Combined multi-session debug overlay renders cleanly
    img = pack.render(camera="front")
    assert img.size == (128, 96)


def test_cross_session_held_id_collision_disambiguated_by_manipulability_and_3d_proximity() -> None:
    """Verify bare ctx.held={'id': 't1'} routes ONLY to the grasped species session, never corrupting sibling sessions."""

    class _MockSpeciesBackend:
        def __init__(self, anchor_xyz: tuple[float, float, float], manipulated: bool) -> None:
            self.anchor = anchor_xyz
            self.spec = TrackerSpec(manipulated_targets=manipulated)
            self.received_held: list[Any] = []
            self._stamp: FrameStamp | None = None

        def reset(self) -> None:
            self.received_held.clear()

        def accepts_manipulation(self) -> bool:
            return bool(self.spec.manipulated_targets)

        def track_anchor_xyz(self, track_id: str) -> tuple[float, float, float] | None:
            return self.anchor if track_id == "t1" else None

        def seed(self, seeds: Any, observation: Any = None) -> None:
            return None

        def feed(self, observation: Any, *, held_id: str | None = None, held: dict[str, Any] | None = None) -> list[EntityState]:
            self._stamp = FrameStamp(
                observation.ref.episode,
                observation.ref.trial,
                observation.ref.phase,
                observation.ref.index,
                observation.ref.time_s,
            )
            self.received_held.append((held_id, held))
            return []

        def solve(self, seeds: Any = None) -> list[EntityState]:
            return [
                EntityState(
                    track_id="t1",
                    label="t1",
                    visibility="observed",
                    actionable=True,
                    xyz=self.anchor,
                    size=(0.04, 0.04, 0.04),
                    frame_stamp=self._stamp,
                )
            ]

    ctx = _DummyContext()
    mgr = SessionManager()
    attach_to_context(ctx, mgr)
    pack = TrackingSkillPack(mgr)

    b_rings = _MockSpeciesBackend((0.00, 0.00, 0.001), manipulated=False)
    b_containers = _MockSpeciesBackend((-0.18, 0.10, 0.040), manipulated=True)
    b_cubes = _MockSpeciesBackend((0.12, -0.08, 0.020), manipulated=True)

    pack.start("rings", backend=lambda _s: b_rings)
    pack.start("containers", backend=lambda _s: b_containers)
    pack.start("cubes", backend=lambda _s: b_cubes)

    # Initial ungrasped frame
    ctx.ingest(_render_heterogeneous_frame(0, rings=[], cubes=[], phase="execution", time_s=0.0))
    q_all = pack.query_all().data["result"]
    # Unqualified 't1' exists in all 3 sessions -> MultiSessionQueryResult.get('t1') rejects ambiguity, qualified succeeds!
    with pytest.raises(ValueError):
        q_all.get("t1")
    assert q_all.get("cubes:t1").xyz == (0.12, -0.08, 0.020)

    # Robot grasps cubes:t1 -> legacy control writes bare ctx.held = {'id': 't1', 'offset': [0, 0, -0.02]}
    ctx.held = {"id": "t1", "state": "uncertain", "offset": [0.0, 0.0, -0.02]}
    ctx.ingest(_render_heterogeneous_frame(1, rings=[], cubes=[], phase="execution", time_s=0.1, tcp_xyz=(0.121, -0.079, 0.041)))
    # While lifting high in the air (far from original anchor), latch MUST stay locked onto 'cubes'!
    ctx.ingest(_render_heterogeneous_frame(2, rings=[], cubes=[], phase="execution", time_s=0.2, tcp_xyz=(0.0, 0.0, 0.25)))

    assert b_rings.received_held[-2:] == [(None, None), (None, None)]
    assert b_containers.received_held[-2:] == [(None, None), (None, None)]
    assert b_cubes.received_held[-2][0] == "t1"
    assert b_cubes.received_held[-2][1]["session"] == "cubes"
    assert b_cubes.received_held[-2][1]["offset"] == [0.0, 0.0, -0.02]
    assert b_cubes.received_held[-1][0] == "t1"

    # Release clears latch; subsequent explicit 'containers:t1' routes strictly to 'containers'
    ctx.held = None
    ctx.ingest(_render_heterogeneous_frame(3, rings=[], cubes=[], phase="execution", time_s=0.3))
    ctx.held = {"id": "containers:t1"}
    ctx.ingest(_render_heterogeneous_frame(4, rings=[], cubes=[], phase="execution", time_s=0.4))
    assert b_containers.received_held[-1][0] == "t1"
    assert b_cubes.received_held[-1] == (None, None)
    assert b_rings.received_held[-1] == (None, None)
