# PoliAct-CA1 Framework API Reference

`PoliAct-CA1` separates **robot intelligence (`poliact`)** from **sandboxed compliance & evaluation infrastructure (`poliact_harness`)** with a strict acyclic dependency graph (zero circular imports, zero task-name dispatch).

## 1. Policy Entrypoint Contract

Each task delivers a **policy directory** `policies/<Task>/` with entrypoint `policies/<Task>/policy.py`. You are free to organize and split code into any helper modules/files inside `policies/<Task>/` (both `import helper` and `from .helper import ...` are natively supported, and the entire folder is frozen and evaluated as one unit). `policy.py` exposes:

```python
from poliact.runtime import EpisodeContext
from poliact.control import grasp, place, pick_place, lift_return, press_contact, inspect_workspace

ACTION_SPACE = "joint_servo"  # Recommended: 7D Cartesian [x,y,z,rx,ry,rz,grip] solved via host Panda IK
                              # Also supported: "waypoint", "ee_pose", "joint_angle"

def run_episode(sim, reset_packet: dict) -> dict:
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    # ctx.demo_frames -> list[Observation] (conditioning demonstration frames, if any)
    # ctx.current     -> Observation (current live execution frame)
    # ctx.perception  -> Perception (calibrated RGB-D support plane, detection, grounding, top-surface anchors)
    # ctx.trackers    -> TrackingSkillPack (poliact.tracker.{core,harness}, auto-ingesting every frame)
    # ctx.judgment    -> Judgment (physical post-action validators)
    ...
    return {"summary": ctx.summary()}
```

## 2. Platform Skills Reference

### 2.1 RGB-D Perception & Geometry (`poliact.perception`)

- `scene`: `Perception` (`estimate_support`, `detect`, `ground`, `fuse`, `top_surface_anchor`, `support_patch`), `PerceptionConfig`, `projected_roi`, `assess_depth_visibility`.
- `geometry`: `backproject`, `project`, `bbox_mask`, `plane`, `summarize`, `top_down`, `tool_tcp_target`, `interpolate_pose`, `depth_components`, `grasp_yaw`, `top_rectangle_yaw`, `unit`.
- `color`: `hsv`, `color_name`, `color_mask`, `HUE_BIN_EDGES`, `SATURATED_COLORS`, `ACHROMATIC_COLORS`.
- `aperture`: `aperture`, `rim_geometry`, `rectangular_clearance` (open receptacles, rims, and rectangular slots).
- `tool_frame`: `planar_similarity`, `cylinder_frame`, `observe_tool_frame`, `transfer_contact_frame`, `held_surface`, `fit_attachment`, `insertion_frame`, `observe_aperture_relation`, `observed_tool_axis`, `timed_path_targets`.
- `robot_model`: `from_urdf`, `validate_robot_model`, `mask_robot_points`.

### 2.2 Multi-Object & Multi-Species RGB-D Tracker (`poliact.tracker`)

Merges the 8-domain, 44-parameter physical RGB-D tracking kernel (`poliact.tracker.core`) and multi-view, multi-species skill harness (`poliact.tracker.harness`, sharing a single zero-copy `SceneCache` across sessions via `build_shared_session_manager()`):

- **Access**: `pack = ctx.trackers` (auto-attaches via `EpisodeContext.register_observer` and replays all buffered frames).
- **Single- & multi-species skill interface**:
  - `pack.start(name, spec=..., phase_continuity=None, seeds=..., stationary_speed_m_s=...)` — start a named tracking session (`spec` accepts a preset string, a `TrackerSpec`, a flat or 8-domain nested `dict`, a JSON path via `load_spec`, or a named entry in a multi-species bundle).
  - `pack.start_all(specs, seeds_by_session=..., phase_continuity=None)` — start multiple species sessions from a `{"trackers": {...}}` / `{"sessions": {...}}` JSON bundle or mapping, sharing one `SceneCache`.
  - `pack.tag(name, track_id=..., label=..., tags=..., seeds=...)` — bind semantic labels/tags or retrospective seeds.
  - `pack.query(name, labels=..., tags=..., track_ids=..., observed_only=False)` — query `QueryResult` (`entities` with `track_id`, `label`, `visibility`, `actionable`, `xyz`, `size`, `views`, `speed_m_s`, `is_stationary`, `raw_detection`).
  - `pack.query_all(names=..., labels=..., tags=..., track_ids=..., observed_only=False)` — query across all active sessions (`MultiSessionQueryResult`, qualified IDs `"session:track_id"`).
  - `pack.history(name=None, *, target, since_index=..., phase=..., stationary_speed_m_s=...)` — query `KinematicHistory` (`samples`, `displacement_m`, `max_speed_m_s`, `is_stationary`; accepts session `name` or qualified `"session:track_id"`).
  - `pack.stop(name)` / `pack.stop_all()` — release one or all sessions.
  - `pack.render(name=None, names=..., camera="front", frame_index=..., phase=...)` — render single- or multi-session RGB overlay (`PIL.Image`) for offline diagnostics.
  - **Parallel offline spec sweeps (`poliact.tracker`)**: `run_episode_spec_group(frames, specs, ...)` and `sweep_specs_offline(episodes, specs, ...)` share one `SceneCache` per episode and scale across CPU cores (`fork` on Linux, `spawn` elsewhere) with single-thread BLAS/OpenCV caps.
- **Physical `TrackerSpec` presets (`poliact.tracker.PRESETS`) & loaders (`load_spec`, `load_spec_bundle`, `is_spec_bundle`, `domain_view`, `stationary_speed_of`)**:
  - `"default"` / `"tabletop_3d"`: volumetric 3D tabletop objects (`geometry_mode="volumetric"`, `population_mode="open"`).
  - `"appearance_invariant_3d"`: visually identical 3D objects (`appearance_weight=0.0`).
  - `"closed_population_mht"`: fixed-count visually identical swapping objects (`appearance_weight=0.0`, `population_mode="closed"`).
  - `"rigid_template_sot"`: single rigid SE(3) object (`population_mode="single"`, `pose_symmetry="se3_rigid"`).
  - `"flat_surface_marker"`: flat circular/planar targets (`geometry_mode="planar"`, `pose_symmetry="se2_so2"`, `motion_persistence=0.0`).
  - `"general_sot_hybrid"`: single hybrid object (`geometry_mode="hybrid"`, `population_mode="single"`).
- **8-domain, 44-parameter `TrackerSpec` controls** (flat or domain-nested dict/JSON; inspect exact ranges & units via `poliact.tracker.spec_json_schema()` and `poliact.tracker.DOMAIN_GROUPS`; tune and verify on public observations ahead of execution, and refine iteratively from rollout diagnostics):
  - `world`: `geometry_mode` (`volumetric|planar|aperture|hybrid`), `pose_symmetry` (`point_3d|se2_c1|se2_c2|se2_c4|se2_so2|se3_rigid`), `population_mode` (`open|closed|single`), `phase_continuity`, `manipulated_targets`, `direction` (`bidirectional|forward|backward`), `class_equivalence`.
  - `sensor`: `foreground_snr`, `coplanar_sigma`, `surface_depth_sigma`, `sensor_noise_floor_m`, `min_object_area_px`, `min_support_inlier_ratio`.
  - `geometry`: `min_visible_fraction`, `min_observable_arc_rad`, `centroid_jitter_ratio`, `max_apparent_scale_ratio`, `planar_max_thickness_ratio`, `multiview_fusion_margin`.
  - `manipulation`: `closed_jaw_pad_ratio`, `concealment_window_s`, `relocation_prior_ratio`, `workspace_span_m`.
  - `dynamics`: `motion_persistence`, `reference_speed_m_s`, `kinematic_weight`, `velocity_continuity_weight`, `stationary_speed_ratio`, `heavy_tail_dof`, `optical_flow_log_odds`.
  - `observation`: `appearance_weight`, `appearance_outlier_prior`, `geometry_weight`, `orientation_weight`, `occlusion_survival_weight`, `free_space_penalty_ratio`.
  - `lifecycle`: `birth_cost`, `clutter_max_duration_s`, `tracklet_purity_margin`, `junction_max_duration_s`, `decision_margin`.
  - `resolution`: `ray_probes_per_gap`, `cloud_sample_points`, `hypothesis_beam_width`.

### 2.3 Kinematics, Manipulation & Contact Control (`poliact.control`, `ctx`)

- **Low-level motion & kinematics**: `ctx.move(xyz, rpy, gripper=..., max_step_m=...)`, `ctx.hold(ticks, gripper)`, `ctx.act(values)`, `ctx.enable_motion_recovery()`, `ctx.control_deadline(step)`; `RobotIK`, `choose_solution`, `MotionRecoveryPolicy`, `DurationModel`.
- **High-level primitives** (all accept a `Detection`, an actionable `EntityState` from `ctx.trackers.query(...)`, a geometry dict, or a 3D coordinate):
  - `inspect_workspace(ctx, ...)` — safe clearance return to the phase's initial observation pose (supports `step_reserve`).
  - `confirm_static(ctx, detections, frames=3)` — multi-frame fresh RGB-D confirmation; `extract_target_geometry(target)`.
  - `grasp(ctx, target, ...)` / `place(ctx, target, motion_model=..., ...)` / `pick_place(ctx, source, target)` / `lift_return(ctx, target)` / `release_recovery(ctx)`.
  - `stage_contact(ctx, target)` / `press_contact(ctx, target, deadline_step=..., role=...)` — bounded fixed-control press with stall/settle stop & once-latch.
  - `follow_path(ctx, waypoints, stop_condition=...)` — smooth 3D/6-DoF waypoint execution.
  - `servo_intercept(ctx, measure_fn, ...)` — closed-loop moving-target RGB-D capture using `MotionModel` (static/linear/periodic fitted in real seconds).

### 2.4 Physical Validation, Contracts & Offline Diagnostics (`poliact.contracts`, `poliact.control.validation`, `poliact.runtime`)

- **Core contracts & typed exceptions (`poliact.contracts`)**: `Observation`, `Camera`, `FrameRef`, `Detection`, `Action`, `SkillResult`, `Visibility`; `NeedObservation`, `ActionRejected`, `UncertainAction`, `EpisodeEnded`.
- **Physical validators (`poliact.control.validation`)**: `Judgment` (`held`, `released`, `attachment_probe`, `stationary`, `on_target`), `JudgmentConfig`, `Verdict`, `color_scores`.
- **Offline replay & visualization (`poliact.runtime`)**: `list_h5_episodes`, `load_h5_episode`, `H5Episode`, `EpisodeContext.from_replay`, `save_observation`, `load_observation`, `annotate_candidates(rgb, items)`, `build_filmstrip(frames, view="front", ...)`, `to_pil(image)` (when `POLIACT_CACHE_DIR` is mounted in development sandboxes, `load_h5_episode` transparently caches decoded public H5 frames per task; disabled during frozen evaluation).

## 3. Offline Generalization Preflight & Development Rollout Replay (Zero Extra Starts)

Load sanitized public Plus demonstrations directly into `Observation` objects for Stage 0/1 offline testing:

```python
from poliact.runtime import EpisodeContext, list_h5_episodes, load_h5_episode

h5_path = "/sandbox/demos/record_dataset_<Task>.h5"
for ep_idx in list_h5_episodes(h5_path):
    frames = load_h5_episode(h5_path, episode=ep_idx)
    ctx = EpisodeContext.from_replay(frames)
    # Run tracker, perception, and counterfactual invariance tests with 0 simulator starts!
```

During development (`plus_train` and `original` domains only; strictly disabled on `plus_test`), the host also publishes your task's public rollout artifacts read-only under `/sandbox/rollouts/<rollout_relpath>/`:
- `rollout.mp4` — dual-camera (front + wrist) video, pullable to local `.sandbox_cache/` via `<wrapper> fetch-artifact --source rollouts --rel-path <rollout_relpath>/rollout.mp4` for visual inspection.
- `rollout_rgbd.h5` — compressed public RGB-D + calibration + proprioception recording (zero privileged state), directly readable inside the sandbox via `load_h5_episode("/sandbox/rollouts/<rollout_relpath>/rollout_rgbd.h5", episode=0)` to replay and diagnose failed trajectories at 0 extra simulator starts.
- `outcome.json`, `actions.jsonl`, `observations.jsonl` — structured rollout outcome, actions, and robot/camera state logs.
