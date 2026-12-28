# PoliAct-CA1 Framework API Reference

`PoliAct-CA1` separates **robot intelligence (`poliact`)** from **sandboxed compliance & evaluation infrastructure (`poliact_harness`)** with a strict acyclic dependency graph (zero circular imports, zero simulator imports in `src/poliact/`, zero task-name dispatch).

## 1. Policy Entrypoint Contract

Each task delivers a **policy directory** `policies/<Task>/` with entrypoint `policies/<Task>/policy.py`. You are free to organize and split code into any helper modules/files inside `policies/<Task>/` (both `import helper` and `from .helper import ...` are natively supported, and the entire folder is frozen and evaluated as one unit). `policy.py` exposes:

```python
from poliact.runtime import EpisodeContext
from poliact.perception.rgb_geometry import (
    pixel_ray, intersect_horizontal_plane, triangulate_rays, triangulate_views_robust,
    connected_color_blobs, diff_change_mask, match_patch_ncc,
)
from poliact.control.visual_servo import (
    wrist_ibvs_align, wrist_parallax_localize, safe_transit_move, descend_until_contact,
    grasp_rgb_target, place_rgb_target, horizontal_insert_and_retreat,
    tilt_pour_cycle, linear_pull_push,
)

ACTION_SPACE = "ee_pose"  # Recommended on RoboMemArena: 7D world [x,y,z,roll,pitch,yaw,grip]
                          # Grip: +1 open, -1 close, 0 keep. Also supported: "osc_delta"

def run_episode(sim, reset_packet: dict) -> dict:
    ctx = EpisodeContext.from_sandbox(sim, reset_packet)
    # ctx.current.cameras["front"] -> Camera (calibrated upright RGB, intrinsics K, camera_to_world; depth_m=None on RGB-only benchmarks)
    # ctx.current.cameras["wrist"] -> Camera (calibrated upright wrist RGB, K, camera_to_world; depth_m=None)
    # ctx.current.tcp              -> (6,) [x, y, z, roll, pitch, yaw] world meters & extrinsic XYZ radians
    # ctx.current.joints           -> (7,) arm joint positions (rad)
    # ctx.current.fingers_m        -> (2,) parallel-jaw finger positions (m)
    # ctx.current.goal             -> task language instruction
    ...
    return {"summary": ctx.summary()}
```

## 2. Platform Skills Reference

### 2.1 Calibrated RGB-Only Perception & Multi-View Geometry (`poliact.perception.rgb_geometry`, `poliact.perception.color`)

All functions in `rgb_geometry` operate strictly on calibrated RGB cameras (`cam.rgb`, `cam.intrinsics`, `cam.camera_to_world`) and require **zero depth**:

- **Ray Casting & Plane Intersection**:
  - `pixel_ray(camera, u, v) -> (origin_world, dir_world)` — calibrated unit ray in world meters (OpenCV optical frame `+x` right, `+y` down, `+z` forward).
  - `pixel_rays(camera, uv) -> (origin_world, dirs_world)` — vectorized rays for `(N, 2)` pixel coordinates.
  - `intersect_plane(origin, direction, plane_point, plane_normal) -> np.ndarray | None` — ray-plane intersection in front of camera (`t > 0`).
  - `intersect_horizontal_plane(camera, u, v, z_world) -> np.ndarray | None` — exact world `(x, y, z_world)` intersection of pixel `(u, v)` with horizontal plane `z = z_world`.
  - `project_points(camera, points_world) -> (uv, depth_cam)` — project 3D world points into calibrated pixel coordinates `(u, v)` and forward camera depths `z_cam`.
- **Two-View & Multi-View Metric Triangulation**:
  - `triangulate_rays(origins, directions) -> (xyz_world, rms_error_m)` — exact least-squares closest point to `>= 2` calibrated world rays (e.g., `(front, wrist)` or two shifted `wrist` poses) with metric ray-distance residual.
  - `triangulate_point(observations_or_cams, uvs) -> (xyz_world, rms_error_m, reproj_px)` — end-to-end multi-view triangulation from calibrated `Camera` objects and matching pixel coordinates `(u, v)` with both 3D ray RMS error and pixel reprojection error.
  - `triangulate_views_robust(cameras, uvs, *, max_reproj_px=8.0, min_parallax_deg=3.0) -> (xyz_world, rms_error_m, mean_reproj_px, inlier_indices)` — outlier-resistant multi-view consensus triangulation verifying minimum pairwise ray parallax and rejecting 1–2 corrupted or distractor rays among 3+ calibrated views.
  - `reprojection_error(camera, xyz_world, uv) -> float` — Euclidean pixel reprojection residual.
- **RGB Segmentation, Change Detection & Template Matching**:
  - `poliact.perception.color`: `hsv`, `color_name`, `color_mask`, `HUE_BIN_EDGES`, `SATURATED_COLORS`, `ACHROMATIC_COLORS`.
  - `segment_hsv_mask(rgb, h_range, s_range, v_range, *, roi=None, morph_kernel=3) -> np.ndarray` — wrap-aware HSV thresholding with optional ROI and morphological cleanup.
  - `connected_color_blobs(mask, *, min_area_px=25, max_blobs=16) -> list[dict]` — sorted connected components returning `area_px`, `centroid_uv`, `bbox_xyxy`, `mask`.
  - `diff_change_mask(rgb_before, rgb_after, *, threshold=22.0, roi=None, blur_ksize=5) -> np.ndarray` — illumination-tolerant Lab/RGB foreground change mask for verifying drawer contents, grasps, and object placement.
  - `match_patch_ncc(rgb, template_rgb, *, roi=None) -> dict` — normalized cross-correlation template search returning `score`, `center_uv`, `bbox_xyxy`.

### 2.2 Wrist Visual Servoing, Pouring & Articulated Manipulation (`poliact.control.visual_servo`, `poliact.control`)

- **Core Low-Level Motion (`ctx`)**: `ctx.move(xyz, rpy, gripper=..., tolerance_m=..., max_ticks=..., max_step_m=...)`, `ctx.hold(ticks, gripper)`, `ctx.act(values)`, `ctx.control_deadline(step)`, `follow_path(ctx, waypoints, ...)`, `inspect_workspace(ctx, ...)`.
- **RGB-Only Visual Servoing & Primitives (`poliact.control.visual_servo`)**:
  - `wrist_pixel_to_world_delta(camera, du_px, dv_px, depth_est_m) -> np.ndarray` — transforms a calibrated wrist-camera pixel offset into a world-frame lateral displacement vector using `camera.intrinsics` and `camera.camera_to_world`.
  - `wrist_ibvs_align(ctx, detect_uv_fn, *, target_uv=None, depth_est_m=0.22, gain=0.65, tol_px=10.0, max_iters=14, max_step_xy_m=0.035, gripper=1, camera_name="wrist") -> SkillResult` — closed-loop visual servoing centering the detected target pixel in the wrist camera.
  - `wrist_parallax_localize(ctx, detect_uv_fn, *, offsets_xy_m=((0.0, 0.0), (0.06, 0.0), (-0.06, 0.0)), rpy=None, gripper=1, include_front_uv=None, max_reproj_px=8.0, min_parallax_deg=3.0, settle_ticks=2) -> SkillResult` — sweeps small horizontal wrist-camera baselines around the current hover pose (gracefully skipping unreachable offsets), fuses optional front-camera pixel ray, and robustly triangulates the 3D target via `triangulate_views_robust`.
  - `safe_transit_move(ctx, target_xyz, rpy=None, *, clearance_z_m=None, gripper=0, max_step_m=0.025, tolerance_m=0.008) -> SkillResult` — universal 3-stage clearance transit (vertical rise to safe clearance height → horizontal move → vertical descent) with clean `NeedObservation` handling.
  - `descend_until_contact(ctx, z_floor_m, *, rpy=None, gripper=1, step_z_m=0.012, stall_tol_m=0.002, stall_count=3, max_steps=40) -> SkillResult` — guarded downward motion halting cleanly on contact stall or target floor.
  - `grasp_rgb_target(ctx, approx_xyz, *, detect_uv_fn=None, hover_z_m=0.14, grasp_z_m=None, lift_z_m=0.18, yaw=None, yaw_candidates=None, safe_transit_z_m=None, close_ticks=15, ibvs_kwargs=None) -> SkillResult` — clearance hover → optional wrist IBVS centering → guarded descent → close & settle → lift & proprioceptive finger-width verification; automatically opens gripper and resets `ctx.held = None` on unverified grasp so retries are safe, and optionally cycles through `yaw_candidates` on stall or slip.
  - `place_rgb_target(ctx, target_xyz, *, detect_uv_fn=None, hover_z_m=0.16, place_z_m=None, retreat_z_m=0.18, yaw=None, open_ticks=12, ibvs_kwargs=None, guarded_descent=False, transit_z_m=None, descent_step_z_m=0.012, stall_count=3) -> SkillResult` — high-clearance transit (`transit_z_m`) → optional wrist alignment → smooth or contact-guarded descent (`guarded_descent=True`) → open & settle → vertical clearance retreat.
  - `horizontal_insert_and_retreat(ctx, entry_xyz, insert_axis_world, insert_dist_m, *, rpy=None, gripper_insert=-1, open_ticks=14, micro_lift_m=0.015, retreat_dist_m=None, step_m=0.014, stall_tol_m=0.002, stall_count=3) -> SkillResult` — universal enclosure insertion and non-dragging withdrawal primitive: moves to entry pose (e.g., sideways jaws), advances along `insert_axis_world` with contact-stall detection, opens & verifies release (`ctx.held = None`), applies ceiling-safe micro-lift, and retreats cleanly along `-insert_axis_world`.
  - `tilt_pour_cycle(ctx, *, tilt_rad=1.05, tilt_axis="x", hold_tilt_ticks=8, upright_hold_ticks=10, num_pours=2, max_rot_step_rad=0.10, gripper=-1) -> SkillResult` — smooth repeated wrist-tilt pouring with full return to the initial upright orientation and steady upright pause between and after pours (guarding against unintended extra tilts).
  - `linear_pull_push(ctx, start_xyz, axis_world, distance_m, *, rpy=None, gripper=-1, step_m=0.015, settle_ticks=4) -> SkillResult` — controlled linear trajectory along a calibrated world direction for pulling/pushing drawers or doors.

### 2.3 RGB-D Perception & Multi-Object Tracker (Available Only When `cam.has_depth` is True)

- `poliact.perception.{scene,geometry,aperture,tool_frame,robot_model}` and `poliact.tracker` (`ctx.trackers`) remain available for RGB-D environments (`cam.depth_m is not None`). Always check `cam.has_depth` before invoking depth-dependent functions; on RoboMemArena (`cam.has_depth == False`), use §2.1–§2.2 exclusively.

### 2.4 Physical Contracts & Offline Rollout Diagnostics (`poliact.contracts`, `poliact.runtime`)

- **Contracts**: `Camera(rgb, depth_m=None, intrinsics=..., camera_to_world=...)` (`cam.has_depth`), `Observation`, `FrameRef`, `Detection`, `Action`, `SkillResult`, `SkillStatus`, `NeedObservation`, `ActionRejected`, `UncertainAction`, `EpisodeEnded`.
- **Offline Replay & Inspection**: `annotate_candidates(rgb, items)`, `build_filmstrip(frames, view="front", ...)`, `to_pil(image)`, `EpisodeContext.from_replay(frames)`. During development, task-scoped sanitized rollout artifacts are published read-only under `/sandbox/rollouts/<Task>/attempt_XXXX/` (`rollout.mp4`, `rollout_rgb.h5`, `outcome.json`, `actions.jsonl`, `observations.jsonl`).
