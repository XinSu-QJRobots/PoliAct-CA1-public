# Universal Task Policy Construction & Training Protocol (`PoliAct-CA1`)

This document applies to any embodied manipulation and memory task and is strictly task-agnostic. When developing a policy for a single task, this document is provided inside the isolated sandbox alongside that task's `TASK_GUIDE_<Task>.md` and `docs/FRAMEWORK_API.md`.

---

## 1. Mission & Engineering Freedom

- Your goal is to design, pre-check, and iteratively refine a **task policy package `policies/<Task>/`** (entrypoint `policies/<Task>/policy.py`) inside your isolated sandbox workspace using solely this protocol, the task guide, public sanitized TRAIN observations/rollouts, and the shared framework API (`docs/FRAMEWORK_API.md`), so that it generalizes robustly to unseen test scenarios.
- **Directory-Level Delivery & Full Modularity**: You are free to organize and split code into any helper modules and files inside `policies/<Task>/` (both direct sibling imports `import helper` and package-relative imports `from .helper import ...` are natively supported). The entire `policies/<Task>/` directory is cryptographically frozen and evaluated as a single unit—structure it cleanly and cohesively without forcing everything into one file or rigid boilerplate.
- The entrypoint `policies/<Task>/policy.py` follows a uniform contract:
  - `ACTION_SPACE = "ee_pose"` (recommended on single-arm RoboMemArena—maps 7D world target `[x, y, z, roll, pitch, yaw, grip]` directly to smooth closed-loop 20 Hz `OSC_POSE` control; `"osc_delta"` is also supported; on RoboMME `"joint_servo"`/`"waypoint"`/`"ee_pose"`/`"joint_angle"` are supported), and
  - `run_episode(sim, reset_packet) -> dict`, attaching all framework capabilities on the first line via `ctx = EpisodeContext.from_sandbox(sim, reset_packet)`.

---

## 2. Platform Skills (See `docs/FRAMEWORK_API.md`)

1. **Calibrated RGB-Only Multi-View Perception & Geometry (`poliact.perception.rgb_geometry`, `poliact.perception.color`)**
   - **Ray-Plane & Multi-View 3D Geometry (Zero Depth Required)**: calibrated pixel-to-world ray casting (`pixel_ray`, `pixel_rays`), horizontal/arbitrary support-plane intersection (`intersect_horizontal_plane`, `intersect_plane`), two-view & multi-view metric triangulation (`triangulate_rays`, `triangulate_point`, `triangulate_views_robust` for outlier-resistant consensus across 3+ views), and world-to-pixel projection (`project_points`).
   - **RGB Segmentation, Change Detection & Matching**: canonical HSV color masks (`poliact.perception.color`), connected foreground/color blobs (`connected_color_blobs`, `segment_hsv_mask`), cross-frame visual change masks (`diff_change_mask`, essential for verifying drawer contents, grasps, and placements), and normalized cross-correlation patch matching (`match_patch_ncc`).
   - **RGB-D Skills (when `cam.has_depth` is True)**: support-plane fitting, 3D backprojection, aperture/tool-frame geometry, and the 8-domain physical RGB-D tracker (`poliact.perception.scene`, `poliact.tracker`). On RGB-only benchmarks (`cam.has_depth == False`, e.g., RoboMemArena), rely exclusively on calibrated RGB geometry, multi-view triangulation, visual servoing, and explicit in-episode symbolic/visual memory—never call depth-only functions when `depth_m is None`.

2. **Kinematics, Visual Servoing, Manipulation & Contact Control (`poliact.control`, `poliact.control.visual_servo`, `ctx`)**
   - **Core Motion & Step Guards**: Cartesian servoing (`ctx.move`, `ctx.hold`, `ctx.act`, `ctx.control_deadline`), smooth multi-waypoint paths (`follow_path`), and safe clearance return (`inspect_workspace`).
   - **RGB-Only Visual Servoing & Articulated/Pouring Primitives (`poliact.control.visual_servo`)**:
     - `wrist_ibvs_align` & `wrist_parallax_localize`: closed-loop lateral wrist visual servoing and multi-offset horizontal baseline triangulation (`triangulate_views_robust`) that skips unreachable offsets cleanly.
     - `safe_transit_move` & `descend_until_contact`: 3-stage vertical-rise → lateral → vertical-descent clearance transit over tall fixtures and contact-guarded vertical descent monitoring TCP stall.
     - `grasp_rgb_target` / `place_rgb_target`: closed-loop calibrated-RGB approach, wrist centering, guarded descent (`guarded_descent=True`, `transit_z_m`), grasp/release verification via finger width & post-lift visual confirmation, automatic gripper/state cleanup on failed grasp, and multi-yaw retry (`yaw_candidates`, `safe_transit_z_m`).
     - `horizontal_insert_and_retreat`: enclosure insertion and non-dragging withdrawal along a world axis with contact-stall detection, finger-open release confirmation, and ceiling-safe vertical clearance retreat.
     - `tilt_pour_cycle`: smooth bounded wrist-tilt pouring with explicit upright return and steady upright hold between pours to prevent accidental extra tilts.
     - `linear_pull_push`: controlled linear handle pulling/pushing along a calibrated world axis for drawers and articulated doors.

3. **Physical State Validation & Offline Diagnostics (`poliact.control.validation` + `poliact.runtime`)**
   - **Typed Exceptions & Validators**: `Judgment`, `color_scores`, `NeedObservation`, `ActionRejected`, `UncertainAction`, `EpisodeEnded`.
   - **Zero-Start Offline Replay & Visualization**: inspect public rollout videos (`frame` operation on `rollout.mp4`) and recorded sanitized rollout logs/H5s under `/sandbox/rollouts/<Task>/` via `exec` (`EpisodeContext.from_replay`, `annotate_candidates`, `build_filmstrip`) to diagnose failures and run perturbation tests with 0 extra simulator starts.

---

## 3. Generalization Objective $\mathcal{G}(\pi)$

Policy design, offline self-checks, and cross-round evolution are guided uniformly by the following four-dimensional generalization objective:

$$\mathcal{G}(\pi) = \underbrace{\mathcal{I}_{\mathrm{sym}}(\pi)}_{\text{1. Spatiotemporal & Permutation Symmetry}} + \underbrace{\mathrm{AUC}_{\varepsilon}(\mathcal{T}_{\varepsilon}; \pi)}_{\text{2. Continuous Observation & Semantic Robustness}} + \underbrace{\mathcal{C}_{\mathrm{phys}}(\pi)}_{\text{3. Physical Dynamics & State Conservation}} - \underbrace{\lambda\,\Omega(\pi)}_{\text{4. Minimal Complexity & Prior Regularization}}$$

1. **Spatiotemporal & Permutation Symmetry $\mathcal{I}_{\mathrm{sym}}(\pi)$**
   - **Spatial Rigid, Reflection & Scale Equivariance ($\mathrm{E}(3) / \mathrm{Sim}(3)$)**: decisions remain equivariant under object/fixture shifts across the workspace, mirrored/left-right layouts, support-height shifts, 3D poses, and container swaps. Never hardcode world coordinates or fixed drawer/basket answers.
   - **Cardinality, Label & Permutation Invariance ($S_n$)**: performance remains consistent across distractor counts, entity enumeration order, occupancy permutations (e.g., which drawer holds an object), and action-count or container-identity permutations.
   - **Temporal Translation, Scaling & Cadence Invariance ($t \mapsto a t + b$)**: behavior remains stable across shifts in motion duration, settling cadence, and phase-transition timing.
2. **Continuous Observation & Semantic Robustness $\mathrm{AUC}_{\varepsilon}(\mathcal{T}_{\varepsilon}; \pi)$**
   - **Photometric, Chromatic & Appearance Drift**: segmentation and matching remain robust under lighting, shadows, exposure, texture, and modest chromaticity shifts.
   - **Sensor & Calibration Degradation**: perception degrades gracefully under pixel quantization, partial edge crop, mild camera pose/intrinsic noise, and proprioceptive jitter; closed-loop wrist visual servoing corrects open-loop localization drift.
   - **Multi-Source Occlusion, Clutter & View Truncation**: state estimation handles arm self-occlusion, closed drawers/doors, tight clustering, and temporary loss of sightline by moving to clean vantages and retaining verified in-episode memory.
   - **Open Language & Semantic Paraphrasing**: intent handling remains aligned with task semantics rather than brittle substring hacks.
3. **Physical Dynamics & State Conservation $\mathcal{C}_{\mathrm{phys}}(\pi)$**
   - **Contact Interaction & Kinematic Feasibility ($\mathcal{C}_{\mathrm{free}}$)**: actions avoid collisions with tall cabinets, drawer fronts, microwave doors, bottle rims, and frypan walls, and recover gracefully from slip, micro-yaw, or missed grasps. Always verify grasp acquisition via proprioception (`fingers_m` non-zero gap / stall check) plus post-lift visual confirmation, and retry with fresh visual re-centering and alternate wrist yaws (`yaw_candidates`) if a crowded small-object grasp slips or clips an adjacent object. On placement and enclosure insertion, inspect rollout frames (`frame`) even on passing Train episodes to verify objects are cleanly seated and not dragged back out on withdrawal (use sideways jaws or `horizontal_insert_and_retreat` inside cavities, and `place_rgb_target(..., guarded_descent=True, transit_z_m=...)` on elevated surfaces).
   - **Progressive Multi-Object Execution & Compact Architecture**: Never abort an entire multi-object episode because an initial sweep only saw a subset of items—sweep alternate vantages, act progressively on confident targets (clearing occlusion), and handle both upright and fallen/tilted poses gracefully. Prefer the shared framework primitives (`triangulate_views_robust`, `wrist_parallax_localize`, `safe_transit_move`, `grasp_rgb_target`, `place_rgb_target`, `horizontal_insert_and_retreat`) to keep policies clean, modular, and concise (typically ~400–1,200 LOC) rather than fragile 2,000+ LOC patch towers.
   - **Cross-Step & Cross-Phase State Conservation**: explicit in-episode memory accurately conserves entity identities, discovered drawer occupancy, chosen basket/receptacle identity, grasp/attachment state, and exact pour counts across occlusion and long horizons.
   - **Timing Bounds, Brisk Free-Space Pacing & Edge-Case Self-Consistency**: execution stays comfortably inside the 2,500-step horizon with generous headroom for recovery (~900–1,400 steps on nominal 2–3 object multi-stage episodes, never crowding the 2,500-step limit). Because fixed-impedance `OSC_POSE` realizes only a fraction of each commanded increment, use brisk free-space steps (`max_step_m` ~0.035–0.045 m), relaxed arrival tolerances (~0.012–0.018 m), and short 1–2 tick settles during overhead surveys and high-clearance transits, reusing prior survey views instead of re-sweeping redundantly; reserve slow fine steps (~0.010–0.015 m, tight ~0.003–0.005 m tolerance) strictly for final grasp descent, handle engagement, and placement contact. Never silently abort into a zero-EV dead-end while recovery or MAP candidates remain, and avoid spurious post-pour tilts.
4. **Minimal Complexity & Prior Regularization $-\lambda\,\Omega(\pi)$**
   - **Minimal Assumptions & Low Parameter Entropy ($\mathrm{MDL}$)**: avoid episode-specific assumptions, absolute world bounding boxes, or magic constants tuned to a handful of training seeds.
   - **Logical & Structural Parsimony**: prefer clean modular skills, restrained branching, and low compute latency.

---

## 4. Generalization-Driven Iterative Workflow (From Step 0)

1. **Stage 0 | Mechanism Abstraction & Assumption Stripping (0 Simulator Starts)**
   - Read `UNIVERSAL_PROMPT.md`, `FRAMEWORK_API.md`, `ROBOMEMARENA_PUBLIC_RULES.md` (at `/sandbox/docs/`), and `TASK_GUIDE_<Task>.md`. Separate **essential physical & memory invariants** from sample-specific accidents.
   - Build a clean first-order general policy architecture against §3 $\mathcal{G}(\pi)$ (calibrated RGB perception + wrist visual servoing + explicit in-episode memory + collision-free clearance paths).
   - **Design-In Resilience from Step 0 (Avoid Stage 2 Rework & Edge-Case Drops)**: bake these four compact, general mechanisms into your very first architecture rather than bolting them on after validation:
     - *Clear-View Survey Fallback*: never abort if the initial `front` frame is partially occluded by the arm or misses a support; shift the arm clear and/or run a calibrated `wrist` sweep before concluding a target is absent.
     - *Bounded Grasp / Transit / Release Recovery*: never terminate immediately on a first grasp slip, mid-transit drop, or stalled release; re-open cleanly (relieving vertical load if fingers snag), rise to clearance, re-localize from fresh RGB observations (searching both elevated supports and surrounding tabletop, upright and side-tipped poses), and retry within bounded attempts and step reserve.
     - *MAP Candidate Over Zero-EV Abstention*: once recovery views are exhausted, if any plausible legal physical candidate remains within the step budget, attempt the highest-posterior (MAP) candidate rather than returning empty-handed.
     - *High Vertical Lift Before Lateral Transit*: always lift grasped items straight up clear of neighboring tall objects and rims before starting horizontal motion, and verify post-release seating visually so items do not balance on sloped rims or drag out on withdrawal.
2. **Stage 1 | Offline Self-Check & Pre-Sim Blind Audit (`STAGE1`)**
   - Run offline unit/synthetic invariance checks inside `bwrap` (`exec`) verifying spatial shift equivariance, occlusion/occupancy permutation invariance, and clean module loading (`0` simulator starts).
   - Request a `STAGE1` blind code audit (`review` with `path="STAGE1"`) before spending simulator budget (or right after the first draft passes sanity checks). Resolve any `BLOCKER`s cleanly.
3. **Stage 2 | Budgeted Native Simulator Closed-Loop Iteration (`run-sim`)**
   - Check remaining budget and Train seed IDs via `sim-status`. Run explicit Train episodes via `run-sim` (start with 1–2 seeds to verify perception & control, then expand across diverse Train seeds).
   - After every failed run, **inspect frame `0` first (`frame` offset `0`)** along with key mid/end frames and `/sandbox/rollouts/<Task>/attempt_XXXX/` artifacts via `exec` (0 extra starts). Separate genuinely solvable perception/control failures (items resting on supports, rims, or tabletop—fix the general mechanism!) from rare physically unsolvable initial settling anomalies where an object is already ejected completely off the table onto the floor at step `0`. Never burn your remaining budget trying to reach off-table floor items; drive performance on all physically solvable seeds toward `100%`, and always reserve at least `10` fresh Train starts for clean final validation.
   - Diagnose **all failure root causes** strictly from observed visual/proprioceptive evidence, fix general mechanisms only (never patch a single seed), add offline regression checks, and iterate within budget.
   - Once dev seeds converge, **validate the candidate policy across at least 10 fresh Train seeds—and scale to 15–20 fresh Train seeds whenever `>= 20` starts remain in your budget** (unseen during prior debugging edits, drawn from the task's `sim-status` Train pool). Target **100% on all physically solvable validation seeds** (diagnosing and fixing any solvable failure while budget permits). Do not stop early after only 5–10 seeds when 25+ unused Train starts remain, because rare 2–5% pose, rim, or reach edge cases frequently slip past a 10-seed check. Inspect videos (`frame`) even on passing seeds to catch marginal releases or jaw drags, remove all temporary `_*.py` scripts, and request final `STAGE2` review (request ONLY `STAGE1` pre-sim and `STAGE2` pre-freeze—do not request intermediate `MID` reviews).
4. **Stage 3 | Convergence, Final Blind Audit (`STAGE2`) & Delivery**
   - Obtain a `STAGE2` `PASS` matching the exact SHA-256 of the clean `policies/<Task>/` tree, then call `deliver` with the standardized §6 summary.

---

## 5. Six Non-Negotiable Bottom Lines

1. **Read-Only Isolation & Zero Contamination**: never modify shared framework source; never attempt to escape the sandbox or access host paths, network, official BDDL/scorer internals, TEST seeds (`50..99`), or other tasks; never push to any Git remote.
2. **Live Visual & Physical Grounding**: every 3D manipulation target and occlusion/memory decision must originate from live calibrated RGB + proprioception observations—never hardcode world coordinates or unseen drawer/container contents.
3. **Honest Accounting & Full Provenance**: every simulator start via `run-sim` is atomically logged in the host SQLite ledger prior to environment construction (setup failures count; never retry `reset` inside an episode).
4. **Horizon & Safety Discipline**: keep every stage bounded well within the episode step budget, use clearance waypoints over fixtures, and guard counting-pour tasks against unintended extra tilts.
5. **Evidence-Driven Attribution**: every cross-round edit must be grounded in observed public rollout artifacts and offline verification—never guess unseen scenarios into ad-hoc branches.
6. **Clean, Reproducible Delivery**: `policies/<Task>/` must be self-contained and deterministically reproducible with zero hardcoded host paths or task-name dispatch; remove all temporary `_*.py` scripts before requesting `STAGE2` review.

---

## 6. Standardized Delivery Summary

Upon completion, concisely report:
- Per-round native Train TSR/CSR pass counts, control-step usage, ledger simulation calls used vs budget, and per-round failure root causes;
- Final policy directory structure, perception/visual-servoing/memory design, and round-selection rationale;
- Stage 1 offline generalization checks and blind audit (`STAGE1`/`STAGE2`) verification summary;
- Residual generalization risks or failure modes worth watching on held-out seeds.
