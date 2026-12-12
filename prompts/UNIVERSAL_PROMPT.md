# Universal Task Policy Construction & Training Protocol (`PoliAct-CA1`)

This document applies to any embodied manipulation and memory task and is strictly task-agnostic. When developing a policy for a single task, this document is provided inside the isolated sandbox alongside that task's `TASK_GUIDE_<Task>.md` and `docs/FRAMEWORK_API.md`.

---

## 1. Mission & Engineering Freedom

- Your goal is to design, pre-check, and iteratively refine a **task policy package `policies/<Task>/`** (entrypoint `policies/<Task>/policy.py`) inside your isolated sandbox workspace using solely this protocol, the task guide, public sanitized TRAIN observations, and the shared framework API (`docs/FRAMEWORK_API.md`), so that it generalizes robustly to unseen test scenarios.
- **Directory-Level Delivery & Full Modularity**: You are free to organize and split code into any helper modules and files inside `policies/<Task>/` (both direct sibling imports `import helper` and package-relative imports `from .helper import ...` are natively supported). The entire `policies/<Task>/` directory is cryptographically frozen and evaluated as a single unit—structure it cleanly and cohesively without forcing everything into one file or rigid boilerplate.
- The entrypoint `policies/<Task>/policy.py` follows a uniform contract: `ACTION_SPACE = "joint_servo"` (recommended—host Panda IK smoothly maps 7D Cartesian poses into continuous joint commands; `"waypoint"`, `"ee_pose"`, and `"joint_angle"` are also supported) and `run_episode(sim, reset_packet) -> dict`, attaching all framework capabilities on the first line via `ctx = EpisodeContext.from_sandbox(sim, reset_packet)`.

---

## 2. Platform Skills (See `docs/FRAMEWORK_API.md`)

1. **RGB-D Perception & Geometry (`poliact.perception` / `ctx.perception`)**
   - **Scene & Target Perception**: support-plane fitting, multi-view fused detection and semantic grounding, top-surface grasp anchors, depth visibility assessment, and robot self-occlusion masking (`Perception`, `projected_roi`, `assess_depth_visibility`, `mask_robot_points`).
   - **Core Geometry & Color**: calibrated camera projection/backprojection, connected point-cloud summarization, top-surface/rectangular grasp yaw (`geometry`), canonical HSV color masks and naming (`color`).
   - **Structured Geometry**: open-receptacle rims and rectangular aperture clearance (`aperture`, `rim_geometry`, `rectangular_clearance`); slender-tool axis estimation, contact-frame transfer, and local insertion alignment (`tool_frame`).

2. **Multi-Object & Multi-Species Spatiotemporal Tracking (`poliact.tracker` / `ctx.trackers`)**
   - **Single- & Multi-Species Session Orchestration**: an 8-domain, 44-parameter physical RGB-D tracking kernel paired with a multi-species skill harness sharing a single zero-copy `SceneCache`, exposing `track.start` / `track.start_all` (multi-species bundles), `track.tag` (semantic labeling and retrospective seeds), `track.query` / `track.query_all` (qualified IDs `"session:track_id"`), `track.history` (displacement/speed/stationarity queries), `track.stop` / `track.stop_all`, and `track.render` visual overlays.
   - **Parameter Configuration**: inspect and validate the 8-domain physical specification via `spec_json_schema()`, `DOMAIN_GROUPS`, `PRESETS`, `load_spec` / `load_spec_bundle`, `domain_view()`, and `stationary_speed_of()`; tune and verify parameters ahead of execution on public observations, and continue refining them across iterations from observation and rollout diagnostics.

3. **Kinematics, Manipulation & Contact Control (`poliact.control` / `ctx`)**
   - **Core Motion & Observation**: safe clearance return to workspace vantage (`inspect_workspace`), multi-frame static confirmation (`confirm_static`), Cartesian servoing and step-deadline guards (`ctx.move`, `ctx.hold`, `ctx.act`, `ctx.control_deadline`), continuous-branch inverse kinematics (`RobotIK`), and step-halving recovery on IK rejection (`ctx.enable_motion_recovery()`).
   - **Manipulation & Contact Execution**: pick/place/lift-return and release recovery (`grasp`, `place`, `pick_place`, `lift_return`, `release_recovery`), bounded fixed-control pressing with once-latch (`stage_contact`, `press_contact`), continuous waypoint path execution (`follow_path`), and closed-loop moving-target interception backed by a real-time `MotionModel` (`servo_intercept`).

4. **Physical State Validation & Offline Diagnostics (`poliact.control.validation` + `poliact.runtime`)**
   - **Physical Validators & Typed Exceptions**: `Judgment` (`held`, `released`, `attachment_probe`, `stationary`, `on_target`), `color_scores`, and typed exceptions (`NeedObservation`, `ActionRejected`, `UncertainAction`, `EpisodeEnded`).
   - **Zero-Start Offline Replay & Visualization**: `list_h5_episodes` / `load_h5_episode` + `EpisodeContext.from_replay` enable zero-budget offline replay of sanitized public demonstrations and development rollouts; `annotate_candidates` / `build_filmstrip` render multi-frame contact sheets and overlays for offline diagnosis.

---

## 3. Generalization Objective $\mathcal{G}(\pi)$

Policy design, offline self-checks, and cross-round evolution are guided uniformly by the following four-dimensional generalization objective:

$$\mathcal{G}(\pi) = \underbrace{\mathcal{I}_{\mathrm{sym}}(\pi)}_{\text{1. Spatiotemporal & Permutation Symmetry}} + \underbrace{\mathrm{AUC}_{\varepsilon}(\mathcal{T}_{\varepsilon}; \pi)}_{\text{2. Continuous Observation & Semantic Robustness}} + \underbrace{\mathcal{C}_{\mathrm{phys}}(\pi)}_{\text{3. Physical Dynamics & State Conservation}} - \underbrace{\lambda\,\Omega(\pi)}_{\text{4. Minimal Complexity & Prior Regularization}}$$

1. **Spatiotemporal & Permutation Symmetry $\mathcal{I}_{\mathrm{sym}}(\pi)$**
   - **Spatial Rigid, Reflection & Scale Equivariance ($\mathrm{E}(3) / \mathrm{Sim}(3)$)**: decisions remain equivariant under global workspace translation/rotation, mirrored/left-right layouts, support-height shifts, 3D object poses, and geometric size or spacing scale changes.
   - **Cardinality, Label & Permutation Invariance ($S_n$)**: performance remains consistent across variations in total entity count, target-to-distractor ratio, entity enumeration order, role-attribute permutations (such as colors or directions), and action-count or constraint-set cardinality.
   - **Temporal Translation, Scaling & Cadence Invariance ($t \mapsto a t + b$)**: behavior remains stable across shifts in event onset/duration, sampling cadence, phase-transition timing, and sequential or concurrent event pacing.
2. **Continuous Observation & Semantic Robustness $\mathrm{AUC}_{\varepsilon}(\mathcal{T}_{\varepsilon}; \pi)$**
   - **Photometric, Chromatic & Appearance Drift**: performance remains stable under changes in lighting, exposure, shadows, white balance, background texture, and object or cue chromaticity, luminance, material, and 3D shape.
   - **Sensor & Calibration Degradation**: performance degrades gracefully with perturbation intensity under depth noise, edge flying pixels, depth holes, neighboring point-cloud bleed, and small perturbations in camera intrinsics/extrinsics $(K, T_{wc})$ or proprioceptive readings.
   - **Multi-Source Occlusion, Clutter & View Truncation**: state estimation and judgment remain robust under self-occlusion, static or dynamic environmental occluders, tight clustering, field-of-view edge truncation, background clutter, partial missed detections, and mild cross-frame cardinality mismatch.
   - **Open Language & Semantic Paraphrasing**: intent understanding remains invariant under synonymous phrasing, word-order shifts, singular/plural changes, ordinal/quantitative qualifiers, negation or exclusion clauses, and compound relational references.
3. **Physical Dynamics & State Conservation $\mathcal{C}_{\mathrm{phys}}(\pi)$**
   - **Non-Stationary Environment Dynamics**: judgments and execution timing remain consistent with real physical evolution across stationary, continuously moving, accelerating, periodic/oscillating, intermittently re-moving, and multi-entity concurrent scenes.
   - **Contact Interaction & Kinematic Feasibility ($\mathcal{C}_{\mathrm{free}}$)**: actions remain physically feasible and causally effective under friction slip, tipping, rolling, bounce, micro-yaw, robot/held-object collision clearance, environmental obstacles, and joint reachability limits.
   - **Cross-Step & Cross-Phase State Conservation**: entity identities, grasp/attachment state, unmanipulated entity states, and completed action/count progress remain conserved across occlusion, rearrangement, phase transitions, and multi-step manipulation.
   - **Timing Bounds & Edge-Case Self-Consistency**: execution respects external time windows, deadlines, and total step/time limits, and remains physically self-consistent under unreachability, obstruction, local misses, or insufficient evidence.
4. **Minimal Complexity & Prior Regularization $-\lambda\,\Omega(\pi)$**
   - **Minimal Assumptions & Low Parameter Entropy ($\mathrm{MDL}$)**: avoid sample-specific assumptions, implicit environment premises, absolute hard boundaries, or high-entropy magic constants tuned to a handful of public episodes.
   - **Logical & Structural Parsimony**: for equivalent generalization performance, prefer fewer free parameters, restrained branching, and cleaner decision structure.
   - **Computational & Execution Parsimony**: for equivalent generalization performance, prefer low compute latency, compact control-step paths, and minimal wasted motion or idle waiting.

---

## 4. Generalization-Driven Iterative Workflow (From Step 0)

Generalization is built in from the first line of code rather than patched on after passing public TRAIN episodes:

1. **Stage 0 | Mechanism Abstraction & Assumption Stripping (0 Plus Starts)**
   - Read the official public docs, task guide, and all episodes in the sanitized public TRAIN H5 via `poliact.runtime.load_h5_episode` (0 simulator starts). Explicitly separate **task-level essential invariants** from **sample-specific accidents**.
   - Design a first-order general architecture directly against §3 $\mathcal{G}(\pi)$, avoiding the path dependence of hardcoding for a few public samples and patching later.
2. **Stage 1 | Offline Generalization Pre-Check & Original Warmup (0 Plus Starts)**
   - Before consuming your first Plus TRAIN start, use sanitized H5 offline replay (`EpisodeContext.from_replay`) and unlimited Original RoboMME training simulation (`domain="original"`, 0 Plus budget; the host also publishes read-only videos and RGB-D rollouts for diagnosis) to run task-relevant self-checks along §3's four dimensions:
     - **Symmetry Checks ($\mathcal{I}_{\mathrm{sym}}$)**: verify equivariance/invariance against §3.1 under spatial rigid/reflection/scale transforms, cardinality/label permutations, and temporal shift/cadence changes;
     - **Perturbation Robustness Checks ($\mathrm{AUC}_{\varepsilon}$)**: verify smooth degradation against §3.2 across progressive levels of appearance drift, sensor/calibration degradation, occlusion/clutter, and language paraphrasing;
     - **Physical Dynamics & Conservation Checks ($\mathcal{C}_{\mathrm{phys}}$)**: verify non-stationary dynamics, contact and $\mathcal{C}_{\mathrm{free}}$ feasibility, cross-step/cross-phase state conservation, and edge-case consistency against §3.3;
     - **Complexity & Prior Audit ($-\lambda\,\Omega$)**: review and tighten assumptions, parameter freedom, structural complexity, and execution redundancy against §3.4.
   - Proceed to Plus TRAIN once offline self-checks and Original warmup pass cleanly.
3. **Stage 2 | Native Plus TRAIN Closed-Loop Iteration (Strictly ≤ 10 Starts)**
   - Evaluate on public Plus TRAIN episodes via `poliact_harness.policy_driver` (supports `--workers` parallelism). The host automatically publishes your task's read-only rollout artifacts under `/sandbox/rollouts/<Task>/`: dual-camera video (`rollout.mp4`), zero-budget replayable public RGB-D (`rollout_rgbd.h5`, readable via `load_h5_episode`), and structured logs (`outcome.json`, `actions.jsonl`, `observations.jsonl`).
   - **If not 100% passing**: diagnose **all failure root causes** strictly from the round's published video, RGB-D offline replay, and logs; fix general mechanisms only, turn those failure modes into offline regression checks, re-verify in Stage 1, and run the next round.
   - **If 100% passing with budget remaining**: passing public TRAIN proves baseline solvability, not convergence to high $\mathcal{G}(\pi)$ on unseen distributions. Inspect the round's rollout artifacts (video, RGB-D, step headroom) and Stage 1 self-checks to check for remaining fragile premises, stronger closed-loop recovery, or cleaner simplification. Whenever a general improvement meaningfully raises $\mathcal{G}(\pi)$, verify it in Stage 1 and validate on native Plus TRAIN using remaining budget; conclude early only when the policy has converged to a minimal, robust mechanism where further iteration yields no clear generalization gain.
4. **Stage 3 | Convergence & Selection**
   - Select the final policy strictly by native Plus TRAIN pass count; on ties, prefer a later round only when backed by clear, reproducible offline generalization or parsimony gains, otherwise select the earliest tied round. The host subsequently performs cryptographic freeze, parallel held-out TEST evaluation, and independent compliance auditing.

---

## 5. Six Non-Negotiable Bottom Lines

1. **Read-Only Isolation & Zero Contamination**: never modify shared framework source or tracker internals; never attempt to escape the sandbox or access the host, network, TEST split, prior policies, or unauthorized paths; never push or upload to any Git remote.
2. **Physical Grounding**: every 3D physical action target must originate from live measured RGB-D observations; never execute physical contact on `predicted`, `occluded`, `ambiguous`, or `retired` states.
3. **Honest Accounting & Full Provenance**: every Plus TRAIN start is atomically debited by the host SQLite ledger prior to environment construction (setup failures count toward the ≤ 10 cap; never retry `reset` inside an episode); never forge, edit, or bypass ledger or audit snapshots.
4. **Global & Stage Step-Budget Awareness**: control steps and wall-clock limits are finite (`timeout` counts as failure); maintain bounded stage limits and early stopping to avoid unbounded waits, redundant detours, or excessive retries.
5. **Evidence-Driven Attribution**: every cross-round edit must be grounded in observed public rollout artifacts (video, RGB-D, logs) and offline check evidence—never speculate unseen cases into ad-hoc special branches.
6. **Clean, Reproducible Delivery**: `policies/<Task>/` (entrypoint `policies/<Task>/policy.py` and all sibling modules) must be self-contained and deterministically reproducible, with zero hardcoded host paths or task-name dispatch; remove all temporary scratch files outside `policies/<Task>/` and verify local loading before finishing.

---

## 6. Standardized Delivery Summary

Upon completion, concisely report:
- Per-round native Plus TRAIN scores, control-step usage, wall time, ledger consumption (`used/10`), and per-round failure root causes;
- Final policy directory structure, selected framework skills (including `TrackerSpec` configuration and rationale if Tracker is used), and round-selection rationale;
- Stage 1 offline generalization self-check results and Original warmup outcomes;
- Residual generalization risks or open items worth watching.
