# Task Guide: VideoRepick

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `VideoRepick` (Reference / Object Memory suite)
- **Official Public Task Overview & Rules**: Includes a demonstration phase (`demonstration`) and an execution phase (`execution`). Per `robomme_plus/README.md`, this task requires identifying and re-operating the target object demonstrated in the video under richer object motions and visibility changes; follow the current episode's natural-language instruction strictly, with native environment feedback establishing terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_VideoRepick.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/VideoRepick/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/VideoRepick/` (entrypoint `policies/VideoRepick/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Two-Phase Flow & Scene Composition**: Consists of `demonstration` and `execution` phases. The tabletop holds a single fixed button and multiple visually identical objects within each episode (including non-cuboidal, curved/irregular prisms) that cannot be distinguished by color or appearance alone.
  - **Demonstration Rearrangement & Cross-Phase Continuity**: Early in the demonstration, the robot picks up and sets back down one target object, then hovers overhead while tabletop objects undergo multi-round continuous sliding and close-proximity rearrangement. Upon transitioning into `execution`, the arm resets to its high initial pose while tabletop object positions continue seamlessly from the end of the demonstration.
  - **Post-Transition Settling Motion**: Objects are not immediately motionless when `execution` starts; they continue small local adjustments before settling completely.
  - **Occlusion & Post-Release Settling Pose**: Some scenes feature a tall static occluder in front of the workspace blocking the front camera (while the overhead wrist camera views objects and the button behind it). Furthermore, curved/irregular objects may tip over and roll away upon release, altering their resting pose.
- **Potential Failure Modes & Challenges**:
  - **Cross-Phase Discontinuity & Pre-Settling Grasps**: At the `demonstration -> execution` boundary, the arm pose jumps while objects are still settling; because identical objects cannot be re-identified by appearance after extended rearrangement, losing identity across the transition or acting before settling causes missed grasps or wrong-object pickups.
  - **Static Occlusion & Clearance**: When a tall front occluder is present, the front camera alone loses occluded objects and the button during both rearrangement and execution, and approach/retract paths risk colliding with the occluder.
  - **Post-Release Tipping, Rolling & Pose Change**: Curved/irregular objects can tip, bounce, and roll away from their release coordinates with altered orientation; lifting off the table and setting down also introduces brief occlusion and close-proximity identity confusion with neighboring identical objects.
  - **Count Accuracy & Operation Constraints**: Must distinguish grasp misses from genuine pickups, avoid picking non-target objects, avoid over-counting or pressing the finish button before completing the required count, and avoid shallow button presses that fail to register.
- **Relevant Platform Skills**:
  - **Multi-Object Cross-Phase Tracking (`ctx.trackers`)**: For visually identical tabletop volumetric objects, `poliact.tracker` provides an 8-domain, 44-parameter physical tracking kernel with a shared-`SceneCache` multi-species harness (`start`, `start_all`, `tag`, `query`, `query_all`, `history`, `stop`, `stop_all`). Enable `phase_continuity=True` across `demonstration -> execution`, configure and verify `TrackerSpec` ahead of execution on public observations using `spec_json_schema()`, `DOMAIN_GROUPS` (`world`, `manipulation`, `dynamics`, `observation`, etc.), and `stationary_speed_of()`, and refine iteratively from rollout diagnostics. Keep the fixed button separate from the moving objects' `closed` population (localize via `Perception` or isolate in its own session).
