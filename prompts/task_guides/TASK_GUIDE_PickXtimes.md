# Task Guide: PickXtimes

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `PickXtimes` (Counting / Temporal Memory suite)
- **Official Public Task Overview & Rules**: Begins directly in `execution` (no demonstration video). Per `robomme_plus/README.md`, this task extends repeated pick-and-place cycles with more repetitions and moving targets. **Official Public Rule**: release the object and retreat upward after placement. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_PickXtimes.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/PickXtimes/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/PickXtimes/` (entrypoint `policies/PickXtimes/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Direct Execution & Long High-Repetition Horizon**: Runs entirely in `execution` with no demonstration video; public demos require repeating pick-and-place **6–8 times** on the instructed colored cube before pressing the fixed stop button, spanning 1177–1838 steps.
  - **Variable Tabletop Textures, Flush Target Ring & Low-Contrast Button**: The tabletop holds the target cube, distractor cubes (red, blue, yellow, etc.), one virtually flush concentric target ring, and one fixed stop button. Tabletop appearance varies sharply across scenes (e.g., wood grain vs. light-gray marble covered in dark/light wavy veins, where the light-colored button base has low contrast against the surface, and distractor cubes can sit immediately beside the button).
  - **Static vs. Moving Target Ring & Explicit Release Retreat**: The target ring stays static in some episodes, while in others it moves continuously or repeatedly across the tabletop from the start and across pick-and-place cycles. After each placement on the target ring, the gripper visibly opens to release the cube and retreats upward before re-grasping the same cube for the next cycle.
- **Potential Failure Modes & Challenges**:
  - **Textured Backgrounds & Flush/Moving Target Localization**: The target ring is virtually flush with the table and may relocate throughout execution; combined with heavily veined marble surfaces, static coordinates or naive 2D color/texture segmentation risk false detections, inner-ring bias, or stale target centers, and low-contrast surfaces make button/edge localization harder.
  - **Close-Range Held-Cube Occlusion During Placement**: As the arm lowers the held cube toward the target ring, the cube itself occludes much of the target ring in the close wrist view; if the target shifts during descent or alignment drifts off the full outer ring, placement misses the valid target region.
  - **Strict Cycle Counting & Release-Retreat Rule**: Every cycle must genuinely lift, place onto the current target, release, and retreat upward; failing to retreat cleanly, skipping release verification, or miscounting under occlusion leads to under- or over-counting and premature/late stop-button presses.
  - **Step-Budget Pressure Across Many Repetitions**: Completing 6–8+ full pick-place-retreat cycles consumes substantial steps; inefficient transit paths, unnecessary resets, or repeated retries risk exhausting the step budget before the final empty-hand button press.
- **Relevant Platform Skills**:
  - **RGB-D Perception, Dynamic Tracking & Manipulation (`poliact.perception`, `poliact.control`, `ctx.trackers`, `Judgment`)**: `Perception` (`estimate_support`, `detect`) supports tabletop localization across textured backgrounds; `MotionModel` (or optional `ctx.trackers` `planar` session) supports continuous tracking and prediction of moving target rings; `grasp`, `place`, `servo_intercept`, `press_contact`, `inspect_workspace`, and `Judgment` (`held`, `released`, `on_target`) support repeated pick-place-retreat cycles and post-action verification.
