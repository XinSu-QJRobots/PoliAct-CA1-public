# Task Guide: BinFill

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `BinFill` (Counting / Temporal Memory suite)
- **Official Public Task Overview & Rules**: Begins directly in `execution` (no demonstration video). Per `robomme_plus/README.md`, this task extends collecting cubes with higher difficulty, more objects, and moving scenes; place the instructed colors and quantities of cubes into the bin and finish per the episode's public language instruction. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_BinFill.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/BinFill/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/BinFill/` (entrypoint `policies/BinFill/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Direct Execution & Multi-Color Quotas**: Runs entirely in `execution` with no demonstration video. Instructions require collecting 2–3 specified colors (1–3 cubes each, 4–6 cubes total in public demos; total length 654–1080 steps) into the bin and then pressing the fixed stop button.
  - **Static Dim Tabletop vs. Moving Conveyor Belt**: Some scenes use a dim static wood tabletop with cubes, bin, and button scattered across the surface; others place a striped gray horizontal conveyor belt across the workspace center. **On frame 0 of conveyor episodes, the belt starts completely empty**, and multi-lane streams of cubes subsequently spawn upstream and travel across the workspace while the bin and button sit behind the belt (with variable left/right relative placement across scenes).
  - **Dense Multi-Lane Clutter & Near-Hue Distractors**: Mid-to-late conveyor scenes pack a dozen to ~20 closely spaced cubes across multiple lanes, mixing target colors (red, green, blue) densely with cyan, yellow, orange, and magenta distractors.
  - **Compact Rim & Pure-Black Disposal Bin Cavity**: The bin has a compact square opening with a light wood/gray rim and a pure-black interior cavity; once cubes drop into the bin, they vanish completely from view, making direct visual counting inside the bin impossible.
- **Potential Failure Modes & Challenges**:
  - **Delayed Arrivals & Moving-Target Capture**: Conveyor scenes begin empty of target cubes and stream objects continuously across the workspace; giving up prematurely when no target is initially visible, applying static grasping to moving cubes, or selecting candidates near the downstream exit/FOV edge causes misses or wasted steps.
  - **Dense Neighbor Interference & Near-Hue Confusion**: Tight multi-lane spacing on the conveyor creates adjacent-cube collision risks during grasp descent; cyan (near blue/green) and orange/yellow (near red) under varying or dim lighting increase color-classification ambiguity.
  - **Compact Bin Clearance & Invisible-Interior Quota Accounting**: The small bin opening leaves little margin against off-center or low releases bouncing off the rim onto the table; because dropped cubes disappear completely into the black cavity, decrementing quotas on missed grasps, slips, or rim-bounced drops corrupts the count and causes premature or delayed stop-button presses.
  - **Long-Horizon Step Budget**: Collecting up to 6 cubes and pressing the stop button consumes substantial control steps; slow transit pacing or repeated failed retries risk exhausting the step budget.
- **Relevant Platform Skills**:
  - **Aperture Geometry, Dynamic Tracking & Manipulation (`poliact.perception`, `poliact.control`, `ctx.trackers`, `Judgment`)**: `poliact.perception.aperture` (`aperture`, `rim_geometry`, `rectangular_clearance`) measures bin rims and drop clearance; `MotionModel` (or optional `ctx.trackers`) supports static/conveyor-stream velocity and trajectory tracking; `grasp`, `servo_intercept`, `place`, `press_contact`, `inspect_workspace`, and `Judgment` (`held`, `released`) support capture, placement, and causal event verification.
