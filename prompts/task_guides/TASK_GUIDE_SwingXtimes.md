# Task Guide: SwingXtimes

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `SwingXtimes` (Counting / Temporal Memory suite)
- **Official Public Task Overview & Rules**: Begins directly in `execution` (no demonstration video). Per `robomme_plus/README.md`, this task extends repeated back-and-forth target visits with more repetitions and varied target motion. **Official Public Rule**: **visits count only after target dodges settle**. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_SwingXtimes.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/SwingXtimes/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/SwingXtimes/` (entrypoint `policies/SwingXtimes/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Direct Execution & Direction-Sensitive Back-and-Forth Swings**: Runs entirely in `execution` with no demonstration video. Instructions specify the target cube color, left/right visit order (e.g., right-then-left 6 times or left-then-right 4–5 times), putting down the cube afterward, and pressing the fixed stop button (public demos span 642–1037 steps). Scenes may contain only the single target cube or additional distractor cubes, and button position varies across scenes.
  - **Left/Right Instruction Perspective vs. Front Camera**: In public demos, "left-side target" and "right-side target" match the robot's own left/right frame (and the initial high wrist view's left/right orientation), which is **horizontally mirrored relative to the front-facing camera image**.
  - **Dual Flat Concentric Target Rings & Approach Dodging**: Two flush flat concentric target rings sit on opposite sides of the tabletop (gray-white when inactive, bright red when validly activated). When the arm holds the cube low over a target ring, the ring dodges to a new tabletop position and must settle with the held cube aligned over its new location to complete the visit.
  - **Dim Lighting & Large Moving Colored Spotlights**: Public demos include dim scenes overlaid with large moving red, green, and orange-yellow circular light spots sweeping across the tabletop, robot arm, and target rings; when a red light spot passes across an unactivated gray-white ring, the ring briefly appears pinkish-red in RGB.
- **Potential Failure Modes & Challenges**:
  - **Mirrored Left/Right Semantics & Target Identity Swaps**: Mapping "left/right" directly to front-camera pixel coordinates reverses the entire swing sequence; re-sorting targets by coordinates each frame or relying on red coloration after repeated dodges risks swapping left and right target identities.
  - **Premature Visit Counting Before Dodges Settle & Low-Hover Occlusion**: Passing over an old target coordinate or reversing before the target finishes dodging and settles violates the official rule; hovering low while holding the cube partially occludes the target ring in both wrist and front views, complicating continuous target tracking.
  - **Dual False Positives from Moving Colored Spotlights**: Planar colored light spots projected onto the table mimic colored cubes in pure RGB, and red spotlights crossing gray rings mimic red activated rings—making purely 2D color-based cube localization or visit verification unreliable.
  - **Long-Horizon Grasp Retention & Empty-Hand Finish**: Holding the cube across hundreds to over a thousand steps carries slip and distractor-bump risks; after completing all $N$ round-trip swings, the cube must be safely placed down and released before pressing the stop button (avoiding pressing while holding or dropping the cube on the button).
- **Relevant Platform Skills**:
  - **RGB-D Perception, Planar Target Tracking & Manipulation (`poliact.perception`, `ctx.trackers`, `poliact.control`, `Judgment`)**: `Perception` (`estimate_support`, `detect`) separates 3D volumetric cubes from planar colored light projections; optional `ctx.trackers` (`planar` session) tracks persistent identities and settling speeds of both dodging rings; `grasp`, `place`, `press_contact`, `inspect_workspace`, and `Judgment` (`held`, `released`, `stationary`) support manipulation and post-action verification.
