# Task Guide: StopCube

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `StopCube` (Counting / Temporal Memory suite)
- **Official Public Task Overview & Rules**: Begins directly in `execution` (no demonstration video). Per `robomme_plus/README.md`, this task extends stopping a moving object at an instructed pass count with longer sequences and more varied motion patterns; press the button when the cube reaches the target for the instructed ordinal pass $K$. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_StopCube.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/StopCube/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/StopCube/` (entrypoint `policies/StopCube/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Direct Execution & Very Short Reaction Window**: Runs entirely in `execution` with no demonstration video. The cube moves continuously from frame 0 and repeatedly crosses the target marker; public demos ask to stop on the 5th or 9th pass, spanning as few as 83 frames total—with the first 1–2 passes already occurring while the arm is still moving from its initial pose toward the button.
  - **Multi-Directional 2D Trajectories**: The cube does not merely oscillate along a single fixed 1D line; public demos show the cube crossing the target ring from multiple varying 2D directions and angles across the tabletop.
  - **Variable Low-Contrast Color Pairings & Specular Glare**: The tabletop holds one moving cube, one flat concentric target ring, and one fixed button. Cube colors (e.g., beige/tan, pink, blue-purple) and ring colors (e.g., purple-white, blue-white) vary across episodes—including beige cubes close in hue to wood grain and pink cubes close in hue to a purple-white target ring—and some scenes exhibit bright specular light patches across the table.
  - **Hover Staging & Front-View-Dominated Observation**: In public demos, the arm immediately moves to a close hover above the button; once staged, the wrist view covers only the button close-up, leaving continuous observation of cube motion and pass counting entirely to the front camera until a rapid downward press as the $K$-th pass arrives.
- **Potential Failure Modes & Challenges**:
  - **Staging Latency, Accidental Early Presses & Missed Initial Passes**: Waiting until pass $K$ approaches to move toward the button takes far longer than the target crossing window, whereas hovering too low risks accidental early trigger or arm occlusion of the front view; waiting until staging finishes before counting misses the earliest 1–2 passes.
  - **Pass Double-Counting & High-Speed Skipping**: Simple single-frame distance thresholds double-count when the cube slows, reverses, or jitters near the target edge, yet miss a pass entirely when a fast-moving cube straddles the target center between consecutive frames.
  - **Actuation Lead Time & Non-Stationary 2D Prediction**: Descending from hover to genuine button activation incurs a non-trivial physical response delay; because trajectories can be multi-directional, non-uniform, turning, or pausing, static open-loop period countdowns trigger too early or too late.
  - **Low-Contrast Appearance Segmentation**: Beige cubes over wood grain and pink cubes directly overlapping purple-white target rings—combined with specular tabletop glare—degrade purely RGB-based cube tracking and center estimation.
- **Relevant Platform Skills**:
  - **RGB-D Perception, Motion Modeling & Fast Contact Control (`poliact.perception`, `poliact.control`, `ctx.trackers`)**: `Perception` (`estimate_support`, `detect`) supports color-agnostic 3D localization of the button, flat ring, and moving cube; `MotionModel` (and optional `ctx.trackers`) supports trajectory estimation and arrival-time prediction; `stage_contact` and `press_contact` support compact hover staging and rapid single-shot actuation.
