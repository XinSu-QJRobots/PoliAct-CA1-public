# Task Guide: VideoUnmask

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `VideoUnmask` (Permanence / Object Permanence suite)
- **Official Public Task Overview & Rules**: Includes a demonstration phase (`demonstration`) and an execution phase (`execution`). Per `robomme_plus/README.md`, this task extends tracking covered objects with more objects, occluders, and distractors; operate target containers strictly in the instructed order. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_VideoUnmask.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/VideoUnmask/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/VideoUnmask/` (entrypoint `policies/VideoUnmask/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Two-Phase Flow Without Button**: Consists of `demonstration` and `execution` phases with no button in the scene. During `demonstration`, the arm holds a **relatively low static hover** (giving the wrist camera a narrow FOV that clips outer regions of the table); on `execution` frame 0, the arm moves up to a panoramic overhead vantage where the wrist view covers nearly the entire container cluster. Execution lifts target containers in the instructed color order (a color may map to one or multiple containers; earlier targets are lifted and replaced, and lifting the final target completes the task).
  - **Multi-Batch Reveal & In-Place Covering**: Frame 0 of `demonstration` starts empty of cubes and covers; colored cubes then appear in multiple staggered batches (3–5 batches in public demos), each remaining visible for a stretch before being covered in place by visually identical opaque containers. Alongside target colors (red, green, blue), distractors include orange, yellow, purple, black, and light gray/white cubes visually close to cover color.
  - **Static Covers & Stepped Hood Geometry**: All covers remain completely static once dropped (no sliding swaps), reaching roughly a dozen or more densely packed containers in high-density episodes. Each cover is a **two-tier stepped inverted square hood** (a wider hollow lower body topped by a narrower centered square grasp boss) at arbitrary horizontal yaw angles.
  - **Dual Tall Static Pillars & Dynamic Intermittent Light-Ring Projections**: Some scenes place two tall static gray occluding pillars in front of the workspace that completely block front-camera views of cubes and covers behind them. Public demos also exhibit **dynamic, intermittent lighting and drifting high-contrast concentric light-ring projections**, alternating between dim/dark scenes (where covers appear medium-dark gray) and bright warm-yellow/white concentric rings sweeping across the tabletop, pillars, and cover tops.
- **Potential Failure Modes & Challenges**:
  - **Hard Dual-View Blind Spots Across Staggered Batches**: During `demonstration`, the low wrist camera crops outer cubes while the tall front pillars hide entire batches behind them from the front view; relying on a single camera or sparse sampling risks missing batches and losing target counts or identities.
  - **Dynamic Light-Ring Projections, Luminance Swings & Near-Color Distractors**: Intermittent warm-colored concentric ring projections and global brightness shifts stripe cover tops, shift cover luminance dramatically, and cast yellow/orange tabletop spots easily confused with yellow/orange cubes; combined with near-color and light-gray/white distractors, purely RGB- or fixed-brightness-based segmentation degrades sharply.
  - **Stepped Square Cover Geometry, Dense Clusters & Dual-Pillar Clearance**:
    - Descending too low strikes the wide lower cover shoulder, tipping or sliding the cover; the square top boss has arbitrary yaw and slips if jaws are misaligned.
    - Dense clusters packed right against two tall pillars create front-view silhouette merging, pillar/neighbor point-cloud bleed, low-altitude transit collisions, neighbor bumps, and vantage drift.
  - **Multi-Target Order, Record Isolation & Step Budget**: Lifting multiple targets per color (up to 5 targets and ~800 execution steps in public demos) strains the step budget under conservative pacing; cubes revealed during earlier execution lifts must not corrupt the demonstration identity record.
- **Relevant Platform Skills**:
  - **RGB-D Perception, Geometry & Manipulation (`poliact.perception`, `poliact.control`, `Judgment`)**: `Perception` (`estimate_support`, `top_surface_anchor`, `detect`, `fuse`) and `geometry` (`backproject`, `top_rectangle_yaw`) support lighting-robust dual-view 3D registration and stepped-boss alignment; `lift_return`, `inspect_workspace`, and `Judgment` support multi-target lift-and-replace, vantage recovery, and post-action verification.
