# Task Guide: ButtonUnmask

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `ButtonUnmask` (Permanence / Object Permanence suite)
- **Official Public Task Overview & Rules**: Begins directly in `execution` (no demonstration video). Per `robomme_plus/README.md` and `PUBLIC_RULES.md`, this task extends pressing a button to reveal and track covered objects with more objects, occluders, and distractors; press the button first and then operate target containers strictly in the instructed order. **Official Public Rule**: the button press must meet the early press deadline (`PUBLIC_RULES.md`: must register before control step **90**, last allowed press step **89**). Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_ButtonUnmask.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents, including `PUBLIC_RULES.md`)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/ButtonUnmask/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/ButtonUnmask/` (entrypoint `policies/ButtonUnmask/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Direct Execution & Early Single-Button Prerequisite**: Runs entirely in `execution` with no demonstration video. Frame 0 shows only the fixed button (and, in some scenes, a tall static gray occluding pillar in front of the workspace) before cubes and covers appear. The button sits near the center/back of the eventual container cluster, and button base color varies across scenes (e.g., light-colored or dark blue).
  - **Variable Staggered Reveal & Covering Batches (Extending Past Button Press)**: Colored cubes appear in multiple staggered batches (2 or 3 batches in public demos), each remaining visible for a stretch before being covered in place by visually identical opaque containers. Batches span before, during, and even after the button press, and pressing the button does not re-uncover previously covered cubes.
  - **Static Stepped Covers & Confusable Distractor Colors**: Covers remain completely static once dropped (no sliding swaps), potentially forming a dense cluster of over a dozen containers surrounding the button and pillar. Each cover is a **two-tier stepped inverted square hood** (a wider hollow lower body topped by a narrower centered square grasp boss) at arbitrary horizontal yaw angles. Alongside target colors (red, green, blue), distractor cubes include orange, yellow, purple, black, and light gray/white cubes visually close to the white covers.
  - **Static Pillar Blind Spots & Dual-View Complementarity**: When a tall static gray occluding pillar stands in front of the workspace, some target cubes and covers sit directly behind it—nearly invisible in the front view and observable only from an elevated wrist view—whereas descending to press the button narrows the wrist view to a button close-up and partially blocks the front view with the arm.
- **Potential Failure Modes & Challenges**:
  - **Early Button Deadline & Post-Press Observation Blind Spots**: The button press must genuinely register before control step 90 (last allowed step 89) without shallow unregistered contact or duplicate presses. Lingering low over the button or starting container lifts prematurely leaves the wrist FOV narrowed and the front view arm-occluded, risking permanently missing post-press reveal batches (especially behind the occluding pillar).
  - **Single-View Blind Spots & Near-Color Distractors**: Some batches are visible cleanly in only one camera (behind the pillar in wrist view; peripheral batches in front view during low button press), risking incomplete bindings; orange/yellow near red and white/light-gray near cover color can cause color misclassification.
  - **Stepped Square Cover Geometry, Clutter & Pillar Clearance**:
    - Descending too low strikes the wide lower cover shoulder, tipping or sliding the cover; the square top boss has arbitrary yaw and slips if jaws are misaligned.
    - Tight clustering around the button and immediately behind the tall pillar creates front-view silhouette merging, low-altitude pillar-collision risks, neighbor bumps during lift-and-replace, and vantage drift.
  - **Order, Multi-Target Scope, Record Isolation & Step Budget**: Instructions specify color order and singular/plural scope (including lifting multiple targets of the same color), nearly doubling step consumption in dense episodes; cubes uncovered during earlier execution lifts must not corrupt the locked color-identity record.
- **Relevant Platform Skills**:
  - **RGB-D Perception, Geometry & Manipulation (`poliact.perception`, `poliact.control`, `Judgment`)**: `Perception` (`estimate_support`, `top_surface_anchor`, `detect`, `fuse`) and `geometry` (`backproject`, `top_rectangle_yaw`) support dual-view 3D localization and stepped-boss alignment; `press_contact` (supporting `deadline_step`), `inspect_workspace`, `lift_return`, and `Judgment` support bounded pressing, repeatable vantage recovery, and post-action verification.
