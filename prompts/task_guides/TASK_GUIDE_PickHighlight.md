# Task Guide: PickHighlight

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `PickHighlight` (Reference / Object Memory suite)
- **Official Public Task Overview & Rules**: Begins directly in `execution` (no demonstration video). Per `robomme_plus/README.md`, this task extends remembering highlighted target objects with more objects, shorter cues, and more rearrangement. **Official Public Rule**: avoid wrong-object pickups through the final button press. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_PickHighlight.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/PickHighlight/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/PickHighlight/` (entrypoint `policies/PickHighlight/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - Starts directly in `execution` with over a dozen visually similar blocks on the tabletop (nearly identical in appearance within each episode, preventing color-only discrimination) plus one fixed white-base gray-cap button.
  - **Highlight-to-Motion Ordering**: Step 0 has no highlight. Highlight cues (a white disc/ring on the tabletop around the base of each target block) appear **only before blocks begin moving on their own**; once highlighting ends, tabletop blocks start rearranging automatically even before the button is pressed.
  - **Intermittent Subset Re-Motion**: After the initial rearrangement finishes, subsets of tabletop blocks can still execute additional local moves later during execution.
  - Highlight rings around adjacent target blocks frequently overlap into merged blobs, and some blocks sit immediately next to the button.
- **Potential Failure Modes & Challenges**:
  - **Missing or Truncating the Highlight Window**: Highlights occur strictly prior to initial motion; moving the arm too early (occluding the front view) or ending observation prematurely risks missing target cues.
  - **White Button Base False Positives & Merged Highlight Blobs**: The button's white base easily triggers naive white-pixel detectors, and overlapping highlight discs of adjacent targets cannot be counted simply as connected components.
  - **Intermittent Subset Motion & Pre-Settling Grasps**: Subsets of blocks can move again after initial rearrangement; acting before settling or relying on stale early snapshots causes missed grasps or wrong-object pickups.
  - **Concurrent State Conservation During Pick-Place**: While lifting and replacing one target block, other remaining tabletop blocks may still move; meanwhile, lifting and setting down a block risks identity confusion or nudging neighboring identical blocks.
  - **Dual Presses on One Button & Dense Pick-Place Violations**: The single fixed button must be pressed at both start and finish, carrying risks of shallow unregistered presses, accidental latch-lockout on the second press, or bumping adjacent blocks. Tightly packed blocks risk point-cloud bleed, micro-yaw slip, and—per official public rules—wrong-object pickup violations.
- **Relevant Platform Skills**:
  - **Multi-Object & Multi-Species Tracking (`ctx.trackers`)**: For the dozen-plus visually similar moving blocks, `poliact.tracker` provides an 8-domain, 44-parameter physical tracking kernel with a shared-`SceneCache` multi-species harness (`start`, `start_all`, `tag`, `query`, `query_all`, `history`, `stop`, `stop_all`). This task has no demonstration phase (`phase_continuity=False`); tune and verify `TrackerSpec` ahead on public observations via `spec_json_schema()`, `DOMAIN_GROUPS` (`world`, `dynamics`, `observation`, `manipulation`, etc.), and `stationary_speed_of()`, and refine iteratively from rollout diagnostics. **Do not mix the static white-base button into the blocks' `closed` population** (localize it via `Perception` or isolate it in its own static session via `start_all`).
