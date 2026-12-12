# Task Guide: VideoPlaceButton

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `VideoPlaceButton` (Reference / Object Memory suite)
- **Official Public Task Overview & Rules**: Includes a demonstration phase (`demonstration`) and an execution phase (`execution`). Per `robomme_plus/README.md`, this task requires placing the specified object onto the target determined relative to a button-press temporal anchor in the demonstration, with added target and scene variations. **Official Public Rule**: release the object and retreat upward after placement. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_VideoPlaceButton.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/VideoPlaceButton/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/VideoPlaceButton/` (entrypoint `policies/VideoPlaceButton/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Two-Phase Flow & Temporal-Anchor Semantics**: Consists of `demonstration` and `execution` phases. The tabletop holds multiple differently colored cubes, one fixed button, and several visually identical **flat concentric target rings** flush on the table surface (virtually zero height relief). Rather than absolute ordinal counting, the task uses the **demonstrated button-press event** as a temporal anchor to identify the target ring where the specified colored cube is placed relative to that event. Execution requires a single pick-and-place (no button press needed).
  - **Interleaved Multi-Cube Distractors**: Before and after the button press in the demonstration, multiple differently colored cubes may be moved and placed onto rings in interleaved fashion, before finally being returned to their original table positions.
  - **Sliding & Swapping Target Rings**: Visually identical flat target rings slide and swap positions during the demonstration and in a swap phase near the end.
  - **Static Execution Scene**: Upon entering `execution`, cubes and target rings have settled.
- **Potential Failure Modes & Challenges**:
  - **Button-Anchor Misdetection & Distractor Confusion**: Multiple colored cubes are placed on rings and returned to their original spots before and after the button press; misidentifying the button-press timestamp or confusing distractor-cube placements or return-to-origin motions with genuine target-ring placements selects the wrong ring.
  - **Flat Target Identity Under Full Occlusion & Swaps**: Target rings are flush with the tabletop with minimal depth relief, become completely occluded by placed cubes and the moving arm, and swap positions during and at the end of the demonstration—making static coordinates invalid.
  - **Long Cross-Phase Continuity & Cluttered Placement**: Identity must survive long demonstrations into `execution`; placement must avoid colliding with adjacent cubes and the button, and per official public rules the gripper must release and retreat upward after placement.
- **Relevant Platform Skills**:
  - **Multi-Species Cross-Phase Tracking (`ctx.trackers`)**: The scene contains two physically distinct species—visually identical **flat concentric target rings** and **volumetric colored cubes**—supported natively by `poliact.tracker` (8-domain, 44-parameter physical kernel + shared-`SceneCache` multi-species harness: `start`, `start_all`, `tag`, `query`, `query_all`, `history`, `stop`, `stop_all`). Enable `phase_continuity=True` across `demonstration -> execution`: track the flat rings in a dedicated `planar` session (and optionally pair an independent `volumetric` cube session via `start_all` sharing one zero-copy `SceneCache`; never mix flat rings with volumetric cubes or the fixed button in one `closed` session). Tune and verify `TrackerSpec` ahead on public observations using `spec_json_schema()`, `DOMAIN_GROUPS` (`world`, `geometry`, `dynamics`, `observation`, etc.), and `stationary_speed_of()`, and refine iteratively from rollout diagnostics.
