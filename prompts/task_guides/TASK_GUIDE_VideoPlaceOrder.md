# Task Guide: VideoPlaceOrder

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `VideoPlaceOrder` (Reference / Object Memory suite)
- **Official Public Task Overview & Rules**: Includes a demonstration phase (`demonstration`) and an execution phase (`execution`). Per `robomme_plus/README.md`, this task requires recalling and reproducing an ordinal placement target from a longer demonstration with additional target motion. **Official Public Rule**: release the object and retreat upward after placement. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_VideoPlaceOrder.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/VideoPlaceOrder/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/VideoPlaceOrder/` (entrypoint `policies/VideoPlaceOrder/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Two-Phase Flow & Single Placement Completion**: Consists of `demonstration` and `execution` phases. The tabletop holds multiple differently colored cubes, one fixed button, and several visually identical **flat concentric target rings** lying flush on the table surface (virtually zero height relief). Execution requires a single pick-and-place of the instructed colored cube onto the target ring (no button press needed).
  - **Long Demonstrations with Distractor Events**: Demonstrations can be lengthy; alongside the instructed colored cube being placed onto several rings in sequence, demonstrations often interleave button presses, returning cubes to their resting spots on the table, and **entire placement sequences involving distractor-colored cubes**.
  - **Sliding & Swapping Target Rings**: Target rings are not static landmarks—between placements and during a dedicated swap phase near the end of the demonstration, visually identical rings slide and exchange positions on the table.
  - **Static Execution Scene**: Upon entering `execution`, cubes and target rings have settled.
- **Potential Failure Modes & Challenges**:
  - **Flat Target Identity Under Full Occlusion & Swaps**: Target rings are flush with the tabletop with minimal depth relief, become completely occluded when cubes rest on them or the arm passes over, and swap positions during and at the end of the demonstration—making static coordinates invalid.
  - **Ordinal Event Interference**: Interleaved distractor-cube placements, button presses, and returning a cube to its original table spot can be miscounted as genuine placements of the instructed colored cube onto a target ring.
  - **Long Cross-Phase Continuity & Cluttered Placement**: Identity must survive long demonstrations into `execution`; some target rings sit close to the button or other cubes, creating neighbor-collision risks during pick/place, and per official public rules the gripper must release and retreat upward after placement.
- **Relevant Platform Skills**:
  - **Multi-Species Cross-Phase Tracking (`ctx.trackers`)**: The scene contains two physically distinct species—visually identical **flat concentric target rings** and **volumetric colored cubes**—supported natively by `poliact.tracker` (8-domain, 44-parameter physical kernel + shared-`SceneCache` multi-species harness: `start`, `start_all`, `tag`, `query`, `query_all`, `history`, `stop`, `stop_all`). Enable `phase_continuity=True` across `demonstration -> execution`: track the flat rings in a dedicated `planar` session (and optionally pair an independent `volumetric` cube session via `start_all` sharing one zero-copy `SceneCache`; never mix flat rings with volumetric cubes or the fixed button in one `closed` session). Tune and verify `TrackerSpec` ahead on public observations using `spec_json_schema()`, `DOMAIN_GROUPS` (`world`, `geometry`, `dynamics`, `observation`, etc.), and `stationary_speed_of()`, and refine iteratively from rollout diagnostics.
