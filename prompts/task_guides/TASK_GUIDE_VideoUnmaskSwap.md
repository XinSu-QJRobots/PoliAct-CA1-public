# Task Guide: VideoUnmaskSwap

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `VideoUnmaskSwap` (Permanence / Object Permanence suite)
- **Official Public Task Overview & Rules**: Includes a demonstration phase (`demonstration`) and an execution phase (`execution`). Per `robomme_plus/README.md`, this task extends tracking objects hidden under moving covers with more complex motions and occlusion; follow the current episode's natural-language instruction to operate target containers in order, with native environment feedback establishing terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_VideoUnmaskSwap.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/VideoUnmaskSwap/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/VideoUnmaskSwap/` (entrypoint `policies/VideoUnmaskSwap/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Two-Phase Flow & Button-Free Completion**: Consists of `demonstration` and `execution` phases with no buttons. Instructions specify a strict color lifting order, where a color category may correspond to one or multiple target containers alongside distractor containers hiding non-target colors. Earlier target containers must be lifted to reveal their contents and placed back; lifting the final target container completes the task.
  - **Brief Reveal, Sudden Covering & Stepped Cover Geometry**: The first demonstration frame is empty, followed by a brief static reveal of colored cubes before visually identical covers suddenly drop over them and immediately begin prolonged continuous sliding rearrangement (while the arm hovers overhead). Each cover is a **two-tier stepped inverted square hood**—a wider hollow lower body over the cube topped by a narrower centered square grasp boss—oriented at arbitrary horizontal yaw angles.
  - **Complementary Dual-View Visibility**: Some scenes include a tall static occluder blocking part of the front camera during both reveal and rearrangement, while peripheral cubes may lie outside the wrist camera field of view; no single camera guarantees complete visibility of all revealed colors.
  - **Substantial Post-Transition Motion**: Upon entering `execution`, the arm resets overhead while covers continue sliding noticeably and clustering closer together before coming to rest.
- **Potential Failure Modes & Challenges**:
  - **Empty Initial Frame & Single-View Blind Spots**: Frame 0 has no objects and the reveal window is brief; relying only on the front camera misses cubes behind an occluder, while relying only on the wrist camera misses peripheral cubes, permanently losing color bindings once covered.
  - **Cross-Phase Discontinuity & Pre-Settling Grasps**: Covers continue moving and clustering at the start of `execution`; losing identity across the phase boundary or grasping before settling leads to misses or wrong-container pickups.
  - **Stepped Square Cover Geometry & Tight Clustering**:
    - Because the cover is narrower on top and wider below, descending too low strikes the wide lower shoulder, tipping or sliding the cover; the top grasp boss is square with arbitrary yaw, so misaligned jaws slip easily.
    - Tight post-settling spacing causes front-view silhouette merging among identical covers, and lifting/replacing risks bumping neighbors or catching the cover rim on the cube beneath.
  - **Static Occlusion & Clearance**: Tall static occluders blind single-view observation and constrain collision-free approach/retract paths.
  - **Order Constraints & Multi-Step State Conservation**: Must respect color ordering and singular/plural scope without wrong-order lifts or skips; lifting and replacing earlier containers risks nudging neighbors or confusing remaining identities.
- **Relevant Platform Skills**:
  - **Multi-Object Cross-Phase Tracking (`ctx.trackers`)**: For visually identical moving covers after drop, `poliact.tracker` provides an 8-domain, 44-parameter physical tracking kernel with a shared-`SceneCache` multi-species harness (`start`, `start_all`, `tag`, `query`, `query_all`, `history`, `stop`, `stop_all`). Enable `phase_continuity=True` across `demonstration -> execution`, tune and verify `TrackerSpec` ahead on public observations via `spec_json_schema()`, `DOMAIN_GROUPS` (`world`, `geometry`, `dynamics`, `observation`, `manipulation`, etc.), and `stationary_speed_of()`, and refine iteratively from rollout diagnostics. Keep static occluders excluded from the covers' `closed` population.
