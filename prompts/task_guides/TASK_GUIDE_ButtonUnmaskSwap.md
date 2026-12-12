# Task Guide: ButtonUnmaskSwap

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `ButtonUnmaskSwap` (Permanence / Object Permanence suite)
- **Official Public Task Overview & Rules**: Begins directly in `execution` (no demonstration video). Per `robomme_plus/README.md` and `PUBLIC_RULES.md`, this task extends unmasking and tracking objects under moving containers with richer motion and occlusion. **Official Public Rule**: both required button presses must register before grasping containers and meet the early press deadline (`PUBLIC_RULES.md`: must register before control step **180**, last allowed press step **179**; the separate 480-step motion limit is not the press deadline). Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_ButtonUnmaskSwap.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/ButtonUnmaskSwap/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/ButtonUnmaskSwap/` (entrypoint `policies/ButtonUnmaskSwap/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Direct Execution & Dual-Button Prerequisite**: Runs entirely in `execution` with no demonstration video. Two fixed buttons sit near the top of the workspace; instructions require pressing each button once before lifting target containers in the specified color order (earlier targets are lifted and replaced; lifting the final target completes the task; distractor containers hide non-target colors).
  - **Brief Initial Reveal & Automatic Covering/Rearrangement**: All colored cubes are visible on frame 0; very shortly afterward, visually identical covers automatically drop over all cubes and immediately begin continuous sliding rearrangement (without waiting for button presses, and pressing the buttons does not uncover them again).
  - **Stepped Cover Geometry**: Each cover is a **two-tier stepped inverted square hood**—a wider hollow lower body over the cube topped by a narrower centered square grasp boss—at arbitrary horizontal yaw angles.
  - **Concurrent Rearrangement & Dynamic Moving Baffle**: Containers continue sliding and intersecting throughout the dual-button pressing phase and afterward (some scenes also exhibit ongoing or intermittent container motion during the lifting phase). Some scenes contain a **tall horizontally reciprocating occluding baffle** in front of the workspace that periodically blocks front-camera views of cubes and containers, while the initial high wrist view sees behind the baffle.
- **Potential Failure Modes & Challenges**:
  - **Very Brief Initial Reveal & Dual-View Blind Spots**: Cubes are exposed only briefly at episode start and are never re-revealed by button presses; relying solely on the front view misses cubes behind the baffle, and moving the arm too early can occlude initial observation, permanently losing color bindings.
  - **Dual-Button Deadline Under Concurrent Motion & Occlusion**: Both independent buttons must register before control step 180 (last allowed step 179). Descending to press buttons narrows the wrist view and partially blocks the front view while containers and the dynamic baffle keep moving—creating risks of shallow unregistered presses, duplicate presses on the same button, low-altitude collisions with passing containers, and tracking discontinuities.
  - **Dynamic Occlusion & Non-Stationary Motion**: Rearrangement spans before and after button presses, with possible continued or intermittent motion during lifting, while the moving baffle creates time-varying occlusion and obstacle constraints.
  - **Stepped Square Cover Geometry & Tight Clustering**:
    - Descending too low strikes the wide lower cover shoulder, tipping or sliding it; the square top boss has arbitrary yaw and slips if jaws are misaligned.
    - Dense clustering causes front-view silhouette merging, and vertical lifting/replacing risks bumping neighbors or catching the rim on the cube beneath.
  - **Prerequisite Order & Multi-Step State Conservation**: Both buttons must genuinely register before lifting, and color ordering plus singular/plural scope must be respected; while lifting earlier containers, remaining containers may still move and must not lose identity.
- **Relevant Platform Skills**:
  - **Multi-Object & Multi-Species Tracking (`ctx.trackers`)**: For visually identical moving covers after drop, `poliact.tracker` provides an 8-domain, 44-parameter physical tracking kernel with a shared-`SceneCache` multi-species harness (`start`, `start_all`, `tag`, `query`, `query_all`, `history`, `stop`, `stop_all`). This task has no demonstration phase (`phase_continuity=False`); tune and verify `TrackerSpec` ahead on public observations via `spec_json_schema()`, `DOMAIN_GROUPS` (`world`, `geometry`, `dynamics`, `observation`, `manipulation`, etc.), and `stationary_speed_of()`, and refine iteratively from rollout diagnostics. Keep fixed buttons and any dynamic occluding baffle separate from the containers' `closed` population (localize buttons via `Perception` or isolate distinct species via `start_all`).
