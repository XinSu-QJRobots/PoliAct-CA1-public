# Task Guide Template: <OfficialTaskName>

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `<OfficialTaskName>` (<Suite Name>)
- **Official Public Task Overview & Rules**: <Public task description, stage structure, and any official public rules or deadlines documented in `/sandbox/docs/`; native simulator feedback establishes terminal outcome.>
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_<OfficialTaskName>.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/<OfficialTaskName>/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/<OfficialTaskName>/` (entrypoint `policies/<OfficialTaskName>/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - <Objective description of scene layout, phase flow, objects, and visual/physical signals directly observable in public TRAIN demonstrations>
- **Potential Failure Modes & Challenges**:
  - <Objective physical, observational, and temporal challenges visible from public rules and public demonstrations—do not prescribe rigid solutions or leak undocumented thresholds>
- **Relevant Platform Skills** (optional):
  - <Concise pointer to matching platform skills—e.g., `ctx.trackers` (8-domain 44-parameter core + multi-species shared-`SceneCache` harness `start`/`start_all`/`tag`/`query`/`query_all`/`history`/`stop`/`stop_all`, tuned ahead on public observations and refined iteratively) or `poliact.perception` / `poliact.control` / `Judgment`>
