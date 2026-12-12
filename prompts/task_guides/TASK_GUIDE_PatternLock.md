# Task Guide: PatternLock

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `PatternLock` (Imitation / Action Imitation Memory suite)
- **Official Public Task Overview & Rules**: Includes a demonstration phase (`demonstration`) and an execution phase (`execution`) with a rigid drawing stick mounted to the 7-DOF arm. Per `robomme_plus/README.md`, this task reproduces a drawn pattern across more complex patterns and varied tool/target geometry. **Official Public Rule**: **keep the stick near vertical; prolonged gaps in valid drawing fail**. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_PatternLock.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/PatternLock/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/PatternLock/` (entrypoint `policies/PatternLock/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Two-Phase Flow & 7-DOF Drawing Stick**: Consists of `demonstration` and `execution` phases (public demos span 367–1443 steps). A rigid drawing stick is mounted on the end-effector over a regular tabletop grid of flat raised circular dots (gray-white when inactive, turning red on tip contact with a white dashed trail along the active segment; **as drawing advances, earlier activated dots and trail segments fade back out**, so the final demonstration frame retains only the ending state).
  - **Cross-Phase Board Translation, Rotation & Scaling**: Comparing `demonstration` and `execution` frame 0, the entire dot grid may remain unchanged or undergo substantial **2D translation, rotation, and grid-spacing scaling**.
  - **Cross-Phase Stick Length & Mounting Tilt Changes**: Execution stick length and mounting angle relative to the wrist vary independently of `demonstration` (public demos exhibit shorter sticks and noticeably tilted mounts; under a tilted mount, the wrist tilts sharply during execution to keep the **physical stick axis near vertical**, causing the wrist camera to view the table at a steep oblique angle).
  - **Specular Metallic Tabletop & Bright Glare Spots**: Public demos include brushed gray-white metallic surfaces with bright circular specular glare spots that sharply reduce RGB contrast of inactive dots under the glare.
- **Potential Failure Modes & Challenges**:
  - **TCP Orientation vs. Physical Stick Axis Mismatch**: When stick length or mounting tilt changes across phases, robot TCP orientation and height diverge from the physical stick axis and working tip; reusing demonstration TCP orientation or height causes excessive stick tilt, loss of surface contact, or excessive downward force.
  - **Specular Glare, Grid Symmetry Ambiguity & Scale Boundary**: Metallic glare degrades pure RGB dot segmentation; regular square grids possess 90-degree rotational symmetry that creates board-registration ambiguity; applying 2D board scale to tool length or vertical contact height causes contact failure.
  - **Temporal Pattern Reconstruction & Drawing Continuity**: Because red highlights and white trails fade as drawing progresses, sparse sampling or inspecting only the final demonstration frame misses pattern order, dwell/pass-through cadence, and retraced segments; failing to confirm initial valid contact or lifting/stalling mid-pattern risks violating the official rule against prolonged gaps in valid drawing.
  - **Joint Continuity & End-of-Path Drift Under Large Tilt Compensation**: Compensating a heavily tilted stick requires steep wrist postures where approaching joint limits or IK branch flips can violate stick verticality or cause tip height drift.
- **Relevant Platform Skills**:
  - **Tool Frame Calibration, Planar Similarity & Continuous Servoing (`poliact.perception.tool_frame`, `poliact.perception`, `poliact.control`)**: `tool_frame` (`cylinder_frame`, `observe_tool_frame`, `observed_tool_axis`, `planar_similarity`, `transfer_contact_frame`, `timed_path_targets`) and `Perception` support two-phase grid detection, stick axis/tip calibration, and cross-phase contact-frame transfer; `joint_servo`, `follow_path`, and `enable_motion_recovery` support continuous surface tracking and recovery.
