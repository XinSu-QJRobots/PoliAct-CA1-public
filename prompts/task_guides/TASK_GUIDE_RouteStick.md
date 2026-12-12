# Task Guide: RouteStick

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `RouteStick` (Imitation / Action Imitation Memory suite)
- **Official Public Task Overview & Rules**: Includes a demonstration phase (`demonstration`) and an execution phase (`execution`) with a rigid drawing stick mounted to the 7-DOF arm. Per `robomme_plus/README.md`, this task reproduces a drawn route across more complex paths and varied tool/obstacle layouts. **Official Public Rule**: **prolonged gaps in valid drawing fail**. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_RouteStick.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/RouteStick/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/RouteStick/` (entrypoint `policies/RouteStick/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Two-Phase Flow & Obstacle-Pillar / Reference-Dot Row**: Consists of `demonstration` and `execution` phases (public demos span 1129–1500 steps). A rigid drawing stick is mounted on the end-effector; a row of vertical rectangular obstacle pillars of varying colors and heights stands along an axis on the tabletop, with flat gray-white concentric reference circles placed between and at both ends of the pillars (turning red on contact with a white dashed trail; **earlier activated nodes and trail segments fade back out as drawing advances**).
  - **Curved Obstacle-Avoiding Arcs & Reversals**: Demonstrated routes are not straight chords connecting dots—they weave in smooth curved arcs around the front or back of specific pillars and frequently loop back around pillars in multi-segment reversals.
  - **Cross-Phase Layout & Tool Variations with Tight Pillar Clearance**: Comparing `demonstration` and `execution` frame 0, the row of pillars and dots may stay fixed or shift and rotate on the tabletop, while stick length and mounting tilt can also change across phases—requiring pronounced wrist posture adjustments to weave around tall pillars (execution can span 704–1066 steps, over twice demonstration length).
  - **Clean Overhead Vantage vs. Close Pillar Proximity**: At initial overhead hover, the stick stands clear above all pillar tops; once descended to draw, tall pillars sit immediately adjacent to the stick shaft and fill large portions of the close wrist view.
- **Potential Failure Modes & Challenges**:
  - **Replacing Curved Routes with Straight Chords or Incomplete Temporal Parsing**: Connecting activated dots with straight segments drives directly through pillars or passes on the wrong side; because red dot highlights and white trails fade as drawing progresses, sparse sampling or inspecting only the final frame loses full curved-arc and reversal topology.
  - **Pillar Point-Cloud Interference During Low-Altitude Stick Calibration**: When stick length or mounting angle changes across phases, fitting the stick at low altitude near tall pillars contaminates the wrist observation window with pillar geometry and biases the estimated stick axis or tip.
  - **Initial Contact, Drawing Continuity & Tight Inter-Pillar Collisions**: Failing to confirm initial valid contact, or lifting/stalling while switching between pillars, risks violating the official rule against prolonged gaps in valid drawing; high-curvature arcs close to tall pillars create risks of stick or wrist collisions and IK discontinuity.
  - **Cross-Phase Alignment & Scale Boundaries**: Registering the pillar/dot row from `demonstration` to `execution` carries 180-degree flip ambiguity if symmetry is unresolved, and erroneously applying 2D planar scale to tool length or vertical contact height causes loss of surface contact.
- **Relevant Platform Skills**:
  - **Tool Frame Calibration, Planar Registration & Continuous Servoing (`poliact.perception.tool_frame`, `poliact.perception`, `poliact.control`)**: `tool_frame` (`cylinder_frame`, `observe_tool_frame`, `observed_tool_axis`, `planar_similarity`, `transfer_contact_frame`, `timed_path_targets`) and `Perception` support overhead stick calibration, two-phase obstacle/dot row registration, and full curved-path contact transfer; `joint_servo`, `follow_path`, and `enable_motion_recovery` support continuous inter-pillar tracking and recovery.
