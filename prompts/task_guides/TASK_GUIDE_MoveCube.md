# Task Guide: MoveCube

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `MoveCube` (Imitation / Action Imitation Memory suite)
- **Official Public Task Overview & Rules**: Includes a demonstration phase (`demonstration`) and an execution phase (`execution`). Per `robomme_plus/README.md`, this task requires reproducing the demonstrated manipulation method across a broader range of methods and execution conditions. **Official Public Rule**: **use the demonstrated tool and method**; ball and cue methods allow **two trials** (a second trial resets the scene and step limit automatically), while all other methods allow **one trial**. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_MoveCube.h5` (5 public episodes covering 5 distinct tool/method classes; zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/MoveCube/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/MoveCube/` (entrypoint `policies/MoveCube/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Two-Phase Flow & Five Distinct Tool/Method Classes Coexisting with Distractors**: Consists of `demonstration` and `execution` phases (public demos span 687–2273 steps). The 5 public demos showcase 5 distinct tabletop interaction methods, with multiple unused distractor props present simultaneously:
    1. **U-Shaped Frame Hook (`ep 0`)**: teal-green handle + white shaft + open rectangular U-frame head; hooks around the target cube to pull/guide it along the table onto the target ring.
    2. **Sphere-Tipped Push Stick (`ep 1`)**: teal-green handle + white shaft + spherical ball tip; pushes the target cube incrementally across the table onto the target ring.
    3. **Scoop / Tray (`ep 2`)**: teal-green handle + white shaft + walled square scoop head; scoops the target cube into the tray, **lifts and carries it through the air** over the target ring, and tilts to pour it onto the target.
    4. **Ramp + Ball (`ep 3`)**: grasps the yellow ball and releases it at the top of the blue-and-white striped ramp so the rolling ball strikes the cube into the target ring.
    5. **Rail-Guided Cue Stick (`ep 4`)**: wooden cue rod mounted inside an elevated dark-gray rail/guide block; grasps the cue shaft and drives it along the rail to **strike the target cube directly** onto the target ring.
  - **Large Cross-Phase Rearrangement & Changing Distractor Prop Sets**: Between `demonstration` and `execution` frame 0, the target cube, target ring, ramp, ball, and all tools undergo large shifts in tabletop position and orientation, and the set of distractor props present on the table also changes between phases.
  - **Identical Long-Tool Handles & Wrist FOV Cutoff**: The U-frame hook, sphere-tipped push stick, and scoop share identical teal-green handles and white shafts, differing only at their distal working heads; once grasping the longer U-hook or push stick, the distal head and target cube fall outside the close wrist camera FOV, leaving interaction visible only in the front view.
- **Potential Failure Modes & Challenges**:
  - **Method Misclassification & Execution Tool Mismatch**: Identical handles/shafts across three long tools combined with cross-phase rearrangement and swapped distractor sets create high risk of misidentifying the demonstrated method or grasping the wrong tool; per official rules, substituting another tool or bare-hand grasping fails.
  - **Handle Grasp vs. Distal Working-Head Offset & Wrist Blind Spots**: For elongated tools, the graspable handle end is far from the distal working head (U-frame, sphere tip, scoop, cue tip), so grasping the overall centroid or treating TCP as the contact point misses or misaligns the head; front-view-only visibility of long tool tips complicates contact alignment.
  - **Distinct Physics Across the Five Interaction Modes**:
    - **Tabletop sliding (U-hook / sphere-tipped stick)**: off-center contact causes lateral drift and cube rotation over long execution horizons.
    - **Aerial scoop-and-pour (scoop)**: requires cleanly loading the cube into the tray, retaining it during elevated transport, and tilting accurately above the target ring.
    - **Ballistic impact (ramp+ball / rail-guided cue)**: highly sensitive to release alignment at the ramp top or cue drive direction and speed along the rail; when a first trial fails on ball/cue methods and the environment automatically resets for a second trial, failing to detect the reset and rebuild live state carries over stale poses.
  - **Cluttered Tabletop Clearance & Reachability**: Unused ramps and long tools scattered across the table risk snagging, knocking the cube/ball prematurely, or hitting workspace/IK limits when sweeping long handles.
- **Relevant Platform Skills**:
  - **RGB-D Perception, Tool Geometry Calibration & Trajectory Control (`poliact.perception`, `poliact.perception.tool_frame`, `poliact.control`, `Judgment`)**: `Perception` and `tool_frame` (`observed_tool_axis`, `fit_attachment`, `tool_tcp_target`) support distinguishing tools and calibrating handle axes and distal working-head offsets; `grasp`, `follow_path`, `enable_motion_recovery`, and `Judgment` (`held`) support grasp verification, closed-loop segmented manipulation, and recovery.
