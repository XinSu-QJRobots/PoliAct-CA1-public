# Task Guide: InsertPeg

> Use together with `UNIVERSAL_PROMPT.md` and `docs/FRAMEWORK_API.md` (see `UNIVERSAL_PROMPT.md` for the generalization objective $\mathcal{G}(\pi)$ and four-stage workflow).

## 1. Official Task Definition & Sandbox Inputs

- **Official Task Name**: `InsertPeg` (Imitation / Action Imitation Memory suite)
- **Official Public Task Overview & Rules**: Includes a demonstration phase (`demonstration`) and an execution phase (`execution`). Per `robomme_plus/README.md`, this task extends peg insertion with more varied geometry and tighter tolerances. **Official Public Rule**: **use the demonstrated peg end and box side**. Native environment feedback establishes terminal success.
- **Read-Only Sandbox Inputs & Services**:
  - Shared framework: `poliact` (preinstalled in the sandbox Python environment; API in `docs/FRAMEWORK_API.md`)
  - Sanitized public TRAIN H5: `/sandbox/demos/record_dataset_InsertPeg.h5` (zero-start offline replay via `poliact.runtime.load_h5_episode`)
  - Official public docs: `/sandbox/docs/` (9 SHA-pinned official protocol & data format documents)
  - Simulator service & read-only rollout artifacts: host proxy `/run/poliact/sim.sock` (unlimited `original` + budgeted `plus_train`), with development rollouts published read-only under `/sandbox/rollouts/InsertPeg/` (`rollout.mp4`, `rollout_rgbd.h5`, and structured logs)
- **Target Deliverable Directory**: `policies/InsertPeg/` (entrypoint `policies/InsertPeg/policy.py`; organize helper modules freely inside this directory, frozen and evaluated as one unit)

## 2. Public Demo Observations & Key Challenges

- **Public Demo Observations**:
  - **Two-Phase Flow & Multiple Identically Colored Two-Tone Pegs**: Consists of `demonstration` and `execution` phases (public demos span 779–906 steps). The tabletop holds one light-colored wooden box with rectangular through-openings on two opposite side faces and multiple (5 in public demos) two-tone elongated pegs of varying lengths and cross-sectional thicknesses. **Within any single episode, all pegs share the exact same two-tone color pair** (varying across episodes, e.g., blue+tan, purple+bright-green, lavender+mint-green); the two colors distinguish each peg's grasp end from its insertion end.
  - **Demonstrated Grasp & Single-Side Horizontal Insertion**: In demonstrations, the gripper aligns with the target peg's principal axis, grasps one color-coded end so the opposite half protrudes forward, moves to the demonstrated side of the box (left or right depending on the episode), and pushes horizontally into the rectangular slot.
  - **Drifting High-Intensity Spotlights & Whiteout Overexposure**: Public demos include multiple bright warm spotlights and deep shadows continuously drifting across the table, pegs, and box; when a spotlight sweeps across the close wrist view, both the light wooden box and the held peg blow out to solid white, erasing RGB color boundaries and slot edges.
- **Potential Failure Modes & Challenges**:
  - **Same-Peg, Same-End, Same-Side Matching Ambiguity**: Because all pegs in an episode share the same two-tone palette, color alone cannot distinguish individual pegs—requiring geometric size (length and cross-section) and demonstration interaction analysis to match the exact peg, avoid reversing grasp vs. insertion ends, and bind the demonstrated box side in the box's local frame.
  - **Spotlight Overexposure & Shadow Distortion**: Moving spotlights causing solid-white blowouts and deep shadows severely degrade purely RGB-based discrimination of peg halves and wooden box slot boundaries.
  - **In-Hand Slip/Skew & Tight-Tolerance Jamming**: Closing the gripper on a slender peg introduces small translational slip or angular skew; under tight rectangular slot tolerances, open-loop axial pushing from coarse global poses readily jams against the wall or pushes the light wooden box out of alignment.
  - **Transit Clearance Around Box & Distractor Pegs**: Carrying and rotating an elongated held peg toward the target side risks bumping the wooden box or knocking neighboring pegs out of place.
- **Relevant Platform Skills**:
  - **In-Hand Tool Calibration, Aperture Geometry & Continuous Servoing (`poliact.perception.tool_frame`, `poliact.perception.aperture`, `poliact.control`, `Judgment`)**: `tool_frame` (`held_surface`, `fit_attachment`, `observed_tool_axis`, `insertion_frame`, `observe_aperture_relation`) and `aperture` support in-hand peg attachment/axis estimation and close-range depth slot alignment; `grasp`, `joint_servo`, `enable_motion_recovery`, and `Judgment` (`held`) support grasp verification and controlled insertion.
