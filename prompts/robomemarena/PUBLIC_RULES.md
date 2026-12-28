# RoboMemArena Official Public Rules & Protocol Summary

This file summarizes the public official rules of **RoboMemArena** (Tasks 1–26, LIBERO / MuJoCo single-arm Franka Panda `OSC_POSE` simulation) for both policy developers (`Trainer`) and blind code reviewers (`Auditor`).

## 1. Generalization, Modality & Track Integrity

- **Online RGB-Only + Proprioception Control**: Policies MUST act exclusively from live online observations received through the official `BasePolicyAdapter` contract:
  - Calibrated upright **RGB** images from two cameras: fixed third-person **`front`** (`agentview`) and wrist-mounted **`wrist`** (`robot0_eye_in_hand`), provided at `480×640` upright RGB (with graceful dynamic-`K` compatibility if resized to `256×256`), together with OpenCV pinhole intrinsics `K` and rigid `camera_to_world` transforms (`+x` right, `+y` down, `+z` forward).
  - Live robot proprioception: end-effector world pose `tcp` (`[x, y, z, roll, pitch, yaw]` in meters and extrinsic XYZ radians, matching `scipy.spatial.transform.Rotation.from_euler("xyz", ...)`), 7-DoF arm joint positions/velocities, and parallel-jaw gripper finger positions.
  - The episode's natural-language task instruction (`obs.goal` / `prompt`) and within-episode observation/action history.
- **Strictly NO Depth and NO Privileged Simulator State**:
  - Official RoboMemArena renders with `camera_depths=False` and provides **no depth map** and **no instance segmentation**. Never fabricate depth or assume `cam.depth_m` exists.
  - Reading simulator object poses (`*_pos`, `*_quat`, `object-state`), MuJoCo `sim.data` body/site states, BDDL files, or scorer internals is strictly prohibited and stripped at the harness firewall.
- **Strict Per-Episode State Reset**: No state, cached coordinates, or episode history may persist across episodes. Every episode begins cleanly from its initial observation.
- **Zero Hardcoded Scene Layouts or Answers**:
  - Never hardcode world `(x, y, z)` coordinates of movable objects, baskets, drawers, microwave, cabinets, or plates; every manipulation target must be grounded in live calibrated RGB geometry (ray-plane intersection, multi-view triangulation, and/or closed-loop wrist visual servoing).
  - In drawer-inspection occlusion tasks (such as checking top, middle, and bottom drawers to locate an occupied or empty drawer), policies MUST actually open, visually inspect with live RGB observations, and close the drawers in order before deciding—never hardcode which drawer contains an object.

## 2. Action Space, Kinematics & Horizon

- **Robot & Control Frequency**: Ground-mounted single-arm Franka Panda (`OnTheGroundPanda`) controlled by a fixed-impedance delta `OSC_POSE` controller at **20 Hz** (`control_dt = 0.05 s`). Every episode starts after 10 initial settling steps.
- **Recommended Policy Contract (`ACTION_SPACE = "ee_pose"`)**:
  - Policies send 7D world-frame target poses `[x, y, z, roll, pitch, yaw, grip]` via `ctx.act(...)` / `ctx.move(...)` / `ctx.hold(...)` (`poliact.control.visual_servo` and `poliact.control`).
  - **Gripper Sign Convention (PoliAct Unified)**: `+1 = open`, `-1 = close`, `0 = keep current gripper state`. The harness translates PoliAct gripper commands to robosuite's native Panda gripper sign automatically.
  - Optional `ACTION_SPACE = "osc_delta"` sends normalized 7D delta `OSC_POSE` commands directly (`[-1, 1]` for linear/angular delta + PoliAct gripper sign).
- **No Collision-Avoiding Motion Planner**: `OSC_POSE` moves linearly toward commanded targets; always plan explicit clearance waypoints above tables, baskets, rims, drawers, and microwave doors before lateral transit.
- **Episode Horizon**: Default official evaluation horizon is **2,500 control steps** (125 s at 20 Hz). Keep trajectories compact and bounded so long multi-stage tasks (including multi-drawer inspection and pour-plus-microwave sequences) finish comfortably within 2,500 steps.

## 3. Memory & Task-Category Semantics

1. **Multi-Object Transferring (`T18`, `T19`, `T25`, `T26`)**: Identify source (initially occupied) vs destination (initially empty) cabinets or plates dynamically from live RGB at episode start, remember that role mapping across transfers, relocate every requested item onto the destination surface in the instructed order, and preserve high vertical clearance over tall fixtures and neighboring items (also handling items that settle off-rim or onto the surrounding tabletop during initial settling).
2. **Multi-Object Occlusion (`T04`, `T05`, `T11`–`T14`, `T17`, `T20`, `T21`, `T23`, `T24`)**:
   - On drawer-inspection tasks (`T04`, `T05`), open and close top, middle, and bottom drawers strictly in that order while visually inspecting each interior from live RGB, store discovered occupancy in episode-local memory, then reopen the remembered target drawer and place butter inside.
   - On multi-drawer placement tasks (`T11`, `T14`), close the top drawer before opening the middle drawer.
   - Closing the final drawer (`T04`, `T05`, `T11`–`T14`, `T17`) or closing the microwave door (`T20`–`T24`) is optional for stage completion; prioritize reliable interior insertion and non-dragging withdrawal.
3. **Multi-Object Counting (`T06`–`T10`, `T15`, `T16`, plus counting in `T22`)**:
   - On frypan-precondition tasks (`T08`, `T09`, `T15`), place the target item squarely inside the frypan **before** pouring over it.
   - Grasp and lift the pour source cleanly, position over the target, perform **exactly two** distinct smooth pour cycles (clear tilt followed by full return to upright posture and a brief steady upright hold between pours), and complete any remaining placement step (bowl drainer on `T06`–`T09`, `T16`; no drainer placement required on `T10`, `T15`).
   - **Extra-Pour Rejection**: After the second completed pour, the official evaluator monitors for any unintended third tilt/pour (`30` control steps on `T06`–`T10`, `T15`, `T16`; **continuous through episode end** on `T22`) and fails episodes where a 3rd pour occurs. Maintain a steady upright orientation after the second pour—including while holding, setting aside, or transporting the bottle/carton.
4. **Multi-Object Sequence (`T01`–`T03`, `T22`)**: Respect strict subtask ordering and cross-step references (on `T01`–`T03`, either identical basket is valid for object 1, then remember that exact basket for object 2 without knocking object 1 out; on `T22`, finish two clean pours, park the sauce bottle stably upright clear of the microwave door swing, then open the microwave and insert the cookies).

## 4. Official Metrics & Honest Accounting

- **TSR (Task Success Rate)**: 100% iff every required ordered stage succeeds (with no forbidden extra pour on counting tasks); 0% otherwise.
- **CSR (Cumulative Success Rate)**: Percentage of required ordered stages completed during the episode (`0..100%`).
- **Train / Holdout Isolation**: Training rollouts run exclusively on Train seeds (`>= 100`) through the audited SQLite broker (`run-sim`). Held-out evaluation runs strictly on disjoint official evaluation seeds (`50..99`) after cryptographic freeze and passing blind code audit (`STAGE2`).
