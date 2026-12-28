# Task Guide: `T10_PourWineMugTwice` (RoboMemArena Task 10)

## 1. Official Task Specification

- **Task ID**: `T10` (`T10_PourWineMugTwice`)
- **Memory Suite**: `Multi-Object Counting`
- **Official Instruction (`obs.goal`)**:
  > Pour wine into the mug twice.

## 2. Scene & Visible Objects

- A tabletop holds a tall dark **wine bottle** and a **white-and-yellow mug**, together with tabletop distractors (a **frypan** and a **wooden tray**).
- There is no bowl drainer and no final bottle-placement container required; the task completes after the second clean pour and post-pour upright monitoring window.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Dynamic Bottle & Mug Localization**: Identify the tall **wine bottle** and the **white-and-yellow mug** from live calibrated front and wrist RGB views, ignoring the frypan and wooden tray distractors. Never hardcode world coordinates.
2. **Clean Upright Grasp & Lift**: Grasp the wine bottle securely upright and lift it cleanly off the tabletop, verifying acquisition with both finger separation and post-lift visual confirmation before moving toward the mug.
3. **Exact Two-Pour Counting**: Position the wine bottle above the **mug** rim and execute **exactly two** distinct pour cycles—each tilting clearly away from upright over the mug, then returning completely upright with a steady upright hold between pours. Track the count in episode-local memory and stop pouring immediately after count `2`.
4. **Strict No-Third-Pour Invariant**: After pour `2` completes, hold the wine bottle **strictly upright and steady** through the extra-pour monitor window (never bob, drop, or tilt the bottle a third time).

## 4. Physical Challenges & Control Guidance

- **Tall, Slender, Dark Bottle Geometry**: Unlike short cans or cartons, the wine bottle is tall and narrow with a slender neck and cork top. Estimate both its lateral center and grasp height reliably across multiple viewpoints (combining front and shifted wrist views rather than relying on a single dark overhead silhouette), and allow sufficient distance-scaled descent steps so the impedance controller reaches true grasping depth cleanly before closing the jaws.
- **High-Clearance Grasp & Slip Recovery**: Approach from well above the bottle cap so the open gripper never knocks the tall bottle over during lateral transit. If a grasp misses or slips prior to pouring, open cleanly, rise to clearance, re-localize visually, and retry within bounded attempts.
- **Smooth Controlled Pouring**: Because the wine bottle is tall, position it with generous clearance above the mug rim before tilting so the bottle neck does not clip the mug wall during `tilt_pour_cycle`, then hold rock-steady upright after pour `2` using `ACTION_SPACE = "ee_pose"`.
