# Task Guide: `T02_ButterPopcornBasket` (RoboMemArena Task 2)

## 1. Official Task Specification

- **Task ID**: `T02` (`T02_ButterPopcornBasket`)
- **Memory Suite**: `Multi-Object Sequence`
- **Official Instruction (`obs.goal`)**:
  > Pick and place butter into the basket, then pick and place popcorn into the same basket.

## 2. Scene & Visible Objects

- A tabletop holds **two visually identical baskets**, a **butter** box, and a **popcorn** box.
- Both baskets are symmetric candidates for the first placement; neither has a permanent source/target label.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and camera-to-world extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **First Placement (Flexible Basket Choice)**: Localize the **butter** box and both baskets from live calibrated RGB, pick up the butter, and place it inside **either** basket.
2. **Episode-Local Basket Memory**: Store the chosen basket's pose in episode-local memory so the second transfer targets the same container rather than guessing from visual appearance alone.
3. **Second Placement (Same-Basket Constraint)**: Localize the **popcorn** box from live RGB and place it into the **exact same** basket without knocking out the butter.
4. **Dynamic Grounding**: Derive all grasp and placement poses from live calibrated multi-view RGB geometry so the policy remains equivariant to scene shifts and basket swaps.

## 4. Physical Challenges & Control Guidance

- **Contrasting Object Footprints**: Butter is small and low-profile, whereas popcorn is wider and bulkier; use wrist visual centering and guarded descent for accurate grasp height on both boxes.
- **Rim Clearance & Co-Packing**: Clear the basket walls vertically during transit, seat butter cleanly toward one side of the basket floor, and lower popcorn beside it gently so neither box hangs on the rim or tips the basket.
- **Recovery & Pacing**: Verify grasp and release with proprioception plus post-lift/post-release RGB checks, retrying cleanly within bounded step budgets using `ACTION_SPACE = "ee_pose"`.
