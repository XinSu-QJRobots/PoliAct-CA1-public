# Task Guide: `T16_PourMilkMugTwice` (RoboMemArena Task 16)

## 1. Official Task Specification

- **Task ID**: `T16` (`T16_PourMilkMugTwice`)
- **Memory Suite**: `Multi-Object Counting`
- **Official Instruction (`obs.goal`)**:
  > Pick milk from the table, pour it into the mug twice, then place the milk container into the bowl drainer.

## 2. Scene & Visible Objects

- A tabletop holds a tall **milk** carton, a **red coffee mug**, and a **bowl drainer** (with left and right compartments).
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Clean Upright Grasp & Lift**: Localize the **milk** carton from live calibrated RGB, grasp it firmly upright, and lift it cleanly off the tabletop.
2. **Exact Two-Pour Counting**: Position the milk carton above the **red coffee mug** opening and perform **exactly two** distinct pour cycles—each tilting clearly away from upright over the mug, then returning completely upright with a steady upright pause between pours. Track the count in episode-local memory and stop pouring immediately after count `2`.
3. **Upright Placement into Bowl Drainer**: Keeping the milk carton **strictly upright**, transport it to the **bowl drainer** and place it inside either compartment (left or right).
4. **Strict No-Third-Pour Invariant**: Maintain a steady upright orientation after pour `2` through the monitor window, transit, release, and gripper withdrawal so no third pour is triggered.

## 4. Physical Challenges & Control Guidance

- **Tall Carton Clearance & Gable Grasp**: Approach the tall milk carton from above its gable top before descending along its upper body so lateral motion never knocks it over; align jaws across the narrower carton width for a secure, non-slipping hold.
- **Mug Alignment & Smooth Pouring**: Center over the circular mug opening (ignoring the mug handle) with clearance above the rim, execute smooth bounded tilt arcs (`tilt_pour_cycle`) with verified upright holds between pours, and eliminate any residual tilt before moving toward the drainer.
- **Upright Drainer Release**: Clear the bowl drainer walls vertically, lower gently into an open compartment so the carton stands stably upright without bouncing or tipping, and withdraw straight upward using `ACTION_SPACE = "ee_pose"`.
