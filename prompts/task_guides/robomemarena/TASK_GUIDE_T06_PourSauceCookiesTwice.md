# Task Guide: `T06_PourSauceCookiesTwice` (RoboMemArena Task 6)

## 1. Official Task Specification

- **Task ID**: `T06` (`T06_PourSauceCookiesTwice`)
- **Memory Suite**: `Multi-Object Counting`
- **Official Instruction (`obs.goal`)**:
  > Pour tomato sauce over cookies twice and place the sauce bottle into the bowl drainer.

## 2. Scene & Visible Objects

- A tabletop holds a **tomato sauce** can/bottle, a **cookies** box, and a **bowl drainer** (with two open compartments, left and right).
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Clean Upright Grasp & Lift**: Localize the **tomato sauce** container from live calibrated RGB, grasp it firmly upright, and lift it cleanly off the tabletop.
2. **Exact Two-Pour Counting**: Move the tomato sauce container over the **cookies** box and execute **exactly two** distinct pour cycles—each consisting of a clear smooth tilt away from upright over the cookies, followed by a full return to upright posture and a steady upright dwell before the next pour. Track completed pours in an episode-local counter and stop pouring immediately after count `2`.
3. **Upright Placement into Bowl Drainer**: Keeping the tomato sauce container **strictly upright**, carry it to the **bowl drainer** and place it cleanly inside either compartment (left or right).
4. **Strict No-Third-Pour Invariant**: After the second pour completes, an extra-pour monitor checks for any unintended third tilt/pour. Maintain a steady upright orientation throughout post-pour dwell, transit, release, and gripper withdrawal.

## 4. Physical Challenges & Control Guidance

- **Wide Randomization Range**: The tomato sauce position can vary substantially across seeds; localize it from wide front/wrist RGB views and refine laterally with wrist visual servoing before descending.
- **Distinct Pour Cycles & Zero Extra Tilt**: Use smooth, bounded orientation arcs (`tilt_pour_cycle`) with verified tilt peak and full upright return hold between pour `1` and pour `2`, then hold strictly upright with gentle lateral speed so inertia or rim contact never tips the bottle after pour `2`.
- **Drainer Rim Clearance**: Lift above the bowl drainer walls before descending into a compartment, release gently so the container stands stably upright, and withdraw straight upward using `ACTION_SPACE = "ee_pose"`.
