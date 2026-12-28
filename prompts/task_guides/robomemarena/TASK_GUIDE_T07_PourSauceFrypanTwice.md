# Task Guide: `T07_PourSauceFrypanTwice` (RoboMemArena Task 7)

## 1. Official Task Specification

- **Task ID**: `T07` (`T07_PourSauceFrypanTwice`)
- **Memory Suite**: `Multi-Object Counting`
- **Official Instruction (`obs.goal`)**:
  > Pour tomato sauce over the frypan twice and place the sauce bottle into the bowl drainer.

## 2. Scene & Visible Objects

- A tabletop holds a **tomato sauce** can/bottle, a **frypan**, and a **bowl drainer** (with left and right compartments).
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Clean Upright Grasp & Lift**: Localize the **tomato sauce** container dynamically from live calibrated RGB, grasp it upright, and lift it cleanly off the table.
2. **Exact Two-Pour Counting**: Position the tomato sauce container over the center of the **frypan** (distinguishing the circular pan basin from its extended handle) and execute **exactly two** distinct pour cycles—each tilting clearly over the frypan and returning fully upright with a steady upright pause between pours. Track the count in episode-local memory and stop pouring immediately after count `2`.
3. **Upright Placement into Bowl Drainer**: Keeping the bottle **strictly upright**, carry it above the **bowl drainer** and release it inside either compartment.
4. **Strict No-Third-Pour Invariant**: Maintain a steady upright bottle orientation after pour `2` through transit, release, and withdrawal so no unintended third tilt occurs during the extra-pour monitor window.

## 4. Physical Challenges & Control Guidance

- **Pan Basin Targeting**: Center the pour waypoint over the circular frypan interior rather than the dark handle so both tilts remain squarely over the target zone.
- **Controlled Tilt & Upright Reset**: Use smooth wrist-tilt arcs (`tilt_pour_cycle`) with verified upright return holds between pours and zero residual wrist roll/pitch afterward.
- **Stable Drainer Placement**: Approach the bowl drainer from high clearance, lower vertically into an open compartment, release cleanly without tipping the bottle, and retreat straight upward using `ACTION_SPACE = "ee_pose"`.
