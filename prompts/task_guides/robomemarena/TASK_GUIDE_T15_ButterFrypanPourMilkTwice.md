# Task Guide: `T15_ButterFrypanPourMilkTwice` (RoboMemArena Task 15)

## 1. Official Task Specification

- **Task ID**: `T15` (`T15_ButterFrypanPourMilkTwice`)
- **Memory Suite**: `Multi-Object Counting`
- **Official Instruction (`obs.goal`)**:
  > Pick and place butter into the frypan, then pour milk over it twice.

## 2. Scene & Visible Objects

- A tabletop holds a **butter** box, a **milk** carton, and a **frypan**.
- There is no bowl drainer in this scene; no final carton placement into a drainer is required after the two pours.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Precondition — Place Butter into Frypan First**: Locate the **butter** box and the circular **frypan** basin from live calibrated RGB, grasp the butter cleanly, and place it squarely inside the frypan. Verify the butter rests inside the pan before lifting the milk carton; pouring before the butter is placed inside the frypan fails the ordered precondition.
2. **Lift & Exact Two-Pour Counting**: Pick up the tall **milk** carton cleanly upright, move it over the butter inside the frypan, and execute **exactly two** distinct pour cycles—each tilting clearly over the butter and returning fully upright with a steady upright pause between pours. Track completed pours in episode-local memory and stop pouring immediately after count `2`.
3. **Strict No-Third-Pour Invariant**: After pour `2` completes, hold the milk carton **strictly upright and steady** through the extra-pour monitor window (never dip, wobble, or tip the carton a third time).
4. **Live Sensor Grounding**: Derive butter, frypan, and milk carton poses dynamically from live calibrated RGB observations.

## 4. Physical Challenges & Control Guidance

- **Contrasting Object Geometries**: Butter is small and low-profile, whereas the milk carton is tall with a gable top; approach butter cleanly with wrist visual centering and guarded descent, and approach the milk carton from high vertical clearance so open fingers never tip the tall carton during lateral transit.
- **Centered Frypan Placement**: Clear the pan rim vertically and release butter near the center of the pan interior (avoiding the handle and sloped edges), confirming visually that butter remained inside the pan.
- **Controlled Tilt & Rock-Steady Post-Pour Hold**: Execute smooth wrist-tilt arcs (`tilt_pour_cycle`) high enough above the frypan wall to prevent collisions, verify full upright return between pours, and hold strictly upright afterward using `ACTION_SPACE = "ee_pose"`.
