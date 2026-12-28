# Task Guide: `T08_ChocolateFrypanPourSauceTwice` (RoboMemArena Task 8)

## 1. Official Task Specification

- **Task ID**: `T08` (`T08_ChocolateFrypanPourSauceTwice`)
- **Memory Suite**: `Multi-Object Counting`
- **Official Instruction (`obs.goal`)**:
  > Pick and place chocolate into the frypan, pour tomato sauce over it twice, then place the sauce bottle into the bowl drainer.

## 2. Scene & Visible Objects

- A tabletop holds a **chocolate pudding** box ("chocolate"), a **frypan**, a **tomato sauce** can/bottle, and a **bowl drainer** (with left and right compartments).
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Precondition — Place Chocolate into Frypan First**: Locate the **chocolate pudding** box and the circular **frypan** basin from live calibrated RGB, pick up the chocolate pudding, and place it squarely inside the frypan. Confirm the chocolate rests inside the frypan before touching the tomato sauce; pouring before the chocolate is seated inside the frypan fails the ordered precondition.
2. **Lift & Exact Two-Pour Counting**: Pick up the **tomato sauce** upright, position it over the chocolate inside the frypan, and execute **exactly two** distinct pour cycles—each tilting clearly away from upright over the target and returning fully upright with a steady upright pause between pours. Track the count in episode-local memory and stop pouring immediately after count `2`.
3. **Upright Placement into Bowl Drainer**: Keeping the tomato sauce container **strictly upright**, carry it to the **bowl drainer** and release it inside either compartment.
4. **Strict No-Third-Pour Invariant**: Maintain a steady upright orientation after pour `2` through transit, release, and gripper withdrawal so no third tilt is triggered during the extra-pour monitor window.

## 4. Physical Challenges & Control Guidance

- **Frypan Wall Clearance & Centered Seating**: Clear the frypan rim vertically when placing chocolate pudding, lower it into the central pan floor (not onto the handle or lip), and confirm visually that it stayed inside the pan after withdrawal.
- **Clean Two-Pour Discipline**: Use smooth, bounded tilt arcs (`tilt_pour_cycle`) directly over the seated chocolate with verified upright return holds between pours and strict upright posture afterward.
- **Drainer Rim Clearance & Bounded Recovery**: Lift above the drainer walls before descending into an open compartment, recover cleanly if an initial grasp slips, and keep trajectories compact using `ACTION_SPACE = "ee_pose"`.
