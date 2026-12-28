# Task Guide: `T09_ButterFrypanPourSauceTwice` (RoboMemArena Task 9)

## 1. Official Task Specification

- **Task ID**: `T09` (`T09_ButterFrypanPourSauceTwice`)
- **Memory Suite**: `Multi-Object Counting`
- **Official Instruction (`obs.goal`)**:
  > Put butter into the frypan, pour tomato sauce over it twice, then place the sauce bottle into the bowl drainer.

## 2. Scene & Visible Objects

- A tabletop holds a **butter** box, a **frypan**, a **tomato sauce** can/bottle, and a **bowl drainer** (with left and right compartments).
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Precondition — Place Butter into Frypan First**: Locate the **butter** box and the circular **frypan** basin from live calibrated RGB, grasp the butter cleanly, and seat it squarely inside the frypan. Verify the butter sits inside the pan before lifting the tomato sauce; pouring prior to butter placement fails the ordered precondition.
2. **Lift & Exact Two-Pour Counting**: Pick up the **tomato sauce** upright, hover above the butter inside the frypan, and execute **exactly two** distinct pour cycles—each tilting clearly over the butter and returning cleanly upright with a steady upright pause between pours. Track the count in episode-local memory and stop pouring immediately after count `2`.
3. **Upright Placement into Bowl Drainer**: Keeping the tomato sauce **strictly upright**, transport it to the **bowl drainer** and place it inside either compartment.
4. **Strict No-Third-Pour Invariant**: Maintain a steady upright orientation after pour `2` through transit, release, and withdrawal so no unintended third tilt occurs during the extra-pour monitor window.

## 4. Physical Challenges & Control Guidance

- **Small Low-Profile Butter Grasp**: Butter is small and low to the tabletop; align the wrist camera carefully over the butter box, orient jaws across its narrow side, use contact-guarded descent, and verify lift via finger gap and post-lift RGB inspection (reacquiring cleanly if it slips).
- **Centered Pan Placement**: Clear the frypan wall vertically, lower butter onto the central pan floor (away from the handle and sloped edge), and confirm it stays inside the pan.
- **Distinct Pour Cycles & Safe Drainer Release**: Execute smooth wrist-tilt arcs (`tilt_pour_cycle`) with steady upright holds between pours and strict upright transit into an open bowl-drainer compartment using `ACTION_SPACE = "ee_pose"`.
