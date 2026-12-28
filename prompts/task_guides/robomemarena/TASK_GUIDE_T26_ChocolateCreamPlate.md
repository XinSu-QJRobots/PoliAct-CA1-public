# Task Guide: `T26_ChocolateCreamPlate` (RoboMemArena Task 26)

## 1. Official Task Specification

- **Task ID**: `T26` (`T26_ChocolateCreamPlate`)
- **Memory Suite**: `Multi-Object Transferring`
- **Official Instruction (`obs.goal`)**:
  > Pick and place chocolate and cream from plate1 to plate2, respectively.

## 2. Scene & Visible Objects

- **Two visually identical round striped plates** sit on the tabletop (their positions vary across seeds).
- A **chocolate pudding** box ("chocolate") and a **cream cheese** box ("cream") start together on or closely adjacent to the source plate (`plate1`), while the destination plate (`plate2`) starts empty.
- Because the plates and boxes randomize independently over nearby regions, either box may start centered on `plate1`, resting on the curved rim, or right beside `plate1`, and can occasionally tip onto a narrow side panel.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Dynamic Plate Role Assignment**: At episode start, localize both plates dynamically from live calibrated front and wrist RGB observations, determine which plate is the occupied source (`plate1`) and which plate is the empty destination (`plate2`), and store both plate poses and support height in episode-local memory. **Never hardcode left or right plate roles.**
2. **Strict Transfer Order (`chocolate → cream`)**:
   - First localize and pick up **chocolate pudding** (searching on and immediately around `plate1`, handling both flat and side-tipped orientations), place it cleanly onto `plate2`, and verify visually that it stayed seated inside `plate2`.
   - Next localize and pick up **cream cheese** and place it cleanly onto `plate2` beside the chocolate pudding.
3. **Preserve Initial Role Memory**: After the first transfer, both plates carry one box; rely on the episode-start role memory so cream cheese is moved to `plate2` rather than returning chocolate to `plate1`.

## 4. Physical Challenges & Control Guidance

- **Closely Spaced Boxes & Plate Rim Guard**: Chocolate pudding and cream cheese sit closely together on/near `plate1`; orient the jaws across the narrow box dimension with careful descent depth so the gripper neither disturbs the neighboring box nor catches and lifts `plate1` itself.
- **Centered Inner-Basin Landing on `plate2`**: Place both chocolate pudding and cream cheese compactly inside the **flat inner basin** of `plate2` (well inside the curved striped rim, arranged neatly side-by-side) using contact-guarded descent (`guarded_descent=True`) so neither box slides off the sloped rim.
- **Visual Seating Verification & Recovery**: Confirm grasps via finger gap plus post-lift RGB inspection, verify each box rests squarely inside `plate2` after withdrawal (reacquiring cleanly if a release slips off the rim), and pace execution smoothly within the episode horizon using `ACTION_SPACE = "ee_pose"`.
