# Task Guide: `T25_ButterCreamPlate` (RoboMemArena Task 25)

## 1. Official Task Specification

- **Task ID**: `T25` (`T25_ButterCreamPlate`)
- **Memory Suite**: `Multi-Object Transferring`
- **Official Instruction (`obs.goal`)**:
  > First pick and place butter from plate1 to plate2, then pick and place cream from plate1 to plate2.

## 2. Scene & Visible Objects

- **Two visually identical round striped plates** sit on the tabletop (their positions vary across seeds).
- A **butter** box and a **cream cheese** box ("cream") start together on or closely adjacent to the source plate (`plate1`), while the destination plate (`plate2`) starts empty.
- **Important Plate-Rim & Orientation Physics**: Because the plates and boxes randomize across overlapping areas on the tabletop, either box may start resting squarely inside `plate1`, perched tilted on the curved rim of `plate1`, or sitting right beside `plate1`—and during settling or contact, a rectangular box (especially butter) can rest flat showing its primary top label OR tipped onto its narrow side panel showing a more muted side-label color.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Dynamic Plate Role Assignment**: At episode start, locate both plates dynamically from live calibrated front and wrist RGB observations, determine which plate holds/adjoins the initial items (`plate1`, source) and which plate is empty (`plate2`, destination), and store both plate centers, radii, and support height in episode-local memory. **Never hardcode left or right plate roles.**
2. **Strict Transfer Order (`butter → cream`)**:
   - First localize and pick up **butter** (searching on and immediately around `plate1`, recognizing both flat top-label and tipped narrow-side-panel appearances), place it cleanly onto `plate2`, and verify visually that butter stayed seated inside `plate2`.
   - Next localize and pick up **cream cheese** from `plate1` (or its immediate neighborhood if nudged) and place it cleanly onto `plate2` beside the butter.
3. **Preserve Initial Role Memory**: After the first transfer, both plates carry one box; rely on the episode-start plate memory so cream cheese goes onto `plate2` rather than moving butter back.

## 4. Physical Challenges & Control Guidance

- **Close Spacing & Plate-Edge Avoidance**: Butter and cream cheese start very close together near `plate1`'s rim; align wrist jaws across the narrow box dimension with controlled finger spacing so closing the jaws neither clips the adjacent box nor accidentally grasps/lifts the ceramic plate rim.
- **Centered Inner-Basin Landing on `plate2` (Critical)**: Plates have sloped outer rims—placing a box too close to the rim causes it to tilt, slide off, or sit outside the plate's acceptance zone. Place both butter and cream cheese compactly **inside the flat white inner basin** of `plate2` (slightly offset on opposite sides of center, well clear of the curved rim) with contact-guarded descent (`guarded_descent=True`).
- **Post-Release Seating Confirmation & Recovery**: After opening and withdrawing upward, visually confirm from calibrated RGB that the released box sits cleanly inside `plate2`'s basin (and if it slipped onto or off the rim, reacquire and re-seat it cleanly) within bounded retries using `ACTION_SPACE = "ee_pose"`.
