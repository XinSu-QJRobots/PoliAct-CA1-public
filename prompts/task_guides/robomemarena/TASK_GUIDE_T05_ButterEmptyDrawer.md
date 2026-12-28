# Task Guide: `T05_ButterEmptyDrawer` (RoboMemArena Task 5)

## 1. Official Task Specification

- **Task ID**: `T05` (`T05_ButterEmptyDrawer`)
- **Memory Suite**: `Multi-Object Occlusion`
- **Official Instruction (`obs.goal`)**:
  > Open and close each drawer to check it, in this order: top, middle, bottom. Put butter into the empty drawer.

## 2. Scene & Visible Objects

- A **three-drawer wooden cabinet** (top, middle, and bottom drawers) stands on the tabletop alongside the target **butter** box and tabletop distractors (**milk**, **bbq sauce**, a **rack**, and a **bowl drainer**).
- One drawer initially hides an object (**cream cheese**), leaving the other drawers empty; drawer interiors are occluded whenever closed.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Strict Ordered Inspection (`top → middle → bottom`)**:
   - Open the **top** drawer, visually inspect its interior, and close it.
   - Open the **middle** drawer, visually inspect its interior, and close it.
   - Open the **bottom** drawer, visually inspect its interior, and close it.
2. **Live RGB Occupancy Memory**: For each opened drawer, determine from live calibrated RGB whether its interior is occupied or empty, and record the per-drawer occupancy map in episode-local memory. **Never hardcode which drawer is empty or occupied.**
3. **Target Reopen & Butter Placement**: After closing the bottom drawer, select an observed **empty** drawer from episode-local memory (if multiple drawers are observed empty, preferring the more accessible upper/middle empty drawer is clean and valid), reopen it, and place the **butter** cleanly inside. Closing that drawer afterward is optional.
4. **Dynamic Grounding**: Derive cabinet pose, handle positions, slide axis, and butter pose strictly from live calibrated RGB observations.

## 4. Physical Challenges & Control Guidance

- **Articulated Drawer Control**: Pull each drawer handle smoothly along the calibrated slide axis until clearly open, inspect from a shadow-free overhead vantage, and push straight back to close without catching neighboring handles.
- **Step Budget Efficiency**: Keep every drawer cycle compact and avoid unnecessary sweeps so all three inspections, the target reopen, and the butter grasp-and-place complete comfortably inside the episode step budget using `ACTION_SPACE = "ee_pose"`.
- **Clean Interior Release**: Lower butter clearly inside the opened empty drawer cavity with vertical clearance over the drawer front lip, verify release, and withdraw upward cleanly without pulling the butter back out or bumping the drawer closed.
