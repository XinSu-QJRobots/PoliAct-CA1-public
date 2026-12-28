# Task Guide: `T04_ButterNonEmptyDrawer` (RoboMemArena Task 4)

## 1. Official Task Specification

- **Task ID**: `T04` (`T04_ButterNonEmptyDrawer`)
- **Memory Suite**: `Multi-Object Occlusion`
- **Official Instruction (`obs.goal`)**:
  > Open and close each drawer to check it, in this order: top, middle, bottom. Put butter into the drawer that already contains an object.

## 2. Scene & Visible Objects

- A **three-drawer wooden cabinet** (top, middle, and bottom drawers) stands on the tabletop alongside the target **butter** box and tabletop distractors (**milk**, **bbq sauce**, a **rack**, and a **bowl drainer**).
- One drawer initially hides an object (**cream cheese**) inside; drawer interiors remain completely occluded while closed.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Strict Ordered Inspection (`top → middle → bottom`)**:
   - Open the **top** drawer, visually inspect its interior, and close it.
   - Open the **middle** drawer, visually inspect its interior, and close it.
   - Open the **bottom** drawer, visually inspect its interior, and close it.
   - Every open-and-close cycle must occur strictly in `top → middle → bottom` order before moving the butter.
2. **Live RGB Interior Occupancy Classification**: Inspect each opened drawer interior dynamically using live calibrated RGB (comparing foreground color/texture/difference evidence against empty wood interior) and record occupancy for every drawer in episode-local memory. **Never hardcode which drawer is occupied.**
3. **Target Reopen & Butter Placement**: After closing the bottom drawer, reopen the remembered **occupied (non-empty)** drawer and place the **butter** cleanly inside it. Closing that drawer afterward is optional for completion.
4. **Dynamic Grounding**: Derive cabinet pose, drawer slide axis, handle heights, and butter location strictly from live calibrated RGB observations rather than hardcoded coordinates.

## 4. Physical Challenges & Control Guidance

- **Articulated Drawer Actuation**: Align squarely with each drawer handle from live calibrated RGB, pull cleanly along the cabinet's slide axis far enough to expose the interior and register open, then push straight back to close without snagging adjacent handles.
- **Reliable Visual Inspection Under Occlusion**: Position the wrist camera (and/or unobstructed front vantage) cleanly over each opened drawer cavity before deciding occupancy so shadows or the gripper itself do not trigger false positives or false negatives.
- **Step Horizon Discipline**: A full inspection-plus-placement sequence involves many articulated motions; keep handle approaches, inspection holds, and push-backs crisp and bounded well inside the episode horizon using `ACTION_SPACE = "ee_pose"`.
- **Co-Occupancy Inside the Target Drawer**: Because the target drawer already holds an item, place butter into an open spot inside the cavity without colliding with the drawer lip, the existing item, or inadvertently pushing the drawer shut during release.
