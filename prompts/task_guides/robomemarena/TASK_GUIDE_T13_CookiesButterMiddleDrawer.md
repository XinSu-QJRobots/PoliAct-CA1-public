# Task Guide: `T13_CookiesButterMiddleDrawer` (RoboMemArena Task 13)

## 1. Official Task Specification

- **Task ID**: `T13` (`T13_CookiesButterMiddleDrawer`)
- **Memory Suite**: `Multi-Object Occlusion`
- **Official Instruction (`obs.goal`)**:
  > Put cookies into the middle drawer and then put butter into the same drawer.

## 2. Scene & Visible Objects

- A **three-drawer wooden cabinet** (top, middle, and bottom drawers) stands on the tabletop alongside **cookies** and **butter**, plus tabletop distractors (**chocolate pudding**, **milk**, **bbq sauce**, a **rack**, and a **bowl drainer**).
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Open Middle Drawer**: Locate the cabinet and the **middle** drawer handle from live calibrated RGB and pull the middle drawer cleanly open along its slide axis.
2. **Strict Item Order (Cookies → Butter)**:
   - First pick up **cookies** and place them cleanly inside the open middle drawer, recording the drawer interior location in episode-local memory.
   - Next pick up **butter** and place it cleanly inside that **same** middle drawer beside the cookies (do not reverse the order).
   - Closing the middle drawer afterward is optional for completion.
3. **Live Sensor Grounding**: Ground cabinet pose, middle drawer cavity, and both target boxes strictly from live calibrated RGB observations, shifting the arm clear if occluded.

## 4. Physical Challenges & Control Guidance

- **Drawer Opening & Interior Space**: Pull the middle drawer out smoothly so the entire interior is accessible below the overhanging top drawer front; seat cookies cleanly on one side so butter lands flat beside them inside the cavity.
- **Small-Box Grasp & Non-Dragging Release**: Align wrist jaws cleanly across the narrow dimension of each carton, use contact-guarded descent, verify finger gap and post-lift visual confirmation, and withdraw vertically above the drawer lip after release so neither box is pulled back out.
- **Distractor Discrimination**: Separate cookies and butter cleanly from chocolate pudding and other tabletop objects, keeping execution compact within the episode horizon using `ACTION_SPACE = "ee_pose"`.
