# Task Guide: `T17_ButterChocolateMiddleDrawer` (RoboMemArena Task 17)

## 1. Official Task Specification

- **Task ID**: `T17` (`T17_ButterChocolateMiddleDrawer`)
- **Memory Suite**: `Multi-Object Occlusion`
- **Official Instruction (`obs.goal`)**:
  > Put butter into the middle drawer and then put chocolate into the same drawer.

## 2. Scene & Visible Objects

- A **three-drawer wooden cabinet** (top, middle, and bottom drawers) stands on the tabletop alongside **butter** and **chocolate pudding** ("chocolate"), plus tabletop distractors (**cookies**, **milk**, **bbq sauce**, a **rack**, and a **bowl drainer**).
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Open Middle Drawer**: Locate the cabinet and the **middle** drawer handle from live calibrated RGB and pull the middle drawer cleanly open along its slide axis.
2. **Strict Item Order (Butter → Chocolate)**:
   - First localize and pick up **butter**, place it cleanly inside the open middle drawer, and store the opened middle drawer's interior pose in episode-local memory.
   - Next localize and pick up **chocolate pudding** (distinguishing it cleanly from cookies and distractors) and place it inside that **same** middle drawer beside the butter.
   - Closing the middle drawer afterward is optional for completion.
3. **Live Sensor Grounding**: Ground cabinet pose, handle position, slide axis, and target object poses strictly from live calibrated RGB observations, re-observing from clear overhead vantages if the arm initially occludes the scene.

## 4. Physical Challenges & Control Guidance

- **Drawer Pull & Two-Item Packing**: Pull the middle drawer far enough out along its slide axis to expose comfortable interior room under the top drawer overhang; place butter toward one side of the drawer interior so chocolate pudding lands flat beside it without bouncing out.
- **Clean Release & Non-Dragging Withdrawal**: Verify grasps via finger width and post-lift visual confirmation; after releasing each box inside the drawer, open fully and lift vertically above the drawer lip before moving laterally so fingers never drag either box back out or nudge the drawer closed.
- **Distractor Discrimination & Pacing**: Separate butter and chocolate pudding reliably from cookies and tabletop distractors, keeping trajectories compact within the episode horizon using `ACTION_SPACE = "ee_pose"`.
