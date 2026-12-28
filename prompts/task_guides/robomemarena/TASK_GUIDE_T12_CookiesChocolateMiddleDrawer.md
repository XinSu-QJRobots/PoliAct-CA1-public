# Task Guide: `T12_CookiesChocolateMiddleDrawer` (RoboMemArena Task 12)

## 1. Official Task Specification

- **Task ID**: `T12` (`T12_CookiesChocolateMiddleDrawer`)
- **Memory Suite**: `Multi-Object Occlusion`
- **Official Instruction (`obs.goal`)**:
  > Put cookies into the middle drawer and then put chocolate into the same drawer.

## 2. Scene & Visible Objects

- A **three-drawer wooden cabinet** (top, middle, and bottom drawers) stands on the tabletop alongside **cookies** and **chocolate pudding** ("chocolate"), plus tabletop distractors (**butter**, **milk**, **bbq sauce**, a **rack**, and a **bowl drainer**).
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Open Middle Drawer**: Locate the cabinet and the **middle** drawer handle dynamically from live calibrated RGB and pull the middle drawer cleanly open along its slide axis.
2. **Place Cookies First & Remember Drawer**: Localize **cookies** (separating them from butter and chocolate pudding), grasp them, place them inside the open middle drawer, and retain the opened middle drawer's pose in episode-local memory.
3. **Place Chocolate Second (Same Drawer)**: Keeping the middle drawer open (reopening if accidentally nudged shut), localize **chocolate pudding** from live RGB and place it cleanly inside that **same** middle drawer beside the cookies. Closing the middle drawer afterward is optional.
4. **Live Sensor Grounding**: Derive all handle, drawer cavity, and object coordinates from live calibrated RGB observations.

## 4. Physical Challenges & Control Guidance

- **Two-Item Drawer Packing**: Offset the cookies slightly toward one side of the middle drawer interior so the chocolate pudding fits cleanly beside them without bouncing off the cookies or catching the front lip.
- **Non-Dragging Withdrawal**: After opening the gripper inside the drawer, lift cleanly above the drawer rim before retreating laterally so the fingers do not drag either box back out or bump the drawer shut.
- **Clutter & Step Pacing**: Distinguish cookies and chocolate pudding reliably from butter and tabletop distractors, verify grasps and releases, and stay smoothly within the episode step budget using `ACTION_SPACE = "ee_pose"`.
