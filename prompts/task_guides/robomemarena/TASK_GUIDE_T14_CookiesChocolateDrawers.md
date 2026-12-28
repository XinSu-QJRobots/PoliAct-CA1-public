# Task Guide: `T14_CookiesChocolateDrawers` (RoboMemArena Task 14)

## 1. Official Task Specification

- **Task ID**: `T14` (`T14_CookiesChocolateDrawers`)
- **Memory Suite**: `Multi-Object Occlusion`
- **Official Instruction (`obs.goal`)**:
  > Put cookies into the top drawer and put chocolate into another drawer.

## 2. Scene & Visible Objects

- A **three-drawer wooden cabinet** (top, middle, and bottom drawers; an item already rests inside the top drawer) stands on the tabletop alongside **cookies** and **chocolate pudding** ("chocolate"), plus tabletop distractors (**butter**, **milk**, **bbq sauce**, a **rack**, and a **bowl drainer**).
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Phase 1 — Top Drawer (`cookies`)**:
   - Locate the cabinet and open the **top** drawer cleanly along its slide axis.
   - Localize **cookies** via live calibrated RGB, grasp them, and place them cleanly inside the top drawer.
   - **Close the top drawer** completely before moving to the next drawer (required both to clear access to the lower drawers and to satisfy ordered stage transitions; record in episode-local memory that the top drawer has been used).
2. **Phase 2 — Middle Drawer (`chocolate`)**:
   - Open the **middle** drawer cleanly along its slide axis (distinct from the already-used top drawer).
   - Localize **chocolate pudding** (distinguishing it reliably from butter and distractors), grasp it, and place it cleanly inside the middle drawer.
   - Closing the middle drawer afterward is optional for completion.
3. **Live Sensor Grounding**: Derive cabinet pose, handle positions, slide axis, and target object poses strictly from live calibrated RGB observations.

## 4. Physical Challenges & Control Guidance

- **Reliable Top-Drawer Closure**: After releasing cookies inside the top drawer, retreat clear of the front lip and push the top drawer front squarely back along the slide axis until visually verified closed; an incompletely closed top drawer blocks stage progression and overhangs the middle drawer.
- **Co-Occupancy Inside Top Drawer**: Because an existing item sits in the top drawer, seat cookies cleanly inside the open cavity space without hitting the front lip or dragging them out on withdrawal.
- **Step Pacing & Recovery**: Verify each drawer open/close transition visually and each grasp via finger gap + lift check, retrying cleanly within bounded step limits using `ACTION_SPACE = "ee_pose"`.
