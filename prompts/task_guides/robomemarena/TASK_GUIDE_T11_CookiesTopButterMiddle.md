# Task Guide: `T11_CookiesTopButterMiddle` (RoboMemArena Task 11)

## 1. Official Task Specification

- **Task ID**: `T11` (`T11_CookiesTopButterMiddle`)
- **Memory Suite**: `Multi-Object Occlusion`
- **Official Instruction (`obs.goal`)**:
  > Put cookies into the top drawer, then put butter into the middle drawer.

## 2. Scene & Visible Objects

- A **three-drawer wooden cabinet** (top, middle, and bottom drawers; an item already rests inside the top drawer) stands on the tabletop alongside **cookies** and **butter**, plus tabletop distractors (**chocolate pudding**, **milk**, **bbq sauce**, a **rack**, and a **bowl drainer**).
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Phase 1 — Top Drawer (`cookies`)**:
   - Open the **top** drawer cleanly along the cabinet slide axis.
   - Localize the **cookies** box (distinguishing it reliably from butter, chocolate pudding, and other tabletop distractors via live RGB), grasp it, and place it cleanly inside the top drawer.
   - **Close the top drawer** before opening the middle drawer (required so the top drawer does not obstruct the middle drawer cavity and to satisfy stage ordering).
2. **Phase 2 — Middle Drawer (`butter`)**:
   - Open the **middle** drawer cleanly along the cabinet slide axis.
   - Localize the **butter** box from live RGB, grasp it, and place it cleanly inside the middle drawer.
   - Closing the middle drawer afterward is optional for completion.
3. **Live Sensor Grounding & Memory**: Derive cabinet orientation, handle locations, slide axis, and target item poses dynamically from live calibrated RGB and track stage completion in episode-local memory.

## 4. Physical Challenges & Control Guidance

- **Drawer Sequencing & Clearance**: Pull each drawer open cleanly along its slide axis without colliding with adjacent handles; ensure the top drawer is pushed fully closed before reaching for the middle drawer handle.
- **Cluttered Tabletop Discrimination**: Distinguish cookies and butter cleanly from chocolate pudding and other distractors using calibrated front + wrist RGB views, shifting the arm clear if an initial view is partially occluded.
- **Co-Occupancy & Clean Release**: Because the top drawer already contains an item, place cookies into open interior space without catching the front lip; keep all motions compact and bounded well within the episode step horizon using `ACTION_SPACE = "ee_pose"`.
