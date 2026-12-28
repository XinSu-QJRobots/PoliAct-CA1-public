# Task Guide: `T21_ButterChocolateMicrowave` (RoboMemArena Task 21)

## 1. Official Task Specification

- **Task ID**: `T21` (`T21_ButterChocolateMicrowave`)
- **Memory Suite**: `Multi-Object Occlusion`
- **Official Instruction (`obs.goal`)**:
  > Put butter into the microwave and then put chocolate into the location where the butter was placed.

## 2. Scene & Visible Objects

- A **microwave** (starting closed) sits on the tabletop alongside **butter** and **chocolate pudding** ("chocolate"), plus a tabletop distractor **cookies** box.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Open Microwave Door**: Locate the microwave and its door handle dynamically from live calibrated RGB and swing the hinged door wide open.
2. **Place Butter First & Remember Cavity Pose**: Localize the **butter** box (distinguishing it cleanly from chocolate pudding and the cookies distractor), grasp it, insert it cleanly inside the open microwave interior, and store the microwave cavity pose and insertion axis in episode-local memory.
3. **Place Chocolate Second (Same Location)**: Localize **chocolate pudding** from live RGB and insert it cleanly into that **same** microwave interior beside the butter. Closing the microwave door afterward is optional for completion.
4. **Live Sensor Grounding**: Ground microwave geometry, handle pose, cavity axis, and target boxes strictly from live calibrated RGB observations.

## 4. Physical Challenges & Control Guidance

- **Wide Hinged Door Opening**: Pull the microwave handle cleanly along its hinged arc until the door opens wide and clears the front entrance completely (avoiding partial openings that catch the wrist or box during insertion).
- **Horizontal Cavity Insertion & Non-Dragging Retreat**: Enter cleanly at mid-cavity height with clearance under the upper lip, advance along the interior axis (`horizontal_insert_and_retreat`), verify finger opening before retreating, and withdraw straight back along the exit axis so neither compact box is dragged back out.
- **Two-Item Interior Spacing & Discrimination**: Seat butter slightly to one side of the microwave floor so chocolate pudding fits beside it without colliding, and separate butter and chocolate pudding reliably from cookies using `ACTION_SPACE = "ee_pose"`.
