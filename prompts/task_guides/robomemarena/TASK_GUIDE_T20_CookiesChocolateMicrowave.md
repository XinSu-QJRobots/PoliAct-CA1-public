# Task Guide: `T20_CookiesChocolateMicrowave` (RoboMemArena Task 20)

## 1. Official Task Specification

- **Task ID**: `T20` (`T20_CookiesChocolateMicrowave`)
- **Memory Suite**: `Multi-Object Occlusion`
- **Official Instruction (`obs.goal`)**:
  > Put cookies into the microwave and then put chocolate into the location where the cookies were placed.

## 2. Scene & Visible Objects

- A **microwave** (starting with its hinged door closed) sits on the tabletop alongside **cookies** and **chocolate pudding** ("chocolate"), plus a tabletop distractor **butter** box.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Open Microwave Door**: Localize the microwave body and door handle dynamically from live calibrated RGB (shifting the arm clear if the initial view is occluded) and pull the hinged door cleanly wide open along its swing arc.
2. **Place Cookies First & Remember Cavity Pose**: Localize the **cookies** box (distinguishing it cleanly from chocolate pudding and the butter distractor), grasp it, insert it cleanly inside the open microwave interior, and store the microwave cavity pose and insertion axis in episode-local memory.
3. **Place Chocolate Second (Same Location)**: Localize **chocolate pudding** from live RGB and insert it cleanly into that **same** microwave interior beside the cookies. Closing the microwave door afterward is optional for completion.
4. **Live Sensor Grounding**: Ground the microwave door handle, cavity opening, insertion axis, and target boxes strictly from live calibrated RGB observations.

## 4. Physical Challenges & Control Guidance

- **Hinged Door Swing Arc**: Pull the microwave handle along its natural circular swing path far enough open that the door stays wide open and does not rebound across the cavity opening during object insertion.
- **Ceiling-Safe Horizontal Insertion & Non-Dragging Retreat**: Approach the open microwave at mid-cavity height with wrist clearance below the upper interior ceiling, advance horizontally along the cavity axis with contact-stall detection (`horizontal_insert_and_retreat`), verify finger opening, apply a gentle ceiling-safe micro-lift, and retreat straight back along the exit axis so the gripper never drags either box back out.
- **Two-Item Packing & Distractor Separation**: Offset the cookies slightly toward one side of the microwave floor so chocolate pudding fits cleanly beside them, and reliably separate cookies and chocolate pudding from the butter distractor using `ACTION_SPACE = "ee_pose"`.
