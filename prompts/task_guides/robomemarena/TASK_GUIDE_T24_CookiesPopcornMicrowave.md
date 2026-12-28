# Task Guide: `T24_CookiesPopcornMicrowave` (RoboMemArena Task 24)

## 1. Official Task Specification

- **Task ID**: `T24` (`T24_CookiesPopcornMicrowave`)
- **Memory Suite**: `Multi-Object Occlusion`
- **Official Instruction (`obs.goal`)**:
  > Put cookies into the microwave and then put popcorn into the location where the cookies were placed.

## 2. Scene & Visible Objects

- A **microwave** (starting closed) sits on the tabletop alongside a **cookies** box and a **popcorn** box.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Open Microwave Door**: Locate the microwave and door handle dynamically from live calibrated RGB (shifting the arm clear if an initial view is occluded) and pull the hinged door cleanly wide open.
2. **Place Cookies First & Remember Cavity Pose**: Localize the **cookies** box from live RGB, grasp it, insert it cleanly inside the open microwave interior, and persist the cavity pose and insertion axis in episode-local memory.
3. **Place Popcorn Second (Same Location)**: Localize the **popcorn** box from live RGB and insert it cleanly into that **same** microwave interior beside the cookies. Closing the microwave door afterward is optional for completion.
4. **Live Sensor Grounding**: Ground the microwave handle, cavity axis, and both boxes strictly from live calibrated RGB observations.

## 4. Physical Challenges & Control Guidance

- **Wide Door Opening & Cavity Fit**: Both cookies and popcorn are medium-to-bulky boxes; swing the microwave door wide open so the entrance is fully unobstructed, and place cookies cleanly to one side of the interior floor so popcorn fits beside them without jamming at the entrance.
- **Ceiling-Safe Horizontal Insertion & Non-Dragging Retreat**: Enter at mid-cavity height below the upper interior ceiling, advance smoothly with contact-stall detection (`horizontal_insert_and_retreat`), verify finger opening, apply a gentle micro-lift, and retreat straight back along the exit axis so neither box is pulled back out.
- **Verification & Step Pacing**: Verify door opening, grasps, and cavity placements visually from live RGB while keeping retries bounded inside the episode horizon using `ACTION_SPACE = "ee_pose"`.
