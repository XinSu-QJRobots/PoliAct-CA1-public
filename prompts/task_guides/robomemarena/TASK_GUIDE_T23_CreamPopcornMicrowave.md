# Task Guide: `T23_CreamPopcornMicrowave` (RoboMemArena Task 23)

## 1. Official Task Specification

- **Task ID**: `T23` (`T23_CreamPopcornMicrowave`)
- **Memory Suite**: `Multi-Object Occlusion`
- **Official Instruction (`obs.goal`)**:
  > Put cream into the microwave and then put popcorn into the location where the cream was placed.

## 2. Scene & Visible Objects

- A **microwave** (starting closed) sits on the tabletop alongside a **cream cheese** box ("cream") and a **popcorn** box.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Open Microwave Door**: Locate the microwave body and door handle dynamically from live calibrated RGB and swing the hinged door wide open.
2. **Place Cream First & Remember Cavity Pose**: Localize **cream cheese** from live RGB, grasp it cleanly, insert it inside the open microwave interior, and store the microwave cavity pose and insertion axis in episode-local memory.
3. **Place Popcorn Second (Same Location)**: Localize the **popcorn** box from live RGB and insert it cleanly into that **same** microwave interior beside the cream cheese. Closing the microwave door afterward is optional for completion.
4. **Live Sensor Grounding**: Derive microwave handle, cavity opening, insertion axis, and both object poses strictly from live calibrated RGB observations.

## 4. Physical Challenges & Control Guidance

- **Wide Door Swing & Bulky Popcorn Clearance**: Open the microwave door wide along its hinged arc so the wider popcorn box passes smoothly through the entrance without catching the door or upper rim.
- **Two-Item Cavity Packing**: Seat the compact cream cheese box clearly toward one side of the microwave floor (using `horizontal_insert_and_retreat` so withdrawal does not drag it back out), leaving clean space beside it for the bulkier popcorn box.
- **Grasp Alignment & Bounded Recovery**: Align wrist jaws cleanly across the narrow width of each box, verify grasp acquisition via finger gap plus post-lift visual confirmation, and keep motions compact within the episode step budget using `ACTION_SPACE = "ee_pose"`.
