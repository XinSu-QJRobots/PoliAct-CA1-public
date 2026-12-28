# Task Guide: `T18_ChocolateButterCabinet` (RoboMemArena Task 18)

## 1. Official Task Specification

- **Task ID**: `T18` (`T18_ChocolateButterCabinet`)
- **Memory Suite**: `Multi-Object Transferring`
- **Official Instruction (`obs.goal`)**:
  > Pick and place chocolate and butter from cabinet1 to cabinet2, respectively.

## 2. Scene & Visible Objects

- **Two wooden cabinets** sit on the tabletop alongside tabletop distractors (a **plate** and a **ketchup** bottle).
- **Chocolate pudding** ("chocolate") and **butter** start together **on top of** one cabinet (`cabinet1`, source), while the top surface of the other cabinet (`cabinet2`, destination) starts empty.
- Because both packages spawn closely together on the elevated top surface of `cabinet1`, initial settling can leave them resting flush side-by-side or occasionally knock a box off the cabinet top onto the surrounding tabletop.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Dynamic Cabinet Role Assignment**: At episode start, locate both wooden cabinet tops dynamically from live calibrated front and wrist RGB observations, determine which cabinet is the occupied source (`cabinet1`) and which is the empty destination (`cabinet2`), and store both cabinet top poses and support heights in episode-local memory. **Never hardcode which side is `cabinet1` or `cabinet2`.**
2. **Strict Transfer Order (`chocolate → butter`)**:
   - First locate **chocolate pudding** (scanning the top of `cabinet1`, and also checking the surrounding tabletop if it settled off the edge), grasp it cleanly, and place it onto the top surface of `cabinet2`.
   - Next locate **butter** (again checking `cabinet1` and, if displaced, the surrounding tabletop), grasp it cleanly, and place it onto the top surface of `cabinet2` beside the chocolate pudding.
3. **Top-Surface Transfer Only**: Relocate both items between the elevated cabinet top surfaces; no drawer actuation is required.

## 4. Physical Challenges & Control Guidance

- **Adjacent Touching Packages & Displaced Tabletop Recovery**: On `cabinet1`, chocolate pudding and butter often sit tightly side-by-side so a naive descent clips the neighbor; choose jaw orientation (`yaw_candidates`) that clears the adjacent box or grasp cleanly from slightly higher, and if an item starts or falls on the lower tabletop, re-localize it cleanly at tabletop height and recover it onto `cabinet2`.
- **Elevated Support Height & High-Clearance Transit**: Triangulate the elevated cabinet top height accurately from calibrated multi-view RGB (rather than assuming tabletop height), lift cleanly above the elevated surface before lateral transit (`safe_transit_move`), and use contact-guarded placement (`guarded_descent=True`) onto well-separated spots on `cabinet2` so placing butter never nudges chocolate off the edge.
- **Release & Seating Verification**: Verify finger opening before vertical withdrawal (if fingers snag, relieve slight downward load and re-open), inspect `cabinet2` via RGB to confirm each item stayed seated on top, and run compactly within the episode horizon using `ACTION_SPACE = "ee_pose"`.
