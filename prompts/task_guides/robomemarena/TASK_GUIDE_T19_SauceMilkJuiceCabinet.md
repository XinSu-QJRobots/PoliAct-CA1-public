# Task Guide: `T19_SauceMilkJuiceCabinet` (RoboMemArena Task 19)

## 1. Official Task Specification

- **Task ID**: `T19` (`T19_SauceMilkJuiceCabinet`)
- **Memory Suite**: `Multi-Object Transferring`
- **Official Instruction (`obs.goal`)**:
  > Pick and place tomato sauce, milk, and orange juice from cabinet1 to cabinet2, in that order.

## 2. Scene & Visible Objects

- **Two wooden cabinets** sit on the tabletop alongside a tabletop distractor **plate**.
- Three tall containers—**tomato sauce** (cylindrical can with green/red label and metallic lid), **milk** (red-and-white gable carton), and **orange juice** (orange/yellow gable carton)—start **crowded on top of** one cabinet (`cabinet1`, source), while the top surface of the other cabinet (`cabinet2`, destination) starts empty.
- **Important Crowded-Settling Physics**: Because three tall containers initialize closely packed on the compact elevated top of `cabinet1`, initial settling can leave all three standing tightly on `cabinet1`, OR tip/knock one or more containers onto their sides or onto the **surrounding tabletop** (to the side of, in front of, or between the two cabinets).
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Dynamic Cabinet Role Assignment**: At episode start, combine wide **front-camera** scene context with calibrated **wrist** views to localize both cabinet tops, identify the source (`cabinet1`) and empty destination (`cabinet2`), and store both cabinet top poses and elevations in episode-local memory. **Never hardcode which side is `cabinet1` or `cabinet2`.** Remember that if items settled off `cabinet1` onto the surrounding tabletop, cabinet identity can be inferred from which cabinet still holds items or lies closest to the initial cluster of containers (never mis-assigning the empty cabinet as source because a fallen carton sits between the two cabinets).
2. **Strict Three-Item Ordering (`tomato sauce → milk → orange juice`)**:
   - Transfer **tomato sauce** first onto the top surface of `cabinet2`.
   - Transfer **milk** second onto the top surface of `cabinet2`.
   - Transfer **orange juice** third onto the top surface of `cabinet2`.
3. **Top-Surface Placement Only**: Relocate all three containers onto the elevated top surface of `cabinet2`; no drawer actuation is required.
4. **Full-Workspace Awareness (Cabinet Top + Tabletop + Fallen Poses)**: For each target item in order, search `cabinet1`'s top first and seamlessly search the surrounding tabletop (using front-camera cues refined by calibrated wrist views) whenever the target is not standing on `cabinet1`, handling both **upright** and **fallen/sideways** poses cleanly.

## 4. Physical Challenges & Control Guidance

- **Collision-Free Vertical Lift Over Tall Neighbors (Critical)**: Standing tall containers on `cabinet1` sit very close together. Always lift a grasped container **straight up cleanly above the full height of neighboring tall cartons** before starting any horizontal transit, and plan lateral clearance around standing neighbors so carrying tomato sauce or milk never clips and knocks orange juice off `cabinet1`.
- **Neighbor-Aware Grasp Orientation & Fallen-Item Recovery**: On crowded cabinet tops, select jaw orientations (`yaw_candidates`) that keep both fingertips clear of adjacent containers. When a container lies sideways on the tabletop (possibly near a cabinet wall), estimate its footprint and narrow grasp axis from calibrated wrist views, approach with wall clearance, verify grasp via finger width and post-lift RGB confirmation, and lift cleanly above the elevated destination cabinet before crossing over.
- **Spaced Three-Slot Layout on `cabinet2`**: Plan three well-separated, reachable landing zones across the interior of `cabinet2`'s top (accounting for a wider footprint if a fallen carton is placed horizontally), descend gently with contact guarding (`guarded_descent=True`), verify clean release and seating before moving to the next item, and pace all three transfers cleanly within the episode step budget using `ACTION_SPACE = "ee_pose"`.
