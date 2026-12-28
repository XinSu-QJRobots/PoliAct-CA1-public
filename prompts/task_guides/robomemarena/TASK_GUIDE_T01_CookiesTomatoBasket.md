# Task Guide: `T01_CookiesTomatoBasket` (RoboMemArena Task 1)

## 1. Official Task Specification

- **Task ID**: `T01` (`T01_CookiesTomatoBasket`)
- **Memory Suite**: `Multi-Object Sequence`
- **Official Instruction (`obs.goal`)**:
  > Pick and place cookies into the basket, then pick and place tomato sauce into the same basket.

## 2. Scene & Visible Objects

- A tabletop holds **two visually identical baskets**, a **cookies** box, and a **tomato sauce** can/bottle.
- Both baskets are symmetric choices for the first placement; neither is distinguished by color, label, or fixed side.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with pinhole intrinsics and camera-to-world extrinsics) plus Franka Panda proprioception. No depth map or privileged object state is available.

## 3. Required Sequence & Memory Invariants

1. **First Placement (Flexible Basket Choice)**: Locate the **cookies** box and both baskets dynamically from live calibrated RGB, grasp the cookies cleanly, and place them inside **either** basket.
2. **Episode-Local Basket Identity Memory**: Record the chosen basket's pose in episode-local memory immediately upon confirmed placement (never hardcode left or right basket).
3. **Second Placement (Same-Basket Constraint)**: Locate the **tomato sauce** container from live RGB and place it into that **exact same** basket while keeping the cookies seated inside. Placing the two items into different baskets or dislodging the cookies fails completion.
4. **Live Sensor Grounding**: Re-localize targets dynamically across arbitrary tabletop layout shifts and handle arm occlusion by re-observing from clear overhead vantages.

## 4. Physical Challenges & Control Guidance

- **Basket Rim Clearance**: Lift each grasped object cleanly above the basket walls before lateral transit and descend vertically into the interior; shallow transits catch the rim, tip the basket, or knock the cookies out.
- **Shared Cavity Packing**: Offset the cookies slightly toward one side of the chosen basket interior so the taller tomato sauce container can land beside them stably without bouncing off the cookies or balancing on the rim.
- **Verification & Bounded Recovery**: Confirm grasp acquisition via finger separation and post-lift visual evidence, verify post-release seating inside the chosen basket, and keep trajectories compact inside the episode step budget using `ACTION_SPACE = "ee_pose"`.
