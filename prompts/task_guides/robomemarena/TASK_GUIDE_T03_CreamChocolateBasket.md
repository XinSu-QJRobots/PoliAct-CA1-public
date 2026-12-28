# Task Guide: `T03_CreamChocolateBasket` (RoboMemArena Task 3)

## 1. Official Task Specification

- **Task ID**: `T03` (`T03_CreamChocolateBasket`)
- **Memory Suite**: `Multi-Object Sequence`
- **Official Instruction (`obs.goal`)**:
  > Pick and place cream into the basket, then pick and place chocolate into the same basket.

## 2. Scene & Visible Objects

- A tabletop holds **two visually identical baskets**, a **cream cheese** box ("cream"), and a **chocolate pudding** box ("chocolate").
- Both baskets are visually symmetric choices for the first placement.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **First Placement (Flexible Basket Choice)**: Locate the **cream cheese** box and both baskets dynamically from live calibrated RGB, grasp the cream cheese, and place it into **either** basket.
2. **Episode-Local Basket Memory**: Persist the chosen basket's location in episode-local memory immediately after placing the cream cheese.
3. **Second Placement (Same-Basket Constraint)**: Locate the **chocolate pudding** box from live RGB and place it into that **exact same** basket while keeping the cream cheese seated inside.
4. **Object Discrimination**: Distinguish cream cheese from chocolate pudding reliably from live RGB packaging cues under modest lighting or pose variations.

## 4. Physical Challenges & Control Guidance

- **Compact Low-Profile Packaging**: Both cream cheese and chocolate pudding are compact rectangular cartons; align the wrist jaws across the narrow box dimension and use contact-guarded descent so the fingertips reach grasping depth cleanly without bouncing the box.
- **Rim Clearance & Shared Interior**: Clear the basket rims vertically before lateral travel, place the first box cleanly on the basket floor with spare room beside it, and lower the second box gently to avoid bouncing either item over the rim.
- **Verification & Recovery**: Confirm grasps via finger gap plus post-lift visual confirmation, verify placement via post-withdrawal RGB inspection, and keep motions smooth within the episode step budget using `ACTION_SPACE = "ee_pose"`.
