# Task Guide: `T22_PourSauceCookiesMicrowave` (RoboMemArena Task 22)

## 1. Official Task Specification

- **Task ID**: `T22` (`T22_PourSauceCookiesMicrowave`)
- **Memory Suite**: `Multi-Object Sequence` (combined with `Multi-Object Counting`)
- **Official Instruction (`obs.goal`)**:
  > Pour tomato sauce over cookies twice, then put the cookies into the microwave.

## 2. Scene & Visible Objects

- A tabletop holds a **microwave** (starting closed), a **tomato sauce** can/bottle, and a **cookies** box.
- Observations are strictly calibrated RGB-only (`front` and `wrist` cameras with intrinsics and extrinsics) plus Franka Panda proprioception, with no depth channel.

## 3. Required Sequence & Memory Invariants

1. **Exact Two-Pour Counting Stage**: Localize the **tomato sauce** container and **cookies** box from live calibrated RGB, lift the tomato sauce cleanly upright, move over the cookies, and perform **exactly two** distinct pour cycles—each tilting clearly away from upright over the cookies, followed by a full return to upright posture and a steady upright hold between pours. Track the count in episode-local memory and stop pouring immediately after count `2`.
2. **Upright Bottle Parking (Aside on Tabletop)**: Keeping the tomato sauce container **strictly upright**, place it stably aside on the open tabletop well clear of both the cookies and the microwave door swing arc before manipulating the microwave.
3. **Continuous No-Third-Pour Invariant**: Unlike short-window counting tasks, `T22` monitors for an unintended third pour **continuously through the end of the episode**. Keep the tomato sauce strictly upright during transit, release, and withdrawal, and never bump or tip it while opening the microwave or moving the cookies.
4. **Open Microwave & Insert Cookies**: Pull the microwave door wide open along its hinged swing arc, pick up the **cookies** box, and insert it cleanly inside the microwave interior. Closing the microwave door afterward is optional for completion.
5. **Live Sensor Grounding**: Ground all object, tabletop parking, and microwave poses dynamically from live calibrated RGB observations.

## 4. Physical Challenges & Control Guidance

- **Stable, Collision-Free Bottle Parking**: Lower the tomato sauce gently upright onto a clear tabletop zone outside the microwave door swing path and cookies pick corridor, confirm stable upright release, and retreat vertically before approaching the microwave.
- **Hinged Door & Horizontal Insertion**: Swing the microwave door wide open without clipping the parked bottle, then insert the cookies cleanly along the cavity axis (`horizontal_insert_and_retreat`) with verified release and non-dragging retreat.
- **Multi-Phase Horizon Discipline**: Combining two pours, bottle parking, hinged door opening, and cavity insertion spans many steps; keep every transition smooth, direct, and bounded comfortably within the episode horizon using `ACTION_SPACE = "ee_pose"`.
