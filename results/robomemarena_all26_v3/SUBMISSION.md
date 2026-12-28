# PoliAct-CA1 on RoboMemArena (`robomemarena_all26_v3`)

**PoliAct-CA1** is a task-agnostic agentic policy-synthesis framework built on a two-layer separation between robot manipulation intelligence (`src/poliact/`) and a protocol-compliant sandbox, ledger, and freeze harness (`src/poliact_harness/`). On **RoboMemArena**, PoliAct-CA1 operates under **calibrated RGB-only observations** (front `agentview` + wrist `robot0_eye_in_hand` RGB and robot proprioception, with **no simulator depth, no privileged object poses, and 0 offline demonstrations**). During development, isolated task-scoped sessions synthesize modular Python policies using at most `50` budgeted Train-seed simulator rollouts per task (`seeds 100..149`, disjoint from held-out evaluation `seeds 50..99`). At test time, all 26 frozen policies run deterministically behind a single prompt-routed `BasePolicyAdapter` (`src/poliact_harness/robomemarena/adapter.py:build_adapter`) with zero model API calls and zero cross-episode memory.

- **Target Leaderboard:** RoboMemArena — **Unverified Leaderboard** (full 26-task simulation protocol).
- **Official Benchmark Revision:** `OpenHelix-Team/RoboMemArena` commit `830a31ae7c08fb99f514843275cd264a2bf36f16` (`evaluation_benchmark/scripts/run_all_tasks1_26.py`).
- **Evaluation Protocol:** `26 tasks × 50 held-out episodes` (`1,300` episodes total, `seeds 50..99`, `--max-steps 2500 --post-goal-steps 200 --fail-on-extra-pour --extra-pour-monitor-steps 30 --resize-size 256 --replan-steps 10 --num-steps-wait 10`).
- **Training Setting:** `0` offline demonstrations + up to `50` development rollouts per task on Train `seeds 100..149` (`1,221` total starts across 26 tasks; see [`attempts.sqlite3`](attempts.sqlite3)).
- **Frozen Framework & Solutions:**
  - Framework `src/poliact/`: `46` files, SHA-256 `f098c1c525356c4c21b2602322f2cbe65d69e11a96368ea3bf7d66d13b5dab66`.
  - Final Frozen Policies: [`solutions/robomemarena_all26_v3/`](../../solutions/robomemarena_all26_v3/README.md) (`26` task packages, `59` Python files, `17,432` LOC, SHA-256 `43dfb833a006f2587cfd6a64a3c57e2ab1c76ec9479ac7d1ef55b42366ce6803`).
  - Combined Frozen `code_sha256`: `97339a6f7a1bb182e3146e03cfd1853d7530ea02cf7347818e661c05c7c49a3f` (frozen `2026-12-23T17:22:56.681500+00:00`).
- **Development Model & Cost:** `gpt-6.3-astra` (`max` reasoning effort) during development (`52` isolated sessions, equivalent standard API cost `$540.56`; see [`token_usage_summary.json`](token_usage_summary.json)). **Test-time evaluation API cost: `$0`** (`0` API calls, no learned checkpoints).
- **Archived Result Files:** [`aggregate.json`](aggregate.json) · [`summary.json`](summary.json) · [`task_summary.tsv`](task_summary.tsv) · [`episodes.tsv`](episodes.tsv) · [`attempts.sqlite3`](attempts.sqlite3) · [`token_usage_summary.json`](token_usage_summary.json).

---

## Results

### Overall & Memory-Category Breakdown (`26 × 50 = 1,300` Held-Out Episodes)

| Category | Tasks | Episodes | Successes | TSR | CSR |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Sequence (`S`)** | 4 | 200 | 200 | **100.00%** | **100.00%** |
| **Occlusion (`O`)** | 11 | 550 | 550 | **100.00%** | **100.00%** |
| **Counting (`C`)** | 7 | 350 | 350 | **100.00%** | **100.00%** |
| **Transferring (`T`)** | 4 | 200 | 175 | **87.50%** | **89.50%** |
| **Overall (All 26 Tasks)** | **26** | **1,300** | **1,275** | **98.08%** | **98.38%** |

- **Perfect `50/50 (100.0%)` on `23 / 26` tasks**, including `100.00%` across every Sequence, Occlusion, and Counting task.

### Per-Task Results (`seeds 50..99`)

| Task ID | Suite | Task | Dev Starts (`<= 50`) | Held-Out TSR | Held-Out CSR |
| --- | --- | --- | ---: | ---: | ---: |
| T01 | Sequence | `T01_CookiesTomatoBasket` | 50 | `50/50 (100.0%)` | `100.00%` |
| T02 | Sequence | `T02_ButterPopcornBasket` | 26 | `50/50 (100.0%)` | `100.00%` |
| T03 | Sequence | `T03_CreamChocolateBasket` | 45 | `50/50 (100.0%)` | `100.00%` |
| T04 | Occlusion | `T04_ButterNonEmptyDrawer` | 45 | `50/50 (100.0%)` | `100.00%` |
| T05 | Occlusion | `T05_ButterEmptyDrawer` | 50 | `50/50 (100.0%)` | `100.00%` |
| T06 | Counting | `T06_PourSauceCookiesTwice` | 50 | `50/50 (100.0%)` | `100.00%` |
| T07 | Counting | `T07_PourSauceFrypanTwice` | 50 | `50/50 (100.0%)` | `100.00%` |
| T08 | Counting | `T08_ChocolateFrypanPourSauceTwice` | 42 | `50/50 (100.0%)` | `100.00%` |
| T09 | Counting | `T09_ButterFrypanPourSauceTwice` | 49 | `50/50 (100.0%)` | `100.00%` |
| T10 | Counting | `T10_PourWineMugTwice` | 47 | `50/50 (100.0%)` | `100.00%` |
| T11 | Occlusion | `T11_CookiesTopButterMiddle` | 50 | `50/50 (100.0%)` | `100.00%` |
| T12 | Occlusion | `T12_CookiesChocolateMiddleDrawer` | 47 | `50/50 (100.0%)` | `100.00%` |
| T13 | Occlusion | `T13_CookiesButterMiddleDrawer` | 50 | `50/50 (100.0%)` | `100.00%` |
| T14 | Occlusion | `T14_CookiesChocolateDrawers` | 50 | `50/50 (100.0%)` | `100.00%` |
| T15 | Counting | `T15_ButterFrypanPourMilkTwice` | 47 | `50/50 (100.0%)` | `100.00%` |
| T16 | Counting | `T16_PourMilkMugTwice` | 42 | `50/50 (100.0%)` | `100.00%` |
| T17 | Occlusion | `T17_ButterChocolateMiddleDrawer` | 44 | `50/50 (100.0%)` | `100.00%` |
| T18 | Transferring | `T18_ChocolateButterCabinet` | 50 | `49/50 (98.0%)` | `98.00%` |
| T19 | Transferring | `T19_SauceMilkJuiceCabinet` | 50 | `28/50 (56.0%)` | `64.00%` |
| T20 | Occlusion | `T20_CookiesChocolateMicrowave` | 48 | `50/50 (100.0%)` | `100.00%` |
| T21 | Occlusion | `T21_ButterChocolateMicrowave` | 46 | `50/50 (100.0%)` | `100.00%` |
| T22 | Sequence | `T22_PourSauceCookiesMicrowave` | 50 | `50/50 (100.0%)` | `100.00%` |
| T23 | Occlusion | `T23_CreamPopcornMicrowave` | 49 | `50/50 (100.0%)` | `100.00%` |
| T24 | Occlusion | `T24_CookiesPopcornMicrowave` | 50 | `50/50 (100.0%)` | `100.00%` |
| T25 | Transferring | `T25_ButterCreamPlate` | 48 | `48/50 (96.0%)` | `96.00%` |
| T26 | Transferring | `T26_ChocolateCreamPlate` | 46 | `50/50 (100.0%)` | `100.00%` |
| **Total** | **All 4 Suites** | **All 26 Tasks** | **1,221** | **`1,275/1,300 (98.08%)`** | **`98.38%`** |

---

## Method & Compliance Summary

1. **RGB-Only Observation Contract**: `src/poliact_harness/robomemarena/sanitize.py` enforces an explicit allowlist retaining only front/wrist RGB images, Panda proprioception, and task prompt, stripping all simulator ground-truth object poses (`object-state`, `*_pos`, `*_quat`, `*_to_robot0_eef_*`) with `camera_depths=False`.
2. **Task-Agnostic RGB Geometry & Control Skills (`src/poliact/`)**: Built on `poliact.perception.rgb_geometry` (calibrated ray-plane intersection, multi-view triangulation, visual change/blob utilities) and `poliact.control.visual_servo` (contact descent, tilt-pour, visual-servoing primitives), with zero simulator imports and zero task-name dispatch in `src/poliact/`.
3. **Train / Held-Out Split**: Development rollouts ran exclusively on Train `seeds 100..149` (`1,221` recorded starts in [`attempts.sqlite3`](attempts.sqlite3), all `<= 50` per task). Held-out evaluation ran on `seeds 50..99` after cryptographic freeze.

See [`../../solutions/robomemarena_all26_v3/README.md`](../../solutions/robomemarena_all26_v3/README.md) for the official `run_all_tasks1_26.py` reproduction command.
