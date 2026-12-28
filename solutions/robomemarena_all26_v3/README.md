# Frozen Final Policies — `robomemarena_all26_v3`

This directory contains the immutable frozen final policy packages produced by the `PoliAct-CA1` **`robomemarena_all26_v3`** study on **RoboMemArena** (`0` offline demonstrations, `<= 50` Train-seed development rollouts per task on `seeds 100..149`, `1,221` total development starts, pure calibrated front + wrist RGB and proprioception only, achieving **`1,275 / 1,300 = 98.08% TSR`** and **`98.38% CSR`** on official held-out `seeds 50..99`).

> **Anti-contamination notice**: Never mount `solutions/` into a fresh training sandbox (`policies/<Task>/`). This directory is strictly for frozen held-out reproduction and audit archival.

## Cryptographic Hashes (`frozen_evaluation.json`)

- **Combined `code_sha256`**: `97339a6f7a1bb182e3146e03cfd1853d7530ea02cf7347818e661c05c7c49a3f`
- **Framework `src/poliact/` (`46` files, byte-identical to `src/poliact/` on this branch)**: `f098c1c525356c4c21b2602322f2cbe65d69e11a96368ea3bf7d66d13b5dab66`
- **Policies `policies/` (`26` task packages, `59` `.py` files, `17,432` LOC)**: `43dfb833a006f2587cfd6a64a3c57e2ab1c76ec9479ac7d1ef55b42366ce6803`
- **External dependencies**: `{}` (zero learned checkpoints, zero model API calls at test time)
- **Frozen timestamp (UTC)**: `2026-12-23T17:22:56.681500+00:00`

## Official Held-Out Reproduction (`OpenHelix-Team/RoboMemArena`)

These policies run unmodified against the official `OpenHelix-Team/RoboMemArena` evaluator (`commit 830a31ae7c08fb99f514843275cd264a2bf36f16`) via the unified prompt-routed adapter (`src/poliact_harness/robomemarena/adapter.py:build_adapter`), which strips all privileged simulator object-state keys (`sanitize.py`) and enforces per-episode memory reset:

```bash
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH="<POLIACT_REPO>/src:<ROBOMEMARENA_REPO>/evaluation_benchmark:<ROBOMEMARENA_REPO>/evaluation_benchmark/libero_fork:${PYTHONPATH}"

python "<ROBOMEMARENA_REPO>/evaluation_benchmark/scripts/run_all_tasks1_26.py" \
  --adapter-spec "<POLIACT_REPO>/src/poliact_harness/robomemarena/adapter.py:build_adapter" \
  --adapter-kwargs '{"policies_dir": "<POLIACT_REPO>/solutions/robomemarena_all26_v3/policies"}' \
  --task-start 1 \
  --task-end 26 \
  --num-trials-per-task 50 \
  --max-steps 2500 \
  --post-goal-steps 200 \
  --fail-on-extra-pour \
  --extra-pour-monitor-steps 30 \
  --resize-size 256 \
  --replan-steps 10 \
  --num-steps-wait 10 \
  --seed 50 \
  --out-root "<EVAL_OUT_DIR>"
```

Because `eval_tasks2_26.py` seeds each episode independently (`current_seed = seed + ep`, resetting both environment and adapter), evaluation may also be sharded across GPUs by `--task-start` / `--task-end` or `--seed` / `--num-trials-per-task`.

## Policy Inventory (`26` Tasks, `59` Python Files)

| Task ID | Suite | Policy Directory | Held-Out TSR (`seeds 50..99`) | Held-Out CSR |
| --- | --- | --- | ---: | ---: |
| T01 | Sequence | `policies/T01_CookiesTomatoBasket/` | `50/50 (100.0%)` | `100.00%` |
| T02 | Sequence | `policies/T02_ButterPopcornBasket/` | `50/50 (100.0%)` | `100.00%` |
| T03 | Sequence | `policies/T03_CreamChocolateBasket/` | `50/50 (100.0%)` | `100.00%` |
| T04 | Occlusion | `policies/T04_ButterNonEmptyDrawer/` | `50/50 (100.0%)` | `100.00%` |
| T05 | Occlusion | `policies/T05_ButterEmptyDrawer/` | `50/50 (100.0%)` | `100.00%` |
| T06 | Counting | `policies/T06_PourSauceCookiesTwice/` | `50/50 (100.0%)` | `100.00%` |
| T07 | Counting | `policies/T07_PourSauceFrypanTwice/` | `50/50 (100.0%)` | `100.00%` |
| T08 | Counting | `policies/T08_ChocolateFrypanPourSauceTwice/` | `50/50 (100.0%)` | `100.00%` |
| T09 | Counting | `policies/T09_ButterFrypanPourSauceTwice/` | `50/50 (100.0%)` | `100.00%` |
| T10 | Counting | `policies/T10_PourWineMugTwice/` | `50/50 (100.0%)` | `100.00%` |
| T11 | Occlusion | `policies/T11_CookiesTopButterMiddle/` | `50/50 (100.0%)` | `100.00%` |
| T12 | Occlusion | `policies/T12_CookiesChocolateMiddleDrawer/` | `50/50 (100.0%)` | `100.00%` |
| T13 | Occlusion | `policies/T13_CookiesButterMiddleDrawer/` | `50/50 (100.0%)` | `100.00%` |
| T14 | Occlusion | `policies/T14_CookiesChocolateDrawers/` | `50/50 (100.0%)` | `100.00%` |
| T15 | Counting | `policies/T15_ButterFrypanPourMilkTwice/` | `50/50 (100.0%)` | `100.00%` |
| T16 | Counting | `policies/T16_PourMilkMugTwice/` | `50/50 (100.0%)` | `100.00%` |
| T17 | Occlusion | `policies/T17_ButterChocolateMiddleDrawer/` | `50/50 (100.0%)` | `100.00%` |
| T18 | Transferring | `policies/T18_ChocolateButterCabinet/` | `49/50 (98.0%)` | `98.00%` |
| T19 | Transferring | `policies/T19_SauceMilkJuiceCabinet/` | `28/50 (56.0%)` | `64.00%` |
| T20 | Occlusion | `policies/T20_CookiesChocolateMicrowave/` | `50/50 (100.0%)` | `100.00%` |
| T21 | Occlusion | `policies/T21_ButterChocolateMicrowave/` | `50/50 (100.0%)` | `100.00%` |
| T22 | Sequence | `policies/T22_PourSauceCookiesMicrowave/` | `50/50 (100.0%)` | `100.00%` |
| T23 | Occlusion | `policies/T23_CreamPopcornMicrowave/` | `50/50 (100.0%)` | `100.00%` |
| T24 | Occlusion | `policies/T24_CookiesPopcornMicrowave/` | `50/50 (100.0%)` | `100.00%` |
| T25 | Transferring | `policies/T25_ButterCreamPlate/` | `48/50 (96.0%)` | `96.00%` |
| T26 | Transferring | `policies/T26_ChocolateCreamPlate/` | `50/50 (100.0%)` | `100.00%` |
| **Total** | **All 4 Suites** | **`26` tasks (`59` files, `17,432` LOC)** | **`1,275/1,300 (98.08%)`** | **`98.38%`** |

Full evaluation summaries, per-episode scores, and training ledger are archived in [`../../results/robomemarena_all26_v3/`](../../results/robomemarena_all26_v3/SUBMISSION.md).
