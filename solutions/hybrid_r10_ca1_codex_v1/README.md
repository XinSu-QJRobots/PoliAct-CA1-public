# Frozen Final Policies — `hybrid_r10_ca1_codex_v1`

This directory contains the immutable, Stage-2 blind-audited final policy packages produced by the `PoliAct-CA1` `ca1_codex_v1` study (`Hybrid` setting, per-task Plus rollout budget `10`, `130` total development starts, developed and blind-audited by **OpenAI Codex CLI `0.177.1`** with **`GPT-6.3-Astra` (`max` reasoning effort)**, achieving **`573 / 800 = 71.62%`** on held-out RoboMME-Plus TEST).

> **Anti-contamination notice**: Never mount `solutions/` into a fresh training sandbox (`policies/<Task>/`). This directory is strictly for frozen test reproduction and audit archival.

## Cryptographic Hashes (`frozen_evaluation.json`)

- **Combined `code_sha256`**: `ecd855b9f3b512bad28e196a65775f739428f2743c124aa9289ba61f62c30be0`
- **Framework `src/` (`63` files, byte-identical to `main`/`a3be7ef`)**: `9da0ddafeda183f024eb89430c8e2506acac75560277726c372b6a189042a998`
- **Policies `policies/` (`59` files, `13,182` LOC)**: `701884baa7cc4cfb738fe70a7dfd4ff8c362819cfb6fa5ad497289863f666fd4`

| Task | Files | LOC | Stage-2 Audited `policy_sha256` | Held-Out TEST |
| --- | ---: | ---: | --- | ---: |
| `BinFill` | 3 | 978 | `3df8da269246…` | `32/50 (64.00%)` |
| `ButtonUnmask` | 3 | 691 | `9009fd4a2955…` | `37/50 (74.00%)` |
| `ButtonUnmaskSwap` | 3 | 847 | `0584e1a4ce3a…` | `19/50 (38.00%)` |
| `InsertPeg` | 4 | 980 | `d12a82a1667d…` | `45/50 (90.00%)` |
| `MoveCube` | 6 | 1,258 | `fdfdcd1cded6…` | `17/50 (34.00%)` |
| `PatternLock` | 4 | 742 | `068b90b7831e…` | `41/50 (82.00%)` |
| `PickHighlight` | 4 | 852 | `47de994c7b87…` | `31/50 (62.00%)` |
| `PickXtimes` | 3 | 685 | `16cb87977548…` | `41/50 (82.00%)` |
| `RouteStick` | 4 | 773 | `0468bfaef8a4…` | `45/50 (90.00%)` |
| `StopCube` | 2 | 581 | `b128fa14a1f0…` | `45/50 (90.00%)` |
| `SwingXtimes` | 2 | 565 | `2e61e094a17d…` | `29/50 (58.00%)` |
| `VideoPlaceButton` | 3 | 722 | `166ffd6d3533…` | `42/50 (84.00%)` |
| `VideoPlaceOrder` | 5 | 877 | `6b5591db5088…` | `42/50 (84.00%)` |
| `VideoRepick` | 5 | 996 | `47a87ed552b2…` | `46/50 (92.00%)` |
| `VideoUnmask` | 5 | 765 | `2fb8cae43f6d…` | `29/50 (58.00%)` |
| `VideoUnmaskSwap` | 3 | 870 | `6ee48213da9c…` | `32/50 (64.00%)` |

## Reproducing the 800-Episode Held-Out Evaluation

After completing the Linux GPU host runtime setup in [`docs/SETUP_AND_WORKFLOW.md`](../../docs/SETUP_AND_WORKFLOW.md):

```bash
# 1. Prepare a fresh evaluation study root (0 training starts needed)
poliact-harness prepare \
  --study-root "$STUDY_ROOT" \
  --benchmark-root "$BENCHMARK_ROOT" \
  --method PoliAct-CA1 --setting hybrid --budget 10

# 2. Freeze exact src/ + these audited policies (supplying archived code_audits/)
poliact-harness freeze \
  --study-root "$STUDY_ROOT" \
  --framework-dir "$REPO_ROOT/src" \
  --policies-dir "$REPO_ROOT/solutions/hybrid_r10_ca1_codex_v1/policies" \
  --code-audit-root "$REPO_ROOT/results/hybrid_r10_ca1_codex_v1" \
  --episodes-per-task 50 \
  --require-code-audit

poliact-harness verify-freeze --study-root "$STUDY_ROOT"

# 3. Run all 800 held-out test episodes inside isolated per-episode bwrap sandboxes
#    (Use --workers 24 on 8xA800 for a clean single-pass run with 0 timeouts.)
TASKS="BinFill,ButtonUnmask,ButtonUnmaskSwap,InsertPeg,MoveCube,PatternLock,PickHighlight,PickXtimes,RouteStick,StopCube,SwingXtimes,VideoPlaceButton,VideoPlaceOrder,VideoRepick,VideoUnmask,VideoUnmaskSwap"
poliact-harness eval \
  --study-root "$STUDY_ROOT" \
  --runtime-root "$RUNTIME_ROOT" \
  --tasks "$TASKS" \
  --episodes 0-49 \
  --sim-python "$RUNTIME_ROOT/sim_venv/bin/python" \
  --benchmark-src "$BENCHMARK_ROOT/src" \
  --output "$STUDY_ROOT/eval_out" \
  --gpus 0,1,2,3,4,5,6,7 \
  --workers 24 \
  --episode-timeout 1800 \
  --resume
```

See [`results/hybrid_r10_ca1_codex_v1/SUBMISSION.md`](../../results/hybrid_r10_ca1_codex_v1/SUBMISSION.md) and [`results/hybrid_r10_ca1_codex_v1/OFFICIAL_AUDIT_REPORT.md`](../../results/hybrid_r10_ca1_codex_v1/OFFICIAL_AUDIT_REPORT.md) for the complete results, token/cost breakdown, and Check 1/2/3 audit evidence.
