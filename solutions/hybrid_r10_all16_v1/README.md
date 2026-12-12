# Frozen Final Policies — `hybrid_r10_all16_v1`

This directory contains the immutable, Stage-2 blind-audited final policy packages produced by the `PoliAct-CA1` `all16_v1` study (`Hybrid` setting, per-task Plus rollout budget `10`, `123` total development starts, **`476 / 800 = 59.50%`** on held-out RoboMME-Plus TEST).

> **Anti-contamination notice**: Never mount `solutions/` into a fresh training sandbox (`policies/<Task>/`). This directory is strictly for frozen test reproduction and audit archival.

## Cryptographic Hashes (`frozen_evaluation.json`)

- **Combined `code_sha256`**: `146e36f94e86a3a92c4ee2464cc60f6586b01e133c8c9aa3f3b6c34ca0979377`
- **Framework `src/` (`69` files)**: `b9a5fac8eb6774382215db9db65df23f9e8824ac6ca8714c67115912e6998532`
- **Policies `policies/` (`94` files)**: `dbd8b06037917bdaae8927e81407ea5abd9b3fe52aadaba4b0611f689eb430d2`

| Task | Files | Stage-2 Audited `policy_sha256` | Held-Out TEST |
| --- | ---: | --- | ---: |
| `BinFill` | 6 | `b994d7e1c239…` | `45/50 (90.00%)` |
| `ButtonUnmask` | 4 | `979ac25f096c…` | `34/50 (68.00%)` |
| `ButtonUnmaskSwap` | 7 | `f8b7519d6f44…` | `9/50 (18.00%)` |
| `InsertPeg` | 5 | `700e65d6adc9…` | `36/50 (72.00%)` |
| `MoveCube` | 8 | `5108a8e49bf0…` | `8/50 (16.00%)` |
| `PatternLock` | 6 | `5d637bcf0785…` | `33/50 (66.00%)` |
| `PickHighlight` | 5 | `8dfc01bde216…` | `32/50 (64.00%)` |
| `PickXtimes` | 6 | `835ed6e20654…` | `28/50 (56.00%)` |
| `RouteStick` | 5 | `d8ca8cab0608…` | `35/50 (70.00%)` |
| `StopCube` | 5 | `e5b4217210bf…` | `44/50 (88.00%)` |
| `SwingXtimes` | 5 | `416581209af2…` | `29/50 (58.00%)` |
| `VideoPlaceButton` | 7 | `733ea3405e82…` | `21/50 (42.00%)` |
| `VideoPlaceOrder` | 7 | `eeee7926a6cf…` | `19/50 (38.00%)` |
| `VideoRepick` | 6 | `38fad193b3a1…` | `42/50 (84.00%)` |
| `VideoUnmask` | 6 | `3c45782cb63f…` | `34/50 (68.00%)` |
| `VideoUnmaskSwap` | 6 | `857fdf0498ec…` | `27/50 (54.00%)` |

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
  --policies-dir "$REPO_ROOT/solutions/hybrid_r10_all16_v1/policies" \
  --code-audit-root "$REPO_ROOT/results/hybrid_r10_all16_v1" \
  --episodes-per-task 50 \
  --require-code-audit

poliact-harness verify-freeze --study-root "$STUDY_ROOT"

# 3. Run all 800 held-out test episodes inside isolated per-episode bwrap sandboxes
#    (Use --workers 24 on 8xA800 to avoid cold-start semaphore queueing past 300s.)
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

See [`results/hybrid_r10_all16_v1/SUBMISSION.md`](../../results/hybrid_r10_all16_v1/SUBMISSION.md) and [`results/hybrid_r10_all16_v1/OFFICIAL_AUDIT_REPORT.md`](../../results/hybrid_r10_all16_v1/OFFICIAL_AUDIT_REPORT.md) for the complete results, token/cost breakdown, and Check 1/2/3 audit evidence.
