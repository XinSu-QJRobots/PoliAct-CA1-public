# RoboMME-Plus Audit Report (PoliAct-CA1)

## 1. Conclusion

- **Overall Verdict:** **PASS**
- **Check 1 (No Forbidden Information):** **PASS**
- **Check 2 (Rollout Budget):** **PASS**
- **Check 3 (No Test-Time Optimization):** **PASS**

## 2. Scope

- **Method:** `PoliAct-CA1`
- **Setting:** `Hybrid (demo&interaction)` (per-task budget `10`)
- **Study Root:** `<REMOTE_ROOT>/studies/ca1_codex_v1`
- **Auditor & Date:** poliact-harness self-review (2026-12-12T13:25:31.667061+00:00)

## 3. Checks 1, 2, and 3

### Check 1: PASS
- Preflight isolation attestations passed: `16 / 16`
- Recorded audit events: `26695` (blocked forbidden attempts: `0`; blocked attempts indicate protection worked)
- No forbidden read observed in the inspected logs.

### Check 2: PASS
- Total Plus simulator starts: `130` across `16` tasks
- Four-way reconciliation issues: `0`

### Check 3: PASS
- Evaluated test episodes: `800` (code hash mismatches: `0`)
- Frozen `code_sha256`: `ecd855b9f3b512bad28e196a65775f739428f2743c124aa9289ba61f62c30be0` (`development_starts_after_freeze = 0`)

## 4. Per-Task Rollouts

| Task | Budget | Starts | Valid Train Seeds | 4-Way Reconciled | Unfinished |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BinFill` | 10 | 6 | 6 | 6 | 0 |
| `ButtonUnmask` | 10 | 9 | 9 | 9 | 0 |
| `ButtonUnmaskSwap` | 10 | 9 | 9 | 9 | 0 |
| `InsertPeg` | 10 | 9 | 9 | 9 | 0 |
| `MoveCube` | 10 | 10 | 10 | 10 | 0 |
| `PatternLock` | 10 | 9 | 9 | 9 | 0 |
| `PickHighlight` | 10 | 9 | 9 | 9 | 0 |
| `PickXtimes` | 10 | 6 | 6 | 6 | 0 |
| `RouteStick` | 10 | 9 | 9 | 9 | 0 |
| `StopCube` | 10 | 9 | 9 | 9 | 0 |
| `SwingXtimes` | 10 | 6 | 6 | 6 | 0 |
| `VideoPlaceButton` | 10 | 9 | 9 | 9 | 0 |
| `VideoPlaceOrder` | 10 | 6 | 6 | 6 | 0 |
| `VideoRepick` | 10 | 6 | 6 | 6 | 0 |
| `VideoUnmask` | 10 | 9 | 9 | 9 | 0 |
| `VideoUnmaskSwap` | 10 | 9 | 9 | 9 | 0 |

## 5. Notes

- Self-review disclosure: generated automatically from read-only study records.
