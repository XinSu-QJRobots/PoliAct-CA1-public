# RoboMME-Plus Audit Report (PoliAct-CA1)

## 1. Conclusion

- **Overall Verdict:** **PASS**
- **Check 1 (No Forbidden Information):** **PASS**
- **Check 2 (Rollout Budget):** **PASS**
- **Check 3 (No Test-Time Optimization):** **PASS**

## 2. Scope

- **Method:** `PoliAct-CA1`
- **Setting:** `Hybrid (demo&interaction)` (per-task budget `10`)
- **Study Root:** `<REMOTE_ROOT>/studies/all16_v1`
- **Auditor & Date:** poliact-harness self-review (2026-12-11T03:20:42.786350+00:00)

## 3. Checks 1, 2, and 3

### Check 1: PASS
- Preflight isolation attestations passed: `16 / 16`
- Recorded audit events: `17084` (blocked forbidden attempts: `4`; blocked attempts indicate protection worked)
- No forbidden read observed in the inspected logs.

### Check 2: PASS
- Total Plus simulator starts: `123` across `16` tasks
- Four-way reconciliation issues: `0`

### Check 3: PASS
- Evaluated test episodes: `800` (code hash mismatches: `0`)
- Frozen `code_sha256`: `146e36f94e86a3a92c4ee2464cc60f6586b01e133c8c9aa3f3b6c34ca0979377` (`development_starts_after_freeze = 0`)

## 4. Per-Task Rollouts

| Task | Budget | Starts | Valid Train Seeds | 4-Way Reconciled | Unfinished |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BinFill` | 10 | 9 | 9 | 9 | 0 |
| `ButtonUnmask` | 10 | 6 | 6 | 6 | 0 |
| `ButtonUnmaskSwap` | 10 | 9 | 9 | 9 | 0 |
| `InsertPeg` | 10 | 9 | 9 | 9 | 0 |
| `MoveCube` | 10 | 10 | 10 | 10 | 0 |
| `PatternLock` | 10 | 6 | 6 | 6 | 0 |
| `PickHighlight` | 10 | 10 | 10 | 10 | 0 |
| `PickXtimes` | 10 | 9 | 9 | 9 | 0 |
| `RouteStick` | 10 | 9 | 9 | 9 | 0 |
| `StopCube` | 10 | 6 | 6 | 6 | 0 |
| `SwingXtimes` | 10 | 6 | 6 | 6 | 0 |
| `VideoPlaceButton` | 10 | 6 | 6 | 6 | 0 |
| `VideoPlaceOrder` | 10 | 6 | 6 | 6 | 0 |
| `VideoRepick` | 10 | 6 | 6 | 6 | 0 |
| `VideoUnmask` | 10 | 6 | 6 | 6 | 0 |
| `VideoUnmaskSwap` | 10 | 10 | 10 | 10 | 0 |

## 5. Notes

- Self-review disclosure: generated automatically from read-only study records.
