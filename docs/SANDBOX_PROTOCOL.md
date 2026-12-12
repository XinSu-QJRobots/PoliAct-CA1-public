# Compliant Development, Rollout Accounting, and Evaluation Protocol

`poliact_harness` implements the three compliance requirements of the RoboMME-Plus agentic development protocol without unnecessary operational friction:

1. **Check 1 — No Forbidden Information**:
   - The coding agent and every candidate policy process execute inside an OS-isolated sandbox (`bwrap --unshare-all --unshare-net --cap-drop ALL` on Linux, paired with OS Seatbelt + fail-closed `PreToolUse` hooks when driven by an IDE/desktop agent).
   - `robomme_plus` source, installed copies, `env_metadata/test/`, raw Plus H5 files, host credentials, and prior solutions are omitted from the sandbox mount namespace.
   - Public Plus training demonstrations are published as read-only (`0444`) sanitized H5 files with `episode_*/setup/episode_metadata` removed and verified across all HDF5 groups, datasets, links, and attributes.
   - Every session executes an automated preflight probe (`preflight_attestation.json`) inside the sandbox confirming `importlib.util.find_spec("robomme_plus") is None`, absence of test metadata paths, network unreachability, and SHA-256 verification of mounted public docs and sanitized demos.

2. **Check 2 — Transactional Rollout Budget (`<= 10` starts/task)**:
   - A single host-side SQLite ledger (`attempts.sqlite3`, `PRAGMA synchronous=FULL`, `BEGIN IMMEDIATE`, `accounting_version=2`) tracks every Plus simulator start across all seeds, workers, and resumed sessions.
   - Before constructing any simulator environment, the host broker snapshots the candidate workspace (`followlinks=False`) into a content-addressed object store (`history/objects/<sha256>`), verifies the budget and released training seed, debits the start transactionally, and enforces single-attempt resets (`limit_reset_attempts(1)`).
   - Failed setups, crashes, timeouts, and early stops remain permanently counted and are written to per-rollout `attempt.json`, `events.jsonl`, and `outcome.json` for four-way reconciliation.
   - Original RoboMME training rollouts execute through a separate clean `robomme`-only worker and are logged independently under `original_rollouts/` without consuming Plus budget. During development (`original` and `plus_train` only; strictly disabled on `plus_test`), the host publishes each task's own public rollout artifacts read-only (`0444`) under `/sandbox/rollouts/<Task>/` (`rollout.mp4`, `rollout_rgbd.h5` containing public sensor frames only, and structured logs).

3. **Check 3 — Cryptographic Freeze & Zero Test-Time Optimization**:
   - `poliact-harness freeze` archives immutable copies of the framework, task policies, prompts, runtime configuration, and `development_attempt_count` into `frozen_evaluation.json` and permanently disables further Plus training starts on that study.
   - `poliact-harness eval` executes each test episode in an isolated per-episode worker, verifies `start_code_sha256 == end_code_sha256` and `development_starts_after_freeze == 0`, enforces `UNIQUE(task, episode)` in `evaluation_attempts.sqlite3`, and prevents any cross-episode state carryover.

## Host-Side Sidecar Architecture

Communication across the sandbox boundary uses two narrow host-owned Unix domain sockets mounted under `/run/poliact/`:

| Socket | Host Service | Boundary Contract |
|---|---|---|
| `/run/poliact/sim.sock` | `SimulatorBroker` | Accepts `status`, `reset`, `observe`, `step`, `close` for `original` (unlimited) and `plus_train` (budgeted); returns only public RGB-D, camera calibration, proprioception, language goal, step limits, and terminal/error strings. |
| `/run/poliact/audit.sock` | `AuditDaemon` | Records fail-closed tool lifecycle events and content-addressed workspace snapshots (`history/objects/<sha256>`). |
