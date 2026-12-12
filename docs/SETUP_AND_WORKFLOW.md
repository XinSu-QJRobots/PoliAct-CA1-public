# Deployment & End-to-End Reproduction Guide

This guide walks through setting up **PoliAct-CA1** on a Linux GPU host (plus optional remote SSH orchestration) and running the full protocol-compliant lifecycle:

```text
prepare -> broker -> preflight -> develop -> freeze -> eval -> audit
```

See [SANDBOX_PROTOCOL.md](SANDBOX_PROTOCOL.md) for the compliance threat model, [FRAMEWORK_API.md](FRAMEWORK_API.md) for the `poliact` policy API, and [MULTI_AGENT_LAUNCH.md](MULTI_AGENT_LAUNCH.md) for parallel multi-task orchestration with paired Trainer and Blind Code Auditor subagents.

---

## 1. Prerequisites

- **Linux GPU host** with NVIDIA drivers, CUDA-capable GPU(s), Python `>=3.11`, and **bubblewrap** (`bwrap`, with unprivileged user namespaces enabled).
- A local checkout of the **RoboMME-Plus** benchmark repository (`<BENCHMARK_ROOT>`, containing both `src/robomme/` and `src/robomme_plus/`, public docs, and `env_metadata/`) plus the official RoboMME-Plus training HDF5 files (`<PLUS_H5_DIR>`).
- Recommended directory layout on fast local NVMe storage (example root `/srv/poliact`):

```text
/srv/poliact/
├── repo/                      # Clean checkout of PoliAct-CA1
├── runtime/
│   ├── host_venv/             # Trusted host env (ManiSkill + robomme + robomme_plus + mplib + imageio-ffmpeg + poliact_harness)
│   ├── python-base/           # Required only when sandbox_venv is built from a non-system Python (conda/uv/pyenv)
│   └── sandbox_venv/          # Strictly isolated sandbox env (NO robomme / robomme_plus / .pth leaks)
└── studies/
    └── study_v1/              # Per-study ledger, sanitized materials, sockets, rollouts, freeze, audit
```

> `preflight` and `eval` auto-discover `runtime/` under `<study_root>/runtime`, `<study_root>/../runtime`, or `<study_root>/../../runtime`, and also accept `--runtime-root <PATH>` explicitly.

---

## 2. Environment Setup (Dual-Venv Isolation)

`PoliAct-CA1` keeps the **simulator environment** strictly separate from the **sandboxed policy environment**:

### 2.1 Host Simulator & Harness Environment (`host_venv`)

Install ManiSkill / RoboMME / RoboMME-Plus (including `mplib` for `joint_servo` Panda IK and `imageio` + `imageio-ffmpeg` for dual-camera `rollout.mp4` recording) into `host_venv`, then install `PoliAct-CA1`:

```bash
source /srv/poliact/runtime/host_venv/bin/activate
pip install -e "/srv/poliact/repo[dev]"
pip install imageio imageio-ffmpeg
```

Verify both simulator dependencies and framework unit tests before proceeding:

```bash
python -c "import mani_skill, mplib, imageio, imageio_ffmpeg, h5py, poliact, poliact_harness; print('host_venv ok')"
pytest /srv/poliact/repo/tests
```

### 2.2 Clean Sandbox Environment (`sandbox_venv`)

The sandboxed policy process runs inside `bwrap --unshare-all --unshare-net` with `sandbox_venv` mounted read-only at `/opt/poliact-env`. Because `bwrap` mounts only `/usr`, `/bin`, `/lib*`, `/opt/poliact-env`, and optionally `/opt/poliact-base`, choose the matching setup below:

#### Option A: System Python (`/usr/bin/python3.11` or `/usr/bin/python3.12`)

```bash
/usr/bin/python3.11 -m venv /srv/poliact/runtime/sandbox_venv
/srv/poliact/runtime/sandbox_venv/bin/pip install --upgrade pip
/srv/poliact/runtime/sandbox_venv/bin/pip install "h5py>=3.10" "numpy>=1.26" "opencv-python-headless>=4.9" "pillow>=10.0" "scipy>=1.11"
# Non-editable install so zero host-path .pth files exist inside sandbox_venv
/srv/poliact/runtime/sandbox_venv/bin/pip install --no-deps --no-build-isolation /srv/poliact/repo
```

#### Option B: Non-System Standalone Python (conda / uv / pyenv)

If your Python interpreter lives outside `/usr` (for example under conda or a standalone Python toolchain), copy or install a clean base Python into `/srv/poliact/runtime/python-base` (mounted by `bwrap` at `/opt/poliact-base` with an empty `site-packages` overlay), then point `sandbox_venv` symlinks and `pyvenv.cfg` at `/opt/poliact-base/bin`:

```bash
PY_VER=3.11
/srv/poliact/runtime/python-base/bin/python${PY_VER} -m venv /srv/poliact/runtime/sandbox_venv
# Install runtime packages via host pip into sandbox_venv's site-packages (zero editable .pth files)
SP="/srv/poliact/runtime/sandbox_venv/lib/python${PY_VER}/site-packages"
/srv/poliact/runtime/host_venv/bin/pip install --upgrade --target "${SP}" \
  "h5py>=3.10" "numpy>=1.26" "opencv-python-headless>=4.9" "pillow>=10.0" "scipy>=1.11"
/srv/poliact/runtime/host_venv/bin/pip install --no-deps --no-build-isolation --target "${SP}" /srv/poliact/repo

# Re-point interpreter symlinks and pyvenv.cfg to the inside-bwrap mount path /opt/poliact-base/bin
ln -sf "/opt/poliact-base/bin/python${PY_VER}" "/srv/poliact/runtime/sandbox_venv/bin/python${PY_VER}"
ln -sf "python${PY_VER}" /srv/poliact/runtime/sandbox_venv/bin/python3
ln -sf "python${PY_VER}" /srv/poliact/runtime/sandbox_venv/bin/python
sed -i 's|^home = .*|home = /opt/poliact-base/bin|' /srv/poliact/runtime/sandbox_venv/pyvenv.cfg
```

#### Verify `sandbox_venv` Cleanliness

Confirm zero editable `.pth` links remain (inside-`bwrap` importability is verified in Step 3 `preflight`):

```bash
find /srv/poliact/runtime/sandbox_venv -name "*.pth"
```

---

## 3. Step-by-Step Study Lifecycle

### Step 1: Prepare Study Materials & Ledger (`prepare`)

Initializes the transactional SQLite rollout ledger (`attempts.sqlite3`), pins the 9 official public docs with SHA-256 digests, builds the train-only Original RoboMME overlay, generates protocol fixtures, and strips `episode_metadata` from Plus training H5 demos into read-only (`0444`) sanitized files:

```bash
poliact-harness prepare \
  --study-root /srv/poliact/studies/study_v1 \
  --benchmark-root /path/to/robomme_benchmark \
  --method PoliAct-CA1 \
  --setting "demo&interaction" \
  --budget 10 \
  --plus-h5-dir /path/to/plus_train_h5
```

> Pass `--tasks BinFill StopCube ...` to restrict preparation to a subset of the 16 tasks.

### Step 2: Start Host Sidecar Broker (`broker`)

Runs the host-side Unix socket servers (`/run/poliact/sim.sock` and `/run/poliact/audit.sock`) managing a persistent warm multi-GPU simulator worker pool, aligned binary `mmap` frame IPC, budget enforcement, session reaping, and read-only rollout artifact publishing (`rollout.mp4`, `rollout_rgbd.h5`, and logs):

```bash
poliact-harness broker \
  --study-root /srv/poliact/studies/study_v1 \
  --sim-python /srv/poliact/runtime/host_venv/bin/python \
  --benchmark-src /path/to/robomme_benchmark/src \
  --ipc-dir /dev/shm/poliact_study_v1_ipc \
  --gpus 0,1,2,3 \
  --slots-per-gpu 3 \
  --max-concurrent-spawns 8 \
  --prewarm-original 4 \
  --prewarm-plus 4
```

> `--ipc-dir` on `/dev/shm` is optional (falls back to `<study_root>/ipc_frames`) and is auto-discovered via `broker_ready.json`. `--prewarm-original` / `--prewarm-plus` only preload Python libraries into idle worker processes—zero simulator environments are constructed and zero budget is consumed until an authorized `reset` arrives. For high-concurrency multi-task runs (e.g., all 16 tasks simultaneously on a 128-core host), set `"offline_workers": 8` in each task's bridge config (or `POLIACT_OFFLINE_WORKERS=8` in the `sandbox-cli` environment; both forward over SSH into `remote-op` and default to `20` per task) to avoid CPU oversubscription during offline sweeps.

When ready, the broker prints a JSON status object and writes `<study_root>/broker_ready.json`. Keep it running in a `tmux` / `screen` session during policy development.

### Step 3: Verify Isolation Preflight (`preflight`)

Run an inside-`bwrap` Check 1 attestation before starting development on each task (verifies `robomme_plus` unimportability, `/proc/self/mountinfo` cleanliness, offline network isolation, SHA-256 docs, and sanitized H5 contents):

```bash
poliact-harness preflight \
  --study-root /srv/poliact/studies/study_v1 \
  --runtime-root /srv/poliact/runtime \
  --task BinFill
```

This writes `<study_root>/audit/preflight_<Task>.json` and exits `0` only if `"passed": true`.

### Step 4: Configure Task Workspace, Smoke Test & Develop (`develop`)

1. **Seed an isolated task workspace** (only allowed public documents and empty deliverable directory):
   ```bash
   TASK=BinFill
   WS=/srv/poliact/studies/study_v1/workspaces/${TASK}
   mkdir -p "${WS}/policies/${TASK}"
   cp /srv/poliact/repo/prompts/UNIVERSAL_PROMPT.md "${WS}/"
   cp /srv/poliact/repo/docs/FRAMEWORK_API.md "${WS}/"
   cp "/srv/poliact/repo/prompts/task_guides/TASK_GUIDE_${TASK}.md" "${WS}/"
   ```

2. **Choose local or remote SSH bridge config**:
   - **Direct on Linux GPU host**: copy [examples/bridge_config.local.example.json](../examples/bridge_config.local.example.json) (`"mode": "local"`). Omit `"python_base"` if using Option A (system Python).
   - **Remote workstation over SSH**: copy [examples/bridge_config.ssh.example.json](../examples/bridge_config.ssh.example.json) (`"mode": "ssh"`).

3. **Create a task-bound executable wrapper** from [examples/sandbox_wrapper.example.sh](../examples/sandbox_wrapper.example.sh) (`chmod +x`):
   - If your coding agent supports `SessionStart` / `PreToolUse` / `PostToolUse` / `Stop` command hooks, generate host-owned guardrails via `gen-hooks` (see [examples/hook_policy.example.json](../examples/hook_policy.example.json) for per-session scoping):
     ```bash
     poliact-harness gen-hooks \
       --workspace "${WS}" \
       --audit-root /srv/poliact/studies/study_v1/audit \
       --policy-out /srv/poliact/host_config/hook_policy.json \
       --hooks-out /srv/poliact/host_config/hooks.json \
       --python /srv/poliact/runtime/host_venv/bin/python \
       --allow-command /srv/poliact/bin/poliact-sandbox-${TASK}
     ```
   - For manual execution or agents without command hooks, invoking the `sandbox-cli` wrapper directly still enforces `bwrap` isolation, budget accounting, and workspace snapshotting.

4. **Zero-budget end-to-end smoke check (optional, 0 Plus starts)**:
   To verify `bwrap -> sim.sock -> GPU sim_worker -> joint_servo IK -> rollout.mp4 / rollout_rgbd.h5` before starting real policy development, temporarily create `${WS}/policies/${TASK}/policy.py` with a minimal no-op hold:
   ```python
   from poliact.runtime import EpisodeContext

   ACTION_SPACE = "joint_servo"

   def run_episode(sim, reset_packet: dict) -> dict:
       ctx = EpisodeContext.from_sandbox(sim, reset_packet)
       ctx.hold(1)
       return {"summary": ctx.summary()}
   ```
   Then run one Original RoboMME episode (`0` Plus budget consumed) and verify `rollout.mp4` can be fetched:
   ```bash
   /srv/poliact/bin/poliact-sandbox-BinFill run-original --policy policies/BinFill --episodes 0 --workers 1
   ```
   Remove or overwrite the temporary stub before real development.

5. **Standard wrapper commands** (see [prompts/SUBAGENT_SYSTEM_PROMPT.md](../prompts/SUBAGENT_SYSTEM_PROMPT.md) and [prompts/SUBAGENT_LAUNCH_TEMPLATE.md](../prompts/SUBAGENT_LAUNCH_TEMPLATE.md)):
   ```bash
   # Check remaining Plus budget and released training episodes (0 starts)
   /srv/poliact/bin/poliact-sandbox-BinFill plus-status

   # Run offline H5 replay or checks inside bwrap (0 starts)
   /srv/poliact/bin/poliact-sandbox-BinFill exec -- /opt/poliact-env/bin/python -c 'import poliact; print("ok")'

   # Run unlimited Original RoboMME training rollouts (0 Plus starts)
   /srv/poliact/bin/poliact-sandbox-BinFill run-original --policy policies/BinFill --episodes 0-4 --workers 3

   # Run budgeted RoboMME-Plus TRAIN rollouts (<= 10 starts total per task)
   /srv/poliact/bin/poliact-sandbox-BinFill run-plus-train --policy policies/BinFill --episodes 0,1,2 --workers 3

   # Fetch published rollout video or logs into local .sandbox_cache/
   /srv/poliact/bin/poliact-sandbox-BinFill fetch-artifact --source rollouts --rel-path BinFill/attempt_0001/rollout.mp4
   ```

6. **Blind Code-Audit Gate (Enabled by Default)**:
   By default, `sandbox-cli run-plus-train` (before a task's first Plus TRAIN start, `used == 0`) and `poliact-harness freeze` enforce a hash-bound blind code audit attestation matching the current `policies/<Task>/` tree (`policy_sha256`). Pair a read-only auditor session guided by [prompts/CODE_AUDITOR_SYSTEM_PROMPT.md](../prompts/CODE_AUDITOR_SYSTEM_PROMPT.md) (optionally enforcing `"read_only": true` and `"allowed_message_recipients"` in `hook_policy.json`) using the two host audit commands:
   ```bash
   # 1. Extract objective AST signals and current policy_sha256
   poliact-harness code-audit-scan --policy "${WS}/policies/${TASK}"

   # 2. Record host-owned PASS/REJECT attestation bound to policy_sha256
   poliact-harness record-code-audit \
     --audit-root /srv/poliact/studies/study_v1/audit \
     --task "${TASK}" \
     --stage stage1_pre_plus \
     --verdict PASS \
     --policy "${WS}/policies/${TASK}" \
     --summary "No blockers found under G(pi)"
   ```
   To disable the gate explicitly during standalone/scripted runs, set `"require_code_audit_gate": false` in your bridge config and pass `--no-require-code-audit` to `poliact-harness freeze`.

> `poliact-harness mcp-server --mode local|ssh` is also available if you prefer integrating over stdio MCP instead of the wrapper CLI.

### Step 5: Collect Policies & Cryptographic Freeze (`freeze` & `verify-freeze`)

Stop the training broker, assemble each finalized task folder `policies/<Task>/` (with entrypoint `policy.py`, excluding `.sandbox_cache/` and temporary scripts) into a clean directory, ensure each finalized policy has a matching `PASS` in `<study_root>/audit/code_audits/<Task>.jsonl` (or pass `--code-audit-root` / `--no-require-code-audit`), and freeze the study (permanently disabling further Plus training starts):

```bash
FINAL_POL=/srv/poliact/studies/study_v1/final_policies
mkdir -p "${FINAL_POL}"
for task in BinFill StopCube; do
  cp -r "/srv/poliact/studies/study_v1/workspaces/${task}/policies/${task}" "${FINAL_POL}/${task}"
done

# Pass repo/src so frozen_framework contains the poliact/ and poliact_harness/ package roots
poliact-harness freeze \
  --study-root /srv/poliact/studies/study_v1 \
  --framework-dir /srv/poliact/repo/src \
  --policies-dir "${FINAL_POL}" \
  --episodes-per-task 50

poliact-harness verify-freeze \
  --study-root /srv/poliact/studies/study_v1
```

### Step 6: Held-Out Multi-GPU Frozen Evaluation (`eval`)

Runs every held-out test episode inside a fresh per-episode `bwrap` container with `UNIQUE(task, episode)` accounting and pre/post-episode SHA-256 verification (supports `--resume` after interruption; never records `rollout_rgbd.h5` on `plus_test`):

```bash
poliact-harness eval \
  --study-root /srv/poliact/studies/study_v1 \
  --runtime-root /srv/poliact/runtime \
  --tasks BinFill,StopCube \
  --episodes 0-49 \
  --sim-python /srv/poliact/runtime/host_venv/bin/python \
  --benchmark-src /path/to/robomme_benchmark/src \
  --output /srv/poliact/studies/study_v1/eval_out \
  --gpus 0,1,2,3 \
  --workers 12
```

### Step 7: Local Consistency Self-Check & Audit Materials (`audit`)

If you developed over SSH with local host hooks, copy your local hook event log to `<study_root>/audit/agent_hook_events.jsonl` first so the Check 1 materials account for both host and workstation events. Then run the local self-check and compile the 5-section Check 1 / Check 2 / Check 3 audit materials:

```bash
poliact-harness audit \
  --study-root /srv/poliact/studies/study_v1 \
  --method PoliAct-CA1 \
  --json-out /srv/poliact/studies/study_v1/audit_summary.json \
  --md-out /srv/poliact/studies/study_v1/AUDIT_REPORT.md
```

Exits `0` only when all local consistency checks pass (`overall_verdict == "PASS"`). Note that `poliact-harness audit` is a local self-check and evidence-packaging tool—not an official final benchmark audit; its outputs are packaged alongside `attempts.sqlite3`, `evaluation_attempts.sqlite3`, `frozen_evaluation.json`, `audit/preflight_*.json`, hook event logs, and rollout records as **audit materials** for external or official organizer inspection.
