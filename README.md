# PoliAct-CA1

Unified, task-agnostic RGB-D manipulation intelligence (`poliact`) and protocol-compliant sandboxed training, cryptographic freezing, multi-GPU evaluation, and audit-evidence harness (`poliact_harness`) for **RoboMME-Plus**.

## Architecture

`PoliAct-CA1` enforces a strict two-layer separation and an acyclic internal dependency graph (zero circular imports, zero task-name dispatch, zero simulator coupling in `src/poliact/`):

```text
PoliAct-CA1/
├── src/
│   ├── poliact/                   # Unified, task-agnostic robot intelligence framework
│   │   ├── contracts.py           #   Sensor-only types (Observation, Camera, Detection, Action, SkillResult)
│   │   ├── perception/            #   Calibrated RGB-D color, geometry, scene detection, apertures, robot & tool frames
│   │   ├── tracker/               #   Unified multi-view, multi-species RGB-D tracker package
│   │   │   ├── core/              #     8-domain, 44-parameter physical RGB-D tracking kernel
│   │   │   └── harness/           #     Multi-species shared-SceneCache skill harness + parallel offline spec sweeps
│   │   ├── control/               #   Kinematics, MotionModel, Judgment, and manipulation/contact primitives
│   │   └── runtime/               #   EpisodeContext, SandboxRobotIO (sim.sock), cached offline H5 replay, and renderers
│   └── poliact_harness/           # Protocol-compliant sandbox, broker, freeze, evaluation, and audit-evidence harness
│       ├── _ipc.py / _tree_hash.py #  Shared Unix JSON-line server/client (backlog=256), atomic writes, canonical tree hashing
│       ├── materials.py           #   Plus H5 sanitization (0444), train-only Original overlay, SHA-pinned docs
│       ├── sandbox.py             #   Permanent offline bubblewrap (--unshare-all --unshare-net) isolation + thread caps
│       ├── sim_backend.py / sim_worker.py # Persistent warm GPU worker pool, domain-affinity slots, joint_servo Panda IK
│       ├── broker.py              #   Host sim.sock gateway (aligned binary mmap IPC, session reaping, rollout publishing)
│       ├── ledger.py / audit_daemon.py / code_audit.py # SQLite ledger, content-addressed snapshots, blind code-audit gate
│       ├── freeze.py / evaluator.py / audit_report.py # Cryptographic freeze, bwrap multi-GPU TEST, Check 1/2/3 audit materials
│       └── agent_hook.py / mcp_server.py / policy_driver.py / cli.py
├── docs/
│   ├── FRAMEWORK_API.md           # Concise API contract for poliact skills and rollout replay
│   ├── LOCAL_CONTROLLER.md        # Six-slot paired CLI controller guide (Codex CLI orchestration)
│   ├── MULTI_AGENT_LAUNCH.md      # Multi-task paired Trainer + Blind Auditor parallel launch & orchestration guide
│   ├── SANDBOX_PROTOCOL.md        # Threat model & Check 1/2/3 protocol specification
│   └── SETUP_AND_WORKFLOW.md      # End-to-end server setup and prepare -> broker -> eval -> audit reproduction guide
├── tools/
│   └── orchestration/             # Host-owned six-slot paired CLI controller (read-only structured-action client)
├── examples/
│   ├── bridge_config.local.example.json # Local Linux GPU host config for sandbox-cli
│   ├── bridge_config.ssh.example.json   # Remote SSH relay config for sandbox-cli
│   ├── hook_policy.example.json         # Host-side per-session hook guardrail template
│   └── sandbox_wrapper.example.sh       # Narrow task-bound executable wrapper template
├── prompts/
│   ├── UNIVERSAL_PROMPT.md        # Generalization-driven (G(pi)) training protocol
│   ├── CODE_AUDITOR_SYSTEM_PROMPT.md # Read-only blind policy auditor prompt (enabled by default)
│   ├── SUBAGENT_SYSTEM_PROMPT.md  # Sandboxed subagent tool/hook operational rules
│   ├── SUBAGENT_LAUNCH_TEMPLATE.md # Per-task subagent launch binding template
│   ├── TASK_GUIDE_TEMPLATE.md     # Task guide template
│   └── task_guides/               # 16 audited, demo-grounded per-task public guides
├── policies/                      # Working directory for fresh sandboxed training runs (never mix with archived solutions/)
├── solutions/
│   ├── hybrid_r10_all16_v1/       # Frozen policies (Antigravity / Gemini 4 Neon xhigh, 94 .py files) & eval repro guide
│   └── hybrid_r10_ca1_codex_v1/   # Frozen policies (Codex CLI / GPT-6.3-Astra max, 59 .py files) & eval repro guide
├── results/
│   ├── hybrid_r10_all16_v1/       # 800-ep TEST results (59.50%), SUBMISSION.md, independent audit, ledgers & dev logs
│   └── hybrid_r10_ca1_codex_v1/   # 800-ep TEST results (71.62%), SUBMISSION.md, independent audit, ledgers & dev logs
└── tests/
    ├── core/                      # Unit, DAG, tracker, control, runtime, and cleanliness tests
    ├── harness/                   # Sanitization, ledger, sandbox, worker pool, blind audit, freeze, eval, and audit tests
    └── orchestration/             # Six-slot CLI controller isolation, recovery, protocol, and concurrency tests
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests
```

Verify the CLI entrypoint:

```bash
poliact-harness --help
```

## End-to-End Reproduction

Follow [docs/SETUP_AND_WORKFLOW.md](docs/SETUP_AND_WORKFLOW.md) to set up the isolated dual-venv runtime (`host_venv` + `sandbox_venv` with `bwrap`) and run the complete workflow (see [docs/MULTI_AGENT_LAUNCH.md](docs/MULTI_AGENT_LAUNCH.md) for parallel multi-task orchestration with paired Trainer and Blind Code Auditor subagents):

1. `poliact-harness prepare` — initialize ledger, sanitize public Plus H5 demos (`0444`), pin public docs, and build the Original RoboMME train-only overlay.
2. `poliact-harness broker` — launch multi-GPU `sim.sock` / `audit.sock` host sidecars.
3. `poliact-harness preflight` — attest Check 1 isolation inside `bwrap`.
4. Develop task policies under `policies/<Task>/` via `poliact-harness sandbox-cli` (supports both `"mode": "local"` on Linux GPU hosts and `"mode": "ssh"` for remote workstations) or `poliact-harness mcp-server`. By default, the blind code-audit gate (`code-audit-scan` + `record-code-audit`, guided by [prompts/CODE_AUDITOR_SYSTEM_PROMPT.md](prompts/CODE_AUDITOR_SYSTEM_PROMPT.md)) requires a matching `PASS` before the first Plus TRAIN start and before `freeze`.
5. `poliact-harness freeze` & `poliact-harness verify-freeze` — verify blind code-audit attestations (enabled by default; disable explicitly via `--no-require-code-audit`), cryptographically freeze framework + policies, and permanently lock training starts.
6. `poliact-harness eval` — run Check-3 isolated multi-GPU held-out evaluation.
7. `poliact-harness audit` — run the local Check 1 / Check 2 / Check 3 consistency self-check and compile Markdown & JSON audit materials for external inspection (does not replace official benchmark organizer auditing).

## Benchmark Results (`Hybrid`, 10 rollouts/task)

Both full 16-task `Hybrid` runs share the **exact same byte-identical `src/` framework and `prompts/`** (`16/16` Stage-2 Blind Code Audit `PASS`, independent Check 1 / Check 2 / Check 3 Official Audit **`PASS`**, `0` test-time model API calls):

| Run | Agent | Model | Reasoning Effort | Plus Starts | Held-Out TEST (`800` eps) | Easy / Med / Hard (15 tasks) | `MoveCube` | Dev API Cost (Equiv.) | Eval API Cost | Official Audit |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | :---: |
| **`hybrid_r10_ca1_codex_v1`** | **Codex CLI** (`0.177.1`) | **`GPT-6.3-Astra`** | **`max`** | `130 / 160` | **`573 / 800` (`71.62%`)** | `95.33%` / `81.33%` / `61.33%` | `17/50` (`34.00%`) | `≈$570` (`$568.74`) | `$0` | **PASS** |
| **`hybrid_r10_all16_v1`** | **Antigravity** | **`Gemini 4 Neon`** | **`xhigh`** | `123 / 160` | **`476 / 800` (`59.50%`)** | `87.33%` / `72.89%` / `46.13%` | `8/50` (`16.00%`) | `≈$240` (`$242.56`) | `$0` | **PASS** |

### Run Artifacts

- **`hybrid_r10_ca1_codex_v1` (Codex CLI · `GPT-6.3-Astra` `max` · `573 / 800 = 71.62%`, `code_sha256 = ecd855b9…`)**
  - Frozen final policies (`59` files, `13,182` LOC) & reproduction guide: [solutions/hybrid_r10_ca1_codex_v1/](solutions/hybrid_r10_ca1_codex_v1/README.md)
  - Submission report & per-task scorecard: [results/hybrid_r10_ca1_codex_v1/SUBMISSION.md](results/hybrid_r10_ca1_codex_v1/SUBMISSION.md)
  - Independent official Check 1/2/3 audit report: [results/hybrid_r10_ca1_codex_v1/OFFICIAL_AUDIT_REPORT.md](results/hybrid_r10_ca1_codex_v1/OFFICIAL_AUDIT_REPORT.md)
  - Token & equivalent API cost summary: [results/hybrid_r10_ca1_codex_v1/token_usage_summary.json](results/hybrid_r10_ca1_codex_v1/token_usage_summary.json)
  - Full development logs archive (`35` complete sessions, `2,446` code history objects, hook logs, rollout/eval metadata & media manifest): [results/hybrid_r10_ca1_codex_v1/dev_logs.tar.zst](results/hybrid_r10_ca1_codex_v1/dev_logs.tar.zst) (`20.6 MiB`, verified via [dev_logs.tar.zst.sha256](results/hybrid_r10_ca1_codex_v1/dev_logs.tar.zst.sha256)).

- **`hybrid_r10_all16_v1` (Antigravity · `Gemini 4 Neon` `xhigh` · `476 / 800 = 59.50%`, `code_sha256 = 146e36f9…`)**
  - Frozen final policies (`94` files, `40,464` LOC) & reproduction guide: [solutions/hybrid_r10_all16_v1/](solutions/hybrid_r10_all16_v1/README.md)
  - Submission report & per-task scorecard: [results/hybrid_r10_all16_v1/SUBMISSION.md](results/hybrid_r10_all16_v1/SUBMISSION.md)
  - Independent official Check 1/2/3 audit report: [results/hybrid_r10_all16_v1/OFFICIAL_AUDIT_REPORT.md](results/hybrid_r10_all16_v1/OFFICIAL_AUDIT_REPORT.md)
  - Token & API cost summary: [results/hybrid_r10_all16_v1/token_usage_summary.json](results/hybrid_r10_all16_v1/token_usage_summary.json)
  - Full development logs archive (`34` sessions, `2,123` code history objects, hook logs, rollout/eval metadata & media manifest): [results/hybrid_r10_all16_v1/dev_logs.tar.zst](results/hybrid_r10_all16_v1/dev_logs.tar.zst) (`11.8 MiB`, verified via [dev_logs.tar.zst.sha256](results/hybrid_r10_all16_v1/dev_logs.tar.zst.sha256)).

## Engineering & Compliance Invariants

- **Strict layer separation**: `src/poliact/` must stay acyclic, task-agnostic, and free of simulator (`robomme`, `robomme_plus`, `mani_skill`) or `poliact_harness` imports.
- **No contamination or leakage**: never commit `studies/`, `.sandbox_cache/`, credentials, raw datasets, or hardcoded machine paths; all invariants are checked automatically by `pytest tests`.
- **Policy delivery unit**: each task policy lives in its own directory `policies/<Task>/` with entrypoint `policies/<Task>/policy.py`.

See [docs/FRAMEWORK_API.md](docs/FRAMEWORK_API.md) for the framework API, [docs/SANDBOX_PROTOCOL.md](docs/SANDBOX_PROTOCOL.md) for the compliance protocol, [docs/SETUP_AND_WORKFLOW.md](docs/SETUP_AND_WORKFLOW.md) for full deployment instructions, [docs/MULTI_AGENT_LAUNCH.md](docs/MULTI_AGENT_LAUNCH.md) for parallel multi-agent launch and orchestration, and [docs/LOCAL_CONTROLLER.md](docs/LOCAL_CONTROLLER.md) for the six-slot paired Codex CLI controller.
