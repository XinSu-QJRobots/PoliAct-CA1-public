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
│   ├── MULTI_AGENT_LAUNCH.md      # Multi-task paired Trainer + Blind Auditor parallel launch & orchestration guide
│   ├── SANDBOX_PROTOCOL.md        # Threat model & Check 1/2/3 protocol specification
│   └── SETUP_AND_WORKFLOW.md      # End-to-end server setup and prepare -> broker -> eval -> audit reproduction guide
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
│   └── hybrid_r10_all16_v1/       # Archived frozen final policies (94 .py files, policies_sha256=dbd8b060...) & eval repro guide
├── results/
│   └── hybrid_r10_all16_v1/       # 800-episode TEST results, SUBMISSION.md, independent Check 1/2/3 audit, ledgers & token logs
└── tests/
    ├── core/                      # Unit, DAG, tracker, control, runtime, and cleanliness tests
    └── harness/                   # Sanitization, ledger, sandbox, worker pool, blind audit, freeze, eval, and audit tests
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

## Benchmark Results (`hybrid_r10_all16_v1`)

Completed 16-task concurrent `Hybrid` study (budget `10` starts/task, `123/160` total starts, `16/16` Stage-2 Blind Code Audit `PASS`, independent Check 1 / Check 2 / Check 3 Audit **`PASS`**):

- **Overall Held-Out TEST (`800` episodes, `code_sha256 = 146e36f9…`)**: **`476 / 800` (`59.50%`)**
  - `hard`: `173 / 375` (`46.13%`) · `medium`: `164 / 225` (`72.89%`) · `easy`: `131 / 150` (`87.33%`) · `MoveCube`: `8 / 50` (`16.00%`)
- **API Cost**: Development **`$242.56`** (32 subagents + coordinator training window; see [token_usage_summary.json](results/hybrid_r10_all16_v1/token_usage_summary.json)) · Test-Time Evaluation **`$0`** (`0` model API calls).
- **Key Artifacts**:
  - Frozen final policies & reproduction guide: [solutions/hybrid_r10_all16_v1/](solutions/hybrid_r10_all16_v1/README.md)
  - Submission report & per-task scorecard: [results/hybrid_r10_all16_v1/SUBMISSION.md](results/hybrid_r10_all16_v1/SUBMISSION.md)
  - Independent official Check 1/2/3 audit report: [results/hybrid_r10_all16_v1/OFFICIAL_AUDIT_REPORT.md](results/hybrid_r10_all16_v1/OFFICIAL_AUDIT_REPORT.md)
  - Full development logs archive (34 transcripts, code history objects, hook logs, rollout/eval metadata & media manifest): [results/hybrid_r10_all16_v1/dev_logs.tar.zst](results/hybrid_r10_all16_v1/dev_logs.tar.zst) (`11.8 MiB`, verified via [dev_logs.tar.zst.sha256](results/hybrid_r10_all16_v1/dev_logs.tar.zst.sha256)).

## Engineering & Compliance Invariants

- **Strict layer separation**: `src/poliact/` must stay acyclic, task-agnostic, and free of simulator (`robomme`, `robomme_plus`, `mani_skill`) or `poliact_harness` imports.
- **No contamination or leakage**: never commit `studies/`, `.sandbox_cache/`, credentials, raw datasets, or hardcoded machine paths; all invariants are checked automatically by `pytest tests`.
- **Policy delivery unit**: each task policy lives in its own directory `policies/<Task>/` with entrypoint `policies/<Task>/policy.py`.

See [docs/FRAMEWORK_API.md](docs/FRAMEWORK_API.md) for the framework API, [docs/SANDBOX_PROTOCOL.md](docs/SANDBOX_PROTOCOL.md) for the compliance protocol, [docs/SETUP_AND_WORKFLOW.md](docs/SETUP_AND_WORKFLOW.md) for full deployment instructions, and [docs/MULTI_AGENT_LAUNCH.md](docs/MULTI_AGENT_LAUNCH.md) for parallel multi-agent launch and orchestration.
