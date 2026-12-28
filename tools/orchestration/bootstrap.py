"""Create and verify host-owned per-study inputs. No client or simulator is run here."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
from typing import Any
from urllib.parse import urlsplit

from poliact_harness import TASKS
from poliact_harness.robomemarena.tasks import SUITES
from poliact_harness._ipc import atomic_write_bytes, utc_now
from poliact_harness.materials import sha256_file

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = {
    "README.md": "src/robomme_plus/README.md",
    "PUBLIC_RULES.md": "scripts/plus_eval/benchmark_io/prompts/current/PUBLIC_RULES.md",
}
COMMON = {"UNIVERSAL_PROMPT.md": "prompts/UNIVERSAL_PROMPT.md",
          "FRAMEWORK_API.md": "docs/FRAMEWORK_API.md"}
ARENA_COMMON = {"UNIVERSAL_PROMPT.md": "prompts/robomemarena/UNIVERSAL_PROMPT.md",
                "FRAMEWORK_API.md": "docs/ROBOMEMARENA_API.md"}
ROLES = {"trainer": "SUBAGENT_SYSTEM_PROMPT.md", "auditor": "CODE_AUDITOR_SYSTEM_PROMPT.md"}
STAGE1, MID, STAGE2 = "stage1_pre_plus", "stage2_mid", "stage2_pre_freeze"
MAX_SLOTS = 6
ARENA_MAX_SLOTS = 12
OFFLINE_WORKERS = 20
ORIGINAL_WORKERS = 12
PLUS_WORKERS = 5


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save(path: Path, data: Any) -> None:
    atomic_write_bytes(path, (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode())


def fingerprint() -> str:
    files = sorted(p for d in ("src/poliact", "src/poliact_harness", "prompts")
                   for p in (ROOT / d).rglob("*") if p.is_file() and p.suffix in (".py", ".md"))
    entries = {str(p.relative_to(ROOT)): sha256_file(p) for p in files}
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def transport(template: dict, run: Path, task: str) -> dict:
    mode = template["mode"]
    if mode == "ssh":
        keys = {"ssh_host", "ssh_user", "ssh_port", "remote_python", "remote_study_root"}
        cfg = {k: template[k] for k in keys}
        for k in ("identity_file", "known_hosts", "host_key_alias", "use_keychain"):
            if k in template:
                cfg[k] = template[k]
        for key in ("remote_python", "remote_study_root"):
            if not re.fullmatch(r"/[a-zA-Z0-9_./+-]+", cfg[key]) or ".." in Path(cfg[key]).parts:
                raise ValueError(f"Invalid {key}")
        if Path(cfg["remote_study_root"]).name != run.name:
            raise ValueError("Remote study and local run must have the same study name")
        for k in ("ssh_host", "ssh_user"):
            if not re.fullmatch(r"[\w][\w.-]*", cfg[k]):
                raise ValueError(f"Invalid {k}")
        # Short unique socket names, including on hosts with a small sun_path.
        digest = hashlib.sha256(f"{run}:{task}".encode()).hexdigest()[:24]
        cfg["control_path"] = str(Path(template.get("socket_dir", run / "sockets")).resolve() / digest)
        if len(os.fsencode(cfg["control_path"])) >= 103:
            raise ValueError("Specify a shorter, private socket_dir")
    elif mode == "local":
        study = Path(template["study_root"]).resolve()
        if study.name != run.name or study.is_relative_to(run) or run.is_relative_to(study):
            raise ValueError("Use separate study and controller roots with identical study names")
        cfg = {"study_root": str(study), "use_bwrap": True}
        for k in ("runtime_root", "python_env", "python_base", "bwrap_bin"):
            if k in template:
                cfg[k] = template[k]
    else:
        raise ValueError("mode must be local or ssh")
    if template.get("require_code_audit_gate", True) is not True or template.get("use_bwrap", True) is not True:
        raise ValueError("The sandbox and blind review must remain enabled")
    cfg.update(mode=mode, workspace=str(run / "workspaces" / task),
               audit_root=str(run / "audit_local"), require_code_audit_gate=True,
               offline_workers=int(template.get("offline_workers", OFFLINE_WORKERS)))
    if cfg["offline_workers"] < 1:
        raise ValueError("offline_workers must be positive")
    return cfg


def _provider_config(provider_name, base_url, api_key_env):
    url = urlsplit(base_url or "")
    if (not re.fullmatch(r"[A-Za-z0-9_-]+", provider_name or "") or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", api_key_env or "")
            or url.scheme not in ("http", "https") or not url.hostname or url.username is not None or url.query or url.fragment):
        raise ValueError("Specify a provider name, credential-free base URL and API key environment variable name")
    return f'''model_provider = {json.dumps(provider_name)}
[model_providers.{provider_name}]
name = {json.dumps(provider_name)}
base_url = {json.dumps(base_url)}
env_key = {json.dumps(api_key_env)}
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
stream_idle_timeout_ms = 600000
stream_max_retries = 5
request_max_retries = 4

[memories]
use_memories = false
generate_memories = false
'''.encode()


def initialize(run: Path, *, tasks: list[str] | None = None, benchmark: Path | str = "robomme", template: dict,
               client: Path, model: str, effort: str | None = None, suite: str = "all", benchmark_root: Path | None = None,
               provider_name: str | None = None, base_url: str | None = None, api_key_env: str | None = None,
               direct_no_proxy: bool = False) -> None:
    run = run.resolve()
    if run.is_relative_to(ROOT) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run.name):
        raise ValueError("Use a fresh external run path with a simple study name")
    arena = benchmark == "robomemarena"
    if not arena:
        if benchmark != "robomme":
            if not Path(benchmark).is_dir():
                raise ValueError("Expected robomme, robomemarena or an existing RoboMME path")
            benchmark_root = Path(benchmark)
        if benchmark_root is None:
            raise ValueError("Specify --benchmark-root for RoboMME")
    supported = SUITES["all"] if arena else TASKS
    if tasks is None:
        tasks = list(SUITES[suite] if arena else TASKS)
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= set(supported):
        raise ValueError("Expected unique, supported tasks")
    provider = {}
    if provider_name or base_url or api_key_env or direct_no_proxy:
        config_data = _provider_config(provider_name, base_url, api_key_env)
        provider = dict(provider_name=provider_name, base_url=base_url, api_key_env=api_key_env, direct_no_proxy=direct_no_proxy)
    client = client.resolve(strict=True)
    if not client.is_file() or not os.access(client, os.X_OK) or not model.strip():
        raise ValueError("An executable client and explicit model are required")
    # A launcher that forces the user's global home would re-introduce shared history and hooks.
    with client.open("rb") as handle:
        header = handle.read(16384)
    if header.startswith(b"#!") and re.search(rb"\bCODEX_HOME\s*=", header):
        raise ValueError("Use the direct CLI executable, not a wrapper that overrides CODEX_HOME")
    bridges = {t: transport(template, run, t) for t in tasks}
    run.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ("controls", "audit_local", "sockets", "bindings", "client-home"):
        (run / name).mkdir(mode=0o700)
    pinned: dict[str, str] = {}

    def pin(dest: Path, data: bytes, mode: int = 0o444) -> None:
        atomic_write_bytes(dest, data)
        dest.chmod(mode)
        pinned[str(dest.relative_to(run))] = sha256_file(dest)

    if provider:
        pin(run / "client-home/config.toml", config_data)
    prompts = ROOT / "prompts"
    guides = prompts / "task_guides"
    if arena:
        prompts /= "robomemarena"
        guides /= "robomemarena"
    sources = ARENA_COMMON if arena else COMMON
    common = {name: (ROOT / path).read_bytes() for name, path in sources.items()}
    for name, path in PUBLIC.items():
        source = prompts / "PUBLIC_RULES.md" if arena else benchmark_root / path
        pin(run / "auditor_docs" / name, source.read_bytes())
    for name, data in common.items():
        pin(run / "auditor_docs" / name, data)
    for role, source in ROLES.items():
        pin(run / "controls" / f"{role}.md", (prompts / source).read_bytes())

    from .session import ROBOMEMARENA_SCHEMA, SCHEMA
    pin(run / "controls" / "action.json", json.dumps(ROBOMEMARENA_SCHEMA if arena else SCHEMA).encode())
    for task in tasks:
        ws = run / "workspaces" / task
        (ws / "policies" / task).mkdir(parents=True)
        for name, data in common.items():
            pin(ws / name, data)
        guide = f"TASK_GUIDE_{task}.md"
        pin(ws / guide, (guides / guide).read_bytes())
        for role in ROLES:
            (run / "clients" / task / role).mkdir(parents=True)
        config = run / "controls" / f"{task}.json"
        pin(config, json.dumps(bridges[task], sort_keys=True, indent=2).encode())
        # Host-only. The client never receives an executable, SSH config or shell.
        argv = [sys.executable, "-B", "-m", "poliact_harness.cli", "sandbox-cli",
                "--config", str(config), "--task", task, "--timeout-s", "900"]
        script = "#!/bin/sh\nset -eu\nexport PYTHONPATH=" + shlex.quote(str(ROOT / "src"))
        script += '\nexec ' + shlex.join(argv) + ' "$@"\n'
        pin(run / "bin" / task, script.encode(), 0o555)
        save(run / "state" / f"{task}.json", {
            **({"benchmark": "robomemarena", "sim_calls": 0, "sim_successes": 0,
                "best_score": None, "last_score": None} if arena else {}),
            "task": task, "phase": "develop", "sessions": {}, "turns": 0, "used": 0,
            "rejects": {}, "message": "Begin Stage 0.", "original": 0,
        })
    save(run / "manifest.json", {
        "benchmark": "robomemarena" if arena else "robomme", **provider,
        "study": run.name, "tasks": tasks, "client": str(client), "model": model,
        "effort": effort, "inputs": pinned, "created": utc_now(), "fingerprint": fingerprint(),
    })
    (run / "manifest.json").chmod(0o444)


def verify(run: Path) -> dict:
    manifest = read(run / "manifest.json")
    if manifest["study"] != run.name or manifest["fingerprint"] != fingerprint():
        raise ValueError("Study identity, framework or prompts changed")
    verify_inputs(run, manifest)
    return manifest


def verify_inputs(run: Path, manifest: dict, task: str | None = None) -> None:
    for name, digest in manifest["inputs"].items():
        if task is not None and name.startswith(("workspaces/", "bin/")):
            if not name.startswith(f"workspaces/{task}/") and name != f"bin/{task}":
                continue
        path = run / name
        if path.resolve() != path or not path.is_file() or sha256_file(path) != digest:
            raise ValueError(f"Modified or missing input: {name}")
