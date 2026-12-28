"""Unified CLI entrypoint (`poliact-harness`) for preparation, sandboxing, freezing, and auditing."""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import signal
from socket import INADDR_LOOPBACK
import sys
import tarfile
import threading
from typing import Any, Sequence

from . import TASKS
from ._ipc import atomic_write_bytes
from .agent_hook import generate_agent_hooks_json
from .audit_daemon import AuditStore, AuditUnixServer
from .audit_report import audit_study, render_audit_markdown
from .broker import GpuSlotPool, SimulatorBrokerCore, SimulatorBrokerServer, make_subprocess_backend_factory
from .code_audit import extract_policy_signals, record_code_audit, verify_code_audit_gate
from .evaluator import FrozenEvaluator, make_sandboxed_test_runner
from .fixtures import generate_protocol_fixtures
from .freeze import freeze_study, verify_frozen_study
from .ledger import RolloutLedger
from .materials import (
    build_original_train_overlay,
    compute_source_fingerprint,
    load_training_episodes,
    pin_public_docs,
    sanitize_plus_h5,
)
from .mcp_server import (
    LocalSandboxBackend, RemoteSshConfig, SandboxMcpServer, SshRemoteSandboxBackend,
)
from .robomemarena.backend import make_robomemarena_backend_factory
from .robomemarena.tasks import SUITES, TASK_METADATA, TRAIN_DOMAIN, assert_train_seed
from .sandbox import SandboxConfig


def _cmd_prepare(args: argparse.Namespace) -> int:
    bench = Path(args.benchmark_root).resolve()
    study_root = Path(args.study_root).resolve()
    tasks = list(args.tasks) if args.tasks else list(TASKS)

    fingerprint = compute_source_fingerprint(bench / "src" / "robomme_plus")
    training_eps = load_training_episodes(bench, tasks=tasks, verify_test_disjoint=True)
    RolloutLedger.initialize(
        study_root,
        method=args.method,
        setting=args.setting,
        budget=int(args.budget),
        training_episodes=training_eps,
        source_fingerprint=fingerprint,
    )

    materials_root = study_root / "materials"
    docs_manifest = pin_public_docs(bench, materials_root / "docs")
    fixtures_manifest = generate_protocol_fixtures(materials_root / "fixtures")
    overlay_info = build_original_train_overlay(bench, materials_root / "original_overlay")

    sanitized_info: dict[str, dict] = {}
    if args.plus_h5_dir:
        raw_root = Path(args.plus_h5_dir).resolve()
        for task in tasks:
            candidates = [
                raw_root / task / "plus" / f"record_dataset_{task}.h5",
                raw_root / f"record_dataset_{task}.h5",
            ]
            src = next((c for c in candidates if c.is_file()), None)
            if src is not None:
                dst = materials_root / "sanitized_plus" / task / f"record_dataset_{task}.h5"
                sanitized_info[task] = sanitize_plus_h5(src, dst)

    summary = {
        "study_root": str(study_root),
        "method": args.method,
        "setting": args.setting,
        "budget": int(args.budget),
        "source_fingerprint_sha256": fingerprint["fingerprint_sha256"],
        "public_docs": len(docs_manifest),
        "fixtures": len(fixtures_manifest),
        "original_overlay": overlay_info,
        "sanitized_plus_tasks": sorted(sanitized_info.keys()),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_robomemarena_prepare(args: argparse.Namespace) -> int:
    from .robomemarena import calibration as cal

    root = args.study_root.resolve()
    tasks = args.tasks or SUITES[args.suite]
    h, w = cal.RAW_RENDER_HEIGHT, cal.RAW_RENDER_WIDTH
    calibration = {
        "image_shape_hw": [h, w], "robot_base_pos": cal.ROBOT_BASE_POS.tolist(),
        "front_intrinsics": cal.pinhole_intrinsics(h, w, cal.AGENTVIEW_FOVY_DEG).tolist(),
        "front_camera_to_world": cal.agentview_camera_to_world().tolist(),
        "wrist_intrinsics": cal.pinhole_intrinsics(h, w, cal.WRIST_FOVY_DEG).tolist(),
        "T_OBS_EEF_TO_WRISTCAM": cal.T_OBS_EEF_TO_WRISTCAM.tolist(),
        "R_OBS_TO_SITE": cal.R_OBS_TO_SITE.tolist(), "OSC_OUTPUT_MAX": cal.OSC_OUTPUT_MAX.tolist(),
    }
    rules = Path("prompts/robomemarena/PUBLIC_RULES.md")
    rules_path = Path(__file__).resolve().parents[2] / rules
    if not rules_path.is_file():
        rules_path = Path.cwd() / rules
    materials = {
        "docs": {"ROBOMEMARENA_PUBLIC_RULES.md": rules_path.read_bytes(),
                 "tasks.json": json.dumps({t: TASK_METADATA[t] for t in tasks}, indent=2).encode()},
        "fixtures": {"calibration.json": json.dumps(calibration, indent=2).encode()},
    }
    hashes = {folder: {name: {"sha256": hashlib.sha256(data).hexdigest()} for name, data in entries.items()}
              for folder, entries in materials.items()}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    RolloutLedger.initialize(
        root, benchmark="robomemarena", method=args.method, setting="hybrid", budget=args.budget, tasks=tasks,
        source_fingerprint={"fingerprint_sha256": fingerprint, "files": hashes,
                            "benchmark_root": str(args.benchmark_root.resolve())},
    )
    for folder, entries in materials.items():
        entries[f"{folder}_manifest.json"] = json.dumps(hashes[folder], indent=2).encode()
        for name, content in entries.items():
            dest = root / "materials" / folder / name
            atomic_write_bytes(dest, content)
            dest.chmod(0o444)
    for task in tasks:
        (root / "materials/demos" / task).mkdir(parents=True)
    print(json.dumps(dict(study_root=str(root), benchmark="robomemarena", tasks=tasks, budget=args.budget)))
    return 0


def _task_demos(root: Path, task: str) -> Path:
    materials = root / "materials"
    return materials / ("demos" if (materials / "demos").is_dir() else "sanitized_plus") / task


def _cmd_gen_hooks(args: argparse.Namespace) -> int:
    policy_path = Path(args.policy_out).resolve()
    hooks_path = Path(args.hooks_out).resolve()
    ws = Path(args.workspace).resolve()
    audit_root = Path(args.audit_root).resolve()

    policy_payload = {
        "enabled": True,
        "workspace_root": str(ws),
        "audit_root": str(audit_root),
        "allowed_read_roots": [str(ws)],
        "allowed_write_roots": [str(ws)],
        "allowed_mcp_servers": ["poliact-sandbox"],
        "allowed_command_prefixes": [str(Path(p).resolve()) for p in (args.allow_command or [])],
        "deny_web_search": True,
        "deny_browser_subagent": True,
        "deny_bypass_sandbox": True,
    }
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    if policy_path.exists():
        policy_path.chmod(0o644)
    policy_path.write_text(json.dumps(policy_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    policy_path.chmod(0o444)

    hooks_payload = generate_agent_hooks_json(args.python, policy_path)
    hooks_path.parent.mkdir(parents=True, exist_ok=True)
    hooks_path.write_text(json.dumps(hooks_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"policy_path": str(policy_path), "hooks_path": str(hooks_path)}, indent=2))
    return 0


def _cmd_code_audit_scan(args: argparse.Namespace) -> int:
    result = json.dumps(extract_policy_signals(args.policy), indent=2, sort_keys=True)
    if args.json_out:
        args.json_out.write_text(result + "\n", encoding="utf-8")
    print(result)
    return 0


def _cmd_record_code_audit(args: argparse.Namespace) -> int:
    report = json.loads(args.report_json.read_text(encoding="utf-8")) if args.report_json else {}
    record = record_code_audit(
        args.audit_root, task=args.task, stage=args.stage, verdict=args.verdict,
        policy_dir=args.policy, policy_sha256=args.sha256, auditor_id=args.auditor_id,
        summary=report.get("summary", args.summary), blockers=report.get("blockers"),
        advisories=report.get("advisories"),
    )
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


def _cmd_freeze(args: argparse.Namespace) -> int:
    manifest = freeze_study(
        Path(args.study_root),
        framework_dir=Path(args.framework_dir),
        policies_dir=Path(args.policies_dir),
        episodes_per_task=int(args.episodes_per_task),
        require_code_audit=args.require_code_audit,
        code_audit_root=args.code_audit_root,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def _cmd_verify_freeze(args: argparse.Namespace) -> int:
    info = verify_frozen_study(Path(args.study_root))
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    summary = audit_study(
        Path(args.study_root),
        audit_dir=Path(args.audit_dir) if args.audit_dir else None,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = render_audit_markdown(summary, method=args.method)
    if args.md_out:
        Path(args.md_out).write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0 if summary["overall_verdict"] == "PASS" else 1


def _cmd_preflight(args: argparse.Namespace) -> int:
    study_root = Path(args.study_root).resolve()
    runtime_root, py_base, bwrap_bin = _resolve_runtime_and_bwrap(study_root, args.bwrap_bin, args.runtime_root)
    work_dir = study_root / "workspaces" / args.task
    work_dir.mkdir(parents=True, exist_ok=True)
    sockets_dir = study_root / "sockets"
    sockets_dir.mkdir(parents=True, exist_ok=True)
    task_rollouts = study_root / "public_rollouts" / args.task
    task_rollouts.mkdir(parents=True, exist_ok=True)
    cfg = SandboxConfig(
        work_dir=work_dir,
        python_env=runtime_root / "sandbox_venv",
        python_base=py_base,
        docs_dir=study_root / "materials" / "docs",
        fixtures_dir=study_root / "materials" / "fixtures",
        sockets_dir=sockets_dir,
        demos_dir=_task_demos(study_root, args.task),
        rollouts_dir=task_rollouts,
        ipc_frames_dir=_broker_ipc_dir(study_root),
        bwrap_bin=bwrap_bin,
    )
    backend = LocalSandboxBackend(
        sandbox_cfg=cfg,
        ledger=RolloutLedger(study_root),
        audit_store=AuditStore(study_root / "audit"),
        use_bwrap=not args.no_bwrap,
    )
    report = backend.preflight(args.task)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("passed") else 1


def _cmd_mcp_server(args: argparse.Namespace) -> int:
    if args.mode == "ssh":
        backend = SshRemoteSandboxBackend(
            RemoteSshConfig(
                host=args.ssh_host,
                port=int(args.ssh_port),
                user=args.ssh_user,
                remote_python=args.remote_python,
                remote_study_root=args.remote_study_root,
                local_workspace=Path(args.workspace),
                audit_root=Path(args.audit_root),
                control_path=Path(args.control_path),
                known_hosts=Path(args.known_hosts) if args.known_hosts else None,
                identity_file=Path(args.identity_file) if args.identity_file else None,
                host_key_alias=args.host_key_alias,
                use_keychain=bool(args.use_keychain),
                offline_workers=_parse_offline_workers(os.environ.get("POLIACT_OFFLINE_WORKERS")),
            )
        )
    else:
        study_root = Path(args.study_root).resolve()
        cfg = SandboxConfig(
            work_dir=Path(args.workspace).resolve(),
            python_env=Path(args.python_env).resolve(),
            docs_dir=study_root / "materials" / "docs",
            fixtures_dir=study_root / "materials" / "fixtures",
            sockets_dir=study_root / "sockets",
            demos_dir=_task_demos(study_root, ""),
            rollouts_dir=study_root / "public_rollouts",
            ipc_frames_dir=_broker_ipc_dir(study_root),
        )
        backend = LocalSandboxBackend(
            sandbox_cfg=cfg,
            ledger=RolloutLedger(study_root),
            audit_store=AuditStore(study_root / "audit"),
            use_bwrap=not args.no_bwrap,
        )
    SandboxMcpServer(backend).serve_stdio()
    return 0


def _resolve_runtime_and_bwrap(
    study_root: Path,
    bwrap_override: str | None = None,
    runtime_root_override: str | None = None,
) -> tuple[Path, Path | None, str]:
    roots = (study_root, study_root.parent, study_root.parent.parent)
    if runtime_root_override is not None:
        runtime_root = Path(runtime_root_override).resolve()
    else:
        runtime_candidates = (root / "runtime" for root in roots)
        runtime_root = next((path for path in runtime_candidates if path.is_dir()), study_root / "runtime")
    bwrap_candidates = [
        bwrap_override,
        os.environ.get("POLIACT_BWRAP_BIN"),
        *(str(root / "bin" / "bwrap") for root in roots),
    ]
    bwrap_bin = next((c for c in bwrap_candidates if c and (c == "bwrap" or Path(c).is_file())), "bwrap")
    py_base = runtime_root / "python-base"
    return runtime_root, py_base if py_base.is_dir() else None, bwrap_bin


def _parse_int_range(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo, hi = p.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(p))
    return sorted(set(out))


def _parse_offline_workers(raw: Any) -> int | None:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        raise ValueError(f"offline_workers must be a positive integer, got {raw!r}")
    val = int(raw)
    if val < 1:
        raise ValueError(f"offline_workers must be >= 1, got {val}")
    return val


def _broker_ipc_dir(study_root: Path) -> Path:
    try:
        ready = json.loads((study_root / "broker_ready.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        ready = {}
    path = ready.get("ipc_frames_dir")
    return Path(path) if path and Path(path).is_dir() else study_root / "ipc_frames"


def _cmd_broker(args: argparse.Namespace) -> int:
    """Run host-side sim.sock and audit.sock sidecars concurrently."""
    study_root = Path(args.study_root).resolve()
    sockets_dir = study_root / "sockets"
    sockets_dir.mkdir(parents=True, exist_ok=True)
    ipc_dir = args.ipc_dir.resolve() if args.ipc_dir else study_root / "ipc_frames"
    ipc_dir.mkdir(parents=True, exist_ok=True)
    pub_rollouts = study_root / "public_rollouts"
    orig_rollouts = study_root / "original_rollouts"
    workspaces_root = study_root / "workspaces"
    workspaces_root.mkdir(parents=True, exist_ok=True)

    ledger = RolloutLedger(study_root)
    config = ledger.verify_binding()
    arena = args.command == "robomemarena-broker"
    if config.get("benchmark", "robomme") != ("robomemarena" if arena else "robomme"):
        raise ValueError("Benchmark mismatch between broker and ledger")
    audit = AuditStore(study_root / "audit")

    gpu_ids = _parse_int_range(args.gpus)
    gpu_pool = GpuSlotPool(study_root / ".gpu_slots", gpu_ids, slots_per_gpu=int(args.slots_per_gpu))
    harness_src = Path(__file__).resolve().parents[1]
    pool_options = dict(
        sim_python=Path(args.sim_python), harness_src=harness_src, ipc_frames_dir=ipc_dir,
        gpu_pool=gpu_pool, save_video=not args.no_video, max_episodes_per_worker=args.max_episodes_per_worker,
        max_concurrent_spawns=args.max_concurrent_spawns,
    )
    if arena:
        backend_factory = make_robomemarena_backend_factory(benchmark_root=args.benchmark_root, **pool_options)
    else:
        backend_factory = make_subprocess_backend_factory(
            benchmark_src=Path(args.benchmark_src), original_overlay_root=study_root / "materials/original_overlay",
            conditioning_video_frames=args.conditioning_video_frames, reuse_workers=True, **pool_options,
        )
    prewarm_counts: dict[str, int] = {}
    if int(args.prewarm_original) > 0:
        prewarm_counts["original"] = int(args.prewarm_original)
    if int(args.prewarm_plus) > 0:
        prewarm_counts["plus_train"] = int(args.prewarm_plus)
    prewarmed = backend_factory.prewarm(prewarm_counts) if prewarm_counts else {}
    core = SimulatorBrokerCore(
        ledger=ledger,
        audit_store=audit,
        workspace_dir=Path(args.workspace_dir).resolve() if args.workspace_dir else workspaces_root,
        ipc_frames_dir=ipc_dir,
        public_rollouts_dir=pub_rollouts,
        original_rollouts_dir=orig_rollouts,
        backend_factory=backend_factory,
    )
    sim_server = SimulatorBrokerServer(sockets_dir / "sim.sock", core)
    audit_server = AuditUnixServer(sockets_dir / "audit.sock", audit, default_workspace=workspaces_root)

    servers = [sim_server, audit_server]
    if any(server.local_only is True for server in servers):
        for server in servers:
            server.server_close()
        backend_factory.close_all()
        raise PermissionError("The standalone broker requires permission to bind named Unix sockets")
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in servers]
    for t in threads:
        t.start()

    ready_payload = {
        "status": "ready",
        "pid": os.getpid(),
        "study_root": str(study_root),
        "sim_sock": str(sockets_dir / "sim.sock"),
        "audit_sock": str(sockets_dir / "audit.sock"),
        "ipc_frames_dir": str(ipc_dir),
        "gpus": gpu_ids,
        "slots_per_gpu": int(args.slots_per_gpu),
        "max_concurrent_spawns": int(args.max_concurrent_spawns),
        "max_episodes_per_worker": int(args.max_episodes_per_worker),
        "prewarmed": prewarmed,
    }
    atomic_write_bytes(study_root / "broker_ready.json", (json.dumps(ready_payload, indent=2) + "\n").encode())
    print(json.dumps(ready_payload), flush=True)

    stop_event = threading.Event()

    def _on_signal(_signum, _frame):
        stop_event.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    while not stop_event.is_set():
        stop_event.wait(0.5)

    for s in servers:
        s.shutdown()
        s.server_close()
    if hasattr(backend_factory, "close_all"):
        backend_factory.close_all()
    try:
        (study_root / "broker_ready.json").unlink(missing_ok=True)
    except OSError:
        pass
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    """Run Check-3 verified multi-GPU frozen test evaluation with each episode isolated in bwrap."""
    study_root = Path(args.study_root).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_root, py_base, bwrap_bin = _resolve_runtime_and_bwrap(study_root, args.bwrap_bin, args.runtime_root)
    gpu_ids = _parse_int_range(args.gpus)
    episodes = _parse_int_range(args.episodes)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    harness_src = Path(__file__).resolve().parents[1]

    runner = make_sandboxed_test_runner(
        study_root=study_root,
        runtime_root=runtime_root,
        python_base=py_base,
        bwrap_bin=bwrap_bin,
        sim_python=Path(args.sim_python),
        harness_src=harness_src,
        benchmark_src=Path(args.benchmark_src),
        conditioning_video_frames=int(args.conditioning_video_frames),
        save_video=not args.no_video,
        episode_timeout_s=float(args.episode_timeout),
        use_bwrap=not args.no_bwrap,
    )
    evaluator = FrozenEvaluator(
        study_root,
        output_dir=output_dir,
        episode_runner=runner,
        gpu_ids=gpu_ids,
        workers=int(args.workers),
    )
    summary = evaluator.run(tasks=tasks, episodes=episodes, resume=bool(args.resume))

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_sandbox_cli(args: argparse.Namespace) -> int:
    """Narrow host bridge CLI for a local or remote bwrap sandbox."""
    cfg_raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    mode = cfg_raw.get("mode", "ssh")
    offline_workers = _parse_offline_workers(
        cfg_raw["offline_workers"] if "offline_workers" in cfg_raw else os.environ.get("POLIACT_OFFLINE_WORKERS")
    )
    policy_python = "/opt/poliact-env/bin/python"
    if mode == "local":
        study_root = Path(cfg_raw["study_root"]).resolve()
        workspace = Path(cfg_raw["workspace"]).resolve()
        audit_root = Path(cfg_raw["audit_root"]).resolve() if cfg_raw.get("audit_root") else study_root / "audit"
        runtime_root, py_base_default, bwrap_bin = _resolve_runtime_and_bwrap(
            study_root, cfg_raw.get("bwrap_bin"), cfg_raw.get("runtime_root"),
        )
        python_env = Path(cfg_raw["python_env"]).resolve() if cfg_raw.get("python_env") else runtime_root / "sandbox_venv"
        python_base = Path(cfg_raw["python_base"]).resolve() if cfg_raw.get("python_base") else py_base_default
        use_bwrap = bool(cfg_raw.get("use_bwrap", True))
        rollouts_dir = study_root / "public_rollouts" / args.task
        rollouts_dir.mkdir(parents=True, exist_ok=True)
        demos_dir = _task_demos(study_root, args.task)
        ipc_frames_dir = _broker_ipc_dir(study_root)
        task_cache = study_root / "task_caches" / args.task if args.task else None
        cfg = SandboxConfig(
            work_dir=workspace,
            python_env=python_env,
            python_base=python_base,
            docs_dir=study_root / "materials" / "docs",
            fixtures_dir=study_root / "materials" / "fixtures",
            sockets_dir=study_root / "sockets",
            demos_dir=demos_dir,
            rollouts_dir=rollouts_dir,
            ipc_frames_dir=ipc_frames_dir,
            cache_dir=task_cache,
            bwrap_bin=bwrap_bin,
            env_vars={"POLIACT_OFFLINE_WORKERS": str(offline_workers)} if offline_workers is not None else {},
        )
        backend = LocalSandboxBackend(
            sandbox_cfg=cfg,
            ledger=RolloutLedger(study_root),
            audit_store=AuditStore(audit_root),
            use_bwrap=use_bwrap,
        )
        if not use_bwrap:
            env_python = python_env / "bin" / "python"
            policy_python = str(cfg_raw.get("sandbox_python") or (env_python if env_python.exists() else sys.executable))
    elif mode == "ssh":
        backend = SshRemoteSandboxBackend(
            RemoteSshConfig(
                host=str(cfg_raw["ssh_host"]),
                port=int(cfg_raw["ssh_port"]),
                user=str(cfg_raw["ssh_user"]),
                remote_python=str(cfg_raw["remote_python"]),
                remote_study_root=str(cfg_raw["remote_study_root"]),
                local_workspace=Path(cfg_raw["workspace"]),
                audit_root=Path(cfg_raw["audit_root"]),
                control_path=Path(cfg_raw["control_path"]),
                known_hosts=Path(cfg_raw["known_hosts"]) if cfg_raw.get("known_hosts") else None,
                identity_file=Path(cfg_raw["identity_file"]) if cfg_raw.get("identity_file") else None,
                host_key_alias=cfg_raw.get("host_key_alias"),
                use_keychain=bool(cfg_raw.get("use_keychain", False)),
                offline_workers=offline_workers,
            )
        )
    else:
        raise ValueError(f"Unsupported sandbox-cli mode: {mode!r}")

    action = args.action
    if action == "preflight":
        out = backend.preflight(args.task)
    elif action in ("plus-status", "sim-status"):
        out = backend.plus_status(args.task)
    elif action == "exec":
        cmd = list(args.cmd)
        if cmd and cmd[0] == "--":
            cmd = cmd[1:]
        out = backend.exec_cmd(args.task, cmd, timeout_s=float(args.timeout_s))
    elif action in ("run-original", "run-plus-train", "run-sim"):
        domain = {"run-original": "original", "run-plus-train": "plus_train", "run-sim": TRAIN_DOMAIN}[action]
        policy = args.policy
        if domain == TRAIN_DOMAIN or (domain == "plus_train" and cfg_raw.get("require_code_audit_gate", True)):
            status = backend.plus_status(args.task)
            if domain == TRAIN_DOMAIN:
                if status.get("benchmark") != "robomemarena":
                    raise ValueError("run-sim requires a RoboMemArena study")
                if mode == "local" and not use_bwrap:
                    raise PermissionError("run-sim requires bwrap")
                if args.seed is not None:
                    assert_train_seed(args.seed)
            if int(status.get("used", 0)) == 0:
                workspace_root = Path(cfg_raw["workspace"]).resolve()
                local_policy = (workspace_root / policy).resolve()
                if not local_policy.is_relative_to(workspace_root):
                    raise ValueError("Policy must be inside the workspace")
                if not local_policy.exists():
                    raise FileNotFoundError(local_policy)
                policy = str(local_policy.relative_to(workspace_root))
                gate_audit_root = (
                    Path(cfg_raw["audit_root"]).resolve()
                    if cfg_raw.get("audit_root")
                    else (study_root / "audit")
                )
                if gate_audit_root.is_relative_to(workspace_root):
                    raise ValueError("Code audit store must be outside the workspace")
                directory = local_policy.parent if local_policy.is_file() else local_policy
                gate = verify_code_audit_gate(gate_audit_root, args.task, directory,
                                              required_stage="STAGE1" if domain == TRAIN_DOMAIN else None)
                if not gate["passed"]:
                    print(json.dumps({
                        "ok": False, "blocked_by": "code_audit_gate", "stage": "stage1_pre_plus",
                        "task": args.task, "policy_sha256": gate["policy_sha256"],
                        "auditor_conversation_id": cfg_raw.get("auditor_conversation_id"),
                        "message": "Stage 1 blind code audit PASS is required for current policy_sha256 "
                                   + ("before the first training start (0 starts consumed)." if domain == TRAIN_DOMAIN
                                      else "before the first Plus TRAIN start (0 starts consumed)."),
                    }))
                    return 2
        eps = _parse_int_range(args.episodes) if args.episodes else None
        policy_cmd = [
            policy_python,
            "-m",
            "poliact_harness.policy_driver",
            "--policy",
            policy,
            "--task",
            args.task,
            "--domain",
            domain,
            "--workers",
            str(int(args.workers)),
        ]
        if eps is not None:
            policy_cmd.extend(["--episodes", ",".join(str(e) for e in eps)])
        if args.seed is not None:
            policy_cmd.extend(["--seed", str(int(args.seed))])
        if mode == "local" and not use_bwrap:
            policy_cmd.extend([
                "--sim-sock", str(study_root / "sockets" / "sim.sock"),
                "--ipc-frames-root", str(ipc_frames_dir),
            ])
        out = backend.run_policy(
            domain=domain,
            task=args.task,
            policy_cmd=policy_cmd,
            episodes=eps,
            seed=args.seed,
            timeout_s=float(args.timeout_s),
        )
    elif action == "fetch-artifact":
        out = backend.fetch_artifact(args.task, args.source, args.rel_path)
    elif action == "fetch-frame":
        try:
            out = backend.fetch_frame(args.task, args.source, args.rel_path, args.offset)
        except FileNotFoundError as exc:
            if not str(exc).startswith("Artifact file not found:"):
                raise
            out = {"ok": False, "error": "not_found", "offset": args.offset}
    else:
        raise ValueError(f"Unsupported sandbox-cli action: {action!r}")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def _cmd_remote_op(args: argparse.Namespace) -> int:
    """Whitelisted remote host receiver invoked by SshRemoteSandboxBackend (never raw shell)."""
    study_root = Path(args.study_root).resolve()
    header_line = sys.stdin.buffer.readline()
    payload = json.loads(header_line.decode("utf-8"))
    op = args.op
    work_dir = study_root / "workspaces" / str(payload.get("task", "shared"))
    work_dir.mkdir(parents=True, exist_ok=True)
    audit = AuditStore(study_root / "audit")

    if op == "sync":
        tar_len = int(payload["tar_len"])
        raw = sys.stdin.buffer.read(tar_len)
        if hashlib.sha256(raw).hexdigest() != payload["tar_sha256"]:
            raise ValueError("Workspace sync tarball SHA-256 mismatch")
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            for member in tf.getmembers():
                if member.islnk() or member.issym() or Path(member.name).is_absolute() or ".." in Path(member.name).parts:
                    raise PermissionError(f"Unsafe tar entry rejected: {member.name}")
                target = work_dir / member.name
                if member.isfile() and target.exists():
                    try:
                        target.chmod(0o644)
                        target.unlink()
                    except OSError:
                        pass
            tf.extractall(work_dir)
        snap = audit.snapshot_workspace(work_dir, reason=f"remote_sync:{payload.get('task')}")
        print(json.dumps({"ok": True, "revision": snap["revision"], "file_count": snap["file_count"]}))
        return 0

    runtime_root, py_base, bwrap_bin = _resolve_runtime_and_bwrap(study_root)
    task_name = str(payload.get("task", ""))
    offline_workers = _parse_offline_workers(payload.get("offline_workers"))
    task_rollouts = study_root / "public_rollouts" / task_name if task_name else study_root / "public_rollouts"
    task_rollouts.mkdir(parents=True, exist_ok=True)
    task_cache = study_root / "task_caches" / task_name if task_name else None
    cfg = SandboxConfig(
        work_dir=work_dir,
        python_env=runtime_root / "sandbox_venv",
        python_base=py_base,
        docs_dir=study_root / "materials" / "docs",
        fixtures_dir=study_root / "materials" / "fixtures",
        sockets_dir=study_root / "sockets",
        demos_dir=_task_demos(study_root, task_name),
        rollouts_dir=task_rollouts,
        ipc_frames_dir=_broker_ipc_dir(study_root),
        cache_dir=task_cache,
        bwrap_bin=bwrap_bin,
        env_vars={"POLIACT_OFFLINE_WORKERS": str(offline_workers)} if offline_workers is not None else {},
    )
    backend = LocalSandboxBackend(
        sandbox_cfg=cfg,
        ledger=RolloutLedger(study_root),
        audit_store=audit,
        use_bwrap=True,
    )
    if op == "preflight":
        out = backend.preflight(str(payload["task"]))
    elif op == "exec":
        out = backend.exec_cmd(str(payload["task"]), list(payload["command"]), timeout_s=float(payload.get("timeout_s", 300.0)))
    elif op == "plus_status":
        out = backend.plus_status(str(payload["task"]))
    elif op == "run_policy":
        out = backend.run_policy(
            domain=str(payload["domain"]),
            task=str(payload["task"]),
            policy_cmd=list(payload["policy_cmd"]),
            episodes=payload.get("episodes"),
            seed=payload.get("seed"),
            timeout_s=float(payload.get("timeout_s", 600.0)),
        )
    elif op == "fetch_artifact":
        res = backend.fetch_artifact(str(payload["task"]), str(payload["source"]), str(payload["rel_path"]))
        raw = Path(res["local_path"]).read_bytes()
        out = {"ok": True, "bytes": len(raw), "content_b64": base64.b64encode(raw).decode("ascii")}
    elif op == "fetch_frame":
        try:
            out = backend.fetch_frame(str(payload["task"]), str(payload["source"]), str(payload["rel_path"]), payload["offset"])
        except FileNotFoundError as exc:
            if not str(exc).startswith("Artifact file not found:"):
                raise
            out = {"ok": False, "error": "not_found", "offset": payload["offset"]}
    else:
        raise ValueError(f"Unsupported remote-op: {op!r}")
    print(json.dumps(out))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="poliact-harness", description="PoliAct-CA1 compliant sandbox and evaluation harness.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Initialize ledger, sanitized H5 demos, train-only overlay, docs, and fixtures.")
    p_prep.add_argument("--study-root", required=True)
    p_prep.add_argument("--benchmark-root", required=True)
    p_prep.add_argument("--method", default="PoliAct-CA1")
    p_prep.add_argument("--setting", default="hybrid")
    p_prep.add_argument("--budget", type=int, default=10)
    p_prep.add_argument("--plus-h5-dir", default=None)
    p_prep.add_argument("--tasks", nargs="*", default=None)
    p_prep.set_defaults(func=_cmd_prepare)

    arena = sub.add_parser("robomemarena-prepare", help="Pin public RoboMemArena materials and training seeds.")
    arena.add_argument("--study-root", type=Path, required=True)
    arena.add_argument("--benchmark-root", type=Path, required=True)
    arena.add_argument("--method", default="PoliAct-CA1")
    arena.add_argument("--suite", choices=SUITES, default="pilot4")
    arena.add_argument("--tasks", nargs="+", choices=TASK_METADATA)
    arena.add_argument("--budget", type=int, default=20)
    arena.set_defaults(func=_cmd_robomemarena_prepare)

    p_hooks = sub.add_parser("gen-hooks", help="Generate out-of-workspace hook policy and agent hooks.json.")
    p_hooks.add_argument("--workspace", required=True)
    p_hooks.add_argument("--audit-root", required=True)
    p_hooks.add_argument("--policy-out", required=True)
    p_hooks.add_argument("--hooks-out", required=True)
    p_hooks.add_argument("--python", default=sys.executable)
    p_hooks.add_argument("--allow-command", action="append", default=[], help="Exact allowlisted wrapper executable path for run_command.")
    p_hooks.set_defaults(func=_cmd_gen_hooks)

    p_freeze = sub.add_parser("freeze", help="Create immutable Check-3 freeze manifest and evaluation ledger.")
    p_freeze.add_argument("--study-root", required=True)
    p_freeze.add_argument("--framework-dir", required=True)
    p_freeze.add_argument("--policies-dir", required=True)
    p_freeze.add_argument("--episodes-per-task", type=int, default=50)
    p_freeze.add_argument(
        "--require-code-audit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require matching blind code-audit PASS per policy before freezing (default: enabled).",
    )
    p_freeze.add_argument("--code-audit-root", type=Path)
    p_freeze.set_defaults(func=_cmd_freeze)

    scan = sub.add_parser("code-audit-scan", help="Extract objective signals from a policy tree.")
    scan.add_argument("--policy", type=Path, required=True)
    scan.add_argument("--json-out", type=Path)
    scan.set_defaults(func=_cmd_code_audit_scan)

    record = sub.add_parser("record-code-audit", help="Append a host-owned policy audit attestation.")
    record.add_argument("--audit-root", type=Path, required=True)
    record.add_argument("--task", required=True)
    record.add_argument("--stage", required=True)
    record.add_argument("--verdict", choices=("PASS", "REJECT"), required=True)
    record.add_argument("--policy", type=Path)
    record.add_argument("--sha256")
    record.add_argument("--summary", default="")
    record.add_argument("--auditor-id", default="")
    record.add_argument("--report-json", type=Path)
    record.set_defaults(func=_cmd_record_code_audit)

    p_vf = sub.add_parser("verify-freeze", help="Verify Check-3 cryptographic freeze integrity.")
    p_vf.add_argument("--study-root", required=True)
    p_vf.set_defaults(func=_cmd_verify_freeze)

    p_aud = sub.add_parser("audit", help="Generate Check 1/2/3 read-only audit report.")
    p_aud.add_argument("--study-root", required=True)
    p_aud.add_argument("--audit-dir", default=None)
    p_aud.add_argument("--method", default="PoliAct-CA1")
    p_aud.add_argument("--json-out", default=None)
    p_aud.add_argument("--md-out", default=None)
    p_aud.set_defaults(func=_cmd_audit)

    p_pre = sub.add_parser("preflight", help="Run inside-bwrap Check 1 isolation preflight probe and write attestation.")
    p_pre.add_argument("--study-root", required=True)
    p_pre.add_argument("--runtime-root", default=None)
    p_pre.add_argument("--task", required=True)
    p_pre.add_argument("--bwrap-bin", default=None)
    p_pre.add_argument("--no-bwrap", action="store_true")
    p_pre.set_defaults(func=_cmd_preflight)

    p_mcp = sub.add_parser("mcp-server", help="Run trusted host-side poliact-sandbox stdio MCP server.")
    p_mcp.add_argument("--mode", choices=["local", "ssh"], default="local")
    p_mcp.add_argument("--study-root", default=None)
    p_mcp.add_argument("--workspace", required=True)
    p_mcp.add_argument("--python-env", default=None)
    p_mcp.add_argument("--no-bwrap", action="store_true")
    p_mcp.add_argument("--ssh-host", default=str(IPv4Address(INADDR_LOOPBACK)))
    p_mcp.add_argument("--ssh-port", type=int, default=22)
    p_mcp.add_argument("--ssh-user", default=None)
    p_mcp.add_argument("--remote-python", default=None)
    p_mcp.add_argument("--remote-study-root", default=None)
    p_mcp.add_argument("--audit-root", default=None)
    p_mcp.add_argument("--control-path", default="/tmp/poliact-ssh-%r@%h:%p")
    p_mcp.add_argument("--known-hosts", default=None)
    p_mcp.add_argument("--identity-file", default=None)
    p_mcp.add_argument("--host-key-alias", default=None)
    p_mcp.add_argument("--use-keychain", action="store_true")
    p_mcp.set_defaults(func=_cmd_mcp_server)

    p_rem = sub.add_parser("remote-op", help="Whitelisted remote receiver for SSH sandbox operations.")
    p_rem.add_argument("--study-root", required=True)
    p_rem.add_argument("--op", required=True)
    p_rem.set_defaults(func=_cmd_remote_op)

    p_brk = sub.add_parser("broker", help="Run host-side sim.sock and audit.sock sidecar daemon.")
    p_brk.add_argument("--study-root", required=True)
    p_brk.add_argument("--sim-python", required=True)
    p_brk.add_argument("--benchmark-src", required=True)
    p_brk.add_argument("--workspace-dir", default=None)
    p_brk.add_argument("--ipc-dir", type=Path, help="Host frame directory, e.g. on /dev/shm.")
    p_brk.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p_brk.add_argument("--slots-per-gpu", type=int, default=3)
    p_brk.add_argument("--max-concurrent-spawns", type=int, default=8)
    p_brk.add_argument("--max-episodes-per-worker", type=int, default=50)
    p_brk.add_argument("--prewarm-original", type=int, default=0)
    p_brk.add_argument("--prewarm-plus", type=int, default=0)
    p_brk.add_argument("--conditioning-video-frames", type=int, default=512)
    p_brk.add_argument("--no-video", action="store_true")
    p_brk.set_defaults(func=_cmd_broker)

    arena_broker = sub.add_parser("robomemarena-broker", help="Serve the persistent EGL training broker.")
    arena_broker.add_argument("--study-root", type=Path, required=True)
    arena_broker.add_argument("--benchmark-root", type=Path, required=True)
    arena_broker.add_argument("--sim-python", type=Path, required=True)
    arena_broker.add_argument("--workspace-dir", type=Path)
    arena_broker.add_argument("--ipc-frames-dir", dest="ipc_dir", type=Path)
    arena_broker.add_argument("--gpus", default="0-3")
    arena_broker.add_argument("--slots-per-gpu", type=int, default=4)
    arena_broker.add_argument("--max-concurrent-spawns", type=int, default=8)
    arena_broker.add_argument("--max-episodes-per-worker", type=int, default=50)
    arena_broker.add_argument("--no-video", action="store_true")
    arena_broker.set_defaults(func=_cmd_broker, prewarm_original=0, prewarm_plus=0)

    p_ev = sub.add_parser("eval", help="Run Check-3 frozen multi-GPU test evaluation.")
    p_ev.add_argument("--study-root", required=True)
    p_ev.add_argument("--runtime-root", default=None)
    p_ev.add_argument("--tasks", required=True, help="Comma-separated task list.")
    p_ev.add_argument("--episodes", default="0-49")
    p_ev.add_argument("--sim-python", required=True)
    p_ev.add_argument("--benchmark-src", required=True)
    p_ev.add_argument("--output", required=True)
    p_ev.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p_ev.add_argument("--workers", type=int, default=24)
    p_ev.add_argument("--episode-timeout", type=float, default=900.0)
    p_ev.add_argument("--conditioning-video-frames", type=int, default=512)
    p_ev.add_argument("--bwrap-bin", default=None)
    p_ev.add_argument("--no-bwrap", action="store_true")
    p_ev.add_argument("--no-video", action="store_true")
    p_ev.add_argument("--resume", action="store_true")
    p_ev.set_defaults(func=_cmd_eval)

    p_scli = sub.add_parser("sandbox-cli", help="Narrow host bridge CLI for a local or remote bwrap sandbox.")
    p_scli.add_argument("--config", required=True)
    p_scli.add_argument("--task", required=True)
    p_scli.add_argument("--timeout-s", type=float, default=600.0)
    scli_sub = p_scli.add_subparsers(dest="action", required=True)
    scli_sub.add_parser("preflight")
    scli_sub.add_parser("plus-status")
    scli_sub.add_parser("sim-status")
    p_sex = scli_sub.add_parser("exec")
    p_sex.add_argument("cmd", nargs=argparse.REMAINDER)
    for act in ("run-original", "run-plus-train", "run-sim"):
        p_run = scli_sub.add_parser(act)
        p_run.add_argument("--policy", required=True)
        p_run.add_argument("--episodes", default=None)
        p_run.add_argument("--seed", type=int, default=None)
        p_run.add_argument("--workers", type=int, default=3)
    p_sf = scli_sub.add_parser("fetch-artifact")
    p_sf.add_argument("--source", choices=["demos", "rollouts", "docs"], required=True)
    p_sf.add_argument("--rel-path", required=True)
    p_frame = scli_sub.add_parser("fetch-frame")
    p_frame.add_argument("--source", choices=["demos", "rollouts", "docs"], required=True)
    p_frame.add_argument("--rel-path", required=True)
    p_frame.add_argument("--offset", type=int, required=True)
    p_scli.set_defaults(func=_cmd_sandbox_cli)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
