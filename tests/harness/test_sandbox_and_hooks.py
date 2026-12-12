"""Tests for sandbox execution, audit storage, agent hooks, and the MCP server."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import h5py
import pytest

from poliact_harness import cli
from poliact_harness.agent_hook import HookPolicy, evaluate_pre_tool_use, handle_hook_event
from poliact_harness.audit_daemon import AuditStore
from poliact_harness.ledger import RolloutLedger
from poliact_harness.materials import pin_public_docs
from poliact_harness.mcp_server import LocalSandboxBackend, SandboxMcpServer
from poliact_harness.sandbox import SandboxConfig, build_bwrap_argv, run_preflight_probe


def test_bwrap_argv_enforces_unshare_and_allowlist_mounts(tmp_path: Path) -> None:
    cfg = SandboxConfig(
        work_dir=tmp_path / "work",
        python_env=tmp_path / "venv",
        docs_dir=tmp_path / "docs",
        fixtures_dir=tmp_path / "fixtures",
        sockets_dir=tmp_path / "socks",
        demos_dir=tmp_path / "demos",
        ipc_frames_dir=tmp_path / "ipc",
        gpu_index=2,
    )
    for p in (cfg.work_dir, cfg.python_env, cfg.docs_dir, cfg.fixtures_dir, cfg.sockets_dir, cfg.demos_dir, cfg.ipc_frames_dir):
        assert p is not None
        p.mkdir(parents=True)

    argv = build_bwrap_argv(cfg, ["python", "-c", "print(1)"])
    for flag in ("--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--unshare-net", "--clearenv"):
        assert flag in argv
    assert "--cap-drop" in argv and "ALL" in argv
    # Only /work is read-write --bind
    bind_targets = [argv[i + 2] for i in range(len(argv) - 2) if argv[i] == "--bind"]
    assert bind_targets == ["/work"]
    assert "/sandbox/docs" in argv
    assert "/sandbox/demos" in argv
    assert "/run/poliact" in argv
    assert "/run/poliact_ipc" in argv
    assert argv.index("/run/poliact") < argv.index("/run/poliact_ipc")


def test_preflight_probe_detects_forbidden_path_and_doc_tamper(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    (bench / "src" / "robomme_plus").mkdir(parents=True)
    (bench / "src" / "robomme_plus" / "README.md").write_text("# Allowed\n", encoding="utf-8")
    docs = tmp_path / "docs"
    pin_public_docs(bench, docs)

    ok = run_preflight_probe(
        docs_dir=docs,
        forbidden_paths=[str(tmp_path / "nonexistent_test_meta")],
        require_no_network=False,
    )
    assert ok["passed"] is True

    # Presence of forbidden path must fail
    secret = tmp_path / "env_metadata_test"
    secret.mkdir()
    bad_path = run_preflight_probe(docs_dir=docs, forbidden_paths=[str(secret)], require_no_network=False)
    assert bad_path["passed"] is False

    # Tampered public doc must fail
    doc_file = docs / "src__robomme_plus__README.md"
    doc_file.chmod(0o644)
    doc_file.write_text("# Tampered\n", encoding="utf-8")
    bad_doc = run_preflight_probe(docs_dir=docs, require_no_network=False)
    assert bad_doc["passed"] is False


def test_audit_store_skips_symlinks_without_exfiltration(tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET_VALUE", encoding="utf-8")
    ws = tmp_path / "work"
    ws.mkdir()
    (ws / "clean.py").write_text("x = 1\n", encoding="utf-8")
    (ws / "escape.txt").symlink_to(secret)

    store = AuditStore(tmp_path / "audit")
    snap = store.snapshot_workspace(ws, reason="test")
    assert "clean.py" in snap["files"]
    assert "escape.txt" not in snap["files"]
    assert "escape.txt" in snap["skipped_symlinks"]
    # Verify secret content never entered objects/
    for obj in (tmp_path / "audit" / "history" / "objects").iterdir():
        assert b"TOP_SECRET_VALUE" not in obj.read_bytes()


def test_agent_hook_blocks_escapes_and_snapshots_edits(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ws.mkdir()
    outside = tmp_path / "robomme_benchmark" / "src" / "robomme_plus"
    outside.mkdir(parents=True)
    secret = outside / "task.py"
    secret.write_text("# secret\n", encoding="utf-8")
    (ws / "link_to_secret.py").symlink_to(secret)
    (ws / "ok.py").write_text("a = 1\n", encoding="utf-8")

    policy = HookPolicy(
        enabled=True,
        workspace_root=ws,
        audit_root=tmp_path / "audit",
        allowed_read_roots=(ws,),
        allowed_write_roots=(ws,),
        allowed_mcp_servers=("poliact-sandbox",),
    )

    # Denied cases
    assert evaluate_pre_tool_use({"toolCall": {"name": "search_web", "args": {"query": "robomme"}}}, policy)["decision"] == "deny"
    assert evaluate_pre_tool_use({"toolCall": {"name": "invoke_subagent", "args": {"TypeName": "browser"}}}, policy)["decision"] == "deny"
    assert evaluate_pre_tool_use({"toolCall": {"name": "call_mcp_tool", "args": {"ServerName": "other_mcp"}}}, policy)["decision"] == "deny"
    assert evaluate_pre_tool_use({"toolCall": {"name": "read_file", "args": {"Path": str(secret)}}}, policy)["decision"] == "deny"
    assert evaluate_pre_tool_use({"toolCall": {"name": "read_file", "args": {"Path": str(ws / "link_to_secret.py")}}}, policy)["decision"] == "deny"
    assert evaluate_pre_tool_use({"toolCall": {"name": "write_file", "args": {"Path": str(ws / ".agents" / "hooks.json")}}}, policy)["decision"] == "deny"
    assert evaluate_pre_tool_use({"toolCall": {"name": "run_command", "args": {"CommandLine": "ls", "BypassSandbox": True}}}, policy)["decision"] == "deny"
    assert evaluate_pre_tool_use({"toolCall": {"name": "run_command", "args": {"CommandLine": "ssh host ls"}}}, policy)["decision"] == "deny"

    # Allowed cases
    assert evaluate_pre_tool_use({"toolCall": {"name": "read_file", "args": {"Path": str(ws / "ok.py")}}}, policy)["decision"] == "allow"
    assert evaluate_pre_tool_use({"toolCall": {"name": "call_mcp_tool", "args": {"ServerName": "poliact-sandbox"}}}, policy)["decision"] == "allow"
    assert evaluate_pre_tool_use({"toolCall": {"name": "run_command", "args": {"CommandLine": "pytest -q"}}}, policy)["decision"] == "allow"

    # PostToolUse on write_file triggers automatic workspace snapshot
    handle_hook_event(
        {"hookEventName": "PostToolUse", "toolCall": {"name": "write_file", "id": "t1", "args": {}}},
        policy,
    )
    store = AuditStore(tmp_path / "audit")
    assert store.latest_revision() is not None
    assert json.loads(store.events_path.read_text(encoding="utf-8").splitlines()[-1])["event"] == "agent_post_tool_use"


def test_resolve_runtime_and_bwrap_for_nested_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POLIACT_BWRAP_BIN", raising=False)
    study = tmp_path / "deployment" / "study"
    study.mkdir(parents=True)
    runtime = study.parent / "runtime"
    runtime.mkdir()
    bwrap = study.parent / "bin" / "bwrap"
    bwrap.parent.mkdir()
    bwrap.touch()

    assert cli._resolve_runtime_and_bwrap(study) == (runtime, None, str(bwrap))

    override = tmp_path / "custom-runtime"
    python_base = override / "python-base"
    python_base.mkdir(parents=True)
    assert cli._resolve_runtime_and_bwrap(study, runtime_root_override=str(override)) == (
        override.resolve(), python_base.resolve(), str(bwrap),
    )


@pytest.mark.parametrize("action", ["run-original", "run-plus-train"])
def test_sandbox_cli_local_policy_without_bwrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], action: str,
) -> None:
    study = tmp_path.resolve() / "study"
    runtime = tmp_path.resolve() / "custom-runtime"
    config = tmp_path / "sandbox.json"
    config.write_text(json.dumps({
        "mode": "local", "study_root": str(study), "workspace": str(study / "workspace"),
        "runtime_root": str(runtime), "use_bwrap": False, "require_code_audit_gate": False,
    }), encoding="utf-8")

    def run_policy(backend: LocalSandboxBackend, *, policy_cmd: list[str], **_kwargs) -> dict[str, bool]:
        assert policy_cmd[-4:] == [
            "--sim-sock", str(study / "sockets" / "sim.sock"),
            "--ipc-frames-root", str(study / "ipc_frames"),
        ]
        assert backend.sandbox_cfg.python_env == runtime / "sandbox_venv"
        return {"ok": True}

    monkeypatch.setattr(LocalSandboxBackend, "run_policy", run_policy)
    assert cli.main(["sandbox-cli", "--config", str(config), "--task", "BinFill", action, "--policy", "policy.py"]) == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True}


def test_sandbox_cli_local_without_bwrap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    study = tmp_path / "study"
    workspace = tmp_path / "workspace"
    docs = study / "materials" / "docs"
    demos = study / "materials" / "sanitized_plus"
    for folder in (workspace, study / "runtime", docs, demos / "BinFill", demos / "StopCube"):
        folder.mkdir(parents=True)
    (docs / "docs_manifest.json").write_text("{}", encoding="utf-8")
    with h5py.File(demos / "BinFill" / "demo.h5", "w") as demo:
        demo.create_group("episode_0")
    (demos / "StopCube" / "other.h5").write_text("invalid HDF5", encoding="utf-8")
    ledger = RolloutLedger.initialize(
        study,
        method="PoliAct-CA1",
        setting="hybrid",
        budget=5,
        training_episodes={"BinFill": [{"episode": 0, "seed": 11}], "StopCube": [{"episode": 0, "seed": 22}]},
        source_fingerprint={"fingerprint_sha256": "abc", "file_count": 0, "files": {}},
    )
    config = tmp_path / "sandbox.json"
    config.write_text(json.dumps({
        "mode": "local", "study_root": str(study), "workspace": str(workspace), "use_bwrap": False,
    }), encoding="utf-8")
    argv = ["sandbox-cli", "--config", str(config), "--task", "BinFill"]

    assert cli.main([*argv, "plus-status"]) == 0
    assert json.loads(capsys.readouterr().out) == ledger.status("BinFill")
    assert (study / "public_rollouts" / "BinFill").is_dir()
    assert not (study / "public_rollouts" / "StopCube").exists()

    assert cli.main([*argv, "exec", "--", sys.executable, "-c", "from pathlib import Path; print(Path.cwd())"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["task"] == "BinFill"
    assert result["exit_code"] == 0
    assert result["stdout"].strip() == str(workspace.resolve())

    assert cli.main([*argv, "preflight"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] is True
    assert report["checks"]["network_detail"] == "skipped"
    assert set(report["checks"]["demos_hashes"]) == {"demo.h5"}
    assert json.loads((study / "audit" / "preflight_BinFill.json").read_text(encoding="utf-8")) == report


def test_sandbox_cli_rejects_unknown_mode(tmp_path: Path) -> None:
    config = tmp_path / "sandbox.json"
    config.write_text(json.dumps({"mode": "unknown"}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported sandbox-cli mode: 'unknown'"):
        cli.main(["sandbox-cli", "--config", str(config), "--task", "BinFill", "plus-status"])


def test_mcp_server_cli_defaults_to_ssh_port_22(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def serve(server: SandboxMcpServer) -> None:
        assert isinstance(server.backend, cli.SshRemoteSandboxBackend)
        assert server.backend.cfg.port == 22

    monkeypatch.setattr(SandboxMcpServer, "serve_stdio", serve)
    assert cli.main([
        "mcp-server", "--mode", "ssh", "--workspace", str(tmp_path / "workspace"),
        "--audit-root", str(tmp_path / "audit"), "--control-path", str(tmp_path / "control"),
    ]) == 0


def test_mcp_server_jsonrpc_and_artifact_traversal_guard(tmp_path: Path) -> None:
    study_root = tmp_path / "study"
    ws = tmp_path / "work"
    docs = tmp_path / "docs"
    fixtures = tmp_path / "fixtures"
    socks = tmp_path / "socks"
    demos = tmp_path / "demos"
    for d in (ws, docs, fixtures, socks, demos):
        d.mkdir(parents=True)
    (docs / "docs_manifest.json").write_text("{}", encoding="utf-8")
    (demos / "frame.png").write_bytes(b"\x89PNG\r\n")
    (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")

    ledger = RolloutLedger.initialize(
        study_root,
        method="PoliAct-CA1",
        setting="hybrid",
        budget=5,
        training_episodes={"BinFill": [{"episode": 0, "seed": 11}]},
        source_fingerprint={"fingerprint_sha256": "abc", "file_count": 0, "files": {}},
    )
    backend = LocalSandboxBackend(
        sandbox_cfg=SandboxConfig(
            work_dir=ws,
            python_env=tmp_path,
            docs_dir=docs,
            fixtures_dir=fixtures,
            sockets_dir=socks,
            demos_dir=demos,
        ),
        ledger=ledger,
        audit_store=AuditStore(study_root / "audit"),
        use_bwrap=False,
    )
    mcp = SandboxMcpServer(backend)

    init_resp = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp["result"]["serverInfo"]["name"] == "poliact-sandbox"

    list_resp = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"sandbox_preflight", "sandbox_exec", "sim_plus_status", "sim_original_run", "sim_plus_train_run", "sandbox_fetch_artifact"} <= names

    # Valid fetch works
    ok_fetch = mcp.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "sandbox_fetch_artifact", "arguments": {"task": "BinFill", "source": "demos", "rel_path": "frame.png"}}}
    )
    assert ok_fetch["result"]["isError"] is False

    # Path traversal rejected
    bad_fetch = mcp.handle_jsonrpc(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "sandbox_fetch_artifact", "arguments": {"task": "BinFill", "source": "demos", "rel_path": "../outside.txt"}}}
    )
    assert bad_fetch["result"]["isError"] is True


def test_hook_strict_command_allowlist_and_per_conversation_scoping(tmp_path: Path) -> None:
    """Verify strict run_command allowlist eliminates host reachability and scopes sessions cleanly."""
    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    bin_dir = tmp_path / "bin"
    for d in (ws_a, ws_b, bin_dir):
        d.mkdir()
    wrap_a = bin_dir / "poliact-sandbox-TaskA"
    wrap_b = bin_dir / "poliact-sandbox-TaskB"
    wrap_a.write_text("#!/bin/sh\n", encoding="utf-8")
    wrap_b.write_text("#!/bin/sh\n", encoding="utf-8")
    (ws_a / "a.py").write_text("x = 1\n", encoding="utf-8")
    (ws_b / "b.py").write_text("y = 2\n", encoding="utf-8")

    policy = HookPolicy(
        enabled=True,
        workspace_root=tmp_path,
        audit_root=tmp_path / "audit",
        allowed_read_roots=(ws_a, ws_b),
        allowed_write_roots=(ws_a, ws_b),
        allowed_command_prefixes=(str(wrap_a.resolve()), str(wrap_b.resolve())),
        enforced_conversation_ids=frozenset({"conv_a", "conv_b"}),
        conversation_scopes={
            "conv_a": {
                "workspace_root": str(ws_a),
                "allowed_read_roots": [str(ws_a)],
                "allowed_write_roots": [str(ws_a)],
                "allowed_command_prefixes": [str(wrap_a)],
            }
        },
    )

    def _run(cid: str, cmd: str) -> str:
        return evaluate_pre_tool_use(
            {"conversationId": cid, "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}}},
            policy,
        )["decision"]

    # Unrelated user conversation is completely exempt and untouched
    assert _run("unrelated_user_chat", "python3 -c 'print(1)' && ls ../*") == "allow"

    # Legitimate TaskA wrapper calls (including single-quoted Python snippet with operators) are allowed
    assert _run("conv_a", f"{wrap_a} preflight") == "allow"
    assert _run("conv_a", f"{wrap_a} run-plus-train --policy policies/TaskA --episodes 0,1,2 --workers 3") == "allow"
    assert _run("conv_a", f"{wrap_a} exec -- /opt/poliact-env/bin/python -c 'x = 1 > 0; print(x)'") == "allow"

    # Host-reachability bypass attempts MUST all be denied
    for bad_cmd in (
        "ls -la",
        "python3 -c 'import os; print(os.listdir(\"..\"))'",
        f"{wrap_a} preflight && ls ../*",
        f"{wrap_a} preflight; cat /etc/passwd",
        f"{wrap_a} preflight | head",
        f"{wrap_a} exec -- /opt/poliact-env/bin/python $(echo bad)",
        f'{wrap_a} exec -- /opt/poliact-env/bin/python "$(id)"',
        f"{wrap_a} exec -- `id`",
        f"{wrap_a} exec -- ../*",
        f"{wrap_a} --config /tmp/evil.json preflight",
        f"{wrap_b} preflight",  # cross-task wrapper denied by conversation_scopes!
    ):
        assert _run("conv_a", bad_cmd) == "deny", f"Expected deny for: {bad_cmd}"

    # Per-conversation file scoping: conv_a cannot read ws_b
    assert evaluate_pre_tool_use(
        {"conversationId": "conv_a", "toolCall": {"name": "read_file", "args": {"Path": str(ws_a / "a.py")}}},
        policy,
    )["decision"] == "allow"
    assert evaluate_pre_tool_use(
        {"conversationId": "conv_a", "toolCall": {"name": "read_file", "args": {"Path": str(ws_b / "b.py")}}},
        policy,
    )["decision"] == "deny"


def test_rollout_recorder_rgbd_h5_roundtrip_and_test_domain_guard(tmp_path: Path) -> None:
    """Development domains record replayable RGB-D H5; plus_test MUST never write rollout_rgbd.h5."""
    import numpy as np
    from poliact.runtime.replay import load_h5_episode
    from poliact_harness.sim_worker import _RolloutRecorder

    intr = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
    c2w = np.array(
        [
            [0.0, 0.89442719, -0.4472136, 0.3],
            [1.0, 0.0, 0.0, -0.05],
            [0.0, -0.4472136, -0.89442719, 0.42],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    rgb0 = np.full((16, 16, 3), 77, dtype=np.uint8)
    depth0 = np.full((16, 16), 0.543, dtype=np.float32)
    frames = [
        {
            "phase": "video_demo",
            "frame_index": 0,
            "control_step": 0,
            "joint_state": np.linspace(0.0, 0.6, 7),
            "eef_state": np.array([0.1, -0.2, 0.3, 3.14, 0.0, 0.2]),
            "gripper_state": np.array([0.04, 0.04]),
            "cameras": {
                "front": {"rgb": rgb0, "depth_m": depth0, "intrinsics": intr, "camera_to_world": c2w},
                "wrist": {"rgb": rgb0 + 10, "depth_m": depth0 + 0.1, "intrinsics": intr, "camera_to_world": c2w},
            },
        },
        {
            "phase": "execution",
            "frame_index": 0,
            "control_step": 1,
            "joint_state": np.linspace(0.1, 0.7, 7),
            "eef_state": np.array([0.12, -0.18, 0.28, 3.14, 0.0, 0.2]),
            "gripper_state": np.array([0.0, 0.0]),
            "cameras": {
                "front": {"rgb": rgb0 + 5, "depth_m": depth0 + 0.02, "intrinsics": intr, "camera_to_world": c2w},
                "wrist": {"rgb": rgb0 + 15, "depth_m": depth0 + 0.12, "intrinsics": intr, "camera_to_world": c2w},
            },
        },
    ]

    for dev_domain in ("plus_train", "original"):
        out_dir = tmp_path / dev_domain
        rec = _RolloutRecorder(out_dir, task="BinFill", domain=dev_domain, episode=0)
        rec.open_rgbd(task_goal="place red cube", control_freq=20, first_frame=frames[0])
        rec.record_frames(frames)
        rec.finalize({"success": True, "control_steps": 1})

        h5_path = out_dir / "rollout_rgbd.h5"
        assert h5_path.is_file()
        loaded = load_h5_episode(h5_path, episode=0)
        assert len(loaded) == 2
        assert loaded[0].goal == "place red cube"
        assert loaded[0].ref.phase == "demonstration" and loaded[1].ref.phase == "execution"
        assert loaded[1].ref.step == 1
        assert np.array_equal(loaded[0].cameras["front"].rgb, rgb0)
        assert np.allclose(loaded[0].cameras["front"].depth_m, depth0, atol=1e-5)
        assert np.allclose(loaded[0].cameras["front"].camera_to_world, c2w, atol=1e-10)
        assert np.allclose(loaded[1].tcp, frames[1]["eef_state"], atol=1e-10)

    # Check 3 hard guard: plus_test MUST NOT record rollout_rgbd.h5
    test_dir = tmp_path / "plus_test"
    rec_test = _RolloutRecorder(test_dir, task="BinFill", domain="plus_test", episode=0)
    rec_test.open_rgbd(task_goal="secret test goal", control_freq=20, first_frame=frames[0])
    rec_test.record_frames(frames)
    rec_test.finalize({"success": False, "control_steps": 1})
    assert not (test_dir / "rollout_rgbd.h5").exists()


def test_task_scoped_rollout_mount_and_mp4_artifact_fetch(tmp_path: Path) -> None:
    """Task-scoped public_rollouts/<Task> isolates bwrap mount & allows .mp4 fetch while denying cross-task/.h5."""
    study = tmp_path / "study"
    work = study / "workspaces" / "BinFill"
    docs = study / "docs"
    fixtures = study / "fixtures"
    socks = study / "sockets"
    py_env = study / "venv"
    roll_bin = study / "public_rollouts" / "BinFill"
    roll_other = study / "public_rollouts" / "StopCube"
    for d in (work, docs, fixtures, socks, py_env, roll_bin / "attempt_0001", roll_other / "attempt_0002"):
        d.mkdir(parents=True)
    (roll_bin / "attempt_0001" / "rollout.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    (roll_bin / "attempt_0001" / "rollout_rgbd.h5").write_bytes(b"HDF5")
    (roll_other / "attempt_0002" / "rollout.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")

    cfg = SandboxConfig(
        work_dir=work,
        python_env=py_env,
        docs_dir=docs,
        fixtures_dir=fixtures,
        sockets_dir=socks,
        rollouts_dir=roll_bin,
    )
    argv = build_bwrap_argv(cfg, ["python", "-V"])
    ro_pairs = [(argv[i + 1], argv[i + 2]) for i, tok in enumerate(argv) if tok == "--ro-bind"]
    assert (str(roll_bin.resolve()), "/sandbox/rollouts/BinFill") in ro_pairs

    ledger = RolloutLedger.initialize(
        study / "ledger",
        method="PoliAct-CA1",
        setting="hybrid",
        budget=10,
        training_episodes={"BinFill": [{"episode": 0, "seed": 1}]},
        source_fingerprint={"fingerprint_sha256": "abc", "file_count": 0, "files": {}},
    )
    backend = LocalSandboxBackend(
        sandbox_cfg=cfg,
        ledger=ledger,
        audit_store=AuditStore(study / "audit"),
        use_bwrap=False,
    )
    # Both BinFill-prefixed and relative paths work for own task's mp4
    r1 = backend.fetch_artifact("BinFill", "rollouts", "BinFill/attempt_0001/rollout.mp4")
    r2 = backend.fetch_artifact("BinFill", "rollouts", "attempt_0001/rollout.mp4")
    assert r1["ok"] and Path(r1["local_path"]).is_file()
    assert r2["ok"] and Path(r2["local_path"]).is_file()

    # Cross-task rollout fetch and raw .h5 fetch MUST fail
    with pytest.raises((FileNotFoundError, PermissionError)):
        backend.fetch_artifact("BinFill", "rollouts", "../StopCube/attempt_0002/rollout.mp4")
    with pytest.raises((FileNotFoundError, PermissionError)):
        backend.fetch_artifact("BinFill", "rollouts", "StopCube/attempt_0002/rollout.mp4")
    with pytest.raises(PermissionError):
        backend.fetch_artifact("BinFill", "rollouts", "BinFill/attempt_0001/rollout_rgbd.h5")
