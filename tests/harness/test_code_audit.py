"""Policy signals, host attestations and default-on development/freeze blind-audit gates."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
from unittest.mock import Mock

import pytest

from poliact_harness import cli, freeze
from poliact_harness.agent_hook import HookPolicy, evaluate_pre_tool_use
from poliact_harness.code_audit import (
    extract_policy_signals, latest_passing_audit, record_code_audit, verify_code_audit_gate,
)
from poliact_harness.ledger import RolloutLedger


def test_signal_scan_and_cli(tmp_path, capsys):
    policy = tmp_path / "policy"
    policy.mkdir()
    source = '''TRACKER_SPEC: dict = {"red": 93}
custom = {"geometry": {"min_area_px": 94}}
bundle = {"a": {"world": {}}, "b": {"observation": {"sat": 95}}}
OTHER = 0.27
def act(rgb, tcp, api):
    api.start(spec=rgb[9] > 96)
    api.start_all(specs={"foo": 97})
    api.other(spec=rgb[0] > 33)
    FRAME_TIMEOUT = 6
    try:
        for i in range(12):
            if tcp[:, 1] < -0.24 and rgb[2] > 42:
                break
        return []
    except NeedObservation:
        return None
    rgb[::5]
    return ()
'''
    (policy / "policy.py").write_text(source)
    (policy / "helper.py").write_text("SCALE: float = -0.5\nNORMAL = 0.5\n")
    (policy / "data.json").write_text("{}")
    cache = policy / "__pycache__"
    cache.mkdir()
    (cache / "ignored.py").write_text("invalid python !")
    output = tmp_path / "scan.json"
    assert cli.main(["code-audit-scan", "--policy", str(policy), "--json-out", str(output)]) == 0
    scan = json.loads(capsys.readouterr().out)
    assert scan == json.loads(output.read_text()) == extract_policy_signals(policy)
    tree = freeze.hash_directory_tree(policy)
    assert scan["policy_dir"] == str(policy.resolve())
    assert scan["file_count"] == 3 and scan["policy_sha256"] == tree["tree_sha256"]
    assert scan["total_loc"] == len(source.splitlines()) + 2
    assert scan["skipped_tracker_spec_blocks"] == 5
    signals = scan["signals"]

    def lines(key):
        return [e["line"] for e in signals[key] if e["file"] == "policy.py"]

    assert lines("numeric_comparisons_and_literals") == [4, 8, 12]
    assert lines("axis_and_coordinate_indexing") == [8, 12]
    assert lines("appearance_and_pixel_thresholds") == [8, 12, 17]
    assert lines("temporal_and_loop_bounds") == [9, 11, 17]
    assert lines("early_exits_and_exception_handlers") == [13, 14, 15, 16, 18]
    assert lines("conditional_early_returns") == [16]
    handler = signals["early_exits_and_exception_handlers"][2]
    assert "except NeedObservation" in handler["code"] and "return None" in handler["code"]
    assert handler["function"] == "act"
    assert signals["numeric_comparisons_and_literals"][0] == {
        "file": "helper.py", "line": 1, "function": "<module>", "code": "SCALE: float = -0.5",
    }
    for entries in signals.values():
        assert all(set(e) == {"file", "line", "function", "code"} for e in entries)
        assert len(entries) == len({(e["file"], e["line"]) for e in entries})
    (policy / "link.py").symlink_to(policy / "policy.py")
    with pytest.raises(freeze.FreezeIntegrityError, match="Symlink"):
        extract_policy_signals(policy)


def test_audit_records_and_cli(tmp_path, capsys):
    policy = tmp_path / "policy"
    policy.mkdir()
    (policy / "policy.py").write_text("pass")
    root = tmp_path / "host"
    args = dict(task="T", stage="review", policy_dir=policy)
    with pytest.raises(ValueError, match="policy_sha256 does not match current policy_dir"):
        record_code_audit(root, verdict="PASS", policy_sha256="old", **args)
    assert not root.exists()
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"summary": "reviewed", "advisories": [{"line": 1}], "blockers": []}))
    cmd = ["record-code-audit", "--audit-root", str(root), "--task", "T", "--stage", "review",
           "--verdict", "PASS", "--policy", str(policy), "--report-json", str(report), "--auditor-id", "peer"]
    assert cli.main(cmd) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["summary"] == "reviewed" and first["advisories"] == [{"line": 1}]
    assert first["blockers"] == [] and first["auditor_id"] == "peer"
    assert datetime.fromisoformat(first["timestamp"]).utcoffset() == timedelta(0)
    second = record_code_audit(root, verdict="PASS", summary="second", **args)
    rejected = record_code_audit(root, verdict="REJECT", **args)
    unrelated = record_code_audit(root, task="T", stage="review", verdict="PASS", policy_sha256="other")
    records = [json.loads(line) for line in (root / "code_audits/T.jsonl").read_text().splitlines()]
    assert records == [first, second, rejected, unrelated]
    assert latest_passing_audit(root, "T", first["policy_sha256"]) == second
    assert verify_code_audit_gate(root, "other", policy)["record"] is None
    (policy / "asset").write_bytes(b"changed")
    assert not verify_code_audit_gate(root, "T", policy)["passed"]


@pytest.mark.parametrize("override", [
    {"task": ""}, {"task": "../outside"}, {"stage": " "}, {"verdict": "UNKNOWN"}, {"policy_sha256": ""},
])
def test_invalid_record(tmp_path, override):
    args = dict(task="T", stage="review", verdict="PASS", policy_sha256="digest")
    with pytest.raises(ValueError):
        record_code_audit(tmp_path, **(args | override))
    assert not (tmp_path / "code_audits").exists()


def test_concurrent_audit_appends(tmp_path):
    def append(i):
        return record_code_audit(tmp_path, task="T", stage="review", verdict="PASS",
                                 policy_sha256="s", summary=str(i) + "a" * 12000)
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(append, range(16)))
    on_disk = [json.loads(line) for line in (tmp_path / "code_audits/T.jsonl").read_text().splitlines()]
    assert sorted(r["summary"] for r in on_disk) == sorted(r["summary"] for r in records)


def test_scoped_hook_rules(tmp_path):
    cfg = tmp_path / "hook.json"
    cfg.write_text(json.dumps({
        "workspace_root": str(tmp_path / "work"), "audit_root": str(tmp_path / "host"),
        "read_only": True, "allowed_message_recipients": ["coordinator"],
        "conversation_scopes": {
            "peer": {"allowed_message_recipients": ["developer", "coordinator"]},
            "developer": {"read_only": False},
        },
    }))
    policy = HookPolicy.from_file(cfg)
    artifact = tmp_path / "artifacts"

    def check(conv, tool, **params):
        return evaluate_pre_tool_use({"conversationId": conv, "artifactDirectoryPath": str(artifact),
                                      "toolCall": {"name": tool, "args": params}}, policy)

    for tool in ("write_file", "edit_file"):
        assert check("peer", tool, Path=str(artifact / "file")) == {
            "decision": "deny", "reason": "Read-only scoped agent cannot write or edit files",
        }
        assert check("developer", tool, Path=str(artifact / "file"))["decision"] == "allow"
    for recipient in ("developer", "coordinator"):
        assert check("peer", "send_message", Recipient=recipient)["decision"] == "allow"
    assert check("peer", "send_message", Recipient="another-task")["decision"] == "deny"
    assert check("peer", "send_message")["decision"] == "deny"
    assert check("developer", "send_message", Recipient="another-task")["decision"] == "deny"


def test_pre_first_plus_gate(tmp_path, monkeypatch, capsys):
    workspace = tmp_path / "work"
    policy = workspace / "T"
    policy.mkdir(parents=True)
    entry = policy / "policy.py"
    entry.write_text("pass")
    root = tmp_path / "host"
    cfg = tmp_path / "bridge.json"
    config = dict(ssh_host="host", ssh_port=22, ssh_user="user", remote_python="python",
                  remote_study_root="study", workspace=str(workspace), audit_root=str(root),
                  control_path=str(tmp_path / "ctl"), auditor_conversation_id="peer")
    cfg.write_text(json.dumps(config))
    backend = Mock()
    backend.plus_status.return_value = {"used": 0}
    backend.run_policy.return_value = {"ok": True}
    monkeypatch.setattr(cli, "SshRemoteSandboxBackend", lambda cfg: backend)
    cmd = ["sandbox-cli", "--config", str(cfg), "--task", "T", "run-plus-train", "--policy"]

    assert cli.main(cmd + ["T/policy.py"]) == 2
    blocked = json.loads(capsys.readouterr().out)
    assert blocked == {
        "ok": False, "blocked_by": "code_audit_gate", "stage": "stage1_pre_plus", "task": "T",
        "policy_sha256": freeze.hash_directory_tree(policy)["tree_sha256"], "auditor_conversation_id": "peer",
        "message": "Stage 1 blind code audit PASS is required for current policy_sha256 before the first Plus TRAIN start (0 starts consumed).",
    }
    backend.run_policy.assert_not_called()
    record_code_audit(root, task="T", stage="review", verdict="PASS", policy_dir=policy)
    assert cli.main(cmd + ["T"]) == 0
    backend.run_policy.assert_called_once()
    entry.write_text("x = 12")
    assert cli.main(cmd + ["T"]) == 2
    assert backend.run_policy.call_count == 1
    with pytest.raises(ValueError, match="workspace"):
        cli.main(cmd + ["../host"])
    with pytest.raises(FileNotFoundError):
        cli.main(cmd + ["missing"])
    backend.plus_status.return_value = {"used": 1}
    assert cli.main(cmd + ["T"]) == 0
    backend.plus_status.reset_mock()
    assert cli.main([*cmd[:-2], "run-original", "--policy", "T"]) == 0
    cfg.write_text(json.dumps(config | {"require_code_audit_gate": False}))
    assert cli.main(cmd + ["T"]) == 0
    backend.plus_status.assert_not_called()


def test_pre_freeze_gate(tmp_path, monkeypatch):
    study = tmp_path / "study"
    policies = tmp_path / "policies"
    framework = tmp_path / "framework"
    framework.mkdir()
    (framework / "module.py").write_text("pass")
    for name in ("first", "second", "other"):
        (policies / name).mkdir(parents=True)
    for name in ("first", "second"):
        (policies / name / "policy.py").write_text("pass")
    RolloutLedger.initialize(study, method="test", setting="hybrid", budget=1,
                             training_episodes={"first": [{"seed": 1, "episode": 0}]},
                             source_fingerprint={"fingerprint_sha256": "h"})
    root = tmp_path / "host"
    kwargs = dict(framework_dir=framework, policies_dir=policies, code_audit_root=root)
    with pytest.raises(freeze.FreezeIntegrityError, match="first, second"):
        freeze.freeze_study(study, **kwargs)
    for name in ("first", "second"):
        record_code_audit(root, task=name, stage="review", verdict="PASS", policy_dir=policies / name)
    (policies / "first/data").write_text("v1")
    with pytest.raises(freeze.FreezeIntegrityError, match="first"):
        freeze.freeze_study(study, **kwargs)
    record_code_audit(root, task="first", stage="review", verdict="PASS", policy_dir=policies / "first")

    original_copy = freeze._copy_tree_immutable
    def changed_copy(src, dst):
        if src == policies:
            (policies / "first/data").write_text("v2")
        original_copy(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(freeze, "_copy_tree_immutable", changed_copy)
        with pytest.raises(freeze.FreezeIntegrityError, match="changed during freeze: first"):
            freeze.freeze_study(study, **kwargs)
    assert not (study / "evaluation/frozen_policies").exists()
    assert not (study / "evaluation/frozen_framework").exists()
    record_code_audit(root, task="first", stage="review", verdict="PASS", policy_dir=policies / "first")
    assert cli.main(["freeze", "--study-root", str(study), "--framework-dir", str(framework),
                     "--policies-dir", str(policies), "--code-audit-root", str(root)]) == 0
    assert freeze.verify_frozen_study(study)["verified"]

    # Explicit opt-out via --no-require-code-audit works when requested
    study_optout = tmp_path / "study_optout"
    RolloutLedger.initialize(study_optout, method="test", setting="hybrid", budget=1,
                             training_episodes={"first": [{"seed": 1, "episode": 0}]},
                             source_fingerprint={"fingerprint_sha256": "h"})
    assert cli.main(["freeze", "--study-root", str(study_optout), "--framework-dir", str(framework),
                     "--policies-dir", str(policies), "--no-require-code-audit"]) == 0
    assert freeze.verify_frozen_study(study_optout)["verified"]


def test_conditional_early_returns_signal(tmp_path):
    policy = tmp_path / "policy"
    policy.mkdir()
    source = '''def pick(cands, ok):
    if not cands:
        return {"status": "target_not_actionable"}
    if not ok:
        return False
    if len(cands) == 1:
        return cands[0]
    try:
        if len(cands) > 5:
            return
        if len(cands) == 3:
            return (False, "ambiguous")
        if len(cands) == 4:
            return (None, "retry")
    except RuntimeError:
        return {}
    return {"status": "done"}
'''
    (policy / "policy.py").write_text(source)
    scan = extract_policy_signals(policy)
    lines = [e["line"] for e in scan["signals"]["conditional_early_returns"]]
    # Line 3 (dict), 5 (False), 10 (bare return), 12 ((False, ...)), 14 ((None, ...)), 16 (except {})
    # Line 7 (normal return cands[0]) and line 17 (top-level final return dict) are NOT flagged.
    assert lines == [3, 5, 10, 12, 14, 16]

