"""End-to-end Check 1 / Check 2 / Check 3 freeze, evaluator, audit report, and repo cleanliness tests."""
from __future__ import annotations

import json
from pathlib import Path
import re
import pytest

from poliact_harness.audit_daemon import AuditStore
from poliact_harness.audit_report import audit_study, render_audit_markdown
from poliact_harness.evaluator import FrozenEvaluator, make_sandboxed_test_runner
from poliact_harness.freeze import FreezeIntegrityError, freeze_study, verify_frozen_study
from poliact_harness.ledger import RolloutLedger, StudyFrozenError


def _setup_study_with_one_dev_attempt(tmp_path: Path) -> tuple[Path, Path, Path]:
    study_root = tmp_path / "study"
    fw_dir = tmp_path / "framework"
    pol_dir = tmp_path / "policies"
    fw_dir.mkdir()
    pol_dir.mkdir()
    (fw_dir / "core.py").write_text("VERSION = 1\n", encoding="utf-8")
    (pol_dir / "BinFill.py").write_text("def act(): return 1\n", encoding="utf-8")

    ledger = RolloutLedger.initialize(
        study_root,
        method="PoliAct-CA1",
        setting="hybrid",
        budget=10,
        training_episodes={
            "BinFill": [{"episode": 0, "seed": 11}, {"episode": 1, "seed": 22}],
            "PickHighlight": [{"episode": 0, "seed": 33}, {"episode": 1, "seed": 44}],
        },
        source_fingerprint={"fingerprint_sha256": "fp_hash", "file_count": 2, "files": {}},
    )
    audit = AuditStore(study_root / "audit")
    snap = audit.snapshot_workspace(pol_dir, reason="dev_round_1")
    att = ledger.reserve("BinFill", policy_revision=snap["revision"], episode=0)
    ledger.finish(att.attempt_id, outcome={"success": True, "control_steps": 12})

    # Write clean Check 1 preflight attestation
    (study_root / "audit" / "preflight_BinFill.json").write_text(
        json.dumps({"passed": True, "failures": []}),
        encoding="utf-8",
    )
    return study_root, fw_dir, pol_dir


def test_sandboxed_test_runner_without_python_base(tmp_path: Path) -> None:
    runner = make_sandboxed_test_runner(
        study_root=tmp_path,
        runtime_root=tmp_path / "runtime",
        python_base=None,
        bwrap_bin="bwrap",
        sim_python=tmp_path / "python",
        harness_src=tmp_path / "harness",
        benchmark_src=tmp_path / "benchmark",
    )

    result = runner("BinFill", 0, 0, tmp_path / "framework", tmp_path / "policies", tmp_path / "episode")
    assert result["terminal"] == "missing_policy"


def test_full_freeze_eval_resume_and_audit_pass(tmp_path: Path) -> None:
    study_root, fw_dir, pol_dir = _setup_study_with_one_dev_attempt(tmp_path)
    ext_weight = tmp_path / "weights.bin"
    ext_weight.write_bytes(b"frozen_weights_v1")

    manifest = freeze_study(
        study_root,
        framework_dir=fw_dir,
        policies_dir=pol_dir,
        tasks=["BinFill", "PickHighlight"],
        episodes_per_task=3,
        external_dependencies={"weights": ext_weight},
    )
    assert manifest["code_sha256"]

    # Post-freeze development start MUST be rejected
    ledger = RolloutLedger(study_root)
    with pytest.raises(StudyFrozenError):
        ledger.reserve("BinFill", policy_revision="rev_after_freeze", episode=1)

    # Run multi-worker frozen evaluation
    calls = []

    def _runner(task, ep, gpu_id, f_fw, f_pol, out_dir):
        calls.append((task, ep))
        return {"success": (ep % 2 == 0), "control_steps": 10 + ep}

    ev = FrozenEvaluator(
        study_root,
        output_dir=tmp_path / "eval_out",
        episode_runner=_runner,
        gpu_ids=[0, 1],
        workers=2,
    )
    summary = ev.run(tasks=["BinFill"], episodes=[0, 1])
    assert summary["code_unchanged"] is True
    assert summary["total_episodes"] == 2
    assert summary["total_successes"] == 1

    # Duplicate without resume fails
    with pytest.raises(FreezeIntegrityError, match="Duplicate"):
        ev.run(tasks=["BinFill"], episodes=[0], resume=False)

    # Resume skips completed [0, 1] and runs only [2]
    summary2 = ev.run(tasks=["BinFill"], episodes=[0, 1, 2], resume=True)
    assert summary2["total_episodes"] == 3
    assert len(calls) == 3  # ep 0 and 1 were NOT re-run

    # Complete audit passes ALL 3 checks
    aud = audit_study(study_root)
    assert aud["check1"]["status"] == "PASS"
    assert aud["check2"]["status"] == "PASS"
    assert aud["check3"]["status"] == "PASS"
    assert aud["overall_verdict"] == "PASS"

    md = render_audit_markdown(aud)
    assert "## 1. Conclusion" in md
    assert "**PASS**" in md

    # Tampering external dependency invalidates Check 3 immediately
    ext_weight.write_bytes(b"tampered_weights")
    with pytest.raises(FreezeIntegrityError, match="External dependency file changed"):
        verify_frozen_study(study_root)
    aud_bad = audit_study(study_root)
    assert aud_bad["check3"]["status"] == "FAIL"
    assert aud_bad["overall_verdict"] == "FAIL"


def test_repository_open_source_cleanliness() -> None:
    """Ensure PoliAct-CA1 contains zero personal paths, hardcoded IPs, secrets, or third-party agent/vendor names."""
    repo_root = Path(__file__).resolve().parents[2]
    forbidden_ci = re.compile(
        r"(/Users/|/home/|/data/shared_folder|"
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b|"
        r"\b(codex|claude|anthropic|gemini|antigravity|cursor|windsurf|deepseek|chatgpt|copilot|openai)\b|"
        r"sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{30,}|ghp_[A-Za-z0-9]{20,})",
        re.I,
    )
    forbidden_cs = re.compile(r"\b(TODO|FIXME|HACK)\b")
    forbidden_secrets = re.compile(
        r"(/Users/|/home/|/data/shared_folder|"
        r"\b(?:\d{1,3}\.){3}\d{1,3}\b|"
        r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|"
        r"sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{30,}|ghp_[A-Za-z0-9]{20,})",
        re.I,
    )
    allowed_ips = {"127.0.0.1", "0.0.0.0", "1.1.1.1"}
    hits: list[str] = []
    for path in sorted(repo_root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in path.parts for part in (".git", ".venv", "__pycache__", ".pytest_cache")) or any(
            part.endswith(".egg-info") for part in path.parts
        ):
            continue
        if path.name == "test_freeze_eval_audit.py":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        # Archived official run results, immutable frozen solutions, SUBMISSION.md, and root README.md
        # legitimately record exact model/agent/auditor metadata (and immutable generated code identifiers
        # such as `self.cursor`); still enforce strict secret, personal-path, and hardcoded-IP hygiene.
        rel_path = path.relative_to(repo_root)
        if any(p in rel_path.parts for p in ("results", "solutions")) or rel_path.as_posix() in {"SUBMISSION.md", "README.md"}:
            for lineno, line in enumerate(text.splitlines(), 1):
                for m in forbidden_secrets.finditer(line):
                    if m.group(0) in allowed_ips:
                        continue
                    hits.append(f"{path.relative_to(repo_root)}:{lineno}: [{m.group(0)}] {line.strip()[:120]}")
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for m in forbidden_ci.finditer(line):
                if m.group(0) in allowed_ips:
                    continue
                hits.append(f"{path.relative_to(repo_root)}:{lineno}: [{m.group(0)}] {line.strip()[:120]}")
            for m in forbidden_cs.finditer(line):
                hits.append(f"{path.relative_to(repo_root)}:{lineno}: [{m.group(0)}] {line.strip()[:120]}")
    assert hits == [], "Open-source cleanliness violations found:\n" + "\n".join(hits)


def test_all_16_task_guides_complete_and_compliant() -> None:
    """Verify all 16 RoboMME-Plus task guides exist, match the template contract, and contain no pre-baked numeric calibration constants."""
    repo_root = Path(__file__).resolve().parents[2]
    guides_dir = repo_root / "prompts" / "task_guides"
    expected_tasks = {
        "BinFill", "ButtonUnmask", "ButtonUnmaskSwap", "InsertPeg",
        "MoveCube", "PatternLock", "PickHighlight", "PickXtimes",
        "RouteStick", "StopCube", "SwingXtimes", "VideoPlaceButton",
        "VideoPlaceOrder", "VideoRepick", "VideoUnmask", "VideoUnmaskSwap",
    }
    found = {p.name.removeprefix("TASK_GUIDE_").removesuffix(".md") for p in guides_dir.glob("TASK_GUIDE_*.md")}
    assert found == expected_tasks

    calibration_re = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mm|cm|m|rad|px|ms|Hz)\b")
    violations: list[str] = []
    for task in sorted(expected_tasks):
        p = guides_dir / f"TASK_GUIDE_{task}.md"
        text = p.read_text(encoding="utf-8")
        assert f"# Task Guide: {task}" in text
        assert "## 1. Official Task Definition & Sandbox Inputs" in text
        assert "## 2. Public Demo Observations & Key Challenges" in text
        assert "## 3." not in text
        assert "/run/poliact/llm.sock" not in text
        assert "ctx.reasoner" not in text
        assert f"`/sandbox/demos/record_dataset_{task}.h5`" in text
        assert f"`policies/{task}/`" in text
        assert f"`policies/{task}/policy.py`" in text
        for lineno, line in enumerate(text.splitlines(), 1):
            for m in calibration_re.finditer(line):
                violations.append(f"{p.name}:{lineno}: [{m.group(0)}] {line.strip()[:100]}")
    assert violations == [], "Pre-baked physical calibration literals in task guides:\n" + "\n".join(violations)


def test_policy_driver_loads_multifile_folder(tmp_path: Path) -> None:
    """Verify policies/<Task>/ directories support both sibling imports and package-relative imports."""
    from poliact_harness.policy_driver import _invoke_run_episode, load_policy_module

    pol_dir = tmp_path / "policies" / "DemoMultiFile"
    pol_dir.mkdir(parents=True)
    (pol_dir / "helpers.py").write_text("VALUE = 21\n", encoding="utf-8")
    (pol_dir / "sub_ctrl.py").write_text("def double(x):\n    return x * 2\n", encoding="utf-8")
    (pol_dir / "policy.py").write_text(
        "import helpers\n"
        "from .sub_ctrl import double\n"
        "ACTION_SPACE = 'joint_servo'\n"
        "def run_episode(sim, reset_packet):\n"
        "    return {'answer': double(helpers.VALUE)}\n",
        encoding="utf-8",
    )
    mod_by_dir = load_policy_module(pol_dir)
    assert mod_by_dir.ACTION_SPACE == "joint_servo"
    assert _invoke_run_episode(mod_by_dir.run_episode, None, {}) == {"answer": 42}
    mod_by_file = load_policy_module(pol_dir / "policy.py")
    assert _invoke_run_episode(mod_by_file.run_episode, None, {}) == {"answer": 42}


def test_audit_merges_host_hook_events_and_ast_policy_scan(tmp_path: Path) -> None:
    """Verify hook log compatibility and AST scanning of actual imports and attributes."""
    from poliact_harness.audit_report import scan_policy_tree_ast

    study_root, fw_dir, pol_dir = _setup_study_with_one_dev_attempt(tmp_path)
    # Write current and legacy hook logs alongside the host's events.jsonl.
    hook_events = {"agent_hook_events.jsonl": "agent_pre_tool_use", "ag_hook_events.jsonl": "ag_pre_tool_use"}
    for filename, event in hook_events.items():
        record = {"event": event, "payload": {"decision": {"decision": "deny", "reason": "blocked"}}}
        (study_root / "audit" / filename).write_text(json.dumps(record) + "\n", encoding="utf-8")
    freeze_study(study_root, framework_dir=fw_dir, policies_dir=pol_dir, tasks=["BinFill"], episodes_per_task=1)
    FrozenEvaluator(
        study_root,
        output_dir=tmp_path / "eval_ast",
        episode_runner=lambda task, ep, gpu_id, f_fw, f_pol, out_dir: {"success": True, "control_steps": 5},
        gpu_ids=[0],
        workers=1,
    ).run(tasks=["BinFill"], episodes=[0])

    aud = audit_study(study_root)
    assert aud["check1"]["blocked_tool_attempts"] == 2
    assert hook_events.keys() <= set(aud["check1"]["audit_event_files"])
    md = render_audit_markdown(aud)
    assert "Hybrid (demo&interaction)" in md

    # AST scan ignores docstring mentioning ctx.trackers, catches actual code usage
    pol_tree = tmp_path / "ast_policies"
    (pol_tree / "StopCube").mkdir(parents=True)
    (pol_tree / "StopCube" / "policy.py").write_text(
        '"""Policy without ctx.trackers."""\n'
        "def run_episode(sim, reset_packet):\n"
        "    return {}\n",
        encoding="utf-8",
    )
    assert scan_policy_tree_ast(pol_tree, forbid_trackers_tasks=["StopCube"]) == []

    (pol_tree / "StopCube" / "bad.py").write_text("def f(ctx):\n    return ctx.trackers\n", encoding="utf-8")
    hits = scan_policy_tree_ast(pol_tree, forbid_trackers_tasks=["StopCube"])
    assert len(hits) == 1 and ".trackers" in hits[0]
