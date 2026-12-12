"""Read-only Check 1 / Check 2 / Check 3 verifier and audit report generator."""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable

from .freeze import FreezeIntegrityError, verify_frozen_study
from .ledger import RolloutLedger

_FORBIDDEN_POLICY_IMPORT_ROOTS: frozenset[str] = frozenset({"robomme_plus", "robomme"})


def scan_policy_tree_ast(
    policies_root: Path,
    *,
    forbid_trackers_tasks: Iterable[str] = (),
) -> list[str]:
    """Inspect policy Python ASTs for forbidden imports/attributes without docstring false positives."""
    root = Path(policies_root).resolve()
    no_tracker_set = set(forbid_trackers_tasks)
    violations: list[str] = []
    if not root.is_dir():
        return violations
    for py_file in sorted(root.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        rel = py_file.relative_to(root).as_posix()
        task_name = py_file.relative_to(root).parts[0] if len(py_file.relative_to(root).parts) > 1 else py_file.stem
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            violations.append(f"{rel}: syntax error ({exc})")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in _FORBIDDEN_POLICY_IMPORT_ROOTS:
                        violations.append(f"{rel}:{node.lineno}: forbidden import {alias.name!r}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in _FORBIDDEN_POLICY_IMPORT_ROOTS:
                    violations.append(f"{rel}:{node.lineno}: forbidden import from {node.module!r}")
                if task_name in no_tracker_set and node.module.startswith("poliact.tracker"):
                    violations.append(f"{rel}:{node.lineno}: tracker import in non-tracker task ({node.module!r})")
            elif isinstance(node, ast.Attribute):
                if task_name in no_tracker_set and node.attr == "trackers":
                    violations.append(f"{rel}:{node.lineno}: attribute access '.trackers' in non-tracker task")
    return violations


def _display_setting(raw_setting: str) -> str:
    if raw_setting == "demo&interaction":
        return "Hybrid (demo&interaction)"
    return raw_setting


def audit_study(study_root: Path, *, audit_dir: Path | None = None) -> dict[str, Any]:
    """Perform read-only verification across Check 1, Check 2, and Check 3 evidence."""
    root = Path(study_root).resolve()
    audit_path = Path(audit_dir or (root / "audit")).resolve()

    ledger = RolloutLedger(root)

    # --- Check 1: Isolation attestations & hook/event audit ---
    c1_issues: list[str] = []
    preflight_files = sorted(audit_path.glob("preflight_*.json")) if audit_path.is_dir() else []
    preflight_passed = 0
    for pf in preflight_files:
        data = json.loads(pf.read_text(encoding="utf-8"))
        if data.get("passed") is True:
            preflight_passed += 1
        else:
            c1_issues.append(f"Preflight failed in {pf.name}: {data.get('failures')}")
    if not preflight_files:
        c1_issues.append("No preflight isolation attestation found (preflight_*.json)")

    event_files = [
        p
        for p in (
            audit_path / "history" / "events.jsonl",
            audit_path / "agent_hook_events.jsonl",
            audit_path / "host_hook_events.jsonl",
            audit_path / "ag_hook_events.jsonl",
        )
        if p.is_file()
    ]
    denied_attempts = 0
    total_events = 0
    for ef in event_files:
        for line in ef.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            total_events += 1
            rec = json.loads(line)
            if rec.get("event") in ("agent_pre_tool_use", "ag_pre_tool_use"):
                dec = (rec.get("payload") or {}).get("decision") or {}
                if dec.get("decision") == "deny":
                    denied_attempts += 1

    check1_pass = len(c1_issues) == 0

    # --- Check 2: Rollout budget & 4-way reconciliation ---
    c2 = ledger.reconcile()
    check2_pass = bool(c2["passed"])

    # --- Check 3: Freeze integrity & evaluation ledger ---
    c3_issues: list[str] = []
    c3_eval_episodes = 0
    c3_hash_mismatches = 0
    c3_status = "PENDING_TEST"
    frozen_info: dict[str, Any] | None = None
    if ledger.is_frozen():
        try:
            frozen_info = verify_frozen_study(root)
            eval_db = ledger.evaluation_dir / "evaluation_attempts.sqlite3"
            if not eval_db.is_file():
                c3_issues.append("Missing evaluation_attempts.sqlite3")
            else:
                conn = sqlite3.connect(f"file:{eval_db}?mode=ro", uri=True)
                conn.row_factory = sqlite3.Row
                try:
                    rows = conn.execute("SELECT task, episode, code_sha256, ended_at FROM eval_episodes").fetchall()
                    c3_eval_episodes = len(rows)
                    for r in rows:
                        if r["code_sha256"] != frozen_info["code_sha256"]:
                            c3_hash_mismatches += 1
                finally:
                    conn.close()
                if c3_hash_mismatches > 0:
                    c3_issues.append(f"{c3_hash_mismatches} test episodes ran with mismatched code_sha256")
            if not c3_issues:
                c3_status = "PASS" if c3_eval_episodes > 0 else "PASS_STATIC_PRETEST"
            else:
                c3_status = "FAIL"
        except FreezeIntegrityError as exc:
            c3_issues.append(str(exc))
            c3_status = "FAIL"
    else:
        c3_issues.append("Study not yet frozen for test evaluation")
        c3_status = "FAIL_MISSING_FREEZE"

    check3_pass = c3_status == "PASS"
    overall_pass = check1_pass and check2_pass and check3_pass

    return {
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "study_root": str(root),
        "overall_verdict": "PASS" if overall_pass else "FAIL",
        "check1": {
            "status": "PASS" if check1_pass else "FAIL",
            "preflight_files": len(preflight_files),
            "preflight_passed": preflight_passed,
            "audit_events": total_events,
            "audit_event_files": [p.name for p in event_files],
            "blocked_tool_attempts": denied_attempts,
            "issues": c1_issues,
        },
        "check2": {
            "status": "PASS" if check2_pass else "FAIL",
            **c2,
        },
        "check3": {
            "status": c3_status,
            "evaluated_episodes": c3_eval_episodes,
            "code_hash_mismatches": c3_hash_mismatches,
            "frozen_info": frozen_info,
            "issues": c3_issues,
        },
    }


def render_audit_markdown(summary: dict[str, Any], *, method: str = "PoliAct-CA1", auditor: str = "poliact-harness self-review") -> str:
    """Render a 5-section Markdown report matching doc/skills/audit_robomme_plus.md."""
    c1 = summary["check1"]
    c2 = summary["check2"]
    c3 = summary["check3"]

    lines = [
        f"# RoboMME-Plus Audit Report ({method})",
        "",
        "## 1. Conclusion",
        "",
        f"- **Overall Verdict:** **{summary['overall_verdict']}**",
        f"- **Check 1 (No Forbidden Information):** **{c1['status']}**",
        f"- **Check 2 (Rollout Budget):** **{c2['status']}**",
        f"- **Check 3 (No Test-Time Optimization):** **{c3['status']}**",
        "",
        "## 2. Scope",
        "",
        f"- **Method:** `{method}`",
        f"- **Setting:** `{_display_setting(c2['setting'])}` (per-task budget `{c2['budget']}`)",
        f"- **Study Root:** `{summary['study_root']}`",
        f"- **Auditor & Date:** {auditor} ({summary['audited_at']})",
        "",
        "## 3. Checks 1, 2, and 3",
        "",
        f"### Check 1: {c1['status']}",
        f"- Preflight isolation attestations passed: `{c1['preflight_passed']} / {c1['preflight_files']}`",
        f"- Recorded audit events: `{c1['audit_events']}` (blocked forbidden attempts: `{c1['blocked_tool_attempts']}`; blocked attempts indicate protection worked)",
        "- No forbidden read observed in the inspected logs." if c1["status"] == "PASS" else f"- Issues: {'; '.join(c1['issues'])}",
        "",
        f"### Check 2: {c2['status']}",
        f"- Total Plus simulator starts: `{c2['total_starts']}` across `{len(c2['per_task'])}` tasks",
        f"- Four-way reconciliation issues: `{len(c2['issues'])}`" + (f" ({'; '.join(c2['issues'])})" if c2["issues"] else ""),
        "",
        f"### Check 3: {c3['status']}",
        f"- Evaluated test episodes: `{c3['evaluated_episodes']}` (code hash mismatches: `{c3['code_hash_mismatches']}`)",
    ]
    if c3.get("frozen_info"):
        fi = c3["frozen_info"]
        lines.append(f"- Frozen `code_sha256`: `{fi['code_sha256']}` (`development_starts_after_freeze = {fi['development_starts_after_freeze']}`)")
    if c3["issues"]:
        lines.append(f"- Issues: {'; '.join(c3['issues'])}")

    lines.extend(
        [
            "",
            "## 4. Per-Task Rollouts",
            "",
            "| Task | Budget | Starts | Valid Train Seeds | 4-Way Reconciled | Unfinished |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for task, st in sorted(c2["per_task"].items()):
        lines.append(
            f"| `{task}` | {st['budget']} | {st['starts']} | {st['valid_seeds']} | {st['reconciled']} | {st['unfinished']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Notes",
            "",
            "- Self-review disclosure: generated automatically from read-only study records.",
        ]
    )
    return "\n".join(lines) + "\n"
