"""Two-layer cryptographic freeze for Check 3 (no test-time optimization)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from typing import Any, Iterable

from . import TASKS
from ._ipc import utc_now as _utc_now
from ._tree_hash import EXCLUDED_TREE_DIRS, FreezeIntegrityError, hash_directory_tree
from .code_audit import verify_code_audit_gate
from .ledger import RolloutLedger
from .materials import sha256_file


def _copy_tree_immutable(src: Path, dst: Path) -> None:
    """Copy a directory tree without symlinks and lock all copied files read-only (0444)."""
    src_root = Path(src).resolve()
    dst_root = Path(dst)
    dst_root.mkdir(parents=True, exist_ok=False)
    for dirpath, dirnames, filenames in os.walk(src_root, followlinks=False):
        dirnames[:] = [
            d for d in sorted(dirnames)
            if d not in EXCLUDED_TREE_DIRS
        ]
        for d in dirnames:
            full_d = Path(dirpath) / d
            if full_d.is_symlink():
                raise FreezeIntegrityError(f"Symlink directory forbidden during freeze copy: {full_d}")
            (dst_root / full_d.relative_to(src_root)).mkdir(parents=True, exist_ok=True)
        for fname in sorted(filenames):
            if fname == ".DS_Store" or fname.endswith((".pyc", ".pyo")):
                continue
            full_f = Path(dirpath) / fname
            if full_f.is_symlink():
                raise FreezeIntegrityError(f"Symlink file forbidden during freeze copy: {full_f}")
            target = dst_root / full_f.relative_to(src_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(full_f, target)
            target.chmod(0o444)


def freeze_study(
    study_root: Path,
    *,
    framework_dir: Path,
    policies_dir: Path,
    tasks: Iterable[str] = TASKS,
    episodes_per_task: int = 50,
    external_dependencies: dict[str, Path] | None = None,
    require_code_audit: bool = True,
    code_audit_root: Path | None = None,
) -> dict[str, Any]:
    """Create an immutable cryptographic freeze and initialize evaluation_attempts.sqlite3."""
    ledger = RolloutLedger(study_root)
    arena = ledger.verify_binding().get("benchmark") == "robomemarena"
    if ledger.is_frozen():
        raise FileExistsError(f"Study {study_root} is already frozen; refusing to overwrite existing freeze")

    if arena:
        require_code_audit = True
        if tasks is TASKS:
            tasks = json.loads(ledger.study_json_path.read_text(encoding="utf-8"))["tasks"]
    task_list = list(tasks)
    approved = {}
    if require_code_audit:
        audit_root = code_audit_root or (ledger.root / "audit")
        missing = []
        for sub in sorted(Path(policies_dir).iterdir()):
            if (sub / "policy.py").is_file():
                gate = verify_code_audit_gate(audit_root, sub.name, sub, required_stage="STAGE2" if arena else None)
                approved[sub.name] = gate["policy_sha256"]
                if not gate["passed"]:
                    missing.append(sub.name)
        if arena:
            missing.extend(sorted(set(task_list) - approved.keys()))
        if missing:
            raise FreezeIntegrityError(f"Missing or stale code audit PASS for: {', '.join(missing)}")

    eval_dir = ledger.evaluation_dir
    eval_dir.mkdir(parents=True, exist_ok=True)

    frozen_framework_dir = eval_dir / "frozen_framework"
    frozen_policies_dir = ledger.root / "frozen/policies" if arena else eval_dir / "frozen_policies"
    frozen_policies_dir.parent.mkdir(parents=True, exist_ok=True)
    if require_code_audit:
        # Bind the freeze to the reviewed bytes even if sources change during the copy.
        with TemporaryDirectory(dir=eval_dir) as tmp:
            staged = Path(tmp) / "policies"
            _copy_tree_immutable(policies_dir, staged)
            copied = {sub.name: hash_directory_tree(sub)["tree_sha256"] for sub in staged.iterdir()
                      if (sub / "policy.py").is_file()}
            if copied != approved:
                changed = sorted(k for k in approved.keys() | copied.keys() if approved.get(k) != copied.get(k))
                raise FreezeIntegrityError(f"Policies changed during freeze: {', '.join(changed)}")
            _copy_tree_immutable(framework_dir, frozen_framework_dir)
            staged.rename(frozen_policies_dir)
    else:
        _copy_tree_immutable(framework_dir, frozen_framework_dir)
        _copy_tree_immutable(policies_dir, frozen_policies_dir)

    fw_hash = hash_directory_tree(frozen_framework_dir)
    pol_hash = hash_directory_tree(frozen_policies_dir, allow_empty=True)

    ext_manifest: dict[str, Any] = {}
    for dep_name, dep_path in sorted((external_dependencies or {}).items()):
        p = Path(dep_path).resolve()
        if p.is_file():
            ext_manifest[dep_name] = {
                "path": str(p),
                "kind": "file",
                "sha256": sha256_file(p),
                "mtime_ns": p.stat().st_mtime_ns,
            }
        elif p.is_dir():
            h = hash_directory_tree(p, allow_empty=True)
            ext_manifest[dep_name] = {
                "path": str(p),
                "kind": "dir",
                "tree_sha256": h["tree_sha256"],
                "file_count": h["file_count"],
            }
        else:
            raise FileNotFoundError(f"External dependency not found: {p}")

    combined_payload = {
        "framework_sha256": fw_hash["tree_sha256"],
        "policies_sha256": pol_hash["tree_sha256"],
    }
    combined_sha = hashlib.sha256(
        json.dumps(combined_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    dev_attempts = ledger.total_attempts()
    manifest = {
        "format_version": 1,
        "frozen_at": _utc_now(),
        "study_root": str(ledger.root),
        "development_attempt_count": dev_attempts,
        "tasks": task_list,
        "episodes_per_task": int(episodes_per_task),
        "framework_sha256": fw_hash["tree_sha256"],
        "framework_file_count": fw_hash["file_count"],
        "policies_sha256": pol_hash["tree_sha256"],
        "policies_file_count": pol_hash["file_count"],
        "code_sha256": combined_sha,
        "external_dependencies": ext_manifest,
    }

    # Initialize independent Check-3 evaluation SQLite ledger with UNIQUE(task, episode)
    eval_db = eval_dir / "evaluation_attempts.sqlite3"
    conn = sqlite3.connect(str(eval_db), timeout=60.0, isolation_level=None)
    try:
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            CREATE TABLE eval_episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT NOT NULL,
                episode INTEGER NOT NULL,
                code_sha256 TEXT NOT NULL,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                success INTEGER,
                terminal TEXT,
                control_steps INTEGER,
                error TEXT,
                UNIQUE(task, episode)
            )
            """
        )
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()

    manifest_path = eval_dir / "frozen_evaluation.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path.chmod(0o444)
    return manifest


def verify_frozen_study(study_root: Path) -> dict[str, Any]:
    """Re-verify immutable code/policy/dependency hashes and zero post-freeze development."""
    ledger = RolloutLedger(study_root)
    arena = ledger.verify_binding().get("benchmark") == "robomemarena"
    eval_dir = ledger.evaluation_dir
    manifest_path = eval_dir / "frozen_evaluation.json"
    if not manifest_path.is_file():
        raise FreezeIntegrityError(f"Missing frozen_evaluation.json at {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fw_hash = hash_directory_tree(eval_dir / "frozen_framework")
    policies = ledger.root / "frozen/policies" if arena else eval_dir / "frozen_policies"
    pol_hash = hash_directory_tree(policies, allow_empty=True)

    issues: list[str] = []
    if fw_hash["tree_sha256"] != manifest["framework_sha256"]:
        issues.append(
            f"Frozen framework hash mismatch: expected {manifest['framework_sha256']}, got {fw_hash['tree_sha256']}"
        )
    if pol_hash["tree_sha256"] != manifest["policies_sha256"]:
        issues.append(
            f"Frozen policies hash mismatch: expected {manifest['policies_sha256']}, got {pol_hash['tree_sha256']}"
        )

    combined_check: dict[str, Any] = {
        "framework_sha256": fw_hash["tree_sha256"],
        "policies_sha256": pol_hash["tree_sha256"],
    }
    if "model_route" in manifest:
        combined_check["model_route"] = manifest["model_route"]
    recomputed_combined = hashlib.sha256(
        json.dumps(combined_check, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if recomputed_combined != manifest["code_sha256"]:
        issues.append("Combined code_sha256 mismatch")

    current_dev_attempts = ledger.total_attempts()
    post_freeze_dev = current_dev_attempts - int(manifest["development_attempt_count"])
    if post_freeze_dev != 0:
        issues.append(
            f"Development attempt count changed after freeze: frozen={manifest['development_attempt_count']}, current={current_dev_attempts}"
        )

    for dep_name, dep_info in (manifest.get("external_dependencies") or {}).items():
        p = Path(dep_info["path"])
        if dep_info["kind"] == "file":
            if not p.is_file() or sha256_file(p) != dep_info["sha256"]:
                issues.append(f"External dependency file changed: {dep_name}")
        elif dep_info["kind"] == "dir":
            if not p.is_dir() or hash_directory_tree(p, allow_empty=True)["tree_sha256"] != dep_info["tree_sha256"]:
                issues.append(f"External dependency directory changed: {dep_name}")

    if issues:
        raise FreezeIntegrityError("; ".join(issues))

    return {
        "verified": True,
        "code_sha256": manifest["code_sha256"],
        "framework_sha256": manifest["framework_sha256"],
        "policies_sha256": manifest["policies_sha256"],
        "development_attempt_count": current_dev_attempts,
        "development_starts_after_freeze": 0,
        "tasks": manifest["tasks"],
        "episodes_per_task": manifest["episodes_per_task"],
    }
