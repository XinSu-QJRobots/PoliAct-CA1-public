"""Objective policy source signals and host-owned, hash-bound audit records."""
from __future__ import annotations

import ast
import fcntl
import hashlib
import io
import json
from pathlib import Path
import re
import tokenize
from typing import Any

from ._ipc import utc_now
from ._tree_hash import FreezeIntegrityError, hash_directory_tree

_SPEC_NAMES = ("TRACKER_SPEC", "SPEC_OVERRIDES", "SPEC_BUNDLE", "PLANAR_SPEC")
_DOMAINS = {"preset", "world", "geometry", "dynamics", "observation", "lifecycle",
            "resolution", "calibration", "evidence"}
_SPEC_CALLS = {"start", "start_all", "load_spec", "load_spec_bundle", "TrackerSpec"}
_TRIVIAL = {-1, 0, 0.5, 1, 2, 100, 180, 255, 360}
_APPEARANCE = re.compile(r"(?:^|[^a-z])(?:rgb|hsv|hue|sat(?:uration)?|diff(?:erence)?|mad|pixel[s]?|px|area|skirt|ang_cov|white|black|red|green|blue|yellow)(?:$|[^a-z])")
_TEMPORAL = re.compile(r"WAIT|TICK|FRAME|STEP|DEADLINE|TIMEOUT|MAX_|MIN_", re.I)
_NUMERIC = "numeric_comparisons_and_literals"
_AXIS = "axis_and_coordinate_indexing"
_APPEAR = "appearance_and_pixel_thresholds"
_TIME = "temporal_and_loop_bounds"
_EXIT = "early_exits_and_exception_handlers"
_COND_RETURN = "conditional_early_returns"


def _is_early_abort_return_value(val: ast.AST | None) -> bool:
    if val is None:
        return True
    if isinstance(val, ast.Constant) and val.value in (None, False):
        return True
    if isinstance(val, ast.Dict):
        return True
    if isinstance(val, (ast.List, ast.Set)) and not val.elts:
        return True
    if isinstance(val, ast.Tuple):
        if not val.elts:
            return True
        first = val.elts[0]
        if isinstance(first, ast.Constant) and first.value in (None, False):
            return True
    return False


def _spec_dict(node: ast.AST) -> bool:
    if not isinstance(node, ast.Dict) or not node.keys:
        return False
    if not all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in node.keys):
        return False
    return all(k.value in _DOMAINS for k in node.keys) or all(_spec_dict(v) for v in node.values)


def _number(node: ast.AST | None) -> float | int | None:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return sign * node.value
    return None


def _target_names(node: ast.Assign | ast.AnnAssign) -> list[str]:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    return [item.id if isinstance(item, ast.Name) else item.attr
            for target in targets for item in ast.walk(target)
            if isinstance(item, (ast.Name, ast.Attribute)) and isinstance(item.ctx, ast.Store)]


def _scan_source(rel: str, source: str, lines: list[str]) -> tuple[int, dict]:
    skipped = 0
    entries: dict[tuple[str, int], dict[str, Any]] = {}
    appearance_lines: set[int] = set()
    numeric_lines: dict[int, str] = {}

    def emit(category: str, line: int, function: str, code: str | None = None) -> None:
        entries.setdefault((category, line), {
            "file": rel, "line": line, "function": function, "code": code or lines[line - 1].strip(),
        })

    def visit(node: ast.AST, function: str = "<module>", *, module_scope: bool = True,
              numeric_context: bool = False, boolean_context: bool = False,
              in_loop: bool = False, in_branch: bool = False) -> None:
        nonlocal skipped
        if _spec_dict(node):
            skipped += 1
            return
        constant_value = None
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            names = _target_names(node)
            if any(token in name.upper() for name in names for token in _SPEC_NAMES):
                skipped += 1
                return
            if module_scope and any(name.isupper() for name in names):
                constant_value = node.value
            if _number(node.value) is not None and any(_TEMPORAL.search(name) for name in names):
                emit(_TIME, node.lineno, function)

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            module_scope = numeric_context = boolean_context = in_loop = in_branch = False
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                function = node.name
        if isinstance(node, ast.Compare):
            numeric_context = boolean_context = True
            numeric_lines[node.lineno] = function
        if isinstance(node, ast.BoolOp) or (isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)):
            boolean_context = True
        value = _number(node)
        if value is not None:
            numeric_lines[node.lineno] = function
            if numeric_context and value not in _TRIVIAL:
                emit(_NUMERIC, node.lineno, function)
            return  # A signed literal is one value.
        if isinstance(node, ast.Subscript):
            indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            if boolean_context and any(isinstance(n := _number(idx), int) and n in (0, 1, 2) for idx in indices):
                emit(_AXIS, node.lineno, function)
            for idx in indices:
                bounds = (idx.lower, idx.upper, idx.step) if isinstance(idx, ast.Slice) else (idx,)
                if any(isinstance(n := _number(b), int) and n >= 5 for b in bounds):
                    emit(_TIME, node.lineno, function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "range":
            if len(node.args) == 1 and isinstance(n := _number(node.args[0]), int) and n >= 10:
                emit(_TIME, node.lineno, function)
        if isinstance(node, ast.Return):
            val = node.value
            if ((isinstance(val, ast.Constant) and val.value is None)
                    or (isinstance(val, (ast.List, ast.Tuple)) and not val.elts)):
                emit(_EXIT, node.lineno, function)
            if in_branch and _is_early_abort_return_value(val):
                emit(_COND_RETURN, node.lineno, function)
        if isinstance(node, ast.Break) and in_loop:
            emit(_EXIT, node.lineno, function)
        if isinstance(node, ast.ExceptHandler):
            code = lines[node.lineno - 1].strip()
            first = node.body[0].lineno
            if first != node.lineno:
                code += " " + lines[first - 1].strip()
            emit(_EXIT, node.lineno, function, code)

        # Only inspect tokens belonging to active AST nodes, never comments or skipped kwargs.
        token = None
        if isinstance(node, ast.Name):
            token = node.id
        elif isinstance(node, ast.Attribute):
            token = node.attr
        elif isinstance(node, ast.keyword):
            token = node.arg
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            token = node.value
        if token and _APPEARANCE.search(re.sub(r"([a-z])([A-Z])", r"\1_\2", token).lower()):
            appearance_lines.add(node.lineno)

        spec_call = isinstance(node, ast.Call) and (
            getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        ) in _SPEC_CALLS
        for child in ast.iter_child_nodes(node):
            if spec_call and isinstance(child, ast.keyword) and child.arg in ("spec", "specs"):
                skipped += 1
                continue
            is_condition = child is getattr(node, "test", None) or (
                isinstance(node, ast.comprehension) and child in node.ifs
            )
            child_branch = in_branch or (
                isinstance(node, (ast.If, ast.ExceptHandler)) and not is_condition
            ) or (hasattr(ast, "Match") and isinstance(node, ast.Match) and child is not node.subject)
            visit(child, function, module_scope=module_scope, numeric_context=numeric_context or child is constant_value,
                  boolean_context=boolean_context or is_condition,
                  in_loop=in_loop or isinstance(node, (ast.For, ast.AsyncFor, ast.While)),
                  in_branch=child_branch)

    visit(ast.parse(source, filename=rel))
    for line in appearance_lines.intersection(numeric_lines):
        emit(_APPEAR, line, numeric_lines[line])
    return skipped, entries


def extract_policy_signals(policy_dir: Path) -> dict[str, Any]:
    """Collect source locations for review, using the same file manifest as freeze."""
    root = Path(policy_dir).resolve()
    tree = hash_directory_tree(root)
    signals = {key: [] for key in (_NUMERIC, _AXIS, _APPEAR, _TIME, _EXIT, _COND_RETURN)}
    total_loc = skipped = 0
    for rel, digest in sorted(tree["files"].items()):
        if not rel.endswith(".py"):
            continue
        raw = (root / rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise FreezeIntegrityError(f"Policy changed during scan: {rel}")
        encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        source = raw.decode(encoding)
        lines = source.splitlines()
        total_loc += len(lines)
        file_skipped, entries = _scan_source(rel, source, lines)
        skipped += file_skipped
        for (category, _), entry in sorted(entries.items()):
            signals[category].append(entry)
    return {"policy_dir": str(root), "policy_sha256": tree["tree_sha256"], "file_count": tree["file_count"],
            "total_loc": total_loc, "skipped_tracker_spec_blocks": skipped, "signals": signals}


def _record_path(audit_root: Path, task: str) -> Path:
    if not task.strip() or Path(task).name != task or task in (".", ".."):
        raise ValueError("task must be a non-empty path component")
    return Path(audit_root).resolve() / "code_audits" / f"{task}.jsonl"


def record_code_audit(audit_root: Path, *, task: str, stage: str, verdict: str,
                      policy_dir: Path | None = None, policy_sha256: str | None = None,
                      summary: str = "", blockers: list[dict[str, Any]] | None = None,
                      advisories: list[dict[str, Any]] | None = None, auditor_id: str = "") -> dict[str, Any]:
    path = _record_path(audit_root, task)
    if verdict not in ("PASS", "REJECT") or not stage.strip():
        raise ValueError("A PASS or REJECT verdict and non-empty stage are required")
    if policy_dir is not None:
        if path.is_relative_to(Path(policy_dir).resolve()):
            raise ValueError("Audit records must be outside the policy directory")
        actual = hash_directory_tree(policy_dir)["tree_sha256"]
        if policy_sha256 is not None and policy_sha256 != actual:
            raise ValueError("policy_sha256 does not match current policy_dir")
        policy_sha256 = actual
    if not policy_sha256 or not policy_sha256.strip():
        raise ValueError("policy_dir or policy_sha256 is required")
    record = {"task": task, "stage": stage, "verdict": verdict, "policy_sha256": policy_sha256,
              "summary": summary, "blockers": blockers or [], "advisories": advisories or [],
              "auditor_id": auditor_id, "timestamp": utc_now()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(record) + "\n")
    return record


def latest_passing_audit(audit_root: Path, task: str, policy_sha256: str) -> dict[str, Any] | None:
    path = _record_path(audit_root, task)
    if not path.is_file():
        return None
    latest = None
    with path.open(encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        for line in f:
            record = json.loads(line)
            if record["verdict"] == "PASS" and record["policy_sha256"] == policy_sha256:
                latest = record
    return latest


def verify_code_audit_gate(audit_root: Path, task: str, policy_dir: Path, *,
                           required_stage: str | None = None) -> dict[str, Any]:
    sha = hash_directory_tree(policy_dir)["tree_sha256"]
    if required_stage is None:
        record = latest_passing_audit(audit_root, task, sha)
    else:
        # A newer rejection, different stage or changed source invalidates an earlier PASS.
        alias = {"STAGE1": "stage1_pre_plus", "STAGE2": "stage2_pre_freeze"}[required_stage]
        path = _record_path(audit_root, task)
        record = None
        if path.is_file():
            with path.open(encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_SH)
                for line in f:
                    record = json.loads(line)
        if record is not None and (
            record.get("verdict") != "PASS" or record.get("stage") not in (alias, required_stage)
            or record.get("task") != task or record.get("policy_sha256") != sha or not record.get("auditor_id")
        ):
            record = None
    return {"passed": record is not None, "task": task, "policy_sha256": sha, "record": record}
