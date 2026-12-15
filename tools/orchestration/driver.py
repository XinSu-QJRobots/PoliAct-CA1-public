"""Execute role-bound actions, keeping the two model histories separate."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import subprocess

from poliact_harness._ipc import atomic_write_bytes
from poliact_harness._tree_hash import hash_directory_tree
from poliact_harness.code_audit import extract_policy_signals, record_code_audit

from .bootstrap import MID, ROOT, STAGE1, STAGE2, save
from .hook_adapter import Access, Denied, within


def bridge(run: Path, task: str, *args: str) -> dict:
    result = subprocess.run([str(run / "bin" / task), *args], cwd=ROOT, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=2100)
    if result.returncode:
        # Never send host stderr, paths or credentials to the model.
        raise RuntimeError(f"{task} {args[0]} failed ({result.returncode}): "
                           + (result.stderr or result.stdout)[-1200:])
    return json.loads(result.stdout)


def status(run: Path, task: str) -> dict:
    data = bridge(run, task, "plus-status")
    if (data["task"] != task or data["setting"] != "demo&interaction" or data["budget"] != 10 or data["frozen"] is not False
            or data["used"] != len(data["attempts"]) or data["remaining"] != 10 - data["used"]
            or not 0 <= data["used"] <= 10 or not data["training_episodes"]
            or any(not a.get("ended_at") for a in data["attempts"])):
        raise RuntimeError(f"{task}: invalid, frozen or open training ledger")
    return data


def preflight(run: Path, task: str) -> dict:
    report = bridge(run, task, "preflight")
    checks = report.get("checks", {})
    save(run / "preflight" / f"{task}.json", report)
    if (report.get("passed") is not True or not checks.get("network_isolated")
            or not checks.get("public_docs_verified") or not checks.get("public_docs_count")
            or not checks.get("demos_clean") or checks.get("demos_checked") != 1
            or set(checks.get("demos_hashes", {})) != {f"record_dataset_{task}.h5"}):
        raise RuntimeError(f"{task}: incomplete isolation, docs or H5 attestation")
    return status(run, task)


def revision(policy: Path) -> str:
    if not within(policy, "policy.py").is_file():
        raise Denied("Missing policy.py")
    return hash_directory_tree(policy)["tree_sha256"]


def latest(run: Path, task: str) -> dict:
    path = run / "audit_local/code_audits" / f"{task}.jsonl"
    return json.loads(path.read_text().splitlines()[-1]) if path.exists() else {}


def require_pass(run: Path, state: dict, stage: str) -> str:
    task = state["task"]
    digest = revision(run / "workspaces" / task / "policies" / task)
    record = latest(run, task)
    if (record.get("verdict") != "PASS" or record.get("stage") != stage
            or record.get("policy_sha256") != digest or record.get("task") != task
            or not record.get("auditor_id") or record["auditor_id"] != state["sessions"].get("auditor")):
        raise Denied("Current policy needs a new matching " + stage + " PASS")
    return digest


def page(data: str, offset: int) -> str:
    return json.dumps({"offset": offset, "length": len(data), "content": data[offset:offset+40000]},
                      ensure_ascii=False)


def frame(scope: Access, state: dict, args: list[str], a: dict) -> str:
    import cv2
    movie = within(scope.ws / ".sandbox_cache/rollouts", a["path"])
    if not movie.is_file():
        bridge(scope.run, scope.task, *args)
    video = cv2.VideoCapture(str(movie))
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, a["offset"])
        ok, img = video.read()
        if not ok:
            raise Denied("No frame at that position")
        ok, encoded = cv2.imencode(".png", img)
        if not ok:
            raise Denied("Cannot encode video frame")
        atomic_write_bytes(scope.run / "state" / f"{scope.task}.png", encoded.tobytes())
        state["image"] = True
        return f"Frame {a['offset']} of {int(video.get(cv2.CAP_PROP_FRAME_COUNT))} attached."
    finally:
        video.release()


def request_review(scope: Access, state: dict, stage: str) -> str:
    if stage not in (STAGE1, MID, STAGE2) or (stage == STAGE1) != (state["used"] == 0):
        raise Denied("Review stage does not match Plus usage")
    if not state["original"]:
        raise Denied("Complete Original warmup before review")
    if stage == STAGE2 and list(scope.ws.glob("_*.py")):
        raise Denied("Remove temporary scripts before final review")
    state.update(phase="review", review=stage, target=revision(scope.policy), scanned=False, seen=[], offsets={})
    # No trainer prose, diagnostics, results or role history cross this boundary.
    return f"New blind review for {scope.task}. Begin with scan."


def review(scope: Access, state: dict, a: dict) -> str:
    sha = revision(scope.policy)
    if sha != state["target"]:
        raise RuntimeError("Policy changed during blind review")
    if a["op"] == "scan":
        report = extract_policy_signals(scope.policy)
        report.pop("policy_dir")
        if report["policy_sha256"] != sha:
            raise RuntimeError("Policy changed while scanning")
        report["sources"] = sorted(str(p.relative_to(scope.ws)) for p in scope.policy.rglob("*.py"))
        save(scope.run / "state" / f"{scope.task}.signals.json", report)
        state.update(scanned=True, sources=report["sources"])
        return json.dumps({k: v for k, v in report.items() if k != "signals"}) + "\n" + page(json.dumps(report), 0)
    if not state["scanned"] or a["match"] != sha or not a["text"].strip() or a["path"] not in ("PASS", "REJECT"):
        raise Denied("Scan first. Provide the exact SHA, a verdict and findings")
    if set(state["sources"]) - set(state["seen"]):
        raise Denied("Read all policy sources before recording a verdict")
    verdict, stage = a["path"], state["review"]
    record_code_audit(scope.audit.root, task=scope.task, stage=stage, verdict=verdict,
                      policy_dir=scope.policy, policy_sha256=sha, summary=a["text"], auditor_id=scope.sid)
    return apply_verdict(state, stage, verdict, sha, a["text"])


def apply_verdict(state: dict, stage: str, verdict: str, sha: str, text: str) -> str:
    state["phase"] = "develop"
    if verdict == "REJECT":
        state["rejects"][stage] = state["rejects"].get(stage, 0) + 1
        if state["rejects"][stage] >= 10:
            state["phase"] = "blocked"
    else:
        state["rejects"][stage] = 0
        if stage == STAGE2:
            state["phase"] = "delivery"
    state["verdict"] = f"{stage} {verdict}"
    return f"{stage} {verdict} {sha}\n{text}"


def act(scope: Access, state: dict, a: dict, bound: dict) -> str:
    op, rel, text = a["op"], a["path"], a["text"]
    task, run = scope.task, scope.run
    if op == "read":
        if scope.blind and not state["scanned"]:
            raise Denied("Scan before reading code")
        if scope.blind and rel == "signals.json":
            path = run / "state" / f"{task}.signals.json"
        else:
            path = scope.source(rel)
        if not path.is_file():
            raise Denied("File not found")
        content = path.read_text()
        if scope.blind and rel in state["sources"]:
            offsets = state.setdefault("offsets", {})
            if a["offset"] <= offsets.get(rel, 0):
                offsets[rel] = max(offsets.get(rel, 0), a["offset"] + 40000)
                if offsets[rel] >= len(content) and rel not in state["seen"]:
                    state["seen"].append(rel)
        return page(content, a["offset"])
    if op in ("write", "edit", "remove"):
        path = scope.source(rel, write=True)
        if op == "remove":
            if "CommandLine" in bound:
                result = bridge(run, task, *shlex.split(bound["CommandLine"])[1:])
                if result["exit_code"] != 0 or result["timed_out"]:
                    raise RuntimeError("Remote temporary script cleanup failed")
            path.unlink(missing_ok=True)
            return "Removed temporary script"
        if op == "edit":
            original = path.read_text() if path.is_file() else ""
            if not a["match"] or original.count(a["match"]) != 1:
                raise Denied("Expected one unique match")
            text = original.replace(a["match"], text, 1)
        if len(text.encode()) > 2 * 1024 * 1024:
            raise Denied("File exceeds audit snapshot limit")
        atomic_write_bytes(path, text.encode())
        return f"Wrote {rel}"
    if op == "review":
        return request_review(scope, state, rel)
    if op in ("scan", "record"):
        return review(scope, state, a)
    if op == "deliver":
        if state["phase"] != "delivery" or not text.strip():
            raise Denied("Obtain the final review and provide the delivery report")
        digest = require_pass(run, state, STAGE2)
        state.update(phase="done", final_sha256=digest)
        atomic_write_bytes(run / "delivery" / f"{task}.md", text.encode())
        return f"Delivered {digest}"

    args = shlex.split(bound["CommandLine"])[1:]
    if op == "frame":
        return frame(scope, state, args, a)
    if op == "plus-status":
        data = status(run, task)
        if data["used"] != state["used"]:
            raise RuntimeError("Ledger drift")
        return json.dumps(data)
    if op == "run-plus-train":
        data = status(run, task)
        if data["used"] != state["used"]:
            raise RuntimeError("Ledger drift")
        if data["used"] == 0:
            require_pass(run, state, STAGE1)
        if (not set(a["episodes"]) <= {e["episode"] for e in data["training_episodes"]}
                or len(a["episodes"]) > data["remaining"]):
            raise Denied("Episode not in current training set or insufficient budget")
    result = bridge(run, task, *args)
    if op == "run-plus-train":
        after = status(run, task)
        delta = after["used"] - state["used"]
        if delta < 0 or delta > len(a["episodes"]):
            raise RuntimeError("Unexpected change in Plus ledger")
        state["used"] = after["used"]
        state["plus_success"] = sum(bool((x["outcome"] or {}).get("success")) for x in after["attempts"])
    if op == "run-original" and not result.get("timed_out") and result["exit_code"] == 0:
        state["original"] += len(a["episodes"])
        try:
            summary = json.loads(result.get("stdout", ""))
            if summary["total"] != len(a["episodes"]):
                raise ValueError("Unexpected Original count")
            state["original_successes"] = state.get("original_successes", 0) + int(summary["successes"])
        except (KeyError, TypeError, ValueError):
            state["original_unknown"] = True
    return json.dumps(result, ensure_ascii=False)
