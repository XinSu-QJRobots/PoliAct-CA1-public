"""Execute role-bound actions, keeping the two model histories separate."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import shlex
import subprocess

from poliact_harness._ipc import atomic_write_bytes
from poliact_harness._tree_hash import hash_directory_tree
from poliact_harness.code_audit import extract_policy_signals, record_code_audit

from .bootstrap import MID, ROOT, STAGE1, STAGE2, read, save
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
    arena = read(run / "manifest.json").get("benchmark") == "robomemarena"
    data = bridge(run, task, "sim-status" if arena else "plus-status")
    budget = data["budget"]
    episodes = data["training_episodes"]
    if arena and (data.get("benchmark") != "robomemarena" or not 0 <= budget <= 50
                  or data.get("instance_ids") != [e["episode"] for e in episodes]
                  or any(int(e["seed"]) < 100 for e in episodes)):
        raise RuntimeError(f"{task}: invalid RoboMemArena training ledger")
    if (data["task"] != task or data["setting"] != "demo&interaction" or (not arena and budget != 10)
            or data["frozen"] is not False or data["used"] != len(data["attempts"])
            or data["remaining"] != budget - data["used"] or not 0 <= data["used"] <= budget or not episodes
            or any(not a.get("ended_at") for a in data["attempts"])):
        raise RuntimeError(f"{task}: invalid, frozen or open training ledger")
    return data


def update_sim_stats(state: dict, data: dict) -> None:
    outcomes = [a.get("outcome") or {} for a in data["attempts"]]
    scores = [item.get("csr", item.get("score")) for item in outcomes]
    state.update(used=data["used"], sim_calls=data["used"],
                 sim_successes=sum(bool(item.get("success")) for item in outcomes),
                 best_score=max((score for score in scores if score is not None), default=None),
                 last_score=scores[-1] if scores else None)


def preflight(run: Path, task: str) -> dict:
    report = bridge(run, task, "preflight")
    checks = report.get("checks", {})
    save(run / "preflight" / f"{task}.json", report)
    arena = read(run / "manifest.json").get("benchmark") == "robomemarena"
    h5 = checks.get("demos_checked") == 1 and set(checks.get("demos_hashes", {})) == {f"record_dataset_{task}.h5"}
    if (report.get("passed") is not True or not checks.get("network_isolated")
            or not checks.get("public_docs_verified") or not checks.get("public_docs_count")
            or not checks.get("demos_clean") or (not arena and not h5)):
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
    offset = a.get("offset")
    if type(offset) is not int or offset < 0:
        raise Denied("Frame offset must be a non-negative integer")

    def attach(png: bytes, count: int) -> str:
        atomic_write_bytes(scope.run / "state" / f"{scope.task}.png", png)
        state["image"] = True
        return f"Frame {offset} of {count} attached."

    rel = args[args.index("--rel-path") + 1]
    cache = scope.ws / ".sandbox_cache/rollouts"
    movie = within(cache, rel)
    if not movie.is_file():
        resp = bridge(scope.run, scope.task, *args) or {}
        if resp.get("ok") is False:
            if resp.get("error") == "no_frame":
                raise Denied("No frame at that position")
            if resp.get("error") == "not_found":
                raise Denied("Video file not found")
            raise Denied("Cannot fetch video frame")
        if "png_b64" in resp:
            return attach(base64.b64decode(resp["png_b64"], validate=True), int(resp["frame_count"]))
        movie = within(cache, rel)
        if not movie.is_file():
            raise Denied("Cannot fetch video frame")

    import cv2
    video = cv2.VideoCapture(str(movie))
    try:
        if not video.isOpened():
            raise Denied("No frame at that position")
        frame_count = max(0, int(video.get(cv2.CAP_PROP_FRAME_COUNT)))
        ok = offset < frame_count and video.set(cv2.CAP_PROP_POS_FRAMES, offset)
        img = None
        if ok:
            ok, img = video.read()
        if not ok or img is None:
            raise Denied("No frame at that position")
        ok, encoded = cv2.imencode(".png", img)
        if not ok:
            raise Denied("Cannot encode video frame")
        return attach(encoded.tobytes(), frame_count)
    finally:
        video.release()


def request_review(scope: Access, state: dict, stage: str) -> str:
    stage = {"STAGE1": STAGE1, "MID": MID, "STAGE2": STAGE2}.get(stage, stage)
    if scope.arena:
        if stage == MID:
            raise Denied("MID review is disabled on RoboMemArena. Use STAGE1 before the first run-sim "
                         "and STAGE2 before final delivery.")
        if stage == STAGE1 and state["used"] > 0:
            raise Denied("STAGE1 review is only allowed before the first run-sim; "
                         "use STAGE2 for final pre-freeze review.")
    if stage not in (STAGE1, MID, STAGE2) or (not scope.arena and (stage == STAGE1) != (state["used"] == 0)):
        raise Denied("Review stage does not match training usage")
    if not scope.arena and not state["original"]:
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
    if op in ("plus-status", "sim-status"):
        data = status(run, task)
        if data["used"] != state["used"]:
            raise RuntimeError("Ledger drift")
        return json.dumps(data)
    if op in ("run-plus-train", "run-sim"):
        data = status(run, task)
        if data["used"] != state["used"]:
            raise RuntimeError("Ledger drift")
        if data["used"] == 0:
            require_pass(run, state, STAGE1)
        if (not set(a["episodes"]) <= {e["episode"] for e in data["training_episodes"]}
                or len(a["episodes"]) > data["remaining"]):
            raise Denied("Episode not in current training set or insufficient budget")
    result = bridge(run, task, *args)
    if op in ("run-plus-train", "run-sim"):
        after = status(run, task)
        delta = after["used"] - state["used"]
        if delta < 0 or delta > len(a["episodes"]):
            raise RuntimeError("Unexpected change in training ledger")
        if scope.arena:
            update_sim_stats(state, after)
        else:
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
