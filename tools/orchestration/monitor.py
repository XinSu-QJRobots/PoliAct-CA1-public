"""Offline monitoring, token accounting and delivery verification."""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from pathlib import Path
import shutil

from poliact_harness._ipc import atomic_write_bytes, utc_now
from poliact_harness.materials import sha256_file

from .bootstrap import STAGE2, read, save, verify
from .driver import require_pass, revision
from .scheduler import exclusive
from .session import USAGE


def status(run: Path) -> list[dict]:
    rows = []
    manifest = read(run / "manifest.json")
    arena = manifest.get("benchmark") == "robomemarena"
    for task in manifest["tasks"]:
        s = read(run / "state" / f"{task}.json")
        end = s["updated"] if s["phase"] in ("done", "blocked") else utc_now()
        elapsed = (datetime.fromisoformat(end) - datetime.fromisoformat(s.get("started", end))).total_seconds()
        if arena:
            metrics = {key: s[key] for key in ("sim_calls", "sim_successes", "best_score", "last_score")}
        else:
            metrics = {"original_episodes": s["original"], "plus_starts": s["used"],
                       "original_successes": None if s.get("original_unknown") else s.get("original_successes", 0),
                       "plus_successes": s.get("plus_success", 0)}
        rows.append({"task": task, "phase": s["phase"], "active": s.get("active"), "turns": s["turns"], **metrics,
                     "python_files": len(list((run / "workspaces" / task / "policies").rglob("*.py"))),
                     "started": s.get("started"), "updated": s.get("updated"), "verdict": s.get("verdict"),
                     "elapsed_s": round(elapsed), "error": s.get("error")})
    if arena:
        lines = ["| Task | Phase | Sim calls | Successes | Best CSR | Last CSR |", "|---|---|---:|---:|---:|---:|"]
        for row in rows:
            values = (row[key] for key in ("task", "phase", "sim_calls", "sim_successes", "best_score", "last_score"))
            lines.append("| " + " | ".join(str(value) if value is not None else "-" for value in values) + " |")
        atomic_write_bytes(run / "progress.md", ("\n".join(lines) + "\n").encode())
    return rows


def usage(run: Path) -> dict:
    totals, previous, unknown = Counter(), {}, []
    for log in sorted((run / "turns").glob("*/*")):
        if not (log / "turn.json").is_file():
            unknown.append(str(log.relative_to(run)))
            continue
        rec = read(log / "turn.json")
        sid, value = rec["session"], rec["usage"]
        if not value or not {"input_tokens", "output_tokens"} <= value.keys():
            unknown.append(str(log.relative_to(run)))
            continue
        # The CLI emits cumulative thread usage again on resume.
        for k in USAGE:
            if k not in value:
                continue
            old = previous.setdefault(sid, {}).get(k, 0)
            if value[k] < old:
                raise ValueError(f"Decreasing cumulative usage in {log}")
            totals[k] += value[k] - old
            previous[sid][k] = value[k]
    return {"totals": dict(totals), "sessions": previous, "unknown_turns": unknown}


def export(run: Path) -> Path:
    with exclusive(run):
        manifest = verify(run)
        roster, approved = {}, {}
        for task in manifest["tasks"]:
            state = read(run / "state" / f"{task}.json")
            if (state["phase"] != "done" or state.get("pending") or state.get("error")
                    or set(state["sessions"]) != {"trainer", "auditor"}):
                raise ValueError(f"{task} has not completed delivery")
            for role, sid in state["sessions"].items():
                if (run / "bindings" / sid).read_text() != f"{task}/{role}":
                    raise ValueError("Incorrect role binding")
            approved[task] = require_pass(run, state, STAGE2)
            if approved[task] != state["final_sha256"]:
                raise ValueError(f"{task} changed after delivery")
            roster[task] = state["sessions"]
        # The coordinator can identify a complete handoff by READY.json alone.
        out = run / "handoffs" / utc_now().replace(":", "-")
        out.mkdir(parents=True)
        for task, digest in approved.items():
            target = out / "final_policies" / task
            shutil.copytree(run / "workspaces" / task / "policies" / task, target, symlinks=True)
            if revision(target) != digest:
                raise ValueError(f"{task} changed during staging")
        shutil.copytree(run / "audit_local" / "code_audits", out / "code_audits")
        shutil.copyfile(run / "audit_local/history/events.jsonl", out / "agent_hook_events.jsonl")
        save(out / "roster.json", {"study": run.name, "model": manifest["model"], "tasks": roster})
        save(out / "token_usage_summary.json", usage(run))
        save(out / "progress.json", status(run))
        save(out / "READY.json", {"study": run.name, "fingerprint": manifest["fingerprint"],
                                 "policies": approved, "files": {
                                     str(p.relative_to(out)): sha256_file(p) for p in out.rglob("*")
                                     if p.is_file()}})
        return out
