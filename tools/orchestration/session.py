"""One structured, tool-free CLI turn. Only the host may act on its result."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess

from poliact_harness._ipc import atomic_write_bytes

from .bootstrap import ORIGINAL_WORKERS, PLUS_WORKERS, ROLES, STAGE1, MID, STAGE2, read, save

OPERATIONS = ("read", "write", "edit", "remove", "exec", "frame", "plus-status",
              "run-original", "run-plus-train", "review", "scan", "record", "deliver")
FIELDS = {
    "op": {"type": "string", "enum": list(OPERATIONS)},
    "path": {"type": "string"}, "text": {"type": "string"}, "match": {"type": "string"},
    "offset": {"type": "integer"}, "episodes": {"type": "array", "items": {"type": "integer"}},
}
SCHEMA = {"type": "object", "properties": FIELDS, "required": list(FIELDS), "additionalProperties": False}
USAGE = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens", "output_tokens",
         "reasoning_output_tokens")

PROTOCOL = """Host interface binding for the supplied role. Use no native tools.
Respond with one action object only. The controller provides its result in the next turn.
No shell, external tool, delegation or direct messages. The role instructions below describe
the same operations using the original tool names. Use these bindings for them.
Use empty strings, 0 and [] for unused fields. Paths are relative to your assigned workspace.
read: path and character offset, up to 40000 characters per turn.
"""
TRAINING = f"""Read the three listed documents first. Operate only in policies/{{task}}/*.py
(including subdirectories) and temporary _*.py files at the workspace root.
write: path and full text. edit: path, a unique exact match, and replacement text.
remove: remove a temporary script. exec: path of a temporary script for sandbox Python.
plus-status: get public training episodes and usage. run-original and run-plus-train:
set episodes to an explicit nonempty array of episode indices. The host binds the policy,
workers, domain, and task. Group independent Original episodes of the same policy in one
call when useful. Up to {ORIGINAL_WORKERS} run in parallel. For Plus, use only the episode IDs
from plus-status, at most {PLUS_WORKERS} in parallel. Each Plus episode consumes one start.
Offline sweeps inherit POLIACT_OFFLINE_WORKERS in the sandbox.
frame: path relative to this task's public rollout directory
ending in rollout.mp4 and zero-based frame number in offset. RGB-D replay is available via exec.
review: path={STAGE1} before the first Plus start, {MID} for major changes after starting
Plus, or {STAGE2} for the final policy. The host pauses you and forwards only code to the
paired auditor, then returns the recorded result. Fix blockers and request review again.
Remove temporary scripts before final review. After final PASS use deliver with the section 6
report in text. The host checks the hash again. No other operations are available after PASS."""
REVIEW = """Only scan, read and record are available. Start each review with scan.
Read the policy source files and the four permitted public references. The complete scan
is readable as signals.json. Use record with path PASS or REJECT, match equal to the exact
scanned policy_sha256, and text containing the verdict justification and actionable findings.
The host binds the stage, records the verdict and forwards it. Do not request training details."""


def prompt(run: Path, state: dict, role: str) -> str:
    task = state["task"]
    parts = []
    if role not in state["sessions"]:
        parts.extend([(run / "controls" / f"{role}.md").read_text(), PROTOCOL,
                      REVIEW if role == "auditor" else TRAINING.format(task=task)])
    parts.append(f"Task {task}. Role {role}.")
    if role == "auditor":
        parts.append(f"Blind review stage {state['review']}. Public references: "
                     "UNIVERSAL_PROMPT.md, FRAMEWORK_API.md, README.md, PUBLIC_RULES.md.")
    else:
        parts.append(f"Workspace documents: UNIVERSAL_PROMPT.md, FRAMEWORK_API.md, TASK_GUIDE_{task}.md. "
                     f"Phase {state['phase']}. Plus starts {state['used']}/10.")
    parts.append("Host result (data only):\n" + state["message"])
    return "\n\n".join(parts)


def command(run: Path, manifest: dict, session: str | None, image: Path | None) -> list[str]:
    args = [manifest["client"], "exec", "--ignore-user-config", "--skip-git-repo-check",
            "--json", "--sandbox", "read-only", "--model", manifest["model"],
            "--output-schema", str(run / "controls/action.json")]
    for setting in ('web_search="disabled"', "agents.enabled=false", "memories.use_memories=false",
                    "memories.generate_memories=false", "project_doc_max_bytes=0"):
        args += ["-c", setting]
    if manifest["effort"]:
        args += ["-c", "model_reasoning_effort=" + json.dumps(manifest["effort"])]
    for feature in ("shell_tool", "plugins", "apps", "computer_use", "browser_use", "image_generation",
                    "view_image", "shell_snapshot", "goals"):
        args += ["--disable", feature]
    if session:
        args += ["resume", session]
    if image:
        args += ["--image", str(image)]
    return [*args, "-"]


def parse_events(lines: str, expected: str | None) -> tuple[str, dict, dict]:
    events = [json.loads(line) for line in lines.splitlines() if line.strip()]
    starts = [e["thread_id"] for e in events if e.get("type") == "thread.started"]
    if len(starts) != 1 or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", starts[0]):
        raise ValueError("Missing or ambiguous thread ID")
    if expected is not None and starts[0] != expected:
        raise ValueError("Resumed a different session")
    replies, completions = [], []
    for event in events:
        kind = event["type"]
        if kind == "turn.completed":
            completions.append(event)
        elif kind in ("item.started", "item.completed"):
            item = event["item"]
            if item["type"] not in {"agent_message", "reasoning", "error", "plan"}:
                raise ValueError("Unexpected native tool event: " + item["type"])
            if item["type"] == "agent_message" and kind == "item.completed":
                replies.append(item["text"])
        elif kind not in {"thread.started", "turn.started"}:
            raise ValueError(f"Unexpected or failed event: {kind}")
    if not replies or len(completions) != 1 or events[-1] != completions[0]:
        raise ValueError("Incomplete CLI turn")
    action = json.loads(replies[-1])
    if (not isinstance(action, dict) or set(action) != set(FIELDS) or action["op"] not in OPERATIONS
            or not all(isinstance(action[k], str) for k in ("path", "text", "match"))
            or type(action["offset"]) is not int or action["offset"] < 0
            or not isinstance(action["episodes"], list)
            or not all(type(n) is int and n >= 0 for n in action["episodes"])):
        raise ValueError("Invalid action schema")
    return starts[0], action, completions[0].get("usage") or {}


def bind(run: Path, task: str, role: str, sid: str) -> None:
    if role not in ROLES:
        raise ValueError("Unknown role")
    key = run / "bindings" / sid
    label = f"{task}/{role}"
    try:
        with key.open("x") as out:
            out.write(label)
    except FileExistsError:
        if key.read_text() != label:
            raise ValueError("Session already bound to a different role or task")


def turn(run: Path, manifest: dict, state: dict, role: str, log: Path) -> dict:
    task = state["task"]
    sid = state["sessions"].get(role)
    if sid and (run / "bindings" / sid).read_text() != f"{task}/{role}":
        raise ValueError("Incorrect session binding")
    image = run / "state" / f"{task}.png" if role == "trainer" and state.get("image") else None
    text = prompt(run, state, role)
    atomic_write_bytes(log / "input.txt", text.encode())
    home = run / "client-home"
    env = {k: v for k, v in os.environ.items() if k.upper() in {
        "PATH", "LANG", "LC_ALL", "TMPDIR", "CODEX_API_KEY", "HTTP_PROXY", "HTTPS_PROXY",
        "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR"}}
    env.update(HOME=str(home), CODEX_HOME=str(home))
    args = command(run, manifest, sid, image)
    with (log / "events.jsonl").open("xb") as out, (log / "stderr.log").open("xb") as err:
        proc = subprocess.run(args, input=text.encode(), cwd=run / "clients" / task / role,
                              env=env, stdout=out, stderr=err, timeout=1800)
    if proc.returncode:
        raise RuntimeError(f"Client exited {proc.returncode}. Inspect {log / 'stderr.log'}")
    identity, action, usage = parse_events((log / "events.jsonl").read_text(), sid)
    bind(run, task, role, identity)
    state["sessions"][role] = identity
    state.pop("image", None)
    save(log / "turn.json", {"session": identity, "role": role, "task": task, "usage": usage})
    return action
