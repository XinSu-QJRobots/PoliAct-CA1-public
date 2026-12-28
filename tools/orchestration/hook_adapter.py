"""Authorize the host action *before* dispatch. No shared-session exemptions."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import re
import shlex

from poliact_harness.agent_hook import HookPolicy, handle_hook_event
from poliact_harness.audit_daemon import AuditStore

from .bootstrap import COMMON, ORIGINAL_WORKERS, PLUS_WORKERS, PUBLIC, ROLES, read

TEMP = re.compile(r"_[A-Za-z0-9_]+\.py")
SOURCE = re.compile(r"(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py")
MEDIA = re.compile(r"(?:[A-Za-z0-9_.-]+/)*rollout\.mp4")


class Denied(ValueError):
    """Rejected action, safe to report to the same role."""


def within(base: Path, rel: str) -> Path:
    path = base / rel
    if (not rel or Path(rel).is_absolute() or ".." in Path(rel).parts
            or path.resolve() != path or not path.is_relative_to(base)
            or (path.exists() and not path.is_dir() and path.stat().st_nlink != 1)):
        raise Denied("Path outside assigned scope or linked file")
    return path


class Access:
    def __init__(self, run: Path, state: dict, role: str):
        self.run, self.task, self.role = run, state["task"], role
        self.ws = run / "workspaces" / self.task
        self.policy = self.ws / "policies" / self.task
        self.wrapper = run / "bin" / self.task
        self.sid = state["sessions"][role]
        self.audit = AuditStore(run / "audit_local")
        self.blind = role == "auditor"
        self.arena = state.get("benchmark") == "robomemarena"
        self.stage = state["phase"]
        if (role not in ROLES or self.blind != (self.stage == "review")
                or (run / "bindings" / self.sid).read_text() != f"{self.task}/{role}"):
            raise PermissionError("Session is not assigned to the active task and role")
        self.rules = HookPolicy(
            enabled=True, workspace_root=self.policy if self.blind else self.ws,
            audit_root=self.audit.root, allowed_mcp_servers=(), read_only=self.blind,
            allowed_read_roots=(self.policy, run / "auditor_docs") if self.blind else (self.ws,),
            allowed_write_roots=() if self.blind else (self.ws,),
            allowed_command_prefixes=() if self.blind else (str(self.wrapper),),
            allowed_message_recipients=("coordinator",),
        )

    def source(self, rel: str, *, write: bool = False) -> Path:
        prefix = f"policies/{self.task}/"
        if rel.startswith(prefix) and SOURCE.fullmatch(rel[len(prefix):]):
            return within(self.policy, rel[len(prefix):])
        if self.blind:
            if not write and rel in {**COMMON, **PUBLIC}:
                return within(self.run / "auditor_docs", rel)
        elif TEMP.fullmatch(rel) or (not write and rel in (*COMMON, f"TASK_GUIDE_{self.task}.md")):
            return within(self.ws, rel)
        raise Denied("File is not part of this role's assigned inputs")

    def tool(self, a: dict) -> tuple[str, dict]:
        op, rel = a["op"], a["path"]
        if ((self.arena and op in ("plus-status", "run-original", "run-plus-train"))
                or (not self.arena and op in ("sim-status", "run-sim"))):
            raise Denied("Operation unavailable for this benchmark")
        if self.stage == "delivery" and op != "deliver":
            raise Denied("Only delivery is allowed after final PASS")
        if self.blind and op not in ("read", "scan", "record"):
            raise Denied("Blind review is read-only")
        if not self.blind and op in ("record", "scan"):
            raise Denied("Only the assigned reviewer may attest")
        if op in ("review", "record", "deliver"):
            return "send_message", {"Recipient": "coordinator", "Operation": op}
        if op == "scan" or (op == "read" and self.blind and rel == "signals.json"):
            return "read_file", {"Path": str(self.policy), "Operation": op}
        if op in ("read", "write", "edit", "remove"):
            if op == "remove" and not TEMP.fullmatch(rel):
                raise Denied("Only temporary scripts can be removed")
            path = self.source(rel, write=op != "read")
            if op == "remove" and read(self.run / "controls" / f"{self.task}.json")["mode"] == "ssh":
                # The SSH workspace overlay only adds/replaces files. Remove precisely
                # this allowlisted script inside /work, never through a host shell.
                argv = [str(self.wrapper), "exec", "--", "/opt/poliact-env/bin/python",
                        "-I", "-S", "-c", "from pathlib import Path; import sys; "
                        "Path(sys.argv[1]).unlink(missing_ok=True)", rel]
                return "run_command", {"CommandLine": shlex.join(argv)}
            name = {"read": "read_file", "write": "write_file"}.get(op, "edit_file")
            return name, {"Path": str(path), "Operation": op}
        if op == "exec" and TEMP.fullmatch(rel):
            args = ["exec", "--", "/opt/poliact-env/bin/python", rel]
            if not self.source(rel).is_file():
                raise Denied("Write the sandbox script first")
        elif op in ("run-original", "run-plus-train", "run-sim"):
            eps = a["episodes"]
            if not eps or len(eps) != len(set(eps)):
                raise Denied("Provide unique, explicit episode indices")
            workers = min(len(eps), ORIGINAL_WORKERS if op == "run-original" else PLUS_WORKERS)
            args = [op, "--policy", f"policies/{self.task}", "--episodes", ",".join(map(str, eps)),
                    "--workers", str(workers)]
        elif op == "frame" and MEDIA.fullmatch(rel):
            offset = a.get("offset")
            if type(offset) is not int or offset < 0:
                raise Denied("Frame offset must be a non-negative integer")
            if self.arena:
                rel = rel.removeprefix("rollouts/").removeprefix(f"{self.task}/")
            within(self.ws / ".sandbox_cache" / "rollouts", rel)
            args = ["fetch-frame", "--source", "rollouts", "--rel-path", rel, "--offset", str(offset)]
        elif op in ("plus-status", "sim-status"):
            args = [op]
        else:
            raise Denied("Unknown or malformed action")
        return "run_command", {"CommandLine": shlex.join([str(self.wrapper), *args])}

    @contextmanager
    def authorize(self, action: dict):
        # The session identity comes from the CLI event, never from model output.
        event = {"hookEventName": "PreToolUse", "conversationId": self.sid}
        try:
            name, args = self.tool(action)
        except Denied as exc:
            self.audit.record_event("agent_pre_tool_use", {
                "conversation_id": self.sid, "tool_call": {"name": action["op"]},
                "decision": {"decision": "deny", "reason": str(exc)}})
            raise
        event["toolCall"] = {"name": name, "args": args}
        decision = handle_hook_event(event, self.rules, store=self.audit)
        if decision.get("decision") != "allow":
            raise Denied(decision.get("reason", "Missing permission"))
        try:
            yield args
        except BaseException as exc:
            event["error"] = type(exc).__name__
            raise
        finally:
            event["hookEventName"] = "PostToolUse"
            handle_hook_event(event, self.rules, store=self.audit)
