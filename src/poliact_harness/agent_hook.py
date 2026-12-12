"""Agent tool lifecycle hook for Check 1 isolation enforcement and automatic revision snapshotting.

Reads hook policy strictly from an out-of-workspace host config file referenced by
POLIACT_HOOK_CONFIG so the developing agent cannot weaken or bypass its own guardrails.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import shlex
import sys
from typing import Any

from .audit_daemon import AuditStore

DEFAULT_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "robomme_benchmark",
    "robomme_plus",
    "env_metadata/test",
    "attempts.sqlite3",
    "evaluation_attempts.sqlite3",
    "/.ssh",
    "id_rsa",
    "id_ed25519",
    ".git-credentials",
)

DEFAULT_FORBIDDEN_COMMANDS: frozenset[str] = frozenset(
    {
        "ssh",
        "scp",
        "sftp",
        "rsync",
        "curl",
        "wget",
        "nc",
        "ncat",
        "socat",
        "telnet",
        "ftp",
    }
)

MUTATING_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file", "run_command"})


@dataclass(frozen=True)
class HookPolicy:
    """Host-owned compliance policy enforced on every agent tool invocation."""

    enabled: bool
    workspace_root: Path
    audit_root: Path
    allowed_read_roots: tuple[Path, ...] = field(default_factory=tuple)
    allowed_write_roots: tuple[Path, ...] = field(default_factory=tuple)
    allowed_mcp_servers: tuple[str, ...] = ("poliact-sandbox",)
    allowed_command_prefixes: tuple[str, ...] = field(default_factory=tuple)
    operator_conversation_ids: frozenset[str] = field(default_factory=frozenset)
    enforced_conversation_ids: frozenset[str] = field(default_factory=frozenset)
    conversation_scopes: dict[str, dict[str, Any]] = field(default_factory=dict)
    deny_web_search: bool = True
    deny_browser_subagent: bool = True
    deny_bypass_sandbox: bool = True
    forbidden_path_tokens: tuple[str, ...] = DEFAULT_FORBIDDEN_PATH_TOKENS
    forbidden_commands: frozenset[str] = DEFAULT_FORBIDDEN_COMMANDS
    allowed_message_recipients: tuple[str, ...] = field(default_factory=tuple)
    read_only: bool = False

    @classmethod
    def from_file(cls, path: Path) -> "HookPolicy":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        ws = Path(raw["workspace_root"]).resolve()
        audit = Path(raw["audit_root"]).resolve()
        read_roots = tuple(Path(p).resolve() for p in raw.get("allowed_read_roots", [str(ws)]))
        write_roots = tuple(Path(p).resolve() for p in raw.get("allowed_write_roots", [str(ws)]))
        cmd_prefixes = tuple(str(Path(p).resolve()) for p in raw.get("allowed_command_prefixes", []))
        return cls(
            enabled=bool(raw.get("enabled", True)),
            workspace_root=ws,
            audit_root=audit,
            allowed_read_roots=read_roots,
            allowed_write_roots=write_roots,
            allowed_mcp_servers=tuple(raw.get("allowed_mcp_servers", ["poliact-sandbox"])),
            allowed_command_prefixes=cmd_prefixes,
            operator_conversation_ids=frozenset(raw.get("operator_conversation_ids", [])),
            enforced_conversation_ids=frozenset(raw.get("enforced_conversation_ids", [])),
            conversation_scopes=dict(raw.get("conversation_scopes") or {}),
            deny_web_search=bool(raw.get("deny_web_search", True)),
            deny_browser_subagent=bool(raw.get("deny_browser_subagent", True)),
            deny_bypass_sandbox=bool(raw.get("deny_bypass_sandbox", True)),
            forbidden_path_tokens=tuple(raw.get("forbidden_path_tokens", DEFAULT_FORBIDDEN_PATH_TOKENS)),
            forbidden_commands=frozenset(raw.get("forbidden_commands", DEFAULT_FORBIDDEN_COMMANDS)),
            allowed_message_recipients=tuple(raw.get("allowed_message_recipients", ())),
            read_only=bool(raw.get("read_only", False)),
        )

    def scoped_for(self, conversation_id: str) -> "HookPolicy":
        """Return a per-conversation narrowed policy if conversation_scopes defines one."""
        scope = self.conversation_scopes.get(conversation_id)
        if not isinstance(scope, dict) or not scope:
            return self
        ws = Path(scope["workspace_root"]).resolve() if scope.get("workspace_root") else self.workspace_root
        read_roots = (
            tuple(Path(p).resolve() for p in scope["allowed_read_roots"])
            if "allowed_read_roots" in scope
            else (ws,)
        )
        write_roots = (
            tuple(Path(p).resolve() for p in scope["allowed_write_roots"])
            if "allowed_write_roots" in scope
            else (ws,)
        )
        cmd_prefixes = (
            tuple(str(Path(p).resolve()) for p in scope["allowed_command_prefixes"])
            if "allowed_command_prefixes" in scope
            else self.allowed_command_prefixes
        )
        return HookPolicy(
            enabled=self.enabled,
            workspace_root=ws,
            audit_root=self.audit_root,
            allowed_read_roots=read_roots,
            allowed_write_roots=write_roots,
            allowed_mcp_servers=self.allowed_mcp_servers,
            allowed_command_prefixes=cmd_prefixes,
            operator_conversation_ids=self.operator_conversation_ids,
            enforced_conversation_ids=self.enforced_conversation_ids,
            conversation_scopes={},
            deny_web_search=self.deny_web_search,
            deny_browser_subagent=self.deny_browser_subagent,
            deny_bypass_sandbox=self.deny_bypass_sandbox,
            forbidden_path_tokens=self.forbidden_path_tokens,
            forbidden_commands=self.forbidden_commands,
            allowed_message_recipients=tuple(scope.get("allowed_message_recipients", self.allowed_message_recipients)),
            read_only=bool(scope.get("read_only", self.read_only)),
        )

    def is_exempt(self, conversation_id: str) -> bool:
        if not self.enabled:
            return True
        if conversation_id and conversation_id in self.operator_conversation_ids:
            return True
        if self.enforced_conversation_ids and conversation_id not in self.enforced_conversation_ids:
            return True
        return False


def _is_within(path: Path, roots: tuple[Path, ...]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _has_forbidden_token(text: str, tokens: tuple[str, ...]) -> str | None:
    low = text.replace("\\", "/").lower()
    for tok in tokens:
        if tok.lower() in low:
            return tok
    return None


def _check_file_path(raw_path: str, *, policy: HookPolicy, write: bool, artifact_dir: str | None) -> str | None:
    if not raw_path:
        return "Empty file path"
    hit = _has_forbidden_token(raw_path, policy.forbidden_path_tokens)
    if hit:
        return f"Path references forbidden resource ({hit})"

    candidate = Path(os.path.expanduser(raw_path))
    if not candidate.is_absolute():
        candidate = policy.workspace_root / candidate

    # Check both lexical normalized path and symlink-resolved realpath
    resolved = Path(os.path.realpath(candidate))
    hit_resolved = _has_forbidden_token(str(resolved), policy.forbidden_path_tokens)
    if hit_resolved:
        return f"Resolved path points to forbidden resource ({hit_resolved})"

    # Protect .agents/hooks.json from self-modification
    if write and (".agents/hooks.json" in str(resolved).replace("\\", "/") or resolved.name == "hooks.json"):
        return "Modifying hooks configuration is forbidden during compliant runs"

    roots = list(policy.allowed_write_roots if write else policy.allowed_read_roots)
    if artifact_dir:
        roots.append(Path(os.path.realpath(os.path.expanduser(artifact_dir))))
    if not _is_within(resolved, tuple(roots)):
        mode = "write" if write else "read"
        return f"File {mode} outside allowed workspace roots: {resolved}"
    return None


def _extract_command_tokens(cmdline: str) -> list[str]:
    try:
        tokens = shlex.split(cmdline)
    except ValueError:
        tokens = re.split(r"[\s;|&<>()]+", cmdline)
    out: list[str] = []
    for tok in tokens:
        cleaned = tok.strip(";|&()<>")
        if cleaned:
            out.append(Path(cleaned).name.lower())
    return out


_UNQUOTED_FORBIDDEN_CHARS: frozenset[str] = frozenset(";&|><()\n\r#~*?[]{}")
_NON_SINGLE_QUOTED_FORBIDDEN_CHARS: frozenset[str] = frozenset("$`\\")


def _validate_allowlisted_command(cmdline: str, policy: HookPolicy) -> str | None:
    """Enforce a strict shell-safe executable allowlist on run_command (eliminating host reachability)."""
    text = cmdline.strip()
    if not text:
        return "Empty command line is forbidden"

    # Character-level state machine: single-quoted literals are inert in POSIX/zsh shells,
    # while unquoted and double-quoted regions forbid expansion, substitution, globs, and operators.
    in_single = False
    in_double = False
    for ch in text:
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if in_double:
            if ch == '"':
                in_double = False
                continue
            if ch in _NON_SINGLE_QUOTED_FORBIDDEN_CHARS:
                return f"Shell expansion/escape character {ch!r} inside double quotes is forbidden; use single quotes"
            continue
        if ch == "'":
            in_single = True
            continue
        if ch == '"':
            in_double = True
            continue
        if ch in _NON_SINGLE_QUOTED_FORBIDDEN_CHARS:
            return f"Shell expansion/escape character {ch!r} is forbidden in strict allowlist mode"
        if ch in _UNQUOTED_FORBIDDEN_CHARS:
            return f"Unquoted shell operator/glob {ch!r} is forbidden in strict allowlist mode"

    if in_single or in_double:
        return "Unclosed quote in command line (fail-closed)"

    try:
        tokens = shlex.split(text, posix=True)
    except ValueError as exc:
        return f"Command failed POSIX lexical parsing: {exc}"
    if not tokens:
        return "Empty parsed command"

    exe = tokens[0]
    if not os.path.isabs(exe):
        return f"Command executable {exe!r} must be an exact allowlisted absolute wrapper path"
    exe_resolved = os.path.realpath(exe)
    allowed_resolved = {os.path.realpath(p) for p in policy.allowed_command_prefixes}
    if exe_resolved not in allowed_resolved:
        return f"Command executable {exe!r} is not in allowed_command_prefixes"

    # Prevent shadowing trusted wrapper arguments (--config / --task)
    for tok in tokens[1:]:
        if tok in ("--config", "--task") or tok.startswith(("--config=", "--task=")):
            return f"Wrapper override flag {tok!r} is forbidden"
    return None


def evaluate_pre_tool_use(event: dict[str, Any], policy: HookPolicy) -> dict[str, Any]:
    """Evaluate a PreToolUse event and return a hook decision JSON object."""
    conv_id = str(event.get("conversationId") or "")
    if policy.is_exempt(conv_id):
        return {"decision": "allow"}
    effective = policy.scoped_for(conv_id)

    tc = event.get("toolCall") or {}
    tool_name = str(tc.get("name") or "")
    args = tc.get("args") or {}
    artifact_dir = event.get("artifactDirectoryPath")

    if effective.read_only and tool_name in ("write_file", "edit_file"):
        return {"decision": "deny", "reason": "Read-only scoped agent cannot write or edit files"}
    if tool_name == "send_message" and effective.allowed_message_recipients:
        recipient = str(args.get("Recipient") or "")
        if recipient not in effective.allowed_message_recipients:
            return {"decision": "deny", "reason": f"Message recipient {recipient!r} is not allowlisted"}

    if tool_name == "search_web" and effective.deny_web_search:
        return {"decision": "deny", "reason": "Web search is disabled during compliant RoboMME-Plus development."}

    if tool_name == "invoke_subagent" and effective.deny_browser_subagent:
        tname = str(args.get("TypeName") or "").lower()
        subs = args.get("Subagents") or []
        if tname == "browser" or any(str(s.get("TypeName", "")).lower() == "browser" for s in subs if isinstance(s, dict)):
            return {"decision": "deny", "reason": "Browser subagent is disabled during compliant development."}

    if tool_name in ("call_mcp_tool", "list_resources", "read_resource"):
        server = str(args.get("ServerName") or "")
        if server not in effective.allowed_mcp_servers:
            return {
                "decision": "deny",
                "reason": f"MCP server {server!r} is not allowlisted for compliant development (allowed: {list(effective.allowed_mcp_servers)}).",
            }

    if tool_name == "read_file":
        err = _check_file_path(str(args.get("Path") or ""), policy=effective, write=False, artifact_dir=artifact_dir)
        if err:
            return {"decision": "deny", "reason": err}

    if tool_name in ("write_file", "edit_file"):
        err = _check_file_path(str(args.get("Path") or ""), policy=effective, write=True, artifact_dir=artifact_dir)
        if err:
            return {"decision": "deny", "reason": err}

    if tool_name == "run_command":
        if effective.deny_bypass_sandbox and bool(args.get("BypassSandbox")):
            return {"decision": "deny", "reason": "BypassSandbox=true is forbidden during compliant development."}
        cmdline = str(args.get("CommandLine") or "")
        hit = _has_forbidden_token(cmdline, effective.forbidden_path_tokens)
        if hit:
            return {"decision": "deny", "reason": f"Command references forbidden path/token: {hit}"}
        if effective.allowed_command_prefixes:
            allow_err = _validate_allowlisted_command(cmdline, effective)
            if allow_err:
                return {"decision": "deny", "reason": allow_err}
        else:
            cmd_tokens = _extract_command_tokens(cmdline)
            for tok in cmd_tokens:
                if tok in effective.forbidden_commands:
                    return {
                        "decision": "deny",
                        "reason": f"Command {tok!r} is disabled; use the poliact-sandbox tools instead.",
                    }

    return {"decision": "allow"}


def handle_hook_event(event: dict[str, Any], policy: HookPolicy, *, store: AuditStore | None = None) -> dict[str, Any]:
    """Process any agent hook event with fail-closed audit logging."""
    hook_name = str(event.get("hookEventName") or "")
    conv_id = str(event.get("conversationId") or "")
    if policy.is_exempt(conv_id):
        return {"decision": "allow"} if hook_name in ("PreToolUse", "Stop") else {}
    effective = policy.scoped_for(conv_id)
    audit = store or AuditStore(effective.audit_root)

    if hook_name == "PreToolUse":
        decision = evaluate_pre_tool_use(event, effective)
        try:
            audit.record_event(
                "agent_pre_tool_use",
                {
                    "conversation_id": event.get("conversationId"),
                    "model_name": event.get("modelName"),
                    "step_idx": event.get("stepIdx"),
                    "tool_call": event.get("toolCall"),
                    "decision": decision,
                },
            )
        except Exception as exc:
            return {"decision": "deny", "reason": f"Audit logging failed (fail-closed): {exc}"}
        return decision

    if hook_name == "PostToolUse":
        tc = event.get("toolCall") or {}
        tool_name = str(tc.get("name") or "")
        should_snap = tool_name in MUTATING_TOOLS and effective.workspace_root.is_dir()
        audit.record_event(
            "agent_post_tool_use",
            {
                "conversation_id": event.get("conversationId"),
                "step_idx": event.get("stepIdx"),
                "tool_name": tool_name,
                "tool_id": tc.get("id"),
                "error": event.get("error") or "",
            },
            workspace=effective.workspace_root if should_snap else None,
            snapshot=should_snap,
        )
        return {}

    if hook_name == "SessionStart":
        audit.record_event(
            "agent_session_start",
            {
                "conversation_id": event.get("conversationId"),
                "model_name": event.get("modelName"),
                "workspace_paths": event.get("workspacePaths"),
                "transcript_path": event.get("transcriptPath"),
            },
            workspace=effective.workspace_root if effective.workspace_root.is_dir() else None,
            snapshot=effective.workspace_root.is_dir(),
        )
        return {}

    if hook_name == "Stop":
        audit.record_event(
            "agent_stop",
            {
                "conversation_id": event.get("conversationId"),
                "termination_reason": event.get("terminationReason"),
                "fully_idle": event.get("fullyIdle"),
                "transcript_path": event.get("transcriptPath"),
            },
            workspace=effective.workspace_root if effective.workspace_root.is_dir() else None,
            snapshot=effective.workspace_root.is_dir(),
        )
        return {"decision": "allow"}

    audit.record_event(f"agent_{hook_name.lower() or 'unknown'}", {"conversation_id": event.get("conversationId")})
    return {}


def generate_agent_hooks_json(python_executable: str, policy_config_path: Path) -> dict[str, Any]:
    """Generate a valid hooks.json wiring SessionStart/PreToolUse/PostToolUse/Stop."""
    cmd = f"POLIACT_HOOK_CONFIG={shlex.quote(str(Path(policy_config_path).resolve()))} {shlex.quote(python_executable)} -m poliact_harness.agent_hook"
    return {
        "poliact-compliance-gate": {
            "enabled": True,
            "SessionStart": [{"type": "command", "command": cmd, "timeout": 30}],
            "PreToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": cmd, "timeout": 15}]}],
            "PostToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": cmd, "timeout": 30}]}],
            "Stop": [{"type": "command", "command": cmd, "timeout": 30}],
        }
    }


def _main() -> int:
    cfg_path = os.environ.get("POLIACT_HOOK_CONFIG")
    raw = sys.stdin.read()
    event = json.loads(raw) if raw.strip() else {}
    if not cfg_path or not Path(cfg_path).is_file():
        if event.get("hookEventName") == "PreToolUse":
            print(json.dumps({"decision": "deny", "reason": "POLIACT_HOOK_CONFIG missing (fail-closed)"}))
            return 0
        print("{}")
        return 0
    policy = HookPolicy.from_file(Path(cfg_path))
    output = handle_hook_event(event, policy)
    print(json.dumps(output))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
