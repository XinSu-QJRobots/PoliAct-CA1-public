"""Trusted host-side MCP server (`poliact-sandbox`) for sandboxed agent orchestration.

Runs strictly outside the agent sandbox. Exposes narrow, audited tools backed either by
local Linux bwrap + SimulatorBroker or by a persistent ControlMaster SSH tunnel to a
remote GPU server running the same bwrap + SimulatorBroker engine.
"""
from __future__ import annotations

from dataclasses import dataclass
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from typing import Any, Callable, Protocol
import uuid

from .audit_daemon import AuditStore
from .broker import BrokerSimClient, SimulatorBrokerCore
from .ledger import RolloutLedger
from .sandbox import SandboxConfig, exec_in_sandbox, run_preflight_probe

ALLOWED_ARTIFACT_SUFFIXES: frozenset[str] = frozenset({".json", ".jsonl", ".txt", ".md", ".csv", ".png", ".jpg", ".jpeg", ".mp4"})
MAX_FETCH_BYTES = 32 * 1024 * 1024  # 32 MiB


class SandboxBridgeBackend(Protocol):
    """Transport abstraction backing the host-side MCP sandbox tools."""

    def preflight(self, task: str) -> dict[str, Any]: ...
    def exec_cmd(self, task: str, command: list[str], timeout_s: float = 300.0) -> dict[str, Any]: ...
    def plus_status(self, task: str) -> dict[str, Any]: ...
    def run_policy(
        self,
        *,
        domain: str,
        task: str,
        policy_cmd: list[str],
        episodes: list[int] | None = None,
        seed: int | None = None,
        timeout_s: float = 600.0,
    ) -> dict[str, Any]: ...
    def fetch_artifact(self, task: str, source: str, rel_path: str) -> dict[str, Any]: ...


class LocalSandboxBackend:
    """In-host backend wiring MCP calls directly to local bwrap, AuditStore, and SimulatorBroker."""

    def __init__(
        self,
        *,
        sandbox_cfg: SandboxConfig,
        ledger: RolloutLedger,
        audit_store: AuditStore,
        broker: SimulatorBrokerCore | None = None,
        use_bwrap: bool = True,
        cache_dir: Path | None = None,
    ) -> None:
        self.sandbox_cfg = sandbox_cfg
        self.ledger = ledger
        self.audit_store = audit_store
        self.broker = broker
        self.use_bwrap = use_bwrap
        self.cache_dir = Path(cache_dir or (sandbox_cfg.work_dir / ".sandbox_cache")).resolve()

    def preflight(self, task: str) -> dict[str, Any]:
        if self.use_bwrap:
            res = exec_in_sandbox(
                self.sandbox_cfg,
                [
                    "/opt/poliact-env/bin/python",
                    "-m",
                    "poliact_harness.sandbox",
                    "--preflight",
                    "--docs-dir",
                    "/sandbox/docs",
                    "--demos-dir",
                    "/sandbox/demos",
                    "--verify-h5",
                ],
                timeout_s=120.0,
                audit_store=self.audit_store,
                use_bwrap=True,
            )
            report = json.loads(res.stdout) if res.stdout.strip() else {"passed": False, "stderr": res.stderr}
        else:
            report = run_preflight_probe(
                docs_dir=self.sandbox_cfg.docs_dir,
                demos_dir=self.sandbox_cfg.demos_dir,
                require_no_network=False,
                verify_h5_contents=True,
            )
        attest_path = self.audit_store.root / f"preflight_{task}.json"
        attest_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        self.audit_store.record_event("preflight", {"task": task, "passed": report.get("passed", False)})
        return report

    def exec_cmd(self, task: str, command: list[str], timeout_s: float = 300.0) -> dict[str, Any]:
        res = exec_in_sandbox(
            self.sandbox_cfg,
            command,
            timeout_s=timeout_s,
            audit_store=self.audit_store,
            use_bwrap=self.use_bwrap,
        )
        return {
            "task": task,
            "exit_code": res.exit_code,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "duration_s": res.duration_s,
            "timed_out": res.timed_out,
            "pre_revision": res.pre_revision,
            "post_revision": res.post_revision,
        }

    def plus_status(self, task: str) -> dict[str, Any]:
        return self.ledger.status(task)

    def run_policy(
        self,
        *,
        domain: str,
        task: str,
        policy_cmd: list[str],
        episodes: list[int] | None = None,
        seed: int | None = None,
        timeout_s: float = 600.0,
    ) -> dict[str, Any]:
        if domain not in ("original", "plus_train"):
            raise ValueError(f"Unsupported domain: {domain!r}")
        run_id = uuid.uuid4().hex[:12]
        env_extra = {
            "POLIACT_RUN_DOMAIN": domain,
            "POLIACT_RUN_TASK": task,
            "POLIACT_RUN_ID": run_id,
        }
        if episodes is not None:
            env_extra["POLIACT_RUN_EPISODES"] = ",".join(str(int(e)) for e in episodes)
        if seed is not None:
            env_extra["POLIACT_RUN_SEED"] = str(int(seed))
        cfg = SandboxConfig(
            work_dir=self.sandbox_cfg.work_dir,
            python_env=self.sandbox_cfg.python_env,
            python_base=self.sandbox_cfg.python_base,
            docs_dir=self.sandbox_cfg.docs_dir,
            fixtures_dir=self.sandbox_cfg.fixtures_dir,
            sockets_dir=self.sandbox_cfg.sockets_dir,
            demos_dir=self.sandbox_cfg.demos_dir,
            original_demos_dir=self.sandbox_cfg.original_demos_dir,
            rollouts_dir=self.sandbox_cfg.rollouts_dir,
            ipc_frames_dir=self.sandbox_cfg.ipc_frames_dir,
            cache_dir=self.sandbox_cfg.cache_dir,
            gpu_index=self.sandbox_cfg.gpu_index,
            gpu_uuid=self.sandbox_cfg.gpu_uuid,
            extra_ro_binds=self.sandbox_cfg.extra_ro_binds,
            bwrap_bin=self.sandbox_cfg.bwrap_bin,
            env_vars={**self.sandbox_cfg.env_vars, **env_extra},
        )
        res: Any = None
        interrupted = False
        try:
            res = exec_in_sandbox(cfg, policy_cmd, timeout_s=timeout_s, audit_store=self.audit_store, use_bwrap=self.use_bwrap)
        except BaseException:
            interrupted = True
            raise
        finally:
            if interrupted:
                reap_err = "policy_driver_interrupted"
            elif res is not None and res.timed_out:
                reap_err = "policy_driver_timeout"
            elif res is not None and res.exit_code != 0:
                reap_err = f"policy_driver_rc_{res.exit_code}"
            else:
                reap_err = "policy_driver_unclosed_session"
            # Always reap any sessions still open under this run_id (fast no-op when all closed cleanly).
            if self.broker is not None:
                try:
                    self.broker.close_run(run_id, error=reap_err)
                except Exception:
                    pass
            else:
                sim_sock = Path(self.sandbox_cfg.sockets_dir) / "sim.sock"
                if sim_sock.exists():
                    try:
                        BrokerSimClient(sim_sock, timeout_s=90.0).close_run(run_id, error=reap_err)
                    except Exception:
                        pass
        status_after = self.ledger.status(task) if domain == "plus_train" else None
        return {
            "domain": domain,
            "task": task,
            "exit_code": res.exit_code,
            "stdout": res.stdout,
            "stderr": res.stderr,
            "duration_s": res.duration_s,
            "timed_out": res.timed_out,
            "revision": res.pre_revision,
            "plus_status": status_after,
        }

    def fetch_artifact(self, task: str, source: str, rel_path: str) -> dict[str, Any]:
        base = {
            "demos": self.sandbox_cfg.demos_dir,
            "rollouts": self.sandbox_cfg.rollouts_dir,
            "docs": self.sandbox_cfg.docs_dir,
        }.get(source)
        if base is None or not Path(base).is_dir():
            raise FileNotFoundError(f"Artifact source {source!r} is not configured")
        if Path(rel_path).is_absolute() or ".." in Path(rel_path).parts:
            raise PermissionError("Relative path traversal is forbidden")
        root = Path(base).resolve()
        eff_rel = rel_path
        if source == "rollouts" and task and root.name == task and eff_rel.startswith(f"{task}/"):
            eff_rel = eff_rel[len(task) + 1 :]
        candidate = (root / eff_rel).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise PermissionError("Artifact path escaped allowed read-only root") from exc
        if candidate.is_symlink() or not candidate.is_file():
            raise FileNotFoundError(f"Artifact file not found: {rel_path}")
        if candidate.suffix.lower() not in ALLOWED_ARTIFACT_SUFFIXES:
            raise PermissionError(f"Suffix {candidate.suffix!r} not allowlisted for direct fetch")
        size = candidate.stat().st_size
        if size > MAX_FETCH_BYTES:
            raise ValueError(f"Artifact exceeds {MAX_FETCH_BYTES} byte fetch cap ({size} bytes)")

        dest = self.cache_dir / source / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(candidate, dest)
        self.audit_store.record_event("fetch_artifact", {"task": task, "source": source, "rel_path": rel_path, "bytes": size})
        return {"ok": True, "local_path": str(dest), "bytes": size}


@dataclass(frozen=True)
class RemoteSshConfig:
    """Host-side persistent ControlMaster SSH configuration for Mac -> Server relay."""

    host: str
    port: int
    user: str
    remote_python: str
    remote_study_root: str
    local_workspace: Path
    audit_root: Path
    control_path: Path
    known_hosts: Path | None = None
    identity_file: Path | None = None
    host_key_alias: str | None = None
    use_keychain: bool = False
    offline_workers: int | None = None


class SshRemoteSandboxBackend:
    """Persistent ControlMaster SSH backend syncing clean workspace and invoking remote bwrap ops."""

    def __init__(self, cfg: RemoteSshConfig) -> None:
        self.cfg = cfg
        self.audit_store = AuditStore(cfg.audit_root)
        self.cfg.control_path.parent.mkdir(parents=True, exist_ok=True)

    def _ssh_base_args(self) -> list[str]:
        args = [
            "ssh",
            "-T",
            "-x",
            "-o",
            "BatchMode=yes",
            "-o",
            "ForwardAgent=no",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={self.cfg.control_path}",
            "-o",
            "ControlPersist=600",
            "-p",
            str(int(self.cfg.port)),
        ]
        if self.cfg.identity_file is not None:
            args.extend(["-o", "IdentitiesOnly=yes", "-i", str(self.cfg.identity_file)])
        if self.cfg.use_keychain:
            args.extend(["-o", "UseKeychain=yes"])
        if self.cfg.host_key_alias:
            args.extend(["-o", f"HostKeyAlias={self.cfg.host_key_alias}"])
        if self.cfg.known_hosts is not None:
            args.extend(["-o", "StrictHostKeyChecking=yes", "-o", f"UserKnownHostsFile={self.cfg.known_hosts}"])
        args.append(f"{self.cfg.user}@{self.cfg.host}")
        return args

    def _pack_workspace_tar(self) -> tuple[bytes, str]:
        buf = io.BytesIO()
        ws = self.cfg.local_workspace.resolve()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for dirpath, dirnames, filenames in os.walk(ws, followlinks=False):
                dirnames[:] = [
                    d for d in sorted(dirnames)
                    if d not in (".git", ".venv", "__pycache__", ".pytest_cache", ".sandbox_cache")
                    and not (Path(dirpath) / d).is_symlink()
                ]
                for fname in sorted(filenames):
                    fp = Path(dirpath) / fname
                    if fp.is_symlink():
                        continue
                    tf.add(fp, arcname=fp.relative_to(ws).as_posix(), recursive=False)
        raw = buf.getvalue()
        return raw, hashlib.sha256(raw).hexdigest()

    def _remote_call(self, op: str, payload: dict[str, Any], *, stdin_bytes: bytes | None = None, timeout_s: float = 600.0) -> dict[str, Any]:
        if self.cfg.offline_workers is not None and op != "sync" and "offline_workers" not in payload:
            payload = {**payload, "offline_workers": int(self.cfg.offline_workers)}
        remote_cmd = (
            f"{self.cfg.remote_python} -m poliact_harness.cli remote-op "
            f"--study-root {self.cfg.remote_study_root} --op {op}"
        )
        req_bytes = (json.dumps(payload) + "\n").encode("utf-8") + (stdin_bytes or b"")
        proc = None
        for attempt in range(2):
            proc = subprocess.run(
                [*self._ssh_base_args(), remote_cmd],
                input=req_bytes,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode == 0:
                return json.loads(proc.stdout.decode("utf-8"))
            if proc.returncode == 255 and attempt == 0:
                # Transient SSH/ControlMaster drop: unlink stale ControlPath and retry once.
                try:
                    if self.cfg.control_path.exists():
                        self.cfg.control_path.unlink()
                except OSError:
                    pass
                continue
            break
        assert proc is not None
        raise RuntimeError(f"Remote sandbox op {op!r} failed (rc={proc.returncode}): {proc.stderr.decode('utf-8', errors='replace')[:1000]}")

    def sync_workspace(self, task: str) -> str:
        snap = self.audit_store.snapshot_workspace(self.cfg.local_workspace, reason=f"sync:{task}")
        tar_bytes, tar_sha = self._pack_workspace_tar()
        self._remote_call("sync", {"task": task, "revision": snap["revision"], "tar_sha256": tar_sha, "tar_len": len(tar_bytes)}, stdin_bytes=tar_bytes)
        return snap["revision"]

    def preflight(self, task: str) -> dict[str, Any]:
        return self._remote_call("preflight", {"task": task})

    def exec_cmd(self, task: str, command: list[str], timeout_s: float = 300.0) -> dict[str, Any]:
        rev = self.sync_workspace(task)
        return self._remote_call("exec", {"task": task, "command": command, "timeout_s": timeout_s, "revision": rev}, timeout_s=timeout_s + 30.0)

    def plus_status(self, task: str) -> dict[str, Any]:
        return self._remote_call("plus_status", {"task": task})

    def run_policy(
        self,
        *,
        domain: str,
        task: str,
        policy_cmd: list[str],
        episodes: list[int] | None = None,
        seed: int | None = None,
        timeout_s: float = 600.0,
    ) -> dict[str, Any]:
        rev = self.sync_workspace(task)
        return self._remote_call(
            "run_policy",
            {
                "domain": domain,
                "task": task,
                "policy_cmd": policy_cmd,
                "episodes": episodes,
                "seed": seed,
                "timeout_s": timeout_s,
                "revision": rev,
            },
            timeout_s=timeout_s + 60.0,
        )

    def fetch_artifact(self, task: str, source: str, rel_path: str) -> dict[str, Any]:
        resp = self._remote_call("fetch_artifact", {"task": task, "source": source, "rel_path": rel_path})
        if resp.get("content_b64") is not None:
            raw = base64.b64decode(resp["content_b64"])
            dest = (self.cfg.local_workspace.resolve() / ".sandbox_cache" / source / rel_path).resolve()
            cache_root = (self.cfg.local_workspace.resolve() / ".sandbox_cache").resolve()
            dest.relative_to(cache_root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw)
            return {"ok": True, "local_path": str(dest), "bytes": len(raw)}
        return resp


MCP_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "sandbox_preflight",
        "description": "Verify Check 1 isolation invariants inside the remote bwrap sandbox and save preflight attestation.",
        "inputSchema": {
            "type": "object",
            "properties": {"task": {"type": "string"}},
            "required": ["task"],
        },
    },
    {
        "name": "sandbox_exec",
        "description": "Sync clean workspace and run a command inside the network-isolated bwrap sandbox (lossless stdout/stderr).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "command": {"type": "array", "items": {"type": "string"}},
                "timeout_s": {"type": "number", "default": 300},
            },
            "required": ["task", "command"],
        },
    },
    {
        "name": "sim_plus_status",
        "description": "Inspect remaining RoboMME-Plus rollout budget (<=10/task), released training seeds, and past attempts (0 starts).",
        "inputSchema": {
            "type": "object",
            "properties": {"task": {"type": "string"}},
            "required": ["task"],
        },
    },
    {
        "name": "sim_original_run",
        "description": "Run policy episodes on unlimited Original RoboMME train split inside bwrap via host sim.sock (0 Plus starts).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "policy_cmd": {"type": "array", "items": {"type": "string"}},
                "episodes": {"type": "array", "items": {"type": "integer"}},
                "timeout_s": {"type": "number", "default": 600},
            },
            "required": ["task", "policy_cmd"],
        },
    },
    {
        "name": "sim_plus_train_run",
        "description": "Snapshot workspace and run budgeted RoboMME-Plus training episode(s) through the transactional host ledger.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "policy_cmd": {"type": "array", "items": {"type": "string"}},
                "episodes": {"type": "array", "items": {"type": "integer"}},
                "seed": {"type": "integer"},
                "timeout_s": {"type": "number", "default": 600},
            },
            "required": ["task", "policy_cmd"],
        },
    },
    {
        "name": "sandbox_fetch_artifact",
        "description": "Safely copy an allowlisted read-only file (PNG/JSON/log) from sandbox demos/rollouts/docs into local workspace cache.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "source": {"type": "string", "enum": ["demos", "rollouts", "docs"]},
                "rel_path": {"type": "string"},
            },
            "required": ["task", "source", "rel_path"],
        },
    },
]


class SandboxMcpServer:
    """Minimal, dependency-free JSON-RPC 2.0 MCP server exposing the 6 audited sandbox tools."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, backend: SandboxBridgeBackend) -> None:
        self.backend = backend

    def dispatch_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "sandbox_preflight":
            return self.backend.preflight(str(arguments["task"]))
        if name == "sandbox_exec":
            return self.backend.exec_cmd(
                str(arguments["task"]),
                [str(x) for x in arguments["command"]],
                timeout_s=float(arguments.get("timeout_s", 300.0)),
            )
        if name == "sim_plus_status":
            return self.backend.plus_status(str(arguments["task"]))
        if name == "sim_original_run":
            return self.backend.run_policy(
                domain="original",
                task=str(arguments["task"]),
                policy_cmd=[str(x) for x in arguments["policy_cmd"]],
                episodes=[int(e) for e in arguments["episodes"]] if arguments.get("episodes") is not None else None,
                timeout_s=float(arguments.get("timeout_s", 600.0)),
            )
        if name == "sim_plus_train_run":
            return self.backend.run_policy(
                domain="plus_train",
                task=str(arguments["task"]),
                policy_cmd=[str(x) for x in arguments["policy_cmd"]],
                episodes=[int(e) for e in arguments["episodes"]] if arguments.get("episodes") is not None else None,
                seed=int(arguments["seed"]) if arguments.get("seed") is not None else None,
                timeout_s=float(arguments.get("timeout_s", 600.0)),
            )
        if name == "sandbox_fetch_artifact":
            return self.backend.fetch_artifact(
                str(arguments["task"]),
                str(arguments["source"]),
                str(arguments["rel_path"]),
            )
        raise KeyError(f"Unknown MCP tool: {name!r}")

    def handle_jsonrpc(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": self.PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "poliact-sandbox", "version": "0.1.0"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOL_SCHEMAS}}
        if method == "tools/call":
            tname = str(params.get("name") or "")
            targs = dict(params.get("arguments") or {})
            try:
                res = self.dispatch_tool(tname, targs)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(res, indent=2, sort_keys=True)}],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})}],
                        "isError": True,
                    },
                }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self, stdin=None, stdout=None) -> None:
        inp = stdin or sys.stdin
        out = stdout or sys.stdout
        for line in inp:
            if not line.strip():
                continue
            msg = json.loads(line)
            resp = self.handle_jsonrpc(msg)
            if resp is not None:
                out.write(json.dumps(resp) + "\n")
                out.flush()
