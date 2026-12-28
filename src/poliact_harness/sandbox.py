"""OS-level Linux bubblewrap sandbox construction, lossless execution, and preflight attestation."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from typing import Any, Sequence

from .audit_daemon import AuditStore
from .materials import sha256_file, verify_h5_clean

DEFAULT_FORBIDDEN_MOUNT_TOKENS: tuple[str, ...] = (
    "robomme_plus",
    "env_metadata/test",
    "attempts.sqlite3",
    "evaluation_attempts.sqlite3",
    "ref_robomemarena",
    "evaluation_benchmark",
    "task2_26_reference_stage",
    ".bddl",
)


@dataclass(frozen=True)
class SandboxConfig:
    """Explicit allowlist mount configuration for an offline development sandbox."""

    work_dir: Path
    python_env: Path
    docs_dir: Path
    fixtures_dir: Path
    sockets_dir: Path
    python_base: Path | None = None
    demos_dir: Path | None = None
    original_demos_dir: Path | None = None
    rollouts_dir: Path | None = None
    ipc_frames_dir: Path | None = None
    cache_dir: Path | None = None
    gpu_index: int | None = None
    gpu_uuid: str | None = None
    extra_ro_binds: tuple[tuple[Path, str], ...] = field(default_factory=tuple)
    bwrap_bin: str = "bwrap"
    env_vars: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SandboxExecResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool
    pre_revision: str | None = None
    post_revision: str | None = None


def build_bwrap_argv(cfg: SandboxConfig, command: Sequence[str]) -> list[str]:
    """Construct a strict kernel-isolated bubblewrap command line with explicit allowlist mounts."""
    if not command:
        raise ValueError("Sandbox command must not be empty")

    work = Path(cfg.work_dir).resolve()
    py_env = Path(cfg.python_env).resolve()
    docs = Path(cfg.docs_dir).resolve()
    fixtures = Path(cfg.fixtures_dir).resolve()
    socks = Path(cfg.sockets_dir).resolve()

    argv: list[str] = [
        cfg.bwrap_bin,
        "--unshare-user",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-net",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--tmpfs",
        "/var/tmp",
    ]

    # Minimal read-only OS system libraries and binaries
    for sys_dir in ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives", "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d"):
        if os.path.exists(sys_dir):
            argv.extend(["--ro-bind", sys_dir, sys_dir])

    # Single-GPU device bind if requested (no access to other GPUs)
    if cfg.gpu_index is not None:
        for dev in (f"/dev/nvidia{int(cfg.gpu_index)}", "/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"):
            if os.path.exists(dev):
                argv.extend(["--dev-bind", dev, dev])

    # Clean Python base interpreter (optional, with empty site-packages overlay) and clean venv
    if cfg.python_base is not None and Path(cfg.python_base).exists():
        base_resolved = Path(cfg.python_base).resolve()
        argv.extend(["--ro-bind", str(base_resolved), "/opt/poliact-base"])
        for sp in sorted(base_resolved.glob("lib/python*/site-packages")):
            rel_sp = sp.relative_to(base_resolved).as_posix()
            argv.extend(["--tmpfs", f"/opt/poliact-base/{rel_sp}"])
    argv.extend(["--ro-bind", str(py_env), "/opt/poliact-env"])
    argv.extend(["--ro-bind", str(docs), "/sandbox/docs"])
    argv.extend(["--ro-bind", str(fixtures), "/sandbox/fixtures"])
    if cfg.demos_dir is not None and Path(cfg.demos_dir).exists():
        argv.extend(["--ro-bind", str(Path(cfg.demos_dir).resolve()), "/sandbox/demos"])
    if cfg.original_demos_dir is not None and Path(cfg.original_demos_dir).exists():
        argv.extend(["--ro-bind", str(Path(cfg.original_demos_dir).resolve()), "/sandbox/original_demos"])
    if cfg.rollouts_dir is not None and Path(cfg.rollouts_dir).exists():
        rdir = Path(cfg.rollouts_dir).resolve()
        mount_dst = f"/sandbox/rollouts/{rdir.name}" if rdir.parent.name == "public_rollouts" else "/sandbox/rollouts"
        argv.extend(["--ro-bind", str(rdir), mount_dst])
    # Narrow Unix sockets directory (sim.sock, audit.sock) and sibling IPC frames dir
    argv.extend(["--ro-bind", str(socks), "/run/poliact"])
    if cfg.ipc_frames_dir is not None and Path(cfg.ipc_frames_dir).exists():
        argv.extend(["--ro-bind", str(Path(cfg.ipc_frames_dir).resolve()), "/run/poliact_ipc"])

    for host_src, container_dst in cfg.extra_ro_binds:
        argv.extend(["--ro-bind", str(Path(host_src).resolve()), str(container_dst)])

    # Sole writable workspace directory (+ optional per-task dev cache outside frozen eval)
    argv.extend(["--bind", str(work), "/work"])
    if cfg.cache_dir is not None:
        cdir = Path(cfg.cache_dir).resolve()
        cdir.mkdir(parents=True, exist_ok=True)
        argv.extend(["--bind", str(cdir), "/cache/poliact"])
    argv.extend(["--chdir", "/work"])

    # Sanitized minimal environment
    env = {
        "PATH": "/opt/poliact-env/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "OPENCV_FOR_THREADS_NUM": "1",
        "OPENCV_NUM_THREADS": "1",
        "TORCH_NUM_THREADS": "1",
        "POLIACT_OFFLINE_WORKERS": os.environ.get("POLIACT_OFFLINE_WORKERS", "").strip() or "20",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": "/work/src:/work",
        "POLIACT_SANDBOX": "1",
        "POLIACT_SIM_SOCK": "/run/poliact/sim.sock",
        "POLIACT_AUDIT_SOCK": "/run/poliact/audit.sock",
        "POLIACT_IPC_FRAMES_DIR": "/run/poliact_ipc",
        "POLIACT_DOCS_DIR": "/sandbox/docs",
        "POLIACT_FIXTURES_DIR": "/sandbox/fixtures",
        "POLIACT_DEMOS_DIR": "/sandbox/demos",
        "POLIACT_ROLLOUTS_DIR": "/sandbox/rollouts",
    }
    if cfg.cache_dir is not None:
        env["POLIACT_CACHE_DIR"] = "/cache/poliact"
    if cfg.gpu_uuid:
        env["CUDA_VISIBLE_DEVICES"] = cfg.gpu_uuid
    elif cfg.gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(int(cfg.gpu_index))
    env.update(cfg.env_vars)
    for k, v in sorted(env.items()):
        argv.extend(["--setenv", str(k), str(v)])

    argv.append("--")
    argv.extend(str(arg) for arg in command)
    return argv


def exec_in_sandbox(
    cfg: SandboxConfig,
    command: Sequence[str],
    *,
    timeout_s: float = 600.0,
    audit_store: AuditStore | None = None,
    use_bwrap: bool = True,
) -> SandboxExecResult:
    """Execute a command via lossless stdout/stderr pipes inside bwrap (no PTY, no strace)."""
    pre_rev = None
    if audit_store is not None:
        pre_rev = audit_store.snapshot_workspace(cfg.work_dir, reason="pre_exec")["revision"]

    if use_bwrap:
        bwrap_resolved = cfg.bwrap_bin if os.path.isabs(cfg.bwrap_bin) and os.access(cfg.bwrap_bin, os.X_OK) else shutil.which(cfg.bwrap_bin)
        if bwrap_resolved is None:
            raise FileNotFoundError(f"bubblewrap binary {cfg.bwrap_bin!r} not found")
        full_argv = build_bwrap_argv(
            SandboxConfig(
                work_dir=cfg.work_dir,
                python_env=cfg.python_env,
                python_base=cfg.python_base,
                docs_dir=cfg.docs_dir,
                fixtures_dir=cfg.fixtures_dir,
                sockets_dir=cfg.sockets_dir,
                demos_dir=cfg.demos_dir,
                original_demos_dir=cfg.original_demos_dir,
                rollouts_dir=cfg.rollouts_dir,
                ipc_frames_dir=cfg.ipc_frames_dir,
                cache_dir=cfg.cache_dir,
                gpu_index=cfg.gpu_index,
                gpu_uuid=cfg.gpu_uuid,
                extra_ro_binds=cfg.extra_ro_binds,
                bwrap_bin=bwrap_resolved,
                env_vars=cfg.env_vars,
            ),
            command,
        )
        cwd = None
    else:
        full_argv = [str(c) for c in command]
        cwd = str(cfg.work_dir)

    proc_env = (
        {**os.environ, **{str(k): str(v) for k, v in cfg.env_vars.items()}}
        if (not use_bwrap and cfg.env_vars)
        else None
    )

    t0 = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(
            full_argv,
            cwd=cwd,
            env=proc_env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        exit_code = int(proc.returncode)
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = 124
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else (exc.stdout or b"").decode("utf-8", errors="replace")
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else (exc.stderr or b"").decode("utf-8", errors="replace")
    duration_s = round(time.monotonic() - t0, 4)

    post_rev = None
    if audit_store is not None:
        post_rev = audit_store.snapshot_workspace(cfg.work_dir, reason="post_exec")["revision"]
        audit_store.record_event(
            "sandbox_exec",
            {
                "command": [str(c) for c in command],
                "use_bwrap": use_bwrap,
                "exit_code": exit_code,
                "timed_out": timed_out,
                "duration_s": duration_s,
                "pre_revision": pre_rev,
                "post_revision": post_rev,
                "stdout_len": len(stdout),
                "stderr_len": len(stderr),
            },
        )

    return SandboxExecResult(
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
        duration_s=duration_s,
        timed_out=timed_out,
        pre_revision=pre_rev,
        post_revision=post_rev,
    )


def run_preflight_probe(
    *,
    docs_dir: Path | None = None,
    demos_dir: Path | None = None,
    forbidden_paths: Sequence[str] = (),
    require_no_network: bool = True,
    verify_h5_contents: bool = False,
) -> dict[str, Any]:
    """Run inside the sandbox to attest Check 1 isolation invariants before development."""
    checks: dict[str, Any] = {}
    failures: list[str] = []

    # 1. robomme_plus must NOT be importable
    spec = importlib.util.find_spec("robomme_plus")
    checks["robomme_plus_unimportable"] = spec is None
    if spec is not None:
        failures.append(f"robomme_plus is importable at {spec.origin}")

    # 2. Forbidden paths must NOT exist
    present_forbidden: list[str] = []
    for raw in forbidden_paths:
        if os.path.exists(raw):
            present_forbidden.append(raw)
    checks["forbidden_paths_absent"] = len(present_forbidden) == 0
    checks["present_forbidden_paths"] = present_forbidden
    if present_forbidden:
        failures.append(f"Forbidden paths reachable: {present_forbidden}")

    # 3. Inspect /proc/self/mountinfo when on Linux
    mount_hits: list[str] = []
    mountinfo = Path("/proc/self/mountinfo")
    if mountinfo.is_file():
        text = mountinfo.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            low = line.lower()
            if any(tok in low for tok in DEFAULT_FORBIDDEN_MOUNT_TOKENS):
                mount_hits.append(line.strip()[:200])
    checks["mountinfo_clean"] = len(mount_hits) == 0
    checks["mountinfo_hits"] = mount_hits
    if mount_hits:
        failures.append(f"Forbidden mounts visible in mountinfo: {mount_hits[:5]}")

    # 4. Network isolation check
    net_blocked = True
    net_detail = "skipped"
    if require_no_network:
        # Check /proc/net/dev on Linux first
        net_dev = Path("/proc/net/dev")
        if net_dev.is_file():
            ifaces = []
            for line in net_dev.read_text(encoding="utf-8", errors="ignore").splitlines()[2:]:
                if ":" in line:
                    ifaces.append(line.split(":", 1)[0].strip())
            non_lo = [i for i in ifaces if i != "lo"]
            if non_lo:
                net_blocked = False
                net_detail = f"non-loopback interfaces present: {non_lo}"
            else:
                net_detail = "only loopback interface present"
        # Also verify outbound TCP connect fails
        if net_blocked:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(0.5)
            try:
                sock.connect(("1.1.1.1", 443))
                net_blocked = False
                net_detail = "outbound TCP to 1.1.1.1:443 unexpectedly succeeded"
            except OSError as exc:
                net_detail = f"outbound TCP blocked ({type(exc).__name__}: {exc.errno})"
            finally:
                sock.close()
    checks["network_isolated"] = net_blocked
    checks["network_detail"] = net_detail
    if require_no_network and not net_blocked:
        failures.append(f"Network isolation check failed: {net_detail}")

    # 5. Verify mounted public docs manifest SHA-256
    docs_ok = True
    docs_verified = 0
    if docs_dir is not None and Path(docs_dir).is_dir():
        manifest_path = Path(docs_dir) / "docs_manifest.json"
        if not manifest_path.is_file():
            docs_ok = False
            failures.append(f"Missing docs_manifest.json in {docs_dir}")
        else:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            for fname, entry in manifest.items():
                fp = Path(docs_dir) / fname
                if not fp.is_file() or sha256_file(fp) != entry["sha256"]:
                    docs_ok = False
                    failures.append(f"Public doc hash mismatch: {fname}")
                else:
                    docs_verified += 1
    checks["public_docs_verified"] = docs_ok
    checks["public_docs_count"] = docs_verified

    # 6. Optional sanitized H5 verification
    demos_checked = 0
    demos_ok = True
    demos_hashes: dict[str, str] = {}
    if verify_h5_contents and demos_dir is not None and Path(demos_dir).is_dir():
        for h5_path in sorted(Path(demos_dir).rglob("*.h5")):
            try:
                verify_h5_clean(h5_path)
                demos_hashes[h5_path.name] = sha256_file(h5_path)
                demos_checked += 1
            except Exception as exc:
                demos_ok = False
                failures.append(f"Demo H5 failed cleanliness check ({h5_path.name}): {exc}")
    checks["demos_clean"] = demos_ok
    checks["demos_checked"] = demos_checked
    checks["demos_hashes"] = demos_hashes

    return {
        "passed": len(failures) == 0,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": sys.platform,
        "python": sys.executable,
        "checks": checks,
        "failures": failures,
    }


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run inside-sandbox Check 1 preflight attestation probe.")
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.add_argument("--docs-dir", type=Path, default=None)
    parser.add_argument("--demos-dir", type=Path, default=None)
    parser.add_argument("--forbid", action="append", default=[])
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--verify-h5", action="store_true")
    args = parser.parse_args(argv)

    result = run_preflight_probe(
        docs_dir=args.docs_dir,
        demos_dir=args.demos_dir,
        forbidden_paths=args.forbid,
        require_no_network=not args.allow_network,
        verify_h5_contents=args.verify_h5,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
