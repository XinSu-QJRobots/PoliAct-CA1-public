"""Host-side content-addressed workspace snapshotting and fail-closed audit event daemon."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import threading
from typing import Any

from ._ipc import JsonLineUnixServer, atomic_write_bytes as _atomic_write_bytes, utc_now as _utc_now

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "demonstrations",
        "rollouts",
        "outputs",
        "frames",
    }
)

EXCLUDED_SUFFIXES: frozenset[str] = frozenset(
    {
        ".h5",
        ".hdf5",
        ".mp4",
        ".avi",
        ".mov",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".npz",
        ".npy",
        ".pt",
        ".pth",
        ".bin",
        ".so",
        ".dylib",
        ".pyc",
        ".pyo",
        ".tar",
        ".gz",
        ".xz",
        ".zst",
        ".zip",
    }
)

MAX_SNAPSHOT_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB per text/code file


class AuditStore:
    """Host-side immutable object store and append-only JSONL event log."""

    def __init__(self, audit_root: Path) -> None:
        self.root = Path(audit_root).resolve()
        self.history_dir = self.root / "history"
        self.objects_dir = self.history_dir / "objects"
        self.revisions_dir = self.history_dir / "revisions"
        self.events_path = self.history_dir / "events.jsonl"
        self.latest_path = self.history_dir / "latest.json"
        self.lock_path = self.history_dir / ".audit.lock"
        self._thread_lock = threading.Lock()
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        self.revisions_dir.mkdir(parents=True, exist_ok=True)

    def _with_lock(self, fn):
        with self._thread_lock:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock_path.open("a+b") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    return fn()
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _append_event_unlocked(self, record: dict[str, Any]) -> None:
        line = (json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        with self.events_path.open("ab") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())

    def snapshot_workspace(self, workspace: Path, *, reason: str = "manual", meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Snapshot workspace text/code files without following symlinks and return revision metadata."""
        ws = Path(workspace).resolve()
        if not ws.is_dir():
            raise FileNotFoundError(f"Workspace directory not found: {ws}")

        def _do() -> dict[str, Any]:
            files_map: dict[str, str] = {}
            skipped_symlinks: list[str] = []
            skipped_large: list[str] = []

            for dirpath, dirnames, filenames in os.walk(ws, followlinks=False):
                # Prune excluded and symlinked directories in place
                kept_dirs = []
                for dname in sorted(dirnames):
                    full_d = Path(dirpath) / dname
                    if dname in EXCLUDED_DIRS:
                        continue
                    if full_d.is_symlink():
                        skipped_symlinks.append(full_d.relative_to(ws).as_posix())
                        continue
                    kept_dirs.append(dname)
                dirnames[:] = kept_dirs

                for fname in sorted(filenames):
                    full_f = Path(dirpath) / fname
                    rel = full_f.relative_to(ws).as_posix()
                    if full_f.is_symlink():
                        skipped_symlinks.append(rel)
                        continue
                    if full_f.suffix.lower() in EXCLUDED_SUFFIXES:
                        continue
                    try:
                        st = full_f.lstat()
                    except OSError:
                        continue
                    if not os.path.isfile(full_f):
                        continue
                    if st.st_size > MAX_SNAPSHOT_FILE_BYTES:
                        skipped_large.append(rel)
                        continue
                    raw = full_f.read_bytes()
                    blob_sha = hashlib.sha256(raw).hexdigest()
                    blob_path = self.objects_dir / blob_sha
                    if not blob_path.exists():
                        _atomic_write_bytes(blob_path, raw)
                        blob_path.chmod(0o444)
                    files_map[rel] = blob_sha

            canonical = json.dumps(files_map, sort_keys=True, separators=(",", ":")).encode("utf-8")
            rev_sha = hashlib.sha256(canonical).hexdigest()
            rev_record = {
                "revision": rev_sha,
                "timestamp": _utc_now(),
                "reason": reason,
                "workspace": str(ws),
                "file_count": len(files_map),
                "files": files_map,
                "skipped_symlinks": skipped_symlinks,
                "skipped_large": skipped_large,
                "meta": meta or {},
            }
            rev_path = self.revisions_dir / f"{rev_sha}.json"
            if not rev_path.exists():
                _atomic_write_bytes(rev_path, (json.dumps(rev_record, indent=2, sort_keys=True) + "\n").encode("utf-8"))
                rev_path.chmod(0o444)
            _atomic_write_bytes(
                self.latest_path,
                (json.dumps({"revision": rev_sha, "timestamp": rev_record["timestamp"], "reason": reason}, indent=2) + "\n").encode("utf-8"),
            )
            self._append_event_unlocked(
                {
                    "event": "snapshot",
                    "timestamp": rev_record["timestamp"],
                    "revision": rev_sha,
                    "reason": reason,
                    "file_count": len(files_map),
                    "skipped_symlinks": skipped_symlinks,
                    "meta": meta or {},
                }
            )
            return rev_record

        return self._with_lock(_do)

    def record_event(
        self,
        event_type: str,
        payload: dict[str, Any],
        *,
        workspace: Path | None = None,
        snapshot: bool = False,
    ) -> dict[str, Any]:
        """Record an audit lifecycle event, optionally snapshotting the workspace atomically."""
        rev_info = None
        if snapshot and workspace is not None and Path(workspace).is_dir():
            rev_info = self.snapshot_workspace(workspace, reason=event_type)

        def _do() -> dict[str, Any]:
            rec = {
                "event": event_type,
                "timestamp": _utc_now(),
                "revision": rev_info["revision"] if rev_info else self.latest_revision_unlocked(),
                "payload": payload,
            }
            self._append_event_unlocked(rec)
            return rec

        return self._with_lock(_do)

    def latest_revision_unlocked(self) -> str | None:
        if not self.latest_path.is_file():
            return None
        try:
            data = json.loads(self.latest_path.read_text(encoding="utf-8"))
            return str(data.get("revision")) if data.get("revision") else None
        except Exception:
            return None

    def latest_revision(self) -> str | None:
        return self._with_lock(self.latest_revision_unlocked)

    def has_revision(self, revision: str) -> bool:
        if not revision or "/" in revision or "\\" in revision:
            return False
        return (self.revisions_dir / f"{revision}.json").is_file()


class AuditUnixServer(JsonLineUnixServer):
    def __init__(self, socket_path: Path, store: AuditStore, *, default_workspace: Path) -> None:
        self.store = store
        self.default_workspace = Path(default_workspace).resolve()
        super().__init__(socket_path, max_line_bytes=1024 * 1024)

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op")
        if op == "snapshot":
            ws = Path(req.get("workspace") or self.default_workspace)
            res = self.store.snapshot_workspace(ws, reason=str(req.get("reason", "rpc")), meta=req.get("meta"))
            return {"ok": True, "revision": res["revision"], "file_count": res["file_count"]}
        if op == "record_event":
            ws_raw = req.get("workspace")
            ws = Path(ws_raw) if ws_raw else self.default_workspace
            rec = self.store.record_event(
                str(req.get("event_type", "hook")),
                dict(req.get("payload") or {}),
                workspace=ws,
                snapshot=bool(req.get("snapshot", False)),
            )
            return {"ok": True, "revision": rec["revision"], "timestamp": rec["timestamp"]}
        if op == "latest_revision":
            return {"ok": True, "revision": self.store.latest_revision()}
        return {"ok": False, "error": f"Unknown op: {op!r}"}
