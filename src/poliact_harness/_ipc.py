"""Shared low-level host IPC, atomic write, and UTC timestamp utilities for poliact_harness."""
from __future__ import annotations

from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import socket
import socketserver
import threading
import time
from typing import Any, Callable


def utc_now() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write and fsync bytes to *path* via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


class _JsonLineHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        server: JsonLineUnixServer = self.server  # type: ignore[assignment]
        raw = self.rfile.readline(server.max_line_bytes)
        if not raw:
            return
        try:
            req = json.loads(raw.decode("utf-8"))
            reply = server.handle_request(req)
        except Exception as exc:
            reply = {"ok": False, "error_type": type(exc).__name__, "error": str(exc)}
        self.wfile.write((json.dumps(reply) + "\n").encode("utf-8"))
        self.wfile.flush()


class JsonLineUnixServer(socketserver.ThreadingUnixStreamServer):
    """Reusable multi-threaded Unix domain socket server speaking newline-delimited JSON."""

    allow_reuse_address = True
    request_queue_size = 256

    def __init__(
        self,
        socket_path: Path,
        *,
        handler_cls: type[socketserver.BaseRequestHandler] = _JsonLineHandler,
        max_line_bytes: int = 4 * 1024 * 1024,
        chmod_mode: int = 0o666,
    ) -> None:
        self.socket_path = Path(socket_path)
        self.max_line_bytes = int(max_line_bytes)
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            self.socket_path.unlink()
        super().__init__(str(self.socket_path), handler_cls)
        os.chmod(self.socket_path, chmod_mode)

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Override in subclasses using the default JSON-line handler."""
        raise NotImplementedError("Subclasses must implement handle_request(req)")

    def on_close(self) -> None:
        """Optional shutdown hook executed before closing the listening socket."""

    def server_close(self) -> None:
        try:
            self.on_close()
        finally:
            super().server_close()
            if self.socket_path.exists():
                try:
                    self.socket_path.unlink()
                except OSError:
                    pass


def unix_json_rpc(
    socket_path: Path | str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 180.0,
    recv_chunk_bytes: int = 65536,
) -> dict[str, Any]:
    """Send one newline-delimited JSON payload over a Unix stream socket and return the JSON reply."""
    raw = (json.dumps(payload) + "\n").encode("utf-8")
    target = str(socket_path)
    timeout = float(timeout_s)
    connect_deadline = time.monotonic() + min(timeout, 15.0)
    backoff = 0.002
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        while True:
            try:
                sock.connect(target)
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK) or time.monotonic() >= connect_deadline:
                    raise
                time.sleep(backoff)
                backoff = min(backoff * 1.5, 0.05)
        sock.sendall(raw)
        chunks: list[bytes] = []
        while True:
            buf = sock.recv(recv_chunk_bytes)
            if not buf:
                break
            chunks.append(buf)
            if b"\n" in buf:
                break
    return json.loads(b"".join(chunks).decode("utf-8"))
