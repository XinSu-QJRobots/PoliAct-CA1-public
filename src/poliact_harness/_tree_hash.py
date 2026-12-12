"""Canonical directory-tree fingerprints shared by policy audits and study freezes."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .materials import sha256_file

EXCLUDED_TREE_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".pytest_cache", ".git", ".venv", "venv", ".mypy_cache", ".ruff_cache"}
)


class FreezeIntegrityError(RuntimeError):
    """Raised when a frozen policy, framework, dependency, or post-freeze dev count fails verification."""


def hash_directory_tree(root_dir: Path, *, allow_empty: bool = False) -> dict[str, Any]:
    """Deterministically hash all files in a directory tree while rejecting symlinks."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found for hashing: {root}")
    entries: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        kept: list[str] = []
        for d in sorted(dirnames):
            full_d = Path(dirpath) / d
            if d in EXCLUDED_TREE_DIRS:
                continue
            if full_d.is_symlink():
                raise FreezeIntegrityError(f"Symlink directory forbidden in frozen tree: {full_d}")
            kept.append(d)
        dirnames[:] = kept
        for fname in sorted(filenames):
            if fname == ".DS_Store" or fname.endswith((".pyc", ".pyo")):
                continue
            full_f = Path(dirpath) / fname
            if full_f.is_symlink():
                raise FreezeIntegrityError(f"Symlink file forbidden in frozen tree: {full_f}")
            rel = full_f.relative_to(root).as_posix()
            entries[rel] = sha256_file(full_f)
    if not entries and not allow_empty:
        raise FreezeIntegrityError(f"Refusing to freeze empty directory: {root}")
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "file_count": len(entries),
        "tree_sha256": hashlib.sha256(canonical).hexdigest(),
        "files": entries,
    }
