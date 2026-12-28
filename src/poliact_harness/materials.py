"""Host-side preparation of sanitized demonstrations, train-only overlays, and pinned public docs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from typing import Any, Iterable

import h5py
import numpy as np

from . import TASKS

FORBIDDEN_H5_TOKENS: tuple[str, ...] = (
    "episode_metadata",
    "scene_parameters",
    "tool_poses",
    "oracle_parameters",
    "parameter_ranges",
    "sampling_plan",
    "hole_width_m",
    "oracle_grasp_offset_m",
    "oracle_wrist_visible_grasp",
    "execution_grid_scale",
    "execution_stick_angle_deg",
    "execution_route_layout",
    "motion_workspace",
    "local_adjustments",
    "demonstration_actions",
    "oracle_policy_step",
    "oracle_wall_seconds",
)
_FORBIDDEN_BYTES: tuple[bytes, ...] = tuple(tok.encode("ascii") for tok in FORBIDDEN_H5_TOKENS)

ALLOWED_PUBLIC_DOC_RELPATHS: tuple[str, ...] = (
    "src/robomme_plus/README.md",
    "doc/robomme_plus/agentic_development.md",
    "doc/robomme_plus/plus_training_data_format.md",
    "scripts/plus_eval/benchmark_io/prompts/current/BENCHMARK.md",
    "scripts/plus_eval/benchmark_io/prompts/current/DEMOS.md",
    "scripts/plus_eval/benchmark_io/prompts/current/PUBLIC_RULES.md",
    "scripts/plus_eval/benchmark_io/prompts/current/README.md",
    "scripts/plus_eval/benchmark_io/prompts/current/RUNTIME.md",
    "scripts/plus_eval/benchmark_io/prompts/current/fixtures/README.md",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_identity(path: Path) -> list[int]:
    st = path.stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]


def _check_forbidden_token(value: Any) -> None:
    if isinstance(value, str):
        value = value.encode("utf-8", errors="ignore")
    if isinstance(value, (bytes, np.bytes_)):
        lowered = bytes(value).lower()
        for token in _FORBIDDEN_BYTES:
            if token in lowered:
                raise ValueError(f"Forbidden metadata token {token.decode()!r} detected in HDF5")
        return
    if isinstance(value, (np.ndarray, np.void)):
        if value.dtype.names:
            for field_name in value.dtype.names:
                _check_forbidden_token(field_name)
                _check_forbidden_token(value[field_name])
        elif value.dtype.kind in ("O", "U", "S"):
            for elem in value.flat:
                _check_forbidden_token(elem)
        else:
            _check_forbidden_token(value.tobytes())


def _copy_attrs(src: h5py.HLObject, dst: h5py.HLObject) -> None:
    for key, value in src.attrs.items():
        attr = src.attrs.get_id(key)
        dst.attrs.create(key, value, shape=attr.shape, dtype=attr.dtype)


def _is_episode_setup(path: str) -> bool:
    parts = path.strip("/").split("/")
    return len(parts) == 2 and parts[0].startswith("episode_") and parts[1] == "setup"


def _verify_sanitized_pair(src: h5py.HLObject, dst: h5py.HLObject) -> None:
    """Verify full structural/attribute parity while forbidding hidden tokens and non-hard links."""
    if type(src) is not type(dst) or set(src.attrs) != set(dst.attrs):
        raise ValueError(f"HDF5 object type or attributes changed at {src.name}")
    for key in dst.attrs:
        _check_forbidden_token(key)
        val = dst.attrs[key]
        _check_forbidden_token(val)
        before = src.attrs.get_id(key)
        after = dst.attrs.get_id(key)
        if before.shape != after.shape or before.get_type() != after.get_type():
            raise ValueError(f"HDF5 attribute shape/dtype mismatch at {src.name}/@{key}")
        np.testing.assert_equal(src.attrs[key], val)
    if isinstance(src, h5py.Dataset):
        if src.shape != dst.shape or src.id.get_type() != dst.id.get_type():
            raise ValueError(f"HDF5 dataset shape/dtype mismatch at {src.name}")
        if src.dtype.kind in ("O", "U", "S") or src.dtype.names:
            _check_forbidden_token(dst[()])
        return
    expected = set(src.keys())
    if _is_episode_setup(src.name):
        expected.discard("episode_metadata")
    if set(dst.keys()) != expected:
        raise ValueError(f"HDF5 group members mismatch at {src.name}")
    for name in expected:
        _check_forbidden_token(name)
        link = dst.get(name, getlink=True)
        if not isinstance(link, h5py.HardLink):
            raise ValueError(f"Non-HardLink found in sanitized HDF5: {dst.name}/{name}")
        _verify_sanitized_pair(src[name], dst[name])


def verify_h5_clean(path: Path) -> dict[str, Any]:
    """Read-only verification that an HDF5 file contains zero forbidden metadata or external links."""
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        raise ValueError(f"Sanitized H5 must be a regular file (no symlinks): {target}")

    episodes = 0
    datasets = 0
    groups = 0

    def _scan_group(grp: h5py.Group) -> None:
        nonlocal episodes, datasets, groups
        groups += 1
        for key in grp.attrs:
            _check_forbidden_token(key)
            _check_forbidden_token(grp.attrs[key])
        for name in grp.keys():
            _check_forbidden_token(name)
            link = grp.get(name, getlink=True)
            if not isinstance(link, h5py.HardLink):
                raise ValueError(f"Non-HardLink in HDF5: {grp.name}/{name}")
            child = grp[name]
            if grp.name == "/" and name.startswith("episode_"):
                episodes += 1
            if isinstance(child, h5py.Group):
                _scan_group(child)
            elif isinstance(child, h5py.Dataset):
                datasets += 1
                for akey in child.attrs:
                    _check_forbidden_token(akey)
                    _check_forbidden_token(child.attrs[akey])
                if child.dtype.kind in ("O", "U", "S") or child.dtype.names:
                    _check_forbidden_token(child[()])
            else:
                raise ValueError(f"Unsupported HDF5 object type at {child.name}: {type(child)}")

    with h5py.File(target, "r") as handle:
        _scan_group(handle)

    return {
        "path": str(target),
        "bytes": target.stat().st_size,
        "sha256": sha256_file(target),
        "episodes": episodes,
        "groups": groups,
        "datasets": datasets,
        "mode": oct(target.stat().st_mode & 0o777),
    }


def sanitize_plus_h5(src: Path, dst: Path) -> dict[str, Any]:
    """Atomically write a read-only (0444) sanitized Plus demonstration HDF5 file."""
    src_path = Path(src)
    dst_path = Path(dst)
    if src_path.is_symlink() or not src_path.is_file():
        raise ValueError(f"Raw Plus H5 must be an existing regular file: {src_path}")
    if dst_path.is_symlink():
        raise ValueError(f"Sanitized destination must not be a symlink: {dst_path}")
    if dst_path.exists() and src_path.samefile(dst_path):
        raise ValueError("Source and sanitized destination must be distinct files")

    raw_identity = file_identity(src_path)
    raw_sha = sha256_file(src_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=dst_path.parent) as tmp_dir:
        staged = Path(tmp_dir) / dst_path.name
        with h5py.File(src_path, "r") as raw:
            with h5py.File(staged, "w") as public:
                _copy_attrs(raw, public)
                for name in raw.keys():
                    if not name.startswith("episode_"):
                        raw.copy(name, public)
                        continue
                    episode = raw[name]
                    out_ep = public.create_group(name)
                    _copy_attrs(episode, out_ep)
                    if "setup" in episode:
                        out_setup = out_ep.create_group("setup")
                        _copy_attrs(episode["setup"], out_setup)
                        for field in episode["setup"].keys():
                            if field != "episode_metadata":
                                episode["setup"].copy(field, out_setup)
                    for key in episode.keys():
                        if key != "setup":
                            episode.copy(key, out_ep)
            with h5py.File(staged, "r") as public:
                _verify_sanitized_pair(raw, public)
        staged.chmod(0o444)
        os.replace(staged, dst_path)

    if file_identity(src_path) != raw_identity:
        raise ValueError(f"Raw H5 modified during sanitization: {src_path}")
    report = verify_h5_clean(dst_path)
    report["raw_sha256"] = raw_sha
    report["stat"] = file_identity(dst_path)
    return report


def compute_source_fingerprint(robomme_plus_dir: Path) -> dict[str, Any]:
    """Compute a deterministic SHA-256 fingerprint across all .py/.json files in robomme_plus."""
    root = Path(robomme_plus_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"robomme_plus directory not found: {root}")
    entries: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts:
            continue
        if path.suffix not in (".py", ".json"):
            continue
        rel = path.relative_to(root).as_posix()
        entries[rel] = sha256_file(path)
    canonical = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "source_root": str(root),
        "file_count": len(entries),
        "fingerprint_sha256": hashlib.sha256(canonical).hexdigest(),
        "files": entries,
    }


def _extract_metadata_rows(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("records", "episodes"):
            val = raw.get(key)
            if isinstance(val, list):
                return val
    return []


def load_training_episodes(
    benchmark_root: Path,
    *,
    tasks: Iterable[str] = TASKS,
    verify_test_disjoint: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Load official released training episode metadata for each task (never exposing test seeds)."""
    root = Path(benchmark_root).resolve()
    train_dir = root / "src" / "robomme_plus" / "env_metadata" / "train"
    test_dir = root / "src" / "robomme_plus" / "env_metadata" / "test"
    result: dict[str, list[dict[str, Any]]] = {}

    for task in tasks:
        meta_path = train_dir / f"record_dataset_{task}_metadata.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing official train metadata: {meta_path}")
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        episodes_raw = _extract_metadata_rows(raw)
        if not episodes_raw:
            raise ValueError(f"Invalid train metadata format for {task}: {meta_path}")
        task_rows: list[dict[str, Any]] = []
        train_seeds: set[int] = set()
        for idx, row in enumerate(episodes_raw):
            seed = int(row["seed"]) if isinstance(row, dict) and "seed" in row else int(row)
            train_seeds.add(seed)
            ep_num = int(row["episode"]) if isinstance(row, dict) and "episode" in row else idx
            entry = {
                "episode": ep_num,
                "seed": seed,
            }
            if isinstance(row, dict):
                for public_key in ("difficulty", "variant", "max_steps", "control_freq", "suite"):
                    if public_key in row:
                        entry[public_key] = row[public_key]
            task_rows.append(entry)

        if verify_test_disjoint:
            test_path = test_dir / f"record_dataset_{task}_metadata.json"
            if test_path.is_file():
                test_raw = json.loads(test_path.read_text(encoding="utf-8"))
                test_eps = _extract_metadata_rows(test_raw)
                test_seeds = {
                    int(r["seed"]) if isinstance(r, dict) and "seed" in r else int(r)
                    for r in test_eps
                }
                overlap = train_seeds & test_seeds
                if overlap:
                    raise ValueError(f"Train/test seed overlap detected for {task}: {sorted(overlap)}")
        result[task] = task_rows
    return result


def pin_public_docs(
    benchmark_root: Path,
    dst_dir: Path,
    *,
    extra_docs: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Copy and SHA-256 pin strictly allowed public documentation files as 0444."""
    bench = Path(benchmark_root).resolve()
    out_dir = Path(dst_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict[str, Any]] = {}

    for rel in ALLOWED_PUBLIC_DOC_RELPATHS:
        src = bench / rel
        if not src.is_file():
            continue
        flat_name = rel.replace("/", "__")
        target = out_dir / flat_name
        if target.exists():
            target.chmod(0o644)
        shutil.copyfile(src, target)
        target.chmod(0o444)
        manifest[flat_name] = {
            "source_relpath": rel,
            "sha256": sha256_file(target),
            "bytes": target.stat().st_size,
        }

    for alias, src_path in (extra_docs or {}).items():
        src = Path(src_path).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Extra public doc not found: {src}")
        safe_name = alias.replace("/", "__")
        target = out_dir / safe_name
        if target.exists():
            target.chmod(0o644)
        shutil.copyfile(src, target)
        target.chmod(0o444)
        manifest[safe_name] = {
            "source_relpath": alias,
            "sha256": sha256_file(target),
            "bytes": target.stat().st_size,
        }

    manifest_path = out_dir / "docs_manifest.json"
    if manifest_path.exists():
        manifest_path.chmod(0o644)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path.chmod(0o444)
    return manifest


def build_original_train_overlay(benchmark_root: Path, dst_dir: Path) -> dict[str, Any]:
    """Build a train-only copy of original `robomme` omitting all test/val/ood_test metadata."""
    src_robomme = Path(benchmark_root).resolve() / "src" / "robomme"
    if not src_robomme.is_dir():
        raise FileNotFoundError(f"Original robomme source not found: {src_robomme}")

    out_root = Path(dst_dir)
    out_pkg = out_root / "robomme"
    if out_pkg.exists():
        shutil.rmtree(out_pkg)
    out_pkg.mkdir(parents=True, exist_ok=True)

    keep_items = (
        "__init__.py",
        "logging_utils.py",
        "env_record_wrapper",
        "robomme_env",
        "env_metadata/train",
    )
    copied_files = 0
    for rel in keep_items:
        src = src_robomme / rel
        if not src.exists():
            continue
        dst = out_pkg / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            copied_files += 1
        else:
            for item in sorted(src.rglob("*")):
                if "__pycache__" in item.parts or not item.is_file():
                    continue
                target = dst / item.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(item, target)
                copied_files += 1

    # Patch episode_config_resolver.py to enforce train-only access and forbid override metadata
    resolver = out_pkg / "env_record_wrapper" / "episode_config_resolver.py"
    patched = False
    if resolver.is_file():
        original_text = resolver.read_text(encoding="utf-8")
        guard_snippet = (
            "\n# Train-only sandbox restriction enforced by poliact_harness.materials\n"
            "_ALLOWED_DATASETS = frozenset({'train'})\n"
        )
        updated = original_text
        if "_ALLOWED_DATASETS" not in updated:
            updated = guard_snippet + updated
        updated = re.sub(
            r'dataset\s*:\s*str\s*=\s*["\']test["\']',
            'dataset: str = "train"',
            updated,
        )
        updated = re.sub(
            r"(def\s+resolve_episode_config\s*\([^)]*\)\s*(?:->[^:]+)?:)",
            r"\1\n    if dataset not in _ALLOWED_DATASETS:\n"
            r"        raise PermissionError(f'Dataset {dataset!r} is disabled in train-only overlay')\n"
            r"    if locals().get('override_metadata_path') is not None:\n"
            r"        raise PermissionError('override_metadata_path is disabled in train-only overlay')",
            updated,
            count=1,
        )
        resolver.write_text(updated, encoding="utf-8")
        patched = True

    return {
        "overlay_root": str(out_pkg),
        "copied_files": copied_files,
        "resolver_patched": patched,
        "resolver_sha256": sha256_file(resolver) if resolver.is_file() else None,
    }
