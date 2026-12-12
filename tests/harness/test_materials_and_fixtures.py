"""Tests for H5 sanitization, train-only overlays, public doc pinning, and zero-cost fixtures."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from poliact_harness.fixtures import generate_protocol_fixtures
from poliact_harness.materials import (
    FORBIDDEN_H5_TOKENS,
    build_original_train_overlay,
    compute_source_fingerprint,
    load_training_episodes,
    pin_public_docs,
    sanitize_plus_h5,
    verify_h5_clean,
)


def _create_raw_plus_h5(path: Path, *, inject_extra_forbidden: bool = False) -> None:
    with h5py.File(path, "w") as f:
        f.attrs["benchmark"] = "robomme_plus"
        ep = f.create_group("episode_0")
        setup = ep.create_group("setup")
        setup.create_dataset("seed", data=np.int64(101))
        setup.create_dataset(
            "episode_metadata",
            data=json.dumps({"scene_parameters": {"hole_width_m": 0.01}, "oracle_policy_step": 120}),
        )
        obs = ep.create_group("obs")
        obs.create_dataset("front_rgb", data=np.zeros((2, 8, 8, 3), dtype=np.uint8))
        obs.create_dataset("front_depth", data=np.full((2, 8, 8), 500, dtype=np.uint16))
        if inject_extra_forbidden:
            ep.attrs["oracle_parameters"] = "leak"


def test_sanitize_plus_h5_strips_metadata_and_locks_readonly(tmp_path: Path) -> None:
    raw = tmp_path / "raw.h5"
    dst = tmp_path / "sanitized" / "record_dataset_BinFill.h5"
    _create_raw_plus_h5(raw)

    report = sanitize_plus_h5(raw, dst)
    assert dst.is_file()
    assert not dst.samefile(raw)
    assert (dst.stat().st_mode & 0o777) == 0o444
    assert report["episodes"] == 1
    assert report["raw_sha256"] != report["sha256"]

    with h5py.File(dst, "r") as f:
        assert "episode_metadata" not in f["episode_0/setup"]
        assert int(f["episode_0/setup/seed"][()]) == 101
        assert f["episode_0/obs/front_rgb"].shape == (2, 8, 8, 3)

    clean = verify_h5_clean(dst)
    assert clean["sha256"] == report["sha256"]


@pytest.mark.parametrize("token", FORBIDDEN_H5_TOKENS)
def test_verify_h5_clean_catches_every_forbidden_token(tmp_path: Path, token: str) -> None:
    bad = tmp_path / f"bad_{token}.h5"
    with h5py.File(bad, "w") as f:
        grp = f.create_group("episode_0")
        grp.attrs["note"] = f"contains {token} value"
    with pytest.raises(ValueError, match="Forbidden metadata token"):
        verify_h5_clean(bad)


def test_sanitize_plus_h5_rejects_extra_forbidden_attr(tmp_path: Path) -> None:
    raw = tmp_path / "raw_bad.h5"
    dst = tmp_path / "out.h5"
    _create_raw_plus_h5(raw, inject_extra_forbidden=True)
    with pytest.raises(ValueError, match="Forbidden metadata token"):
        sanitize_plus_h5(raw, dst)
    assert not dst.exists()


def test_training_metadata_detects_train_test_overlap(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    train_dir = bench / "src" / "robomme_plus" / "env_metadata" / "train"
    test_dir = bench / "src" / "robomme_plus" / "env_metadata" / "test"
    train_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    (train_dir / "record_dataset_BinFill_metadata.json").write_text(
        json.dumps({"episodes": [{"seed": 11}, {"seed": 22}, {"seed": 33}]}),
        encoding="utf-8",
    )
    (test_dir / "record_dataset_BinFill_metadata.json").write_text(
        json.dumps({"episodes": [{"seed": 99}, {"seed": 22}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap"):
        load_training_episodes(bench, tasks=["BinFill"], verify_test_disjoint=True)

    # Fix overlap -> succeeds
    (test_dir / "record_dataset_BinFill_metadata.json").write_text(
        json.dumps({"episodes": [{"seed": 99}, {"seed": 100}]}),
        encoding="utf-8",
    )
    eps = load_training_episodes(bench, tasks=["BinFill"], verify_test_disjoint=True)
    assert [e["seed"] for e in eps["BinFill"]] == [11, 22, 33]


def test_original_overlay_omits_test_and_patches_resolver(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    robomme = bench / "src" / "robomme"
    (robomme / "env_record_wrapper").mkdir(parents=True)
    (robomme / "env_metadata" / "train").mkdir(parents=True)
    (robomme / "env_metadata" / "test").mkdir(parents=True)
    (robomme / "__init__.py").write_text("", encoding="utf-8")
    (robomme / "env_metadata" / "train" / "train.json").write_text("{}", encoding="utf-8")
    (robomme / "env_metadata" / "test" / "test.json").write_text("{}", encoding="utf-8")
    (robomme / "env_record_wrapper" / "episode_config_resolver.py").write_text(
        'def resolve_episode_config(task, dataset: str = "test", override_metadata_path=None):\n    return dataset\n',
        encoding="utf-8",
    )

    info = build_original_train_overlay(bench, tmp_path / "overlay")
    assert info["resolver_patched"] is True
    assert not (tmp_path / "overlay" / "robomme" / "env_metadata" / "test").exists()
    assert (tmp_path / "overlay" / "robomme" / "env_metadata" / "train" / "train.json").is_file()

    ns: dict = {}
    code = (tmp_path / "overlay" / "robomme" / "env_record_wrapper" / "episode_config_resolver.py").read_text(encoding="utf-8")
    exec(compile(code, "resolver.py", "exec"), ns)
    assert ns["resolve_episode_config"]("BinFill") == "train"
    with pytest.raises(PermissionError):
        ns["resolve_episode_config"]("BinFill", dataset="test")
    with pytest.raises(PermissionError):
        ns["resolve_episode_config"]("BinFill", dataset="train", override_metadata_path="/tmp/x.json")


def test_pin_public_docs_source_fingerprint_and_fixtures(tmp_path: Path) -> None:
    bench = tmp_path / "bench"
    (bench / "src" / "robomme_plus").mkdir(parents=True)
    (bench / "src" / "robomme_plus" / "README.md").write_text("# Public README\n", encoding="utf-8")
    (bench / "src" / "robomme_plus" / "env.py").write_text("X = 1\n", encoding="utf-8")

    fp = compute_source_fingerprint(bench / "src" / "robomme_plus")
    assert fp["file_count"] == 1
    assert "env.py" in fp["files"]

    manifest = pin_public_docs(bench, tmp_path / "docs")
    assert "src__robomme_plus__README.md" in manifest
    assert ((tmp_path / "docs" / "src__robomme_plus__README.md").stat().st_mode & 0o777) == 0o444

    fx = generate_protocol_fixtures(tmp_path / "fixtures")
    assert "reset_packet.json" in fx
    assert "sample_frame.npz" in fx
    with np.load(tmp_path / "fixtures" / "sample_frame.npz") as data:
        assert data["front_rgb"].shape == (32, 32, 3)
