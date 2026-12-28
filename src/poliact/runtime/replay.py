"""Offline RGB-D Observation serialization and sanitized HDF5 demonstration loader."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import Camera, FrameRef, Observation, plain

_H5_CACHE_VERSION = "v2"


def camera_to_world(extrinsic: Any) -> np.ndarray:
    ext = np.asarray(extrinsic, float).reshape(3, 4)
    out = np.eye(4)
    out[:3, :3] = ext[:, :3].T
    out[:3, 3] = -ext[:, :3].T @ ext[:, 3]
    return out


def _text(value: Any) -> str:
    arr = np.asarray(value).reshape(-1)
    x = arr[0] if len(arr) else ""
    return x.decode("utf-8", errors="replace") if isinstance(x, (bytes, np.bytes_)) else str(x)


class H5Episode:
    """Zero-cost reader for sanitized HDF5 RGB-D demonstration recordings."""

    def __init__(self, path: str | Path, episode: int = 0) -> None:
        import h5py

        self.path = Path(path)
        self.episode = int(episode)
        self.file = h5py.File(self.path, "r")
        self.group = self.file[f"episode_{self.episode}"]
        self.indices = sorted(int(k.split("_")[1]) for k in self.group if k.startswith("timestep_"))
        self.setup = self.group["setup"]
        self.goal = _text(self.setup["task_goal"][()]) if "task_goal" in self.setup else ""
        freq = float(np.asarray(self.setup["control_freq"][()]).reshape(-1)[0]) if "control_freq" in self.setup else 20.0
        self.control_dt = 1.0 / max(freq, 1e-6)
        self.id = f"offline:{self.path.name}:{self.episode}"
        self._intrinsics: dict[str, np.ndarray] = {
            k[:-17]: np.asarray(self.setup[k][()], dtype=float).reshape(3, 3)
            for k in self.setup.keys()
            if k.endswith("_camera_intrinsic")
        }

    def __len__(self) -> int:
        return len(self.indices)

    def _phase_of_step(self, step: Any) -> str:
        info = step["info"] if "info" in step else None
        demo = bool(info["is_video_demo"][()]) if (info is not None and "is_video_demo" in info) else False
        return "demonstration" if demo else "execution"

    def frame(self, index: int) -> Observation:
        ts_idx = self.indices[index]
        step = self.group[f"timestep_{ts_idx}"]
        obs = step["obs"]
        info = step["info"] if "info" in step else None
        demo = bool(info["is_video_demo"][()]) if (info is not None and "is_video_demo" in info) else False
        native = int(info["native_control_step"][()]) if (info is not None and "native_control_step" in info) else ts_idx
        cameras: dict[str, Camera] = {}
        cam_names = sorted(k[:-4] for k in obs.keys() if k.endswith("_rgb"))
        for name in cam_names:
            depth_mm = np.maximum(np.asarray(obs[f"{name}_depth"][()], float).squeeze(), 0.0)
            intr = self._intrinsics.get(name)
            if intr is None:
                intr = np.asarray(self.setup[f"{name}_camera_intrinsic"][()], dtype=float).reshape(3, 3)
                self._intrinsics[name] = intr
            cameras[name] = Camera(
                rgb=np.asarray(obs[f"{name}_rgb"][()], dtype=np.uint8),
                depth_m=depth_mm / 1000.0,
                intrinsics=intr.copy(),
                camera_to_world=camera_to_world(obs[f"{name}_camera_extrinsic"][()]),
            )
        ref = FrameRef(
            episode=self.id,
            trial=0,
            phase="demonstration" if demo else "execution",
            index=ts_idx,
            time_s=float(native * self.control_dt),
            step=max(0, native),
            source_index=ts_idx,
        )
        return Observation(
            ref=ref,
            cameras=cameras,
            tcp=np.asarray(obs["eef_state"][()], dtype=float)[:6],
            joints=np.asarray(obs["joint_state"][()], dtype=float)[:7],
            fingers_m=np.asarray(obs["gripper_state"][()], dtype=float).reshape(-1),
            goal=self.goal,
            max_steps=0,
            control_dt=self.control_dt,
        )

    def load_all(self, *, phase: str | None = None, stride: int = 1) -> list[Observation]:
        out: list[Observation] = []
        step_stride = max(1, int(stride))
        for i in range(0, len(self), step_stride):
            if phase is not None:
                ts_idx = self.indices[i]
                if self._phase_of_step(self.group[f"timestep_{ts_idx}"]) != phase:
                    continue
            out.append(self.frame(i))
        return out

    def sampled(self, count: int = 24, *, phase: str | None = None) -> list[Observation]:
        ids = []
        for i, ts_idx in enumerate(self.indices):
            step = self.group[f"timestep_{ts_idx}"]
            p = self._phase_of_step(step)
            if phase is None or p == phase:
                ids.append(i)
        if not ids:
            return []
        choose = np.unique(np.linspace(0, len(ids) - 1, min(int(count), len(ids))).astype(int))
        return [self.frame(ids[int(i)]) for i in choose]

    def close(self) -> None:
        self.file.close()

    def __enter__(self) -> "H5Episode":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _h5_cache_paths(path: Path, episode: int, phase: str | None, stride: int) -> tuple[Path, Path] | None:
    cache_env = os.environ.get("POLIACT_CACHE_DIR", "").strip()
    if not cache_env:
        return None
    try:
        resolved = path.resolve()
        st = resolved.stat()
    except OSError:
        return None
    key_payload = json.dumps(
        [_H5_CACHE_VERSION, str(resolved), st.st_size, st.st_mtime_ns, int(episode), phase, max(1, int(stride))],
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(key_payload).hexdigest()[:24]
    root = Path(cache_env) / "h5_replay"
    return root / f"{digest}.json", root / f"{digest}.bin"


def _read_cached_episode(meta_path: Path, bin_path: Path) -> list[Observation] | None:
    if not (meta_path.is_file() and bin_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("version") != _H5_CACHE_VERSION:
            return None
        size = bin_path.stat().st_size
        buf = bytearray(size)
        with bin_path.open("rb") as fh:
            nread = fh.readinto(buf)
        if nread != size:
            return None
        mv = memoryview(buf)

        def _arr(spec: list[Any]) -> np.ndarray:
            off, shape, dt = spec
            return np.frombuffer(mv, dtype=np.dtype(dt), count=math.prod(shape), offset=int(off)).reshape(shape)

        goal = str(meta["goal"])
        max_steps = int(meta["max_steps"])
        control_dt = float(meta["control_dt"])
        intrinsics_map = {k: np.asarray(v, dtype=np.float64).reshape(3, 3) for k, v in meta["intrinsics"].items()}
        tcps = _arr(meta["tcps"])
        joints = _arr(meta["joints"])
        fingers = _arr(meta["fingers_m"])
        cam_names = list(meta["cam_names"])
        c2ws = {c: _arr(meta["c2ws"][c]) for c in cam_names}
        rgbs = {c: _arr(meta["rgbs"][c]) for c in cam_names}
        deps = {c: _arr(meta["depth_ms"][c]) for c in cam_names}

        out: list[Observation] = []
        for i, ref_dict in enumerate(meta["refs"]):
            cams = {
                cname: Camera(
                    rgb=rgbs[cname][i],
                    depth_m=deps[cname][i],
                    intrinsics=intrinsics_map[cname].copy(),
                    camera_to_world=c2ws[cname][i],
                )
                for cname in cam_names
            }
            out.append(
                Observation(
                    ref=FrameRef(**ref_dict),
                    cameras=cams,
                    tcp=tcps[i],
                    joints=joints[i],
                    fingers_m=fingers[i],
                    goal=goal,
                    max_steps=max_steps,
                    control_dt=control_dt,
                )
            )
        return out
    except Exception:
        return None


def _write_cached_episode(meta_path: Path, bin_path: Path, frames: list[Observation]) -> None:
    if not frames:
        return
    try:
        cam_names = list(frames[0].cameras.keys())
        # Fall back cleanly if camera sets or image dimensions vary across frames
        for obs in frames:
            if list(obs.cameras.keys()) != cam_names:
                return
            for cname in cam_names:
                if obs.cameras[cname].rgb.shape != frames[0].cameras[cname].rgb.shape:
                    return
                if obs.cameras[cname].depth_m.shape != frames[0].cameras[cname].depth_m.shape:
                    return
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        pid = os.getpid()
        tmp_bin = bin_path.with_name(f"{bin_path.name}.tmp.{pid}")
        tmp_meta = meta_path.with_name(f"{meta_path.name}.tmp.{pid}")
        intrinsics_map = {
            cname: np.asarray(frames[0].cameras[cname].intrinsics, dtype=np.float64).tolist()
            for cname in cam_names
        }
        tcps = np.ascontiguousarray(np.stack([obs.tcp for obs in frames], axis=0), dtype=np.float64)
        joints = np.ascontiguousarray(np.stack([obs.joints for obs in frames], axis=0), dtype=np.float64)
        fingers = np.ascontiguousarray(np.stack([obs.fingers_m for obs in frames], axis=0), dtype=np.float64)

        offset = 0

        def _write_arr(fh: Any, arr: np.ndarray) -> list[Any]:
            nonlocal offset
            arr_c = np.ascontiguousarray(arr)
            pad = (-offset) & 7
            if pad:
                fh.write(b"\x00" * pad)
                offset += pad
            raw = memoryview(arr_c).cast("B")
            fh.write(raw)
            spec = [offset, list(arr_c.shape), arr_c.dtype.str]
            offset += len(raw)
            return spec

        c2ws_meta: dict[str, list[Any]] = {}
        rgbs_meta: dict[str, list[Any]] = {}
        deps_meta: dict[str, list[Any]] = {}
        with tmp_bin.open("wb") as fh:
            tcps_spec = _write_arr(fh, tcps)
            joints_spec = _write_arr(fh, joints)
            fingers_spec = _write_arr(fh, fingers)
            for cname in cam_names:
                c2ws_meta[cname] = _write_arr(
                    fh, np.stack([obs.cameras[cname].camera_to_world for obs in frames], axis=0).astype(np.float64, copy=False)
                )
                rgbs_meta[cname] = _write_arr(fh, np.stack([obs.cameras[cname].rgb for obs in frames], axis=0))
                deps_meta[cname] = _write_arr(fh, np.stack([obs.cameras[cname].depth_m for obs in frames], axis=0))

        meta = {
            "version": _H5_CACHE_VERSION,
            "goal": frames[0].goal,
            "max_steps": int(frames[0].max_steps),
            "control_dt": float(frames[0].control_dt),
            "cam_names": cam_names,
            "intrinsics": intrinsics_map,
            "tcps": tcps_spec,
            "joints": joints_spec,
            "fingers_m": fingers_spec,
            "c2ws": c2ws_meta,
            "rgbs": rgbs_meta,
            "depth_ms": deps_meta,
            "refs": [plain(obs.ref) for obs in frames],
        }
        tmp_meta.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp_bin, bin_path)
        os.replace(tmp_meta, meta_path)
    except Exception:
        for p in (bin_path.with_name(f"{bin_path.name}.tmp.{os.getpid()}"), meta_path.with_name(f"{meta_path.name}.tmp.{os.getpid()}")):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def list_h5_episodes(path: str | Path) -> list[int]:
    import h5py

    with h5py.File(Path(path), "r") as handle:
        return sorted(int(k.split("_")[1]) for k in handle.keys() if k.startswith("episode_"))


def load_h5_episode(path: str | Path, episode: int = 0, *, phase: str | None = None, stride: int = 1) -> list[Observation]:
    """Load all (or phase-filtered) calibrated Observation frames from a sanitized H5 episode."""
    h5_path = Path(path)
    cache_paths = _h5_cache_paths(h5_path, episode, phase, stride)
    if cache_paths is not None:
        cached = _read_cached_episode(*cache_paths)
        if cached is not None:
            return cached
    with H5Episode(h5_path, episode=episode) as ep:
        frames = ep.load_all(phase=phase, stride=stride)
    if cache_paths is not None:
        _write_cached_episode(*cache_paths, frames)
    return frames


def save_observation(observation: Observation, path: str | Path) -> None:
    """Serialize an Observation to a non-pickle compressed NPZ container."""
    arrays: dict[str, Any] = {
        "tcp": observation.tcp,
        "joints": observation.joints,
        "fingers_m": observation.fingers_m,
    }
    meta = {
        "ref": plain(observation.ref),
        "goal": observation.goal,
        "max_steps": observation.max_steps,
        "control_dt": observation.control_dt,
        "terminal": observation.terminal,
        "feedback": observation.feedback,
        "extra": plain(observation.extra),
        "cameras": list(observation.cameras),
    }
    arrays["metadata"] = np.array(json.dumps(meta, allow_nan=False))
    for name, cam in observation.cameras.items():
        for field_name in ("rgb", "intrinsics", "camera_to_world"):
            arrays[f"{name}/{field_name}"] = getattr(cam, field_name)
        if cam.has_depth:
            arrays[f"{name}/depth_m"] = cam.depth_m
    np.savez_compressed(path, **arrays)


def load_observation(path: str | Path) -> Observation:
    """Deserialize an Observation written by save_observation."""
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        cams = {
            name: Camera(
                archive[f"{name}/rgb"],
                archive.get(f"{name}/depth_m"),
                archive[f"{name}/intrinsics"],
                archive[f"{name}/camera_to_world"],
            )
            for name in meta.pop("cameras")
        }
        ref = FrameRef(**meta.pop("ref"))
        return Observation(ref, cams, archive["tcp"], archive["joints"], archive["fingers_m"], **meta)
