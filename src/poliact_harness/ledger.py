"""Transactional SQLite rollout ledger compatible with RoboMME-Plus Check 2 auditing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Sequence

from .materials import file_identity
from .robomemarena.tasks import TASK_METADATA, TRAIN_SEEDS, assert_train_seed

VALID_SETTINGS: dict[str, str] = {
    "zero-shot": "zero-shot",
    "demo-only": "demo-only",
    "interaction-only": "interaction-only",
    "hybrid": "demo&interaction",
    "demo&interaction": "demo&interaction",
}


class BudgetExhausted(RuntimeError):
    """Raised when a task has reached its configured Plus simulator rollout budget."""


class StudyFrozenError(PermissionError):
    """Raised when attempting a development rollout after the study has been frozen for evaluation."""


class LedgerIntegrityError(RuntimeError):
    """Raised when the rollout ledger config, binding, or database identity fails verification."""


@dataclass(frozen=True)
class ReservedAttempt:
    attempt_id: int
    task: str
    episode: int
    seed: int
    selection: str
    policy_revision: str
    attempt_dir: Path
    started_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "task": self.task,
            "episode": self.episode,
            "seed": self.seed,
            "selection": self.selection,
            "policy_revision": self.policy_revision,
            "attempt_dir": str(self.attempt_dir),
            "started_at": self.started_at,
        }


from ._ipc import utc_now as _utc_now


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _connect(db_path: Path, *, read_only: bool = False) -> sqlite3.Connection:
    if read_only:
        uri = f"file:{db_path}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=60.0)
    else:
        conn = sqlite3.connect(str(db_path), timeout=60.0, isolation_level=None)
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    return conn


class RolloutLedger:
    """Single authoritative SQLite ledger per RoboMME-Plus study."""

    ACCOUNTING_VERSION = 2

    def __init__(self, study_root: Path) -> None:
        self.root = Path(study_root).resolve()
        self.db_path = self.root / "attempts.sqlite3"
        self.study_json_path = self.root / "study.json"
        self.source_json_path = self.root / "benchmark_source.json"
        self.binding_json_path = self.root / "ledger_binding.json"
        self.rollouts_root = self.root / "rollouts"
        self.evaluation_dir = self.root / "evaluation"

    @classmethod
    def initialize(
        cls,
        study_root: Path,
        *,
        method: str,
        setting: str,
        budget: int,
        training_episodes: dict[str, list[dict[str, Any]]] | None = None,
        source_fingerprint: dict[str, Any],
        benchmark: str = "robomme",
        tasks: Sequence[str] | None = None,
    ) -> "RolloutLedger":
        norm_setting = VALID_SETTINGS.get(setting.strip().lower())
        if norm_setting is None:
            raise ValueError(f"Unsupported setting: {setting!r}")
        if norm_setting in ("zero-shot", "demo-only") and budget != 0:
            raise ValueError(f"Setting {norm_setting!r} requires budget == 0, got {budget}")
        if benchmark == "robomemarena":
            if not 0 <= budget <= 50:
                raise ValueError("RoboMemArena per-task budget must be in [0, 50]")
            names = list(tasks if tasks is not None else (training_episodes or TASK_METADATA))
            if not names or len(set(names)) != len(names) or not set(names) <= TASK_METADATA.keys():
                raise ValueError("Expected unique, supported RoboMemArena tasks")
            if training_episodes is None:
                training_episodes = {name: [{"episode": i, "seed": seed} for i, seed in enumerate(TRAIN_SEEDS)]
                                     for name in names}
            if set(training_episodes) != set(names):
                raise ValueError("Task set does not match training_episodes")
            for eps in training_episodes.values():
                seeds = [assert_train_seed(ep["seed"]) for ep in eps]
                if (not eps or len(set(seeds)) != len(eps)
                        or any(ep["episode"] != i for i, ep in enumerate(eps))):
                    raise ValueError("Expected consecutive episode indices and unique training seeds")
        elif benchmark == "robomme":
            if budget < 0 or budget > 10:
                raise ValueError(f"RoboMME-Plus per-task budget must be in [0, 10], got {budget}")
            if training_episodes is None:
                raise ValueError("RoboMME requires training_episodes")
        else:
            raise ValueError(f"Unsupported benchmark: {benchmark!r}")

        ledger = cls(study_root)
        if ledger.db_path.exists() or ledger.binding_json_path.exists():
            raise FileExistsError(f"Study ledger already exists at {ledger.root}; never reset an active ledger")

        ledger.root.mkdir(parents=True, exist_ok=True)
        ledger.rollouts_root.mkdir(parents=True, exist_ok=True)

        config_payload = {
            **({"benchmark": benchmark} if benchmark == "robomemarena" else {}),
            "method": method,
            "setting": norm_setting,
            "budget": int(budget),
            "accounting_version": cls.ACCOUNTING_VERSION,
            "created_at": _utc_now(),
        }
        study_payload = {
            **config_payload,
            "source_fingerprint_sha256": source_fingerprint["fingerprint_sha256"],
            "tasks": sorted(training_episodes.keys()),
            "training_episodes": training_episodes,
        }

        conn = _connect(ledger.db_path, read_only=False)
        try:
            conn.execute("BEGIN IMMEDIATE")
            for ddl in (
                """
                CREATE TABLE config (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    json TEXT NOT NULL
                )
                """,
                """
                CREATE TABLE attempts (
                    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task TEXT NOT NULL,
                    episode INTEGER NOT NULL,
                    seed INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    outcome TEXT,
                    error TEXT
                )
                """,
                """
                CREATE TABLE attempt_provenance (
                    attempt_id INTEGER PRIMARY KEY,
                    selection TEXT NOT NULL,
                    policy_revision TEXT NOT NULL,
                    FOREIGN KEY (attempt_id) REFERENCES attempts(attempt_id)
                )
                """,
                """
                CREATE TABLE auto_cursor (
                    task TEXT PRIMARY KEY,
                    next_episode INTEGER NOT NULL
                )
                """,
                "CREATE INDEX idx_attempts_task ON attempts(task)",
            ):
                conn.execute(ddl)
            conn.execute("INSERT INTO config (id, json) VALUES (1, ?)", (_canonical_json(config_payload),))
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        ledger.study_json_path.write_text(json.dumps(study_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        ledger.source_json_path.write_text(json.dumps(source_fingerprint, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        st = ledger.db_path.stat()
        binding = {
            "db_path": str(ledger.db_path),
            "st_dev": st.st_dev,
            "st_ino": st.st_ino,
            "config_sha256": hashlib.sha256(_canonical_json(config_payload).encode("utf-8")).hexdigest(),
            "source_fingerprint_sha256": source_fingerprint["fingerprint_sha256"],
        }
        ledger.binding_json_path.write_text(json.dumps(binding, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return ledger

    def _load_study(self) -> dict[str, Any]:
        if not self.study_json_path.is_file():
            raise LedgerIntegrityError(f"Missing study.json at {self.study_json_path}")
        return json.loads(self.study_json_path.read_text(encoding="utf-8"))

    def is_frozen(self) -> bool:
        return (self.evaluation_dir / "frozen_evaluation.json").is_file()

    def verify_binding(self) -> dict[str, Any]:
        if not self.db_path.is_file() or self.db_path.is_symlink():
            raise LedgerIntegrityError(f"Ledger DB missing or symlinked: {self.db_path}")
        if not self.binding_json_path.is_file():
            raise LedgerIntegrityError(f"Missing ledger_binding.json at {self.binding_json_path}")
        binding = json.loads(self.binding_json_path.read_text(encoding="utf-8"))
        st = self.db_path.stat()
        if st.st_dev != binding["st_dev"] or st.st_ino != binding["st_ino"]:
            raise LedgerIntegrityError("Ledger SQLite device/inode mismatch — possible ledger swap")
        conn = _connect(self.db_path, read_only=True)
        try:
            row = conn.execute("SELECT json FROM config WHERE id = 1").fetchone()
            if row is None:
                raise LedgerIntegrityError("Ledger config row missing")
            cfg_sha = hashlib.sha256(row["json"].encode("utf-8")).hexdigest()
            if cfg_sha != binding["config_sha256"]:
                raise LedgerIntegrityError("Ledger config row hash mismatch")
            return json.loads(row["json"])
        finally:
            conn.close()

    def status(self, task: str) -> dict[str, Any]:
        cfg = self.verify_binding()
        study = self._load_study()
        if task not in study["training_episodes"]:
            raise KeyError(f"Unknown task {task!r} in study")
        eps = study["training_episodes"][task]
        conn = _connect(self.db_path, read_only=True)
        try:
            rows = conn.execute(
                """
                SELECT a.attempt_id, a.task, a.episode, a.seed, a.started_at, a.ended_at,
                       a.outcome, a.error, p.selection, p.policy_revision
                FROM attempts a
                JOIN attempt_provenance p ON p.attempt_id = a.attempt_id
                WHERE a.task = ?
                ORDER BY a.attempt_id ASC
                """,
                (task,),
            ).fetchall()
            attempts = []
            for r in rows:
                attempts.append(
                    {
                        "attempt_id": r["attempt_id"],
                        "episode": r["episode"],
                        "seed": r["seed"],
                        "started_at": r["started_at"],
                        "ended_at": r["ended_at"],
                        "outcome": json.loads(r["outcome"]) if r["outcome"] else None,
                        "error": r["error"],
                        "selection": r["selection"],
                        "policy_revision": r["policy_revision"],
                    }
                )
        finally:
            conn.close()
        budget = int(cfg["budget"])
        used = len(attempts)
        return {
            "task": task,
            "benchmark": cfg.get("benchmark", "robomme"),
            "instance_ids": [int(e["episode"]) for e in eps],
            "method": cfg["method"],
            "setting": cfg["setting"],
            "budget": budget,
            "used": used,
            "remaining": max(0, budget - used),
            "frozen": self.is_frozen(),
            "training_episodes": eps,
            "training_seeds": [int(e["seed"]) for e in eps],
            "attempts": attempts,
        }

    def total_attempts(self) -> int:
        self.verify_binding()
        conn = _connect(self.db_path, read_only=True)
        try:
            row = conn.execute("SELECT COUNT(*) AS n FROM attempts").fetchone()
            return int(row["n"])
        finally:
            conn.close()

    def reserve(
        self,
        task: str,
        *,
        policy_revision: str,
        seed: int | None = None,
        episode: int | None = None,
    ) -> ReservedAttempt:
        """Transactionally reserve one Plus training start BEFORE simulator construction."""
        if self.is_frozen():
            raise StudyFrozenError(f"Study {self.root} is frozen; no further training starts are allowed")
        rev = str(policy_revision or "").strip()
        if not rev:
            raise ValueError("Non-empty policy_revision is required before reserving a rollout")
        if seed is not None and episode is not None:
            raise ValueError("Pass at most one of seed= or episode=, not both")

        cfg = self.verify_binding()
        study = self._load_study()
        if task not in study["training_episodes"]:
            raise KeyError(f"Unknown task {task!r}")
        valid_eps: list[dict[str, Any]] = study["training_episodes"][task]
        arena = cfg.get("benchmark") == "robomemarena"
        if arena:
            if task not in TASK_METADATA:
                raise KeyError(task)
            if seed is not None:
                assert_train_seed(seed)
        budget = int(cfg["budget"])

        conn = _connect(self.db_path, read_only=False)
        try:
            conn.execute("BEGIN IMMEDIATE")
            if self.is_frozen():
                conn.execute("ROLLBACK")
                raise StudyFrozenError(f"Study {self.root} is frozen")

            count = int(conn.execute("SELECT COUNT(*) FROM attempts WHERE task = ?", (task,)).fetchone()[0])
            if count >= budget:
                conn.execute("ROLLBACK")
                raise BudgetExhausted(f"Task {task} exhausted budget ({count}/{budget})")

            if episode is not None:
                ep_idx = int(episode)
                if not 0 <= ep_idx < len(valid_eps):
                    conn.execute("ROLLBACK")
                    raise ValueError(f"Invalid training episode index {ep_idx} for {task}")
                chosen = valid_eps[ep_idx]
                selection = "explicit_episode"
            elif seed is not None:
                matches = [e for e in valid_eps if int(e["seed"]) == int(seed)]
                if not matches:
                    conn.execute("ROLLBACK")
                    raise ValueError(f"Seed {seed} is not a released training seed for {task}")
                chosen = matches[0]
                selection = "explicit_seed"
            else:
                cur_row = conn.execute(
                    "SELECT next_episode FROM auto_cursor WHERE task = ?", (task,)
                ).fetchone()
                ep_idx = int(cur_row["next_episode"]) % len(valid_eps) if cur_row else 0
                chosen = valid_eps[ep_idx]
                next_idx = (ep_idx + 1) % len(valid_eps)
                conn.execute(
                    "INSERT INTO auto_cursor (task, next_episode) VALUES (?, ?) "
                    "ON CONFLICT(task) DO UPDATE SET next_episode = excluded.next_episode",
                    (task, next_idx),
                )
                selection = "auto_cursor"

            if arena:
                assert_train_seed(chosen["seed"])
            started_at = _utc_now()
            cur = conn.execute(
                "INSERT INTO attempts (task, episode, seed, started_at) VALUES (?, ?, ?, ?)",
                (task, int(chosen["episode"]), int(chosen["seed"]), started_at),
            )
            attempt_id = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO attempt_provenance (attempt_id, selection, policy_revision) VALUES (?, ?, ?)",
                (attempt_id, selection, rev),
            )
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        attempt_dir = self.rollouts_root / task / f"attempt_{attempt_id:04d}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        reserved = ReservedAttempt(
            attempt_id=attempt_id,
            task=task,
            episode=int(chosen["episode"]),
            seed=int(chosen["seed"]),
            selection=selection,
            policy_revision=rev,
            attempt_dir=attempt_dir,
            started_at=started_at,
        )
        (attempt_dir / "attempt.json").write_text(
            json.dumps(reserved.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return reserved

    def finish(
        self,
        attempt_id: int,
        *,
        outcome: dict[str, Any],
        error: str | None = None,
    ) -> dict[str, Any]:
        """Record terminal outcome for a previously reserved attempt and write outcome.json."""
        ended_at = _utc_now()
        payload = {
            "attempt_id": int(attempt_id),
            "ended_at": ended_at,
            "error": error,
            **outcome,
        }
        conn = _connect(self.db_path, read_only=False)
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT task, episode, seed FROM attempts WHERE attempt_id = ?",
                (int(attempt_id),),
            ).fetchone()
            if row is None:
                conn.execute("ROLLBACK")
                raise KeyError(f"Unknown attempt_id: {attempt_id}")
            conn.execute(
                "UPDATE attempts SET ended_at = ?, outcome = ?, error = ? WHERE attempt_id = ?",
                (ended_at, _canonical_json(payload), error, int(attempt_id)),
            )
            conn.execute("COMMIT")
            task = str(row["task"])
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

        attempt_dir = self.rollouts_root / task / f"attempt_{int(attempt_id):04d}"
        if attempt_dir.is_dir():
            tmp = attempt_dir / ".outcome.json.tmp"
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(tmp, attempt_dir / "outcome.json")
        return payload

    def reconcile(self) -> dict[str, Any]:
        """Read-only 4-way reconciliation across SQLite, attempt.json, outcome.json, and events.jsonl."""
        cfg = self.verify_binding()
        study = self._load_study()
        budget = int(cfg["budget"])
        valid_seeds_by_task = {
            task: {int(e["seed"]) for e in eps}
            for task, eps in study["training_episodes"].items()
        }

        conn = _connect(self.db_path, read_only=True)
        try:
            rows = conn.execute(
                """
                SELECT a.attempt_id, a.task, a.episode, a.seed, a.started_at, a.ended_at,
                       a.outcome, a.error, p.selection, p.policy_revision
                FROM attempts a
                LEFT JOIN attempt_provenance p ON p.attempt_id = a.attempt_id
                ORDER BY a.attempt_id ASC
                """
            ).fetchall()
        finally:
            conn.close()

        issues: list[str] = []
        per_task: dict[str, dict[str, Any]] = {
            t: {"budget": budget, "starts": 0, "valid_seeds": 0, "reconciled": 0, "unfinished": 0}
            for t in study["training_episodes"]
        }
        seen_dirs: set[Path] = set()

        for r in rows:
            aid = int(r["attempt_id"])
            task = str(r["task"])
            seed = int(r["seed"])
            if task not in per_task:
                issues.append(f"Attempt {aid} references unknown task {task!r}")
                continue
            per_task[task]["starts"] += 1
            if seed in valid_seeds_by_task[task]:
                per_task[task]["valid_seeds"] += 1
            else:
                issues.append(f"Attempt {aid} ({task}) used non-training seed {seed}")
            if not r["policy_revision"]:
                issues.append(f"Attempt {aid} ({task}) missing policy_revision provenance")
            if r["ended_at"] is None:
                per_task[task]["unfinished"] += 1

            attempt_dir = self.rollouts_root / task / f"attempt_{aid:04d}"
            seen_dirs.add(attempt_dir.resolve())
            attempt_file = attempt_dir / "attempt.json"
            outcome_file = attempt_dir / "outcome.json"
            events_file = attempt_dir / "events.jsonl"
            ok_4way = True

            if not attempt_file.is_file():
                issues.append(f"Missing attempt.json for {task} attempt {aid}")
                ok_4way = False
            else:
                disk_attempt = json.loads(attempt_file.read_text(encoding="utf-8"))
                if (
                    int(disk_attempt.get("attempt_id", -1)) != aid
                    or disk_attempt.get("task") != task
                    or int(disk_attempt.get("seed", -1)) != seed
                ):
                    issues.append(f"attempt.json mismatch for {task} attempt {aid}")
                    ok_4way = False

            if r["ended_at"] is not None and not outcome_file.is_file():
                issues.append(f"Missing outcome.json for finished {task} attempt {aid}")
                ok_4way = False

            if events_file.is_file():
                reset_events = [
                    json.loads(line)
                    for line in events_file.read_text(encoding="utf-8").splitlines()
                    if line.strip() and json.loads(line).get("event") == "reset"
                ]
                if len(reset_events) > 1:
                    issues.append(f"Multiple reset events ({len(reset_events)}) in {events_file}")
                    ok_4way = False

            if ok_4way:
                per_task[task]["reconciled"] += 1

        # Detect orphan rollout directories not present in SQLite
        if self.rollouts_root.is_dir():
            for task_dir in sorted(self.rollouts_root.iterdir()):
                if not task_dir.is_dir():
                    continue
                for sub in sorted(task_dir.iterdir()):
                    if sub.is_dir() and sub.name.startswith("attempt_") and sub.resolve() not in seen_dirs:
                        issues.append(f"Orphan rollout directory not in SQLite ledger: {sub}")

        for task, stats in per_task.items():
            if stats["starts"] > budget:
                issues.append(f"Task {task} exceeded rollout budget: {stats['starts']} > {budget}")

        return {
            "passed": len(issues) == 0,
            "total_starts": len(rows),
            "budget": budget,
            "setting": cfg["setting"],
            "frozen": self.is_frozen(),
            "per_task": per_task,
            "issues": issues,
        }
