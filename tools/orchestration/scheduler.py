"""One active role per task worker. One writer per study."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path

from poliact_harness._ipc import utc_now

from . import driver, session
from .bootstrap import ARENA_MAX_SLOTS, MAX_SLOTS, read, save, verify, verify_inputs
from .hook_adapter import Access, Denied


@contextmanager
def exclusive(run: Path):
    with (run / ".controller.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another controller owns this study") from exc
        yield


def reconcile(run: Path, state: dict, data: dict) -> None:
    pending = state.get("pending")
    if pending and pending["op"] in ("run-plus-train", "run-sim"):
        delta = data["used"] - state["used"]
        if not 0 <= delta <= pending["count"]:
            raise RuntimeError("Unexpected ledger delta after interruption")
        state["used"] = data["used"]
        if pending["op"] == "run-plus-train":
            state["plus_success"] = sum(bool((a["outcome"] or {}).get("success")) for a in data["attempts"])
        state["message"] = ("Interrupted simulation. Never replay the request automatically. "
                            "Use this reconciled ledger to decide what remains: " + json.dumps(data))
    elif state["used"] != data["used"]:
        raise RuntimeError("Controller and server ledgers disagree. Do not reset either ledger")
    elif pending:
        if pending["op"] == "record":
            record = driver.latest(run, state["task"])
            if record.get("timestamp", "") >= pending["since"]:
                if (record["stage"], record["policy_sha256"], record["auditor_id"]) != (
                        state["review"], state["target"], state["sessions"]["auditor"]):
                    raise RuntimeError("Ambiguous interrupted review")
                state["message"] = driver.apply_verdict(state, record["stage"], record["verdict"],
                                                        record["policy_sha256"], record["summary"])
            else:
                state["message"] = "No recorded verdict. Scan again and complete the review."
        else:
            state["message"] = ("Previous action interrupted: " + pending["op"]
                                + ". Check current state before continuing.")
    if state.get("benchmark") == "robomemarena":
        driver.update_sim_stats(state, data)
    state.pop("pending", None)


def step(run: Path, manifest: dict, state: dict, path: Path) -> None:
    task = state["task"]
    role = "auditor" if state["phase"] == "review" else "trainer"
    state.update(active=role, turns=state["turns"] + 1, updated=utc_now())
    state.setdefault("started", state["updated"])
    save(path, state)
    log = run / "turns" / task / f"{state['turns']:06d}"
    log.mkdir(parents=True, exist_ok=False)
    action = session.turn(run, manifest, state, role, log)
    save(log / "action.json", action)
    state["pending"] = {"op": action["op"], "since": utc_now(), "count": len(action["episodes"])}
    save(path, state)
    verify_inputs(run, manifest, task)
    scope = Access(run, state, role)
    try:
        with scope.authorize(action) as bound:
            reply = driver.act(scope, state, action, bound)
    except Denied as exc:
        reply = "Request denied: " + str(exc)
    save(log / "result.json", {"result": reply, "completed": utc_now()})
    if len(reply) > 60000:
        reply = reply[:30000] + "\n[truncated, inspect the task artifacts]\n" + reply[-30000:]
    state.pop("pending")
    state.update(message=reply, active=None, updated=utc_now())
    save(path, state)


def worker(run: Path, manifest: dict, task: str, max_turns: int | None) -> str:
    path = run / "state" / f"{task}.json"
    state = read(path)
    if state["task"] != task:
        raise ValueError("Task identity mismatch")
    if state["phase"] in {"done", "blocked"}:
        return state["phase"]
    try:
        if (run / "PAUSE").exists():
            return "paused"
        verify_inputs(run, manifest, task)
        reconcile(run, state, driver.preflight(run, task))
        state.pop("error", None)
        save(path, state)
        stop_at = state["turns"] + max_turns if max_turns is not None else None
        while state["phase"] not in {"done", "blocked"}:
            if (run / "PAUSE").exists() or (stop_at is not None and state["turns"] >= stop_at):
                return "paused"
            step(run, manifest, state, path)
        return state["phase"]
    except Exception as exc:
        # Mutations in memory after an interrupted tool are not known to be durable.
        saved = read(path)
        saved.update(active=None, error=f"{type(exc).__name__}: {exc}", updated=utc_now())
        save(path, saved)
        raise


def schedule(run: Path, *, slots: int = MAX_SLOTS, max_turns: int | None = None) -> dict:
    limit = ARENA_MAX_SLOTS if read(run / "manifest.json").get("benchmark") == "robomemarena" else MAX_SLOTS
    if (type(slots) is not int or not 1 <= slots <= limit
            or (max_turns is not None and (type(max_turns) is not int or max_turns <= 0))):
        raise ValueError(f"Choose 1–{limit} slots and a positive optional turn limit")
    with exclusive(run):
        manifest = verify(run)
        results = {}
        with ThreadPoolExecutor(max_workers=slots) as pool:
            futures = {pool.submit(worker, run, manifest, task, max_turns): task for task in manifest["tasks"]}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    results[task] = future.result()
                except Exception as exc:
                    results[task] = f"error: {exc}"
                print(f"{task} {results[task]}", flush=True)
        return results
