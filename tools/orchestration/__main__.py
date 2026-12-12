"""Entry point for the local controller."""
import argparse
import json
import os
from pathlib import Path
import sys

from .bootstrap import MAX_SLOTS, TASKS, initialize, read, verify
from .driver import preflight
from .monitor import export, status, usage
from .scheduler import exclusive, schedule


def main() -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init", help="Create private, task-bound inputs offline")
    init.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    init.add_argument("--benchmark", type=Path, required=True)
    init.add_argument("--bridge", type=Path, required=True, help="Host-only JSON transport template")
    init.add_argument("--client", type=Path, required=True, help="Direct CLI executable")
    init.add_argument("--model", required=True)
    init.add_argument("--effort")
    launch = sub.add_parser("run", help="Start or resume authorized training")
    launch.add_argument("--slots", type=int, default=MAX_SLOTS)
    launch.add_argument("--max-turns", type=int, help="Optional per-task limit for this invocation")
    for name, description in {
        "verify": "Check pinned inputs without contacting the host or model",
        "check": "Check host sandbox and ledger without starting simulations",
        "status": "Show per-task progress from local records",
        "usage": "Show local CLI token usage",
        "export": "Validate delivery and stage final policies for the operator",
    }.items():
        sub.add_parser(name, help=description)
    for cmd in sub.choices.values():
        cmd.add_argument("--run", type=Path, required=True)
    a = parser.parse_args()
    run = a.run.resolve()
    if a.action == "init":
        initialize(run, tasks=a.tasks, benchmark=a.benchmark, template=read(a.bridge),
                   client=a.client, model=a.model, effort=a.effort)
        print(run)
    elif a.action == "run":
        results = schedule(run, slots=a.slots, max_turns=a.max_turns)
        return int(any(v not in ("paused", "done") for v in results.values()))
    elif a.action == "export":
        print(export(run))
    elif a.action in ("status", "usage"):
        print(json.dumps((status if a.action == "status" else usage)(run), indent=2))
    else:
        with exclusive(run):
            manifest = verify(run)
            for task in manifest["tasks"]:
                if a.action == "check":
                    info = preflight(run, task)
                    print(f"{task} passed, used {info['used']}/{info['budget']}")
                else:
                    print(task, "verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
