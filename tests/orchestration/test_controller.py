"""Controller integration with offline, synthetic task and model results."""
import json
from pathlib import Path
import sys
import threading

import pytest

from tools.orchestration import bootstrap as b, driver, monitor, scheduler, session
from tools.orchestration.hook_adapter import Access, Denied

TASK = b.TASKS[0]


def init(tmp, tasks=(TASK,), client=None, template=None):
    bench, run = tmp / "benchmark", tmp / "controller/synthetic"
    for name, rel in b.PUBLIC.items():
        (bench / rel).parent.mkdir(parents=True, exist_ok=True)
        (bench / rel).write_text(name)
    b.initialize(run, tasks=list(tasks), benchmark=bench,
                 template=template or {"mode": "local", "study_root": str(tmp / "host/synthetic")},
                 client=client or Path(sys.executable), model="development")
    return run


def action(op, path="", text="", **kw):
    return dict({"op": op, "path": path, "text": text, "match": "", "episodes": [], "offset": 0}, **kw)


def bind(run, state, role):
    sid = state["task"] + "-" + role
    session.bind(run, state["task"], role, sid)
    state["sessions"][role] = sid


def test_private_bootstrap_and_pins(tmp_path):
    run = init(tmp_path, b.TASKS)
    m = b.verify(run)
    assert len(m["tasks"]) == 16
    assert {p.name for p in (run / "auditor_docs").iterdir()} == set(b.COMMON) | set(b.PUBLIC)
    assert not any((run / "clients" / TASK / "auditor").iterdir())
    assert b.read(run / "controls" / f"{TASK}.json")["require_code_audit_gate"]
    with pytest.raises(FileExistsError):
        init(tmp_path)
    guide = run / "workspaces" / TASK / f"TASK_GUIDE_{TASK}.md"
    guide.chmod(0o600)
    guide.write_text("different")
    with pytest.raises(ValueError, match="Modified"):
        b.verify(run)


def test_ssh_task_binding(tmp_path):
    template = {"mode": "ssh", "ssh_host": "gpu", "ssh_user": "operator", "ssh_port": 22,
                "remote_python": "/opt/runtime/python", "remote_study_root": "/opt/studies/synthetic",
                "socket_dir": "/tmp", "workspace": "/outside", "other": "never inherit"}
    run = init(tmp_path, b.TASKS[:2], template=template)
    left, right = [b.read(run / "controls" / f"{t}.json") for t in b.TASKS[:2]]
    assert left["control_path"] != right["control_path"]
    assert left["workspace"] == str(run / "workspaces" / TASK)
    assert "other" not in left and left["offline_workers"] == 20
    assert b.transport({**template, "offline_workers": 8}, run, TASK)["offline_workers"] == 8
    for changes in ({"use_bwrap": False}, {"require_code_audit_gate": False},
                    {"remote_python": "bad; cmd"}, {"remote_study_root": "/studies/other"}):
        with pytest.raises(ValueError):
            b.transport({**template, **changes}, run, TASK)


@pytest.mark.parametrize("role,op,path", [
    ("trainer", "write", "UNIVERSAL_PROMPT.md"), ("trainer", "read", "../another/policy.py"),
    ("trainer", "exec", "_demo.py; ls"), ("trainer", "exec", "--task"),
    ("trainer", "read", "/outside"), ("trainer", "record", "PASS"),
    ("trainer", "write", "policies/Else/policy.py"), ("trainer", "write", "hooks.json"),
    ("trainer", "frame", "../rollout.mp4"), ("trainer", "run-plus-train", ""),
    ("auditor", "write", f"policies/{TASK}/policy.py"), ("auditor", "read", f"TASK_GUIDE_{TASK}.md"),
    ("auditor", "read", "data.h5"), ("auditor", "run-original", ""),
    ("auditor", "exec", "_script.py"), ("auditor", "plus-status", ""),
    ("auditor", "review", b.STAGE1), ("auditor", "frame", "rollout.mp4"),
])
def test_hook_denials(tmp_path, role, op, path):
    run = init(tmp_path)
    s = b.read(run / "state" / f"{TASK}.json")
    s["phase"] = "review" if role == "auditor" else "develop"
    bind(run, s, role)
    scope = Access(run, s, role)
    with pytest.raises(Denied), scope.authorize(action(op, path)):
        pytest.fail("unexpected dispatch")
    events = (run / "audit_local/history/events.jsonl").read_text().splitlines()
    assert json.loads(events[-1])["payload"]["decision"]["decision"] == "deny"


def test_wrong_id_link_escape_and_changed_revision(tmp_path):
    run = init(tmp_path)
    state = b.read(run / "state" / f"{TASK}.json")
    bind(run, state, "trainer")
    with pytest.raises(ValueError):
        session.bind(run, TASK, "auditor", state["sessions"]["trainer"])
    scope = Access(run, state, "trainer")
    (scope.ws / "_x.py").symlink_to(run / "manifest.json")
    with pytest.raises(Denied):
        scope.tool(action("read", "_x.py"))
    p = scope.policy / "policy.py"
    p.write_text("x = 1\n")
    state.update(original=1)
    driver.request_review(scope, state, b.STAGE1)
    with pytest.raises(PermissionError):
        Access(run, state, "trainer")
    bind(run, state, "auditor")
    auditor = Access(run, state, "auditor")
    assert "TASK_GUIDE_" not in session.prompt(run, state, "auditor")
    driver.review(auditor, state, action("scan"))
    with pytest.raises(Denied):
        driver.review(auditor, state, action("record", "PASS", "OK", match=state["target"]))
    p.write_text("x = 2\n")
    with pytest.raises(RuntimeError, match="changed"):
        driver.review(auditor, state, action("record", "PASS", "OK", match=state["target"]))


def test_cli_events_and_resume(tmp_path):
    client = tmp_path / "client"
    client.write_text(f"#!{sys.executable}\n" + """
import json,sys,os
from pathlib import Path
args = sys.argv
assert '--ignore-user-config' in args and 'shell_tool' in args and args[-1] == '-'
assert not list(Path.cwd().iterdir())
assert os.environ['HOME'] == os.environ['CODEX_HOME']
text = sys.stdin.read()
n = 2 if 'resume' in args else 1
if n == 2:
    assert args[args.index('resume')+1] == 'trainer-test'
    assert 'next input' in text
print(json.dumps({'type':'thread.started','thread_id':'trainer-test'}))
print(json.dumps({'type':'turn.started'}))
print(json.dumps({'type':'item.completed','item':{'type':'agent_message','text':""" +
                      repr(json.dumps(action("plus-status"))) + """}}))
print(json.dumps({'type':'turn.completed','usage':{'input_tokens':n*10,'output_tokens':n*5}}))
""")
    client.chmod(0o700)
    run = init(tmp_path, client=client)
    s = b.read(run / "state" / f"{TASK}.json")
    for n in range(2):
        log = run / "turns" / TASK / str(n)
        log.mkdir(parents=True)
        assert session.turn(run, b.verify(run), s, "trainer", log) == action("plus-status")
        s["message"] = "next input"
    assert monitor.usage(run)["totals"] == {"input_tokens": 20, "output_tokens": 10}
    raw = (log / "events.jsonl").read_text()
    for bad, sid in ((raw, "wrong"), (raw.replace("agent_message", "command_execution"), None),
                     (raw.replace("turn.completed", "turn.failed"), None), ("", None)):
        with pytest.raises(ValueError):
            session.parse_events(bad, sid)


class FakeHost:
    def __init__(self):
        self.used = {t: 0 for t in b.TASKS}
        self.launches = 0
        self.interrupt = False

    def __call__(self, run, task, *args):
        if args[0] == "preflight":
            return {"passed": True, "checks": {
                "network_isolated": True, "public_docs_verified": True, "public_docs_count": 9,
                "demos_clean": True, "demos_checked": 1, "demos_hashes": {f"record_dataset_{task}.h5": "a"}}}
        if args[0] == "plus-status":
            used = self.used[task]
            return {"task": task, "method": "PoliAct-CA1", "setting": "demo&interaction", "budget": 10, "used": used, "frozen": False, "remaining": 10-used,
                    "training_episodes": [{"episode": e} for e in range(3)],
                    "attempts": [{"ended_at": "done", "outcome": {"success": True}}] * used}
        if args[0] == "run-plus-train":
            assert args[2] == f"policies/{task}"
            self.used[task] += len(args[4].split(","))
            self.launches += 1
            if self.interrupt:
                raise RuntimeError("interrupted after debit")
        else:
            assert args[0] == "run-original"
        return {"exit_code": 0, "timed_out": False}


def scripted_turn(run, manifest, s, role, log, simulate_id=True):
    if simulate_id:
        bind(run, s, role)
    path = f"policies/{s['task']}/policy.py"
    if role == "auditor":
        if not s["scanned"]:
            assert s["message"].startswith("New blind review")
            return action("scan")
        if not s["seen"]:
            return action("read", path)
        verdict = "PASS" if s["rejects"] else "REJECT"
        return action("record", verdict, "review findings", match=s["target"])
    if s["phase"] == "delivery":
        return action("deliver", text="summary")
    if not (run / "workspaces" / s["task"] / path).exists():
        return action("write", path, "def policy():\n    return None\n")
    if not s["original"]:
        return action("run-original", episodes=[0])
    if s["used"]:
        return action("review", b.STAGE2)
    if s["message"].startswith(b.STAGE1 + " REJECT"):
        return action("edit", path, "False", match="None")
    if s.get("verdict") == f"{b.STAGE1} PASS":
        return action("run-plus-train", episodes=[0, 1, 2])
    return action("review", b.STAGE1)


def test_six_slots_16_tasks_real_audits(tmp_path, monkeypatch):
    run = init(tmp_path, b.TASKS)
    host = FakeHost()
    monkeypatch.setattr(driver, "bridge", host)
    lock, barrier = threading.Lock(), threading.Barrier(6, timeout=15)
    active, started = set(), set()
    peak = 0

    def measured(run, manifest, state, role, log):
        nonlocal peak
        task = state["task"]
        with lock:
            assert task not in active
            active.add(task)
            first = task not in started and len(started) < 6
            started.add(task)
            peak = max(peak, len(active))
        if first:
            barrier.wait()
        try:
            return scripted_turn(run, manifest, state, role, log)
        finally:
            with lock:
                active.remove(task)

    monkeypatch.setattr(session, "turn", measured)
    with pytest.raises(ValueError):
        scheduler.schedule(run, slots=7)
    with scheduler.exclusive(run), pytest.raises(RuntimeError):
        scheduler.schedule(run)
    assert set(scheduler.schedule(run).values()) == {"done"}
    assert peak == 6 and len(started) == 16
    assert len(list((run / "bindings").iterdir())) == 32
    assert host.launches == 16
    out = monitor.export(run)
    assert len(b.read(out / "READY.json")["policies"]) == 16
    assert all(r["plus_starts"] == 3 for r in monitor.status(run))
    assert all(r["turns"] == 17 for r in monitor.status(run))
    assert set(scheduler.schedule(run).values()) == {"done"} and host.launches == 16
    (run / "workspaces" / TASK / "policies" / TASK / "policy.py").write_text("pass\n")
    with pytest.raises(Denied):
        monitor.export(run)


def test_resuming_after_charged_interruption(tmp_path, monkeypatch):
    run = init(tmp_path)
    host = FakeHost()
    host.interrupt = True
    monkeypatch.setattr(driver, "bridge", host)
    monkeypatch.setattr(session, "turn", scripted_turn)
    assert scheduler.schedule(run, max_turns=2)[TASK] == "paused"
    assert host.launches == 0
    with pytest.raises(ValueError):
        monitor.export(run)
    assert "interrupted" in scheduler.schedule(run)[TASK]
    assert host.used[TASK] == 3
    assert scheduler.schedule(run)[TASK] == "done"
    assert host.launches == 1
    assert monitor.status(run)[0]["plus_starts"] == 3


def test_preflight_and_budget_fail_closed(tmp_path, monkeypatch):
    run = init(tmp_path)
    host = FakeHost()
    monkeypatch.setattr(driver, "bridge", lambda *args: {"passed": True, "checks": {}})
    with pytest.raises(RuntimeError):
        driver.preflight(run, TASK)
    monkeypatch.setattr(driver, "bridge", host)
    s = b.read(run / "state" / f"{TASK}.json")
    bind(run, s, "trainer")
    scope = Access(run, s, "trainer")
    (scope.policy / "policy.py").write_text("pass\n")
    for ep, used in (([0], 0), ([0, 1], 9), ([0], 10), ([42], 1)):
        host.used[TASK] = s["used"] = used
        a = action("run-plus-train", episodes=ep)
        with pytest.raises(Denied), scope.authorize(a) as bound:
            driver.act(scope, s, a, bound)
    assert host.launches == 0
    for count in range(1, 10):
        driver.apply_verdict(s, b.STAGE1, "REJECT", "sha", "reason")
        assert s["phase"] == "develop"
        assert s["rejects"][b.STAGE1] == count
    driver.apply_verdict(s, b.STAGE1, "REJECT", "sha", "reason")
    assert s["rejects"][b.STAGE1] == 10
    assert s["phase"] == "blocked"



def test_generated_wrapper_reads_real_ledger(tmp_path):
    from poliact_harness.ledger import RolloutLedger

    run = init(tmp_path)
    ledger = RolloutLedger.initialize(
        tmp_path / "host/synthetic", method="PoliAct-CA1", setting="hybrid", budget=10,
        training_episodes={TASK: [{"episode": 0, "seed": 11}]},
        source_fingerprint={"fingerprint_sha256": "synthetic"})
    assert driver.status(run, TASK) == ledger.status(TASK)
    assert ledger.total_attempts() == 0


def test_scoped_stage_and_most_recent_attestation(tmp_path):
    from poliact_harness.code_audit import record_code_audit

    run = init(tmp_path)
    s = b.read(run / "state" / f"{TASK}.json")
    bind(run, s, "auditor")
    policy = run / "workspaces" / TASK / "policies" / TASK
    (policy / "policy.py").write_text("pass\n")
    for stage, verdict, person, expected in [
        (b.STAGE1, "PASS", s["sessions"]["auditor"], False),
        (b.STAGE2, "PASS", "another-reviewer", False),
        (b.STAGE2, "PASS", s["sessions"]["auditor"], True),
        (b.STAGE2, "REJECT", s["sessions"]["auditor"], False),
    ]:
        record_code_audit(run / "audit_local", task=TASK, stage=stage, policy_dir=policy,
                          auditor_id=person, verdict=verdict)
        if expected:
            assert driver.require_pass(run, s, b.STAGE2) == driver.revision(policy)
        else:
            with pytest.raises(Denied):
                driver.require_pass(run, s, b.STAGE2)


def test_pause_before_host_contact_and_home_collision(tmp_path, monkeypatch):
    launcher = tmp_path / "launcher"
    launcher.write_text("#!/bin/sh\nexport CODEX_HOME=shared\n")
    launcher.chmod(0o700)
    with pytest.raises(ValueError, match="overrides"):
        init(tmp_path, client=launcher)
    run = init(tmp_path)
    (run / "PAUSE").touch()
    monkeypatch.setattr(driver, "preflight", lambda *args: pytest.fail("unexpected host contact"))
    assert scheduler.schedule(run) == {TASK: "paused"}


def test_opt_in_local_cli_contract(tmp_path, monkeypatch):
    """Exercise the real CLI offline using only synthetic, deterministic loopback responses."""
    import http.server
    import os

    executable = os.environ.get("POLIACT_TEST_CLI")
    if not executable:
        pytest.skip("Set POLIACT_TEST_CLI to a direct executable to test the local CLI contract")
    run = init(tmp_path, client=Path(executable))
    responses = []
    request_tools = []

    class Fixture(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"models":[],"data":[]}')

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            request_tools.extend(t.get("name", t["type"]) for t in request["tools"])
            answer = responses.pop(0)
            msg = {"id": f"msg_{len(request_tools)}", "type": "message", "role": "assistant",
                   "status": "completed", "content": [{"type": "output_text", "text": answer, "annotations": []}]}
            response = {"id": f"resp_{len(request_tools)}", "object": "response", "created_at": 1,
                        "status": "completed", "output": [msg], "usage": {
                            "input_tokens": 15, "input_tokens_details": {"cached_tokens": 2},
                            "output_tokens": 8, "output_tokens_details": {"reasoning_tokens": 3},
                            "total_tokens": 23}}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for event in [
                {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
                {"type": "response.output_item.added", "output_index": 0,
                 "item": {**msg, "status": "in_progress", "content": []}},
                {"type": "response.output_text.delta", "item_id": msg["id"], "output_index": 0,
                 "content_index": 0, "delta": answer},
                {"type": "response.output_item.done", "output_index": 0, "item": msg},
                {"type": "response.completed", "response": response},
            ]:
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        value = "localhost,127.0.0.1" if name == "NO_PROXY" else "http://127.0.0.1:1"
        for key in (name.lower(), name):
            monkeypatch.setenv(key, value)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as endpoint:
        service = threading.Thread(target=endpoint.serve_forever, daemon=True)
        service.start()
        url = f"http://127.0.0.1:{endpoint.server_port}/v1"
        client_command, client_turn = session.command, session.turn

        def local_command(*args):
            argv = client_command(*args)
            return argv[:2] + [
                "-c", 'model_provider="fixture"', "-c",
                'model_providers.fixture={name="Fixture",base_url="' + url +
                '",wire_api="responses",request_max_retries=0,stream_max_retries=0}',
            ] + argv[2:]

        def local_turn(run, manifest, state, role, log):
            responses.append(json.dumps(scripted_turn(run, manifest, state, role, log, simulate_id=False)))
            return client_turn(run, manifest, state, role, log)

        monkeypatch.setattr(session, "turn", local_turn)
        monkeypatch.setattr(session, "command", local_command)
        monkeypatch.setattr(driver, "bridge", FakeHost())
        try:
            assert scheduler.schedule(run, slots=1) == {TASK: "done"}
        finally:
            endpoint.shutdown()
            service.join()
    assert not responses
    assert set(request_tools) <= {"message_user"}
    usage = monitor.usage(run)
    assert len(usage["sessions"]) == 2
    assert usage["totals"]["input_tokens"] == 17 * 15
    assert usage["totals"]["output_tokens"] == 17 * 8
    assert (monitor.export(run) / "READY.json").is_file()


def test_ssh_remove_only_named_temporary_script(tmp_path, monkeypatch):
    template = {"mode": "ssh", "ssh_host": "gpu", "ssh_user": "operator", "ssh_port": 22,
                "remote_python": "/opt/runtime/python", "remote_study_root": "/opt/studies/synthetic",
                "socket_dir": "/tmp"}
    run = init(tmp_path, template=template)
    state = b.read(run / "state" / f"{TASK}.json")
    bind(run, state, "trainer")
    scope = Access(run, state, "trainer")
    script = scope.ws / "_scratch.py"
    script.write_text("print(42)\n")
    remote = tmp_path / "remote"
    remote.mkdir()
    other = remote / "_keep.py"
    other.write_text("pass\n")
    for unsafe in ("../_scratch.py", "policy.py", "_bad.py;ls", f"policies/{TASK}/_scratch.py"):
        with pytest.raises(Denied):
            scope.tool(action("remove", unsafe))

    request = action("remove", script.name)
    monkeypatch.setattr(driver, "bridge", lambda *args: {"exit_code": 1, "timed_out": False})
    with pytest.raises(RuntimeError, match="cleanup"), scope.authorize(request) as bound:
        driver.act(scope, state, request, bound)
    assert script.is_file()

    def remote_exec(root, task, *args):
        import subprocess
        assert task == TASK and root == run
        assert args[:6] == ("exec", "--", "/opt/poliact-env/bin/python", "-I", "-S", "-c")
        if script.exists():
            (remote / script.name).write_bytes(script.read_bytes())
        result = subprocess.run([sys.executable, *args[3:]], cwd=remote, check=True)
        return {"exit_code": result.returncode, "timed_out": False}

    monkeypatch.setattr(driver, "bridge", remote_exec)
    for _ in range(2):
        with scope.authorize(request) as bound:
            driver.act(scope, state, request, bound)
        assert not script.exists() and not (remote / script.name).exists()
        assert other.read_text() == "pass\n"


@pytest.mark.parametrize("operation,count,workers", [
    ("run-original", 1, 1), ("run-original", 6, 6), ("run-original", 12, 12),
    ("run-original", 18, 12), ("run-plus-train", 3, 3), ("run-plus-train", 5, 5),
])
def test_six_task_worker_limits(tmp_path, operation, count, workers):
    import shlex
    run = init(tmp_path)
    state = b.read(run / "state" / f"{TASK}.json")
    bind(run, state, "trainer")
    tool, args = Access(run, state, "trainer").tool(action(operation, episodes=list(range(count))))
    assert tool == "run_command"
    argv = shlex.split(args["CommandLine"])
    assert argv[argv.index("--workers") + 1] == str(workers)
    assert argv[argv.index("--episodes") + 1] == ",".join(map(str, range(count)))


def test_remote_python_selects_sibling_checkout(tmp_path):
    import os
    import shutil
    import subprocess

    root = tmp_path / "deployment"
    launcher = root / "tools/orchestration/remote-python"
    launcher.parent.mkdir(parents=True)
    shutil.copy2(b.ROOT / "tools/orchestration/remote-python", launcher)
    failed = subprocess.run([launcher, "--version"], capture_output=True)
    assert failed.returncode != 0 and b"Missing sibling" in failed.stderr
    runtime = tmp_path / "runtime/host_venv/bin/python"
    runtime.parent.mkdir(parents=True)
    runtime.symlink_to(sys.executable)
    for parent, value in [(root / "src", "new"), (tmp_path, "old")]:
        package = parent / "poliact_harness"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("")
        (package / "cli.py").write_text(f"import sys\nprint('{value}', sys.argv[1])\n")
    result = subprocess.run([launcher, "-m", "poliact_harness.cli", "two words"],
                            cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path)},
                            capture_output=True, check=True, text=True)
    assert result.stdout.strip() == "new two words"
    assert not list((root / "src").rglob("*.pyc"))
