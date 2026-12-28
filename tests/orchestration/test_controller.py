"""Controller integration with offline, synthetic task and model results."""
import base64
import json
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import Mock

import pytest

from tools.orchestration import bootstrap as b, driver, monitor, scheduler, session
from tools.orchestration.hook_adapter import Access, Denied

TASK = b.TASKS[0]


def public_docs(tmp):
    bench = tmp / "benchmark"
    for name, rel in b.PUBLIC.items():
        (bench / rel).parent.mkdir(parents=True, exist_ok=True)
        (bench / rel).write_text(name)
    return bench


def init(tmp, tasks=(TASK,), client=None, template=None):
    run = tmp / "controller/synthetic"
    b.initialize(run, tasks=list(tasks), benchmark=public_docs(tmp),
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


@pytest.mark.parametrize("benchmark", ["robomme", "robomemarena"])
def test_bootstrap_pins_benchmark_documents(tmp_path, benchmark):
    arena = benchmark == "robomemarena"
    run = tmp_path / "controller/synthetic"
    bench = public_docs(tmp_path)
    b.initialize(run, benchmark=benchmark, benchmark_root=bench, client=Path(sys.executable),
                 model="synthetic", template={"mode": "local", "study_root": str(tmp_path / "host/synthetic")})
    manifest = b.verify(run)
    assert manifest["tasks"] == list(b.SUITES["all"] if arena else b.TASKS)
    prompts = b.ROOT / ("prompts/robomemarena" if arena else "prompts")
    guides = b.ROOT / ("prompts/task_guides/robomemarena" if arena else "prompts/task_guides")
    common = {
        "UNIVERSAL_PROMPT.md": prompts / "UNIVERSAL_PROMPT.md",
        "FRAMEWORK_API.md": b.ROOT / ("docs/ROBOMEMARENA_API.md" if arena else "docs/FRAMEWORK_API.md"),
    }
    expected = {
        "controls/trainer.md": prompts / "SUBAGENT_SYSTEM_PROMPT.md",
        "controls/auditor.md": prompts / "CODE_AUDITOR_SYSTEM_PROMPT.md",
    }
    for name, path in b.PUBLIC.items():
        expected[f"auditor_docs/{name}"] = prompts / "PUBLIC_RULES.md" if arena else bench / path
    for name, source in common.items():
        expected[f"auditor_docs/{name}"] = source
    for task in manifest["tasks"]:
        guide = f"TASK_GUIDE_{task}.md"
        expected[f"workspaces/{task}/{guide}"] = guides / guide
        for name, source in common.items():
            expected[f"workspaces/{task}/{name}"] = source
    assert {path for path in manifest["inputs"] if path.endswith(".md")} == set(expected)
    for dest, source in expected.items():
        assert manifest["inputs"][dest] == b.sha256_file(source)
        assert (run / dest).read_bytes() == source.read_bytes()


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


@pytest.mark.parametrize("stage", ["MID", b.MID])
def test_robomme_mid_review_after_training_start(tmp_path, stage):
    run = init(tmp_path)
    state = b.read(run / "state" / f"{TASK}.json")
    bind(run, state, "trainer")
    scope = Access(run, state, "trainer")
    (scope.policy / "policy.py").write_text("pass\n")
    state.update(original=1)
    with pytest.raises(Denied):
        driver.request_review(scope, state, stage)
    state.update(used=1)
    driver.request_review(scope, state, stage)
    assert state["phase"] == "review" and state["review"] == b.MID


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


def test_cli_events_reconnect():
    reply = action("plus-status")
    events = [
        {"type": "thread.started", "thread_id": "trainer-test"},
        {"type": "error", "message": "Reconnecting... 1/5 (stream disconnected before completion)"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(reply)}},
        {"type": "turn.completed"},
    ]
    assert session.parse_events("\n".join(map(json.dumps, events)), "trainer-test") == ("trainer-test", reply, {})
    events[1]["message"] = "Invalid model"
    with pytest.raises(ValueError, match="^Unexpected or failed event: error$"):
        session.parse_events("\n".join(map(json.dumps, events)), "trainer-test")


@pytest.fixture
def cli_turn(tmp_path, monkeypatch):
    run = tmp_path
    (run / "bindings").mkdir()
    (run / "controls").mkdir()
    (run / "controls" / "trainer.md").write_text("Synthetic trainer")
    state = {"task": TASK, "sessions": {}, "phase": "develop", "used": 0, "message": "Synthetic result"}
    manifest = {"client": sys.executable, "model": "development", "effort": None}
    log = run / "turn"
    log.mkdir()
    monkeypatch.setattr(session.time, "sleep", lambda _: None)
    return run, manifest, state, log


@pytest.mark.parametrize("failure,resume", [
    ("timeout", False), ("disconnect", True), ("incomplete", True), ("error-event", True),
])
def test_cli_turn_retries(cli_turn, monkeypatch, failure, resume):
    run, manifest, state, log = cli_turn
    if resume:
        bind(run, state, "trainer")
    sessions = state["sessions"].copy()
    bindings = sorted((run / "bindings").iterdir())
    sid = sessions.get("trainer", "successful-thread")
    reply = action("plus-status")
    partial = (json.dumps({"type": "thread.started", "thread_id": sessions.get("trainer", "failed-thread")})
               + "\n").encode()
    if failure == "error-event":
        partial += (json.dumps({"type": "error", "message": "Connection reset by peer"}) + "\n").encode()
    complete = ("\n".join(json.dumps(event) for event in (
        {"type": "thread.started", "thread_id": sid},
        {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(reply)}},
        {"type": "turn.completed", "usage": {"input_tokens": 10}},
    )) + "\n").encode()
    diagnostic = b"Connection RESET" if failure == "disconnect" else b"partial attempt"
    calls = []

    def fake_client(args, *, input, stdout, stderr, timeout, **kwargs):
        assert timeout == 900
        assert state["sessions"] == sessions
        assert sorted((run / "bindings").iterdir()) == bindings
        assert not (log / "turn.json").exists()
        calls.append((args.copy(), input))
        if len(calls) == 1:
            stdout.write(partial)
            stderr.write(diagnostic)
            if failure == "timeout":
                raise subprocess.TimeoutExpired(args, timeout)
            return subprocess.CompletedProcess(args, int(failure == "disconnect"))
        stdout.write(complete)
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(session.subprocess, "run", fake_client)
    assert session.turn(run, manifest, state, "trainer", log) == reply
    assert len(calls) == 2 and calls[0] == calls[1]
    assert (log / "events.attempt1.jsonl").read_bytes() == partial
    assert (log / "stderr.attempt1.log").read_bytes() == diagnostic
    assert (log / "events.jsonl").read_bytes() == complete
    assert (log / "stderr.log").read_bytes() == b""
    assert state["sessions"] == {"trainer": sid}
    assert {p.name for p in (run / "bindings").iterdir()} == {sid}
    assert b.read(log / "turn.json") == {
        "session": sid, "role": "trainer", "task": TASK, "usage": {"input_tokens": 10},
    }


@pytest.mark.parametrize("diagnostic,attempts", [
    (None, 4), (b"server_error", 4), (b"Upstream failure", 4),
    (b"401 UNAUTHORIZED: connection closed", 1), (b"server_error: invalid_api_key", 1),
])
def test_cli_turn_terminal_failure(cli_turn, monkeypatch, diagnostic, attempts):
    run, manifest, state, log = cli_turn
    assert session.MAX_TRANSIENT_RETRIES == 3
    delays = []
    monkeypatch.setattr(session.time, "sleep", delays.append)
    timeouts = []
    calls = []

    def fake_client(args, *, stdout, stderr, timeout, **kwargs):
        calls.append(args)
        stdout.write(str(len(calls)).encode())
        if diagnostic is None:
            timeouts.append(subprocess.TimeoutExpired(args, timeout))
            raise timeouts[-1]
        stderr.write(diagnostic)
        return subprocess.CompletedProcess(args, 1)

    monkeypatch.setattr(session.subprocess, "run", fake_client)
    expected = subprocess.TimeoutExpired if diagnostic is None else RuntimeError
    with pytest.raises(expected) as raised:
        session.turn(run, manifest, state, "trainer", log)
    if diagnostic is None:
        assert raised.value is timeouts[-1]
    else:
        assert "Client exited 1" in str(raised.value)
        assert (log / "stderr.log").read_bytes() == diagnostic
    assert len(calls) == attempts
    assert delays == [5.0, 15.0, 30.0][:attempts - 1]
    assert (log / "events.jsonl").read_text() == str(attempts)
    assert {p.name for p in log.glob("*.attempt*")} == {
        name for attempt in range(1, attempts)
        for name in (f"events.attempt{attempt}.jsonl", f"stderr.attempt{attempt}.log")
    }
    assert state["sessions"] == {}
    assert not list((run / "bindings").iterdir())
    assert not (log / "turn.json").exists()


@pytest.mark.parametrize("message,stderr,code,attempts", [
    ("server_error", b"", 0, 4),
    ("upstream", b"", 1, 4),
    ("upstream", b"authentication failed", 0, 1),
    ("403 forbidden", b"server_error", 1, 1),
])
def test_retry_checks_both_error_streams(cli_turn, monkeypatch, message, stderr, code, attempts):
    run, manifest, state, log = cli_turn
    events = [{"type": "thread.started", "thread_id": "synthetic"}, {"type": "error", "message": message}]
    calls = []

    def failed_client(args, **kwargs):
        calls.append(args)
        kwargs["stdout"].write("\n".join(map(json.dumps, events)).encode())
        kwargs["stderr"].write(stderr)
        return subprocess.CompletedProcess(args, code)

    monkeypatch.setattr(session.subprocess, "run", failed_client)
    with pytest.raises(RuntimeError if code else ValueError):
        session.turn(run, manifest, state, "trainer", log)
    assert len(calls) == attempts and state["sessions"] == {}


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
    from ipaddress import IPv4Address
    import os
    from socket import INADDR_LOOPBACK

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
    loopback = str(IPv4Address(INADDR_LOOPBACK))
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        value = f"localhost,{loopback}" if name == "NO_PROXY" else f"http://{loopback}:1"
        for key in (name.lower(), name):
            monkeypatch.setenv(key, value)
    with http.server.ThreadingHTTPServer((loopback, 0), Fixture) as endpoint:
        service = threading.Thread(target=endpoint.serve_forever, daemon=True)
        service.start()
        url = f"http://{loopback}:{endpoint.server_port}/v1"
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


def test_robomemarena_cli_provider_pins_and_ledger(tmp_path, monkeypatch):
    import subprocess
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    from poliact_harness.ledger import RolloutLedger

    host = tmp_path / "host/arena"
    run = tmp_path / "controller/arena"
    bridge = tmp_path / "bridge.json"
    b.save(bridge, {"mode": "local", "study_root": str(host)})
    tasks = b.SUITES["pilot4"]
    ledger = RolloutLedger.initialize(host, method="PoliAct-CA1", setting="hybrid", budget=20,
                                      benchmark="robomemarena", tasks=tasks,
                                      source_fingerprint={"fingerprint_sha256": "synthetic"})
    cmd = [sys.executable, "-m", "tools.orchestration"]
    subprocess.run([*cmd, "init", "--run", str(run), "--benchmark", "robomemarena",
                    "--benchmark-root", str(tmp_path), "--suite", "pilot4", "--bridge", str(bridge),
                    "--client", sys.executable, "--model", "synthetic", "--provider-name", "offline-test",
                    "--base-url", "https://provider.invalid/v1", "--api-key-env", "SYNTHETIC_TOKEN",
                    "--direct-no-proxy"], check=True)
    result = subprocess.run([*cmd, "verify", "--run", str(run)], check=True, text=True, capture_output=True)
    assert result.stdout.splitlines() == [f"{task} verified" for task in tasks]
    manifest = b.verify(run)
    assert manifest["benchmark"] == "robomemarena" and manifest["tasks"] == list(tasks)
    config = tomllib.loads((run / "client-home/config.toml").read_text())
    provider = config["model_providers"]["offline-test"]
    assert config["model_provider"] == "offline-test"
    assert provider == dict(name="offline-test", env_key="SYNTHETIC_TOKEN", base_url="https://provider.invalid/v1",
                            wire_api="responses", supports_websockets=False, requires_openai_auth=False,
                            stream_idle_timeout_ms=600000, stream_max_retries=5, request_max_retries=4)
    assert config["memories"] == dict(use_memories=False, generate_memories=False)
    for name in b.PUBLIC:
        assert (run / "auditor_docs" / name).read_bytes() == (b.ROOT / "prompts/robomemarena/PUBLIC_RULES.md").read_bytes()
    for task in tasks:
        guide = f"TASK_GUIDE_{task}.md"
        assert (run / "workspaces" / task / guide).read_bytes() == (b.ROOT / "prompts/task_guides/robomemarena" / guide).read_bytes()
    schema = b.read(run / "controls/action.json")
    assert schema == session.ROBOMEMARENA_SCHEMA
    operations = set(schema["properties"]["op"]["enum"])
    assert operations >= {"sim-status", "run-sim"} and not operations & {"plus-status", "run-original", "run-plus-train"}
    task = tasks[0]
    assert driver.status(run, task) == ledger.status(task) and ledger.total_attempts() == 0
    state = b.read(run / "state" / f"{task}.json")
    log = run / "turns" / task / "test"
    log.mkdir(parents=True)
    monkeypatch.setenv("SYNTHETIC_TOKEN", "local-test-value")
    monkeypatch.setenv("http_proxy", "http://invalid")
    monkeypatch.setenv("HTTPS_PROXY", "http://invalid")

    def fake_client(args, *, env, stdout, **kwargs):
        assert "--ignore-user-config" not in args
        assert env["SYNTHETIC_TOKEN"] == "local-test-value" and "CODEX_API_KEY" not in env
        assert not any(k.upper() in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY") for k in env)
        assert env["HOME"] == env["CODEX_HOME"] == str(run / "client-home")
        for event in ({"type": "thread.started", "thread_id": "sim-thread"}, {"type": "turn.started"},
                      {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(action("sim-status"))}},
                      {"type": "turn.completed"}):
            stdout.write((json.dumps(event) + "\n").encode())
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(session.subprocess, "run", fake_client)
    assert session.turn(run, manifest, state, "trainer", log) == action("sim-status")
    assert "local-test-value" not in json.dumps(manifest) + json.dumps(config)
    with pytest.raises(ValueError):
        b._provider_config("bad", "https://token@provider.invalid/v1", "KEY")


def test_arena_review_gates_stats_and_resume(tmp_path, monkeypatch):
    from poliact_harness.ledger import RolloutLedger

    run, host = tmp_path / "controller/arena", tmp_path / "host/arena"
    task = b.SUITES["pilot4"][0]
    b.initialize(run, benchmark="robomemarena", tasks=[task], client=Path(sys.executable),
                 model="synthetic", template={"mode": "local", "study_root": str(host)})
    ledger = RolloutLedger.initialize(host, method="test", setting="hybrid", benchmark="robomemarena",
                                      budget=20, tasks=[task], source_fingerprint={"fingerprint_sha256": "sha"})
    state_path = run / "state" / f"{task}.json"
    state = b.read(state_path)
    bind(run, state, "trainer")
    bind(run, state, "auditor")
    trainer = Access(run, state, "trainer")
    policy = trainer.policy / "policy.py"
    policy.write_text("def run_episode(sim, packet):\n    pass\n")
    launches = []

    def fake_bridge(root, name, op, *args):
        assert name == task
        if op == "preflight":
            return {"passed": True, "checks": dict(network_isolated=True, public_docs_verified=True,
                                                   public_docs_count=2, demos_clean=True, demos_checked=0, demos_hashes={})}
        if op == "sim-status":
            return ledger.status(task)
        assert op == "run-sim" and args[1] == f"policies/{task}"
        launches.append(args)
        for ep in map(int, args[3].split(",")):
            attempt = ledger.reserve(task, episode=ep, policy_revision=driver.revision(trainer.policy))
            ledger.finish(attempt.attempt_id, outcome={"success": ep == 0, "csr": 100. if ep == 0 else 25.})
        return {"exit_code": 0, "timed_out": False}

    monkeypatch.setattr(driver, "bridge", fake_bridge)
    assert driver.preflight(run, task)["used"] == 0

    def dispatch(a):
        role = "auditor" if state["phase"] == "review" else "trainer"
        scope = Access(run, state, role)
        with scope.authorize(a) as bound:
            return driver.act(scope, state, a, bound)

    def review(stage, verdict):
        dispatch(action("review", stage))
        assert state["review"] == {"STAGE1": b.STAGE1, "STAGE2": b.STAGE2}.get(stage, stage)
        with pytest.raises(Denied):
            dispatch(action("run-sim", episodes=[0]))
        dispatch(action("scan"))
        dispatch(action("read", f"policies/{task}/policy.py"))
        dispatch(action("record", verdict, "source reviewed", match=state["target"]))

    for op in ("run-original", "run-plus-train", "plus-status"):
        with pytest.raises(Denied):
            dispatch(action(op, episodes=[0]))
    start = action("run-sim", episodes=[0, 1])
    with pytest.raises(Denied, match="MID review is disabled"):
        dispatch(action("review", "MID"))
    with pytest.raises(Denied, match="PASS"):
        dispatch(start)
    review("STAGE1", "REJECT")
    with pytest.raises(Denied):
        dispatch(start)
    review(b.STAGE1, "PASS")
    policy.write_text("def run_episode(sim, packet):\n    return {}\n")
    with pytest.raises(Denied):
        dispatch(start)
    assert not launches
    review("STAGE1", "PASS")
    for episodes in ([], [0, 0], [50], list(range(21))):
        with pytest.raises(Denied):
            dispatch(action("run-sim", episodes=episodes))
    dispatch(start)
    assert len(launches) == 1 and state["sim_calls"] == 2 and state["sim_successes"] == 1
    assert state["best_score"] == 100. and state["last_score"] == 25.
    state.update(pending={"op": "run-sim", "count": 2}, used=0, sim_calls=0)
    scheduler.reconcile(run, state, ledger.status(task))
    assert state["sim_calls"] == 2 and "pending" not in state and len(launches) == 1
    for stage in ("MID", b.MID, "STAGE1", b.STAGE1):
        message = "MID review is disabled" if stage in ("MID", b.MID) else "only allowed before"
        with pytest.raises(Denied, match=message):
            dispatch(action("review", stage))
        assert state["phase"] == "develop"
    with pytest.raises(Denied):
        dispatch(action("deliver", text="early"))
    review("STAGE2", "REJECT")
    with pytest.raises(Denied):
        dispatch(action("deliver", text="early"))
    review(b.STAGE2, "PASS")
    source = policy.read_text()
    policy.write_text(source + "# changed\n")
    with pytest.raises(Denied):
        dispatch(action("deliver", text="wrong hash"))
    policy.write_text(source)
    dispatch(action("deliver", text="final summary"))
    state["updated"] = b.utc_now()
    b.save(state_path, state)
    row = monitor.status(run)[0]
    assert row["phase"] == "done" and row["best_score"] == 100. and row["last_score"] == 25.
    assert "2 | 1 | 100.0 | 25.0" in (run / "progress.md").read_text()


def test_frame_remote_png_denial_and_cached_fallback(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    task = b.SUITES["pilot4"][0]
    state = dict(task=task, benchmark="robomemarena", sessions={}, phase="develop")
    (tmp_path / "bindings").mkdir()
    bind(tmp_path, state, "trainer")
    scope = Access(tmp_path, state, "trainer")
    rel = "attempt_0001/rollout.mp4"
    movie = scope.ws / ".sandbox_cache/rollouts" / rel
    image = tmp_path / "state" / f"{task}.png"

    def request(offset):
        a = action("frame", f"rollouts/{task}/{rel}", offset=offset)
        with scope.authorize(a) as bound:
            return driver.act(scope, state, a, bound)

    bridge = Mock(return_value=dict(ok=False, error="no_frame", offset=9, frame_count=2))
    monkeypatch.setattr(driver, "bridge", bridge)
    with pytest.raises(Denied, match="No frame at that position"):
        request(9)
    assert not state.get("image") and not image.exists()
    pixels = np.full((24, 32, 3), 160, np.uint8)
    png = cv2.imencode(".png", pixels)[1].tobytes()
    bridge.return_value = dict(ok=True, png_b64=base64.b64encode(png).decode(), frame_count=2, offset=1)
    assert request(1) == "Frame 1 of 2 attached."
    bridge.assert_called_with(tmp_path, task, "fetch-frame", "--source", "rollouts", "--rel-path", rel, "--offset", "1")
    assert state.pop("image") is True and image.read_bytes() == png and not movie.exists()

    def fill_cache(*args):
        movie.parent.mkdir(parents=True)
        video = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"mp4v"), 20., (32, 24))
        try:
            assert video.isOpened()
            video.write(np.zeros_like(pixels))
            video.write(pixels)
        finally:
            video.release()
        return {"ok": True, "local_path": str(movie)}

    bridge.side_effect = fill_cache
    assert request(0) == "Frame 0 of 2 attached."
    assert state.pop("image") is True and cv2.imread(str(image)).mean() < 10
    bridge.reset_mock()
    assert request(1) == "Frame 1 of 2 attached."
    assert state["image"] is True and cv2.imread(str(image)).mean() > 150
    bridge.assert_not_called()


@pytest.mark.parametrize("benchmark,limit", [("robomemarena", 12), ("robomme", 6)])
def test_benchmark_slot_limits_before_lock(tmp_path, monkeypatch, benchmark, limit):
    assert (b.ARENA_MAX_SLOTS, b.MAX_SLOTS) == (12, 6)
    tasks = (b.SUITES["all"] if benchmark == "robomemarena" else b.TASKS)[:limit]
    b.save(tmp_path / "manifest.json", dict(study=tmp_path.name, benchmark=benchmark, tasks=tasks,
                                           fingerprint=b.fingerprint(), inputs={}))
    with scheduler.exclusive(tmp_path):
        for slots, turns in ((0, 1), (limit + 1, 1), (limit, 0)):
            with pytest.raises(ValueError):
                scheduler.schedule(tmp_path, slots=slots, max_turns=turns)
    barrier = threading.Barrier(limit, timeout=5)

    def worker(*args):
        barrier.wait()
        return "done"

    monkeypatch.setattr(scheduler, "worker", worker)
    assert scheduler.schedule(tmp_path, slots=limit) == dict.fromkeys(tasks, "done")


def test_frame_invalid_offset_missing_video_and_bool_slots(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    task = b.SUITES["pilot4"][0]
    state = dict(task=task, benchmark="robomemarena", sessions={}, phase="develop")
    (tmp_path / "bindings").mkdir()
    bind(tmp_path, state, "trainer")
    scope = Access(tmp_path, state, "trainer")
    rel = "attempt_0001/rollout.mp4"

    for bad_offset in (-1, True, 1.5, "0"):
        with pytest.raises(Denied, match="non-negative integer"):
            scope.tool(action("frame", rel, offset=bad_offset))

    monkeypatch.setattr(driver, "bridge", Mock(return_value={"ok": False, "error": "not_found", "offset": 0}))
    a0 = action("frame", rel, offset=0)
    with pytest.raises(Denied, match="Video file not found"), scope.authorize(a0) as bound:
        driver.act(scope, state, a0, bound)

    monkeypatch.setattr(driver, "bridge", Mock(return_value={"ok": True}))
    with pytest.raises(Denied, match="Cannot fetch video frame"), scope.authorize(a0) as bound:
        driver.act(scope, state, a0, bound)

    movie = scope.ws / ".sandbox_cache/rollouts" / rel
    movie.parent.mkdir(parents=True)
    vw = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (32, 24))
    vw.write(np.full((24, 32, 3), 10, np.uint8))
    vw.write(np.full((24, 32, 3), 200, np.uint8))
    vw.release()
    args = ["fetch-frame", "--source", "rollouts", "--rel-path", rel, "--offset", "0"]
    for bad_offset in (-1, True, 1.5, "0"):
        with pytest.raises(Denied, match="non-negative integer"):
            driver.frame(scope, state, args, action("frame", rel, offset=bad_offset))
    with pytest.raises(Denied, match="No frame at that position"):
        driver.frame(scope, state, args, action("frame", rel, offset=2))

    b.save(tmp_path / "manifest.json", dict(study=tmp_path.name, benchmark="robomemarena", tasks=[task],
                                           fingerprint=b.fingerprint(), inputs={}))
    for bad_slots, bad_turns in ((True, None), (False, None), (1, True), (1, False)):
        with pytest.raises(ValueError):
            scheduler.schedule(tmp_path, slots=bad_slots, max_turns=bad_turns)
