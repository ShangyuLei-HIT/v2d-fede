"""Hourly operational checks with CPU repair children; never Codex or native SDG."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from fede.eal.native_certification import process_identity, process_still_live
from tools.fede import watch_eal_campaign_hourly as scheduler


@pytest.fixture(autouse=True)
def isolated_signals_and_child_commands(monkeypatch):
    handlers = {number: signal.getsignal(number) for number in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)}
    popen = subprocess.Popen

    def cpu_only(command, *args, **kwargs):
        assert isinstance(command, (list, tuple))
        assert Path(command[0]).resolve() == Path(sys.executable).resolve(), "no Codex, model or SDK dispatch"
        return popen(command, *args, **kwargs)

    monkeypatch.setattr(scheduler.subprocess, "Popen", cpu_only)
    yield
    for number, handler in handlers.items():
        signal.signal(number, handler)


def _snapshot(campaign, *, issue=None, complete=False):
    return {"campaign": str(campaign), "healthy": issue is None, "complete": complete,
            "issues": [] if issue is None else [issue],
            "issue_fingerprint": "sha256:" + ("a" if issue == "broken" else "b") * 64}


def _events(output):
    return [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]


def _paths(tmp_path):
    campaign = tmp_path / "formal_cpu_fixture"
    output = tmp_path / "hourly"
    campaign.mkdir()
    output.mkdir()
    return campaign, output


def _receipt(output, status="blocked"):
    directory = output / "mock_repair"
    directory.mkdir(exist_ok=True)
    value = {"status": status, "summary": "CPU repair fixture", "changes": [], "campaign": "CPU fixture",
             "needs_user_action": status == "blocked", "evidence_refs": [], "directory": str(directory)}
    scheduler.save(directory / "receipt.json", value)
    return value


def test_fixed_one_hour_cadence_persists_across_once_checks(tmp_path, monkeypatch):
    campaign, output = _paths(tmp_path)
    assert scheduler.INTERVAL == 3600
    anchor = 1_700_000_000.
    assert scheduler.next_check(anchor, anchor + 1) == anchor + 3600
    assert scheduler.next_check(anchor, anchor + 3599) == anchor + 3600
    assert scheduler.next_check(anchor, anchor + 3600) == anchor + 7200
    assert scheduler.next_check(anchor, anchor + 4 * 3600 + 10) == anchor + 5 * 3600
    monkeypatch.setattr(scheduler.time, "time", lambda: anchor)
    state = scheduler.run_monitor(campaign, output, once=True,
        inspector=lambda target, **kw: _snapshot(target),
        repairer=lambda *a, **kw: pytest.fail("healthy campaign must not be repaired"))
    config = scheduler.read(output / "monitor_config.json")
    assert config["interval_seconds"] == state["interval_seconds"] == 3600
    assert state["next_check_unix"] == anchor + 3600
    assert not (output / "last_alert.json").exists()
    assert not (output / "last_repair.json").exists()


def test_issue_repairs_once_then_same_fingerprint_is_retained(tmp_path):
    campaign, output = _paths(tmp_path)
    calls = []

    def repair(*args, **kwargs):
        calls.append((args, kwargs))
        return _receipt(output)

    inspector = lambda target, **kw: _snapshot(target, issue="broken")
    first = scheduler.run_monitor(campaign, output, once=True, inspector=inspector, repairer=repair)
    second = scheduler.run_monitor(campaign, output, once=True, inspector=inspector, repairer=repair)
    assert first["checks"] == 1 and second["checks"] == 2 and len(calls) == 1
    assert scheduler.read(output / "last_repair.json")["issue_fingerprint"] == "sha256:" + "a" * 64
    assert any(row["kind"] == "unchanged_issue_retained" for row in _events(output))


def test_successful_repair_is_checked_before_recording_health(tmp_path):
    campaign, output = _paths(tmp_path)
    inspections = []

    def inspect(target, **kwargs):
        inspections.append(target)
        return _snapshot(target, issue="broken" if len(inspections) == 1 else None)

    scheduler.run_monitor(campaign, output, once=True, inspector=inspect,
        repairer=lambda *a, **kw: _receipt(output, "repaired"))
    assert len(inspections) == 2
    assert scheduler.read(output / "last_repair.json")["post_repair_healthy"] is True


def test_live_orphan_repair_prevents_overlap_even_with_new_issue_fingerprint(tmp_path):
    campaign, output = _paths(tmp_path)
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        directory = output / "repairs/registered_orphan"
        scheduler.save(directory / "intent.json", {"automatic_unknown_request_replay": False})
        identity = process_identity(orphan.pid)
        scheduler.save(directory / "process.json", {"identity": identity, "process_group": orphan.pid})
        for issue in ("broken", "different issue"):
            scheduler.run_monitor(campaign, output, once=True,
                inspector=lambda target, **kw: _snapshot(target, issue=issue),
                repairer=lambda *a, **kw: pytest.fail("orphan repair is still live"))
        assert process_still_live(identity)
        assert sum(row["kind"] == "previous_repair_still_running" for row in _events(output)) == 2
        assert not (directory / "receipt.json").exists()
    finally:
        orphan.terminate()
        orphan.wait(timeout=5)


def test_unregistered_repair_intent_is_not_assumed_safe_to_overlap(tmp_path):
    campaign, output = _paths(tmp_path)
    scheduler.save(output / "repairs/unregistered_orphan/intent.json", {"automatic_unknown_request_replay": False})
    calls = []
    scheduler.run_monitor(campaign, output, once=True,
        inspector=lambda target, **kw: _snapshot(target, issue="broken"),
        repairer=lambda *a, **kw: calls.append(True) or _receipt(output))
    assert calls == [], "missing process registration does not prove the previous repair terminated"


def test_crash_after_allocating_check_directory_does_not_block_future_checks(tmp_path):
    campaign, output = _paths(tmp_path)
    prior = output / "checks/000001/snapshot.json"
    scheduler.save(prior, {"interrupted_check": True})
    before = prior.read_bytes()
    state = scheduler.run_monitor(campaign, output, once=True,
        inspector=lambda target, **kw: _snapshot(target),
        repairer=lambda *a, **kw: pytest.fail("no repair needed"))
    assert state["checks"] >= 2 and prior.read_bytes() == before


def _fake_child(tmp_path, output, *, timeout=False, orphan=False):
    script = tmp_path / ("sleeping_repair.py" if timeout else "orphaning_repair.py" if orphan else "successful_repair.py")
    script.write_text('''import json, os, pathlib, signal, subprocess, sys, time
output = pathlib.Path(sys.argv[1])
prompt = sys.stdin.read()
directory = max((output / "repairs").iterdir(), key=lambda path: path.name)
proof = {"pid": os.getpid(), "pgid": os.getpgrp(),
    "credentials_removed": all(name not in os.environ for name in ("DEEPSEEK_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY", "FEDE_API_KEY")),
    "tmpdir": os.environ.get("TMPDIR"), "pycache": os.environ.get("PYTHONPYCACHEPREFIX"),
    "prompt_has_secret": "cpu-secret-env-fixture" in prompt}
if sys.argv[2] == "timeout":
    def stop(signum, frame):
        (output / "repair_sigterm_seen").write_text(str(signum))
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
if sys.argv[2] in {"timeout", "orphan"}:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    proof["child_identity"] = {"pid": child.pid,
        "start_ticks": int(pathlib.Path(f"/proc/{child.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]),
        "boot_id": pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
(output / "child_proof.json").write_text(json.dumps(proof))
if sys.argv[2] == "timeout":
    time.sleep(60)
else:
    (directory / "response.json").write_text(json.dumps({"status":"no_action_needed", "summary":"CPU fixture", "changes":[], "campaign":"CPU fixture", "needs_user_action":False, "evidence_refs":[]}))
''')
    return [sys.executable, str(script), str(output), "timeout" if timeout else "orphan" if orphan else "success"]


def test_actual_fake_child_uses_separate_session_and_strips_credentials(tmp_path, monkeypatch):
    campaign, output = _paths(tmp_path)
    for name in ("DEEPSEEK_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY", "FEDE_API_KEY"):
        monkeypatch.setenv(name, "cpu-secret-env-fixture")
    snapshot = output / "snapshot.json"
    scheduler.save(snapshot, _snapshot(campaign, issue="broken"))
    receipt = scheduler.run_repair(output, campaign, snapshot, timeout=5,
                                   command=_fake_child(tmp_path, output))
    proof = scheduler.read(output / "child_proof.json")
    assert receipt["status"] == "no_action_needed" and receipt["exit_code"] == 0
    assert proof["pid"] == proof["pgid"] and proof["pgid"] != os.getpgrp()
    assert proof["credentials_removed"] is True and proof["prompt_has_secret"] is False
    assert Path(proof["tmpdir"]).is_relative_to(output)
    assert Path(proof["pycache"]).is_relative_to(output)
    assert "cpu-secret-env-fixture" not in (Path(receipt["directory"]) / "prompt.txt").read_text()
    assert scheduler.read(Path(receipt["directory"]) / "process.json")["identity"]["pid"] == proof["pid"]


def test_timeout_sigterm_reaches_only_owned_repair_group(tmp_path):
    campaign, output = _paths(tmp_path)
    experiment = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    child_identity = None
    try:
        identity = process_identity(experiment.pid)
        snapshot = output / "snapshot.json"
        scheduler.save(snapshot, _snapshot(campaign, issue="broken"))
        receipt = scheduler.run_repair(output, campaign, snapshot, timeout=.8,
            command=_fake_child(tmp_path, output, timeout=True))
        proof = scheduler.read(output / "child_proof.json")
        child_identity = proof["child_identity"]
        assert receipt["status"] == "unknown" and receipt["physical_campaign_replayed"] is False
        assert (output / "repair_sigterm_seen").read_text() == str(signal.SIGTERM)
        assert process_still_live(identity) and experiment.poll() is None
        assert not process_still_live(child_identity)
        registered = scheduler.read(Path(receipt["directory"]) / "process.json")["identity"]
        assert not process_still_live(registered)
    finally:
        experiment.terminate()
        experiment.wait(timeout=5)
        if child_identity and process_still_live(child_identity):
            os.kill(child_identity["pid"], signal.SIGTERM)


def test_fast_exited_repair_leader_does_not_leave_its_child_running(tmp_path):
    campaign, output = _paths(tmp_path)
    snapshot = output / "snapshot.json"
    scheduler.save(snapshot, _snapshot(campaign, issue="broken"))
    child_identity = None
    try:
        receipt = scheduler.run_repair(output, campaign, snapshot, timeout=5,
            command=_fake_child(tmp_path, output, orphan=True))
        child_identity = scheduler.read(output / "child_proof.json")["child_identity"]
        assert receipt["status"] == "no_action_needed" and receipt["exit_code"] == 0
        assert not process_still_live(child_identity)
    finally:
        if child_identity and process_still_live(child_identity):
            os.kill(child_identity["pid"], signal.SIGTERM)


def test_default_repair_route_records_launch_failure_without_codex_dispatch(tmp_path, monkeypatch):
    campaign, output = _paths(tmp_path)
    snapshot = output / "snapshot.json"
    scheduler.save(snapshot, _snapshot(campaign, issue="broken"))
    captured = {}

    def unavailable(command, **kwargs):
        captured.update(command=command, env=kwargs["env"], new_session=kwargs["start_new_session"])
        raise FileNotFoundError("CPU launch fixture; no executable was started")

    monkeypatch.setattr(scheduler.subprocess, "Popen", unavailable)
    monkeypatch.setenv("OPENAI_API_KEY", "cpu-secret-env-fixture")
    receipt = scheduler.run_repair(output, campaign, snapshot, timeout=5)
    command = captured["command"]
    assert command[0] == "codex" and command[command.index("--model") + 1] == "gpt-6.1-sol"
    assert "--ephemeral" in command and 'model_reasoning_effort="medium"' in command
    assert captured["new_session"] is True and "OPENAI_API_KEY" not in captured["env"]
    assert receipt["status"] == "blocked" and receipt["error_type"] == "FileNotFoundError"
    assert scheduler.read(Path(receipt["directory"]) / "receipt.json") == receipt


def test_singleton_lock_rejects_another_monitor_before_inspection(tmp_path):
    import fcntl

    campaign, output = _paths(tmp_path)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            scheduler.run_monitor(campaign, output, once=True,
                inspector=lambda *a, **kw: pytest.fail("another monitor already holds the lock"),
                repairer=lambda *a, **kw: pytest.fail("must not launch repair"))
    assert not (output / "process.json").exists()


def test_prompt_preserves_frozen_source_roots_and_forbids_secret_echo(tmp_path):
    campaign, output = _paths(tmp_path)
    prompt = scheduler.repair_prompt(output, campaign, output / "snapshot.json")
    for guard in ("Never edit an active frozen source closure", "Never replay a model request with unknown outcome",
                  "Do not change task", "predicates", "Do not manufacture successful physical trajectories",
                  "Never echo keys", "GPT has no separate API", "Do not change the hourly interval",
                  "No Slack/email/messages", "Do not start a second", "TLS verification preserved"):
        assert guard in prompt
    assert "check once every hour" in prompt and "50 minutes" in prompt


def test_prior_receipt_is_redacted_before_becoming_a_new_prompt(tmp_path):
    campaign, output = _paths(tmp_path)
    secret = "cpu-fixture-prior-secret"
    prompt = scheduler.repair_prompt(output, campaign, output / "snapshot.json",
                                     {"summary": "Authorization: Bearer " + secret})
    assert secret not in prompt
