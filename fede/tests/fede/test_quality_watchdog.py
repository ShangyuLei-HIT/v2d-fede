"""Safety checks for unattended retries that can spend real API budget."""
import importlib.util
import json
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[2] / "tools/fede/watch_quality_campaign.py"
SPEC = importlib.util.spec_from_file_location("quality_watchdog", PATH)
watcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(watcher)


@pytest.fixture
def campaign(tmp_path):
    (tmp_path / "status.json").write_text(json.dumps({"status": "partial", "pid": 12345}))
    (tmp_path / "quality.json").write_text(json.dumps({"counts": {
        "pending_cells": 2, "infra_affected_roots": 1}}))
    (tmp_path / "quality-plan.json").write_text(json.dumps({"configured_call_limit": 2}))
    return tmp_path, tmp_path / "config.toml", tmp_path / "watchdog.jsonl"


def test_live_driver_is_never_restarted(campaign, monkeypatch):
    monkeypatch.setattr(watcher, "driver_alive", lambda pid: True)
    monkeypatch.setattr(watcher, "provider_probe", lambda *args: pytest.fail("unnecessary API call"))
    assert watcher.check_once(*campaign) is False
    assert json.loads(campaign[2].read_text().splitlines()[-1])["driver_alive"] is True


def test_dead_driver_waits_for_actual_chat_route(campaign, monkeypatch):
    monkeypatch.setattr(watcher, "driver_alive", lambda pid: False)
    monkeypatch.setattr(watcher, "provider_probe", lambda *args: ("route_unavailable", None))
    monkeypatch.setattr(watcher, "launch_resume", lambda *args: pytest.fail("provider unavailable"))
    assert watcher.check_once(*campaign) is False
    assert json.loads(campaign[2].read_text().splitlines()[-1])["result"] == "route_unavailable"


def test_dead_driver_resumes_once_after_chat_success(campaign, monkeypatch):
    monkeypatch.setattr(watcher, "driver_alive", lambda pid: False)
    monkeypatch.setattr(watcher, "provider_probe", lambda *args: ("ok", 200))
    launches = []
    monkeypatch.setattr(watcher, "launch_resume", lambda *args: launches.append(args) or 9876)
    assert watcher.check_once(*campaign) is False
    assert len(launches) == 1
    assert json.loads(campaign[2].read_text().splitlines()[-1])["pid"] == 9876


def test_budget_ceiling_blocks_probe_and_restart(campaign, monkeypatch):
    (campaign[0] / "provider_calls.jsonl").write_text(
        '{"event":"reserved"}\n{"event":"reserved"}\n')
    monkeypatch.setattr(watcher, "driver_alive", lambda pid: False)
    monkeypatch.setattr(watcher, "provider_probe", lambda *args: pytest.fail("budget already spent"))
    assert watcher.check_once(*campaign) is False
    assert json.loads(campaign[2].read_text().splitlines()[-1])["event"] == "budget_limit"


def test_unresolved_physical_evidence_does_not_redraw_samples(campaign, monkeypatch):
    (campaign[0] / "quality.json").write_text(json.dumps({
        "counts": {"pending_cells": 0, "execution_incomplete": 1},
        "records": [{"status": "infra_error", "physical_attempts": 2}]}))
    monkeypatch.setattr(watcher, "driver_alive", lambda pid: False)
    monkeypatch.setattr(watcher, "provider_probe", lambda *args: pytest.fail("requires evidence repair"))
    assert watcher.check_once(*campaign) is False
    assert json.loads(campaign[2].read_text().splitlines()[-1])["event"] == "unresolved_evidence_requires_repair"


def test_driver_complete_does_not_hide_unresolved_infrastructure(campaign, monkeypatch):
    (campaign[0] / "status.json").write_text('{"status":"complete"}')
    monkeypatch.setattr(watcher, "driver_alive", lambda pid: False)
    monkeypatch.setattr(watcher, "provider_probe", lambda *args: ("auth_failure", 401))
    assert watcher.check_once(*campaign) is False
    assert json.loads(campaign[2].read_text().splitlines()[-1])["result"] == "auth_failure"


def test_derived_campaign_uses_explicit_saved_plan_entry(campaign, monkeypatch):
    monkeypatch.setattr(watcher, "driver_alive", lambda pid: False)
    monkeypatch.setattr(watcher, "provider_probe", lambda *args: ("ok", 200))
    launches = []
    monkeypatch.setattr(watcher, "launch_resume",
                        lambda *args, **kwargs: launches.append((args, kwargs)) or 9876)
    tool = Path("/workspace/tools/fede/subset_quality_campaign.py")
    prefixes = ("src/fede/eal/", "src/fede/robots/")
    assert watcher.check_once(*campaign, resume_tool=tool,
                              allow_source_prefixes=prefixes) is False
    assert launches[0][1] == {"resume_tool": tool, "allow_source_prefixes": prefixes}


def test_saved_plan_driver_is_recognized_as_alive(monkeypatch):
    monkeypatch.setattr(watcher.os, "kill", lambda *args: None)
    monkeypatch.setattr(Path, "read_bytes", lambda self:
                        b"python\0tools/fede/subset_quality_campaign.py\0--resume\0")
    assert watcher.driver_alive(12345) is True
