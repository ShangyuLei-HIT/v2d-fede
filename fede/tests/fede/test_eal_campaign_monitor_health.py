"""CPU-only health checks; no model or native worker dispatch."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from fede.eal.native_certification import process_identity
from fede.eal.schema import sha256
from tools.fede import eal_campaign_monitor_health as health


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def campaign(tmp_path):
    root = tmp_path / "campaign"
    identity = process_identity()
    models = []
    for model, tag in (("gpt-6.1-sol", "gpt"), ("deepseek-v4.1-flash", "deepseek")):
        config = root / tag / "config.json"
        write(config, {"round_ids": {"cap": "cap_round", "aspire": "aspire_round"},
                       "agent_snapshots": {a: {"archive_root": str(root / tag / (a + "_archive"))}
                                           for a in ("cap", "aspire")}})
        models.append({"model": model, "config": str(config), "campaign_output": str(root / tag / "run")})
    write(root / "manifest.json", {"models": models})
    write(root / "supervisor/status.json", {"status": "running", "pid": identity["pid"]})
    write(root / "background_launch.json", {"identity": identity})
    return root


def episode(root, case="case_1", *, report=None, result=None, policy_seconds=10000):
    directory = root / "gpt/run/episodes" / case
    native = directory / "native"
    write(directory / "intent.json", {"case": case})
    budget = {"setup_wall_seconds": 1000, "policy_wall_seconds": policy_seconds,
              "finalize_wall_seconds": 1000, "watchdog_grace_seconds": 5}
    write(native / "native_request.json", {"effective_budget": budget})
    write(native / "process.json", {"identity": process_identity()})
    write(native / "budget_policy_start.json", {"budget_hash": sha256(budget),
        "policy_started_monotonic": time.monotonic() - 10, "setup_wall_seconds": 3})
    if report is not None:
        write(native / "agent_trial/report.json", report)
    if result is not None:
        write(native / "result.json", result)
    return directory


def test_stale_supervisor_status_with_real_native_progress_is_healthy(campaign):
    e = episode(campaign, report={"callback_count": 2, "returned_native_commands": 1,
                                 "program_revisions": [1]})
    edges = e / "native/native_edges.jsonl"
    edges.write_text(json.dumps({"phase": "commit", "physics_tick_end": 300}) + "\n")
    os.utime(campaign / "supervisor/status.json", (1, 1))
    snapshot = health.inspect_campaign(campaign)
    assert snapshot["healthy"] is True
    assert snapshot["complete"] is False
    assert snapshot["active_trial"]["native_edges"]["last_committed_physics_tick"] == 300
    assert snapshot["active_trial"]["native_process_alive"] is True


def test_pid_reuse_is_rejected_even_with_live_pid(campaign):
    bad = process_identity()
    bad["start_ticks"] += 1
    write(campaign / "background_launch.json", {"identity": bad})
    snapshot = health.inspect_campaign(campaign)
    assert snapshot["supervisor_alive"] is False
    assert "supervisor_process_not_live" in snapshot["issues"]


@pytest.mark.parametrize("result", [
    {"status": "failed", "failure_class": "physics_unstable"},
    {"status": "failed", "failure_class": "budget_exhausted"},
    {"status": "valid", "task_success": False},
    {"status": "failed", "failure_class": "dependency_error", "reason": "TrialProgramError: generated source rejected"},
])
def test_ordinary_outcomes_do_not_trigger_repairs(campaign, result):
    episode(campaign, result=result)
    assert health.inspect_campaign(campaign)["healthy"] is True


def test_new_unknown_provider_failure_is_durable_and_deduplicated(campaign):
    e = episode(campaign)
    write(e / "native/provider_usage/000001_failure.json", {
        "error_type": "ProviderTimeout", "reason": "timed out", "reserved_usage_retained": True})
    first = health.inspect_campaign(campaign, now=1000)
    assert "new_provider_transport_failure" in first["issues"]
    assert first["models"][0]["provider_unknown_requests"] == 1
    second = health.inspect_campaign(campaign, previous=first, now=2000)
    assert second["healthy"] is True
    assert second["models"][0]["provider_failures"] == 1
    assert first["observed_problem_keys"] == second["observed_problem_keys"]
    assert second["automatic_replay"] is False


def test_new_dependency_failure_is_audited(campaign):
    episode(campaign, result={"status": "failed", "failure_class": "dependency_error",
                              "reason": "source changed during native execution"})
    result = health.inspect_campaign(campaign)
    assert "new_native_infrastructure_failure" in result["issues"]


def test_no_progress_for_hour_within_frozen_deadline_is_not_a_hang(campaign):
    episode(campaign, policy_seconds=10000)
    first = health.inspect_campaign(campaign, now=1000)
    second = health.inspect_campaign(campaign, first, now=4600)
    assert second["healthy"] is True


def test_no_progress_for_hour_beyond_frozen_deadline_is_reported(campaign, monkeypatch):
    e = episode(campaign, policy_seconds=1)
    first = health.inspect_campaign(campaign, now=1000)
    second = health.inspect_campaign(campaign, first, now=4600)
    assert "no_native_progress_beyond_frozen_phase_deadline" in second["issues"]
    assert not list(e.glob("**/watchdog_stop.json"))  # checker itself did not stop it


def test_cap_report_counters_are_read_without_aspire_field_names(campaign):
    episode(campaign, report={"program_decisions": 8, "commands_emitted": 6,
                              "program_revisions": [1, 2]})
    active = health.inspect_campaign(campaign)["active_trial"]
    assert active["callback_count"] == 8
    assert active["returned_native_commands"] == 6


def test_edge_tail_is_bounded_and_handles_partial_last_row(tmp_path):
    path = tmp_path / "edges.jsonl"
    path.write_bytes(b"x" * (health.MAX_EDGE_TAIL * 2)
                     + b'\n{"phase":"commit","physics_tick_end":42}\n{"phase":')
    progress = health._edge_progress(path)
    assert progress["bytes"] > health.MAX_EDGE_TAIL * 2
    assert progress["last_committed_physics_tick"] == 42


def test_stopped_incomplete_campaign_is_not_done(campaign):
    write(campaign / "supervisor/status.json", {"status": "stopped"})
    snapshot = health.inspect_campaign(campaign)
    assert snapshot["complete"] is False
    assert "supervisor_stopped_before_full_matrix" in snapshot["issues"]


def test_terminal_claim_with_no_cases_is_not_complete(campaign):
    write(campaign / "supervisor/status.json", {"status": "complete"})
    snapshot = health.inspect_campaign(campaign)
    assert snapshot["complete"] is False
    assert "supervisor_complete_with_incomplete_matrix" in snapshot["issues"]
    assert "round_seal_verification_failed" in snapshot["issues"]


def test_complete_accounting_with_unclosed_physical_case_is_complete(campaign, monkeypatch):
    manifest = json.loads((campaign / "manifest.json").read_text())
    for model in manifest["models"]:
        run = Path(model["campaign_output"])
        for index in range(144):
            e = run / "episodes" / f"case_{index}"
            for name in ("intent.json", "comparison_commit.json", "native/result.json"):
                write(e / name, {"status": "valid"})
        write(run / "summary.json", {"status": "complete", "all_trials_accounted": True,
                                      "committed_episodes": 144, "physical_matrix_complete": False})
        cfg = json.loads(Path(model["config"]).read_text())
        for agent, snapshot in cfg["agent_snapshots"].items():
            write(Path(snapshot["archive_root"]) / "rounds" / cfg["round_ids"][agent] / "round_seal.json",
                  {"status": "complete", "N_planned": 72, "N_closed": 71})
    monkeypatch.setattr(health, "_verify_round_seal", lambda *args: {"verification": "fixture_only"})
    write(campaign / "supervisor/status.json", {"status": "complete"})
    (campaign / "supervisor/lifecycle.jsonl").write_text("{}\n")
    write(campaign / "supervisor/supervisor_seal.json", {
        "status": "complete", "status_sha256": health._hash(campaign / "supervisor/status.json"),
        "lifecycle_sha256": health._hash(campaign / "supervisor/lifecycle.jsonl")})
    snapshot = health.inspect_campaign(campaign)
    assert snapshot["complete"] is True
    assert snapshot["healthy"] is True
    assert all(m["physical_matrix_complete"] is False for m in snapshot["models"])
