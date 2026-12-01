"""Legacy telemetry never invents finer measurements or task successes."""
import json
from pathlib import Path

import pytest

from tools.fede import watch_workflow_timing as watch


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def root(tmp_path, *, purpose="search"):
    directory = tmp_path / "full_workflow/H0000/cap/actors/logistics_sorting_s01__g1_dex3__r1__cap"
    directory /= "search_native/initial/seed_51" if purpose == "search" else "evaluation"
    write(directory / "intent.json", {"purpose": purpose, "candidate_id": "initial", "episode": {
        "episode_id": "physical", "scene_id": "logistics_sorting_s01", "task": "logistics_sorting",
        "robot": "g1_dex3", "agent": "cap", "repetition": 1},
        "execution_binding": {"physical_episode_id": "physical", "budget_hash": "hash"}})
    return directory


def test_missing_physics_and_network_are_null_not_residual_wall(tmp_path, monkeypatch):
    directory = root(tmp_path)
    write(directory / "native/result.json", {"status": "valid", "lifecycle": {"wall_seconds": 100}})
    write(directory / "native/budget_phase_timings.json", {"setup_wall_seconds": 10, "policy_wall_seconds": 80,
                                                         "finalize_wall_seconds": 10})
    row = watch.root_row(directory / "intent.json", 1000)
    assert row["policy_non_provider_wall_seconds"] == 80
    assert row["physics_step_wall_seconds"] is None
    assert row["network_only_seconds"] is None
    assert row["strict_success"] is None
    assert row["task_id"] == "logistics_sorting_s01__g1_dex3__r1__cap"


def test_live_clock_uses_worker_process_identity_and_exact_intervals(tmp_path, monkeypatch):
    directory = root(tmp_path)
    write(directory / "native/native_request.json", {"effective_budget": {"physics_hz": 1000}})
    write(directory / "native/budget_policy_start.json", {"policy_started_monotonic": 100, "setup_wall_seconds": 20})
    write(directory / "native/worker_identity.json", {"process": {"pid": 123}})
    monkeypatch.setattr(watch, "live", lambda identity: identity == {"pid": 123})
    monkeypatch.setattr(watch, "proc_sample", lambda identity: {"cpu_seconds_since_process_start": 1})
    monkeypatch.setattr(watch.time, "monotonic", lambda: 150)
    monkeypatch.setattr(watch, "read_provider_wait_clock", lambda *a: {"valid": True, "provider_wait_seconds": 30})
    row = watch.root_row(directory / "intent.json", 1000)
    assert row["state"] == "running"
    assert row["policy_raw_wall_seconds"] == 50
    assert row["policy_non_provider_wall_seconds"] == 20
    assert row["network_only_seconds"] is None


def test_incomplete_provider_request_remains_unknown_and_is_not_zero(tmp_path):
    directory = root(tmp_path)
    write(directory / "native/agent_trial/generation/000000/request.json", {"model": "gpt-6.1-sol"})
    rows = watch.provider_rows(tmp_path, [{"root_path": str(directory)}])
    assert len(rows) == 1
    assert rows[0]["state"] == "awaiting_or_unknown"
    assert rows[0]["provider_latency_seconds"] is None
    assert rows[0]["network_only_seconds"] is None


def test_search_verifier_and_outer_requests_retain_round_attribution(tmp_path):
    names = (("proposal_requests/task/r00", "candidate_generation"),
             ("verifier_requests/task/skill_v00", "verifier_program_generation"),
             ("outer_update/proposal_0", "outer_agent_strategy_generation"))
    for name, _ in names:
        write(tmp_path / "full_workflow/H0002" / name / "request.json", {"model": "gpt-6.1-sol"})
    rows = watch.provider_rows(tmp_path, [])
    assert len(rows) == 3 and {row["stage"] for row in rows} == {stage for _, stage in names}
    assert all(row["round_id"] == "H0002" and row["physical_episode_id"] is None for row in rows)


def test_throughput_excludes_search_and_invalid_evaluations(tmp_path, monkeypatch):
    search = root(tmp_path)
    evaluation = root(tmp_path, purpose="evaluation")
    for directory in (search, evaluation):
        write(directory / "native/result.json", {"status": "valid", "lifecycle": {"wall_seconds": 10}})
    write(search / "comparison_result.json", {"valid_for_metrics": True, "task_success": True})
    write(evaluation / "comparison_result.json", {"valid_for_metrics": False, "task_success": True})
    write(tmp_path / "workflow_supervisor.json", {"registered_unix": 100, "identity": {}})
    monkeypatch.setattr(watch.time, "time", lambda: 3700)
    result = watch.collect(tmp_path, tmp_path / "reports")
    assert result["successful_evaluations"] == 0
    assert result["successful_evaluation_trajectories_per_hour_so_far"] == 0
    assert result["physical_roots_by_purpose"] == {"evaluation": 1, "search": 1}


def test_quota_failure_propagates(tmp_path, monkeypatch):
    def quota(*args):
        raise OSError(122, "quota exceeded")
    monkeypatch.setattr(watch, "_atomic_json", quota)
    with pytest.raises(OSError) as caught:
        watch.collect(tmp_path, tmp_path / "reports")
    assert caught.value.errno == 122


def test_fine_refresh_uses_execution_cohort_and_cached_report(tmp_path, monkeypatch):
    from tools.fede import report_workflow_timing
    (tmp_path / "timing").mkdir()
    (tmp_path / "full_workflow").mkdir()
    (tmp_path / "recording_qualification_evidence").mkdir()
    output = tmp_path / "reports"
    output.mkdir()
    calls = []
    def report(inputs):
        calls.append(inputs)
        return {"event_count": 1, "spans": [{"large": "raw event"}],
                "phases": [], "roots": [], "rounds": [], "tasks": []}
    monkeypatch.setattr(report_workflow_timing, "summarize_timing", report)
    first = watch.collect_fine_timings(tmp_path, output, 1000)
    assert calls == [[tmp_path / "timing", tmp_path / "full_workflow"]]
    assert "spans" not in first and first["raw_spans_retained_in_input_files"]
    monkeypatch.setattr(watch, "mtime", lambda p: 1000)
    assert watch.collect_fine_timings(tmp_path, output, 1050) == first
    assert len(calls) == 1
