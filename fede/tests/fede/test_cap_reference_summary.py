from __future__ import annotations

import json

from tools.fede.summarize_cap_reference import Sources, relay_summary, summarize, write_reports


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n")


def setup_reference(tmp_path):
    reference, relay = tmp_path / "reference", tmp_path / "relay"
    write(reference / "execution_registration.json", {"task": "two_arm_handover", "seed": 101,
        "runner_timeout_s": 1000, "native_horizon": 5000, "started_unix": 100.,
        "relay": {"model": "gpt-6.1-sol", "reasoning_effort": "medium"}})
    relay.mkdir()
    return reference, relay


def test_timeout_and_second_attempt_infra_without_summary_is_not_zero_of_one(tmp_path):
    reference, relay = setup_reference(tmp_path)
    write(reference / "lifecycle.json", {"exit_code": 1, "wall_seconds": 1658.24})
    (reference / "console.log").write_text("Trial 101: soft timeout after 1000s, interrupting worker\n"
        "Trial 101: timeout on attempt 1/2, retrying\nrequests.ReadTimeout: timeout=500\n")
    trial = reference / "model/trials_seed101/trial_101_sandboxrc_1_reward_0.100_taskcompleted_0"
    trial.mkdir(parents=True)
    (trial / "summary.txt").write_text("Trial 101 timed out after 1000 seconds.\nTask Completed: False\n")
    write(trial / "trace.json", [{"step": 0, "function": "get_observation"}, {"step": 1, "function": "goto_pose"}])
    result, _, _ = summarize(reference, relay)
    assert result["status"] == "incomplete" and result["finalized"] is False
    assert result["task_completed"] is None
    assert result["native_task_success_count"] is None and result["native_task_success_rate"] is None
    assert result["soft_timeout_events"] == 1
    assert result["trial_observations"][0]["classification"] == "truncated_unscored"
    assert result["trial_observations"][0]["api_call_count"] == 2
    assert result["native_action_count"] is None
    assert result["physical_episode_ids"] is None


def test_running_artifact_is_not_a_finalized_verdict(tmp_path):
    reference, relay = setup_reference(tmp_path)
    result, _, _ = summarize(reference, relay)
    assert result["status"] == "running"
    assert not result["finalized"] and result["task_completed"] is None


def test_final_official_json_keeps_sandbox_success_separate(tmp_path):
    reference, relay = setup_reference(tmp_path)
    write(reference / "lifecycle.json", {"exit_code": 0, "wall_seconds": 100.})
    write(reference / "summary.json", {"executed_trials": 1, "task_completed_count": 0, "success_count": 1})
    result, _, _ = summarize(reference, relay)
    assert result["finalized"] and result["task_completed"] is False
    assert result["native_task_success_count"] == 0
    assert result["official_aggregate"]["sandbox_success_count"] == 1


def test_relay_terminal_cancellation_pending_and_latency_denominators(tmp_path):
    for index, state, duration in [(1, "completed", 10.), (2, "completed", 30.), (3, "cancelled", 600.), (4, "running", None)]:
        directory = tmp_path / f"request_{index}"
        write(directory / "request_meta.json", {"model_requested": "official-alias", "model_used": "gpt-6.1-sol"})
        events = [{"state": "submitted", "at_unix": 100., "at_monotonic": 1.},
                  {"state": state, "at_unix": 100. + (duration or 1.), "at_monotonic": 1. + (duration or 1.)}]
        if state == "cancelled":
            events.insert(1, {"state": "cancel_requested", "at_unix": 699., "at_monotonic": 600.})
            events[-1]["cancellation_confirmed"] = True
        (directory / "lifecycle.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
        if state == "completed":
            write(directory / "command.json", {"duration_s": duration})
            write(directory / "response_meta.json", {"usage": {}})
    summary = relay_summary(tmp_path, Sources(), observed_unix=800.)
    assert summary["completed_latency"]["median_seconds"] == 20.
    assert summary["completed_latency"]["count"] == 2
    assert summary["terminal_request_latency"]["cumulative_seconds"] == 640.
    assert summary["state_counts"] == {"completed": 2, "cancelled": 1, "running": 1}
    assert summary["confirmed_cancelled_count"] == 1
    assert summary["pending_request_ids"] == ["request_4"]
    assert summary["timing_is_cumulative_per_request_not_process_wall"]


def test_rebuild_preserves_old_incomplete_projection_and_source_bytes(tmp_path):
    reference, relay = setup_reference(tmp_path)
    (reference / "console.log").write_text("original timeout evidence")
    result, timing, sources = summarize(reference, relay)
    write_reports(reference, result, timing, sources)
    previous = json.loads((reference / "validation_result.json").read_text())
    (reference / "console.log").write_text("official process later finalized")
    write(reference / "lifecycle.json", {"exit_code": 0, "wall_seconds": 20.})
    write(reference / "summary.json", {"executed_trials": 1, "task_completed_count": 1})
    result, timing, sources = summarize(reference, relay)
    write_reports(reference, result, timing, sources)
    assert json.loads((reference / "validation_result.json").read_text())["task_completed"] is True
    old_revisions = [json.loads(path.read_text()) for path in (reference / "summary_revisions").glob("validation_result_*.json")]
    assert previous in old_revisions
    blob = reference / previous["captured_source_blobs"][str((reference / "console.log").resolve())]
    import base64
    assert base64.b64decode(json.loads(blob.read_text())["base64"]) == b"original timeout evidence"


def test_native_429_and_per_root_timeout_retry_are_reported_from_receipts(tmp_path):
    reference, relay = setup_reference(tmp_path)
    directory = relay / "request_100000000000_fixture"
    write(directory / "request_meta.json", {"model_requested": "upstream-alias", "model_used": "gpt-6.1-sol"})
    write(directory / "events.json", [{"method": "error", "params": {"error": {
        "codexErrorInfo": {"responseStreamDisconnected": {"httpStatusCode": 429}}}}}])
    write(directory / "error.json", {"type": "RelayRateLimitError"})
    archive = tmp_path / "archive"
    write(archive / "rounds/r0/round_manifest.json", {"round_id": "r0", "agent_revision": "agent-a",
        "cases": [{"task": "two_arm_handover", "execution_seed": 101}],
        "protocol": {"max_timeout_retries": 1, "native_horizon_steps": 5000,
                     "information_role": "offline_data_engine", "model": "gpt-6.1-sol"}})
    write(archive / "rounds/r0/driver_config.json", {"session_template": {
        "session_limits": {"max_wall_seconds": 1000.}, "contracts": {"budget": {}}}})
    result, timing, _ = summarize(reference, relay, round_archive=archive)
    assert timing["requests_with_native_429"] == [directory.name]
    row = result["fede_comparison"]["rounds"][0]
    assert row["native_horizon"] == 5000
    assert row["total_wall_seconds_per_root"] == 1000.
    assert row["maximum_case_wall_seconds"] == 2000.
    assert row["automatic_timeout_retry"] is True
    assert result["fede_comparison"]["same_benchmark_condition"] is False
