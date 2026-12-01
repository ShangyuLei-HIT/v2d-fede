"""All native/provider results are explicit unit fixtures, not real experiments."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from fede.providers.base import ProviderTimeout
from fede.rsi.program import freeze_config
from fede.rsi.round_archive import RoundArchive, digest, read, snapshot_agent, write_once
from tools.fede import run_cap_agent_round as driver


@pytest.fixture
def experiment(tmp_path):
    workspace = tmp_path / "workspace"
    source = workspace / "tools/fede/cap_agent_strategy.py"
    source.parent.mkdir(parents=True)
    source.write_text("VERSION = 0\n")
    root = tmp_path / "archive"
    agent = snapshot_agent(root, workspace, ["tools/fede/cap_agent_strategy.py"], {"model": "unit-fixture"})
    template = {"backend": "aspire_robosuite", "task": "two_arm_handover", "evidence_mode": "native",
        "model": "unit-fixture", "reasoning_effort": "medium", "attempt_wall_seconds": 1000.,
        "generation_timeout_seconds": 1000., "session_limits": {"max_wall_seconds": 1000.},
        "session_finalize_reserve_seconds": 5., "release_min_successes": 1,
        "dependencies": {"strategy.py": str(source)},
        "contracts": {key: {"version": "unit-fixture"} for key in ("action_contract", "information_contract", "grader", "runtime", "harness")},
        "cases": [{"case_id": "seed101", "task": "two_arm_handover", "scene_seed": 101, "execution_seed": 101,
                   "scene_manifest_hash": "sha256:" + "a" * 64, "asset_family": "unit-fixture", "condition": "offline"}]}
    template["contracts"]["budget"] = {"session_wall_seconds": 1000.}
    protocol = {"slot_aggregation": "single_root_final_outcome", "case_total_wall_seconds": 1000.,
                "model": "unit-fixture", "reasoning_effort": "medium"}
    archive = RoundArchive(root)
    cases = freeze_config(template)["cases"]
    manifest = archive.initialize("round-0000", agent["agent_revision"], cases, protocol)
    return root, workspace, archive, manifest, template


def fake_generate(calls, *, program='print("unit-fixture")\n', elapsed=0.):
    def generate(session, **kwargs):
        calls.append(str(session.root))
        logical = session.root / "generation/bootstrap-000"
        response = {"text": json.dumps({"program": program, "hypothesis": "unit-fixture"}),
            "usage": {"input_tokens": 31, "output_tokens": 7}, "usage_is_exact": True,
            "provider_attempt_count": 1, "generation_wall_seconds": elapsed, "latency_s": elapsed}
        write_once(logical / "response.json", response)
        if elapsed:
            session.runtime.deadline.started_monotonic -= elapsed
            session.runtime.deadline.started_wall -= elapsed
            session.runtime.checkpoint("unit-fixture-generation-elapsed")
        session.learning.settle_costs("bootstrap-000", {"provider_calls": 1, "wall_seconds": elapsed,
                                                       "input_tokens": 31, "output_tokens": 7})
        return {"program": program, "hypothesis": "unit-fixture"}, {"response_sha256": digest(response)}
    return generate


def native_result(session, case, program, native, registration, *, timeout=False, success=False, write_result=True):
    native.mkdir(parents=True)
    (native / "host").mkdir()
    (native / "host/initial_state.npz").write_bytes(b"unit-fixture-initial-state")
    rows = [{"step": i, "simulator_step": i, "action": [float(i)] * 16, "qpos": [float(i)]} for i in range(1, 4)]
    (native / "host/trajectory.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    raw = {"schema": "fede.aspire.supervisor_result.v1" if timeout else "fede.aspire.paper-attempt.v1",
        "task": session.config["task"], "seed": case["execution_seed"], "program_hash": digest(program.read_bytes()),
        "agent_bundle_hash": session.config["agent_bundle_hash"], "program_bundle_hash": registration["bundle_hash"],
        "case_hash": case["case_hash"], "protocol_hash": session.protocol_hash,
        "budget_hash": session.config["contract_hashes"]["budget"], "execution_role": "round_evaluation",
        "physical_episode_id": registration["physical_episode_id"], "initial_state_hash": digest(b"fixture-initial"),
        "native_success": success if not timeout else None, "execution_complete": not timeout,
        "steps_executed": 3, "infrastructure_failure": timeout, "program_ok": not timeout}
    if write_result:
        write_once(native / "result.json", raw)
    write_once(native / "lifecycle.json", {"timed_out": timeout, "wall_seconds": 5.})
    return raw


def test_provider_timeout_is_nonphysical_ledger_and_no_replay(experiment, monkeypatch):
    root, workspace, archive, manifest, template = experiment
    calls = []

    def fail(session, **kwargs):
        calls.append(1)
        logical = session.root / "generation/bootstrap-000/provider_requests/actual-request"
        logical.mkdir(parents=True)
        (logical / "lifecycle.jsonl").write_text('{"state":"running"}\n{"state":"unknown"}\n')
        raise ProviderTimeout("unit-fixture provider timeout before case budget exhausted")

    monkeypatch.setattr(driver, "generate", fail)
    monkeypatch.setattr(driver, "_run_scoped_case", lambda *args: pytest.fail("no physical launch"))
    row = driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert row["physical_episode_id"] is None and row["native_action_count"] == 0
    assert not row["timeout_retry_eligible"] and not row["usage_is_exact"]
    assert row["provider_calls"] == 1
    archive.record("round-0000", row)
    metrics = archive.seal("round-0000")
    assert metrics["N_planned"] == 1 and metrics["N_closed"] == 0 and metrics["physical_roots"] == 0
    assert driver.execute_case(root, manifest, template, manifest["cases"][0], workspace) == row
    assert calls == [1]


def test_native_child_quota_error_blocks_resume_before_another_provider_request(experiment, monkeypatch):
    root, workspace, _, manifest, template = experiment
    calls = []
    monkeypatch.setattr(driver, "generate", fake_generate(calls))

    def quota(_session, case, program, native, registration, runtime):
        write_once(native / "result.json", {"error": {"errno": 122, "type": "OSError"}})

    monkeypatch.setattr(driver, "_run_scoped_case", quota)
    with pytest.raises(OSError) as first:
        driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert first.value.errno == 122 and len(calls) == 1
    with pytest.raises(OSError) as second:
        driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert second.value.errno == 122 and len(calls) == 1


def test_static_code_rejection_keeps_exact_usage_without_fictional_root(experiment, monkeypatch):
    root, workspace, archive, manifest, template = experiment
    calls = []
    monkeypatch.setattr(driver, "generate", fake_generate(calls, program="import os\n"))
    monkeypatch.setattr(driver, "_run_scoped_case", lambda *args: pytest.fail("invalid source cannot launch"))
    row = driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert row["physical_episode_id"] is None and row["input_tokens"] == 31 and row["output_tokens"] == 7
    archive.record("round-0000", row)
    assert archive.seal("round-0000")["counts"]["zero_action_error"] == 1


def test_generation_and_native_share_one_total_deadline(experiment, monkeypatch):
    root, workspace, archive, manifest, template = experiment
    calls, limits = [], []
    monkeypatch.setattr(driver, "generate", fake_generate(calls, elapsed=400.))

    def native(session, case, program, output, registration, runtime):
        limits.append(runtime.deadline.limit_s)
        assert runtime.remaining() <= 595.
        native_result(session, case, program, output, registration)

    monkeypatch.setattr(driver, "_run_scoped_case", native)
    row = driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert 590. < limits[0] <= 595.
    assert row["wall_seconds"] >= 400.
    assert row["physical_episode_id"] and row["native_action_count"] == 3
    archive.record("round-0000", row)
    assert archive.seal("round-0000")["F0"] == 1


def test_native_exception_preserves_root_and_only_contiguous_reliable_prefix(experiment, monkeypatch):
    root, workspace, archive, manifest, template = experiment
    monkeypatch.setattr(driver, "generate", fake_generate([]))

    def crash(session, case, program, native, registration, runtime):
        native_result(session, case, program, native, registration, write_result=False)
        with (native / "host/trajectory.jsonl").open("a") as handle:
            handle.write('{"step": 4, "action": [')
        raise RuntimeError("unit-fixture native worker exited after action 3")

    monkeypatch.setattr(driver, "_run_scoped_case", crash)
    row = driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert row["physical_episode_id"] is not None and row["native_action_count"] is None
    assert row["last_reliable_tick"] is None and not row["native_terminal_confirmed"]
    raw = read(row["raw_receipt_path"])
    assert raw["native_action_accounting"]["observed_lower_bound"] == 3
    assert raw["native_action_accounting"]["exact"] is False
    assert Path(raw["reliable_prefix"]["prefix_path"]).read_text().count("\n") == 3
    archive.record("round-0000", row)
    assert archive.seal("round-0000")["physical_roots"] == 1


@pytest.mark.parametrize("committed_result", [False, True])
def test_crash_resume_never_replays_native_or_regenerates_program(experiment, monkeypatch, committed_result):
    root, workspace, archive, manifest, template = experiment
    calls = []
    monkeypatch.setattr(driver, "generate", fake_generate(calls))

    def interrupted(session, case, program, native, registration, runtime):
        native_result(session, case, program, native, registration, success=True, write_result=committed_result)
        raise KeyboardInterrupt("unit-fixture driver died before final receipt")

    monkeypatch.setattr(driver, "_run_scoped_case", interrupted)
    with pytest.raises(KeyboardInterrupt):
        driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    monkeypatch.setattr(driver, "_run_scoped_case", lambda *args: pytest.fail("registered native work cannot replay"))
    row = driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert len(calls) == 1 and row["physical_episode_id"] is not None
    assert row["task_success"] is (True if committed_result else None)
    archive.record("round-0000", row)
    assert archive.seal("round-0000")["physical_roots"] == 1


def test_timeout_only_retry_retains_two_roots_and_uses_independent_sessions(experiment, monkeypatch):
    root, workspace, _, _, template = experiment
    calls, native_calls = [], []
    monkeypatch.setattr(driver, "generate", fake_generate(calls))

    def native(session, case, program, output, registration, runtime):
        native_calls.append(registration["physical_episode_id"])
        native_result(session, case, program, output, registration, timeout=len(native_calls) == 1, success=True)

    monkeypatch.setattr(driver, "_run_scoped_case", native)
    config = {"session_template": template, "protocol": {"slot_aggregation": "last_timeout_retry_root",
        "max_timeout_retries": 1, "case_total_wall_seconds": 1000., "model": "unit-fixture", "reasoning_effort": "medium"}}
    agent = snapshot_agent(root, workspace, ["tools/fede/cap_agent_strategy.py"], {"model": "unit-fixture", "round": "retry"})
    metrics = driver.run(config, root, "round-retry", agent["agent_revision"], workspace=workspace)
    assert metrics["N_planned"] == 1 and metrics["physical_roots"] == 2 and metrics["attempts"] == 2
    assert metrics["S0"] == 1 and metrics["Sr"] == 0
    assert len(calls) == 2 and calls[0] != calls[1] and len(set(native_calls)) == 2
    assert all("attempt-" in path for path in calls)
    assert metrics["exact_input_tokens"] == 62 and metrics["provider_calls"] == 2


def test_protocol_refuses_doubled_or_unfrozen_budget_and_cross_round_resources(experiment):
    _, _, _, _, template = experiment
    config = {"session_template": template, "protocol": {"slot_aggregation": "single_root_final_outcome",
        "case_total_wall_seconds": 1000.}}
    driver._validate_protocol(config)
    wrong = copy.deepcopy(config)
    wrong["session_template"]["session_limits"]["max_wall_seconds"] = 2000.
    with pytest.raises(ValueError, match="share"):
        driver._validate_protocol(wrong)
    wrong = copy.deepcopy(config)
    wrong["memory_snapshot"] = {"other_agent_intermediate_failure": "must not leak"}
    with pytest.raises(ValueError, match="empty initial"):
        driver._validate_protocol(wrong)


def test_saved_transport_response_restores_exact_usage_without_new_model_request(experiment, monkeypatch):
    from tools.fede.run_cap_continuous import generate as actual_generate
    root, workspace, archive, manifest, template = experiment
    calls = []

    def interrupted(session, **kwargs):
        calls.append(1)
        logical = session.root / "generation/bootstrap-000"
        actual = logical / "provider_requests/actual-request"
        actual.mkdir(parents=True)
        (actual / "lifecycle.jsonl").write_text('{"state":"running"}\n')
        response = {"text": json.dumps({"program": 'print("fixture")\n', "hypothesis": "fixture"}),
                    "usage_is_exact": True, "usage": {"input_tokens": 101, "output_tokens": 23}, "latency_s": 2.}
        write_once(actual / "response.json", response)
        write_once(logical / "request.json", {"model": "unit-fixture"})
        write_once(logical / "registration.json", {"parent_revision_id": None})
        raise KeyboardInterrupt("saved transport response before caller publication")

    monkeypatch.setattr(driver, "generate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    monkeypatch.setattr(driver, "generate", actual_generate)
    monkeypatch.setattr("fede.providers.codex_cli.CodexCLIProvider", lambda **kwargs: pytest.fail("no new model request"))
    monkeypatch.setattr(driver, "_run_scoped_case", lambda session, case, program, native, registration, runtime:
        native_result(session, case, program, native, registration, success=True))
    row = driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert calls == [1] and row["provider_calls"] == 1 and row["usage_is_exact"]
    assert row["input_tokens"] == 101 and row["output_tokens"] == 23
    archive.record("round-0000", row)
    assert archive.seal("round-0000")["exact_input_tokens"] == 101


def test_unknown_provider_after_driver_death_is_closed_without_redispatch(experiment, monkeypatch):
    root, workspace, archive, manifest, template = experiment

    def interrupted(session, **kwargs):
        logical = session.root / "generation/bootstrap-000/provider_requests/actual-request"
        logical.mkdir(parents=True)
        (logical / "lifecycle.jsonl").write_text('{"state":"running"}\n{"state":"unknown"}\n')
        raise KeyboardInterrupt("unknown remote execution")

    monkeypatch.setattr(driver, "generate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    monkeypatch.setattr(driver, "generate", lambda *args, **kwargs: pytest.fail("ambiguous request cannot replay"))
    monkeypatch.setattr(driver, "_run_scoped_case", lambda *args: pytest.fail("no program exists"))
    row = driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert row["physical_episode_id"] is None and row["provider_calls"] == 1
    assert row["usage_unknown_requests_present"] and row["input_tokens"] is None
    archive.record("round-0000", row)
    assert archive.seal("round-0000")["physical_roots"] == 0


def test_wrong_raw_program_identity_becomes_protocol_violation_and_retains_original(experiment, monkeypatch):
    root, workspace, archive, manifest, template = experiment
    monkeypatch.setattr(driver, "generate", fake_generate([]))

    def native(session, case, program, output, registration, runtime):
        raw = native_result(session, case, program, output, registration)
        raw["program_hash"] = digest(b"another source")
        (output / "result.json").write_text(json.dumps(raw))

    monkeypatch.setattr(driver, "_run_scoped_case", native)
    row = driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert row["protocol_violation"] and not row["native_terminal_confirmed"]
    raw = read(row["raw_receipt_path"])
    original = Path(raw["original_native_result"]["path"])
    assert read(original)["program_hash"] == digest(b"another source")
    archive.record("round-0000", row)
    assert archive.seal("round-0000")["counts"]["protocol_violation"] == 1


def test_live_registered_request_keeps_slot_open_and_blocks_redispatch(experiment, monkeypatch):
    root, workspace, archive, manifest, template = experiment

    def interrupted(session, **kwargs):
        logical = session.root / "generation/bootstrap-000/provider_requests/actual-request"
        logical.mkdir(parents=True)
        request = session.scoped_runtime("requests", "bootstrap-000", limit_s=900.)
        request.register_work("provider", "actual-request", logical)
        raise KeyboardInterrupt("driver interrupted with provider still running")

    monkeypatch.setattr(driver, "generate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    monkeypatch.setattr(driver.ContinuousRuntime, "_inspect_process", lambda *args: {"live": True})
    monkeypatch.setattr(driver, "generate", lambda *args, **kwargs: pytest.fail("a live request cannot replay"))
    with pytest.raises(driver.CaseStillRunning):
        driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    with pytest.raises(ValueError, match="incomplete round"):
        archive.seal("round-0000")


def test_confirmed_task_success_survives_later_finalization_exception(experiment, monkeypatch):
    root, workspace, archive, manifest, template = experiment
    monkeypatch.setattr(driver, "generate", fake_generate([]))

    def finalize_error(session, case, program, output, registration, runtime):
        native_result(session, case, program, output, registration, success=True)
        raise RuntimeError("video/finalization error after confirmed native terminal result")

    monkeypatch.setattr(driver, "_run_scoped_case", finalize_error)
    row = driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert row["task_success"] and row["native_terminal_confirmed"] and row["error"]
    archive.record("round-0000", row)
    assert archive.seal("round-0000")["S0"] == 1


def test_two_agent_rounds_start_fresh_and_non_timeout_failure_does_not_retry(experiment, monkeypatch):
    root, workspace, archive, _, template = experiment
    calls = []
    monkeypatch.setattr(driver, "generate", fake_generate(calls))
    monkeypatch.setattr(driver, "_run_scoped_case", lambda session, case, program, native, registration, runtime:
        native_result(session, case, program, native, registration, success=False))
    config = {"session_template": template, "protocol": {"slot_aggregation": "last_timeout_retry_root",
        "max_timeout_retries": 1, "case_total_wall_seconds": 1000., "model": "unit-fixture", "reasoning_effort": "medium"}}
    first = snapshot_agent(root, workspace, ["tools/fede/cap_agent_strategy.py"], {"model": "unit-fixture", "version": 0})
    before = driver.run(config, root, "independent-0000", first["agent_revision"], workspace=workspace)
    assert before["attempts"] == 1 and before["F0"] == 1
    (workspace / "tools/fede/cap_agent_strategy.py").write_text("VERSION = 1\n")
    second = snapshot_agent(root, workspace, ["tools/fede/cap_agent_strategy.py"], {"model": "unit-fixture", "version": 1},
                            parent_agent_revision=first["agent_revision"])
    after = driver.run(config, root, "independent-0001", second["agent_revision"],
                       parent_round_id="independent-0000", workspace=workspace)
    assert after["attempts"] == 1 and len(calls) == 2 and calls[0] != calls[1]
    assert archive.transitions("independent-0001")[0]["paired_comparable"]
    assert read(archive.directory("independent-0000") / "metrics.json") == before


def test_post_reset_crash_with_missing_journal_has_unknown_action_count(experiment, monkeypatch):
    root, workspace, archive, manifest, template = experiment
    monkeypatch.setattr(driver, "generate", fake_generate([]))

    def crash(_session, case, program, native, registration, runtime):
        (native / "host").mkdir(parents=True)
        (native / "host/initial_state.npz").write_bytes(b"explicit-unit-reset-evidence")
        raise RuntimeError("unit fixture crash before a durable action journal")

    monkeypatch.setattr(driver, "_run_scoped_case", crash)
    row = driver.execute_case(root, manifest, template, manifest["cases"][0], workspace)
    assert row["physical_episode_id"] is not None and row["native_action_count"] is None
    assert row["last_reliable_tick"] is None and row["native_action_accounting"]["kind"] == "unknown"
    archive.record("round-0000", row)
    metrics = archive.seal("round-0000")
    assert metrics["physical_roots"] == 1 and metrics["native_action_count"] is None
