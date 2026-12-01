"""CPU-only orchestration checks; mock receipts are not physical task evidence."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from fede.eal.comparison import build_comparison
from fede.eal.comparison_campaign import integration_revision
from fede.eal.research_campaign import run_research_campaign, validate_research_config
from fede.eal.research_protocol import research_protocol
from fede.eal.schema import sha256
from fede.eal.scenes.contracts import file_sha256
from fede.rsi.round_archive import RoundArchive, snapshot_agent

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def design():
    return build_comparison(json.loads((ROOT / "configs/eal/aspire_cap_comparison_v1.json").read_text()))


@pytest.fixture
def runtime(tmp_path, design, monkeypatch):
    plan, specs = copy.deepcopy(design)
    preparation = tmp_path / "preparation"
    preparation.mkdir()
    (preparation / "plan.json").write_text(json.dumps(plan))
    materialized = {}
    for deployment in plan["deployments"]:
        destination = tmp_path / "materialized" / deployment["deployment_id"]
        destination.mkdir(parents=True)
        manifest = {"scene_spec_path": "scene_spec.json", "scene_content_hash": sha256(deployment),
                    "task": {"id": next(row["task"] for row in plan["scenes"]
                                         if row["scene_id"] == deployment["scene_id"])}}
        (destination / "scene_manifest.json").write_text(json.dumps(manifest))
        (destination / "scene_spec.json").write_text(json.dumps(specs[deployment["deployment_id"]]))
        materialized[deployment["deployment_id"]] = str(destination / "scene_manifest.json")
    path = tmp_path / "materialization.json"
    path.write_text(json.dumps({"schema": "fede.eal.comparison_materialization.v1",
                               "plan_hash": plan["plan_hash"], "deployments": materialized}))
    # Only compilation/media certification are replaced. Matrix identity, native
    # result grading, RoundArchive binding and Parquet seals remain real code.
    monkeypatch.setattr("fede.eal.research_campaign.load_scene", lambda path: json.loads(Path(path).read_text()))
    monkeypatch.setattr("fede.eal.comparison_campaign._verify_native_receipt",
                        lambda output, *args: json.loads((Path(output) / "native_request.json").read_text()))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "mock_attached.py"
    source.write_text("def sorting(obs): return None\ndef tote(obs, task): return None\n")
    provider = {"provider_kind": "openai_compatible", "model_id": "cpu-test-double",
        "context_window_tokens": 262144, "model_max_output_tokens": 65536,
        "provider_timeout_seconds": 180, "output_limit_parameter": "max_tokens",
        "limits_source": "CPU fixture, no provider requests"}
    integrations, snapshots = {}, {}
    for agent in ("aspire", "cap"):
        condition = plan["config"]["conditions"][agent]
        integration = {"agent": agent, "plan_hash": plan["plan_hash"], "provider_contract": provider,
            "entrypoints": {"logistics_sorting": "mock_attached:sorting", "tote_exchange": "mock_attached:tote"},
            "source_files": {str(source.resolve()): file_sha256(source)},
            "agent_profile": condition["agent_profile"], "condition_id": condition["condition_id"],
            "condition_hash": sha256(condition), "effective_budget_hashes": {
                row["deployment_id"]: sha256(row["budget"]) for row in plan["deployments"]}}
        integration["revision_sha256"] = integration_revision(integration)
        integrations[agent] = integration
        archive_root = tmp_path / (agent + "_archive")
        snapshot = snapshot_agent(archive_root, workspace, [source.name], {"integration": integration})
        snapshots[agent] = {"archive_root": str(archive_root), "agent_revision": snapshot["agent_revision"]}
    config = {"schema": "fede.eal.agent_research_config.v1", "preparation": str(preparation),
        "materialization": str(path), "integrations": integrations, "agent_snapshots": snapshots,
        "frozen_resources_hash": {agent: sha256({"fixture_resources": agent}) for agent in integrations},
        "research_protocol": research_protocol(plan["plan_hash"]),
        "round_ids": {agent: "cpu_mock_round_0000" for agent in integrations}}
    calls = []

    def run(scene, output, **kwargs):
        assert "qualification_receipt" not in kwargs
        assert kwargs["research_protocol"] == config["research_protocol"]
        episode_id = kwargs["episode_context"]["episode_id"]
        prefix = config.get("physical_episode_namespace", "")
        case_id = episode_id.removeprefix(prefix + "__") if prefix else episode_id
        episode = next(row for row in plan["episodes"] if row["episode_id"] == case_id)
        calls.append(case_id)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        (output / "native_request.json").write_text(json.dumps(kwargs))
        success = episode["repetition"] != 3
        recovered = episode["repetition"] == 2 or (episode["repetition"] == 3 and episode["robot"] == "g1_dex3")
        world = {"cpu_mock_only": True, "episode_id": episode_id}
        targets = kwargs["work_order"]["targets"]
        verdict = {"target_results": {target["slot_id"]: {"task_success": success} for target in targets}} if (
            episode["task"] == "tote_exchange") else {
                "per_parcel_v3": {target["entity_id"]: {"sorted": success} for target in targets}}
        budget = {"schema": "fede.eal.native_budget_enforcement.v1", "budget_hash": kwargs["budget_hash"],
            "limits": kwargs["effective_budget"], "unsettled_physics_ticks": 0,
            "unsettled_provider_reservation": None,
            "used": {"native_commands": 1, "physics_ticks": 1, "provider_calls": 1,
                     "input_tokens": 21, "output_tokens": 13, "high_level_decisions": 1},
            "provider_usage_events": [{"usage": {"input_tokens": 21, "output_tokens": 13}}]}
        physical = {"status": "valid", "condition_id": episode["condition_id"], "task_success": success,
            "native_execution": {"executed": True}, "state_digest": sha256(world),
            "actions": [{"hold_ticks": 1}], "observations": [
                {"physics_tick": 0, "sim_time": 0., "world_fact": {}},
                {"physics_tick": 1, "sim_time": 1. / kwargs["effective_budget"]["physics_hz"], "world_fact": world}],
            "judgement": verdict, "native_budget_enforcement": budget}
        bundle = output / "bundle"
        bundle.mkdir()
        (bundle / "execution_result.json").write_text(json.dumps(physical))
        report = output / "agent_trial/report.json"
        report.parent.mkdir()
        report.write_text(json.dumps({"physical_episode_id": episode_id, "recovery_attempted": recovered,
                                     "test_double": True}))
        result = {"status": "valid", "bundle": str(bundle), "native_execution_verification_status": "passed",
            "task": episode["task"], "seed": episode["execution_seed"], **kwargs["execution_binding"],
            "offline_task_outcome": {"status": "valid", "task_success": success, "truncated": False},
            "levels": {"V3": {"measurements": {"actions": 1}}}, "native_budget_enforcement": budget,
            "lifecycle": {"wall_seconds": .1, "process_mode": "independent_process"}, "cpu_mock_only": True}
        (output / "result.json").write_text(json.dumps(result))
        return result
    return config, plan, tmp_path / "campaign", calls, run


def test_full_144_order_round_binding_and_seals_survive_resume(runtime):
    config, plan, output, calls, run = runtime
    summary = run_research_campaign(config, output, native_runner=run)
    expected = sorted(plan["episodes"], key=lambda row: (row["pair_id"], row["launch_order"].index(row["agent"])))
    assert calls == [episode["episode_id"] for episode in expected]
    assert len(calls) == len(set(calls)) == 144
    assert summary["status"] == "complete"
    assert summary["all_trials_accounted"] is True
    assert summary["physical_matrix_complete"] is True
    for agent, result in summary["rounds"].items():
        metrics = result["metrics"]
        assert result["seal"]["status"] == "complete"
        assert metrics["N_planned"] == metrics["N_closed"] == 72
        assert metrics["S0"] == 24 and metrics["Sr"] == 24
        assert metrics["F0"] == 12 and metrics["Fr"] == 12
        assert metrics["provider_calls"] == 72
        assert metrics["exact_input_tokens"] == 72 * 21
        archive = RoundArchive(result["archive_root"])
        archive.verify_seal(result["round_id"])
    assert run_research_campaign(config, output, native_runner=run) == summary
    assert len(calls) == 144


def test_native_dispatch_uses_robot_selected_targets_and_frozen_order_hash(runtime):
    config, plan, output, calls, run = runtime
    checked = []

    def inspect_order(scene, destination, **kwargs):
        episode = next(row for row in plan["episodes"]
                       if row["episode_id"] == kwargs["episode_context"]["episode_id"])
        order = kwargs["work_order"]
        assert sha256(order) == episode["work_order_hash"]
        if episode["scene_id"] == "tote_exchange_s06":
            checked.append((episode["robot"], order))
        return run(scene, destination, **kwargs)

    summary = run_research_campaign(config, output, native_runner=inspect_order)
    assert summary["status"] == "complete" and len(calls) == 144
    assert len(checked) == 12  # two agents and three repetitions per robot
    for robot, order in checked:
        if robot == "g1_dex3":
            assert order["target_count"] == len(order["targets"]) == 4
            assert len(order["skipped_targets"]) == 4
            selected = {row["slot_id"] for row in order["targets"]}
            skipped = {row["slot_id"] for row in order["skipped_targets"]}
            assert selected.isdisjoint(skipped)
        else:
            assert order["target_count"] == len(order["targets"]) == 8


def test_early_native_physics_failure_does_not_stop_remaining_matrix(runtime):
    config, plan, output, calls, run = runtime

    def early_failure(scene, destination, **kwargs):
        result = run(scene, destination, **kwargs)
        if len(calls) == 1:
            result = {**kwargs["execution_binding"], "status": "failed",
                      "failure_class": "physics_unstable", "task_success": False,
                      "native_execution_verification_status": "passed",
                      "levels": {"V2": {"status": "failed"}, "V3": {"status": "not_run"}}}
            (Path(destination) / "result.json").write_text(json.dumps(result))
        return result

    summary = run_research_campaign(config, output, native_runner=early_failure)
    assert len(calls) == len(set(calls)) == 144
    assert summary["status"] == "complete" and summary["all_trials_accounted"] is True
    assert summary["physical_matrix_complete"] is False
    assert sum(r["metrics"]["N_closed"] for r in summary["rounds"].values()) == 143
    assert sum(r["metrics"]["counts"]["invalid_physics"] for r in summary["rounds"].values()) == 1
    for row in summary["rounds"].values():
        assert row["seal"]["status"] == "complete" and row["metrics"]["N_planned"] == 72


def test_provider_unknown_stops_after_first_slot_and_never_replays(runtime):
    config, plan, output, calls, run = runtime

    def failed(scene, destination, **kwargs):
        result = run(scene, destination, **kwargs)
        failure = Path(destination) / "provider_usage/000001_failure.json"
        failure.parent.mkdir()
        failure.write_text(json.dumps({"reason": "connection lost after submission", "usage_is_exact": False}))
        return result

    summary = run_research_campaign(config, output, native_runner=failed)
    assert len(calls) == 1
    assert summary["status"] == "stopped"
    assert summary["committed_episodes"] == 1
    assert summary["all_trials_accounted"] is False
    assert all(row["seal"]["status"] == "aborted" for row in summary["rounds"].values())
    assert sum(row["metrics"]["counts"]["not_executed"] for row in summary["rounds"].values()) == 143
    run_research_campaign(config, output, native_runner=failed)
    assert len(calls) == 1


def test_launcher_interruption_preserves_intent_and_does_not_invent_raw(runtime):
    config, plan, output, calls, run = runtime

    def interrupted(scene, destination, **kwargs):
        calls.append(kwargs["episode_context"]["episode_id"])
        raise KeyboardInterrupt("CPU injected launcher interruption")

    summary = run_research_campaign(config, output, native_runner=interrupted)
    assert summary["status"] == "stopped"
    assert len(calls) == 1
    directory = output / "episodes" / calls[0]
    assert (directory / "intent.json").is_file()
    assert not (directory / "native/result.json").exists()
    assert not (directory / "archive_receipt.json").exists()
    assert summary["interrupted_episode_ids"] == calls
    assert all(row["metrics"]["N_closed"] == 0 for row in summary["rounds"].values())
    run_research_campaign(config, output, native_runner=interrupted)
    assert len(calls) == 1


def test_native_provider_route_failure_stops_even_before_usage_trace_exists(runtime):
    config, plan, output, calls, run = runtime

    def failed(scene, destination, **kwargs):
        result = run(scene, destination, **kwargs)
        result.update(status="infra_error", failure_class="provider_error",
                      reason="ProviderError: configured model identity differs", truncated=True,
                      offline_task_outcome={"status": "unknown", "task_success": None, "truncated": True})
        (Path(destination) / "result.json").write_text(json.dumps(result))
        return result

    summary = run_research_campaign(config, output, native_runner=failed)
    assert len(calls) == 1
    assert summary["status"] == "stopped"
    assert sum(row["metrics"]["counts"]["infrastructure_error"] for row in summary["rounds"].values()) == 1


def test_real_saved_receipt_is_archived_even_if_launcher_interrupts_after_return(runtime):
    config, plan, output, calls, run = runtime

    def interrupted(scene, destination, **kwargs):
        run(scene, destination, **kwargs)
        raise KeyboardInterrupt("injected after authoritative mock result publication")

    summary = run_research_campaign(config, output, native_runner=interrupted)
    assert len(calls) == 1
    assert summary["status"] == "stopped"
    assert summary["committed_episodes"] == 1
    assert sum(row["recorded_slots"] for row in summary["rounds"].values()) == 1


def test_raw_worker_binding_cannot_be_filled_in_by_wrapper(runtime):
    config, plan, output, calls, run = runtime

    def missing_binding(scene, destination, **kwargs):
        result = run(scene, destination, **kwargs)
        del result["case_hash"]
        (Path(destination) / "result.json").write_text(json.dumps(result))
        return result

    summary = run_research_campaign(config, output, native_runner=missing_binding)
    assert summary["status"] == "stopped"
    assert len(calls) == 1
    assert sum(row["recorded_slots"] for row in summary["rounds"].values()) == 0
    assert "execution binding" in summary["stopped"]["reason"]


def test_missing_recovery_measurement_does_not_become_first_success(runtime):
    config, plan, output, calls, run = runtime

    def missing_report(scene, destination, **kwargs):
        result = run(scene, destination, **kwargs)
        # The test double omits the report at its own creation boundary.
        (Path(destination) / "agent_trial/report.json").rename(Path(destination) / "cpu_omitted_report.json")
        return result

    summary = run_research_campaign(config, output, native_runner=missing_report)
    assert len(calls) == 144
    for row in summary["rounds"].values():
        assert row["metrics"]["S0"] == row["metrics"]["Sr"] == 0
        assert row["metrics"]["counts"]["protocol_violation"] == 72


def test_incomplete_materialization_rejected_before_dispatch(runtime):
    config, plan, output, calls, run = runtime
    path = Path(config["materialization"])
    materialization = json.loads(path.read_text())
    materialization["deployments"].pop(next(iter(materialization["deployments"])))
    path.write_text(json.dumps(materialization))
    with pytest.raises(ValueError, match="24-deployment"):
        run_research_campaign(config, output, native_runner=run)
    assert not calls


def test_existing_snapshot_must_archive_actual_integration_source(runtime):
    config, plan, output, calls, run = runtime
    archive_root = Path(config["agent_snapshots"]["cap"]["archive_root"])
    unrelated = Path(config["preparation"]) / "unrelated.py"
    unrelated.write_text("VALUE = 'not the attached Agent'\n")
    wrong = snapshot_agent(archive_root, unrelated.parent, [unrelated.name], {"fixture": True})
    config["agent_snapshots"]["cap"]["agent_revision"] = wrong["agent_revision"]
    with pytest.raises(ValueError, match="every attached executable source byte"):
        validate_research_config(config)


def test_continue_policy_accounts_provider_unknown_root_without_replay(runtime):
    config, plan, output, calls, run = runtime
    config["provider_failure_policy"] = "record_trial_and_continue"
    config["physical_episode_namespace"] = "cpu_v2_gpt"

    def first_provider_failure(scene, destination, **kwargs):
        result = run(scene, destination, **kwargs)
        if len(calls) != 1:
            return result
        destination = Path(destination)
        known = [{"usage": {"input_tokens": 100 + index, "output_tokens": 20 + index}}
                 for index in range(6)]
        budget = {**result["native_budget_enforcement"],
            "used": {"provider_calls": 7, "high_level_decisions": 7, "native_commands": 0, "physics_ticks": 0,
                     "input_tokens": sum(row["usage"]["input_tokens"] for row in known),
                     "output_tokens": sum(row["usage"]["output_tokens"] for row in known)},
            "provider_usage_events": known,
            "unsettled_provider_reservation": {"active": None, "uncertain": [
                {"input_tokens": 131072, "output_tokens": 32768, "reason": "provider request timed out; usage unknown"}]}}
        result.update(status="infra_error", failure_class="provider_timeout", truncated=True,
            reason="ProviderTimeout: CPU fixture unknown seventh response",
            offline_task_outcome={"status": "unknown", "task_success": None, "truncated": True},
            native_budget_enforcement=budget, levels={"V3": {"measurements": {"actions": 0}}})
        native_path = destination / "bundle/execution_result.json"
        native = json.loads(native_path.read_text())
        native.update(status="infra_error", task_success=False, actions=[],
            observations=native["observations"][:1], native_execution={"executed": False},
            native_budget_enforcement=budget)
        native_path.write_text(json.dumps(native))
        (destination / "result.json").write_text(json.dumps(result))
        trace = destination / "provider_usage"
        trace.mkdir()
        for index, event in enumerate(known, 1):
            (trace / f"{index:06d}_response.json").write_text(json.dumps(event))
        (trace / "000007_failure.json").write_text(json.dumps({"usage_is_exact": False, "automatic_replay": False}))
        return result

    summary = run_research_campaign(config, output, native_runner=first_provider_failure)
    assert summary["status"] == "complete" and summary["all_trials_accounted"] is True
    assert len(calls) == len(set(calls)) == 144 and not (output / "stop.json").exists()
    first = calls[0]
    episode = next(row for row in plan["episodes"] if row["episode_id"] == first)
    failed_agent = episode["agent"]
    assert summary["rounds"][failed_agent]["seal"]["status"] == "complete"
    assert summary["rounds"][failed_agent]["seal"]["N_closed"] == 71
    assert summary["round_accounting"][failed_agent]["infrastructure_errors"] == 1
    assert summary["provider_failure_episode_ids"] == [first]
    assert summary["physical_matrix_complete"] is False
    receipt = json.loads((output / "episodes" / first / "archive_receipt.json").read_text())
    assert receipt["native_action_count"] == 0 and receipt["task_success"] is None
    assert receipt["provider_calls"] == 7 and receipt["usage_is_exact"] is False
    assert receipt["physical_episode_id"] == "cpu_v2_gpt__" + first
    for agent, row in summary["rounds"].items():
        archive = RoundArchive(row["archive_root"])
        manifest = json.loads((archive.directory(row["round_id"]) / "round_manifest.json").read_text())
        assert manifest["protocol"]["provider_failure_policy"] == "record_trial_and_continue"
        assert manifest["protocol"]["physical_episode_namespace"] == "cpu_v2_gpt"
        archive.verify_seal(row["round_id"])
    assert run_research_campaign(config, output, native_runner=first_provider_failure) == summary
    assert len(calls) == 144


def test_namespace_binds_real_task_request_context_and_case_projection(runtime, monkeypatch):
    from fede.eal.native_budget import NativeBudgetGuard, activate_native_budget_guard
    from fede.eal.native_task_context import bind_callback_context, task_bound_request, validate_task_bound_request
    from fede.providers.base import GenerationRequest

    config, plan, output, calls, run = runtime
    config["physical_episode_namespace"] = "cpu_v2_model"
    task_requests = []
    preflight_tasks = set()
    monkeypatch.setattr("fede.eal.scenes.generator.load_scene", lambda path: {
        "scene_spec_hash": sha256("cpu_spec"), "scene_content_hash": sha256("cpu_scene")})

    def namespaced(scene, destination, **kwargs):
        context = kwargs["episode_context"]
        assert set(context) == {"episode_id", "execution_seed", "agent_seed", "repetition"}
        case_id = context["episode_id"].removeprefix(config["physical_episode_namespace"] + "__")
        assert context["episode_id"] == kwargs["execution_binding"]["physical_episode_id"]
        assert context["episode_id"] == config["physical_episode_namespace"] + "__" + case_id
        guard = NativeBudgetGuard(kwargs["effective_budget"])
        actor = {"robot_observable": {"job_instruction": {"task_id": "cpu_task", "operation": "sort_single_parcel"}}}
        task = {"task_id": "cpu_task", "goal": {"old_bin_id": "cpu_tote"}}
        request = {"scene_manifest": str(scene), **kwargs}
        args = (actor, task) if case_id.startswith("tote_exchange") else (actor,)
        name = "tote_exchange" if len(args) == 2 else "logistics_sorting"
        if name not in preflight_tasks:
            from fede.eal.scenes.native import run_native_attempt
            # Exercise real native pre-dispatch validation through context and
            # binding admission, stopping at the later explicit timeout check.
            preflight = Path(destination) / "unexecuted_native_preflight"
            with pytest.raises(ValueError, match="outer timeout is lower"):
                run_native_attempt(scene, preflight, timeout_s=0, **kwargs)
            assert not preflight.exists()
            preflight_tasks.add(name)
        bind_callback_context(guard, request, name, args, kwargs["agent_integration"])
        with activate_native_budget_guard(guard):
            generation = task_bound_request(GenerationRequest(messages=({"role": "user", "content": "CPU request"},)))
        assert validate_task_bound_request(generation, guard.task_context)
        assert generation.metadata["eal_task_context"]["episode_context_sha256"] == sha256(context)
        task_requests.append(generation)
        return run(scene, destination, **kwargs)

    summary = run_research_campaign(config, output, native_runner=namespaced)
    assert summary["status"] == "complete" and summary["physical_matrix_complete"] is True
    assert len(task_requests) == 144
    assert preflight_tasks == {"logistics_sorting", "tote_exchange"}
    for case_id in calls:
        result = json.loads((output / "episodes" / case_id / "comparison_result.json").read_text())
        assert result["episode_id"] == case_id
        assert result["physical_episode_id"] == "cpu_v2_model__" + case_id
        assert result["valid_for_metrics"] is True
    assert run_research_campaign(config, output, native_runner=namespaced) == summary
    assert len(task_requests) == 144


@pytest.mark.parametrize("change", ["unsafe_namespace", "long_namespace", "invalid_policy"])
def test_invalid_new_policy_or_namespace_rejected_before_dispatch(runtime, change):
    config, plan, output, calls, run = runtime
    if change == "unsafe_namespace":
        config["physical_episode_namespace"] = "unsafe/namespace"
    elif change == "long_namespace":
        config["physical_episode_namespace"] = "x" * 159
    else:
        config["provider_failure_policy"] = "retry_unknown"
    with pytest.raises(ValueError, match="physical_episode|provider_failure_policy"):
        run_research_campaign(config, output, native_runner=run)
    assert calls == [] and not output.exists()


def test_continue_policy_still_stops_without_authoritative_native_receipt(runtime):
    config, plan, output, calls, run = runtime
    config["provider_failure_policy"] = "record_trial_and_continue"

    def unknown_host(scene, destination, **kwargs):
        calls.append(kwargs["episode_context"]["episode_id"])
        raise TimeoutError("CPU fixture host interrupted without native receipt")

    summary = run_research_campaign(config, output, native_runner=unknown_host)
    assert summary["status"] == "stopped" and summary["committed_episodes"] == 0
    assert len(calls) == 1 and summary["interrupted_episode_ids"] == calls


@pytest.mark.parametrize("damage", ["report", "worker_binding"])
def test_namespaced_report_cannot_claim_another_physical_root(runtime, damage):
    config, plan, output, calls, run = runtime
    config["physical_episode_namespace"] = "cpu_v2_identity"

    def wrong_report(scene, destination, **kwargs):
        result = run(scene, destination, **kwargs)
        original_id = kwargs["episode_context"]["episode_id"].removeprefix("cpu_v2_identity__")
        if damage == "report":
            path = Path(destination) / "agent_trial/report.json"
            report = json.loads(path.read_text())
            report["physical_episode_id"] = original_id
            path.write_text(json.dumps(report))
        else:
            result["physical_episode_id"] = original_id
            (Path(destination) / "result.json").write_text(json.dumps(result))
        return result

    summary = run_research_campaign(config, output, native_runner=wrong_report)
    assert summary["status"] == "stopped" and len(calls) == 1
    assert ("different physical root" if damage == "report" else "execution binding") in summary["stopped"]["reason"]
    assert sum(row["recorded_slots"] for row in summary["rounds"].values()) == 0


def test_namespaced_zero_action_error_is_accounted_without_claiming_physical_closure(runtime):
    config, plan, output, calls, run = runtime
    config["provider_failure_policy"] = "record_trial_and_continue"
    config["physical_episode_namespace"] = "cpu_v2_zero"

    def zero_first(scene, destination, **kwargs):
        result = run(scene, destination, **kwargs)
        if len(calls) != 1:
            return result
        destination = Path(destination)
        budget = copy.deepcopy(result["native_budget_enforcement"])
        budget["used"].update(native_commands=0, physics_ticks=0)
        task = result["task"]
        world = {"physics": {"physics_valid": True}} if task == "logistics_sorting" else {"physics_valid": True}
        native_path = destination / "bundle/execution_result.json"
        native = json.loads(native_path.read_text())
        native.update(status="invalid_vacuous", task_success=False, actions=[],
            observations=[{"physics_tick": 0, "sim_time": 0., "world_fact": world}], state_digest=sha256(world),
            native_execution={"executed": False}, native_budget_enforcement=budget,
            generation_failure={"schema": "fede.eal.policy_rejection.v1", "kind": "policy_no_action", "attributable_to_agent": True})
        native_path.write_text(json.dumps(native))
        result.update(status="invalid_vacuous", failure_class="policy_no_action", native_budget_enforcement=budget,
            offline_task_outcome={"status": "invalid_vacuous", "task_success": False, "truncated": False},
            levels={"V3": {"measurements": {"actions": 0}}})
        (destination / "result.json").write_text(json.dumps(result))
        return result

    summary = run_research_campaign(config, output, native_runner=zero_first)
    assert summary["status"] == "complete" and summary["all_trials_accounted"] is True
    assert len(calls) == len(set(calls)) == 144
    first = calls[0]
    agent = next(row["agent"] for row in plan["episodes"] if row["episode_id"] == first)
    assert summary["rounds"][agent]["recorded_slots"] == 72
    assert summary["rounds"][agent]["seal"]["status"] == "complete"
    assert summary["rounds"][agent]["seal"]["N_closed"] == 71
    assert summary["rounds"][agent]["metrics"]["counts"]["zero_action_error"] == 1
    result = json.loads((output / "episodes" / first / "comparison_result.json").read_text())
    assert result["status"] == "generation_failure" and result["task_success"] is False
    assert result["physical_episode_id"] == "cpu_v2_zero__" + first
    assert run_research_campaign(config, output, native_runner=zero_first) == summary
    assert len(calls) == 144
