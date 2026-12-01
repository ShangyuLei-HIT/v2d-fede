from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from fede.eal.comparison import build_comparison, validate_plan
from fede.eal.comparison_campaign import integration_revision, native_episode_result, verify_integration
from fede.eal.scenes.contracts import file_sha256, scene_spec_hash, validate_scene_spec
from fede.eal.schema import sha256

ROOT = Path(__file__).resolve().parents[2]


def _provider_contract():
    return {"provider_kind": "openai_compatible", "model_id": "orchestration-unit-test-model",
            "context_window_tokens": 262144, "model_max_output_tokens": 65536,
            "provider_timeout_seconds": 180, "output_limit_parameter": "max_tokens",
            "limits_source": "unit-test fixture; no actual model requests"}


@pytest.fixture(scope="module")
def design():
    return build_comparison(json.loads((ROOT / "configs/eal/aspire_cap_comparison_v1.json").read_text()))


def test_every_deployment_has_real_body_spec_same_work_world_and_actual_clock(design):
    plan, specs = design
    for d in plan["deployments"]:
        scene = next(s for s in plan["scenes"] if s["scene_id"] == d["scene_id"])
        world = specs[d["scene_id"]]
        spec = specs[d["deployment_id"]]
        validate_scene_spec(spec)
        assert spec["embodiment"]["id"] == d["robot"]
        assert scene_spec_hash(spec) == d["deployment_spec_hash"]
        assert spec["inventory"] == world["inventory"]
        assert spec["frames"] == world["frames"]
        assert d["budget"]["physics_hz"] == spec["initialization"]["physics_hz"]
        assert d["budget"]["physics_ticks"] == d["budget"]["sim_seconds"] * d["budget"]["physics_hz"]


def test_full_shelf_has_eight_originals_distinct_replacements_and_destinations(design):
    plan, specs = design
    scene = next(s for s in plan["scenes"] if s["scene_id"] == "tote_exchange_s06")
    native = specs[scene["scene_id"]]["task_binding"]["native_manifest"]
    targets = native["task_spec"]["goal"]["targets"]
    assert scene["work_order"]["target_count"] == 8
    assert len({t["destination_id"] for t in targets}) == 8
    spares = [b for t in targets for b in t["spare_bin_ids"]]
    assert len(spares) == len(set(spares)) == 8
    assert set(p for t in targets for p in t["product_ids"]) == set(p["id"] for p in native["products"])
    assert not scene["blockers"]


def test_source_pin_binds_entrypoints_and_rejects_changed_agent(tmp_path, design):
    plan, _ = design
    module = tmp_path / "attached_agent.py"
    module.write_text("def sorting(obs): return None\ndef tote(obs, task): return None\n")
    integration = {"agent": "cap", "plan_hash": plan["plan_hash"],
        "provider_contract": _provider_contract(),
        "source_files": {str(module): file_sha256(module)},
        "entrypoints": {"logistics_sorting": "attached_agent:sorting", "tote_exchange": "attached_agent:tote"}}
    integration["revision_sha256"] = integration_revision(integration)
    verify_integration(plan, "cap", integration)
    module.write_text("def sorting(obs): return {'changed': True}\n")
    with pytest.raises(ValueError, match="source missing or changed"):
        verify_integration(plan, "cap", integration)


def _native_result_fixture(tmp_path, plan, episode, monkeypatch, verdict, success):
    deployment = next(d for d in plan["deployments"] if d["deployment_id"] == episode["deployment_id"])
    scene = next(s for s in plan["scenes"] if s["scene_id"] == episode["scene_id"])
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    world = {"final": True}
    native = {"status": "valid", "condition_id": episode["condition_id"], "task_success": success,
        "native_execution": {"executed": True}, "state_digest": sha256(world),
        "actions": [{"hold_ticks": 10}], "observations": [
            {"physics_tick": 10, "sim_time": 1., "world_fact": {}},
            {"physics_tick": 20, "sim_time": 2., "world_fact": world}],
        "native_budget_enforcement": {"schema": "fede.eal.native_budget_enforcement.v1",
            "budget_hash": episode["budget_hash"], "limits": deployment["budget"],
            "unsettled_physics_ticks": 0, "used": {"native_commands": 1, "physics_ticks": 10}},
        "judgement": verdict}
    (bundle / "execution_result.json").write_text(json.dumps(native))
    request = {"episode_context": {key: episode[key] for key in ("episode_id", "execution_seed", "agent_seed", "repetition")},
        "work_order": deployment.get("work_order", scene["work_order"]), "budget_hash": episode["budget_hash"],
        "effective_budget": deployment["budget"], "agent_profile": episode["agent_profile"]}
    from fede.eal.comparison import native_recording_options
    request.update(native_recording_options(plan,scene['task']))
    monkeypatch.setattr("fede.eal.comparison_campaign._verify_native_receipt", lambda *args: request)
    return native, bundle


def test_native_final_predicates_keep_partial_long_task_failure(tmp_path, design, monkeypatch):
    plan, _ = design
    episode = next(e for e in plan["episodes"] if e["scene_id"] == "tote_exchange_s06" and e["agent"] == "cap"
                   and e["robot"] == "pal_tiago_dual")
    scene = next(s for s in plan["scenes"] if s["scene_id"] == episode["scene_id"])
    verdict = {t["slot_id"]: {"task_success": i != 7} for i, t in enumerate(scene["work_order"]["targets"])}
    native, bundle = _native_result_fixture(tmp_path, plan, episode, monkeypatch, {"target_results": verdict}, False)
    result = native_episode_result(plan, episode, {"status": "valid", "bundle": str(bundle)}, tmp_path)
    assert result["status"] == "valid"
    assert result["task_success"] is False
    assert len(result["successful_target_ids"]) == 7
    assert len(result["failed_target_ids"]) == 1
    del native["judgement"]["target_results"][scene["work_order"]["targets"][0]["slot_id"]]
    (bundle / "execution_result.json").write_text(json.dumps(native))
    rejected = native_episode_result(plan, episode, {"status": "valid", "bundle": str(bundle)}, tmp_path)
    assert rejected["status"] == "infra_error"
    assert "lacks a full-shelf target" in rejected["reason"]


def test_unexecuted_policy_success_never_counts_as_native_success(tmp_path, design):
    plan, _ = design
    episode = plan["episodes"][0]
    result = native_episode_result(plan, episode, {"status": "valid", "task_success": True}, tmp_path)
    assert result["status"] == "infra_error"
    assert result["task_success"] is None
    assert result["valid_for_metrics"] is False


def test_rehash_cannot_change_deployment_budget_without_episode_hash(design):
    plan = copy.deepcopy(design[0])
    plan["deployments"][0]["budget"]["native_commands"] += 1
    plan["plan_hash"] = sha256({k: v for k, v in plan.items() if k != "plan_hash"})
    with pytest.raises(ValueError, match="frozen scene/work/budget"):
        validate_plan(plan)


def test_missing_sorting_target_cannot_fall_back_to_global_success(tmp_path, design, monkeypatch):
    plan, _ = design
    episode = next(e for e in plan["episodes"] if e["task"] == "logistics_sorting" and e["horizon"] == "long")
    native, bundle = _native_result_fixture(tmp_path, plan, episode, monkeypatch, {"per_parcel_v3": {}}, True)
    row = native_episode_result(plan, episode, {"status": "valid", "bundle": str(bundle)}, tmp_path)
    assert row["status"] == "infra_error" and row["task_success"] is None
    assert "lacks a sorting target" in row["reason"]


def test_global_native_failure_keeps_complete_local_progress_without_success(tmp_path, design, monkeypatch):
    from fede.eal.comparison_outcomes import comparison_summary
    plan, _ = design
    episode = next(e for e in plan["episodes"] if e["task"] == "tote_exchange" and e["horizon"] == "long"
                   and e["robot"] == "pal_tiago_dual")
    scene = next(s for s in plan["scenes"] if s["scene_id"] == episode["scene_id"])
    verdict = {target["slot_id"]: {"task_success": True} for target in scene["work_order"]["targets"]}
    native, bundle = _native_result_fixture(tmp_path, plan, episode, monkeypatch, {"target_results": verdict}, False)
    row = native_episode_result(plan, episode, {"status": "valid", "bundle": str(bundle)}, tmp_path)
    assert row["status"] == "valid" and row["global_native_success"] is False
    assert row["progress_fraction"] == 1 and row["task_success"] is False
    assert comparison_summary([episode["episode_id"]], [row])["failed_episodes"] == 1


def test_unverified_bundle_cannot_be_promoted_by_boolean_success(tmp_path, design):
    plan, _ = design
    episode = plan["episodes"][0]
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "execution_result.json").write_text(json.dumps({"status": "valid", "task_success": True,
        "condition_id": episode["condition_id"], "native_execution": {"executed": True}}))
    row = native_episode_result(plan, episode, {"status": "valid", "bundle": str(bundle)}, tmp_path)
    assert row["status"] == "infra_error"
    assert "verification has not completed" in row["reason"]


def test_incomplete_provider_usage_never_reports_zero_tokens():
    from fede.eal.comparison_campaign import _cost_summary
    costs = _cost_summary([{"budget_usage": {"schema": "fede.eal.native_budget_enforcement.v1",
        "used": {"input_tokens": 0, "output_tokens": 0, "provider_calls": 1},
        "unsettled_provider_reservation": {"uncertain": ["timeout"]}}}])
    assert costs["input_tokens"]["total"] is None
    assert costs["output_tokens"]["measured_episodes"] == 0
    assert costs["provider_calls"]["total"] == 1


def test_worker_loads_attached_source_and_rejects_shadowed_cached_module(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from fede.eal.comparison_campaign import load_attached_policy
    source = tmp_path / "pinned_policy_unit.py"
    source.write_text("def policy(obs): return None\n")
    integration = {"agent_profile": "offline_data_engine", "entrypoints": {"logistics_sorting": "pinned_policy_unit:policy"},
                   "provider_contract": _provider_contract(),
                   "source_files": {str(source): file_sha256(source)}}
    integration["revision_sha256"] = integration_revision(integration)
    request = {"policy": "pinned_policy_unit:policy", "agent_profile": "offline_data_engine", "agent_integration": integration}
    assert callable(load_attached_policy(request, "logistics_sorting"))
    wrong = tmp_path / "shadow" / "pinned_policy_unit.py"
    wrong.parent.mkdir()
    wrong.write_text("def policy(obs): return {'wrong': True}\n")
    spec = importlib.util.spec_from_file_location("pinned_policy_unit", wrong)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "pinned_policy_unit", module)
    with pytest.raises(ValueError, match="different source"):
        load_attached_policy(request, "logistics_sorting")


@pytest.fixture
def campaign_runtime(tmp_path, design, monkeypatch):
    import fede.eal.comparison_campaign as campaign
    import fede.eal.scenes.native as native_runner
    plan, _ = design
    preparation = tmp_path / "preparation"
    preparation.mkdir()
    (preparation / "plan.json").write_text(json.dumps(plan))
    source = tmp_path / "matrix_test_agent.py"
    source.write_text("def sorting(obs): return None\ndef tote(obs, task): return None\n")
    integrations = {}
    for agent in ("aspire", "cap"):
        integration = {"agent": agent, "plan_hash": plan["plan_hash"],
            "provider_contract": _provider_contract(),
            "agent_profile": plan["config"]["conditions"][agent]["agent_profile"],
            "source_files": {str(source): file_sha256(source)},
            "entrypoints": {"logistics_sorting": "matrix_test_agent:sorting", "tote_exchange": "matrix_test_agent:tote"}}
        integration["revision_sha256"] = integration_revision(integration)
        integrations[agent] = integration
    qualifications = {d["deployment_id"]: {"scene_manifest": "unit_test_scene",
                                           "qualification_receipt": "unit_test_qualification"} for d in plan["deployments"]}
    monkeypatch.setattr(campaign, "admission_report", lambda *a, **k: {"ready_to_launch": True})
    monkeypatch.setattr(campaign, "_input_evidence", lambda *a: {})
    monkeypatch.setattr(campaign, "_verify_native_receipt", lambda output, *a: campaign.read(Path(output) / "native_request.json"))
    calls = []

    def mocked_native(scene, output, **kwargs):
        calls.append(kwargs["episode_context"]["episode_id"])
        assert kwargs["agent_integration"]["agent_profile"] == kwargs["agent_profile"]
        output = Path(output)
        output.mkdir(parents=True)
        (output / "native_request.json").write_text(json.dumps(kwargs))
        episode = next(e for e in plan["episodes"] if e["episode_id"] == calls[-1])
        targets = kwargs["work_order"]["targets"]
        verdict = ({"target_results": {t["slot_id"]: {"task_success": False} for t in targets}}
                   if episode["task"] == "tote_exchange" else
                   {"per_parcel_v3": {t["entity_id"]: {"sorted": False} for t in targets}})
        world = {"fixture": "no native simulation; orchestration unit test"}
        native = {"status": "valid", "condition_id": episode["condition_id"], "task_success": False,
            "native_execution": {"executed": True}, "state_digest": sha256(world),
            "actions": [{"hold_ticks": 1}], "observations": [
                {"physics_tick": 0, "sim_time": 0., "world_fact": {}},
                {"physics_tick": 1, "sim_time": 1., "world_fact": world}], "judgement": verdict,
            "native_budget_enforcement": {"schema": "fede.eal.native_budget_enforcement.v1",
                "budget_hash": kwargs["budget_hash"], "limits": kwargs["effective_budget"],
                "unsettled_physics_ticks": 0, "unsettled_provider_reservation": None,
                "used": {"physics_ticks": 1, "native_commands": 1, "provider_calls": 0,
                         "input_tokens": 0, "output_tokens": 0, "high_level_decisions": 0}}}
        bundle = output / "bundle"
        bundle.mkdir()
        (bundle / "execution_result.json").write_text(json.dumps(native))
        result = {"status": "valid", "bundle": str(bundle), "lifecycle": {"wall_seconds": .1}}
        (output / "result.json").write_text(json.dumps(result))
        return result

    monkeypatch.setattr(native_runner, "run_native_attempt", mocked_native)
    return plan, preparation, tmp_path / "campaign", integrations, qualifications, calls


def test_complete_144_orchestration_resume_never_reexecutes_primary_trials(campaign_runtime):
    from fede.eal.comparison_campaign import run_campaign
    plan, preparation, output, integrations, qualifications, calls = campaign_runtime
    for invocation in range(2):
        summary = run_campaign(preparation, output, integrations=integrations, qualifications=qualifications, calibrations={})
        assert len(calls) == 144
        assert summary["committed_episodes"] == 144
        assert summary["matrix_complete"] is True and summary["all_trials_accounted"] is True
        assert summary["conditions"]["aspire"]["metrics"]["failed_episodes"] == 72
        assert summary["conditions"]["cap"]["metrics"]["failed_episodes"] == 72
    assert len(set(calls)) == 144
    assert len(list((output / "summaries").glob("*.json"))) == 2


def test_interrupted_primary_trial_is_visible_infrastructure_and_never_retried(campaign_runtime):
    from fede.eal.comparison_campaign import run_campaign
    plan, preparation, output, integrations, qualifications, calls = campaign_runtime
    run_campaign(preparation, output, integrations=integrations, qualifications=qualifications, calibrations={}, episode_ids=[])
    interrupted = plan["episodes"][0]["episode_id"]
    (output / "episodes" / interrupted).mkdir(parents=True)
    for invocation in range(2):
        summary = run_campaign(preparation, output, integrations=integrations, qualifications=qualifications, calibrations={})
        assert interrupted not in calls and len(calls) == 143
        assert summary["interrupted_episode_ids"] == [interrupted]
        assert summary["all_trials_accounted"] is True and summary["matrix_complete"] is False
        assert sum(v["metrics"]["infrastructure_episodes"] for v in summary["conditions"].values()) == 1


def test_changed_committed_comparison_row_is_rejected(campaign_runtime):
    from fede.eal.comparison_campaign import run_campaign, summarize_campaign
    plan, preparation, output, integrations, qualifications, calls = campaign_runtime
    identity = plan["episodes"][0]["episode_id"]
    run_campaign(preparation, output, integrations=integrations, qualifications=qualifications, calibrations={}, episode_ids=[identity])
    path = output / "episodes" / identity / "comparison_result.json"
    row = json.loads(path.read_text())
    row["task_success"] = True
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="commit or result bytes changed"):
        summarize_campaign(output)


def test_cli_returns_nonzero_for_incomplete_or_infrastructure_matrix(monkeypatch, tmp_path):
    import tools.run_eal_comparison as cli
    monkeypatch.setattr(cli, "summarize_campaign", lambda output: {"matrix_complete": False})
    assert cli.main(["summary", "--output", str(tmp_path)]) == 1


@pytest.mark.parametrize("change, message", [("context_window_tokens", "context window"),
                                             ("model_max_output_tokens", "model maximum"),
                                             ("provider_timeout_seconds", "frozen per-call timeout")])
def test_model_limits_cannot_acknowledge_larger_frozen_budget(design, change, message):
    from fede.eal.comparison_campaign import validate_provider_contract
    contract = _provider_contract()
    contract[change] = 1
    with pytest.raises(ValueError, match=message):
        validate_provider_contract(contract, [d["budget"] for d in design[0]["deployments"]])


def test_revision_binds_model_and_provider_settings():
    integration = {"source_files": {}, "entrypoints": {}, "provider_contract": _provider_contract()}
    revision = integration_revision(integration)
    integration["provider_contract"]["model_id"] = "changed-model"
    assert integration_revision(integration) != revision


def test_pinned_policy_bypasses_same_timestamp_stale_pyc(tmp_path, monkeypatch):
    import importlib
    import os
    import sys
    from fede.eal.comparison_campaign import load_attached_policy
    source = tmp_path / "exact_byte_policy_unit.py"
    source.write_text("def policy(obs, task): return {'hold_ticks': 1}\n")
    stamp = source.stat().st_mtime
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module("exact_byte_policy_unit")
    assert module.policy({}, {})["hold_ticks"] == 1
    source.write_text("def policy(obs, task): return {'hold_ticks': 2}\n")
    os.utime(source, (stamp, stamp))
    integration = {"agent_profile": "offline_data_engine", "provider_contract": _provider_contract(),
        "entrypoints": {"tote_exchange": "exact_byte_policy_unit:policy"},
        "source_files": {str(source): file_sha256(source)}}
    integration["revision_sha256"] = integration_revision(integration)
    callback = load_attached_policy({"policy": "exact_byte_policy_unit:policy",
        "agent_profile": "offline_data_engine", "agent_integration": integration}, "tote_exchange")
    assert callback({}, {})["hold_ticks"] == 2


def test_qualification_rederives_inventory_and_replacement_work_order(tmp_path, design, monkeypatch):
    import fede.eal.comparison_campaign as campaign
    plan, specs = copy.deepcopy(design)
    deployment = next(d for d in plan["deployments"] if d["scene_id"] == "tote_exchange_s06")
    spec = specs[deployment["deployment_id"]]
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    monkeypatch.setattr(campaign, "load_scene", lambda path: {"scene_spec_path": "spec.json"})
    monkeypatch.setattr("fede.eal.scenes.native.source_versions", lambda *a: {})
    scene = next(s for s in plan["scenes"] if s["scene_id"] == deployment["scene_id"])
    scene["work_order"]["targets"][0]["destination_id"] = "different_destination"
    with pytest.raises(ValueError, match="inventory/replacement/destination"):
        campaign.verify_deployment(plan, deployment, {"scene_manifest": str(tmp_path / "scene_manifest.json")})


@pytest.mark.parametrize("robot,tamper", [("g1_dex3",None),("pal_tiago_dual",None),
                                        ("g1_dex3","source_request"),("g1_dex3","source_proof_hash")])
def test_qualification_final_predicates_use_exact_verified_deployment_scope(tmp_path, design, monkeypatch, robot, tamper):
    """CPU routing fixture only; sealed native validation is mocked explicitly."""
    import fede.eal.comparison_campaign as campaign
    from fede.eal.comparison import deployment_work_order, native_recording_options
    plan,specs = design
    deployment = next(d for d in plan["deployments"] if d["deployment_id"] == "tote_exchange_s06__"+robot)
    scene = next(s for s in plan["scenes"] if s["scene_id"] == deployment["scene_id"])
    order = deployment_work_order(scene,deployment)
    expected = 4 if robot == "g1_dex3" else 8
    assert order["target_count"] == expected
    (tmp_path/"spec.json").write_text(json.dumps(specs[deployment["deployment_id"]]))
    witness = tmp_path/"native/witness";witness.mkdir(parents=True)
    request = {"work_order":copy.deepcopy(order),"budget_hash":sha256(deployment["budget"]),
               "effective_budget":deployment["budget"],**native_recording_options(plan,scene["task"])}
    proof = {"scene_manifest":str(tmp_path/"scene_manifest.json"),
             "qualification_receipt":str(tmp_path/"qualification.json"),"work_order_hash":sha256(order)}
    if tamper == "source_request":request["work_order"] = scene["work_order"]
    elif tamper == "source_proof_hash":proof["work_order_hash"] = scene["work_order_hash"]
    (witness/"native_request.json").write_text(json.dumps(request))
    (witness/"result.json").write_text(json.dumps({"scope":"CPU protocol-routing fixture, not native evidence"}))
    final = {"scope":"CPU protocol-routing fixture, not native evidence"}
    result = {"status":"valid","task_success":True,"actions":[{"hold_ticks":1}],
        "observations":[{"world_fact":{}},{"world_fact":final}],"state_digest":sha256(final),
        "judgement":{"target_results":{t["slot_id"]:{"task_success":True} for t in order["targets"]}}}
    (witness/"execution_result.json").write_text(json.dumps(result))
    monkeypatch.setattr(campaign,"load_scene",lambda path:{"scene_spec_path":"spec.json"})
    monkeypatch.setattr(campaign,"load_qualification",lambda *a,**kw:{"scope":"mocked CPU protocol receipt"})
    monkeypatch.setattr("fede.eal.scenes.native.source_versions",lambda *a:{})
    monkeypatch.setattr(campaign,"_verify_native_receipt",lambda *a:request)
    if tamper:
        with pytest.raises(ValueError,match="frozen work order|complete work order"):
            campaign.verify_deployment(plan,deployment,proof)
    else:
        accepted = campaign.verify_deployment(plan,deployment,proof)
        assert len(accepted["witness"]["judgement"]["target_results"]) == expected


def _make_empty_generation_failure(native, episode):
    physical = {"physics_valid": True, "fixture": "CPU orchestration fixture, not native evidence"}
    world = {"physics": physical} if episode["task"] == "logistics_sorting" else physical
    native.update(status="invalid_vacuous", task_success=False, actions=[],
        observations=[{"physics_tick": 0, "sim_time": 0., "world_fact": world}],
        state_digest=sha256(world), native_execution={"executed": False},
        execution_role="agent", generation_failure={"schema": "fede.eal.policy_rejection.v1",
            "kind": "invalid_policy_action", "stage": "action_validation", "reason": "bad action",
            "physics_tick": 0, "next_action_index": 0, "attributable_to_agent": True})
    native["native_budget_enforcement"].update(unsettled_provider_reservation=None,
        used={"native_commands": 0, "physics_ticks": 0, "input_tokens": 17,
              "output_tokens": 5, "provider_calls": 1, "high_level_decisions": 1})


def test_verified_generation_failure_accounts_model_cost_without_fabricating_native_trajectory(tmp_path, design, monkeypatch):
    from fede.eal.comparison_outcomes import comparison_summary
    from fede.eal.comparison_campaign import _cost_summary
    plan, _ = design
    episode = plan["episodes"][0]
    native, bundle = _native_result_fixture(tmp_path, plan, episode, monkeypatch, {}, False)
    _make_empty_generation_failure(native, episode)
    (bundle / "execution_result.json").write_text(json.dumps(native))
    row = native_episode_result(plan, episode, {"status": "invalid_vacuous", "bundle": str(bundle)}, tmp_path)
    assert row["status"] == "generation_failure" and row["valid_for_metrics"] is False
    assert row["native_action_count"] == row["physics_seconds"] == 0
    summary = comparison_summary([episode["episode_id"]], [row])
    assert summary["matrix_complete"] is True and summary["native_matrix_complete"] is False
    assert summary["generation_failed_episodes"] == 1 and summary["valid_episodes"] == 0
    assert summary["infrastructure_episodes"] == 0 and summary["planned_episode_success_fraction"] == 0
    assert _cost_summary([row])["input_tokens"]["total"] == 17
    assert _cost_summary([row])["output_tokens"]["total"] == 5
    native["native_budget_enforcement"]["used"]["physics_ticks"] = 1
    (bundle / "execution_result.json").write_text(json.dumps(native))
    bad = native_episode_result(plan, episode, {"status": "invalid_vacuous", "bundle": str(bundle)}, tmp_path)
    assert bad["status"] == "infra_error" and bad["budget_usage"] == {}


def test_unverified_generation_failure_remains_infrastructure(tmp_path, design, monkeypatch):
    plan, _ = design
    episode = plan["episodes"][0]
    native, bundle = _native_result_fixture(tmp_path, plan, episode, monkeypatch, {}, False)
    _make_empty_generation_failure(native, episode)
    (bundle / "execution_result.json").write_text(json.dumps(native))
    def absent_proof(*args): raise ValueError("independent execution receipt missing")
    monkeypatch.setattr("fede.eal.comparison_campaign._verify_native_receipt", absent_proof)
    row = native_episode_result(plan, episode, {"status": "invalid_vacuous", "bundle": str(bundle)}, tmp_path)
    assert row["status"] == "infra_error" and row["native_action_count"] is None
    assert not row.get("generation_failure") and row["failure_attribution_kind"] == "infrastructure"


def test_144_known_generation_failures_resume_as_attempts_not_trajectories(campaign_runtime, monkeypatch):
    from fede.eal.comparison_campaign import run_campaign
    import fede.eal.scenes.native as native_runner
    plan, preparation, output, integrations, qualifications, calls = campaign_runtime
    original = native_runner.run_native_attempt
    def generation_failure(scene, out, **kwargs):
        result = original(scene, out, **kwargs)
        path = Path(result["bundle"]) / "execution_result.json"
        native = json.loads(path.read_text())
        episode = next(e for e in plan["episodes"] if e["episode_id"] == kwargs["episode_context"]["episode_id"])
        _make_empty_generation_failure(native, episode)
        path.write_text(json.dumps(native))
        result["status"] = "invalid_vacuous"
        (Path(out) / "result.json").write_text(json.dumps(result))
        return result
    monkeypatch.setattr(native_runner, "run_native_attempt", generation_failure)
    for invocation in range(2):
        summary = run_campaign(preparation, output, integrations=integrations, qualifications=qualifications, calibrations={})
        assert len(calls) == 144 and summary["matrix_complete"] is True
        assert summary["native_matrix_complete"] is False
        for agent in ("aspire", "cap"):
            metrics = summary["conditions"][agent]["metrics"]
            assert metrics["generation_failed_episodes"] == 72 and metrics["valid_episodes"] == 0
            assert metrics["infrastructure_episodes"] == 0 and metrics["planned_episodes"] == 72
