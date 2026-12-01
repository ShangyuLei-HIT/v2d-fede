"""CPU measurement/protocol tests; native seal verification is separately gated."""
import copy
import json
from pathlib import Path

import pytest

from fede.eal import native_calibration as calibration
from fede.eal.comparison import budget_for
from fede.eal.native_budget import NativeBudgetGuard
from fede.eal.schema import sha256


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    frozen = budget_for(json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text()),
                        "tote_exchange", 1, 120)
    order = {"task": "tote_exchange", "horizon": "short", "target_count": 1,
             "targets": [{"entity_id": "loaded_tote", "target_id": "tote_1"}]}
    requests = {}
    # These tests exercise accounting only, never claim SDK/native qualification.
    monkeypatch.setattr(calibration, "_verify_calibration_execution",
                        lambda row, *a, **kw: requests[row["evidence_role"]])

    def entry(role, *, success=False, zero=False, task="tote_exchange", episode_context=None):
        from fede.eal.native_task_context import CONTEXT_SCHEMA, public_task_block
        from fede.providers.base import GenerationRequest
        root = tmp_path / role
        root.mkdir()
        local_order = {**copy.deepcopy(order), "task": task}
        task_id = "tote_task" if task == "tote_exchange" else "physical_sorting_single_v2"
        goal = {"old_bin_id": "loaded_tote"}
        bound_native = {"task_spec": {"task_id": task_id, "goal": goal},
                        "objects": {"loaded_tote": {"barcode": {"value": "1234567890123"}}}}
        spec = {"task_binding": {"native_manifest": bound_native}}
        manifest = {"scene_spec_hash": sha256(spec), "scene_content_hash": sha256("scene"), "scene_spec_path": "spec.json"}
        (root / "scene.json").write_text(json.dumps(manifest))
        (root / "spec.json").write_text(json.dumps(spec))
        requests[role] = {"work_order": local_order, "scene_manifest": str(root / "scene.json"),
                          "agent_profile": "aspire_reference",
                          "agent_integration": {"revision_sha256": sha256("weak_agent")}}
        if episode_context:
            requests[role]["episode_context"] = copy.deepcopy(episode_context)
        guard = NativeBudgetGuard(frozen)
        if not zero:
            guard.before_command(1)
            guard.after_command(1)
        provider_refs = []
        if role == "agent_generation":
            response = {"usage": {"input_tokens": 20, "output_tokens": 5}, "usage_is_exact": True, "cache_hit": False}
            provider = root / "response.json"
            provider.write_text(json.dumps(response))
            provider_refs = [calibration.evidence_reference(provider)]
            public = ({"task_id": task_id, "goal": goal} if task == "tote_exchange" else
                      {"task_id": task_id, "operation": "sort_single_parcel", "target_id": "loaded_tote",
                       "target_barcode": "1234567890123"})
            actor = {"sample_id": "sample_1", "joint_positions": [0.]}
            context = {"schema": CONTEXT_SCHEMA, "task": task, "horizon": "short",
                       "work_order_hash": sha256(local_order), "scene_spec_hash": manifest["scene_spec_hash"],
                       "scene_content_hash": manifest["scene_content_hash"], "agent_profile": "aspire_reference",
                       "agent_revision_sha256": sha256("weak_agent"), "observation_sha256": sha256(actor),
                       "public_task": public, "public_task_sha256": sha256(public)}
            if episode_context:
                context["episode_context_sha256"] = sha256(episode_context)
            model_request = GenerationRequest(messages=({"role": "user", "content": public_task_block(context)},),
                metadata={"eal_task_context": context}, max_output_tokens=100)
            directory = root / "provider_usage"
            directory.mkdir()
            request_file, context_file = directory / "000001_request.json", directory / "000001_context.json"
            request_file.write_text(json.dumps(model_request.as_dict()))
            context_file.write_text(json.dumps({"task_context": context, "observation": actor}))
            guard.before_provider(input_bound=100, output_bound=100)
            guard.after_provider(response["usage"], request_hash=model_request.cache_key(),
                                 response_hash=sha256(response), output_limit_enforced=True, task_context=context,
                                 request_ref="provider_usage/000001_request.json",
                                 request_sha256=calibration.evidence_reference(request_file)["sha256"],
                                 context_ref="provider_usage/000001_context.json",
                                 context_sha256=calibration.evidence_reference(context_file)["sha256"])
        world = {"physics_valid": True} if task == "tote_exchange" else {"physics": {"physics_valid": True}}
        observations = [{"physics_tick": 1, "world_fact": world}]
        if not zero:
            observations.append({"physics_tick": 2, "world_fact": world})
        enforcement = guard.report()
        enforcement["policy_wall_seconds"] = .2
        native = {"status": "invalid_vacuous" if zero else "valid", "task_success": success,
                  "execution_role": "engineering_reference" if role == "environment_capacity" else "agent",
                  "actions": [] if zero else [{"hold_ticks": 1}], "observations": observations,
                  "state_digest": sha256(world), "native_execution": {"executed": not zero},
                  "native_episode_context": {"task_id": task_id},
                  "native_budget_enforcement": enforcement}
        if zero:
            native["generation_failure"] = {"schema": "fede.eal.policy_rejection.v1",
                "kind": "policy_no_action", "attributable_to_agent": True}
        files = {"native_result": ("native.json", native),
                 "lifecycle": ("lifecycle.json", {"exit_code": 0, "timed_out": False, "wall_seconds": 2.}),
                 "phase_timings": ("phases.json", {"budget_hash": sha256(frozen),
                                                     "setup_wall_seconds": .5, "finalize_wall_seconds": .1})}
        row = {"task": task, "robot": "pal_tiago_dual", "horizon": "short",
               "budget_hash": sha256(frozen), "evidence_role": role,
               "target_count": 1,
               "work_order_hash": sha256(local_order), "provider_response_refs": provider_refs}
        for key, (name, value) in files.items():
            path = root / name
            path.write_text(json.dumps(value))
            row[key] = calibration.evidence_reference(path)
        if role == "agent_generation":
            row.update(agent_profile="aspire_reference", agent_revision_sha256=sha256("weak_agent"))
        return row

    def report(rows):
        path = tmp_path / "calibration.json"
        path.write_text(json.dumps({"schema": calibration.SPLIT_SCHEMA, "plan_hash": "plan", "pilots": rows}))
        return path

    def load(path):
        return calibration.load_calibration(path, budget=frozen, task="tote_exchange", robot="pal_tiago_dual",
            plan_hash="plan", agent_profile="aspire_reference", agent_revision_sha256=sha256("weak_agent"))
    return frozen, entry, report, load, requests


@pytest.mark.parametrize("zero", [False, True])
def test_weak_agent_failure_can_be_calibrated_with_independent_successful_capacity(fixture, zero):
    frozen, entry, report, load, _ = fixture
    capacity = entry("environment_capacity", success=True)
    generation = entry("agent_generation", zero=zero)
    result = load(report([capacity, generation]))
    assert result["status"] == "native_pilot_passed" and result["agent_task_success_required"] is False
    assert result["conservative_requirements_before_margin"]["input_tokens"] == 20 * frozen["provider_calls"]
    assert result["conservative_requirements_before_margin"]["policy_wall_seconds"] > .2 * frozen["provider_calls"]


def test_sorting_zero_action_uses_its_actual_nested_physics_channel(fixture, tmp_path):
    frozen, entry, _, _, _ = fixture
    generation = entry("agent_generation", zero=True, task="logistics_sorting")
    assert calibration._measure(generation, tmp_path, frozen, evidence_role="agent_generation")["native_commands"] == 0


@pytest.mark.parametrize("missing", ["environment_capacity", "agent_generation"])
def test_neither_usage_alone_nor_hardware_alone_qualifies(fixture, missing):
    _, entry, report, load, _ = fixture
    role = "agent_generation" if missing == "environment_capacity" else "environment_capacity"
    with pytest.raises(ValueError, match="both environment capacity"):
        load(report([entry(role, success=role == "environment_capacity")]))


def test_failed_environment_reference_does_not_prove_capacity(fixture):
    _, entry, report, load, _ = fixture
    with pytest.raises(ValueError, match="complete the native work order"):
        load(report([entry("environment_capacity"), entry("agent_generation")]))


def test_other_agent_usage_cannot_qualify_weak_agent(fixture):
    _, entry, report, load, _ = fixture
    capacity, generation = entry("environment_capacity", success=True), entry("agent_generation")
    generation["agent_revision_sha256"] = sha256("another_agent")
    with pytest.raises(ValueError, match="this agent's actual task"):
        load(report([capacity, generation]))


def test_standalone_hello_without_actual_work_order_rejected(fixture):
    _, entry, report, load, requests = fixture
    rows = [entry("environment_capacity", success=True), entry("agent_generation")]
    requests["agent_generation"].pop("work_order")
    with pytest.raises(ValueError, match="actual frozen task work order"):
        load(report(rows))


def test_cached_only_model_pilot_does_not_verify_live_provider(fixture):
    _, entry, report, load, _ = fixture
    capacity, generation = entry("environment_capacity", success=True), entry("agent_generation")
    path = Path(generation["provider_response_refs"][0]["path"])
    response = json.loads(path.read_text())
    response["cache_hit"] = True
    path.write_text(json.dumps(response))
    generation["provider_response_refs"] = [calibration.evidence_reference(path)]
    with pytest.raises(ValueError, match="live task provider response"):
        load(report([capacity, generation]))


@pytest.mark.parametrize("foreign_trial", [False, True])
def test_model_pilot_is_bound_to_the_actual_repetition(fixture, foreign_trial):
    _, entry, report, load, requests = fixture
    capacity = entry("environment_capacity", success=True)
    generation = entry("agent_generation", episode_context={"episode_id": "trial_1", "agent_seed": 12,
                                                           "execution_seed": 7, "repetition": 1})
    if foreign_trial:
        requests["agent_generation"]["episode_context"]["repetition"] = 2
        with pytest.raises(ValueError, match="not bound to this native task"):
            load(report([capacity, generation]))
    else:
        assert load(report([capacity, generation]))["status"] == "native_pilot_passed"


@pytest.mark.parametrize("change,reason", [("hello", "public task block"),
    ("foreign_task", "not bound to this native task"), ("private_task", "not bound to this native task"),
    ("semantic_hash", "accounted request identity"), ("foreign_path", "this native attempt"),
    ("observation", "actual callback input")])
def test_live_usage_must_reopen_the_actual_task_request_and_callback_context(fixture, change, reason):
    _, entry, report, load, _ = fixture
    capacity, generation = entry("environment_capacity", success=True), entry("agent_generation")
    native_path = Path(generation["native_result"]["path"])
    native = json.loads(native_path.read_text())
    event = native["native_budget_enforcement"]["provider_usage_events"][0]
    request_path, context_path = native_path.parent / event["request_ref"], native_path.parent / event["context_ref"]
    payload, context_file = json.loads(request_path.read_text()), json.loads(context_path.read_text())
    if change == "hello":
        payload["messages"] = [{"role": "user", "content": "hello"}]
    elif change == "foreign_task":
        event["task_context"]["work_order_hash"] = sha256("another_work_order")
    elif change == "private_task":
        event["task_context"]["public_task"]["world_fact"] = {"hidden_pose": [1., 2., 3.]}
    elif change == "semantic_hash":
        payload["temperature"] = .5
    elif change == "foreign_path":
        event["request_ref"] = "../another_attempt/request.json"
    else:
        context_file["observation"]["joint_positions"] = [1.]
    request_path.write_text(json.dumps(payload))
    context_path.write_text(json.dumps(context_file))
    event["request_sha256"] = calibration.evidence_reference(request_path)["sha256"]
    event["context_sha256"] = calibration.evidence_reference(context_path)["sha256"]
    if change != "semantic_hash":
        event["request_hash"] = sha256(payload)
    native_path.write_text(json.dumps(native))
    generation["native_result"] = calibration.evidence_reference(native_path)
    with pytest.raises(ValueError, match=reason):
        load(report([capacity, generation]))


@pytest.mark.parametrize("change", ["digest", "physics", "tail", "attribution", "infra"])
def test_zero_action_generation_requires_complete_known_failure(fixture, change):
    _, entry, report, load, _ = fixture
    capacity, generation = entry("environment_capacity", success=True), entry("agent_generation", zero=True)
    path = Path(generation["native_result"]["path"])
    native = json.loads(path.read_text())
    if change == "digest":
        native["state_digest"] = sha256("wrong")
    elif change == "physics":
        native["observations"][0]["world_fact"]["physics_valid"] = False
    elif change == "tail":
        native["uncertain_tail"] = True
    elif change == "attribution":
        native["generation_failure"]["attributable_to_agent"] = False
    else:
        native["status"] = "infra_error"
    path.write_text(json.dumps(native))
    generation["native_result"] = calibration.evidence_reference(path)
    with pytest.raises(ValueError, match="generation calibration"):
        load(report([capacity, generation]))


@pytest.mark.parametrize("resource", ["policy_wall_seconds", "input_tokens", "output_tokens"])
def test_combined_forecast_cannot_borrow_capacity_or_understate_many_model_calls(resource):
    budget = {"policy_wall_seconds": 100., "provider_calls": 10, "input_tokens": 1000, "output_tokens": 1000}
    capacity = [{"policy_wall_seconds": 30.}]
    generation = {"policy_wall_seconds": 1., "provider_calls": 1,
                  "peak_input_tokens_per_call": 1, "peak_output_tokens_per_call": 1}
    generation[{"policy_wall_seconds": "policy_wall_seconds", "input_tokens": "peak_input_tokens_per_call",
                "output_tokens": "peak_output_tokens_per_call"}[resource]] = 6. if resource == "policy_wall_seconds" else 90
    with pytest.raises(ValueError, match="25 percent budget margin: " + resource):
        calibration.split_requirements(capacity, [generation], budget)


def test_cli_combines_successful_capacity_and_failed_agent_usage(fixture, tmp_path, monkeypatch):
    from tools.calibrate_eal_native_budget import main
    frozen, entry, report, load, _ = fixture
    capacity, generation = entry("environment_capacity", success=True), entry("agent_generation")
    capacity_path = report([capacity])
    generation["measurements"] = calibration._measure(generation, tmp_path, frozen, evidence_role="agent_generation")
    budget_path = tmp_path / "budget.json"
    budget_path.write_text(json.dumps(frozen))
    monkeypatch.setattr(calibration, "seal_pilot", lambda **kwargs: generation)
    output = tmp_path / "combined.json"
    args = ["--task", "tote_exchange", "--robot", "pal_tiago_dual", "--horizon", "short",
            "--budget", str(budget_path), "--plan-hash", "plan", "--evidence-role", "agent_generation",
            "--capacity-report", str(capacity_path), "--output", str(output)]
    for flag, key in (("--native-result", "native_result"), ("--lifecycle", "lifecycle"),
                      ("--phase-timings", "phase_timings")):
        args += [flag, generation[key]["path"]]
    args += ["--provider-response", generation["provider_response_refs"][0]["path"]]
    assert main(args) == 0
    assert load(output)["agent_task_success_required"] is False
    combined = json.loads(output.read_text())
    assert {row["evidence_role"] for row in combined["pilots"]} == {"environment_capacity", "agent_generation"}


def test_environment_verification_rejects_agent_or_custom_policy_capacity(tmp_path, monkeypatch):
    from fede.eal import comparison_campaign
    from fede.eal.scenes import generator
    frozen = budget_for(json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text()),
                        "tote_exchange", 1, 120)
    phase = tmp_path / "budget_phase_timings.json"
    phase.write_text(json.dumps({"budget_hash": sha256(frozen), "policy_wall_seconds": .2}))
    result = {"budget_phase_timings_sha256": calibration.evidence_reference(phase)["sha256"]}
    (tmp_path / "result.json").write_text(json.dumps(result))
    native_path = tmp_path / "native.json"
    native_path.write_text(json.dumps({"native_budget_enforcement": {
        "agent_profile": "offline_data_engine", "policy_wall_seconds": .2}}))
    request = {"task": "tote_exchange", "effective_budget": frozen, "budget_hash": sha256(frozen),
               "scene_manifest": "scene", "agent_profile": "offline_data_engine", "reference": True}
    monkeypatch.setattr(comparison_campaign, "_verify_native_receipt", lambda *args: request)
    monkeypatch.setattr(generator, "load_scene", lambda _: {"embodiment": {"id": "pal_tiago_dual"}, "scene_content_hash": "scene"})
    record = {"task": "tote_exchange", "robot": "pal_tiago_dual",
              "native_result": calibration.evidence_reference(native_path),
              "phase_timings": calibration.evidence_reference(phase),
              "lifecycle": {"path": str(tmp_path / "lifecycle.json")}}
    assert calibration._verify_calibration_execution(record, tmp_path, frozen, environment_capacity=True) == request
    for mutation in ({"reference": False}, {"policy": "my_script:policy"}, {"agent_integration": {"revision_sha256": "agent"}}):
        changed = dict(request)
        request.update(mutation)
        with pytest.raises(ValueError, match="native engineering reference"):
            calibration._verify_calibration_execution(record, tmp_path, frozen, environment_capacity=True)
        request.clear()
        request.update(changed)


def test_native_scene_inventory_prevents_relabelling_single_parcel_as_long_capacity(tmp_path, monkeypatch):
    from fede.eal import comparison_campaign
    from fede.eal.comparison import work_order
    from fede.eal.scenes import generator
    frozen = budget_for(json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text()),
                        "logistics_sorting", 2, 1000)
    spec = {"episode_seed": 7, "task_binding": {"native_manifest": {"objects": {"a": {}, "b": {}}}}}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    order = work_order("logistics_sorting", "long", spec, seed=7)
    forged = copy.deepcopy(order)
    forged["targets"] = forged["targets"][:1]
    forged["target_count"] = 1
    phase = tmp_path / "budget_phase_timings.json"
    phase.write_text(json.dumps({"budget_hash": sha256(frozen), "policy_wall_seconds": .2}))
    (tmp_path / "result.json").write_text(json.dumps({
        "budget_phase_timings_sha256": calibration.evidence_reference(phase)["sha256"]}))
    native_path = tmp_path / "native.json"
    native_path.write_text(json.dumps({"native_budget_enforcement": {
        "agent_profile": "offline_data_engine", "policy_wall_seconds": .2}}))
    request = {"task": "logistics_sorting", "effective_budget": frozen, "budget_hash": sha256(frozen),
               "scene_manifest": str(tmp_path / "scene.json"), "agent_profile": "offline_data_engine",
               "reference": True, "work_order": forged}
    monkeypatch.setattr(comparison_campaign, "_verify_native_receipt", lambda *args: request)
    monkeypatch.setattr(generator, "load_scene", lambda _: {"embodiment": {"id": "pal_tiago_dual"},
                       "scene_content_hash": "scene", "scene_spec_path": "spec.json"})
    record = {"task": "logistics_sorting", "robot": "pal_tiago_dual", "horizon": "long",
              "evidence_role": "environment_capacity", "target_count": 1, "work_order_hash": sha256(forged),
              "native_result": calibration.evidence_reference(native_path),
              "phase_timings": calibration.evidence_reference(phase),
              "lifecycle": {"path": str(tmp_path / "lifecycle.json")}}
    with pytest.raises(ValueError, match="actual native scene inventory"):
        calibration._verify_calibration_execution(record, tmp_path, frozen, environment_capacity=True)


def test_global_success_without_all_shelf_targets_cannot_qualify_capacity(fixture):
    _, entry, report, load, requests = fixture
    capacity, generation = entry("environment_capacity", success=True), entry("agent_generation")
    order = requests["environment_capacity"]["work_order"]
    order["target_count"] = 2
    order["targets"] = [{"target_id": "a", "entity_id": "old_a", "slot_id": "s1"},
                        {"target_id": "b", "entity_id": "old_b", "slot_id": "s2"}]
    capacity["work_order_hash"] = sha256(order)
    capacity["target_count"] = 2
    path = Path(capacity["native_result"]["path"])
    native = json.loads(path.read_text())
    native["judgement"] = {"target_results": {"s1": {"task_success": True}}}
    path.write_text(json.dumps(native))
    capacity["native_result"] = calibration.evidence_reference(path)
    with pytest.raises(ValueError, match="full-shelf target"):
        load(report([capacity, generation]))
