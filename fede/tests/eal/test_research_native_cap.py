"""CPU integration seams only; these tests are not native PhysX certificates."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fede.eal.interactive_trial import InteractiveTrialDriver, source_sha256
from fede.eal.native_budget import activate_native_budget_guard
from fede.eal.offline_cap import API_METHODS, CapabilityProxy, SortingCaPExecutor
from fede.eal.research_native_cap import (
    NativeLiveContinuationRejected, ResearchSortingDataEngineAPI,
    make_research_sorting_executor, native_sorting_program_callback,
)
from fede.eal.schema import sha256
from fede.providers.base import ProviderError
from test_sorting_generation_failure import backend as cpu_sorting_backend


def test_sorting_source_excerpt_reads_only_bound_bytes_and_never_dispatches_physics(tmp_path):
    source="first line\nsecond line\nthird line\n"
    host=SimpleNamespace(native=SimpleNamespace(time=0.),budget_guard=None)
    api=ResearchSortingDataEngineAPI(host,SimpleNamespace(),{"kinematics_source":source},tmp_path,{})
    api.bind_initial_contract({"authored_sources":{"controller.py":{"source":source,"source_sha256":source_sha256(source)}}})
    result=CapabilityProxy(api).source_excerpt("controller.py",2,3)
    assert result["source"]=="second line\nthird line\n" and result["source_sha256"]==source_sha256(source)
    assert CapabilityProxy(api).source_excerpt("kinematics_source",1,1)["source"]=="first line\n"
    for name,start,end in [("/etc/passwd",1,1),("controller.py",0,2),("controller.py",1,4)]:
        with pytest.raises((KeyError,ValueError)):api.source_excerpt(name,start,end)
    assert host.native.time==0. and len(api.calls)==3


@pytest.fixture
def environment(tmp_path, monkeypatch):
    """Keep actual executor/API/backend code; replace only asset/sensor fixtures."""
    adapter = cpu_sorting_backend()
    adapter.target = None
    adapter.native.judgement_profile = {}
    adapter.native.limits.duration = lambda duration: duration
    original_state = adapter.native.evaluation_state
    def state():
        value = original_state()
        value.update(robot_upright=True, physics_tick=round(adapter.native.time / .01))
        return value
    adapter.native.evaluation_state = state
    job = {"task_id": "physical_sorting_single_v2", "target_id": "parcel"}
    adapter._capture_media = lambda trace, delivered: {
        "sample_id": "cpu_sensor", "joint_positions": [0.], "job_instruction": copy.deepcopy(job)}
    manifest = {"scene_spec_hash": sha256("spec"), "scene_content_hash": sha256("content")}
    monkeypatch.setattr("fede.eal.scenes.generator.load_scene", lambda path: manifest)
    monkeypatch.setattr("logistics_benchmark.scripted.Cell", lambda *args, **kwargs:
        SimpleNamespace(objects={"parcel": {}}, log=[], backend=args[0]))
    def setup(self, request, backend, spec, task, output):
        self.request, self.backend = request, backend
        self.output = Path(output) / "cap_generation"
        self.output.mkdir(parents=True)
        self.effective_budget = copy.deepcopy(backend.episode["effective_budget"])
        self.knowledge = {"scene_spec": {}, "task": {}, "calibration": {},
                          "action_contract": {"fields": {"allowed_fields": ["seconds", "base_velocity"]}}}
        self.metadata = {"executor_identity": {"sha256": sha256("fixture_executor")}}
        self.api = None
        (self.output / "knowledge.json").write_text(json.dumps(self.knowledge))
    monkeypatch.setattr(SortingCaPExecutor, "__init__", setup)
    from tools.fede.prepare_eal_agent_research import provider_configuration
    _, contract = provider_configuration("gpt-6.1-sol")
    request = {"agent_profile": "offline_data_engine", "work_order": {"horizon": "short"},
        "scene_manifest": str(tmp_path / "scene_manifest.json"),
        "episode_context": {"episode_id": "root_1", "execution_seed": 1},
        "agent_integration": {"agent": "cap", "agent_profile": "offline_data_engine",
            "revision_sha256": sha256("agent_integration"), "provider_contract": contract}}
    return adapter, request, job


@pytest.mark.parametrize("use_primitive", [False, True])
def test_native_program_reaches_existing_backend_trace_and_budget(environment, tmp_path,
                                                                  monkeypatch, use_primitive):
    adapter, request, job = environment
    program = """def policy(api, memory, public_task):
    observed = api.observe()
    memory['target'] = public_task['target_id']
    api.command({'seconds': 0.04, 'base_velocity': [0.1, 0.0, 0.0]})
    api.command({'seconds': 0.04, 'base_velocity': [0.0, 0.0, 0.0]})
"""
    if use_primitive:
        program = program.replace(
            "api.command({'seconds': 0.04, 'base_velocity': [0.1, 0.0, 0.0]})",
            "api.sort_all([public_task['target_id']])")
        def primitive(cell, parcels):
            assert parcels == ["parcel"]
            # Only replace the mechanical-controller body. The existing API,
            # bridge, command validator, edge stream and budget remain real.
            cell.backend._eal_reference_bridge._command({
                "seconds": .04, "base_velocity": [.1, 0., 0.]})
        monkeypatch.setattr("logistics_benchmark.scripted.reference_sort_all", primitive)
    config = {"schema": "fede.eal.frozen_trial_policy.v1", "task": "logistics_sorting",
        "execution_mode": "native_api_program", "agent_revision_id": sha256("agent"),
        "harness_sha256": sha256("harness"), "skill_manifest": {}, "initial_memory": {},
        "initial_contract": {}, "generation_config": {"model": "gpt-6.1-sol"},
        "initial_program": {"source": program, "source_sha256": source_sha256(program),
                            "revision_id": "initial_program"}}
    def hook(api, public_task):
        driver = InteractiveTrialDriver(config, tmp_path / "agent_trial", native_api=api)
        try:
            return driver.run_native_program(public_task)
        finally:
            (tmp_path / "agent_trial/report.json").write_text(json.dumps(driver.report()))
    executor, metadata = make_research_sorting_executor(hook, request, adapter, {}, {}, tmp_path)
    result = adapter.run_attempt({"attempt_id": "native_program", "agent_profile": "offline_data_engine",
        "data_engine_executor": executor, "data_engine_program_metadata": metadata,
        "privileged_inputs_used": ["world_fact", "robot_observable", "authored_primitives"]})
    executor.finalize()
    assert result["status"] == "valid" and not result["task_success"]
    assert len(result["actions"]) == 8
    assert result["native_budget_enforcement"]["used"]["native_commands"] == 8
    assert result["native_budget_enforcement"]["used"]["provider_calls"] == 0
    assert result["native_budget_enforcement"]["unsettled_physics_ticks"] == 0
    assert adapter.native.time == pytest.approx(.08)
    assert adapter.native._eal_reference_bridge is None and adapter.native._reference_deadline is None
    assert (tmp_path / "cap_generation/program.py").read_text() == program
    assert metadata["program_sha256"] == source_sha256(program)
    assert metadata["reset_count"] == 0 and metadata["program_execution_complete"] is True
    assert json.loads((tmp_path / "agent_trial/report.json").read_text())["final_memory"] == {"target": "parcel"}
    assert metadata["program_revisions"][0]["revision_id"] == "initial_program"
    assert metadata["attempt_execution_identity"]["scene_identity_modified"] is False
    actual_methods = sorted(name for name in API_METHODS if callable(getattr(executor.api, name, None)))
    assert metadata["capabilities"] == actual_methods
    assert metadata["executor_identity"]["capabilities"] == actual_methods
    assert metadata["syntax_allowlist"] == sorted(API_METHODS)
    assert {"controller_step", "controller_status"}.isdisjoint(actual_methods)
    assert "source_excerpt" in actual_methods
    advertised = json.loads((tmp_path / "cap_generation/input_context.json").read_text())["native_api"]
    assert advertised["methods"] == actual_methods
    assert advertised["syntax_allowlist"] == sorted(API_METHODS)


@pytest.mark.parametrize("failure,classification", [
    (ValueError("program failure"), "program_error"),
    (ProviderError("provider outcome unknown"), "infrastructure_error"),
])
def test_failed_hook_classifies_evidence_and_releases_bridge(environment, tmp_path, failure, classification):
    adapter, request, _ = environment
    def hook(api, public_task):
        raise failure
    executor, metadata = make_research_sorting_executor(hook, request, adapter, {}, {}, tmp_path)
    adapter.run_attempt({"attempt_id": "native_program", "agent_profile": "offline_data_engine",
        "data_engine_executor": executor, "data_engine_program_metadata": metadata})
    executor.finalize()
    assert classification in metadata and metadata["program_execution_complete"] is False
    assert (tmp_path / "cap_generation/execution_manifest.json").is_file()
    assert adapter.native._eal_reference_bridge is None and adapter.native._reference_deadline is None
    if classification == "infrastructure_error":
        assert "program_error" not in metadata


def test_cap_native_hook_is_explicit_and_aspire_cannot_select_it(environment):
    _, request, _ = environment
    def policy(observation):
        return None
    hook = lambda api, task: None
    policy.run_sorting_program = hook
    assert native_sorting_program_callback(policy, request) is hook
    aspire = copy.deepcopy(request)
    aspire["agent_integration"]["agent"] = "aspire"
    assert native_sorting_program_callback(policy, aspire) is None
    assert native_sorting_program_callback(policy, {}) is None
    online = copy.deepcopy(request)
    online["agent_profile"] = "online_runtime"
    with pytest.raises(ValueError, match="offline"):
        native_sorting_program_callback(policy, online)


def test_tiago_program_cannot_call_g1_mechanical_primitives(environment, tmp_path):
    adapter, request, _ = environment
    executor, metadata = make_research_sorting_executor(
        lambda api, task: api.sort_all(["parcel"]), request, adapter, {}, {}, tmp_path)
    executor.knowledge["robot_profile"] = {"id": "pal_tiago_dual"}
    result = adapter.run_attempt({"attempt_id": "native_program", "agent_profile": "offline_data_engine",
        "data_engine_executor": executor, "data_engine_program_metadata": metadata})
    executor.finalize()
    assert result["status"] == "invalid_vacuous" and result["actions"] == []
    assert metadata["program_error"]["type"] == "ValueError"
    assert "G1 mechanical primitives are unavailable for TIAGo" in metadata["program_error"]["message"]


def live_api(tmp_path):
    physical = {"physics_valid": True, "robot_upright": True, "physics_tick": 8,
        "qpos": [0.] * 8, "qvel": [0.] * 7, "objects": {"parcel": {"contacts_valid": True}},
        "robot_environment_contacts": {"valid": True}}
    trace = SimpleNamespace(complete=lambda: True, pending=None, uncertain_tail=[],
                            observations=[{"physics_tick": 8}])
    native = SimpleNamespace(time=.08, _valid=True, _native_edge_sink=trace,
        _native_boundary_state=lambda: {"physics": physical}, _native_pending_commands=[],
        _native_edge_active=False)
    api = ResearchSortingDataEngineAPI(SimpleNamespace(native=native), SimpleNamespace(), {}, tmp_path, {})
    return api, physical, trace, native


def test_host_continuation_check_is_read_only_and_not_a_generated_capability(tmp_path):
    api, physical, trace, native = live_api(tmp_path)
    before = copy.deepcopy(physical)
    api.assert_live_continuable()
    assert physical == before and native.time == .08
    with pytest.raises(AttributeError):
        CapabilityProxy(api).assert_live_continuable()
    record = json.loads((tmp_path / "api_calls.jsonl").read_text())
    assert record["status"] == "passed" and record["kind"] == "live_continuation_check"


def test_frozen_initial_contract_has_complete_detached_runtime_access(environment, tmp_path):
    adapter, request, _ = environment
    sources = {"controller.py": {"source": "complete controller source", "source_sha256": sha256("source")}}
    contract = {"authored_sources": sources, "native_api_contract": "full frozen contract"}
    seen = []
    def hook(api, public_task):
        api.bind_initial_contract(contract)
        api.bind_initial_contract(copy.deepcopy(contract))
        proxy = CapabilityProxy(api)
        seen.append(proxy.observe()["initial_contract"])
        seen.append(proxy.knowledge("initial_contract"))
        seen.append(proxy.knowledge("authored_sources"))
        seen[0]["authored_sources"].clear()
        assert proxy.knowledge("authored_sources") == sources
        with pytest.raises(AttributeError):
            proxy.bind_initial_contract({})
        with pytest.raises(ValueError, match="cannot change"):
            api.bind_initial_contract({"authored_sources": {}})
    executor, metadata = make_research_sorting_executor(hook, request, adapter, {}, {}, tmp_path)
    adapter.run_attempt({"attempt_id": "native_program", "agent_profile": "offline_data_engine",
        "data_engine_executor": executor, "data_engine_program_metadata": metadata})
    executor.finalize()
    assert metadata["program_execution_complete"] is True
    assert seen[1] == contract and seen[2] == sources
    assert json.loads((tmp_path / "cap_generation/initial_contract.json").read_text()) == contract


@pytest.mark.parametrize("change", ["nonfinite", "invalid", "fall", "contacts", "pending", "uncertain", "clock"])
def test_unknown_or_invalid_native_boundary_cannot_repair(tmp_path, change):
    api, physical, trace, native = live_api(tmp_path)
    if change == "nonfinite": physical["qpos"][0] = float("nan")
    elif change == "invalid": physical["physics_valid"] = False
    elif change == "fall": physical["physical_failure_reason"] = "tilt"
    elif change == "contacts": physical["objects"]["parcel"]["contacts_valid"] = False
    elif change == "pending": native._native_pending_commands.append({"command": "unknown"})
    elif change == "uncertain": trace.uncertain_tail.append({"unknown": True})
    elif change == "clock": physical["physics_tick"] = 9
    with pytest.raises(NativeLiveContinuationRejected):
        api.assert_live_continuable()
