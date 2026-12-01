from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from fede.eal.backends.isaac_sorting import IsaacSortingBackend
from fede.eal.offline_cap import (
    API_METHODS,
    CODEX_GENERATION_COMMAND,
    CapabilityProxy,
    _execute,
    executor_identity,
    parse_source,
)


def test_program_executes_real_api_reads_and_actions_and_rejects_state_mutation():
    calls = []
    api = SimpleNamespace(observe=lambda: {"world_fact": {"objects": ["parcel"]}},
                          sort_all=lambda queue: calls.append(queue))
    _execute('''def run(api):
    facts = api.observe()["world_fact"]
    api.sort_all(facts["objects"])
''', api)
    assert calls == [["parcel"]]
    for source in ('def run(api):\n    api.set_state({})\n',
                   'import os\ndef run(api):\n    pass\n',
                   'def run(api):\n    api.backend.reset()\n'):
        with pytest.raises(ValueError):
            parse_source(source)


def test_full_fact_context_is_detached_and_preserves_robot_channel():
    state = {"physics": {"objects": {"parcel": {"position": [1., 2., 3.]}}},
             "controller": {"joint_targets": [0.1]}}
    backend = object.__new__(IsaacSortingBackend)
    backend.native = SimpleNamespace(_native_boundary_state=lambda: state,
        manifest={"objects": {"parcel": {}}, "robot": {"geometry": "full"}},
        judgement_profile={"predicate": "frozen"})
    backend.scene_manifest = {"bindings": {"task_parcels": ["parcel"]}}
    backend.task_id, backend.target = "physical_sorting_v2", None
    robot = {"joint_positions": [0.2]}
    original_state, original_robot = deepcopy(state), deepcopy(robot)
    value = backend.data_engine_observation(robot)
    assert value["world_fact"] == original_state
    assert value["robot_observable"] == original_robot
    assert value["controller_geometry"]["robot"] == {"geometry": "full"}
    value["world_fact"]["physics"]["objects"].clear()
    value["robot_observable"]["joint_positions"][0] = 9.
    assert state == original_state and robot == original_robot


def test_existing_manifest_offline_cap_bypasses_full_reference_qualification(tmp_path, monkeypatch, capsys):
    from fede.eal.cli import build_parser
    from fede.eal.scenes import cli, generator, native
    manifest = {"task": {"id": "logistics_sorting"}, "embodiment": {"id": "g1_dex3"}}
    monkeypatch.setattr(generator, "load_scene", lambda _: manifest)
    monkeypatch.setattr(generator, "qualify_scene", lambda *a, **kw: pytest.fail("full reference qualification started"))
    calls = []
    def run(scene, output, **kwargs):
        calls.append((scene, output, kwargs))
        return {"status": "valid", "task_success": False, "scene_qualification": "native_startup_and_physics_checks_only"}
    monkeypatch.setattr(native, "run_native_attempt", run)
    args = build_parser().parse_args(["sorting-run", "--scene-manifest", str(tmp_path / "scene_manifest.json"),
        "--cap-program", str(tmp_path / "program.py"), "--output", str(tmp_path / "result")])
    assert cli.execute(args) == 0
    assert calls[0][2]["agent_profile"] == "offline_data_engine"
    assert calls[0][2]["qualification_receipt"] is None
    assert "native_startup_and_physics_checks_only" in capsys.readouterr().out


def test_offline_cap_requires_explicit_profile_and_keeps_online_qualification():
    from tools.run_eal_sorting_native import require_qualified_actor_scope
    request = {"mode": "attempt", "cap_program": "program.py", "agent_profile": "offline_data_engine"}
    require_qualified_actor_scope(request)
    with pytest.raises(ValueError, match="qualification"):
        require_qualified_actor_scope({**request, "agent_profile": "online_runtime"})
    with pytest.raises(ValueError, match="qualification"):
        require_qualified_actor_scope({"mode": "attempt", "policy": "online:policy", "agent_profile": "online_runtime"})


def test_runtime_proxy_denies_alias_access_to_raw_implementation_handles():
    raw = SimpleNamespace(backend=object(), cell=object(), output=object(),
                          observe=lambda: {"world_fact": {"parcel": [1., 2., 3.]}})
    alias = CapabilityProxy(raw)
    assert alias.observe()["world_fact"]["parcel"] == [1., 2., 3.]
    for name in ("backend", "cell", "output", "_backend", "__dict__", "__class__",
                 "_CapabilityProxy__capabilities"):
        with pytest.raises(AttributeError):
            getattr(alias, name)
    with pytest.raises(AttributeError):
        alias.backend = raw.backend
    for name in ("backend", "cell", "output"):
        with pytest.raises(ValueError):
            parse_source("def run(api):\n    alias = api\n    value = alias." + name + "\n")


def test_executor_identity_covers_permissions_provider_and_pure_generation_flags():
    from fede.providers.base import GenerationRequest
    from fede.providers.codex_cli import CodexCLIProvider
    identity = executor_identity()
    expected = {"src/fede/eal/offline_cap.py", "src/fede/eal/cap_bridge.py",
        "src/fede_runtime/permissions.py", "src/fede/providers/base.py", "src/fede/providers/codex_cli.py",
        "src/fede/providers/reliable.py"}
    expected.update({"src/fede/eal/logistics_skills.py", "src/fede/eal/logistics_providers.py",
        "src/fede/eal/logistics_contracts.py", "src/fede/eal/tote_native_api.py", "src/fede/eal/native_program_pump.py"})
    assert set(identity["files"]) == expected
    assert identity["syntax_allowlist"] == sorted(API_METHODS)
    assert {"controller_step", "controller_status", "source_excerpt"}.isdisjoint(identity["capabilities"])
    assert {"command", "observe", "plan_navigation", "plan_motion"} <= set(identity["capabilities"])
    assert identity["execution_tooling"] is False and identity["no_external_io"] is True
    provider = CodexCLIProvider(command=CODEX_GENERATION_COMMAND, model_id="gpt-6.1-sol")
    command = provider._command_for_request(GenerationRequest(model="gpt-6.1-sol"), [], "/tmp/offline-cap")
    assert command[:len(CODEX_GENERATION_COMMAND)] == list(CODEX_GENERATION_COMMAND)
    assert "--output-last-message" in command and "--model" in command


def test_action_contract_exposes_actual_native_duration_rule_and_detached_payload(tmp_path):
    from fede.eal.offline_cap import CONTRACT, SortingDataEngineAPI, sorting_action_contract
    from logistics_benchmark.runtime.primitives.actions import ActionLimits, ActionRejected

    settings = SimpleNamespace(physics=SimpleNamespace(control_hz=250, timestep=0.001))
    native = SimpleNamespace(settings=settings, limits=ActionLimits(settings, {"arm_limits": {}}),
                             time=0., _native_edge_sink=object())
    contract = sorting_action_contract(native)
    duration = contract["duration"]
    assert duration["available"] and duration["quantum_seconds"] == 0.004
    assert duration["maximum_seconds"] == 1.0
    assert duration["source"].endswith("ActionLimits.duration")
    assert duration["source_sha256"].startswith("sha256:")
    # Use the actual untouched validator to check the real smoke's rejected
    # and accepted examples; the descriptor must explain their difference.
    with pytest.raises(ActionRejected, match="whole controller periods"):
        native.limits.duration(0.05)
    assert native.limits.duration(0.1) == 0.1
    assert contract["fields"]["exclusive_allowed_fields"] == ["joint_efforts", "seconds"]
    assert "integer-controller-period" in CONTRACT and 'api.knowledge("action_contract")' in CONTRACT
    backend = SimpleNamespace(native=native,
        _capture_media=lambda trace, delivered: {"sample_id": "sample", "joint_positions": [0.]},
        data_engine_observation=lambda robot: {"world_fact": {"physics": {}},
            "robot_observable": robot, "scene": {}, "task": {}, "controller_geometry": {}})
    knowledge = {"scene_spec": {}, "task": {}, "calibration": {}, "action_contract": contract}
    api = SortingDataEngineAPI(backend, SimpleNamespace(), knowledge, tmp_path)
    observed = api.observe()
    assert observed["action_contract"] == contract
    assert api.knowledge("action_contract") == contract
    observed["action_contract"]["fields"]["allowed_fields"].clear()
    copied = api.knowledge("action_contract")
    copied["duration"]["maximum_seconds"] = 99.
    assert knowledge["action_contract"]["duration"]["maximum_seconds"] == 1.0
    assert knowledge["action_contract"]["fields"]["allowed_fields"]
    import json
    evidence = json.loads((tmp_path / "observation_0000.json").read_text())
    assert evidence["action_contract"] == contract


def test_action_contract_missing_native_limits_reports_unavailable_without_filling_bounds():
    from fede.eal.offline_cap import sorting_action_contract
    contract = sorting_action_contract(SimpleNamespace())
    assert contract["duration"]["available"] is False
    assert "quantum_seconds" not in contract["duration"]
    assert "maximum_seconds" not in contract["duration"]
    assert contract["physics_timestep"]["available"] is False


def test_implicit_tiago_publishes_only_actuator_fields_supported_by_actual_deployment():
    from fede.eal.offline_cap import sorting_action_contract
    from logistics_benchmark.runtime.primitives.actions import ActionLimits
    settings = SimpleNamespace(physics=SimpleNamespace(control_hz=250, timestep=.001))
    native = SimpleNamespace(settings=settings, limits=ActionLimits(settings, {"arm_limits": {}}),
        controller=SimpleNamespace(control_mode="articulation_joint_position_velocity"))
    contract = sorting_action_contract(native)
    fields = contract["fields"]
    assert fields["available"] is True and "joint_efforts" not in fields["allowed_fields"]
    assert {"seconds", "base_velocity", "arm_targets", "hand_targets", "joint_positions", "joint_velocities"} <= set(fields["allowed_fields"])
    assert fields["unavailable_fields"]["joint_efforts"]["available"] is False
    assert "exclusive_field" not in fields and "exclusive_allowed_fields" not in fields
    assert contract["duration"]["quantum_seconds"] == .004
    native.controller.control_mode = "articulation_joint_efforts"
    effort = sorting_action_contract(native)
    assert "joint_efforts" in effort["fields"]["allowed_fields"]
    assert effort["fields"]["exclusive_allowed_fields"] == ["joint_efforts", "seconds"]
    assert 'joint_velocities' not in effort['fields']['allowed_fields']
    assert effort['fields']['unavailable_fields']['joint_velocities']['available'] is False
