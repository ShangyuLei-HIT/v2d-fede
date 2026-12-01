"""Synthetic model/native fixtures only. No service or simulator is contacted."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from fede.eal.comparison import budget_for
from fede.eal.interactive_trial import (POLICY_SCHEMA, FrozenTrialPolicy,
    InteractiveTrialDriver, LiveContinueError, TrialProgramError, compile_trial_program,
    make_trial_callback, run_interactive_trial, source_sha256)
from fede.eal.native_budget import NativeBudgetGuard, activate_native_budget_guard
from fede.eal.native_task_context import CONTEXT_SCHEMA, validate_task_bound_request
from fede.eal.schema import sha256
from fede.providers.base import GenerationResponse, Provider, ProviderError


class ScriptedProvider(Provider):
    native_output_limit_enforced = True

    def __init__(self, proposals):
        self.proposals = iter(proposals)
        self.requests = []

    def generate(self, request):
        self.requests.append(request)
        proposal = next(self.proposals)
        if isinstance(proposal, BaseException):
            raise proposal
        proposal = proposal(request) if callable(proposal) else proposal
        return GenerationResponse(json.dumps(proposal), model_id=request.model,
            usage={"input_tokens": 31, "output_tokens": 40}, raw={"usage_is_exact": True})


def context(request):
    return json.loads(next(message["content"][0]["text"] for message in request.messages
        if isinstance(message["content"], list)))


def patch(old, new):
    def proposal(request):
        parent = context(request)["parent"]
        return {"base_hash": parent["base_hash"], "edits": [{"old": old, "new": new}],
            "hypothesis": "synthetic repair", "evidence_refs": ["program_error"],
            "expected_effect": "continue from actual state"}
    return proposal


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(tmp_path / "provider_usage"))
    budget_config = json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text())
    guard = NativeBudgetGuard(budget_for(budget_config, "logistics_sorting", 1, 100))
    job = {"task_id": "physical_sorting_single_v2", "goal": "synthetic fixture"}
    guard.task_context = {"schema": CONTEXT_SCHEMA, "task": "logistics_sorting", "public_task": job,
        "public_task_sha256": sha256(job), "observation_sha256": sha256("callback")}
    guard.task_observation_summary = {}
    config = {"schema": POLICY_SCHEMA, "task": "logistics_sorting", "agent_revision_id": "agent_0",
        "parent_agent_revision_id": "agent_parent", "harness_sha256": sha256("frozen_harness"),
        "skill_manifest": {"global_skill": sha256("frozen skill")}, "initial_memory": {"visited": []},
        "initial_contract": {"action_contract": {"allowed_fields": ["seconds", "base_velocity"]},
            "authored_controller_source": "full read access is authorized"},
        "generation_config": {"model": "gpt-6.1-sol", "max_output_tokens_per_call": 1024},
        "strategy": {"max_repairs": 3}, "trial_id": "trial_1", "physical_episode_id": "root_1"}
    def observation(x=0):
        return {"world_fact": {"x": x, "contacts": ["fixture_contact"]},
                "robot_observable": {"job_instruction": copy.deepcopy(job), "joints": [x]}}
    return config, guard, observation


PROGRAM = """def policy(observation, memory, public_task):
    memory['visited'].append(observation['world_fact']['x'])
    return {'seconds': 0.1, 'base_velocity': [1.0, 0.0, 0.0]}
"""


def test_native_primitive_traces_reference_actual_before_after_camera_frames(settings, tmp_path):
    from types import SimpleNamespace

    config, guard, observation = settings
    config.update(execution_mode="native_api_program")
    api = SimpleNamespace(_observation={}, calls=[])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", native_api=api)
    def sample(index):
        return {"physics_tick": index, "sample_id": f"camera_{index}", "attempt_id": "native_attempt",
                "robot_observable": {
                    "ego_image": {"ref": f"media/{index}.png", "capture_source": "native_robot_camera"},
                    "ego_depth": {"ref": f"media/{index}.npy", "dtype": "float32"}}}
    api._observation = sample(1)
    before = driver._record_native_api_trace("begin", "command", (), {}, None, None, None)
    # A native command, represented by a fixture, supplies the next readback.
    api._observation["robot_observable"]["ego_image"]["ref"] = "mutated_later"
    api._observation = sample(2)
    driver._record_native_api_trace("end", "command", (), {}, None, None, before)
    trace = driver.execution_engine.traces[-1].as_dict()
    assert trace["visual_evidence"]["before_rgb"]["ref"] == "media/1.png"
    assert trace["visual_evidence"]["after_rgb"]["ref"] == "media/2.png"
    assert trace["visual_evidence"]["before_depth"]["sample_id"] == "camera_1"
    assert trace["visual_evidence"]["before_rgb"]["attempt_id"] == "native_attempt"
    assert trace["observation_after"]["native_camera"]["ego_depth"]["ref"] == "media/2.npy"


def test_bootstrap_observes_both_channels_and_budget_binds_actual_request(settings, tmp_path):
    config, guard, observation = settings
    provider = ScriptedProvider([{"program": PROGRAM, "hypothesis": "fixture"}])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    actor = observation()
    actor["robot_observable"]["rgb"] = np.zeros((2, 3, 3), np.uint8)
    with activate_native_budget_guard(guard):
        command = driver.sorting_policy(actor)
    assert command["seconds"] == .1 and driver.memory["visited"] == [0]
    request = provider.requests[0]
    assert validate_task_bound_request(request, guard.task_context)
    actual = context(request)
    assert actual["observation"]["world_fact"]["contacts"] == ["fixture_contact"]
    assert actual["observation"]["robot_observable"]["joints"] == [0]
    assert actual["initial_contract"] == config["initial_contract"]
    assert any(part["type"] == "image_url" for part in request.messages[1]["content"])
    assert list((driver.output / "observations" / "000001").glob("*.png"))


@pytest.mark.parametrize("task,robot", [
    ("logistics_sorting", "g1_dex3"),
    ("logistics_sorting", "pal_tiago_dual"),
    ("tote_exchange", "g1_dex3"),
    ("tote_exchange", "pal_tiago_dual"),
])
def test_actual_native_system_request_scopes_g1_sorting_tools(settings, tmp_path, task, robot):
    from types import SimpleNamespace
    from fede.eal.offline_cap import TIAGO_CONTRACT

    config, guard, observation = settings
    config.update(task=task, execution_mode="native_api_program")
    config["initial_contract"]["robot"] = robot
    guard.task_context["task"] = task
    driver = InteractiveTrialDriver(config, tmp_path / "trial", native_api=SimpleNamespace())
    actor = observation()
    job = actor["robot_observable"]["job_instruction"]
    request, _ = driver._build_generation_request(actor, job, {"kind": "bootstrap"}, guard, None, "scope_capture")
    # Capture the actual encoded request produced by the driver. No provider
    # or simulator is contacted; the observation/task are explicit CPU fixtures.
    (tmp_path / "system_request.json").write_text(json.dumps(request.as_dict(), indent=2))
    system = request.messages[0]["content"]
    assert "api.plan_navigation to preflight base goals" in system
    assert "For G1 logistics_sorting only," in system
    assert "api.plan_pick_stances returns a mapping whose 'candidates' field" in system
    assert "For TIAGo and tote_exchange, follow their own initial_contract" in system
    assert "do not use G1 sorting primitives or plan_pick_stances" in system
    assert "api.plan_pick_stances is unavailable" in TIAGO_CONTRACT


def test_frozen_provider_wait_controls_are_forwarded_to_actual_request(settings, tmp_path):
    config, guard, observation = settings
    controls = {"codex_capacity_retry": {"mode": "until_admitted", "initial_backoff_seconds": 5,
        "max_backoff_seconds": 60}, "codex_response_wait_policy": {"mode": "wait_until_terminal"}}
    config["generation_config"].update(controls)
    provider = ScriptedProvider([{"program": PROGRAM, "hypothesis": "fixture"}])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with activate_native_budget_guard(guard):
        driver.sorting_policy(observation())
    for key, value in controls.items():
        assert provider.requests[0].metadata[key] == value
    assert guard.used["provider_calls"] == 1
    assert guard.used["input_tokens"] == 31 and guard.used["output_tokens"] == 40
    assert guard.used["native_commands"] == 0  # emission is not physical execution
    report = driver.report()
    assert report["task_success"] is None and report["reset_count"] == 0
    assert report["agent_revision_changed"] is False
    assert report["initial_memory_sha256"] == sha256({"visited": []})


def test_full_size_depth_is_compact_on_wire_and_full_in_policy_and_evidence(settings, tmp_path):
    config, guard, observation = settings
    source = """def policy(observation, memory, public_task):
    depth = observation['robot_observable']['depth']
    memory['shape'] = list(depth.shape)
    memory['interior_depth'] = float(depth[111, 222])
    return {'seconds': 0.1}
"""
    provider = ScriptedProvider([{"program": source}])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    actor = observation()
    depth = np.arange(480 * 640, dtype=np.float32).reshape(480, 640) / 10000
    depth[0, 0] = np.inf
    actor["robot_observable"]["depth"] = depth
    actor["robot_observable"]["rgb"] = np.zeros((480, 640, 3), np.uint8)
    with activate_native_budget_guard(guard):
        assert driver.sorting_policy(actor) == {"seconds": .1}
    request = provider.requests[0]
    packet = context(request)["observation"]["robot_observable"]["depth"]
    assert packet["shape"] == [480, 640] and packet["dtype"] == "<f4"
    assert len(packet["sample_grid"]) == 24 and len(packet["sample_grid"][0]) == 32
    assert packet["statistics"]["nonfinite_count"] == 1
    assert packet["sample_grid"][0][0] is None
    assert "full original array" in packet["runtime_access"]
    assert len(json.dumps(request.as_dict()).encode()) < 50000
    assert driver.memory["shape"] == [480, 640]
    assert driver.memory["interior_depth"] == float(depth[111, 222])
    recorded = json.loads((driver.output / "observations/000001/observation.json").read_text())
    path = driver.output / "observations/000001" / recorded["robot_observable"]["depth"]["array_ref"]
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), depth)
    assert recorded["world_fact"] == actor["world_fact"]


def test_authored_sources_compact_request_keeps_full_runtime_reads(settings, tmp_path):
    config, guard, observation = settings
    authored = "\n".join(f"def helper_{i}(value):\n    \"\"\"{'source documentation ' * 30}\"\"\"\n    return value + {i}\n"
                          for i in range(100))
    config["initial_contract"]["authored_sources"] = {"native/kinematics.py": {
        "source": authored, "source_sha256": source_sha256(authored)}}
    config["strategy"]["max_source_prompt_bytes"] = 4096
    source = """def policy(observation, memory, public_task):
    source = observation['initial_contract']['authored_sources']['native/kinematics.py']['source']
    memory['source_len'] = len(source)
    memory['tail'] = source[-30:]
    return {'seconds': 0.1}
"""
    provider = ScriptedProvider([{"program": source}])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    actor = observation()
    actor["controller_geometry"] = {"authored_sources": config["initial_contract"]["authored_sources"],
        "native_geometry": {"wheel_radius_m": .11, "arm_origin": [0, .3, 1.]}}
    with activate_native_budget_guard(guard):
        assert driver.sorting_policy(actor) == {"seconds": .1}
    actual = context(provider.requests[0])
    packed = actual["initial_contract"]["authored_sources"]["native/kinematics.py"]
    assert packed["source_sha256"] == source_sha256(authored)
    assert len(packed["definition_index"]) == 100 and "source" not in packed
    assert actual["observation"]["controller_geometry"]["native_geometry"] == actor["controller_geometry"]["native_geometry"]
    assert len(json.dumps(provider.requests[0].as_dict()).encode()) < 50000
    assert driver.memory["source_len"] == len(authored)
    assert driver.memory["tail"] == authored[-30:]
    frozen = json.loads((driver.output / "frozen_policy.json").read_text())
    assert frozen["initial_contract"]["authored_sources"]["native/kinematics.py"]["source"] == authored


def test_live_native_error_repairs_full_parent_at_fresh_state_without_reset(settings, tmp_path):
    config, guard, observation = settings
    provider = ScriptedProvider([{"program": PROGRAM}, patch("[1.0, 0.0, 0.0]", "[2.0, 0.0, 0.0]")])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    state, observed, executed = {"x": 0}, [], []
    def observe():
        observed.append(state["x"])
        guard.task_context["observation_sha256"] = sha256(state)
        return observation(state["x"])
    def step(command):
        guard.before_command(1)
        executed.append(copy.deepcopy(command))
        state["x"] += command["base_velocity"][0]
        guard.after_command(1)
        if len(executed) == 1:
            raise LiveContinueError("synthetic contact failure; actual state still observable")
        return {"native_command_applied": True}
    with activate_native_budget_guard(guard):
        report = run_interactive_trial(driver, observe=observe, native_step=step,
            is_terminal=lambda actor: actor["world_fact"]["x"] >= 3, max_callbacks=4)
    assert state["x"] == 3 and observed == [0, 1.0, 3.0]
    assert [row["base_velocity"][0] for row in executed] == [1, 2]
    repair = context(provider.requests[1])
    assert repair["observation"]["world_fact"]["x"] == 1
    assert repair["parent"]["source"] == PROGRAM
    assert repair["parent"]["base_hash"] == source_sha256(PROGRAM)
    assert repair["reason"]["command_replay_permitted"] is False
    assert any(event["kind"] == "native_feedback" for event in repair["trace"])
    assert guard.used["native_commands"] == 2 and guard.used["physics_ticks"] == 2
    assert report["final_memory"]["visited"] == [0, 1]
    assert config["initial_memory"] == {"visited": []}
    first, child = report["program_revisions"]
    root, recovery = report["physical_attempts"]
    assert child["program_parent_revision"] == first["revision_id"]
    assert recovery["parent_attempt_id"] == root["attempt_id"]
    assert recovery["physical_episode_id"] == root["physical_episode_id"] == "root_1"
    assert child["agent_revision_id"] == root["agent_revision_id"] == "agent_0"
    assert child["program_parent_revision"] != recovery["parent_attempt_id"]
    assert report["parent_agent_revision_id"] == "agent_parent"
    assert report["task_success"] is None and len(report["physical_attempts"]) == 2


def test_code_error_repair_uses_current_state_and_rolls_back_partial_memory(settings, tmp_path):
    config, guard, observation = settings
    source = PROGRAM.replace("    return", "    if observation['world_fact']['x'] > 0:\n        return 1 / 0\n    return")
    provider = ScriptedProvider([{"program": source}, patch("return 1 / 0", "return {'seconds': 0.2}")])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with activate_native_budget_guard(guard):
        assert driver.sorting_policy(observation(0))["seconds"] == .1
        guard.before_command(1)
        guard.after_command(1)
        assert driver.sorting_policy(observation(7))["seconds"] == .2
    assert context(provider.requests[1])["observation"]["world_fact"]["x"] == 7
    assert driver.memory["visited"] == [0, 7]
    assert len(driver.attempts) == 2 and driver.repairs == 1
    assert driver.report()["recovery_attempted"] is True
    assert driver.report()["pre_action_repairs"] == 0
    assert any(event["kind"] == "program_error" for event in driver.events)


def test_generated_detection_replans_in_current_callback(settings, tmp_path):
    config, guard, observation = settings
    source = "def policy(observation, memory, public_task):\n    replan('fresh contact requires a new plan')\n"
    provider = ScriptedProvider([{"program": source}, patch("replan('fresh contact requires a new plan')", "return {'seconds': 0.1}")])
    config["strategy"]["max_replaced_fraction"] = 1.
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with activate_native_budget_guard(guard):
        assert driver.sorting_policy(observation(8)) == {"seconds": .1}
    assert context(provider.requests[1])["reason"]["error_type"] == "ReplanRequested"
    assert len(driver.attempts) == 1  # no physical prefix exists yet
    assert driver.report()["recovery_attempted"] is False
    assert driver.report()["pre_action_repairs"] == 1


def test_oversized_generated_replan_does_not_expand_event_trace_or_repair_prompt(settings, tmp_path):
    config, guard, observation = settings
    expression = "replan('BEGIN:' + '物流几何' * 500000 + ':END')"
    source = "def policy(observation, memory, public_task):\n    " + expression + "\n"
    provider = ScriptedProvider([{"program": source}, patch(expression, "return {'seconds': 0.1}")])
    config["strategy"]["max_replaced_fraction"] = 1.
    driver = InteractiveTrialDriver(config, tmp_path / "bounded_replan", provider)
    with activate_native_budget_guard(guard):
        assert driver.sorting_policy(observation(8)) == {"seconds": .1}
    error = next(event for event in driver.events if event["kind"] == "program_error")["error"]
    assert len(error) == 32768 and "original_characters=2000010" in error
    assert context(provider.requests[1])["reason"]["error"] == error
    for path in (driver.output / "events").glob("*.json"):
        assert path.stat().st_size < 200000
    for path in (driver.output / "execution_engine/traces").glob("*.json"):
        assert path.stat().st_size < 200000


def test_large_historical_feedback_is_not_repeated_but_latest_reason_is_complete(settings, tmp_path):
    config, guard, observation = settings
    provider = ScriptedProvider([{"program": PROGRAM}, patch("[1.0, 0.0, 0.0]", "[2.0, 0.0, 0.0]")])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    explanation = "exact native geometry excerpt " * 2000
    feedback = {"error": explanation, "command_applied": False, "state_continuable": True}
    with activate_native_budget_guard(guard):
        driver.sorting_policy(observation())
        driver.record_native_feedback(feedback)
        driver.sorting_policy(observation(1))
    repair = context(provider.requests[1])
    assert repair["reason"] == feedback
    historical = next(event for event in repair["trace"] if event["kind"] == "native_feedback")
    packet = historical["feedback"]
    assert packet["prompt_encoding"] == "historical evidence preview"
    assert len(packet["preview"]) == 1536
    original = json.loads((driver.output / packet["full_event_ref"]).read_text())
    assert original["feedback"] == feedback
    assert driver.events[historical["index"]]["feedback"] == feedback
    assert repair["parent"]["source"] == PROGRAM


def test_static_code_rejection_repairs_exact_rejected_parent_before_action(settings, tmp_path):
    config, guard, observation = settings
    source = "def policy(observation, memory, public_task):\n    return {'seconds': 0.1}\n    import os\n"
    provider = ScriptedProvider([{"program": source}, patch("    import os\n", "    # no external capability\n")])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with activate_native_budget_guard(guard):
        assert driver.sorting_policy(observation(4)) == {"seconds": .1}
    assert context(provider.requests[1])["parent"]["source"] == source
    assert context(provider.requests[1])["reason"]["static_rejection"] is True
    rejected, repaired = driver.programs
    assert rejected["validation_status"] == "rejected_static"
    assert repaired["validation_status"] == "executable"
    assert repaired["program_parent_revision"] == rejected["revision_id"]
    assert len(driver.attempts) == 1 and not driver.recovery_attempted
    assert driver.pre_action_repairs == 1 and guard.used["native_commands"] == 0


def test_initial_memory_and_frozen_nested_config_do_not_leak_between_trials(settings, tmp_path):
    config, guard, observation = settings
    frozen = FrozenTrialPolicy.from_config(config)
    provider = ScriptedProvider([{"program": PROGRAM}, {"program": PROGRAM}])
    one = InteractiveTrialDriver(config, tmp_path / "one", provider)
    second_config = {**config, "trial_id": "trial_2", "physical_episode_id": "root_2"}
    two = InteractiveTrialDriver(second_config, tmp_path / "two", provider)
    config["initial_memory"]["visited"].append("outer mutation")
    exported = frozen.as_dict()
    exported["initial_memory"]["visited"].append("export mutation")
    with activate_native_budget_guard(guard):
        one.sorting_policy(observation(3))
        two.sorting_policy(observation(9))
    assert one.memory["visited"] == [3] and two.memory["visited"] == [9]
    assert frozen.as_dict()["initial_memory"] == {"visited": []}
    assert one.policy.policy_sha256 == two.policy.policy_sha256 == frozen.policy_sha256
    assert one.report()["outer_agent_update_permitted"] is False
    with pytest.raises(FileExistsError):
        InteractiveTrialDriver(second_config, tmp_path / "two", provider)


def test_hash_mismatch_rejected_without_changing_program_or_physics(settings, tmp_path):
    config, guard, observation = settings
    provider = ScriptedProvider([{"program": PROGRAM}, {"base_hash": sha256("wrong"),
        "edits": [{"old": "1.0", "new": "2.0"}]}])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with activate_native_budget_guard(guard):
        driver.sorting_policy(observation())
        driver.record_native_feedback({"error": "rejected motor command", "command_applied": False})
        with pytest.raises(TrialProgramError, match="base_hash"):
            driver.sorting_policy(observation(4))
    assert len(driver.programs) == 1 and guard.used["native_commands"] == 0
    assert any(event["kind"] == "patch_rejected" for event in driver.events)
    assert list((driver.output / "generation").glob("*/response.json"))


def test_oversized_patch_can_be_corrected_with_same_parent_and_live_state(settings, tmp_path):
    config, guard, observation = settings
    changed = PROGRAM.replace("[1.0, 0.0, 0.0]", "[2.0, 0.0, 0.0]")
    provider = ScriptedProvider([{"program": PROGRAM}, patch(PROGRAM, changed),
        patch("[1.0, 0.0, 0.0]", "[2.0, 0.0, 0.0]")])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with activate_native_budget_guard(guard):
        assert driver.sorting_policy(observation(0))["base_velocity"][0] == 1
        guard.before_command(1)
        guard.after_command(1)
        driver.record_native_feedback({"error": "contact requires a different command",
            "command_applied": True, "state_continuable": True})
        assert driver.sorting_policy(observation(7))["base_velocity"][0] == 2
    rejected, corrected = map(context, provider.requests[1:])
    assert corrected["parent"] == rejected["parent"]
    assert corrected["parent"]["source"] == PROGRAM
    assert corrected["observation"]["world_fact"]["x"] == 7
    assert corrected["current_memory"] == {"visited": [0]}
    assert corrected["reason"]["patch_rejection"] is True
    assert "max_replaced_fraction" in corrected["reason"]["error"]
    assert corrected["repair_contract"]["whole_program_replacement_permitted"] is False
    assert corrected["repair_contract"]["max_replaced_characters"] == int(len(PROGRAM) * .8)
    assert driver.memory == {"visited": [0, 7]}
    assert driver.repairs == 2 and len(driver.programs) == 2
    assert len(driver.attempts) == 2 and guard.used["native_commands"] == 1
    assert driver.programs[1]["program_parent_revision"] == driver.programs[0]["revision_id"]
    rejection = next((driver.output / "generation").glob("*/patch_rejection.json"))
    assert json.loads(rejection.read_text())["base_hash"] == source_sha256(PROGRAM)
    assert driver.report()["task_success"] is None


def test_invalid_patch_corrections_stop_at_frozen_repair_limit(settings, tmp_path):
    config, guard, observation = settings
    config["strategy"]["max_repairs"] = 2
    changed = PROGRAM.replace("[1.0, 0.0, 0.0]", "[2.0, 0.0, 0.0]")
    provider = ScriptedProvider([{"program": PROGRAM}, patch(PROGRAM, changed), patch(PROGRAM, changed)])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with activate_native_budget_guard(guard):
        driver.sorting_policy(observation())
        driver.record_native_feedback({"error": "need a repair", "command_applied": False})
        with pytest.raises(TrialProgramError, match="repair policy exhausted"):
            driver.sorting_policy(observation(4))
    assert len(provider.requests) == 3 and driver.repairs == 2
    assert len(driver.programs) == 1 and driver._source == PROGRAM
    assert guard.used["native_commands"] == 0 and len(driver.attempts) == 1
    assert len(list((driver.output / "generation").glob("*/patch_rejection.json"))) == 2


def test_unknown_provider_call_is_not_replayed(settings, tmp_path):
    config, guard, observation = settings
    provider = ScriptedProvider([ProviderError("unknown remote outcome")])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with activate_native_budget_guard(guard), pytest.raises(ProviderError, match="unknown remote"):
        driver.sorting_policy(observation())
    assert len(provider.requests) == 1 and driver.requests == 1
    assert guard.report()["unsettled_provider_reservation"]["uncertain"]
    failure = next((driver.output / "generation").glob("*/failure.json"))
    assert json.loads(failure.read_text())["automatic_replay"] is False
    with activate_native_budget_guard(guard), pytest.raises(TrialProgramError, match="automatic replay"):
        driver.sorting_policy(observation())
    assert len(provider.requests) == 1


def test_frozen_limits_stop_generated_loop_and_restore_trace(settings, tmp_path):
    config, guard, observation = settings
    config["strategy"].update(max_repairs=0, max_program_python_lines=12)
    source = "def policy(observation, memory, public_task):\n    while True:\n        memory['n'] = 1\n"
    driver = InteractiveTrialDriver(config, tmp_path / "trial", ScriptedProvider([{"program": source}]))
    old = sys.gettrace()
    with activate_native_budget_guard(guard), pytest.raises(TrialProgramError, match="repair policy"):
        driver.sorting_policy(observation())
    assert sys.gettrace() is old
    assert driver.memory == {"visited": []} and driver.commands_emitted == 0
    assert any("line limit" in event.get("error", "") for event in driver.events)


@pytest.mark.parametrize("source", [
    "import os\ndef policy(observation, memory, public_task):\n    return None\n",
    "def policy(observation, memory, public_task):\n    return observation.__class__\n",
    "def policy(observation, memory, public_task):\n    return np.load('private.npy')\n",
    "def policy(observation, memory, public_task):\n    math.sin = 1\n    return None\n",
])
def test_program_cannot_acquire_external_io_or_mutate_module_state(source):
    with pytest.raises(TrialProgramError):
        compile_trial_program(source, "synthetic_program.py")


def test_frozen_initial_program_and_numpy_planning_need_no_model_call(settings, tmp_path):
    config, guard, observation = settings
    source = "def policy(observation, memory, public_task):\n    vector = np.clip(np.array([1., 2., 3.]), 0., 2.)\n    return {'seconds': float(np.linalg.norm(vector))}\n"
    config["initial_program"] = {"revision_id": "seed_program", "source": source, "source_sha256": source_sha256(source)}
    driver = InteractiveTrialDriver(config, tmp_path / "trial", ScriptedProvider([]))
    with activate_native_budget_guard(guard):
        assert driver.sorting_policy(observation())["seconds"] == 3
    assert driver.requests == 0 and guard.used["provider_calls"] == 0
    config["initial_program"]["source"] += "# changed bytes\n"
    with pytest.raises(ValueError, match="source bytes"):
        FrozenTrialPolicy.from_config(config)


def test_exact_task_callback_arity_and_none_do_not_claim_success(settings, tmp_path):
    from fede.eal.cap_bridge import validate_policy
    config, guard, observation = settings
    source = "def policy(observation, memory, public_task):\n    return None\n"
    callback = make_trial_callback(config, tmp_path / "sort", ScriptedProvider([{"program": source}]))
    assert validate_policy(callback, "logistics_sorting").callback_arity == 1
    with activate_native_budget_guard(guard):
        assert callback(observation()) is None
    config["task"] = guard.task_context["task"] = "tote_exchange"
    callback = make_trial_callback(config, tmp_path / "tote", ScriptedProvider([{"program": source}]))
    assert validate_policy(callback, "tote_exchange").callback_arity == 2
    with activate_native_budget_guard(guard):
        assert callback(observation(), guard.task_context["public_task"]) is None
    assert callback.__self__.report()["task_success"] is None


def test_tote_callback_returns_one_native_command_and_uses_actual_public_task(settings, tmp_path):
    config, guard, observation = settings
    config["task"] = guard.task_context["task"] = "tote_exchange"
    job = {"task_id": "tote_exchange", "goal": {"old_bin_id": "actual_operator_tote"}}
    guard.task_context.update(public_task=job, public_task_sha256=sha256(job))
    source = """def policy(observation, memory, public_task):
    memory['old_bin'] = public_task['goal']['old_bin_id']
    return {'hold_ticks': 3, 'joint_positions': {'arm_joint': 0.2}}
"""
    provider = ScriptedProvider([{"program": source}])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with activate_native_budget_guard(guard):
        command = driver.tote_policy(observation(), job)
    assert command == {"hold_ticks": 3, "joint_positions": {"arm_joint": .2}}
    assert driver.memory["old_bin"] == "actual_operator_tote"
    assert context(provider.requests[0])["public_task"] == job
    assert guard.used["native_commands"] == 0


def test_actual_callback_context_required_before_any_model_dispatch(settings, tmp_path):
    config, guard, observation = settings
    provider = ScriptedProvider([])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with pytest.raises(ProviderError, match="active native budget"):
        driver.sorting_policy(observation())
    assert not provider.requests


def test_native_unknown_failure_stops_without_recovery_or_new_observation(settings, tmp_path):
    config, guard, observation = settings
    provider = ScriptedProvider([{"program": PROGRAM}])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    seen = []
    def observe():
        seen.append(1)
        return observation()
    def step(command):
        raise RuntimeError("physics world lost")
    with activate_native_budget_guard(guard), pytest.raises(RuntimeError, match="world lost"):
        run_interactive_trial(driver, observe=observe, native_step=step,
            is_terminal=lambda actor: False, max_callbacks=4)
    assert len(provider.requests) == 1 and len(seen) == 1
    assert len(driver.attempts) == 1
    assert driver.events[-1]["feedback"]["state_continuable"] is False


def test_hot_policy_change_fails_before_provider_dispatch(settings, tmp_path):
    config, guard, observation = settings
    provider = ScriptedProvider([])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    driver.config["skill_manifest"]["global_skill"] = sha256("unfrozen update")
    with activate_native_budget_guard(guard), pytest.raises(TrialProgramError, match="changed after freezing"):
        driver.sorting_policy(observation())
    assert not provider.requests


def test_disabled_live_continue_stops_before_repair_dispatch(settings, tmp_path):
    config, guard, observation = settings
    config["strategy"]["allow_live_continue"] = False
    source = PROGRAM.replace("    return", "    if observation['world_fact']['x'] > 0:\n        return 1 / 0\n    return")
    provider = ScriptedProvider([{"program": source}])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with activate_native_budget_guard(guard):
        driver.sorting_policy(observation())
        guard.before_command(1)
        guard.after_command(1)
        with pytest.raises(TrialProgramError, match="forbids live continuation"):
            driver.sorting_policy(observation(1))
    assert len(provider.requests) == 1 and len(driver.programs) == 1


def test_common_python_matches_advertised_runtime():
    fn = compile_trial_program("""def policy(observation, memory, public_task):
    try:
        text = "a\\nb".replace("b", "bb").strip()
        memory['ok'] = isinstance(text, str) and text.find('bb') >= 0
        memory['lines'] = text.splitlines()
    except ValueError:
        memory['ok'] = False
    return None
""", "language_contract.py")
    memory = {}
    assert fn({}, memory, {}) is None
    assert memory['ok'] and memory['lines'] == ['a', 'bb']


def test_native_program_repairs_only_suffix_with_fresh_state_and_preserved_progress(settings, tmp_path):
    config, guard, observation = settings
    config['execution_mode'] = 'native_api_program'
    source = """def policy(api, memory, public_task):
    if not memory.get('first_done'):
        api.command({'seconds': 0.1})
        memory['first_done'] = True
    replan('inspect remaining suffix')
"""
    provider = ScriptedProvider([{'program': source},
        patch("replan('inspect remaining suffix')", "api.command({'seconds': 0.2})")])
    class NativeAPI:
        def __init__(self):
            self.commands = []
            self.checks = 0
        def observe(self):
            return observation(len(self.commands))
        def command(self, command):
            guard.before_command(1)
            self.commands.append(command)
            guard.after_command(1)
        def assert_live_continuable(self):
            self.checks += 1
    api = NativeAPI()
    driver = InteractiveTrialDriver(config, tmp_path / 'native_program', provider, native_api=api)
    with activate_native_budget_guard(guard):
        assert driver.run_native_program() is None
    assert [c['seconds'] for c in api.commands] == [.1, .2]
    assert driver.memory['first_done'] is True
    assert api.checks == 1
    assert context(provider.requests[1])['observation']['world_fact']['x'] == 1
    assert driver.report()['reset_count'] == 0 and driver.report()['recovery_attempted']
    assert guard.used['high_level_decisions'] == 2
    assert len(driver.report()['program_revisions']) == 2


def test_motor_callbacks_do_not_consume_model_planning_decisions(settings, tmp_path):
    config, guard, observation = settings
    config['initial_program'] = {'source': PROGRAM, 'source_sha256': source_sha256(PROGRAM),
                                 'revision_id': 'frozen_motor_controller'}
    driver = InteractiveTrialDriver(config, tmp_path / 'motor_steps')
    with activate_native_budget_guard(guard):
        for tick in range(100):
            driver.sorting_policy(observation(tick))
    assert guard.used['high_level_decisions'] == 0
    assert driver.report()['program_decisions'] == 100


def test_generation_can_request_frozen_middle_sections_without_motor_or_patch(settings,tmp_path):
    config,guard,observation=settings
    text='# Guidance\n'+('intro\n'*300)+'## Critical middle\nVerify actual contact before lifting.\n'+('tail\n'*300)
    sha=source_sha256(text)
    config['official_skill_seed']={'skills':[{'skill_id':'frozen.long','version':4,'skill_hash':sha,'frozen_content':text}]}
    query={'skill_id':'frozen.long','version':4,'skill_hash':sha,'section':'Critical middle'}
    provider=ScriptedProvider([{'read_skills':[query]}, {'program':PROGRAM}])
    driver=InteractiveTrialDriver(config,tmp_path/'read_skill',provider)
    with activate_native_budget_guard(guard): result=driver.sorting_policy(observation())
    assert result['seconds']==.1 and len(provider.requests)==2
    content=context(provider.requests[1])['requested_skill_sections'][0]
    assert content['content'].startswith('## Critical middle\nVerify actual contact before lifting.')
    assert content['skill_hash']==sha and content['version']==4
    assert driver.repairs==0 and len(driver.programs)==1 and driver.commands_emitted==1
    assert driver.report()['skill_reads'][0]['skill_id']=='frozen.long'
