"""CPU doubles exercise the real pinned upstream executor, never native physics."""
import base64
import hashlib
import io
import json

import numpy as np
import pytest
from PIL import Image

from fede.eal.aspire_trial import (
    EXECUTOR_COMMIT, PAPER_COMMIT, ROOT, AspireTrialAdapter, build_boundary_pin,
    native_action_contract, verify_boundary_pin,
)
from fede.eal.native_budget import NativeBudgetGuard, activate_native_budget_guard
from fede.eal.native_task_context import CONTEXT_SCHEMA, validate_task_bound_request
from fede.eal.schema import sha256
from fede.providers.base import GenerationResponse, Provider, ProviderError


def program(body, *, regenerate=False):
    return ("REGENERATE\n" if regenerate else "") + (
        "```python\ndef policy(observation, memory, public_task):\n"
        + "\n".join("    " + line for line in body.splitlines()) + "\n```\n")


class ScriptedProvider(Provider):
    native_output_limit_enforced = True
    native_provider_kind = "external_native"
    native_output_limit_parameter = "max_output_tokens"

    def __init__(self, replies):
        self.replies, self.requests = iter(replies), []

    def generate(self, request):
        self.requests.append(request)
        text = next(self.replies)
        return GenerationResponse(text=text, model_id=request.model,
            usage={"input_tokens": 100, "output_tokens": 40},
            raw={"usage_is_exact": True, "usage_source": "cpu_test_double"})


def adapter(tmp_path, replies, *, task="logistics_sorting", robot="g1_dex3", **options):
    provider = ScriptedProvider(replies)
    value = AspireTrialAdapter({"task": task, "robot": robot, "model": "mock-gpt61sol",
        "max_output_tokens": 1024, "boundary_pin": build_boundary_pin(), **options},
        provider, tmp_path / "trial")
    return value, provider


def sorting_obs(position=0., sample="sample_0"):
    return {"sample_id": sample, "joint_positions": [position],
            "job_instruction": {"task_id": "logistics_sorting", "operation": "clear_supply_trough"}}


def test_pins_truthfully_separate_paper_helpers_from_cap_executor():
    pin = verify_boundary_pin(build_boundary_pin())
    assert pin["revision"] == PAPER_COMMIT
    assert pin["executor"]["revision"] == EXECUTOR_COMMIT
    assert pin["same_upstream_paper_benchmark"] is False
    assert any(name.endswith("ASPIRE/src/cap_harness/runtime.py") for name in pin["source_files"])
    assert any(name.endswith("ASPIRE-paper/aspire/sim/cap/utils/launch_utils.py")
               for name in pin["source_files"])
    assert pin["information_contract"]["world_fact_read"] is False
    assert len(pin["action_contracts"]) == 4


def test_source_or_contract_drift_is_rejected(tmp_path):
    pin = build_boundary_pin()
    pin["source_files"][next(iter(pin["source_files"]))] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="sources changed"):
        verify_boundary_pin(pin)
    pin = build_boundary_pin()
    pin["action_contracts"][0]["reset_teleport_restore_allowed"] = True
    pin["action_contract_sha256"] = sha256(pin["action_contracts"])
    with pytest.raises(ValueError, match="pin is inconsistent"):
        verify_boundary_pin(pin)


@pytest.mark.parametrize("task", ["logistics_sorting", "tote_exchange"])
@pytest.mark.parametrize("robot", ["g1_dex3", "pal_tiago_dual"])
def test_two_tasks_two_embodiments_return_their_native_command(task, robot, tmp_path):
    command = {"seconds": .01} if task == "logistics_sorting" else {"hold_ticks": 4}
    driver, provider = adapter(tmp_path, [program("return " + repr(command))], task=task, robot=robot)
    observation = sorting_obs() if task == "logistics_sorting" else {"joint_positions": [0.]}
    public_task = None if task == "logistics_sorting" else {"task_id": task, "goal": {"new_bin_id": "new"}}
    assert driver(observation, public_task) == command
    assert len(provider.requests) == 1
    assert driver.report()["native_success"] is None
    assert set(command) <= set(native_action_contract(task, robot)["allowed_fields"])


def test_persistent_program_reobserves_without_regeneration_or_reset(tmp_path):
    driver, provider = adapter(tmp_path, [program(
        'memory["calls"] = memory.get("calls", 0) + 1\n'
        'return {"seconds": 0.01, "joint_positions": {"arm": observation["joint_positions"][0] + memory["calls"]}}')])
    first = driver(sorting_obs(1., "one"))
    second = driver(sorting_obs(7., "two"))
    assert first["joint_positions"]["arm"] == 2.
    assert second["joint_positions"]["arm"] == 9.
    assert len(provider.requests) == 1
    assert driver.report()["memory"] == {"calls": 2}
    assert driver.report()["returned_native_commands"] == 2


def test_model_debug_gets_full_exact_parent_current_sensors_and_error(tmp_path):
    initial = program('return {"seconds": 0.01}')
    repair = program('return {"seconds": 0.02}', regenerate=True)
    driver, provider = adapter(tmp_path, [initial, repair])
    assert driver(sorting_obs(0., "initial")) == {"seconds": .01}
    driver.record_native_feedback({"kind": "invalid_policy_action", "error": "joint arm target rejected",
                                   "applied": False}, repair=True)
    assert driver(sorting_obs(3., "after_rejection")) == {"seconds": .02}
    prompt = provider.requests[-1].prompt
    parent_path = tmp_path / "trial/generation/000000/program.py"
    assert "sha256:" + hashlib.sha256(parent_path.read_bytes()).hexdigest() in prompt
    text = provider.requests[-1].messages[-1]["content"][0]["text"]
    assert json.dumps(parent_path.read_text())[1:-1] in text
    assert "joint arm target rejected" in prompt
    assert "after_rejection" in prompt
    assert "REGENERATE" in prompt and "FINISH" in prompt
    revisions = driver.report()["program_revisions"]
    assert revisions[1]["parent_source_sha256"] == revisions[0]["source_sha256"]
    assert driver.report()["returned_native_commands"] == 2


def test_program_error_repairs_in_current_callback_with_actual_executor_trace(tmp_path):
    driver, provider = adapter(tmp_path, [program("return missing_sensor"),
        program('return {"seconds": 0.01}', regenerate=True)])
    assert driver(sorting_obs()) == {"seconds": .01}
    assert len(provider.requests) == 2
    assert "NameError" in provider.requests[1].prompt
    events = [json.loads(line) for line in (tmp_path / "trial/events.jsonl").read_text().splitlines()]
    executions = [row for row in events if row["kind"] == "program_execution"]
    assert executions[0]["program_ok"] is False
    assert executions[0]["tool_calls"][0]["tool"] == "run_policy"
    assert executions[1]["program_ok"] is True


def test_unapplied_native_command_restores_policy_progress_before_repair(tmp_path):
    body = 'memory["stage"] = memory.get("stage", 0) + 1\nreturn {"seconds": 0.01}'
    driver, provider = adapter(tmp_path, [program(body), program(body, regenerate=True)])
    driver(sorting_obs(sample="before_rejection"))
    assert driver.memory == {"stage": 1}
    driver.record_native_feedback({"error": "duration rejected before native application",
        "command_applied": False, "physics_advanced": False})
    assert driver.memory == {}
    assert driver(sorting_obs(3., "after_rejection")) == {"seconds": .01}
    assert driver.memory == {"stage": 1}
    prompt = provider.requests[-1].prompt
    assert "after_rejection" in prompt and '"memory": {}' in prompt
    events = [json.loads(line) for line in (tmp_path / "trial/events.jsonl").read_text().splitlines()]
    assert len([row for row in events if row["kind"] == "unapplied_command_memory_rolled_back"]) == 1
    assert driver.report()["native_success"] is None


@pytest.mark.parametrize("feedback", [
    {"command_applied": True, "physics_advanced": True},
    {"command_applied": False, "physics_advanced": True},
    {"command_applied": False},
    {"error": "unknown native outcome"},
])
def test_partial_or_uncertain_native_execution_never_rolls_back_policy_progress(tmp_path, feedback):
    driver, _ = adapter(tmp_path, [program('memory["stage"] = 1\nreturn {"seconds": 0.01}')])
    driver(sorting_obs())
    driver.record_native_feedback(feedback)
    assert driver.memory == {"stage": 1}
    events = [json.loads(line) for line in (tmp_path / "trial/events.jsonl").read_text().splitlines()]
    assert not any(row["kind"] == "unapplied_command_memory_rolled_back" for row in events)


def test_generated_replan_requests_observation_feedback_then_continues(tmp_path):
    driver, provider = adapter(tmp_path, [program('replan("observed empty fingers")'),
        program('return {"seconds": 0.01}', regenerate=True)])
    assert driver(sorting_obs()) == {"seconds": .01}
    assert "observed empty fingers" in provider.requests[1].prompt
    assert driver.report()["returned_native_commands"] == 1


@pytest.mark.parametrize("separator", ["", "\n", "\n\n"])
def test_pinned_review_format_accepts_regenerate_adjacent_or_newline_fence(tmp_path, separator):
    # Independent toy fixture: the paper prompt explicitly says the decision
    # word is followed immediately by a fenced Python block. No trial output
    # or learned physical strategy is used to construct this regression.
    reply = "REGENERATE" + separator + program('return {"seconds": 0.01}')
    driver, provider = adapter(tmp_path, [program("return missing_fixture_name"), reply])
    assert driver(sorting_obs()) == {"seconds": .01}
    assert len(provider.requests) == 2
    assert len(driver.report()["program_revisions"]) == 2
    assert driver.helpers["_parse_multi_turn_decision"](reply)[0] == "regenerate"


@pytest.mark.parametrize("reply", [
    '```python\ndef policy(observation,memory,public_task):\n    return {"seconds":0.02}\n```',
    'REGENERATE FINISH\n```python\ndef policy(observation,memory,public_task):\n    return {"seconds":0.02}\n```',
])
def test_missing_or_ambiguous_review_decision_preserves_exact_parent(tmp_path, reply):
    original = program("return missing_fixture_name")
    driver, provider = adapter(tmp_path, [original, reply,
        "REGENERATE" + program('return {"seconds": 0.01}')])
    assert driver(sorting_obs()) == {"seconds": .01}
    revisions = driver.report()["program_revisions"]
    assert len(revisions) == 2
    assert revisions[1]["parent_source_sha256"] == revisions[0]["source_sha256"]
    assert "missing_fixture_name" in provider.requests[2].prompt
    assert "ASPIRE review requires explicit REGENERATE or FINISH" in provider.requests[2].prompt
    assert not (tmp_path / "trial/generation/000001/program.py").exists()


def test_decision_word_inside_python_fence_is_not_an_ambiguous_review(tmp_path):
    reply = "REGENERATE" + program('# FINISH is a code comment, not a decision\nreturn {"seconds": 0.01}')
    driver, _ = adapter(tmp_path, [program("return missing_fixture_name"), reply])
    assert driver(sorting_obs()) == {"seconds": .01}


def test_explicit_finish_uses_actual_pinned_parser_and_never_asserts_success(tmp_path):
    driver, provider = adapter(tmp_path, [program("return missing_fixture_name"), "FINISH"])
    assert driver(sorting_obs()) is None
    assert driver.helpers["_parse_multi_turn_decision"]("FINISH")[0] == "finish"
    assert driver.report()["model_finished"] is True
    assert driver.report()["native_success"] is None
    assert len(driver.report()["program_revisions"]) == 1


def test_finish_stops_without_manufacturing_native_success(tmp_path):
    driver, provider = adapter(tmp_path, [program('return {"seconds": 0.01}'), "FINISH\n"],
                               review_every_commands=1)
    driver(sorting_obs())
    assert driver(sorting_obs(sample="finish_observation")) is None
    assert driver(sorting_obs()) is None
    assert len(provider.requests) == 2
    assert driver.report()["model_finished"] is True
    assert driver.report()["native_success"] is None


@pytest.mark.parametrize("leak", [
    {"world_fact": {"object_pose": [1., 2., 3.]}},
    {"robot_observable": {"joint_positions": [], "proprioception": {"basis": "world_fact"}}},
    {"joint_positions": [], "undeclared_simulator_poses": []},
])
def test_privileged_or_undeclared_channel_is_rejected_before_model(leak, tmp_path):
    driver, provider = adapter(tmp_path, [])
    with pytest.raises(ValueError, match="privileged field leaked|allowlist"):
        driver(leak, {"task_id": "logistics_sorting"})
    assert not provider.requests


def test_real_current_rgb_bytes_are_attached_to_provider_request(tmp_path):
    pixels = np.full((3, 4, 3), [20, 100, 210], dtype=np.uint8)
    driver, provider = adapter(tmp_path, [program('return {"seconds": 0.01}')])
    driver({**sorting_obs(), "rgb": pixels})
    parts = provider.requests[0].messages[-1]["content"]
    url = next(part["image_url"]["url"] for part in parts if part["type"] == "image_url")
    observed = np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))))
    np.testing.assert_array_equal(observed, pixels)


def test_allowed_field_name_cannot_smuggle_a_live_python_handle(tmp_path):
    driver, provider = adapter(tmp_path, [])
    with pytest.raises(TypeError, match="Python handles"):
        driver({**sorting_obs(), "robot_state": object()})
    assert not provider.requests


def test_effort_propagates_and_null_thinking_control_is_omitted(tmp_path):
    driver, provider = adapter(tmp_path, [program('return {"seconds": 0.01}')],
        reasoning_effort="medium", thinking_type=None)
    driver(sorting_obs())
    assert provider.requests[0].metadata["reasoning_effort"] == "medium"
    assert "thinking_type" not in provider.requests[0].metadata


def test_explicit_provider_metadata_wins_and_null_control_is_omitted(tmp_path):
    driver, provider = adapter(tmp_path, [program('return {"seconds": 0.01}')],
        reasoning_effort="medium", thinking_type="enabled",
        request_metadata={"reasoning_effort": "high", "thinking_type": None})
    driver(sorting_obs())
    assert provider.requests[0].metadata["reasoning_effort"] == "high"
    assert "thinking_type" not in provider.requests[0].metadata


def test_non_allowlisted_response_model_is_durable_failure_without_retry(tmp_path):
    class WrongModel(ScriptedProvider):
        def generate(self, request):
            self.requests.append(request)
            return GenerationResponse(program('return {"seconds": 0.01}'), "different-model")
    provider = WrongModel([])
    config = {"task": "logistics_sorting", "robot": "g1_dex3", "model": "mock-gpt61sol",
              "max_output_tokens": 1024, "boundary_pin": build_boundary_pin()}
    driver = AspireTrialAdapter(config, provider, tmp_path / "trial")
    with pytest.raises(ProviderError, match="response model differs"):
        driver(sorting_obs())
    assert len(provider.requests) == 1
    failure = tmp_path / "trial/generation/000000/failure.json"
    assert json.loads(failure.read_text())["automatic_replay"] is False
    assert (failure.parent / "response.json").is_file()


def test_malformed_provider_transport_response_never_replays_as_program_debug(tmp_path):
    class MalformedProvider(ScriptedProvider):
        def generate(self, request):
            self.requests.append(request)
            raise ValueError("malformed response body after submission")
    provider = MalformedProvider([])
    config = {"task": "logistics_sorting", "robot": "g1_dex3", "model": "mock-gpt61sol",
              "max_output_tokens": 1024, "boundary_pin": build_boundary_pin()}
    driver = AspireTrialAdapter(config, provider, tmp_path / "trial")
    with pytest.raises(ProviderError, match="malformed response body"):
        driver(sorting_obs())
    assert len(provider.requests) == 1
    assert (tmp_path / "trial/generation/000000/failure.json").is_file()


def test_program_executor_blocks_filesystem_import_and_debugs_source(tmp_path):
    rejected = "```python\nimport os\ndef policy(observation,memory,public_task):\n    return {\"seconds\":0.01}\n```"
    driver, provider = adapter(tmp_path, [rejected, program('return {"seconds": 0.01}', regenerate=True)])
    assert driver(sorting_obs()) == {"seconds": .01}
    assert "program rejected" in provider.requests[1].prompt
    assert "import os" in provider.requests[1].prompt


def test_json_actions_cannot_replace_generated_python(tmp_path):
    driver, provider = adapter(tmp_path, ['{"seconds":0.01}'] * 2, max_debug_rounds_per_callback=2)
    with pytest.raises(ValueError, match="bounded debug rounds"):
        driver(sorting_obs())
    assert driver.report()["returned_native_commands"] == 0
    assert len(provider.requests) == 2


def test_fresh_trials_do_not_share_mutable_initial_memory(tmp_path):
    memory = {"calls": 0}
    source = program('memory["calls"] += 1\nreturn {"seconds": 0.01}')
    one, _ = adapter(tmp_path / "one", [source], initial_memory=memory)
    two, _ = adapter(tmp_path / "two", [source], initial_memory=memory)
    one(sorting_obs())
    assert one.report()["memory"]["calls"] == 1
    assert two.report()["memory"]["calls"] == 0
    assert memory == {"calls": 0}


def test_provider_uses_native_task_binding_and_exact_budget_accounting(tmp_path, monkeypatch):
    from fede.eal.comparison import budget_for
    config = json.loads((ROOT / "configs/eal/aspire_cap_comparison_v1.json").read_text())
    budget = budget_for(config, "logistics_sorting", 1, 1000)
    guard = NativeBudgetGuard(budget)
    task = sorting_obs()["job_instruction"]
    context = {"schema": CONTEXT_SCHEMA, "public_task": task, "public_task_sha256": sha256(task)}
    guard.task_context, guard.task_observation_summary = context, {"source": "cpu_mock"}
    monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(tmp_path / "provider_usage"))
    driver, provider = adapter(tmp_path, [program('return {"seconds": 0.01}')])
    with activate_native_budget_guard(guard):
        assert driver(sorting_obs()) == {"seconds": .01}
    assert validate_task_bound_request(provider.requests[0], context)
    assert guard.used["provider_calls"] == 1
    assert guard.used["input_tokens"] == 100
    assert guard.used["output_tokens"] == 40
    assert (tmp_path / "provider_usage/000001_request.json").is_file()
    assert guard.used["native_commands"] == 0  # only real backend may charge physics
