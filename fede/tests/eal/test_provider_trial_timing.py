"""Timing contract tests use CPU providers only, never external model requests."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from fede.eal import timing
from fede.eal.aspire_trial import AspireTrialAdapter, build_boundary_pin
from fede.eal.interactive_trial import InteractiveTrialDriver
from fede.eal.native_budget import activate_native_budget_guard
from fede.providers.base import GenerationRequest, GenerationResponse, Provider, ProviderError
from fede.providers.codex_cli import CodexCLIProvider
from fede.providers.openai_compatible import OpenAICompatibleProvider
from test_interactive_trial import settings, ScriptedProvider, patch  # real trial fixture, no services


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    monkeypatch.delenv("FEDE_TIMING_DIR", raising=False)
    monkeypatch.setattr(timing, "_DEFAULT", None)
    value = timing.configure_timing(tmp_path / "timing", context={"cpu_fixture_only": True})
    yield value
    value.close()


def events(recorder):
    recorder.flush()
    return [json.loads(line) for line in recorder.path.read_text().splitlines()]


def ends(recorder, stage):
    return [row for row in events(recorder) if row["event_type"] == "span_end" and row["stage"] == stage]


def test_http_total_keeps_usage_models_and_unknown_server_phases_without_payload(recorder):
    secret = "never-log-this-private-observation-or-key"
    def transport(*args):
        time.sleep(.002)
        return {"model": "deepseek-v4-1-flash-261017", "choices": [{"message": {"content": "okay"}}],
                "usage": {"prompt_tokens": 13, "completion_tokens": 7}}
    provider = OpenAICompatibleProvider(endpoint="https://private.invalid/v1", api_key=secret, transport=transport)
    result = provider.generate(GenerationRequest(model="deepseek-v4.1-flash",
        messages=({"role": "user", "content": secret},)))
    total = ends(recorder, "provider.request_total")[0]
    child = ends(recorder, "provider.custom_transport")[0]
    assert child["parent_span_id"] == total["span_id"]
    assert total["inclusive_wall_seconds"] >= child["inclusive_wall_seconds"] > 0
    assert total["metrics"]["requested_model_id"] == "deepseek-v4.1-flash"
    assert total["metrics"]["returned_model_id"] == "deepseek-v4-1-flash-261017"
    assert total["metrics"]["input_tokens"] == 13 and total["metrics"]["output_tokens"] == 7
    assert total["metrics"]["usage_is_exact"] is True
    for phase in ("dns_seconds", "tcp_connect_seconds", "tls_seconds", "server_queue_seconds",
                  "inference_seconds", "time_to_first_token_seconds"):
        assert total["metrics"][phase] is None
        assert result.as_dict()["provider_timing"][phase] is None
    assert secret not in recorder.path.read_text() and "private.invalid" not in recorder.path.read_text()


def test_opaque_codex_process_wait_is_observed_but_ttft_and_returned_identity_are_unknown(recorder):
    provider = CodexCLIProvider(command=[sys.executable, "-c", "print('{\"text\":\"okay\"}')"])
    response = provider.generate(GenerationRequest(model="gpt-6.1-sol"))
    wait = ends(recorder, "provider.cli_process_wait")[0]
    total = ends(recorder, "provider.request_total")[0]
    assert response.text == "okay" and response.model_id == "gpt-6.1-sol"
    assert total["inclusive_wall_seconds"] >= wait["inclusive_wall_seconds"] > 0
    assert wait["metrics"]["first_cli_event_seconds"] is None
    assert wait["metrics"]["time_to_first_token_seconds"] is None
    assert total["metrics"]["returned_model_id"] is None
    assert total["metrics"]["input_tokens"] is None and total["metrics"]["usage_is_exact"] is False
    assert total["metrics"]["estimated_output_tokens"] is not None
    assert response.as_dict()["provider_timing"]["returned_model_identity_source"] == "unavailable_from_cli"


def test_codex_capacity_wait_is_separate_from_accepted_turn_and_not_network(recorder, tmp_path, monkeypatch):
    calls = []
    def fake_run(self, command, *, request, **kwargs):
        calls.append(request)
        if len(calls) == 1:
            rows = [{"type": "turn.started"}, {"type": "turn.failed",
                    "error": {"message": "Selected model is at capacity"}}]
            return SimpleNamespace(returncode=1, stdout="\n".join(map(json.dumps, rows)), stderr="")
        Path(command[command.index("--output-last-message") + 1]).write_text("okay")
        rows = [{"type": "turn.started", "model": "reported-fixture-model"},
                {"type": "item.completed", "item": {"type": "agent_message", "text": "okay"}},
                {"type": "turn.completed", "usage": {"input_tokens": 21, "output_tokens": 8}}]
        return SimpleNamespace(returncode=0, stdout="\n".join(map(json.dumps, rows)), stderr="")
    monkeypatch.setattr(CodexCLIProvider, "_run", fake_run)
    response = CodexCLIProvider().generate(GenerationRequest(model="gpt-6.1-sol", metadata={
        "no_external_io": True, "request_artifact_dir": str(tmp_path / "request"),
        "codex_capacity_retry": {"mode": "until_admitted", "initial_backoff_seconds": .002,
                                 "max_backoff_seconds": .002}}))
    backoff = ends(recorder, "provider.capacity_backoff")[0]
    assert backoff["category"] == "provider_wait" and backoff["inclusive_wall_seconds"] >= .001
    assert len(calls) == 2 and response.usage["input_tokens"] == 21
    total = ends(recorder, "provider.request_total")[0]
    assert total["metrics"]["capacity_backoff_seconds"] >= .001
    assert total["metrics"]["provider_attempt_count"] == 2
    assert total["metrics"]["returned_model_id"] == "reported-fixture-model"
    assert total["metrics"]["server_queue_seconds"] is None
    assert total["metrics"]["dns_seconds"] is None


def test_unknown_provider_failure_records_error_class_once_without_sensitive_text(recorder):
    class Unknown(Provider):
        calls = 0
        def generate(self, request):
            self.calls += 1
            raise ProviderError("sensitive downstream error details")
    provider = Unknown()
    with pytest.raises(ProviderError):
        provider.generate(GenerationRequest(model="fixture"))
    total = ends(recorder, "provider.request_total")
    assert len(total) == provider.calls == 1
    assert total[0]["status"] == "error" and total[0]["error_type"] == "ProviderError"
    assert "sensitive downstream" not in recorder.path.read_text()


def test_reliable_logical_total_includes_only_explicit_safe_rejection_backoff(recorder, tmp_path):
    from fede.providers.base import BusyError
    from fede.providers.reliable import ReliableProvider, RetryPolicy
    class RejectedThenAccepted(Provider):
        calls = 0
        def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                rejection = BusyError("known non-admission")
                rejection.request_not_submitted = True
                raise rejection
            return GenerationResponse("okay", request.model, {"input_tokens": 4, "output_tokens": 3})
    inner = RejectedThenAccepted()
    provider = ReliableProvider(inner, tmp_path / "requests",
        policy=RetryPolicy(max_attempts=2, initial_backoff_s=.002, maximum_backoff_s=.002))
    provider.generate(GenerationRequest(model="fixture"))
    total = ends(recorder, "provider.logical_request_total")[0]
    backoff = ends(recorder, "provider.safe_rejection_backoff")[0]
    assert total["metrics"]["attempt_count"] == inner.calls == 2
    assert len(ends(recorder, "provider.request_total")) == 2
    assert backoff["parent_span_id"] == total["span_id"] and backoff["category"] == "provider_wait"
    assert total["inclusive_wall_seconds"] > backoff["inclusive_wall_seconds"] > 0


def test_cap_prompt_parse_patch_compile_and_policy_timings_preserve_repair_budget(recorder, settings, tmp_path):
    config, guard, observation = settings
    source = "def policy(observation, memory, public_task):\n    return 1 / 0\n"
    provider = ScriptedProvider([{"program": source}, patch("1 / 0", "{'seconds': 0.1}")])
    driver = InteractiveTrialDriver(config, tmp_path / "trial", provider)
    with activate_native_budget_guard(guard):
        assert driver.sorting_policy(observation()) == {"seconds": .1}
    stages = {row.get("stage") for row in events(recorder)}
    assert {"trial.initial_generation", "trial.repair_generation", "trial.prompt_assembly",
            "trial.response_parse", "trial.program_compile_validation", "trial.patch_validation"} <= stages
    aggregates = [a for row in events(recorder) for a in row.get("aggregates", [])
                  if a["stage"] == "trial.policy_execution"]
    assert sum(a["count"] for a in aggregates) == 2
    assert sum(a["exception_count"] for a in aggregates) == 1
    assert guard.used["provider_calls"] == 2 and driver.repairs == 1 and guard.used["native_commands"] == 0


def test_aspire_prompt_executor_and_policy_timings_keep_robot_only_inputs(recorder, tmp_path):
    class Replies(Provider):
        def __init__(self):
            self.calls = 0
        def generate(self, request):
            self.calls += 1
            source = ("return missing_symbol" if self.calls == 1 else "return {'seconds': 0.1}")
            text = ("" if self.calls == 1 else "REGENERATE\n") + "```python\ndef policy(observation, memory, public_task):\n    " + source + "\n```"
            return GenerationResponse(text, model_id=request.model,
                usage={"input_tokens": 21, "output_tokens": 8}, raw={"usage_is_exact": True})
    provider = Replies()
    driver = AspireTrialAdapter({"task": "logistics_sorting", "robot": "g1_dex3", "model": "fixture",
        "max_output_tokens": 1024, "boundary_pin": build_boundary_pin(), "official_skill_seed": {"skills": []}},
        provider, tmp_path / "trial")
    assert driver({"joint_positions": [.1], "job_instruction": {"task_id": "logistics_sorting"}}) == {"seconds": .1}
    assert ends(recorder, "trial.prompt_assembly") and ends(recorder, "trial.program_compile_validation")
    aggregates = [a for row in events(recorder) for a in row.get("aggregates", [])]
    assert sum(a["count"] for a in aggregates if a["stage"] == "trial.executor") == 2
    assert sum(a["count"] for a in aggregates if a["stage"] == "trial.policy_execution") == 2
    assert driver.report()["agent_profile"] == "aspire_reference"
    assert driver.report()["native_success"] is None


def test_planning_and_trace_timers_aggregate_without_logging_capability_arguments(recorder, tmp_path, monkeypatch):
    from fede.eal.offline_cap import SortingDataEngineAPI
    from fede.eal.execution_engine import RobotExecutionEngine
    secret = "private_scene_geometry_must_stay_out_of_timing"
    api = SortingDataEngineAPI.__new__(SortingDataEngineAPI)
    api._knowledge, api.access = {"fixture": {"secret": secret}}, []
    monkeypatch.setattr(SortingDataEngineAPI, "_record", lambda *args, **kwargs: None)
    api._cell = SimpleNamespace(objects={})
    value = api.knowledge("fixture")
    value["secret"] = "changed caller copy"
    assert api.knowledge("fixture")["secret"] == secret
    with pytest.raises(ValueError):
        api.plan_navigation([1.0])
    with pytest.raises(ValueError):
        api.plan_pick_stances(secret)
    with pytest.raises(ValueError):
        api.solve_ik({}, max_nfev=0)
    engine = RobotExecutionEngine(lambda primitive, inputs: {"fixture": secret},
        observe=lambda: {"fixture": secret}, output_dir=tmp_path / "primitive_trace")
    assert engine.call("fixture", {"private_input": secret}) == {"fixture": secret}
    aggregates = [a for row in events(recorder) for a in row.get("aggregates", [])]
    counts = {a["stage"]: a["count"] for a in aggregates}
    assert counts["capability.knowledge_read"] == 2
    assert counts["planning.navigation_preflight"] == counts["planning.pick_stance_preflight"] == 1
    assert counts["planning.inverse_kinematics"] == 1
    assert counts["trace.primitive_execute"] == counts["trace.primitive_publish"] == 1
    assert counts["trace.primitive_observe"] == 2
    serialization = next(a for a in aggregates if a["stage"] == "trace.primitive_json_serialize")
    assert serialization["metric_totals"]["serialized_bytes"] > 0
    assert secret not in recorder.path.read_text()
