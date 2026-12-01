"""Fault-injected API accounting tests; no network or robot benchmark execution."""
from __future__ import annotations

import json

import pytest

from fede.providers.base import GenerationResponse
from fede.providers.openai_compatible import OpenAICompatibleProvider
from fede.rsi.task_debug import TaskDebugProtocol, TaskDebugSession
from tools.fede.run_aspire_task_debug import Pilot, input_token_bound, write_json


class ProcessInterrupted(BaseException):
    """Emulate abrupt process death outside ordinary provider exception handling."""


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    import tools.fede.run_aspire_task_debug as runner

    run = Pilot.__new__(Pilot)
    run.root = tmp_path
    run.protocol = TaskDebugProtocol("two_arm_handover")
    run.session = TaskDebugSession(tmp_path / "learning", run.protocol)
    run.config = {"generation": {"max_output_tokens": 73, "provider_timeout_s": 17,
                               "thinking_type": "disabled", "reasoning_effort": "none",
                               "response_format": "json_object", "model": "fixture",
                               "temperature": 0.2}}
    run.provider = None
    monkeypatch.setattr(runner, "ensure_key", lambda: None)
    return run


def reload_ledger(pilot):
    pilot.session = TaskDebugSession(pilot.root / "learning", pilot.protocol)


MESSAGES = [{"role": "user", "content": "Synthetic engineering task; not benchmark evidence."}]
CALL_PATHS = ("generation/call_000", "generation/call_000/planning")


@pytest.mark.parametrize("relative", CALL_PATHS, ids=["actor", "planner"])
@pytest.mark.parametrize("crash_before_reservation", [False, True],
                         ids=["after_reservation", "before_reservation"])
def test_request_only_interruption_is_charged_once_and_blocks_continuation(
        pilot, monkeypatch, relative, crash_before_reservation):
    calls = []

    class InterruptedProvider:
        def generate(self, request):
            calls.append(request)
            raise ProcessInterrupted()

    pilot.provider = InterruptedProvider()
    if crash_before_reservation:
        original_settle = pilot.session.settle_costs

        def crash_on_reservation(cost_id, costs):
            if cost_id.startswith("provider_call:"):
                raise ProcessInterrupted()
            return original_settle(cost_id, costs)

        monkeypatch.setattr(pilot.session, "settle_costs", crash_on_reservation)
    directory = pilot.root / relative
    overrides = {"max_output_tokens": 101, "thinking_type": "enabled",
                 "reasoning_effort": "low"} if relative.endswith("planning") else None
    with pytest.raises(ProcessInterrupted):
        pilot._call(MESSAGES, directory, role="fault_injection", generation_overrides=overrides)
    assert len(calls) == (0 if crash_before_reservation else 1)
    assert (directory / "request.json").exists()
    assert not (directory / "response.json").exists()
    assert not (directory / "provider_error.json").exists()

    reload_ledger(pilot)
    with pytest.raises(RuntimeError, match="unresolved provider requests"):
        pilot._recover_costs()
    first_budget = pilot.session.budget
    marker = (directory / "provider_interruption.json").read_bytes()
    assert first_budget["provider_calls"] == 1
    assert first_budget["input_tokens"] == input_token_bound(MESSAGES)
    assert first_budget["output_tokens"] == (101 if overrides else 73)
    assert first_budget["wall_seconds"] == 17
    assert json.loads(marker)["automatic_retry_allowed"] is False

    reload_ledger(pilot)
    with pytest.raises(RuntimeError, match="unresolved provider requests"):
        pilot._recover_costs()
    assert pilot.session.budget == first_budget
    assert (directory / "provider_interruption.json").read_bytes() == marker
    assert len(calls) == (0 if crash_before_reservation else 1)


def test_two_stage_responses_survive_crash_after_write_without_double_accounting(pilot, monkeypatch):
    calls = []

    class SuccessfulProvider:
        def generate(self, request):
            calls.append(request)
            count = len(calls)
            return GenerationResponse("{}", "synthetic", {"input_tokens": count * 11,
                                      "output_tokens": count * 3}, latency_s=count * 0.25,
                                      raw={"usage": {"prompt_tokens": count * 11,
                                                     "completion_tokens": count * 3}})

    pilot.provider = SuccessfulProvider()
    pilot._call(MESSAGES, pilot.root / "generation/call_000/planning", role="planner",
                generation_overrides={"thinking_type": "enabled", "reasoning_effort": "low",
                                      "max_output_tokens": 101})
    original_settle = pilot._settle_response

    def crash_after_response_write(path):
        assert path.exists()
        raise ProcessInterrupted()

    monkeypatch.setattr(pilot, "_settle_response", crash_after_response_write)
    with pytest.raises(ProcessInterrupted):
        pilot._call(MESSAGES, pilot.root / "generation/call_000", role="actor")
    monkeypatch.setattr(pilot, "_settle_response", original_settle)
    reload_ledger(pilot)
    pilot._recover_costs()
    first = pilot.session.budget
    assert first["provider_calls"] == 2
    assert first["input_tokens"] == 33
    assert first["output_tokens"] == 9
    assert first["wall_seconds"] == 0.75
    pilot._recover_costs()
    reload_ledger(pilot)
    pilot._recover_costs()
    assert pilot.session.budget == first
    assert len(calls) == 2
    assert [request.metadata["thinking_type"] for request in calls] == ["enabled", "disabled"]


@pytest.mark.parametrize("raw_usage", [None, {}, {"prompt_tokens": 2},
    {"prompt_tokens": -1, "completion_tokens": 3},
    {"prompt_tokens": True, "completion_tokens": 3},
    {"prompt_tokens": "2", "completion_tokens": "3"},
    {"prompt_tokens": 2.25, "completion_tokens": 3}],
    ids=["missing", "empty", "partial", "negative", "boolean", "numeric_string", "fraction"])
def test_missing_or_invalid_raw_usage_is_not_charged_as_zero(pilot, raw_usage):
    payload = {"model": "fixture", "choices": [{"message": {"content": "{}"}}]}
    if raw_usage is not None:
        payload["usage"] = raw_usage
    pilot.provider = OpenAICompatibleProvider(endpoint="https://provider.invalid/v1", api_key="fixture",
                                             transport=lambda *args: payload)
    directory = pilot.root / "generation/call_000/planning"
    assert pilot._call(MESSAGES, directory, role="planner") == "{}"
    first = pilot.session.budget
    assert first["provider_calls"] == 1
    assert first["input_tokens"] == input_token_bound(MESSAGES)
    assert first["output_tokens"] == 73
    estimate = json.loads((directory / "usage_estimate.json").read_text())
    assert estimate["token_usage"].startswith("unknown:")
    assert (directory / "response.json").exists()
    reload_ledger(pilot)
    pilot._recover_costs()
    pilot._recover_costs()
    assert pilot.session.budget == first


@pytest.mark.parametrize("raw_usage", [None, [], {"prompt_tokens": "not-an-integer",
                                                "completion_tokens": 1}],
                         ids=["null", "list", "invalid_string"])
def test_unparseable_usage_is_preserved_and_conservatively_charged_as_provider_error(pilot, raw_usage):
    payload = {"model": "fixture", "choices": [{"message": {"content": "{}"}}],
               "usage": raw_usage}
    pilot.provider = OpenAICompatibleProvider(endpoint="https://provider.invalid/v1", api_key="fixture",
                                             transport=lambda *args: payload)
    directory = pilot.root / "generation/call_000"
    with pytest.raises((AttributeError, TypeError, ValueError)):
        pilot._call(MESSAGES, directory, role="actor")
    first = pilot.session.budget
    assert first["provider_calls"] == 1
    assert first["input_tokens"] == input_token_bound(MESSAGES)
    assert first["output_tokens"] == 73
    assert (directory / "provider_error.json").exists()
    reload_ledger(pilot)
    pilot._recover_costs()
    assert pilot.session.budget == first


def test_exhausted_call_budget_prevents_request_artifact_or_dispatch(pilot):
    class MustNotDispatch:
        def generate(self, request):
            raise AssertionError("a request must not be dispatched")

    pilot.provider = MustNotDispatch()
    pilot.session.settle_costs("prior_calls", {"provider_calls": pilot.protocol.max_provider_calls})
    directory = pilot.root / "generation/call_000/planning"
    before = pilot.session.budget
    with pytest.raises(ValueError, match="provider call budget exhausted"):
        pilot._call(MESSAGES, directory, role="planner")
    assert pilot.session.budget == before
    assert not (directory / "request.json").exists()


def test_request_v2_with_saved_error_recovers_call_reservation_and_cost_once(pilot):
    directory = pilot.root / "generation/call_000/planning"
    write_json(directory / "request.json", {"messages": MESSAGES, "max_output_tokens": 101,
                                           "metadata": {"accounting": "request-receipt-v2"}})
    write_json(directory / "provider_error.json", {"conservative_budget_charge": {
        "input_tokens": input_token_bound(MESSAGES), "output_tokens": 101, "wall_seconds": 0.5}})
    pilot._recover_costs()
    first = pilot.session.budget
    assert first["provider_calls"] == 1
    assert first["output_tokens"] == 101
    assert not (directory / "provider_interruption.json").exists()
    reload_ledger(pilot)
    pilot._recover_costs()
    assert pilot.session.budget == first
