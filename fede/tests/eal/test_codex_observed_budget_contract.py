"""Codex Pro accounting opt-in; all dispatches and native evidence are CPU doubles."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from fede.eal.comparison import budget_for
from fede.eal.comparison_campaign import integration_revision, validate_provider_contract
from fede.eal.native_budget import (NativeBudgetExceeded, NativeBudgetGuard,
                                    activate_native_budget_guard)
from fede.eal.schema import sha256
from fede.providers.base import GenerationRequest, ProviderError
from fede.providers.codex_cli import CodexCLIProvider


@pytest.fixture
def budget():
    config = json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text())
    value = budget_for(config, "tote_exchange", 1, 120)
    value.update(input_tokens=5000, output_tokens=1000,
                 max_input_tokens_per_call=1000, max_output_tokens_per_call=100)
    return value


@pytest.fixture
def contract(budget):
    return {"provider_kind": "codex_cli", "model_id": "unit-codex-model",
            "context_window_tokens": 4096, "model_max_output_tokens": 1000,
            "provider_timeout_seconds": budget["provider_timeout_seconds"],
            "output_limit_parameter": None, "output_limit_enforcement": "observed_after_response",
            "limits_source": "CPU fixture only; no provider capability verification"}


@pytest.fixture
def generation_request(contract):
    return GenerationRequest(messages=({"role": "user", "content": "Return a native action."},),
                             model=contract["model_id"], max_output_tokens=100)


def _guard(budget, contract):
    guard = NativeBudgetGuard(budget)
    guard.provider_contract = copy.deepcopy(contract)
    return guard


def _codex_double(monkeypatch, guard, usage, *, exact=True):
    calls = []

    def run(provider, command, *, input, cwd, request):
        calls.append({"reservation": dict(guard.provider_reserved), "timeout": provider.timeout_s})
        Path(command[command.index("--output-last-message") + 1]).write_text("native_action()")
        stdout = json.dumps({"type": "turn.completed", "usage": usage}) if exact else ""
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(CodexCLIProvider, "_run", run)
    return CodexCLIProvider(command=["fixture-codex", "exec"]), calls


def test_codex_contract_is_explicit_and_revision_bound(contract, budget):
    assert validate_provider_contract(contract, [budget]) == contract
    assert CodexCLIProvider.native_output_limit_enforced is False
    assert CodexCLIProvider.native_output_limit_parameter is None
    integration = {"entrypoints": {}, "source_files": {}, "provider_contract": contract}
    revision = integration_revision(integration)
    del contract["output_limit_enforcement"]
    assert integration_revision(integration) != revision
    with pytest.raises(ValueError, match="unverified native output cap"):
        validate_provider_contract(contract, [budget])


@pytest.mark.parametrize("change", ["mode", "kind", "parameter", "missing_parameter", "strict_codex"])
def test_inconsistent_observed_contract_is_rejected(contract, change):
    if change == "mode":
        contract["output_limit_enforcement"] = "best_effort"
    elif change == "kind":
        contract["provider_kind"] = "external_native"
    elif change == "parameter":
        contract["output_limit_parameter"] = "max_output_tokens"
    elif change == "missing_parameter":
        del contract["output_limit_parameter"]
    else:
        contract["output_limit_enforcement"] = "provider_enforced"
    with pytest.raises(ValueError):
        validate_provider_contract(contract)


def test_existing_strict_contract_keeps_its_default(budget):
    contract = {"provider_kind": "openai_compatible", "model_id": "unit-http-model",
                "context_window_tokens": 4096, "model_max_output_tokens": 1000,
                "provider_timeout_seconds": budget["provider_timeout_seconds"],
                "output_limit_parameter": "max_tokens", "limits_source": "CPU fixture"}
    assert validate_provider_contract(contract, [budget]) == contract
    guard = NativeBudgetGuard(budget)
    guard.before_provider(input_bound=1000, output_bound=100)
    with pytest.raises(ValueError, match="within frozen reservation"):
        guard.after_provider({"input_tokens": 20, "output_tokens": 101}, output_limit_enforced=True)
    assert guard.used["output_tokens"] == 0
    assert guard.provider_reserved["output_tokens"] == 100


def test_observed_codex_settles_real_usage_and_keeps_false_cap(budget, contract, generation_request, monkeypatch, tmp_path):
    guard = _guard(budget, contract)
    provider, calls = _codex_double(monkeypatch, guard, {"input_tokens": 1200, "output_tokens": 150})
    monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(tmp_path / "provider_usage"))
    with activate_native_budget_guard(guard):
        response = provider.generate(generation_request)
    assert response.text == "native_action()"
    assert calls[0]["reservation"] == {"input_tokens": 1000, "output_tokens": 100}
    assert 0 < calls[0]["timeout"] <= budget["provider_timeout_seconds"]
    report = guard.report()
    assert report["used"]["input_tokens"] == 1200 and report["used"]["output_tokens"] == 150
    assert report["unsettled_provider_reservation"] is None
    event = report["provider_usage_events"][0]
    assert event["output_limit_enforced"] is False
    assert event["output_limit_enforcement"] == "observed_after_response"
    assert event["reserved_usage"] == calls[0]["reservation"]
    assert {row["scope"] for row in event["overruns"]} == {"reservation", "per_call"}
    assert report["provider_dispatch_events"][0]["admitted"] is True
    assert report["provider_budget_overrun_events"][0]["overruns"] == event["overruns"]
    stored = json.loads((tmp_path / "provider_usage/000001_response.json").read_text())
    assert stored["usage_is_exact"] is True and stored["usage"]["output_tokens"] == 150
    # A soft per-call overrun does not forbid a next request that fits the total.
    with activate_native_budget_guard(guard):
        provider.generate(generation_request)
    assert len(calls) == 2 and guard.used["output_tokens"] == 300


def test_episode_overrun_is_settled_then_blocks_next_dispatch(budget, contract, generation_request, monkeypatch):
    budget["output_tokens"] = 100
    guard = _guard(budget, contract)
    provider, calls = _codex_double(monkeypatch, guard, {"input_tokens": 20, "output_tokens": 150})
    with activate_native_budget_guard(guard):
        response = provider.generate(generation_request)
        with pytest.raises(NativeBudgetExceeded, match="output_tokens"):
            provider.generate(generation_request)
    assert response.output_tokens == guard.used["output_tokens"] == 150
    assert len(calls) == guard.used["provider_calls"] == 1
    report = guard.report()
    assert report["unsettled_provider_reservation"] is None
    assert report["provider_budget_overrun_events"][0]["overruns"][-1] == {
        "kind": "output_tokens", "scope": "episode", "observed": 150, "limit": 100}
    assert report["provider_dispatch_events"][-1]["admitted"] is False
    assert report["stops"][-1]["kind"] == "output_tokens"


def test_resume_keeps_observed_overrun_and_dispatch_stop(budget, contract):
    budget["output_tokens"] = 100
    guard = _guard(budget, contract)
    guard.before_provider(input_bound=1000, output_bound=100)
    guard.after_provider({"input_tokens": 20, "output_tokens": 150})
    report = guard.report()
    resumed = NativeBudgetGuard.from_report(budget, report)
    assert resumed.used["output_tokens"] == 150
    assert resumed.provider_contract == contract
    assert resumed.report()["provider_budget_overrun_events"] == report["provider_budget_overrun_events"]
    with pytest.raises(NativeBudgetExceeded, match="output_tokens"):
        resumed.before_provider(input_bound=1000, output_bound=100)
    for change in ("contract", "usage"):
        tampered = copy.deepcopy(report)
        if change == "contract":
            del tampered["provider_contract"]["output_limit_enforcement"]
        else:
            tampered["provider_usage_events"][0]["usage"]["output_tokens"] = 100
        with pytest.raises(ValueError, match="invalid persisted native budget counter"):
            NativeBudgetGuard.from_report(budget, tampered)


def test_observed_contract_does_not_turn_estimates_into_exact_usage(budget, contract, generation_request, monkeypatch):
    guard = _guard(budget, contract)
    provider, calls = _codex_double(monkeypatch, guard, {}, exact=False)
    with activate_native_budget_guard(guard):
        response = provider.generate(generation_request)
    assert response.raw["usage_is_exact"] is False
    report = guard.report()
    assert len(calls) == 1 and report["provider_usage_events"] == []
    assert report["used"]["input_tokens"] == report["used"]["output_tokens"] == 0
    assert report["unsettled_provider_reservation"]["uncertain"][0]["output_tokens"] == 100


def test_observed_contract_still_checks_model_and_transport(budget, contract, generation_request, monkeypatch):
    guard = _guard(budget, contract)
    provider, calls = _codex_double(monkeypatch, guard, {"input_tokens": 20, "output_tokens": 5})
    guard.provider_contract["model_id"] = "different-model"
    with activate_native_budget_guard(guard), pytest.raises(ProviderError, match="model differs"):
        provider.generate(generation_request)
    guard.provider_contract = {**contract, "provider_kind": "external_native"}
    with activate_native_budget_guard(guard), pytest.raises(ProviderError, match="actual provider output cap"):
        provider.generate(generation_request)
    assert calls == [] and guard.used["provider_calls"] == 0


@pytest.mark.parametrize("change", [None, "false_cap", "strict_contract", "unknown_usage"])
def test_calibration_uses_explicit_output_contract_and_real_usage(budget, contract, tmp_path, monkeypatch, change):
    from fede.eal import native_calibration as calibration

    # Exercise measurement contract checks only. This CPU fixture is not native proof.
    monkeypatch.setattr(calibration, "_verify_calibration_execution", lambda *a, **kw: None)
    guard = _guard(budget, contract)
    guard.before_command(1)
    guard.after_command(1)
    response = {"usage": {"input_tokens": 20, "output_tokens": 150}, "usage_is_exact": True}
    guard.before_provider(input_bound=1000, output_bound=100)
    guard.after_provider(response["usage"], request_hash="sha256:cpu_fixture", response_hash=sha256(response))
    enforcement = guard.report()
    if change == "false_cap":
        enforcement["provider_usage_events"][0]["output_limit_enforced"] = True
    elif change == "strict_contract":
        del enforcement["provider_contract"]["output_limit_enforcement"]
    elif change == "unknown_usage":
        response["usage_is_exact"] = False
    values = {"native": {"status": "valid", "task_success": True, "actions": [{"hold_ticks": 1}],
                         "observations": [{"physics_tick": 1}, {"physics_tick": 2}],
                         "native_budget_enforcement": enforcement},
              "provider": response,
              "lifecycle": {"exit_code": 0, "timed_out": False, "wall_seconds": 2.},
              "phases": {"budget_hash": sha256(budget), "setup_wall_seconds": .1, "finalize_wall_seconds": .1}}
    refs = {}
    for name, value in values.items():
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(value))
        refs[name] = calibration.evidence_reference(path)
    record = {"task": "tote_exchange", "robot": "pal_tiago_dual", "horizon": "short",
              "native_result": refs["native"], "lifecycle": refs["lifecycle"],
              "provider_response": refs["provider"], "phase_timings": refs["phases"]}
    if change:
        with pytest.raises(ValueError):
            calibration._measure(record, tmp_path, budget)
    else:
        measured = calibration._measure(record, tmp_path, budget)
        assert measured["output_tokens"] == 150
