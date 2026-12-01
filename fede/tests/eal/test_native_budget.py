import copy
import json
from pathlib import Path

import pytest

from fede.eal.comparison import budget_for
from fede.eal.native_budget import (NativeBudgetExceeded, NativeBudgetGuard, facade_limits,
                                    freeze_budget, native_action_limit, validate_executor_limits)
from fede.eal.schema import sha256


@pytest.fixture
def budget():
    config = json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text())
    return budget_for(config, "tote_exchange", 8, 120)


def test_frozen_long_budget_replaces_legacy_caps_and_facade_defaults(budget):
    from fede.eal.cap_executor import EALCAPExecutor
    request = {"effective_budget": budget, "budget_hash": sha256(budget)}
    assert native_action_limit(request) == budget["native_commands"] > 40000
    executor = EALCAPExecutor("tote_exchange", **request)
    assert executor.budgets == facade_limits(budget)
    assert executor.facade.max_delay_ticks == budget["facade_ticks"] > 500


def test_inner_executor_limits_must_match_frozen_budget_exactly(budget):
    limits = facade_limits(budget)
    receipt = validate_executor_limits(budget, limits,
                                       native_commands=budget["native_commands"])
    assert receipt["budget_hash"] == sha256(budget)
    with pytest.raises(ValueError, match="limits differ"):
        validate_executor_limits(budget, {**limits, "max_ticks": 500},
                                 native_commands=budget["native_commands"])
    with pytest.raises(ValueError, match="limits differ"):
        validate_executor_limits(budget, limits, native_commands=40000)


def test_cap_mapper_rejects_native_action_overflow_before_emission():
    from fede.eal.cap_executor import CAPEALMappingError, NativeActionMapper

    mapper = NativeActionMapper("tote_exchange", max_native_actions=1)
    mapper.emit("delay", (), {"ticks": 1})
    with pytest.raises(CAPEALMappingError, match="native action budget exhausted"):
        mapper.emit("delay", (), {"ticks": 1})
    assert len(mapper.actions) == 1


def test_cap_mapper_rejects_oversized_delay_without_materializing_it():
    from fede.eal.cap_executor import CAPEALMappingError, NativeActionMapper

    mapper = NativeActionMapper("tote_exchange", max_native_actions=2)
    with pytest.raises(CAPEALMappingError, match="native action budget exhausted"):
        mapper.emit("delay", (), {"ticks": 2_000_000_000})
    assert mapper.actions == []


@pytest.mark.parametrize("change", ["hash", "lower_commands", "overridden_episode"])
def test_changed_or_lower_inner_budget_is_rejected(budget, change):
    episode = {"effective_budget": budget, "budget_hash": sha256(budget)}
    request = copy.deepcopy(episode)
    if change == "hash":
        request["budget_hash"] = "sha256:changed"
    elif change == "lower_commands":
        request["max_actions"] = 4000
    else:
        request["effective_budget"]["native_commands"] += 1
    with pytest.raises(ValueError):
        freeze_budget(request, episode)


def test_simulation_is_reserved_before_command_and_uncertain_tail_retained(budget):
    budget["physics_ticks"] = 12
    budget["sim_seconds"] = .1
    guard = NativeBudgetGuard(budget)
    guard.before_command(8)
    guard.after_command(8)
    with pytest.raises(NativeBudgetExceeded, match="before work"):
        guard.before_command(5)
    assert guard.report()["used"]["physics_ticks"] == 8
    assert guard.report()["used"]["native_commands"] == 1
    guard.before_command(4)
    assert guard.report()["unsettled_physics_ticks"] == 4


def test_policy_wall_starts_separately_and_checks_before_physics(budget):
    clock = [10.]
    guard = NativeBudgetGuard(budget, clock=lambda: clock[0])
    clock[0] += budget["policy_wall_seconds"]
    with pytest.raises(NativeBudgetExceeded, match="policy wall"):
        guard.before_command(1)
    assert guard.used["native_commands"] == 0


def test_provider_exact_usage_settles_reserved_input_and_output_separately(budget):
    guard = NativeBudgetGuard(budget)
    guard.before_provider(input_bound=1000, output_bound=200)
    with pytest.raises(ValueError, match="exact usage"):
        guard.after_provider({"input_tokens": 50.5, "output_tokens": 2})
    assert guard.report()["unsettled_provider_reservation"] is not None
    guard.after_provider({"input_tokens": 500, "output_tokens": 20})
    assert guard.used["provider_calls"] == 1
    assert guard.used["input_tokens"] == 500
    assert guard.report()["unsettled_provider_reservation"] is None


def test_native_calibration_estimates_and_changed_proof_never_pass(tmp_path, budget, monkeypatch):
    # Accounting checks are isolated from the separately tested native seal gate.
    monkeypatch.setattr("fede.eal.native_calibration._verify_calibration_execution", lambda *a: None)
    from fede.eal.native_calibration import SCHEMA, evidence_reference, load_calibration
    native = tmp_path / "native.json"
    lifecycle = tmp_path / "lifecycle.json"
    provider = tmp_path / "provider.json"
    phases = tmp_path / "phases.json"
    phases.write_text(json.dumps({"budget_hash": sha256(budget), "setup_wall_seconds": .5,
                                  "finalize_wall_seconds": .1}))
    guard = NativeBudgetGuard(budget)
    guard.before_command(1)
    guard.after_command(1)
    guard.before_provider(input_bound=100, output_bound=100)
    guard.after_provider({"input_tokens": 20, "output_tokens": 5})
    native.write_text(json.dumps({"status": "valid", "task_success": True,
        "actions": [{"hold_ticks": 1}], "observations": [{"physics_tick": 1}, {"physics_tick": 2}],
        "native_budget_enforcement": guard.report()}))
    lifecycle.write_text(json.dumps({"exit_code": 0, "timed_out": False, "wall_seconds": 2.}))
    provider.write_text(json.dumps({"usage": {"input_tokens": 20, "output_tokens": 5},
        "raw": {"usage_is_exact": False}}))
    report = {"schema": SCHEMA, "plan_hash": "plan", "pilots": [{"task": "tote_exchange",
        "robot": "pal_tiago_dual", "horizon": "long", "budget_hash": sha256(budget),
        "native_result": evidence_reference(native), "lifecycle": evidence_reference(lifecycle),
        "provider_response": evidence_reference(provider), "phase_timings": evidence_reference(phases)}]}
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="estimated or unknown"):
        load_calibration(path, budget=budget, task="tote_exchange", robot="pal_tiago_dual", plan_hash="plan")
    provider.write_text(json.dumps({"usage": {"input_tokens": 20, "output_tokens": 5},
        "raw": {"usage_is_exact": True}}))
    with pytest.raises(ValueError, match="missing or changed"):
        load_calibration(path, budget=budget, task="tote_exchange", robot="pal_tiago_dual", plan_hash="plan")
    report["pilots"][0]["provider_response"] = evidence_reference(provider)
    guard.provider_events[0]["response_hash"] = sha256(json.loads(provider.read_text()))
    guard.provider_events[0]["request_hash"] = "sha256:fixture_request"
    guard.provider_events[0]["output_limit_enforced"] = True
    native.write_text(json.dumps({"status": "valid", "task_success": True,
        "actions": [{"hold_ticks": 1}], "observations": [{"physics_tick": 1}, {"physics_tick": 2}],
        "native_budget_enforcement": guard.report()}))
    report["pilots"][0]["native_result"] = evidence_reference(native)
    path.write_text(json.dumps(report))
    assert load_calibration(path, budget=budget, task="tote_exchange", robot="pal_tiago_dual", plan_hash="plan")["status"] == "native_pilot_passed"


def test_native_provider_context_charges_cached_wrapper_once(budget, tmp_path):
    from fede.eal.native_budget import activate_native_budget_guard
    from fede.providers.base import GenerationRequest, GenerationResponse, Provider
    from fede.providers.cache import CachedProvider

    class ExactProvider(Provider):
        native_output_limit_enforced = True
        def generate(self, request):
            return GenerationResponse("ok", usage={"input_tokens": 20, "output_tokens": 5},
                                      raw={"usage_is_exact": True})

    guard = NativeBudgetGuard(budget)
    provider = CachedProvider(ExactProvider(), tmp_path / "provider_cache.json")
    request = GenerationRequest(messages=({"role": "user", "content": "hello"},), max_output_tokens=100)
    with activate_native_budget_guard(guard):
        first = provider.generate(request)
        second = provider.generate(request)
    assert not first.cache_hit and second.cache_hit
    assert guard.used["provider_calls"] == 2
    assert guard.used["input_tokens"] == 40
    assert guard.used["output_tokens"] == 10
    assert guard.report()["unsettled_provider_reservation"] is None


def test_unknown_provider_retry_retains_reserve_and_frozen_timeout(budget):
    from fede.eal.native_budget import activate_native_budget_guard
    from fede.providers.base import GenerationRequest, GenerationResponse, Provider, ProviderTimeout

    class RetryProvider(Provider):
        native_output_limit_enforced = True
        timeout_s = 30.
        attempts = 0

        def generate(self, request):
            assert self.timeout_s == budget["provider_timeout_seconds"]
            self.attempts += 1
            if self.attempts == 1:
                raise ProviderTimeout("unknown remote completion")
            return GenerationResponse("ok", usage={"input_tokens": 20, "output_tokens": 5},
                                      raw={"usage_is_exact": True})

    provider, guard = RetryProvider(), NativeBudgetGuard(budget)
    request = GenerationRequest(messages=({"role": "user", "content": "hello"},), max_output_tokens=100)
    with activate_native_budget_guard(guard):
        with pytest.raises(ProviderTimeout):
            provider.generate(request)
        provider.generate(request)
    assert provider.timeout_s == 30.
    assert guard.used["provider_calls"] == 2
    assert guard.used["input_tokens"] == 20
    assert len(guard.report()["unsettled_provider_reservation"]["uncertain"]) == 1


def test_uncapped_codex_provider_is_rejected_before_dispatch(budget, monkeypatch):
    from fede.eal.native_budget import activate_native_budget_guard
    from fede.providers.base import GenerationRequest, ProviderError
    from fede.providers.codex_cli import CodexCLIProvider
    def unexpected_call(*args, **kwargs):
        raise AssertionError("uncapped provider was dispatched")
    monkeypatch.setattr("fede.providers.codex_cli.subprocess.run", unexpected_call)
    guard = NativeBudgetGuard(budget)
    with activate_native_budget_guard(guard), pytest.raises(ProviderError, match="actual provider output cap"):
        CodexCLIProvider().generate(GenerationRequest(messages=({"role": "user", "content": "hello"},)))
    assert guard.used["provider_calls"] == 0
    assert guard.report()["unsettled_provider_reservation"] is None


def test_calibration_unsealed_native_proof_is_rejected(tmp_path, budget):
    from fede.eal.native_calibration import _verify_calibration_execution, evidence_reference
    (tmp_path / "result.json").write_text(json.dumps({"status": "valid"}))
    native, lifecycle = tmp_path / "native.json", tmp_path / "lifecycle.json"
    native.write_text('{}')
    lifecycle.write_text('{}')
    record = {"task": "tote_exchange", "robot": "pal_tiago_dual",
              "native_result": evidence_reference(native), "lifecycle": evidence_reference(lifecycle)}
    with pytest.raises(ValueError, match="verification has not completed"):
        _verify_calibration_execution(record, tmp_path, budget)


def test_calibration_phase_measurement_must_be_supervisor_committed(tmp_path, budget, monkeypatch):
    from fede.eal.native_calibration import _verify_calibration_execution, evidence_reference
    profile, revision = "offline_data_engine", "sha256:unit_revision"
    request = {"task": "tote_exchange", "effective_budget": budget, "budget_hash": sha256(budget),
        "scene_manifest": "cpu_unit_fixture", "agent_profile": profile,
        "agent_integration": {"revision_sha256": revision, "provider_contract": {"model_id": "fixture"}}}
    monkeypatch.setattr("fede.eal.comparison_campaign._verify_native_receipt", lambda *a: request)
    monkeypatch.setattr("fede.eal.scenes.generator.load_scene", lambda *a: {
        "embodiment": {"id": "pal_tiago_dual"}, "scene_content_hash": "world_fixture"})
    native, lifecycle, phase = (tmp_path / name for name in ("native.json", "lifecycle.json", "budget_phase_timings.json"))
    native.write_text(json.dumps({"native_budget_enforcement": {"agent_profile": profile,
        "agent_revision_sha256": revision, "provider_contract": {"model_id": "fixture"}, "policy_wall_seconds": 2.}}))
    lifecycle.write_text("{}")
    phase.write_text(json.dumps({"budget_hash": sha256(budget), "policy_wall_seconds": 2.,
        "setup_wall_seconds": .5, "finalize_wall_seconds": .1}))
    result = {"budget_phase_timings_sha256": evidence_reference(phase)["sha256"]}
    (tmp_path / "result.json").write_text(json.dumps(result))
    record = {"task": "tote_exchange", "robot": "pal_tiago_dual", "scene_content_hash": "world_fixture",
        "native_result": evidence_reference(native), "lifecycle": evidence_reference(lifecycle),
        "phase_timings": evidence_reference(phase)}
    assert _verify_calibration_execution(record, tmp_path, budget) == request
    unrelated = tmp_path / "unrelated_phases.json"
    unrelated.write_bytes(phase.read_bytes())
    record["phase_timings"] = evidence_reference(unrelated)
    with pytest.raises(ValueError, match="supervisor phase receipt"):
        _verify_calibration_execution(record, tmp_path, budget)
    phase.write_text(json.dumps({"budget_hash": sha256(budget), "policy_wall_seconds": 2.,
        "setup_wall_seconds": 0., "finalize_wall_seconds": 0.}))
    record["phase_timings"] = evidence_reference(phase)
    with pytest.raises(ValueError, match="supervisor phase receipt"):
        _verify_calibration_execution(record, tmp_path, budget)


def _reliable_http_fixture(tmp_path, monkeypatch, guard):
    from urllib.error import HTTPError
    from fede.providers.openai_compatible import OpenAICompatibleProvider
    from fede.providers.cache import CachedProvider
    from fede.providers.factory import BudgetedProvider
    from fede.providers.reliable import ReliableProvider, RetryPolicy
    from fede.providers.base import GenerationRequest
    attempts = []
    class Reply:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self):
            return json.dumps({"model": "fixture", "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5}}).encode()
    def urlopen(request, timeout):
        # This is the actual HTTP dispatch boundary, replaced by a CPU double.
        attempts.append((guard.used["provider_calls"], dict(guard.provider_reserved), timeout))
        if len(attempts) == 1:
            raise HTTPError(request.full_url, 429, "rejected", {}, None)
        return Reply()
    monkeypatch.setattr("fede.providers.openai_compatible.urlopen", urlopen)
    http = OpenAICompatibleProvider(endpoint="https://example.invalid/v1/chat/completions", timeout_s=300.)
    cached = CachedProvider(BudgetedProvider(http, max_calls=10), mapping={})
    reliable = ReliableProvider(cached, tmp_path / "requests", policy=RetryPolicy(max_attempts=3), sleeper=lambda *a: None)
    return reliable, attempts, GenerationRequest(messages=({"role": "user", "content": "task"},),
        model="fixture", max_output_tokens=100)


def test_reliable_retry_reserves_each_http_attempt_through_normal_cache_and_budget_wrappers(tmp_path, budget, monkeypatch):
    from fede.eal.native_budget import activate_native_budget_guard
    guard = NativeBudgetGuard(budget)
    reliable, attempts, request = _reliable_http_fixture(tmp_path, monkeypatch, guard)
    with activate_native_budget_guard(guard):
        response = reliable.generate(request)
    assert response.text == "ok" and reliable.last_attempt_count == 2
    assert [row[0] for row in attempts] == [1, 2]
    assert all(row[1] == {"input_tokens": budget["max_input_tokens_per_call"], "output_tokens": 100} for row in attempts)
    assert all(0 < row[2] <= budget["provider_timeout_seconds"] for row in attempts)
    report = guard.report()
    assert report["used"]["provider_calls"] == 2 and report["used"]["input_tokens"] == 20
    assert report["used"]["output_tokens"] == 5 and len(report["provider_usage_events"]) == 1
    # A rejected HTTP attempt has no exact provider counters. Its reserve stays
    # explicitly unknown, rather than being silently reported as zero tokens.
    assert len(report["unsettled_provider_reservation"]["uncertain"]) == 1
    rows = [json.loads(path.read_text().splitlines()[-1]) for path in (tmp_path / "requests").glob("*/lifecycle.jsonl")]
    assert sorted(row["state"] for row in rows) == ["completed", "failed"]


def test_reliable_retry_call_ceiling_stops_before_second_http_dispatch(tmp_path, budget, monkeypatch):
    from fede.eal.native_budget import activate_native_budget_guard
    budget["provider_calls"] = 1
    guard = NativeBudgetGuard(budget)
    reliable, attempts, request = _reliable_http_fixture(tmp_path, monkeypatch, guard)
    with activate_native_budget_guard(guard), pytest.raises(NativeBudgetExceeded, match="provider_calls"):
        reliable.generate(request)
    assert len(attempts) == guard.used["provider_calls"] == 1
    assert guard.report()["stops"][-1]["kind"] == "provider_calls"
    assert len(guard.report()["unsettled_provider_reservation"]["uncertain"]) == 1


def test_reversed_retry_wrapper_cannot_hide_http_attempts_in_frozen_native_run(tmp_path, budget):
    from fede.eal.native_budget import activate_native_budget_guard
    from fede.providers.base import GenerationRequest, GenerationResponse, Provider, ProviderError
    from fede.providers.cache import CachedProvider
    from fede.providers.reliable import ReliableProvider
    class Transport(Provider):
        native_output_limit_enforced = True
        def generate(self, request):
            pytest.fail("unsupported retry wrapper order must fail before dispatch")
    provider = CachedProvider(ReliableProvider(Transport(), tmp_path / "requests"), mapping={})
    guard = NativeBudgetGuard(budget)
    with activate_native_budget_guard(guard), pytest.raises(ProviderError, match="ReliableProvider outside"):
        provider.generate(GenerationRequest(max_output_tokens=100))
    assert guard.used["provider_calls"] == 0 and not (tmp_path / "requests").exists()
