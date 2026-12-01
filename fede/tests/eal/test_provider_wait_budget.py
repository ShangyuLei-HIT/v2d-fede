"""Synthetic provider latency only; never calls a provider or simulator."""
import json
from pathlib import Path

import pytest

from fede.eal.comparison import budget_for
from fede.eal.native_budget import (NativeBudgetGuard, NativeBudgetExceeded,
    activate_native_budget_guard, validate_budget)
from fede.eal.provider_wait_clock import (POLICY, ProviderWaitClock,
    process_identity, read_provider_wait_clock)
from fede.eal.schema import sha256
from fede.providers.base import GenerationRequest, GenerationResponse, Provider, ProviderError
from fede.providers.cache import CachedProvider


@pytest.fixture
def budget():
    config = json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text())
    value = budget_for(config, "tote_exchange", 1, 120)
    value.update(provider_wait_policy=dict(POLICY))
    return value


def test_frozen_opt_in_is_explicit_and_changes_budget_identity(budget):
    legacy = {key: value for key, value in budget.items() if key != "provider_wait_policy"}
    assert sha256(validate_budget(legacy)) != sha256(validate_budget(budget))
    for value in ({"mode": "exclude_all_wall"}, {**POLICY, "unverified_wait": True}, True):
        with pytest.raises(ValueError, match="provider_wait_policy"):
            validate_budget({**budget, "provider_wait_policy": value})


@pytest.mark.parametrize("failure", [None, ProviderError("known synthetic rejection"), KeyboardInterrupt()])
def test_provider_latency_pauses_execution_and_retains_call_token_evidence(budget, tmp_path, monkeypatch, failure):
    time = [10.]
    guard = NativeBudgetGuard(budget, clock=lambda: time[0])
    monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(tmp_path / "provider_usage"))
    class DelayedProvider(Provider):
        native_output_limit_enforced = True
        timeout_s = 1.
        def generate(self, request):
            time[0] += budget["policy_wall_seconds"] * 3
            pending = read_provider_wait_clock(tmp_path, sha256(budget), now=time[0], identity=process_identity())
            assert pending["valid"] and pending["active_wait_seconds"] > budget["policy_wall_seconds"]
            assert guard.remaining_wall() == pytest.approx(budget["policy_wall_seconds"])
            if failure is not None:
                raise failure
            return GenerationResponse("actual", usage={"input_tokens": 17, "output_tokens": 5},
                                      raw={"usage_is_exact": True})
    provider = DelayedProvider()
    with activate_native_budget_guard(guard):
        if failure is not None:
            with pytest.raises(type(failure)):
                provider.generate(GenerationRequest(max_output_tokens=100))
        else:
            provider.generate(GenerationRequest(max_output_tokens=100))
    report = guard.report()
    assert report["policy_wall_seconds"] == 0.
    assert report["raw_policy_wall_seconds"] == report["provider_wait_seconds"] > budget["policy_wall_seconds"]
    assert report["used"]["provider_calls"] == 1
    if failure is None:
        assert report["used"]["input_tokens"] == 17 and report["used"]["output_tokens"] == 5
    else:
        assert len(report["unsettled_provider_reservation"]["uncertain"]) == 1
    state = read_provider_wait_clock(tmp_path, sha256(budget), now=time[0], identity=process_identity())
    assert state["valid"] and state["active_interval"] is None
    assert state["completed_wait_seconds"] == report["provider_wait_seconds"]
    events = [json.loads(line) for line in (tmp_path / "provider_wait/events.jsonl").read_text().splitlines()]
    assert [row["event"] for row in events] == ["started", "ended"]
    assert events[-1]["outcome"] == ("failed" if failure is not None else "returned")
    assert provider.timeout_s == 1.
    time[0] += budget["policy_wall_seconds"]
    with pytest.raises(NativeBudgetExceeded, match="policy wall"):
        guard.before_command(1)


def test_nested_cached_provider_has_one_wait_interval_and_one_usage_charge(budget, tmp_path, monkeypatch):
    time = [50.]
    guard = NativeBudgetGuard(budget, clock=lambda: time[0])
    monkeypatch.setenv("FEDE_EAL_PROVIDER_TRACE_DIR", str(tmp_path / "provider_usage"))
    class DelayedProvider(Provider):
        native_output_limit_enforced = True
        def generate(self, request):
            time[0] += 50.
            return GenerationResponse("actual", usage={"input_tokens": 17, "output_tokens": 5},
                                      raw={"usage_is_exact": True})
    provider = CachedProvider(DelayedProvider(), mapping={})
    with activate_native_budget_guard(guard):
        provider.generate(GenerationRequest(max_output_tokens=100))
    assert guard.used["provider_calls"] == 1
    assert guard.report()["provider_wait_seconds"] == 50.
    assert len(guard.provider_wait_clock.intervals) == 1


def test_shared_clock_nesting_clips_exact_phase_overlaps_and_ends_atomically(tmp_path):
    time = [10.]
    clock = ProviderWaitClock(budget_hash="hash", policy_started_monotonic=10.,
                              clock=lambda: time[0], output=tmp_path / "provider_wait")
    with clock.wait(request_id="outer"):
        time[0] = 12.
        with clock.wait(request_id="nested"):
            time[0] = 20.
        active = read_provider_wait_clock(tmp_path, "hash", now=20., beginning=15., ending=18.)
        assert active["valid"] and active["provider_wait_seconds"] == 3.
    time[0] = 25.
    with clock.wait(request_id="second"):
        time[0] = 35.
    all_wait = read_provider_wait_clock(tmp_path, "hash", now=40.)
    assert all_wait["total_provider_wait_seconds"] == 20.
    assert all_wait["active_interval"] is None and len(all_wait["intervals"]) == 2
    setup = read_provider_wait_clock(tmp_path, "hash", now=40., beginning=0., ending=15.)
    policy = read_provider_wait_clock(tmp_path, "hash", now=40., beginning=15., ending=30.)
    finalize = read_provider_wait_clock(tmp_path, "hash", now=40., beginning=30., ending=40.)
    assert [row["provider_wait_seconds"] for row in (setup, policy, finalize)] == [5., 10., 5.]


def test_clock_rejects_missing_corrupt_wrong_owner_and_dead_active_wait(tmp_path):
    assert read_provider_wait_clock(tmp_path, "hash")["status"] == "missing"
    time = [10.]
    clock = ProviderWaitClock(budget_hash="hash", policy_started_monotonic=10.,
                              clock=lambda: time[0], output=tmp_path / "provider_wait")
    with clock.wait():
        value = json.loads((tmp_path / "provider_wait/status.json").read_text())
        assert read_provider_wait_clock(tmp_path, "wrong", now=10.)["valid"] is False
        assert read_provider_wait_clock(tmp_path, "hash", now=10., identity={"pid": 1})["valid"] is False
        value["owner"]["start_ticks"] += 1
        (tmp_path / "provider_wait/status.json").write_text(json.dumps(value))
        rejected = read_provider_wait_clock(tmp_path, "hash", now=20.)
        assert rejected["valid"] is False and rejected["provider_wait_seconds"] == 0.
        time[0] = 30.
    complete = json.loads((tmp_path / "provider_wait/status.json").read_text())
    complete["intervals"][0]["ended_monotonic"] = 100.
    (tmp_path / "provider_wait/status.json").write_text(json.dumps(complete))
    assert read_provider_wait_clock(tmp_path, "hash", now=40.)["valid"] is False
    (tmp_path / "provider_wait/status.json").write_text('{"partial":')
    assert read_provider_wait_clock(tmp_path, "hash", now=40.)["provider_wait_seconds"] == 0.


def test_provider_timeout_is_independent_and_parent_deadline_pauses(budget):
    from fede.deadlines import Deadline
    time = [10.]
    parent = Deadline("parent", 100., 10., clock=lambda: time[0])
    guard = NativeBudgetGuard(budget, clock=lambda: time[0], deadline=parent)
    time[0] = 11.
    with guard.provider_wait():
        time[0] = 1000.
        assert guard.remaining_wall() == 89.
        assert guard.provider_timeout() == budget["provider_timeout_seconds"]
    assert guard.remaining_wall() == 89.
    time[0] = 1010.
    assert guard.remaining_wall() == 79.
    legacy = NativeBudgetGuard({key: value for key, value in budget.items() if key != "provider_wait_policy"},
                               clock=lambda: time[0])
    assert legacy.provider_wait_clock is None
    with legacy.provider_wait():
        time[0] += 10.
    assert legacy.report()["policy_wall_seconds"] == 10.


def test_resuming_charges_unknown_downtime_without_regranting_previous_wait(budget):
    from fede.deadlines import boot_id
    time = [10.]
    guard = NativeBudgetGuard(budget, clock=lambda: time[0])
    time[0] = 12.
    with guard.provider_wait():
        time[0] = 112.
    report = guard.report()
    assert report["policy_wall_seconds"] == 2. and report["provider_wait_seconds"] == 100.
    time[0] = 117.
    resumed = NativeBudgetGuard.from_report(budget, report, clock=lambda: time[0], boot=boot_id())
    assert resumed.report()["policy_wall_seconds"] == 7.
    assert resumed.report()["raw_policy_wall_seconds"] == 107.
    assert resumed.report()["provider_wait_seconds"] == 100.
    assert resumed.report()["used"] == report["used"]


def test_already_adjusted_parent_deadline_is_not_paused_twice(budget):
    from fede.deadlines import Deadline
    time = [10.]
    guard = NativeBudgetGuard(budget, clock=lambda: time[0])
    guard.deadline = Deadline("parent", 100., clock=guard.execution_clock)
    time[0] = 11.
    with guard.provider_wait():
        time[0] = 1000.
        assert guard.remaining_wall() == 99.
    time[0] = 1005.
    assert guard.remaining_wall() == 94.
