"""Rollout budget validation must precede evaluator creation or physics."""
import pytest

import fede.eal.backends.isaac_tote as native
from fede.eal.adapters.base import AdapterError


class BudgetAccepted(Exception):
    pass


def _backend(monkeypatch):
    backend = native.IsaacToteBackend.__new__(native.IsaacToteBackend)
    backend.episode = {"episode_id": "budget_cpu"}
    backend.spec = {}
    backend.profile = {"joints": {}}

    def evaluator(*args, **kwargs):
        raise BudgetAccepted

    monkeypatch.setattr(native, "ToteExchangeEvaluator", evaluator)
    return backend


@pytest.mark.parametrize("limit", [1, 4000, 20_000, 32_000, 40_000])
def test_explicit_finite_budget_accepts_long_recovery_without_advancing_physics(monkeypatch, limit):
    backend = _backend(monkeypatch)
    with pytest.raises(BudgetAccepted):
        backend.run_attempt({"attempt_id": "cpu", "policy": lambda *_: None, "max_actions": limit})


@pytest.mark.parametrize("limit", [0, -1, 40_001, 10**12, True, 32_000.0, "32000", None])
def test_invalid_budget_rejected_before_evaluator_or_any_native_state(monkeypatch, limit):
    backend = _backend(monkeypatch)
    with pytest.raises(AdapterError, match="max_actions must be between 1 and 40000"):
        backend.run_attempt({"attempt_id": "cpu", "policy": lambda *_: None, "max_actions": limit})


def test_policy_omitted_budget_is_valid(monkeypatch):
    backend = _backend(monkeypatch)
    with pytest.raises(BudgetAccepted):
        backend.run_attempt({"attempt_id": "cpu", "policy": lambda *_: None})
