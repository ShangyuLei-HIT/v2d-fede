"""Synthetic provider fixtures: no model/network or native simulator calls."""
from __future__ import annotations

import asyncio
import copy

import pytest

from fede.cap_generation.generator import CandidateGenerator
from fede.evaluation.baseline import run_native_baseline
from fede.evaluation.campaign import _cost as matrix_cost
from fede.execution import NativeExecutor
from fede.providers.base import GenerationResponse
from fede.providers.cache import CachedProvider
from fede.rsi.controller import Patch, RSIController
from fede.rsi.controller import _cost as rsi_cost
from fede.usage import token_cost


class RepairProvider:
    def __init__(self):
        self.calls = 0

    def generate(self, request):
        self.calls += 1
        # Both are static rejections. All logical and billable generation work
        # must still count even though no simulator action is executed.
        return GenerationResponse("import os\n", "fixture-model",
                                  {"input_tokens": 10 * self.calls, "output_tokens": 3 * self.calls})


def test_cache_hit_preserves_all_gate_repairs_and_scientific_cost(tmp_path):
    provider = RepairProvider()
    cache = CachedProvider(provider)
    generator = CandidateGenerator(cache, max_gate_repairs=1)
    cold = generator.generate("fixture prompt", model="fixture-model")
    warm = generator.generate("fixture prompt", model="fixture-model")
    assert provider.calls == 2
    assert cold.logical_usage == warm.logical_usage == {"input_tokens": 30, "output_tokens": 9, "calls": 2}
    assert cold.usage == {"input_tokens": 30, "output_tokens": 9, "calls": 2, "cache_hits": 0}
    assert warm.usage == {"input_tokens": 0, "output_tokens": 0, "calls": 0, "cache_hits": 2}
    assert warm.as_dict()["response_usage"] == {"input_tokens": 20, "output_tokens": 6}
    config = {"backend": {"name": "robotwin2", "root": "/unused"},
              "generation": {"provider": "fixture"}}
    results = []
    for name, candidate in (("cold", cold), ("warm", warm)):
        target = tmp_path / name
        executor = NativeExecutor(config, output=target)
        cell = {"task": "fixture", "seed": 0, "group": "A", "split": "diagnostic",
                "options": {"candidate": {**candidate.as_dict(), "program": candidate.source}}}
        results.append(asyncio.run(executor.execute_cell(cell, target)))
    assert [r["cost"]["input_tokens"] for r in results] == [30, 0]
    for row in results:
        assert row["executed"] is False
        assert row["cost"]["logical_input_tokens"] == 30
        assert row["attempts"][0]["cost"]["logical_output_tokens"] == 9
        assert matrix_cost(row) == rsi_cost(row) == 66


def test_visual_billed_override_keeps_cached_logical_usage():
    original = {"usage": {"input_tokens": 17, "output_tokens": 9},
                "logical_usage": {"input_tokens": 17, "output_tokens": 9},
                "billed_usage": {"input_tokens": 17, "output_tokens": 9}}
    reused = {**original, "billed_usage": {}, "cache_hit": True}
    assert token_cost(original)["input_tokens"] == 17
    assert token_cost(reused)["input_tokens"] == 0
    assert matrix_cost({"cost": token_cost(original)}) == matrix_cost({"cost": token_cost(reused)}) == 53


def test_legacy_cost_fallback_and_explicit_zero_are_distinct():
    assert matrix_cost({"cost": {"input_tokens": 11, "output_tokens": 2, "sim_seconds": .1}}) == 219
    assert rsi_cost({"input_tokens": 11, "output_tokens": 2, "sim_seconds": .1}) == 219
    assert matrix_cost({"cost": {"logical_input_tokens": 0, "logical_output_tokens": 0,
                                 "input_tokens": 100, "output_tokens": 100}}) == 0
    with pytest.raises(ValueError, match="invalid dev cost"):
        rsi_cost({"cost": {"logical_input_tokens": -1}})


def test_cached_expensive_patch_does_not_pass_rsi_cost_gate():
    baseline = [{"item_id": str(index), "task": "fixture", "seed": index,
                 "embodiment": "aloha", "sample_idx": 0, "family": "stacking",
                 "status": "valid", "expert_valid": True, "outcome": "complete_fail",
                 "cost": {"input_tokens": 100, "output_tokens": 0,
                          "logical_input_tokens": 100, "logical_output_tokens": 0}}
                for index in range(240)]
    proposed = copy.deepcopy(baseline)
    for row in proposed:
        row["outcome"] = "first_success"
        row["cost"].update(input_tokens=0, logical_input_tokens=200)
    controller = RSIController({}, grader_hash="g", split_hash="s")
    decision = controller.evaluate(Patch("expensive", ("fixture",), {"lessons": ["retry"]}),
        keep_current=controller.spec,
        evaluate=lambda spec: {"rows": proposed if "lessons" in spec else baseline})
    assert decision.cost_ratio == 2
    assert decision.accepted is False


def test_baseline_charges_shared_candidate_logical_tokens_once(tmp_path):
    evaluated = []

    class Executor:
        def __init__(self):
            self.config = {"generation": {}}

        async def generate(self, cell, output, **kwargs):
            return {"program": "fixture", "usage": {"input_tokens": 0, "output_tokens": 0},
                    "logical_usage": {"input_tokens": 30, "output_tokens": 9}}

        async def execute_cell(self, cell, output):
            candidate = cell["options"]["candidate"]
            evaluated.append(token_cost(candidate))
            return {"backend": "fake", "status": "valid", "result": "first_success",
                    "verdict": {"hb_strict": "success", "rt_native": "success"}}

    report = asyncio.run(run_native_baseline(Executor(), tmp_path, tasks=("fixture",),
        variants=("Vanilla",), seeds=(0, 1), max_rounds=1, backend="fake", bootstrap_samples=20))
    assert len(evaluated) == 2
    assert all(row["input_tokens"] == row["logical_input_tokens"] == 0 for row in evaluated)
    assert report["total_billed_usage"] == {"input_tokens": 0, "output_tokens": 0}
    assert report["total_logical_usage"] == {"input_tokens": 30, "output_tokens": 9}
