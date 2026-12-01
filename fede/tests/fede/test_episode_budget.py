from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from fede.cap_generation.generator import CandidateGenerator
from fede.episode_budget import (
    ACTIVE_BUDGET,
    BudgetAccountingError,
    EpisodeBudget,
    EpisodeBudgetExhausted,
    EpisodeProvider,
    simulation_reserve,
)
from fede.evaluation.campaign import (
    CampaignRunner,
    fingerprint,
    group_options,
    validate_budget_stop,
)
from fede.execution import NativeExecutor
from fede.providers.base import GenerationRequest, GenerationResponse

PROGRAM = 'PROGRAM = {"schema": "fede.program.v1"}\ndef block_01_wait(self):\n    self.delay(1)\n'


def test_cache_hits_consume_policy_budget_and_rejection_precedes_dispatch():
    calls = []

    class Cached:
        def generate(self, request):
            calls.append(request)
            return GenerationResponse(PROGRAM, usage={"input_tokens": 3900, "output_tokens": 100}, cache_hit=True)

    budget = EpisodeBudget({"execution": {"episode_max_tokens": 8000}})
    provider = EpisodeProvider(Cached(), budget)
    request = GenerationRequest(messages=({"content": "hello"},), max_output_tokens=100)
    assert provider.generate(request).cache_hit
    with pytest.raises(EpisodeBudgetExhausted):
        provider.generate(request)
    assert len(calls) == 1
    assert budget.report()["used"]["tokens"] == 4000
    assert budget.report()["unsettled_reservations"]["tokens"] == 0


def test_failed_dispatch_keeps_reservation_and_missing_usage_is_not_free():
    class Broken:
        def generate(self, request):
            raise TimeoutError("remote completion unknown")

    budget = EpisodeBudget({})
    with pytest.raises(TimeoutError):
        EpisodeProvider(Broken(), budget).generate(GenerationRequest(max_output_tokens=100))
    assert budget.report()["unsettled_reservations"]["tokens"] > 100
    with pytest.raises(BudgetAccountingError):
        budget.charge_tokens({})


def test_gate_budget_exhaustion_keeps_last_real_rejected_candidate():
    class Provider:
        def generate(self, request):
            return GenerationResponse("import os\n", usage={"input_tokens": 4000, "output_tokens": 2})

    budget = EpisodeBudget({"execution": {"episode_max_tokens": 8000}})
    candidate = CandidateGenerator(EpisodeProvider(Provider(), budget), max_gate_repairs=2).generate(
        "wait", max_output_tokens=100)
    assert not candidate.gate.ok
    assert candidate.logical_usage["calls"] == 1
    assert budget.report()["stopped"]


def test_simulation_reserve_includes_prefix_holds_and_feedback():
    assert simulation_reserve({"max_ticks": 100}, sustain_checks=50, parent_ticks=40,
                              feedback_replays=2) == 860
    budget = EpisodeBudget({"execution": {"episode_max_sim_ticks": 860}})
    ticket = budget.reserve("sim_ticks", 860, "branch")
    with pytest.raises(EpisodeBudgetExhausted):
        budget.reserve("sim_ticks", 1, "another branch")
    budget.settle(ticket, 120)
    assert budget.report()["used"]["sim_ticks"] == 120
    with pytest.raises(BudgetAccountingError):
        budget.settle(ticket, 120)


class Session:
    def __init__(self):
        self.calls = []
        self.verdict = {"hb_strict": "fail", "rt_native": "fail"}

    @asynccontextmanager
    async def factory(self):
        yield self

    async def start_episode(self, spec):
        self.calls.append("setup")
        return {"status": "valid", "actor_registry": []}

    async def close_episode(self):
        pass

    async def run_attempt(self, request):
        self.calls.append("run")
        stream = Path(request["out_dir"]) / "stream.npz"
        stream.write_bytes(b"protocol fixture, not native evidence")
        return {"attempt_id": request["attempt_id"], "status": "valid", "ticks": 10,
                "stream_ref": str(stream), "state_digest": "fixture", "verdict": self.verdict,
                "settle": {"recorded": True}, "failure": {"type": "grasp_miss", "recoverable": True}}

    async def replay(self, request):
        self.calls.append("replay")
        return {"status": "valid", "ticks": 10, "digest_match": True, "verdict": self.verdict}


@pytest.mark.parametrize("group", ["A_k", "B", "B_prime", "D"])
def test_matched_caps_stop_extra_attempts_without_changing_actual_failure(tmp_path, group):
    config = {"backend": {"name": "robotwin2"}, "generation": {"provider": "test"},
              "execution": {"max_ticks_per_attempt": 15, "episode_max_sim_ticks": 549},
              "grader": {"sustain_checks": 50}}
    session = Session()
    executor = NativeExecutor(config, output=tmp_path, session_factory=session.factory)
    options = group_options(group, generator_spec={"model": "test"})
    options.update(candidate={"program": PROGRAM, "usage": {}}, feedback=["F0", "F2"])
    cell = {"group": group, "task": "task", "seed": 0, "options": options, "split": "diagnostic"}
    row = asyncio.run(executor.execute_cell(cell, tmp_path))
    assert row["status"] == "valid" and row["execution_complete"] is True
    assert row["outcome"] == "complete_fail" and row["success"] is False
    assert len(row["attempts"]) == 1 and session.calls.count("run") == 1
    assert row["episode_budget"]["stopped"] is True
    assert row["episode_budget"]["used"]["sim_ticks"] == 20
    assert row["cost"]["sim_seconds"] == 20 / 250
    assert ACTIVE_BUDGET.get() is None


def test_budget_too_small_for_any_execution_does_not_fabricate_valid_failure(tmp_path):
    session = Session()
    config = {"backend": {"name": "robotwin2"}, "generation": {"provider": "test"},
              "execution": {"episode_max_sim_ticks": 1}}
    executor = NativeExecutor(config, output=tmp_path, session_factory=session.factory)
    row = asyncio.run(executor.execute_cell({"group": "B", "task": "task", "seed": 0,
        "options": {"candidate": {"program": PROGRAM}}}, tmp_path))
    assert row["status"] == "budget_exhausted"
    assert row["attempts"] == [] and row["executed"] is False and row["outcome"] == "complete_fail"
    assert session.calls == [] and "verdict" not in row


def test_actual_generation_cache_and_repair_context_share_one_episode_cap(tmp_path, monkeypatch):
    calls = []

    class Provider:
        def generate(self, request):
            calls.append(request)
            return GenerationResponse(PROGRAM, usage={"input_tokens": 3500, "output_tokens": 500}, cache_hit=True)

    monkeypatch.setattr("fede.execution.public_instruction", lambda *args: "Wait")
    config = {"backend": {"name": "robotwin2", "root": "/unused"},
              "generation": {"provider": "test", "max_output_tokens": 1000},
              "execution": {"max_ticks_per_attempt": 15, "episode_max_tokens": 11000}}
    executor = NativeExecutor(config, output=tmp_path, provider=Provider(), session_factory=Session().factory)
    cell = {"group": "A_k", "task": "task", "seed": 0, "options": group_options("A_k"), "split": "diagnostic"}
    row = asyncio.run(executor.execute_cell(cell, tmp_path))
    assert row["episode_budget"]["stopped"]
    assert len(calls) == len(row["attempts"]) == 1
    assert row["status"] == "valid" and row["cost"]["input_tokens"] == 0
    assert row["cost"]["logical_input_tokens"] == 3500
    assert row["episode_budget"]["used"]["tokens"] == 4000


def test_image_reservation_uses_request_input_bound_not_base64_bytes():
    class Provider:
        def generate(self, request):
            return GenerationResponse(PROGRAM, usage={"input_tokens": 500, "output_tokens": 50})

    budget = EpisodeBudget({"execution": {"episode_max_tokens": 20000,
        "episode_image_input_token_bound": 12000}})
    request = GenerationRequest(messages=({"content": [
        {"type": "text", "text": "visible goal"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 2_000_000}}]},),
        max_output_tokens=100)
    EpisodeProvider(Provider(), budget).generate(request)
    assert budget.events[0]["amount"] == 12100 and budget.used["tokens"] == 550


def test_policy_budget_stop_is_complete_and_stays_in_paired_denominator(tmp_path):
    budget = EpisodeBudget({"execution": {"episode_max_sim_ticks": 1}})
    with pytest.raises(EpisodeBudgetExhausted):
        budget.reserve("sim_ticks", 2, "initial attempt")
    stopped = {"status": "budget_exhausted", "executed": False, "success": False,
               "execution_complete": True, "attempts": [], "outcome": "complete_fail",
               "episode_budget": budget.report()}
    cells = []
    for group in ("E0", "A_k", "D"):
        cell = {"group": group, "task": "task", "seed": 0, "item_id": "slot0",
                "split": "dev", "embodiment": "test", "sample_idx": 0}
        cells.append({**cell, "cell_id": fingerprint(cell)})

    async def execute(cell, directory):
        if cell["group"] == "E0":
            return {"backend": "fake", "status": "valid", "success": True,
                    "outcome": "first_success", "verdict": {"hb_strict": "success"}}
        return {**stopped, "backend": "fake", "group": cell["group"]}

    with CampaignRunner(tmp_path, cells, frozen={}, backend="fake") as runner:
        report = asyncio.run(runner.run(execute))
    assert report["status"] == "complete"
    assert report["D_minus_A_k"]["dev"]["n"] == 1
    assert report["groups"]["dev/D"]["n"] == 1
    assert report["groups"]["dev/D"]["metrics"]["ultimate_success_rate"]["micro"] == 0
    assert report["groups"]["dev/D"]["metrics"]["replay_digest_rate"]["n"] == 0
    assert report["policy_budget_stops"] == 2 and report["terminal_exclusions"] == 0
    with CampaignRunner(tmp_path, cells, frozen={}, backend="fake", resume=True) as runner:
        assert len(runner.rows()) == 3
    with pytest.raises(ValueError, match="invalid nonexecuted"):
        validate_budget_stop({**stopped, "group": "D", "success": True})


def test_f3_budget_stop_keeps_already_rendered_ticks_without_fake_child(tmp_path, monkeypatch):
    class Visual:
        def __init__(self, *args, **kwargs):
            pass

        async def __call__(self, *args):
            try:
                ACTIVE_BUDGET.get().reserve("tokens", 1_000_001, "visual request")
            except EpisodeBudgetExhausted as exc:
                exc.render_ticks = 10
                raise

    monkeypatch.setattr("fede.generation.visual_feedback.VisualFeedback", Visual)
    monkeypatch.setattr("fede.execution.public_instruction", lambda *args: "Wait")
    config = {"backend": {"name": "robotwin2", "root": "/unused"}, "generation": {"provider": "test"},
              "execution": {"max_ticks_per_attempt": 15}}
    options = group_options("B")
    options.update(candidate={"program": PROGRAM}, feedback=["F0", "F3"])
    row = asyncio.run(NativeExecutor(config, output=tmp_path, session_factory=Session().factory).execute_cell(
        {"group": "B", "task": "task", "seed": 0, "options": options}, tmp_path))
    assert row["status"] == "valid" and len(row["attempts"]) == 1
    assert row["episode_budget"]["used"]["sim_ticks"] == 30
    assert row["cost"]["sim_seconds"] == 30 / 250
    assert row["budget_activity"] == [{"kind": "feedback_before_budget_stop", "ticks": 10}]


def test_unknown_full_path_replay_keeps_reservation_and_invalid_child(tmp_path, monkeypatch):
    recoveries = []

    async def recover(*args, **kwargs):
        recoveries.append(True)
        return {"status": "restore_failed", "reason": "full_path_replay_failed",
                "checkpoint": {"tick": 10}, "endpoint": {"recovery": {"status": "valid", "ticks": 5}},
                "replay": {"status": "infra_error", "reason": "worker disconnected"}}

    async def generate(*args, **kwargs):
        return {"program": PROGRAM, "gate": {"ok": True}, "usage": {}}

    monkeypatch.setattr("fede.recovery.native.recover_attempt", recover)
    config = {"backend": {"name": "robotwin2"}, "generation": {"provider": "test"},
              "execution": {"max_ticks_per_attempt": 15, "episode_max_sim_ticks": 1100}}
    options = group_options("B")
    options.update(candidate={"program": PROGRAM}, feedback=["F0", "F2"])
    executor = NativeExecutor(config, output=tmp_path, session_factory=Session().factory)
    executor.generate = generate
    row = asyncio.run(executor.execute_cell({"group": "B", "task": "task", "seed": 0,
                                             "options": options}, tmp_path))
    assert len(recoveries) == 1 and len(row["attempts"]) == 2
    assert row["attempts"][1]["status"] == "restore_failed"
    assert row["execution_complete"] is False
    assert row["episode_budget"]["used"]["sim_ticks"] == 20
    assert row["episode_budget"]["unsettled_reservations"]["sim_ticks"] == 550


def test_episode_contexts_do_not_share_token_allowances():
    async def run(amount):
        budget = EpisodeBudget({})
        token = ACTIVE_BUDGET.set(budget)
        try:
            await asyncio.sleep(0)
            await asyncio.to_thread(ACTIVE_BUDGET.get().charge_tokens,
                                   {"input_tokens": amount, "output_tokens": 1})
            return budget.used["tokens"]
        finally:
            ACTIVE_BUDGET.reset(token)

    async def together():
        return await asyncio.gather(run(10), run(100))

    assert asyncio.run(together()) == [11, 101]
    assert ACTIVE_BUDGET.get() is None


def test_matched_group_cannot_bypass_sim_budget_with_blockwise(tmp_path):
    executor = NativeExecutor({"backend": {"name": "robotwin2"}}, output=tmp_path)
    with pytest.raises(ValueError, match="blockwise supports group A"):
        asyncio.run(executor.execute_cell({"group": "B", "split": "diagnostic",
            "options": {"generation_mode": "blockwise", "recovery": False}}, tmp_path))


def test_rsi_budget_stop_is_policy_failure_not_invalid_dev_row():
    from fede.rsi.controller import Patch, RSIController

    budget = EpisodeBudget({"execution": {"episode_max_sim_ticks": 1}})
    with pytest.raises(EpisodeBudgetExhausted):
        budget.reserve("sim_ticks", 2, "initial attempt")
    baseline = {"item_id": "one", "task": "task", "seed": 0, "embodiment": "robot", "sample_idx": 0,
                "family": "placing", "status": "valid", "expert_valid": True,
                "outcome": "complete_fail", "cost": {"input_tokens": 1}}
    stopped = {**baseline, "group": "D", "status": "budget_exhausted", "executed": False,
               "success": False, "execution_complete": True, "attempts": [], "episode_budget": budget.report()}
    controller = RSIController({}, grader_hash="g", split_hash="s")
    patch = Patch("budget", ("x",), {"lessons": ["retry the grasp"]})
    decision = controller.evaluate(patch, keep_current=controller.spec,
        evaluate=lambda spec: {"rows": [stopped if "lessons" in spec else baseline]})
    assert decision.paired_items == 1 and "fewer than 240" in decision.reason
