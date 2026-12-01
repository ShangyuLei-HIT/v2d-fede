from __future__ import annotations

import asyncio
import copy
import json

import pytest

from fede.providers.fake import FakeProvider
from fede.rsi.campaign import RSICampaign, make_items, native_evaluator
from fede.rsi.cluster import cluster_attempts
from fede.rsi.controller import DevDecision, Patch, RSIController
from fede.rsi.curriculum import curriculum_weights
from fede.rsi.gate import validate_patch
from fede.rsi.proposer import ProviderProposer


def split():
    return {"splits": {"train": ["train_task"], "dev": ["dev_task"], "test": ["secret_task"]},
            "seed_ranges": {"train": [0, 10000], "dev": [30000, 30120], "test": [100000, 100120]},
            "embodiments": ["leftbot", "rightbot"], "families": {"dev_task": "stacking"}}


def rows(n=240, success=False, cost=1):
    return [{"item_id": str(i), "task": "dev", "seed": i, "embodiment": "aloha",
             "sample_idx": 0, "family": "stacking", "status": "valid", "expert_valid": True,
             "outcome": "first_success" if success else "complete_fail", "input_tokens": cost}
            for i in range(n)]


def evaluate(controller, patch, baseline, candidate):
    return controller.evaluate(patch, keep_current=controller.spec,
                               evaluate=lambda spec: {"rows": candidate if "lessons" in spec else baseline})


def test_no_summary_or_underpowered_promotion_and_no_forged_release():
    controller = RSIController({}, grader_hash="g", split_hash="s")
    patch = Patch("summary", ("x",), {"lessons": ["use another arm"]})
    decision = controller.evaluate(patch, keep_current=controller.spec,
                                   evaluate=lambda spec: {"ultimate_success_rate": 1, "cost": 1})
    assert not decision.accepted and "paired dev rows" in decision.reason
    controller = RSIController({}, grader_hash="g", split_hash="s")
    decision = evaluate(controller, patch, rows(239), rows(239, True))
    assert not decision.accepted and decision.paired_items == 239
    with pytest.raises(ValueError, match="unregistered"):
        controller.release(DevDecision("fake", True, "passed"))


def test_promotion_applies_actual_patch_and_rejects_expensive_or_unpaired():
    patch = Patch("good", ("x",), {"lessons": ["use another arm"]})
    controller = RSIController({}, grader_hash="g", split_hash="s")
    decision = evaluate(controller, patch, rows(), rows(success=True))
    assert decision.accepted
    released = controller.release(decision)
    assert released["lessons"] == ["use another arm"]
    assert released["grader_hash"] == "g" and released["split_hash"] == "s"
    controller = RSIController({}, grader_hash="g", split_hash="s")
    assert not evaluate(controller, patch, rows(), rows(success=True, cost=2)).accepted
    controller = RSIController({}, grader_hash="g", split_hash="s")
    mismatched = rows(success=True)
    mismatched[0]["seed"] = 999
    with pytest.raises(ValueError, match="identity mismatch"):
        evaluate(controller, patch, rows(), mismatched)


def test_point_only_failure_reduction_does_not_promote():
    controller = RSIController({}, grader_hash="g", split_hash="s")
    baseline, proposed = rows(), rows()
    proposed[0]["outcome"] = "correction_still_fail"
    decision = evaluate(controller, Patch("tiny", ("x",), {"lessons": ["retry"]}), baseline, proposed)
    assert not decision.accepted
    assert decision.complete_fail_ci95[1] == 0


def test_incomplete_recovery_cannot_promote_even_when_root_is_valid():
    controller = RSIController({}, grader_hash="g", split_hash="s")
    proposed = rows(success=True)
    proposed[0]["execution_complete"] = False
    decision = evaluate(controller, Patch("partial", ("x",), {"lessons": ["retry"]}), rows(), proposed)
    assert not decision.accepted and "inconclusive" in decision.reason


def test_patch_privacy_and_lesson_budget():
    assert validate_patch({"lessons": ["place at [0.1, 0.2, 0.3]"]})
    assert validate_patch({"lessons": ["secret_task"]}, test_tasks=["secret_task"])
    assert validate_patch({"lessons": ["stage_success_tag"]})
    assert validate_patch({"lessons": ["x" * 1501]})
    assert not validate_patch({"lessons": ["take smaller steps and retry"]})
    assert validate_patch({"sampler_params": {"temperature": float("nan")}})


def train_rows():
    return [{"attempt_id": f"at_{i}", "task": "train_task", "seed": i, "split": "train",
             "family": "stacking", "embodiment": "leftbot", "source": "self.grasp_actor(x)",
             "failure": {"type": "grasp_miss", "stage": "grasp", "api": "grasp_actor",
                         "api_call_id": f"different_{i}"}, "outcome": "complete_fail"}
            for i in range(8)]


def test_clusters_use_api_family_code_and_proposer_cannot_use_test_data():
    evidence = train_rows()
    clusters = cluster_attempts(evidence)
    assert len(clusters) == 1 and clusters[0].count == 8
    evidence[0]["family"] = "container"
    assert not cluster_attempts(evidence)
    assert len(cluster_attempts(evidence, include_observations=True)) == 2
    evidence[0]["split"] = "test"
    with pytest.raises(ValueError, match="train evidence"):
        cluster_attempts(evidence)
    context = {"clusters": [clusters[0].as_dict()], "examples": [], "spec": {}, "tabu": []}
    provider = FakeProvider(json.dumps({"patches": [{"patch_id": "p1", "cluster_key": list(clusters[0].key),
                                                    "fields": {"lessons": ["retry another contact"]},
                                                    "evidence_attempt_ids": ["at_0"]}]}))
    proposer = ProviderProposer(provider, model="fake", test_tasks=["secret_task"])
    assert proposer(context)[0].patch_id == "p1"
    assert "secret_task" not in provider.requests[0].prompt


def test_two_rounds_tabu_resume_identity_and_no_leak(tmp_path):
    frozen = split()
    items = make_items(frozen, seed_count=120)
    campaign = RSICampaign(tmp_path, {}, frozen, "grader", items)
    campaign.add_train_evidence(train_rows())
    seen = []
    def propose(context):
        seen.append(copy.deepcopy(context))
        number = len(seen)
        return [Patch(f"patch{number}", tuple(context["clusters"][0]["key"]),
                      {"lessons": [f"retry tactic {number}"]}, ("at_0",))]
    def evaluator(spec, cohort, directory):
        success = "lessons" in spec and spec["lessons"] == ["retry tactic 1"]
        return [{**item, "status": "valid", "expert_valid": True,
                 "outcome": "first_success" if success else "complete_fail",
                 "input_tokens": 10} for item in cohort]
    first = asyncio.run(campaign.run_round(propose, evaluator))
    assert first["selected_patch_id"] == "patch1"
    second = asyncio.run(campaign.run_round(propose, evaluator))
    assert second["selected_patch_id"] is None
    assert (tmp_path / "round-0002/decision.json").exists()
    resumed = RSICampaign(tmp_path, {}, frozen, "grader", items)
    assert resumed.controller.spec["lessons"] == ["retry tactic 1"]
    assert resumed.controller.tabu[0]["patch_id"] == "patch2"
    with pytest.raises(ValueError, match="resume identity"):
        RSICampaign(tmp_path, {"model": "changed"}, frozen, "grader", items)
    with pytest.raises(ValueError, match="train-labelled"):
        resumed.add_train_evidence([{**train_rows()[0], "split": "test"}])
    test_items = make_items(frozen, "test", seed_count=1)
    receipt = asyncio.run(campaign.release(evaluator, test_items, campaign_end=True))
    assert receipt["test_items"] == 2 and len(receipt["crossed_groups"]) == 4
    assert "test.json" not in json.dumps(campaign.proposal_context())
    ledger = [json.loads(line) for line in (tmp_path / "ledger/test_access.jsonl").read_text().splitlines()]
    assert [r["metadata"]["phase"] for r in ledger] == ["started", "finished"]


def test_native_adapter_applies_spec_and_never_assumes_expert_valid(tmp_path):
    class Executor:
        async def execute_cell(self, cell, output):
            if cell["group"] == "E0":
                return {"status": "invalid_expert", "success": False}
            assert cell["generator_config"]["lessons"] == ["alternate contact"]
            return {"status": "valid", "success": True, "cost": {"input_tokens": 1}}
    evaluate_native = native_evaluator(Executor())
    result = asyncio.run(evaluate_native({"lessons": ["alternate contact"]}, [{"item_id": "one"}], tmp_path))
    assert result[0]["outcome"] == "first_success"
    assert result[0]["expert_valid"] is False


def test_interrupted_round_retries_frozen_proposal_without_overwriting_evidence(tmp_path):
    frozen = split()
    items = make_items(frozen, seed_count=120)
    campaign = RSICampaign(tmp_path, {}, frozen, "grader", items)
    campaign.add_train_evidence(train_rows())
    calls = []
    def propose(context):
        calls.append("proposal")
        return [Patch("p", tuple(context["clusters"][0]["key"]), {"lessons": ["retry"]}, ("at_0",))]
    async def crash(spec, cohort, directory):
        calls.append(str(directory))
        raise asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(campaign.run_round(propose, crash))
    original = {p.name: p.read_bytes() for p in (tmp_path / "round-0001").iterdir() if p.is_file()}
    assert json.loads(original["decision.json"])["status"] == "interrupted"
    resumed = RSICampaign(tmp_path, {}, frozen, "grader", items)
    def evaluate_retry(spec, cohort, directory):
        assert "retries/retry-0001" in str(directory)
        calls.append(str(directory))
        return [{**item, "status": "valid", "expert_valid": True,
                 "outcome": "first_success" if "lessons" in spec else "complete_fail",
                 "cost": {"input_tokens": 10}} for item in cohort]
    receipt = asyncio.run(resumed.run_round(propose, evaluate_retry))
    assert calls.count("proposal") == 1
    assert receipt["selected_patch_id"] == "p" and receipt["retry_of"] == "round-0001"
    assert receipt["retry_policy"] == "frozen_proposals_fresh_evaluation"
    assert resumed.round_index == 1
    for name, content in original.items():
        assert (tmp_path / "round-0001" / name).read_bytes() == content


def test_retry_rejects_mutated_proposal_and_changed_train_context(tmp_path):
    frozen = split()
    items = make_items(frozen, seed_count=120)
    campaign = RSICampaign(tmp_path, {}, frozen, "grader", items)
    campaign.add_train_evidence(train_rows())
    def propose(context):
        return [Patch("p", tuple(context["clusters"][0]["key"]), {"lessons": ["retry"]}, ("at_0",))]
    def fail(*args):
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError):
        asyncio.run(campaign.run_round(propose, fail))
    path = tmp_path / "round-0001/proposals.json"
    proposals = json.loads(path.read_text())
    proposals["patches"][0]["fields"]["lessons"] = ["tampered"]
    path.write_text(json.dumps(proposals))
    with pytest.raises(ValueError, match="proposal integrity"):
        asyncio.run(campaign.run_round(propose, fail))
    campaign.add_train_evidence([{**train_rows()[0], "attempt_id": "new_train"}])
    with pytest.raises(ValueError, match="context changed"):
        asyncio.run(campaign.run_round(propose, fail))


def test_curriculum_minimum_and_stalled_task_downweight():
    weights = curriculum_weights({"stalled": 0, "mastered": 1, "learning": 0.5},
                                 previous_zero_tasks=["stalled"], min_share=0.05)
    assert sum(weights.values()) == pytest.approx(1)
    assert min(weights.values()) >= 0.05
    assert weights["learning"] > weights["stalled"]


def test_lesson_lifecycle_requires_evidence_and_candidate_scope():
    from fede.rsi.lessons import Lesson, searchable, transition
    lesson = Lesson("l1", signature="grasp recovery")
    candidate = transition(lesson, "under_test")
    assert not searchable([candidate])
    assert searchable([candidate], candidate=True) == [candidate]
    with pytest.raises(ValueError, match="positive paired"):
        transition(candidate, "verified")
    proven = Lesson("l1", status="under_test", evidence={"dev_ablation": {"ci95": [0.01, 0.1]}})
    verified = transition(proven, "verified")
    assert searchable([verified]) == [verified]
    with pytest.raises(ValueError, match="reason"):
        transition(verified, "retired")


def test_dry_run_never_instantiates_provider_or_simulator(tmp_path, monkeypatch):
    from fede.rsi.campaign import run_campaign
    def forbidden(*args, **kwargs):
        raise AssertionError("must not initialize during planning")
    monkeypatch.setattr("fede.providers.factory.provider_from_config", forbidden)
    monkeypatch.setattr("fede.execution.NativeExecutor", forbidden)
    result = asyncio.run(run_campaign({"generation": {"provider": "fake"}}, tmp_path,
                                     split(), None, dry_run=True, seed_count=120))
    assert result["dev_items"] == 240
    assert result["provider_calls"] == 0 and not result["simulator_started"]
    assert not (tmp_path / "state.json").exists()


def test_run_campaign_rounds_is_total_target_and_seals_completed_evidence(tmp_path, monkeypatch):
    from fede.rsi.campaign import run_campaign
    proposed = []
    def propose(self, context):
        proposed.append(len(proposed) + 1)
        return []
    monkeypatch.setattr(ProviderProposer, "__call__", propose)
    kwargs = {"config": {"generation": {"provider": "fixture"}}, "output": tmp_path,
              "split": split(), "train_rows": [], "provider": FakeProvider(),
              "executor": object(), "seed_count": 1}
    first = asyncio.run(run_campaign(rounds=1, **kwargs))
    assert [r["round"] for r in first["rounds"]] == [1]
    second = asyncio.run(run_campaign(rounds=2, **kwargs))
    assert [r["round"] for r in second["rounds"]] == [1, 2] and proposed == [1, 2]
    again = asyncio.run(run_campaign(rounds=2, **kwargs))
    assert again["rounds"] == second["rounds"] and proposed == [1, 2]
    assert not (tmp_path / "round-0003").exists()
    # A no-proposal fixture is never labelled as completed native evaluation.
    assert again["status"] == "partial" and not again["native_evaluation_completed"]
    (tmp_path / "round-0001/proposals.json").write_text("{}")
    with pytest.raises(ValueError, match="completed RSI round evidence changed"):
        asyncio.run(run_campaign(rounds=2, **kwargs))


def test_release_retires_nonbeneficial_lessons_before_test(tmp_path):
    campaign = RSICampaign(tmp_path, {"lessons": ["unhelpful"]}, split(), "g",
                           make_items(split(), seed_count=120))
    test_specs = []
    def evaluator(spec, items, output):
        if items[0]["split"] == "test":
            test_specs.append(copy.deepcopy(spec))
        return [{**i, "status": "valid", "expert_valid": True, "outcome": "first_success",
                 "input_tokens": 1} for i in items]
    asyncio.run(campaign.release(evaluator, make_items(split(), "test", seed_count=1), campaign_end=True))
    assert test_specs[0]["lessons"] == []
    retirement = json.loads((tmp_path / "releases/release-0000/lesson_retirement.json").read_text())
    assert retirement[0]["retired"] is True


def test_curriculum_allocates_only_train_native_items(tmp_path):
    from fede.rsi.campaign import collect_train
    campaign = RSICampaign(tmp_path, {"curriculum": {"train_task": 1}, "train_items_per_round": 2},
                           split(), "g", make_items(split(), seed_count=120))
    seen = []
    class Executor:
        async def execute_cell(self, cell, output):
            seen.append(cell)
            return {"attempts": [{"outcome": "complete_fail", "failure": {"type": "grasp_miss"}}]}
    asyncio.run(collect_train(campaign, Executor()))
    assert [cell["seed"] for cell in seen] == [0, 1]
    assert all(cell["split"] == "train" and cell["task"] == "train_task" for cell in seen)
    assert len(campaign.train_rows) == 2


def test_native_adapter_requires_matching_generator_attestation(tmp_path):
    class Executor:
        async def execute_cell(self, cell, output):
            if cell["group"] == "E0":
                return {"status": "valid", "success": True}
            return {"backend": "robotwin2", "status": "valid", "success": True,
                    "generator_config_hash": "sha256:wrong"}
    with pytest.raises(ValueError, match="configuration hash mismatch"):
        asyncio.run(native_evaluator(Executor())({"model": "real"}, [{"item_id": "x"}], tmp_path))


def test_proposer_redacts_private_and_heldout_rejection_memory():
    provider = FakeProvider('{"patches": []}')
    proposer = ProviderProposer(provider, model="fake", test_tasks=["secret_task"])
    proposer({"clusters": [], "examples": [{"source": "self.check_success()"}], "spec": {},
              "tabu": [{"reason": "test task leaked: secret_task; grader mutation"}]})
    assert "secret_task" not in provider.requests[0].prompt
    assert "check_success" not in provider.requests[0].prompt
    assert "grader" not in provider.requests[0].prompt


def test_untrusted_exemplar_receipt_is_rejected_without_evaluation(tmp_path):
    campaign = RSICampaign(tmp_path, {}, split(), "g", make_items(split(), seed_count=120))
    campaign.add_train_evidence(train_rows())
    def propose(context):
        return [Patch("forged", tuple(context["clusters"][0]["key"]),
                      {"exemplars": [{"attempt_id": "at_0", "split": "train", "source": "program",
                                      "replay": {"digest_match": True, "verdict_match": True}}]},
                      ("at_0",))]
    def forbidden(*args):
        raise AssertionError("unverified exemplar cannot reach execution")
    receipt = asyncio.run(campaign.run_round(propose, forbidden))
    assert not receipt["decisions"][0]["accepted"]
    assert "trusted replay-valid" in receipt["decisions"][0]["reason"]


def test_frozen_sources_include_task_bytes_and_copy_configuration(tmp_path):
    from fede.rsi.campaign import frozen_sources
    envs = tmp_path / "envs"
    envs.mkdir()
    task = envs / "train_task.py"
    task.write_text("def success(): return True\n")
    config = {"backend": {"root": str(tmp_path)}, "grader": {"sustain_checks": 50}}
    before = frozen_sources(config, split())
    task.write_text("def success(): return False\n")
    assert frozen_sources(config, split()) != before
    config["grader"]["sustain_checks"] = 1
    assert before["grader_config"]["sustain_checks"] == 50


class ResumableNativeFixture:
    """Protocol fixture, not a real simulator result or scientific evidence."""

    def __init__(self, interrupt=None):
        self.backend = {"name": "robotwin2"}
        self.config = {"recovery": {"max_attempts": 3}}
        self.calls = []
        self.interrupt = interrupt

    async def execute_cell(self, cell, output):
        from fede.rsi.controller import _hash
        self.calls.append((cell["group"], cell["item_id"], str(output)))
        (output / "trace.txt").write_text(cell["item_id"])
        if self.interrupt and self.interrupt(cell):
            raise asyncio.CancelledError()
        return {"backend": "robotwin2", "provider": "test_fixture_only", "status": "valid",
                "success": True, "execution_complete": True, "verdict": {"hb_strict": "success"},
                "replay_digest_match": True, "replay_verdict_match": True,
                "generator_config_hash": _hash(cell.get("generator_config", {})),
                "cost": {"input_tokens": 10}}


def test_native_item_resume_skips_completed_expert_and_generated_cells(tmp_path):
    items = make_items(split(), seed_count=1)
    initial = ResumableNativeFixture(lambda cell: cell["group"] == "D" and cell["item_id"] == items[-1]["item_id"])
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(native_evaluator(initial)({"model": "fixture"}, items, tmp_path))
    first_output = next(output for group, item, output in initial.calls if group == "D" and item == items[0]["item_id"])
    from pathlib import Path
    original = (Path(first_output) / "trace.txt").read_bytes()
    resumed = ResumableNativeFixture()
    evaluator = native_evaluator(resumed)
    result = asyncio.run(evaluator({"model": "fixture"}, items, tmp_path))
    assert [(group, item) for group, item, _ in resumed.calls] == [("D", items[-1]["item_id"])]
    assert len(result) == 2 and all(row["expert_valid"] for row in result)
    assert (Path(first_output) / "trace.txt").read_bytes() == original
    resumed.calls.clear()
    assert asyncio.run(evaluator({"model": "fixture"}, items, tmp_path)) == result
    assert resumed.calls == []
    with pytest.raises(ValueError, match="frozen campaign changed"):
        asyncio.run(evaluator({"model": "other"}, items, tmp_path))
    (Path(first_output) / "trace.txt").write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        asyncio.run(evaluator({"model": "fixture"}, items, tmp_path))


def test_native_expert_cache_retains_verified_origin_across_candidates(tmp_path):
    items = make_items(split(), seed_count=1)
    executor = ResumableNativeFixture()
    evaluator = native_evaluator(executor)
    before = asyncio.run(evaluator({"model": "before"}, items, tmp_path / "before"))
    expert_calls = [call for call in executor.calls if call[0] == "E0"]
    executor.calls.clear()
    after = asyncio.run(evaluator({"model": "after"}, items, tmp_path / "after"))
    assert [row["expert_result_hash"] for row in before] == [row["expert_result_hash"] for row in after]
    assert all(group == "D" for group, _, _ in executor.calls)
    from pathlib import Path
    (Path(expert_calls[0][2]) / "trace.txt").write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        asyncio.run(evaluator({"model": "after"}, items, tmp_path / "after"))


def test_release_resumes_sealed_test_items_and_records_every_access(tmp_path):
    frozen = split()
    dev_items = make_items(frozen, seed_count=1)
    test_items = make_items(frozen, "test", seed_count=1)
    campaign = RSICampaign(tmp_path, {}, frozen, "grader", dev_items)
    executor = ResumableNativeFixture(lambda cell: cell["group"] == "D" and cell["item_id"] == test_items[-1]["item_id"])
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(campaign.release(native_evaluator(executor), test_items, campaign_end=True))
    root = tmp_path / "releases/release-0000"
    original = {p.name: p.read_bytes() for p in root.glob("*.json")}
    resumed = RSICampaign(tmp_path, {}, frozen, "grader", dev_items)
    executor = ResumableNativeFixture()
    result = asyncio.run(resumed.release(native_evaluator(executor), test_items, campaign_end=True))
    assert result["status"] == "completed"
    assert result["retry_of"] == "releases/release-0000"
    assert [(group, item) for group, item, _ in executor.calls] == [("D", test_items[-1]["item_id"])]
    for name, content in original.items():
        assert (root / name).read_bytes() == content
    ledger = [json.loads(line) for line in (tmp_path / "ledger/test_access.jsonl").read_text().splitlines()]
    assert [row["metadata"]["phase"] for row in ledger] == ["started", "finished", "started", "finished"]
    assert ledger[1]["result_hash"] == "error" and ledger[-1]["metadata"]["retry_of"]
    with pytest.raises(ValueError, match="release resume identity changed"):
        asyncio.run(resumed.release(native_evaluator(executor), make_items(frozen, "test", seed_count=2), campaign_end=True))


def test_curriculum_collection_resumes_fixed_seed_allocation_without_overwrite(tmp_path):
    from pathlib import Path

    from fede.rsi.campaign import collect_train
    spec = {"curriculum": {"train_task": 1}, "train_items_per_round": 2}
    frozen = split()
    dev = make_items(frozen, seed_count=1)
    campaign = RSICampaign(tmp_path, spec, frozen, "grader", dev)
    class TrainExecutor(ResumableNativeFixture):
        async def execute_cell(self, cell, output):
            result = await super().execute_cell(cell, output)
            (output / "program.py").write_text("PROGRAM = {'intent': 'test fixture'}\n")
            result["attempts"] = [{"status": "valid", "attempt_dir": str(output),
                "outcome": "complete_fail", "failure": {"type": "grasp_miss"},
                "replay": {"digest_match": True, "verdict_match": True}}]
            return result
    first = TrainExecutor(lambda cell: cell["seed"] == 1)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(collect_train(campaign, first))
    allocation_path = tmp_path / "train/allocation-0001.json"
    allocation = allocation_path.read_bytes()
    first_program = Path(first.calls[0][2]) / "program.py"
    source = first_program.read_bytes()
    resumed = RSICampaign(tmp_path, spec, frozen, "grader", dev)
    second = TrainExecutor()
    asyncio.run(collect_train(resumed, second))
    assert len(second.calls) == 1 and ":1:" in second.calls[0][1]
    assert len(resumed.train_rows) == 2
    assert allocation_path.read_bytes() == allocation
    assert first_program.read_bytes() == source
    second.calls.clear()
    asyncio.run(collect_train(resumed, second))
    assert second.calls == [] and len(resumed.train_rows) == 2
