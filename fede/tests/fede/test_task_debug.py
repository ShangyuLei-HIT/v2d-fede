"""Invariant tests only: these fixtures are not benchmark success evidence."""
from __future__ import annotations

import json
from dataclasses import FrozenInstanceError

import pytest

from fede.rsi.task_debug import TaskDebugProtocol, TaskDebugSession


def session(tmp_path, **kwargs):
    return TaskDebugSession(tmp_path, TaskDebugProtocol("nut_assembly", **kwargs))


def complete(run, revision, successes, partition="train"):
    return [run.record_episode(revision.revision_id, seed, partition,
                               success=seed in successes)
            for seed in getattr(run.protocol, partition + "_seeds")]


def test_revision_lineage_and_reset_roots_survive_resume(tmp_path):
    run = session(tmp_path)
    first = run.add_revision("pick()", {"cause": "initial policy"})
    second = run.add_revision("pick(); lift()", {"cause": "missing lift"})
    assert second.parent_revision_id == first.revision_id
    with pytest.raises(FrozenInstanceError):
        second.source = "changed"
    leaked = second.hypothesis
    leaked["cause"] = "mutated"
    assert second.hypothesis["cause"] == "missing lift"
    a = run.record_episode(first.revision_id, 101, success=False)
    b = run.record_episode(second.revision_id, 101, success=True)
    assert a["physical_episode_id"] != b["physical_episode_id"]
    assert a["parent_attempt_id"] is b["parent_attempt_id"] is None
    assert b["outcome"] == "first_success"
    with pytest.raises(ValueError, match="new physical root"):
        run.record_episode(second.revision_id, 102, success=True,
                           parent_attempt_id=a["attempt_id"])
    resumed = session(tmp_path)
    assert resumed.latest_revision_id == second.revision_id
    assert resumed.episodes == run.episodes


def test_complete_common_seed_gate_protects_prior_success(tmp_path):
    run = session(tmp_path)
    first = run.add_revision("initial()", "initial")
    run.record_episode(first.revision_id, 101, success=True)
    assert run.consider_revision(first.revision_id)["status"] == "inconclusive"
    for seed in range(102, 126):
        run.record_episode(first.revision_id, seed, success=False)
    assert run.consider_revision(first.revision_id)["accepted"]
    next_revision = run.add_revision("new()", "hypothesis")
    complete(run, next_revision, {102, 103})
    result = run.consider_revision(next_revision.revision_id)
    assert not result["accepted"] and result["regression_seeds"] == [101]
    assert run.best_validated_revision_id == first.revision_id
    improved = run.add_revision("improved()", "preserve previous grasp")
    complete(run, improved, {101, 102})
    assert run.consider_revision(improved.revision_id)["accepted"]
    with pytest.raises(ValueError, match="all frozen"):
        run.consider_revision(improved.revision_id, seeds=[101, 102])


def test_infrastructure_and_success_retry_cannot_manufacture_evidence(tmp_path):
    run = session(tmp_path)
    revision = run.add_revision("initial()", "initial")
    complete(run, revision, set(range(102, 126)))
    run.record_episode(revision.revision_id, 101, success=True)
    # The failed first complete trial is retained even after a successful retry.
    assert run.consider_revision(revision.revision_id)["successes"] == 24
    candidate = run.add_revision("new()", "fix")
    for seed in range(101, 126):
        run.record_episode(candidate.revision_id, seed, success=True,
                           execution_complete=seed != 125)
    decision = run.consider_revision(candidate.revision_id)
    assert decision["status"] == "inconclusive" and decision["missing_seeds"] == [125]


def test_holdout_seal_excludes_selection_feedback_and_freezes_learning(tmp_path):
    run = session(tmp_path)
    revision = run.add_revision("initial()", "initial")
    complete(run, revision, {101})
    run.consider_revision(revision.revision_id)
    with pytest.raises(ValueError, match="complete training and selection"):
        run.seal_holdout()
    complete(run, revision, {126}, partition="selection")
    assert {r["partition"] for r in run.feedback_context()["episodes"]} == {"train"}
    with pytest.raises(ValueError, match="test/holdout"):
        run.record_episode(revision.revision_id, 1, "test", success=True)
    seal = run.seal_holdout()
    assert seal["test_feedback_allowed"] is False
    assert session(tmp_path).seal_holdout() == seal
    for operation in (lambda: run.add_revision("new()", "fix"), run.feedback_context,
                      lambda: run.charge_budget("provider_calls", 1)):
        with pytest.raises(ValueError, match="sealed"):
            operation()


def test_task_local_skill_requires_independent_program_and_evidence(tmp_path):
    run = session(tmp_path)
    author = run.add_revision("author()", "initial")
    skill = run.register_skill("lift", kind="generation", procedure="Lift before translation",
                              source_revision_id=author.revision_id)
    independent = run.add_revision("independent()", "uses only Skill and public API")
    episodes = [run.record_episode(independent.revision_id, seed, success=True,
                purpose="skill_verification", evidence={"independent_session_id": "verifier-1",
                                                        "skill_id": "lift"})
                for seed in range(101, 106)]
    with pytest.raises(ValueError, match="without author history"):
        run.record_skill_verification("lift", independent_session_id="verifier-1",
                                      episode_ids=[r["episode_id"] for r in episodes],
                                      source_history_visible=True)
    result = run.record_skill_verification("lift", independent_session_id="verifier-1",
                                           episode_ids=[r["episode_id"] for r in episodes])
    assert result["status"] == "task_local_verified"
    assert not result["shared_verified"] and not skill["shared_verified"]
    assert run.feedback_context()["skills"][0]["status"] == "under_test"


def test_budget_protocol_and_immutable_artifacts_fail_closed(tmp_path):
    run = session(tmp_path, max_provider_calls=1)
    run.charge_budget("provider_calls", 1)
    with pytest.raises(ValueError, match="budget exhausted"):
        run.charge_budget("provider_calls", 1)
    with pytest.raises(ValueError, match="nonnegative"):
        run.charge_budget("input_tokens", -1)
    with pytest.raises(ValueError, match="frozen"):
        session(tmp_path, max_provider_calls=2)
    revision = run.add_revision("initial()", "initial")
    path = tmp_path / "revisions" / (revision.revision_id + ".json")
    row = json.loads(path.read_text())
    row["source"] = "tampered()"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="immutable"):
        session(tmp_path, max_provider_calls=1)
    with pytest.raises(ValueError, match="frozen Robosuite"):
        TaskDebugProtocol("task", train_seeds=(101,))


def test_state_collision_preserves_trials_but_invalidates_cross_partition_evidence(tmp_path):
    run = session(tmp_path / "one")
    assert session(tmp_path / "two").session_id != run.session_id
    revision = run.add_revision("initial()", "initial")
    for seed in range(101, 126):
        run.record_episode(revision.revision_id, seed, success=True,
                           initial_state_hash=f"state-{seed}")
    assert run.consider_revision(revision.revision_id)["accepted"]
    # Same physical state across revisions in one partition is a paired test.
    run.record_episode(revision.revision_id, 101, success=True, initial_state_hash="state-101")
    collision = run.record_episode(revision.revision_id, 126, "selection", success=True,
                                   initial_state_hash="state-101")
    assert collision["initial_state_collision"]
    assert len(run.episodes) == 27
    assert run.consider_revision(revision.revision_id)["status"] == "inconclusive"
    assert run.selection_scores()[0]["evaluated"] == 0


def test_selection_skill_verification_does_not_enter_training_feedback(tmp_path):
    run = session(tmp_path)
    author = run.add_revision("author()", "initial")
    run.register_skill("lift", kind="debug", procedure="Inspect vertical clearance",
                       source_revision_id=author.revision_id)
    independent = run.add_revision("verifier()", "fresh session")
    rows = [run.record_episode(independent.revision_id, seed, "selection", success=True,
            purpose="skill_verification", evidence={"independent_session_id": "fresh",
                                                     "skill_id": "lift"})
            for seed in range(126, 131)]
    result = run.record_skill_verification("lift", independent_session_id="fresh",
                                           episode_ids=[r["episode_id"] for r in rows])
    assert result["status"] == "task_local_verified"
    assert not run.feedback_context()["skill_verifications"]
    assert not run.feedback_context()["episodes"]


def test_equal_training_score_can_improve_selection_without_feedback_leak(tmp_path):
    run = session(tmp_path)
    first = run.add_revision("first()", "initial")
    complete(run, first, set(range(101, 126)))
    assert run.consider_revision(first.revision_id)["accepted"]
    complete(run, first, {126}, partition="selection")
    assert run.select_revision(first.revision_id)["accepted"]
    candidate = run.add_revision("candidate()", "more robust geometry")
    complete(run, candidate, set(range(101, 126)))
    train = run.consider_revision(candidate.revision_id)
    assert train["eligible_for_selection"] and not train["accepted"]
    assert run.best_validated_revision_id == first.revision_id
    assert run.select_revision(candidate.revision_id)["status"] == "inconclusive"
    complete(run, candidate, {126, 127}, partition="selection")
    assert run.select_revision(candidate.revision_id)["accepted"]
    assert run.best_validated_revision_id == candidate.revision_id
    assert "selection_decisions" not in run.feedback_context()
    tie = run.add_revision("tie()", "alternative")
    complete(run, tie, set(range(101, 126)))
    run.consider_revision(tie.revision_id)
    complete(run, tie, {126, 127}, partition="selection")
    assert not run.select_revision(tie.revision_id)["accepted"]
    assert run.best_validated_revision_id == candidate.revision_id
    assert run.seal_holdout()["revision_id"] == candidate.revision_id


def test_episode_and_costs_are_atomic_idempotent_and_conflict_checked(tmp_path, monkeypatch):
    run = session(tmp_path)
    revision = run.add_revision("initial()", "initial")
    arguments = {"revision_id": revision.revision_id, "seed": 101, "success": True,
                 "physical_episode_id": "physical-stable-1", "costs": {"sim_steps": 7, "wall_seconds": 0.5}}
    saved = run._save
    monkeypatch.setattr(run, "_save", lambda: (_ for _ in ()).throw(RuntimeError("interrupted state write")))
    with pytest.raises(RuntimeError, match="interrupted"):
        run.record_episode(**arguments)
    assert run.budget["episodes"] == run.budget["sim_steps"] == 0
    monkeypatch.setattr(run, "_save", saved)
    first = run.record_episode(**arguments)
    resumed = session(tmp_path)
    assert resumed.record_episode(**arguments) == first
    assert resumed.budget["episodes"] == 1 and resumed.budget["sim_steps"] == 7
    assert resumed.budget["wall_seconds"] == 0.5
    with pytest.raises(ValueError, match="conflicting"):
        resumed.record_episode(**{**arguments, "success": False})
    with pytest.raises(ValueError, match="budget exhausted"):
        resumed.record_episode(revision.revision_id, 102, success=True,
                               costs={"sim_steps": run.protocol.max_sim_steps})
    assert len(resumed.episodes) == 1


def test_cost_settlement_is_atomic_idempotent_and_preserves_real_overrun(tmp_path, monkeypatch):
    run = session(tmp_path, max_input_tokens=10)
    # Compatibility with sessions persisted before settlements were introduced.
    run._state.pop("cost_settlements")
    run._save()
    run = session(tmp_path, max_input_tokens=10)
    costs = {"input_tokens": 12, "output_tokens": 3, "wall_seconds": 0.25}
    saved = run._save
    monkeypatch.setattr(run, "_save", lambda: (_ for _ in ()).throw(RuntimeError("interrupted settlement")))
    with pytest.raises(RuntimeError, match="interrupted"):
        run.settle_costs("provider-response-1", costs)
    assert run.budget["input_tokens"] == run.budget["output_tokens"] == 0
    monkeypatch.setattr(run, "_save", saved)
    receipt = run.settle_costs("provider-response-1", costs)
    assert receipt["over_budget"] and receipt["exceeded"] == ["input_tokens"]
    assert run.budget["input_tokens"] == 12 and run.remaining_budget("input_tokens") == -2
    resumed = session(tmp_path, max_input_tokens=10)
    assert resumed.settle_costs("provider-response-1", costs) == receipt
    assert resumed.budget["input_tokens"] == 12
    with pytest.raises(ValueError, match="conflicting"):
        resumed.settle_costs("provider-response-1", {**costs, "input_tokens": 13})
    with pytest.raises(ValueError, match="budget exhausted"):
        resumed.charge_budget("input_tokens", 1)
    with pytest.raises(ValueError, match="nonnegative"):
        resumed.settle_costs("invalid", {"wall_seconds": float("nan")})
