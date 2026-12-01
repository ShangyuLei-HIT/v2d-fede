from __future__ import annotations

import pytest

from fede.eal.comparison_outcomes import comparison_summary, grade_target_set


def evidence(target, success=True, **updates):
    return {"target_id": target, "status": "valid", "task_success": success,
            "native_execution": {"executed": True}, "evidence_ref": "native/receipt.json",
            "final_state_id": "final_2000", **updates}


def test_long_task_requires_every_frozen_target_at_same_final_boundary():
    result = grade_target_set(["a", "b", "c"], [evidence("a"), evidence("b"), evidence("c")],
                              final_state_id="final_2000")
    assert result["status"] == "valid" and result["task_success"] is True
    assert result["valid_for_metrics"] and result["progress_fraction"] == 1.0
    stale = grade_target_set(["a", "b"], [evidence("a"), evidence("b", final_state_id="old")],
                             final_state_id="final_2000")
    assert stale["status"] == "infra_error" and stale["task_success"] is None


def test_one_finished_target_cannot_pass_whole_inventory():
    result = grade_target_set(["a", "b", "c"], [evidence("a")])
    assert result["status"] == "incomplete"
    assert result["task_success"] is None and result["valid_for_metrics"] is False
    assert result["missing_target_ids"] == ["b", "c"]
    assert result["progress_fraction"] == pytest.approx(1 / 3)


def test_complete_native_failure_is_kept_distinct_from_missing_evidence():
    result = grade_target_set(["a", "b"], [evidence("a"), evidence("b", False)])
    assert result["status"] == "valid" and result["task_success"] is False
    assert result["valid_for_metrics"] and result["failed_target_ids"] == ["b"]


@pytest.mark.parametrize("update", [
    {"task_success": 1}, {"native_execution": True}, {"native_execution": {"executed": False}},
    {"evidence_ref": ""}, {"status": "infra_error"}, {"status": "unexpected"},
    {"status": {}}, {"native_validation": "failed"},
])
def test_malformed_or_non_native_success_never_enters_metrics(update):
    result = grade_target_set(["a"], [evidence("a", **update)])
    assert result["status"] == "infra_error"
    assert result["task_success"] is None and result["valid_for_metrics"] is False


@pytest.mark.parametrize("status", ["pending", "unavailable", "native_validation_pending"])
def test_pending_native_success_claim_stays_inconclusive(status):
    result = grade_target_set(["a"], [evidence("a", status=status)])
    assert result["status"] == "incomplete" and result["task_success"] is None


def test_pending_native_validation_cannot_enter_metrics_even_with_valid_status():
    result = grade_target_set(["a"], [evidence("a", native_validation="pending")])
    assert result["status"] == "incomplete" and result["task_success"] is None


@pytest.mark.parametrize("targets,rows", [
    ([], []), (["a", "a"], []), (["a"], [evidence("b")]),
    (["a"], [evidence("a"), evidence("a")]), (["a"], [{}]),
])
def test_ambiguous_or_unexpected_target_sets_are_rejected(targets, rows):
    with pytest.raises(ValueError):
        grade_target_set(targets, rows)


def test_summary_preserves_campaign_denominator_and_failure_categories():
    rows = []
    for identity, receipt in [
        ("one", grade_target_set(["a"], [evidence("a")])),
        ("two", grade_target_set(["a"], [evidence("a", False)])),
        ("three", grade_target_set(["a"], [])),
        ("four", grade_target_set(["a"], [evidence("a", evidence_ref="")])),
    ]:
        rows.append({"episode_id": identity, **receipt})
    summary = comparison_summary(["one", "two", "three", "four", "five"], rows)
    assert summary["planned_episodes"] == 5 and summary["received_episodes"] == 4
    assert summary["valid_episodes"] == 2 and summary["valid_episode_success_rate"] == .5
    assert summary["planned_episode_success_fraction"] == .2
    assert summary["infrastructure_episodes"] == 1 and summary["incomplete_episodes"] == 1
    assert summary["missing_episode_ids"] == ["five"] and not summary["matrix_complete"]


def test_summary_rejects_duplicate_episode_results_and_foreign_episodes():
    row = {"episode_id": "one", **grade_target_set(["a"], [evidence("a")])}
    with pytest.raises(ValueError, match="duplicate"):
        comparison_summary(["one"], [row, row])
    with pytest.raises(ValueError, match="unknown"):
        comparison_summary(["two"], [row])


def test_summary_does_not_accept_success_without_target_result_contract():
    summary = comparison_summary(["one"], [{"episode_id": "one", "status": "valid",
                                           "task_success": True}])
    assert summary["valid_episodes"] == 0
    assert summary["valid_episode_success_rate"] is None
    assert summary["infrastructure_episodes"] == 1


def test_summary_rechecks_success_and_target_partition():
    row = {"episode_id": "one", **grade_target_set(["a"], [evidence("a", False)])}
    row["task_success"] = True
    summary = comparison_summary(["one"], [row])
    assert summary["valid_episodes"] == 0 and summary["infrastructure_episodes"] == 1
