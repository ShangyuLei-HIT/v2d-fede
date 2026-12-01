from __future__ import annotations

from tools.fede.aspire_data_engine import (
    diagnose,
    apply_skill_updates,
    mine_skills,
    outcome,
    parse_program,
    official_yaml_block,
    task_outcome_counts,
)


def test_parse_program_json_and_fence():
    assert parse_program('{"program":"print(1)"}') == "print(1)"
    assert parse_program("```python\nprint(2)\n```") == "print(2)"


def test_cap_uses_pinned_official_task_and_multiturn_prompts():
    task_prompt = official_yaml_block("prompt")
    multi_turn_prompt = official_yaml_block("multi_turn_prompt")
    assert "z-value of hammer must be between 0.15 and 0.20" in task_prompt
    assert "REGENERATE" in multi_turn_prompt and "FINISH" in multi_turn_prompt
    assert "api_servers" not in multi_turn_prompt


def test_diagnosis_and_outcome_keep_recovery_ontology():
    result = {"native_success": False, "execution_complete": True,
              "infrastructure_failure": False, "steps_executed": 12,
              "error": {"message": "grasp retention lost"}}
    feedback = {"calls": [{"tool": "close_gripper_arm0"}]}
    row = diagnose(result, feedback)
    assert row["failure_type"] == "grasp_or_retention"
    assert outcome(result, recovery=False) == "complete_fail"
    assert outcome(result, recovery=True) == "correction_still_fail"


def test_skill_mining_uses_fixed_families_and_under_test_status():
    rows = [{"attempt_id": "a1", "public_tools": ["get_observation", "close_gripper_arm0"],
             "diagnosis": {"failure_type": "grasp_or_retention"}}]
    skills = mine_skills(rows)
    assert {row["family"] for row in skills} == {"Observe/Acquire", "Contact/Hold/Release"}
    assert all(row["status"] == "under_test" for row in skills)
    assert all(row["source_attempt_ids"] == ["a1"] for row in skills)


def test_infrastructure_is_excluded_from_task_metrics_and_skills():
    rows = [
        {"attempt_id": "ok", "outcome": "complete_fail", "execution_complete": True,
         "infrastructure_failure": False, "public_tools": ["get_observation"],
         "diagnosis": {"failure_type": "task_predicate"}},
        {"attempt_id": "infra", "outcome": "complete_fail", "execution_complete": False,
         "infrastructure_failure": True, "public_tools": ["get_observation"],
         "diagnosis": {"failure_type": "infrastructure"}},
    ]
    counts, infra = task_outcome_counts(rows)
    assert counts == {"complete_fail": 1}
    assert infra == 1
    assert [s["source_attempt_ids"] for s in mine_skills(rows)] == [["ok"]]


def test_rsi_updates_are_versioned_and_remain_under_test():
    base = [{"skill_id": "aspire_observe_acquire", "version": 1,
             "family": "Observe/Acquire", "status": "under_test",
             "rsi_history": []}]
    result = apply_skill_updates(
        [{**base[0], "observed_tools": ["get_observation"]}],
        [{"skill_id": "aspire_observe_acquire", "version": 2,
          "status": "under_test", "update": "fresh observation gate"},
         {"skill_id": "recovery.budget", "version": 1,
          "status": "under_test", "update": "one retry"}],
        base, ["a1"],
    )
    by_id = {row["skill_id"]: row for row in result}
    assert by_id["aspire_observe_acquire"]["version"] == 2
    assert by_id["aspire_observe_acquire"]["status"] == "under_test"
    assert by_id["aspire_observe_acquire"]["rsi_history"][0]["source_attempt_ids"] == ["a1"]
    assert by_id["recovery.budget"]["family"] == "Recovery"
