"""Prompt-boundary tests; no model call, robot controller or benchmark execution."""
from __future__ import annotations

import copy
import hashlib
import json

import pytest

from tools.fede.aspire_staged_generation import build_implementation_prompt, build_planner_prompt


def actor_prompt():
    return {"task": "synthetic task", "protocol": "public observations only", "budget": {"max_steps": 10},
            "history": {"revisions": [{"revision_id": "failed", "proposal": {"hypothesis": "BAD_ANCHOR"},
                                        "unverified_model_claims": {"claims": ["BAD_CLAIM"]},
                                        "static_validation": {"passed": False, "error": "public syntax error"}}],
                        "training_results": [{"revision_id": "failed", "attempts": 3, "successes": 0,
                                              "execution_complete": 3}],
                        "previous_development": {"revisions": [{"proposal": "OLD_BAD_ANCHOR"}],
                                                 "training_results": [{"revision_id": "older", "attempts": 3,
                                                                       "successes": 0, "execution_complete": 3}]}},
            "recent_programs": [{"revision_id": "failed", "program": "FAILED_CONTROLLER"}],
            "successful_programs": [],
            "debug_evidence": {"partition": "train", "evidence": [{"evidence_id": "public-1",
                                                                       "stdout": "table_z 123", "outcome": {"native_success": False}}]},
            "attached_camera_frames": [{"path": "public/frame.png", "sha256": "fixture"}],
            "perception_history": [{"root": "old", "backend": "old_perception"}],
            "required_output": {"observed_facts": [], "program": "complete source"}}


def test_planner_is_independent_of_failed_code_and_unverified_model_claims():
    actor = actor_prompt()
    before = copy.deepcopy(actor)
    planner = build_planner_prompt(actor)
    serialized = json.dumps(planner)
    for forbidden in ("BAD_ANCHOR", "BAD_CLAIM", "OLD_BAD_ANCHOR", "FAILED_CONTROLLER", "recent_programs"):
        assert forbidden not in serialized
    assert actor == before
    assert planner["training_summary"]["results"][0]["attempts"] == 3
    assert planner["training_summary"]["results"][1]["revision_id"] == "older"
    assert planner["training_summary"]["static_errors"][0]["static_validation"]["error"] == "public syntax error"
    assert planner["debug_evidence"]["evidence"][0]["stdout"] == "table_z 123"
    assert "not independently measured geometry" in planner["evidence_semantics"]["stdout"]
    assert planner["perception_history"] == actor["perception_history"]


def test_only_explicit_completed_training_success_can_preserve_source():
    actor = actor_prompt()
    actor["successful_programs"] = [
        {"revision_id": "ok", "program": "GENUINE_SUCCESS_SOURCE", "completed_train_successes": 1,
         "completed_train_attempts": 3, "perception": "fixture", "source_path": "public/source.py"},
        {"revision_id": "no", "program": "NO_SUCCESS_SOURCE", "completed_train_successes": 0,
         "completed_train_attempts": 3},
        {"revision_id": "invalid", "program": "IMPOSSIBLE_SUCCESS_SOURCE", "completed_train_successes": 4,
         "completed_train_attempts": 3}]
    planner = build_planner_prompt(actor)
    assert len(planner["successful_programs"]) == 1
    assert planner["successful_programs"][0]["program"] == "GENUINE_SUCCESS_SOURCE"
    assert "NO_SUCCESS_SOURCE" not in json.dumps(planner)
    assert "IMPOSSIBLE_SUCCESS_SOURCE" not in json.dumps(planner)


def test_external_public_review_reaches_both_roles_without_becoming_verified_fact():
    actor = actor_prompt()
    actor["external_public_review"] = {
        "evidence_id": "external-review:fixture", "kind": "external_public_review",
        "epistemic_status": "source arithmetic is an inference, not measured contact",
        "review": {"reconstruction": {"guard_changed": True}, "limitations": ["no physical proof"]}}
    before = copy.deepcopy(actor)
    planner = build_planner_prompt(actor)
    content = json.dumps({"hypothesis": "verify a point-preservation repair", "observed_facts": [
        {"evidence_id": "external-review:fixture", "kind": "inference", "claim": "guard changes"}]})
    implementation = build_implementation_prompt(actor, content, plan_id="review-plan")
    for result in (planner, implementation):
        assert result["external_public_review"] == actor["external_public_review"]
        assert "not logged local variables" in result["evidence_semantics"]["external_public_review"]
    assert implementation["plan_preconditions"]["unknown_evidence_ids"] == []
    assert implementation["plan_preconditions"]["references_semantically_verified"] is False
    assert actor == before


def test_complete_public_plan_remains_unvalidated_and_source_linked():
    content = json.dumps({"hypothesis": "a testable public hypothesis", "measurement_plan": [{"stage": "after action"}],
                          "observed_facts": [{"evidence_id": "public-1", "claim": "measured fixture value"}]})
    implemented = build_implementation_prompt(actor_prompt(), content, plan_id="plan-1", finish_reason="stop",
                                              plan_source_sha256="sha256:source")
    assert implemented["public_plan"]["hypothesis"] == "a testable public hypothesis"
    assert implemented["plan_provenance"]["status"] == "unvalidated_complete_public_plan"
    assert implemented["plan_provenance"]["semantic_or_physical_validation_performed"] is False
    assert implemented["plan_provenance"]["plan_source_sha256"] == "sha256:source"
    assert implemented["plan_preconditions"]["requires_new_plan"] is False
    assert implemented["plan_preconditions"]["unknown_evidence_ids"] == []
    assert "FAILED_CONTROLLER" not in json.dumps(implemented)


@pytest.mark.parametrize("prefix", ["", "```json\n"])
def test_partial_public_json_recovers_complete_fields_without_inventing_tail(prefix):
    content = prefix + '{"hypothesis":"test this observable explanation","falsification":"public failure", "program":"incomplete'
    implemented = build_implementation_prompt(actor_prompt(), content, plan_id="partial", finish_reason="length")
    assert implemented["public_plan"] == {"hypothesis": "test this observable explanation", "falsification": "public failure"}
    assert implemented["plan_provenance"]["status"] == "uncertified_partial_public_content"
    assert implemented["plan_provenance"]["complete_json"] is False
    assert implemented["plan_preconditions"]["requires_new_plan"] is False
    assert "incomplete" not in json.dumps(implemented["public_plan"])


def test_missing_hypothesis_requires_replanning_and_unknown_ids_are_not_certified():
    implemented = build_implementation_prompt(actor_prompt(), '{"observed_facts":[{"evidence_id":"nonexistent"}],"hypothesis":"trun',
                                              plan_id="missing", finish_reason="length")
    assert implemented["plan_preconditions"]["requires_new_plan"] is True
    assert implemented["plan_preconditions"]["unknown_evidence_ids"] == ["nonexistent"]
    assert implemented["plan_preconditions"]["references_semantically_verified"] is False


def test_never_accepts_a_raw_provider_response_or_includes_private_fields():
    with pytest.raises(TypeError, match="public final-content string"):
        build_implementation_prompt(actor_prompt(), {"text": "public", "reasoning_content": "PRIVATE"}, plan_id="bad")
    actor = actor_prompt()
    actor["debug_evidence"]["reasoning_content"] = "PRIVATE_FROM_WRONG_INPUT"
    content = json.dumps({"hypothesis": "public", "program": "UNREQUESTED_PLANNER_CODE",
                          "reasoning_content": "PRIVATE_FROM_WRONG_INPUT"})
    result = build_implementation_prompt(actor, content, plan_id="typed")
    assert "PRIVATE_FROM_WRONG_INPUT" not in json.dumps(result)
    assert "UNREQUESTED_PLANNER_CODE" not in json.dumps(result)
    assert result["plan_provenance"]["unexpected_program_omitted"] is True


def test_output_mutations_do_not_modify_actor_prompt():
    actor = actor_prompt()
    before = copy.deepcopy(actor)
    planner = build_planner_prompt(actor)
    planner["debug_evidence"]["evidence"][0]["stdout"] = "changed"
    planner["training_summary"]["results"][0]["successes"] = 100
    assert actor == before


def test_valid_json_with_length_finish_is_still_uncertified():
    result = build_implementation_prompt(actor_prompt(), '{"hypothesis":"public test"}', plan_id="cut", finish_reason="length")
    assert result["plan_provenance"]["complete_json"] is True
    assert result["plan_provenance"]["status"] == "uncertified_partial_public_content"
    with pytest.raises(ValueError, match="plan_id"):
        build_implementation_prompt(actor_prompt(), '{}', plan_id="")


def repair_target():
    return {"program": "# OLD_UNVERIFIED_CONSTANT\nvalue = 123\n" + "# repair candidate\n" * 400,
            "revision_id": "failed-source", "campaign": "public-training-campaign",
            "source_sha256": "sha256:exact-source", "evidence_ids": ["public-1"],
            "registered_source_sha256": "sha256:registered", "revision_hash": "sha256:revision",
            "registration_sha256": "sha256:registration", "provenance_sha256": "sha256:provenance",
            "source_path": "public/program.py", "selection_reasons": ["latest_training_attempt"],
            "perception": {"backend": "fixture"}, "source_is_measurement_or_positive_example": False,
            "status": "failed_program_for_repair_not_validated_skill",
            "training_summary": {"partition": "train", "completed_train_attempts": 2,
                                 "completed_train_successes": 0, "incomplete_train_attempts": 1},
            "training_receipts": [{"seed": 101, "episode_id": "public-1", "success": False,
                                   "execution_complete": True, "result_sha256": "sha256:result",
                                   "session_record_sha256": "sha256:record", "ledger_sha256": "sha256:ledger"}]}


def test_repair_source_is_full_length_implementation_only_and_not_in_base():
    actor = actor_prompt()
    target = repair_target()
    actor["repair_targets"] = [target]
    before = copy.deepcopy(actor)
    planner = build_planner_prompt(actor)
    implemented = build_implementation_prompt(actor, '{"hypothesis":"new public plan"}', plan_id="repair")
    assert "repair_targets" not in planner
    assert "OLD_UNVERIFIED_CONSTANT" not in json.dumps(planner)
    assert "exact-source" not in json.dumps(planner)
    assert implemented["repair_targets"][0]["program"] == target["program"]
    assert implemented["repair_targets"][0]["program"].endswith("\n")
    assert implemented["repair_targets"][0] == target
    assert implemented["repair_targets"][0]["source_sha256"] == "sha256:exact-source"
    assert set(implemented["required_output"]["repair_changes"][0]) == {
        "source_sha256", "code_location", "change_reason", "planned_condition"}
    assert "duplicate-program guard" in implemented["instructions"]
    assert "not verified measurements" in implemented["evidence_semantics"]["repair_targets"]
    assert actor == before


def test_repair_target_is_deep_copied_with_recursive_private_field_removal():
    actor = actor_prompt()
    actor["repair_targets"] = [repair_target()]
    actor["repair_targets"][0]["reasoning_content"] = "PRIVATE_TOP"
    actor["repair_targets"][0]["training_summary"]["nested"] = [
        {"internal_reasoning": "PRIVATE_NESTED", "public_metric": 2}]
    before = copy.deepcopy(actor)
    result = build_implementation_prompt(actor, '{"hypothesis":"public"}', plan_id="repair")
    assert "PRIVATE_TOP" not in json.dumps(result)
    assert "PRIVATE_NESTED" not in json.dumps(result)
    assert result["repair_targets"][0]["training_summary"]["nested"] == [{"public_metric": 2}]
    result["repair_targets"][0]["training_summary"]["nested"][0]["public_metric"] = 100
    result["repair_targets"][0]["evidence_ids"].append("changed")
    result["repair_targets"][0]["program"] = "changed"
    assert actor == before


def test_repair_candidates_never_enter_successful_programs_or_fabricate_success_metrics():
    actor = actor_prompt()
    actor["repair_targets"] = [repair_target()]
    actor["repair_targets"][0].update({"completed_train_successes": 100, "completed_train_attempts": 100})
    actor["successful_programs"] = [{"program": "REAL_SUCCESS", "revision_id": "actual-success",
                                      "completed_train_successes": 1, "completed_train_attempts": 3}]
    result = build_implementation_prompt(actor, '{"hypothesis":"public"}', plan_id="repair")
    assert [row["revision_id"] for row in result["successful_programs"]] == ["actual-success"]
    assert result["repair_targets"][0]["training_summary"] == {
        "partition": "train", "completed_train_attempts": 2,
        "completed_train_successes": 0, "incomplete_train_attempts": 1}
    assert "completed_train_successes" not in result["repair_targets"][0]
    assert "partial execution" in result["instructions"]
    assert result["training_summary"]["results"][0]["successes"] == 0


def test_new_target_metadata_is_ignored_not_rejected_and_no_target_path_stays_compatible():
    actor = actor_prompt()
    baseline = build_implementation_prompt(actor, '{"hypothesis":"public"}', plan_id="same")
    assert "repair_targets" not in baseline
    assert "repair_changes" not in baseline["required_output"]
    actor["repair_targets"] = []
    assert build_implementation_prompt(actor, '{"hypothesis":"public"}', plan_id="same") == baseline
    actor["repair_targets"] = [None, {"program": ""}, {"program": 7}, repair_target()]
    actor["repair_targets"][-1]["new_optional_metadata"] = {"future_field": 42}
    result = build_implementation_prompt(actor, '{"hypothesis":"public"}', plan_id="same")
    assert len(result["repair_targets"]) == 1
    assert "new_optional_metadata" not in result["repair_targets"][0]


def test_code_aware_planner_requires_explicit_option_and_keeps_claims_untrusted():
    actor = actor_prompt()
    actor["repair_targets"] = [repair_target()]
    actor["repair_targets"][0]["hypothesis"] = "UNVERIFIED_OLD_PROPOSAL"
    before = copy.deepcopy(actor)
    result = build_planner_prompt(actor, include_repair_source=True)
    assert result["repair_targets"][0]["program"] == actor["repair_targets"][0]["program"]
    assert "UNVERIFIED_OLD_PROPOSAL" not in json.dumps(result)
    assert "BAD_ANCHOR" not in json.dumps(result)
    assert result["successful_programs"] == []
    assert result["training_summary"]["proposal_claims_excluded"] is True
    assert result["training_summary"]["proposal_claims_and_failed_source_excluded"] is False
    assert "unverified attempted choices" in result["evidence_semantics"]["repair_targets"]
    assert "source_repairs" in result["required_output"]
    result["repair_targets"][0]["evidence_ids"].append("mutated")
    assert actor == before
    assert "repair_targets" not in build_planner_prompt(actor)


def test_source_repair_decision_survives_public_plan_handoff_without_code_invention():
    decision = [{"source_sha256": "sha256:known", "code_location": "observe",
                 "observed_behavior": "uses an earlier snapshot", "required_change": "refresh the observation"}]
    result = build_implementation_prompt(actor_prompt(), json.dumps({
        "hypothesis": "a stale public observation explains the failed decision", "source_repairs": decision}),
        plan_id="code-aware", finish_reason="stop")
    assert result["public_plan"]["source_repairs"] == decision
    assert result["plan_provenance"]["semantic_or_physical_validation_performed"] is False


def test_current_program_repair_cannot_silently_target_a_historical_source():
    actor = actor_prompt()
    actor["repair_targets"] = [repair_target()]
    current_hash = "sha256:" + hashlib.sha256(b"current source").hexdigest()
    historical_hash = "sha256:" + hashlib.sha256(b"historical source").hexdigest()
    actor["current_repair_target"] = {"source_sha256": current_hash, "revision_id": "current"}
    planner = build_planner_prompt(actor, include_repair_source=True)
    assert planner["current_repair_target"] == actor["current_repair_target"]
    assert "Historical traces are comparisons" in planner["instructions"]
    for repairs in (None, [], [{"source_sha256": historical_hash}]):
        result = build_implementation_prompt(actor, json.dumps({"hypothesis": "public test", "source_repairs": repairs}),
                                             plan_id="current-only")
        assert result["plan_preconditions"]["requires_new_plan"] is True
        assert result["plan_preconditions"]["current_source_repair_identified"] is False
    result = build_implementation_prompt(actor, json.dumps({"hypothesis": "public test", "source_repairs": [
        {"source_sha256": current_hash, "required_change": "check the current trace"}]}), plan_id="current-only")
    assert result["plan_preconditions"]["requires_new_plan"] is False


@pytest.mark.parametrize("current_prefix,repair_prefix", [
    ("sha256:", "sha256:"), ("sha256:", ""), ("", "sha256:"), ("", "")])
@pytest.mark.parametrize("uppercase_hex", [False, True])
def test_source_hash_identity_accepts_only_digest_equivalence_without_rewriting_provenance(
        current_prefix, repair_prefix, uppercase_hex):
    digest = hashlib.sha256(b"current source").hexdigest()
    actor = actor_prompt()
    actor["current_repair_target"] = {"source_sha256": current_prefix + digest}
    supplied = repair_prefix + (digest.upper() if uppercase_hex else digest)
    plan = {"hypothesis": "measure the current repair", "source_repairs": [{"source_sha256": supplied}]}
    content = json.dumps(plan)
    before = copy.deepcopy(actor)
    result = build_implementation_prompt(actor, content, plan_id="digest-identity",
                                         plan_source_sha256="opaque-response-provenance")
    assert result["plan_preconditions"]["current_source_repair_identified"] is True
    assert result["plan_preconditions"]["requires_new_plan"] is False
    assert result["public_plan"] == plan
    assert result["current_repair_target"] == actor["current_repair_target"]
    assert result["plan_provenance"]["public_content_sha256"] == (
        "sha256:" + hashlib.sha256(content.encode()).hexdigest())
    assert result["plan_provenance"]["plan_source_sha256"] == "opaque-response-provenance"
    assert actor == before


@pytest.mark.parametrize("bad_hash", [
    None, 0, [], {}, "", "a" * 63, "a" * 65, "g" * 64, "a" * 63 + "é",
    "sha256:", "sha256:" + "g" * 64, "sha512:" + "a" * 64,
    "SHA256:" + "a" * 64, "sha256:sha256:" + "a" * 64,
    " " + "a" * 64, "a" * 64 + " ", "a" * 64 + "\n", "sha256: " + "a" * 64,
    "b" * 64, "sha256:" + "b" * 64])
def test_source_hash_gate_rejects_malformed_or_different_repair_identity(bad_hash):
    actor = actor_prompt()
    actor["current_repair_target"] = {"source_sha256": "sha256:" + "a" * 64}
    plan = {"hypothesis": "public repair", "source_repairs": [{"source_sha256": bad_hash}]}
    result = build_implementation_prompt(actor, json.dumps(plan), plan_id="bad-digest")
    assert result["plan_preconditions"]["current_source_repair_identified"] is False
    assert result["plan_preconditions"]["requires_new_plan"] is True
    assert result["public_plan"] == plan


@pytest.mark.parametrize("bad_hash", [None, False, 0, [], {}, "", "same-invalid",
                                    "sha256:" + "g" * 64, " " + "a" * 64])
def test_invalid_current_hash_cannot_match_even_the_identical_invalid_repair_value(bad_hash):
    actor = actor_prompt()
    actor["current_repair_target"] = {"source_sha256": bad_hash}
    result = build_implementation_prompt(actor, json.dumps({"hypothesis": "public repair",
        "source_repairs": [{"source_sha256": bad_hash}]}), plan_id="invalid-current-digest")
    assert result["plan_preconditions"]["current_source_repair_identified"] is False
    assert result["plan_preconditions"]["requires_new_plan"] is True


def test_bare_hash_repair_preserves_method_gates_and_uncertified_provenance():
    prompt = tool_stage_prompt()
    digest = hashlib.sha256(b"synthetic current source").hexdigest()
    prompt["current_repair_target"] = {"source_sha256": "sha256:" + digest}
    plan = {"hypothesis": "measure the current repair", "source_repairs": [{"source_sha256": digest}],
            "observed_facts": [{"evidence_id": "public-1", "claim": "synthetic measurement"}],
            "method_alignment": tool_stage_alignment()}
    content = json.dumps(plan)
    before = copy.deepcopy(prompt)
    result = build_implementation_prompt(prompt, content, plan_id="synthetic-bare-hash-plan",
                                         finish_reason="stop")
    conditions = result["plan_preconditions"]
    assert conditions["current_source_repair_identified"] is True
    assert conditions["method_alignment_complete"] is True
    assert conditions["missing_required_public_tool_stages"] == []
    assert conditions["unknown_evidence_ids"] == []
    assert conditions["requires_new_plan"] is False
    assert conditions["references_semantically_verified"] is False
    assert conditions["method_execution_verified"] is False
    assert result["public_plan"]["source_repairs"] == plan["source_repairs"]
    assert result["plan_provenance"]["public_content_sha256"] == (
        "sha256:" + hashlib.sha256(content.encode()).hexdigest())
    assert prompt == before


def method_prompt():
    actor = actor_prompt()
    actor["method_requirements"] = {
        "name": "public_point_check",
        "requirements": ["Use the required public tool and inspect its returned observation."],
        "required_public_tools": ["point_prompt_molmo"],
    }
    return actor


def method_alignment():
    return [{"public_api": "point_prompt_molmo", "stage": "after a fresh image is acquired",
             "planned_check": "inspect whether a usable public point was returned before continuing"}]


def test_method_specification_reaches_both_roles_without_mutating_original():
    actor = method_prompt()
    before = copy.deepcopy(actor)
    planner = build_planner_prompt(actor)
    assert planner["method_requirements"] == actor["method_requirements"]
    assert set(planner["required_output"]["method_alignment"][0]) == {"public_api", "stage", "planned_check"}
    assert "every required_public_tools" in planner["instructions"]
    implemented = build_implementation_prompt(actor, json.dumps({
        "hypothesis": "a public observation can reject this explanation", "method_alignment": method_alignment()}),
        plan_id="required-method")
    assert implemented["method_requirements"] == actor["method_requirements"]
    assert implemented["public_plan"]["method_alignment"] == method_alignment()
    assert implemented["plan_preconditions"]["method_alignment_complete"] is True
    assert implemented["plan_preconditions"]["requires_new_plan"] is False
    planner["method_requirements"]["required_public_tools"].clear()
    implemented["method_requirements"]["requirements"].append("changed")
    assert actor == before


@pytest.mark.parametrize("alignment", [None, [], {}, "point_prompt_molmo", [None],
    [{"public_api": "another_public_tool", "stage": "now", "planned_check": "inspect result"}],
    [{"public_api": "point_prompt_molmo()", "stage": "now", "planned_check": "inspect result"}],
    [{"public_api": "api.point_prompt_molmo", "stage": "now", "planned_check": "inspect result"}],
    [{"public_api": None, "stage": "now", "planned_check": "inspect result"}],
    [{"public_api": "point_prompt_molmo", "stage": " ", "planned_check": "inspect result"}],
    [{"public_api": "point_prompt_molmo", "stage": "now", "planned_check": None}],
])
def test_required_method_rejects_missing_malformed_or_substituted_tool_plans(alignment):
    result = build_implementation_prompt(method_prompt(), json.dumps({
        "hypothesis": "public test", "method_alignment": alignment}), plan_id="missing-method")
    conditions = result["plan_preconditions"]
    assert conditions["requires_new_plan"] is True
    assert conditions["method_alignment_complete"] is False
    assert conditions["missing_required_public_tools"] == ["point_prompt_molmo"]
    assert conditions["method_execution_verified"] is False


def test_absent_or_truncated_alignment_cannot_be_invented_from_a_tool_mention():
    for content in (
        json.dumps({"hypothesis": "call point_prompt_molmo as a public test"}),
        '{"hypothesis":"public test","method_alignment":[{"public_api":"point_prompt_molmo"',
    ):
        result = build_implementation_prompt(method_prompt(), content, plan_id="missing-alignment")
        assert result["plan_preconditions"]["requires_new_plan"] is True
        assert "method_alignment" not in result["public_plan"]


def test_every_required_tool_needs_its_own_stage_and_check():
    actor = method_prompt()
    actor["method_requirements"]["required_public_tools"].append("get_observation")
    plan = {"hypothesis": "public test", "method_alignment": method_alignment()}
    missing = build_implementation_prompt(actor, json.dumps(plan), plan_id="multiple-tools")
    assert missing["plan_preconditions"]["missing_required_public_tools"] == ["get_observation"]
    assert missing["plan_preconditions"]["requires_new_plan"] is True
    plan["method_alignment"].append({"public_api": "get_observation", "stage": "before the point query",
                                      "planned_check": "record the returned public image"})
    covered = build_implementation_prompt(actor, json.dumps(plan), plan_id="multiple-tools")
    assert covered["plan_preconditions"]["method_alignment_complete"] is True
    assert covered["plan_preconditions"]["requires_new_plan"] is False


def test_extra_wrong_method_api_does_not_pass_despite_one_valid_declaration():
    alignment = method_alignment() + [{"public_api": "guessed_tool", "stage": "later",
                                        "planned_check": "inspect result"}]
    result = build_implementation_prompt(method_prompt(), json.dumps({
        "hypothesis": "public test", "method_alignment": alignment}), plan_id="extra-wrong-tool")
    assert result["plan_preconditions"]["missing_required_public_tools"] == []
    assert result["plan_preconditions"]["method_alignment_errors"]
    assert result["plan_preconditions"]["requires_new_plan"] is True


def test_method_alignment_is_not_execution_evidence_or_a_replacement_for_hypothesis():
    plan = {"method_alignment": method_alignment(), "method_execution_verified": True}
    result = build_implementation_prompt(method_prompt(), json.dumps(plan), plan_id="declaration-only")
    assert result["plan_preconditions"]["method_alignment_complete"] is True
    assert result["plan_preconditions"]["method_execution_verified"] is False
    assert result["plan_preconditions"]["requires_new_plan"] is True
    assert "not execution receipts" in result["evidence_semantics"]["method_alignment"]
    assert "unreachable call does not establish" in result["instructions"]


@pytest.mark.parametrize("required_tools", [None, [], "point_prompt_molmo", [None], [[]],
                                            ["point_prompt_molmo()"], ["point_prompt_molmo"] * 2])
def test_invalid_method_configuration_fails_closed_instead_of_bypassing_gate(required_tools):
    actor = method_prompt()
    actor["method_requirements"]["required_public_tools"] = required_tools
    result = build_implementation_prompt(actor, json.dumps({
        "hypothesis": "public test", "method_alignment": method_alignment()}), plan_id="invalid-method")
    assert result["plan_preconditions"]["method_requirements_well_formed"] is False
    assert result["plan_preconditions"]["requires_new_plan"] is True


def test_no_method_keeps_the_existing_optional_plan_contract():
    actor = actor_prompt()
    planner = build_planner_prompt(actor)
    implemented = build_implementation_prompt(actor, '{"hypothesis":"public test"}', plan_id="old-default")
    assert "method_requirements" not in planner
    assert "method_alignment" not in planner["required_output"]
    assert "method_alignment_complete" not in implemented["plan_preconditions"]
    assert implemented["plan_preconditions"]["requires_new_plan"] is False


def tool_stage_prompt():
    actor = method_prompt()
    actor["method_requirements"]["required_public_tools"] = ["plan_grasp", "point_prompt_molmo"]
    actor["method_requirements"]["required_public_tool_stages"] = {
        "plan_grasp": ["giver_target_selection", "receiver_target_selection"]}
    return actor


def tool_stage_alignment():
    return [{"public_api": "plan_grasp", "stage_id": stage_id,
             "required_if_stage_reached": True, "stage": "when this stage is reached",
             "planned_check": "inspect the returned public candidates before choosing a target"}
            for stage_id in ("giver_target_selection", "receiver_target_selection")] + method_alignment()


def test_separate_required_tool_stages_reach_both_roles_without_certifying_execution():
    actor = tool_stage_prompt()
    before = copy.deepcopy(actor)
    planner = build_planner_prompt(actor)
    expected = actor["method_requirements"]["required_public_tool_stages"]
    assert planner["method_requirements"]["required_public_tool_stages"] == expected
    mapped = [row for row in planner["required_output"]["method_alignment"] if row["public_api"] == "plan_grasp"]
    assert [row["stage_id"] for row in mapped] == expected["plan_grasp"]
    assert all(row["required_if_stage_reached"] is True for row in mapped)
    assert "unreached stage" in planner["instructions"]
    result = build_implementation_prompt(actor, json.dumps({"hypothesis": "public test",
        "method_alignment": tool_stage_alignment()}), plan_id="all-tool-stages")
    assert result["method_requirements"]["required_public_tool_stages"] == expected
    assert result["public_plan"]["method_alignment"] == tool_stage_alignment()
    assert result["plan_preconditions"]["missing_required_public_tool_stages"] == []
    assert result["plan_preconditions"]["requires_new_plan"] is False
    assert result["plan_preconditions"]["method_execution_verified"] is False
    planner["method_requirements"]["required_public_tool_stages"]["plan_grasp"].clear()
    assert actor == before


@pytest.mark.parametrize("change", ["missing_receiver", "tool_name_only", "wrong_stage", "combined_stages",
                                     "optional_false", "integer_true", "string_true", "no_required_flag", "duplicate"])
def test_function_presence_cannot_replace_required_tool_stage_coverage(change):
    alignment = tool_stage_alignment()
    if change == "missing_receiver":
        del alignment[1]
    elif change == "tool_name_only":
        alignment[1].pop("stage_id")
    elif change == "wrong_stage":
        alignment[1]["stage_id"] = "later"
    elif change == "combined_stages":
        alignment[1]["stage_id"] = ["giver_target_selection", "receiver_target_selection"]
    elif change == "optional_false":
        alignment[1]["required_if_stage_reached"] = False
    elif change == "integer_true":
        alignment[1]["required_if_stage_reached"] = 1
    elif change == "string_true":
        alignment[1]["required_if_stage_reached"] = "true"
    elif change == "no_required_flag":
        alignment[1].pop("required_if_stage_reached")
    elif change == "duplicate":
        alignment.append(copy.deepcopy(alignment[1]))
    result = build_implementation_prompt(tool_stage_prompt(), json.dumps({
        "hypothesis": "public test", "method_alignment": alignment}), plan_id="bad-tool-stage")
    conditions = result["plan_preconditions"]
    # plan_grasp itself is present in every case, so the new stage gate matters.
    assert conditions["missing_required_public_tools"] == []
    assert conditions["method_alignment_complete"] is False
    assert conditions["requires_new_plan"] is True
    if change != "duplicate":
        assert conditions["missing_required_public_tool_stages"] == [
            {"public_api": "plan_grasp", "stage_id": "receiver_target_selection"}]
    assert conditions["method_execution_verified"] is False


@pytest.mark.parametrize("value", [None, [], "plan_grasp", {"get_observation": ["receiver_target_selection"]},
                                   {"plan_grasp": []}, {"plan_grasp": ["receiver_target_selection"] * 2},
                                   {"plan_grasp": [""]}, {"plan_grasp": ["Receiver"]},
                                   {"plan_grasp": ["receiver target"]}, {"plan_grasp": ["receiver__target"]},
                                   {"plan_grasp": [None]}, {"plan_grasp": [[]]}])
def test_malformed_stage_map_fails_closed_in_public_plan_preconditions(value):
    actor = tool_stage_prompt()
    actor["method_requirements"]["required_public_tool_stages"] = value
    result = build_implementation_prompt(actor, json.dumps({
        "hypothesis": "public test", "method_alignment": tool_stage_alignment()}), plan_id="malformed-stages")
    assert result["plan_preconditions"]["method_requirements_well_formed"] is False
    assert result["plan_preconditions"]["requires_new_plan"] is True


def test_empty_optional_stage_map_preserves_tool_only_method_contract():
    actor = method_prompt()
    actor["method_requirements"]["required_public_tool_stages"] = {}
    result = build_implementation_prompt(actor, json.dumps({
        "hypothesis": "public test", "method_alignment": method_alignment()}), plan_id="empty-stage-map")
    assert result["plan_preconditions"]["requires_new_plan"] is False
    assert result["plan_preconditions"]["missing_required_public_tool_stages"] == []


def test_verified_edit_contract_reaches_both_roles_without_complete_program_instruction():
    from tools.fede.run_aspire_task_debug import configure_verified_edits, sha

    actor = actor_prompt()
    source = "# synthetic only\nx = 1\nprint(x)\n"
    actor["repair_targets"] = [{**repair_target(), "program": source, "source_sha256": sha(source)}]
    actor["current_repair_target"] = {"source_sha256": sha(source)}
    actor.setdefault("instructions", "")
    configure_verified_edits(actor, {"enabled": True, "max_edits": 4, "max_replaced_fraction": 0.3})
    planner = build_planner_prompt(actor, include_repair_source=True)
    implemented = build_implementation_prompt(actor, json.dumps({
        "hypothesis": "test only", "source_repairs": [{"source_sha256": sha(source)}]}), plan_id="edit-test")
    assert planner["verified_edit_contract"] == actor["verified_edit_contract"]
    assert implemented["verified_edit_contract"] == actor["verified_edit_contract"]
    assert "program" not in implemented["required_output"]
    assert implemented["required_output"]["base_source_sha256"] == sha(source)
    assert "edits" in implemented["required_output"]
    assert "not a patch" not in implemented["instructions"]
    assert "complete revised program" not in implemented["instructions"]
    assert "without a program field" in implemented["instructions"]
    assert implemented["plan_preconditions"]["requires_new_plan"] is False


def test_history_protocols_are_interned_once_without_changing_results_or_claiming_row_identity():
    from tools.fede.aspire_staged_generation import _training_summary

    old = {"perception": {"model": "old", "details": "x" * 2000}, "grasping": {"enabled": False}}
    current = {"perception": {"model": "current"}, "grasping": {"enabled": True}}
    rows = [{"revision_id": f"fixture_{i}", "attempts": 3, "successes": 0, "execution_complete": 3}
            for i in range(35)]
    prompt = {"history": {"tool_protocol": current, "current_protocol_evidence": True,
                          "previous_development": {"tool_protocols": [old] * 15 + [current],
                              "current_protocol_evidence": False, "training_results": rows}}}
    before = copy.deepcopy(prompt)
    result = _training_summary(prompt)
    assert prompt == before
    assert result["results"] == [{"history_context": 1, **row} for row in rows]
    assert len(result["tool_protocols"]) == 2
    previous = result["context_provenance"]["1"]
    assert len(previous["tool_protocol_refs"]) == 2
    assert previous["current_protocol_evidence"] is False
    assert previous["row_specific_protocol_established"] is False
    assert [result["tool_protocols"][ref] for ref in previous["tool_protocol_refs"]] == [old, current]
    assert len(json.dumps(result)) < 12000


def test_iteration_rules_and_historical_command_memory_reach_both_roles():
    actor = actor_prompt()
    actor["experiment_iteration_rules"] = ["A rejection gate does not execute a physical repair."]
    actor["experiment_memory"] = {"evidence_id": "experiment-memory:fixture",
        "scope": "Historical only, not current repair facts",
        "attempts": [{"evidence_id": "experiment-attempt:fixture", "recorded_action_count": 75,
                      "comparison_to_previous_manifest_attempt": {"status": "same_prefix_stopped_earlier"},
                      "hypothesis_verdict": "not_inferred_from_commands_or_native_failure",
                      "reasoning_content": "PRIVATE_NOT_ALLOWED"}]}
    before = copy.deepcopy(actor)
    plan = json.dumps({"hypothesis": "test a changed action, not only a new gate", "observed_facts": [
        {"evidence_id": "experiment-attempt:fixture", "kind": "direct_numeric", "claim": "75 recorded actions"}]})
    planner = build_planner_prompt(actor)
    implementation = build_implementation_prompt(actor, plan, plan_id="memory-plan")
    for prompt in [planner, implementation]:
        assert prompt["experiment_iteration_rules"] == actor["experiment_iteration_rules"]
        assert prompt["experiment_memory"]["attempts"][0]["recorded_action_count"] == 75
        assert "current repair targets" in prompt["evidence_semantics"]["experiment_memory"]
        assert "experiment_iteration_rules" in prompt["instructions"]
        assert "PRIVATE_NOT_ALLOWED" not in json.dumps(prompt)
    assert implementation["plan_preconditions"]["unknown_evidence_ids"] == []
    assert implementation["plan_preconditions"]["references_semantically_verified"] is False
    assert actor == before
