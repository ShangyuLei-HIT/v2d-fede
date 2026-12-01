"""Pure prompt construction for independently planned ASPIRE program revisions.

Only a planner's public final content is accepted. These helpers do not read files,
call a provider, inspect private reasoning, certify causes, or run robot programs.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_PRIVATE_FIELDS = frozenset({"reasoning_content", "chain_of_thought", "internal_reasoning"})
_REPAIR_TARGET_FIELDS = (
    "program", "source_sha256", "registered_source_sha256", "revision_hash",
    "registration_sha256", "provenance_sha256", "revision_id", "campaign", "source_path", "task",
    "evidence_ids", "selection_reasons", "perception", "status",
    "source_is_measurement_or_positive_example", "training_summary", "training_receipts",
    "source_tool_protocol", "current_tool_protocol", "tool_protocol_transition",
)
_PLAN_FIELDS = (
    "observed_facts", "contract_checks", "discarded_assumptions", "hypotheses", "hypothesis",
    "selected_hypothesis", "expected_change", "falsification", "measurement_plan",
    "implementation_requirements", "stop_conditions", "evidence_gaps", "success_preservation", "source_repairs",
    "method_alignment",
)
_EVIDENCE_SEMANTICS = {
    "calls.inputs": "Commands/arguments chosen by the old program, not measured object poses or proven correct targets.",
    "stdout": "Old program computations and labels, not independently measured geometry. A printed table_z or z_offset is not a calibration measurement.",
    "calls.outputs": "Public tool results interpreted using the documented API contract; an IK result is not arrival or grasp confirmation.",
    "observations": "Public sensor/proprioception snapshots; respect separate modality observation steps and documented pose conventions.",
    "outcome": "A native training verdict records the outcome, not a causal explanation for it.",
    "perception_history": "Older evidence may use a different perception model. Keep its provenance; do not assume identical detections or attribute all failures to the current model.",
    "tool_protocol_transition": "A declared cross-grasping repair target preserves failed source and public traces for implementation editing. Its old outcomes are not performance evidence for the current grasping model; preserve the source and current tool identities.",
    "tool_protocol_transition_ref": "References identify the complete transition and source protocol records inside debug_evidence.tool_protocol_transitions and debug_evidence.tool_protocols; these are provenance labels, not current-model success evidence.",
    "experiment_memory": "Historical hash-bound public training command comparisons. Manifest order is declared history; equal tool/input prefixes do not establish physical equivalence or causal truth. These sources are not current repair targets. Unexecuted interventions and unreached falsification conditions remain untested.",
    "experiment_iteration_rules": "Experimental decision rules, not measured facts or claims that an intervention ran.",
    "external_public_review": "An explicitly supplied external review binds public training records and the current failed source. Its arithmetic and causal interpretations remain review inferences, not logged local variables, hidden object truth, validated controls or physical safety guarantees. Check the cited source and observations; preserve its limitations and source-tool provenance.",
}


def _public_copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _public_copy(item) for key, item in value.items() if key not in _PRIVATE_FIELDS}
    if isinstance(value, (tuple, list)):
        return [_public_copy(item) for item in value]
    return value


def _sha256_digest(value: Any) -> str | None:
    """Compare valid digest identities without rewriting public provenance."""
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"(?:sha256:)?([0-9a-fA-F]{64})", value)
    return match.group(1).lower() if match else None


def _contexts(prompt: dict) -> list[dict]:
    contexts = []
    context = prompt.get("history", {})
    while isinstance(context, dict) and context:
        contexts.append(context)
        context = context.get("previous_development", {})
    return contexts


def _training_summary(prompt: dict) -> dict:
    metrics, errors = [], []
    protocols, context_provenance = {}, {}

    def protocol_ref(value):
        public = _public_copy(value)
        encoded = json.dumps(public, sort_keys=True, ensure_ascii=False)
        identity = "sha256:" + hashlib.sha256(encoded.encode()).hexdigest()
        protocols[identity] = public
        return identity

    for number, context in enumerate(_contexts(prompt)):
        provenance = {}
        if "tool_protocol" in context:
            provenance["tool_protocol_ref"] = protocol_ref(context["tool_protocol"])
        if isinstance(context.get("tool_protocols"), list):
            provenance["tool_protocol_refs"] = list(dict.fromkeys(
                protocol_ref(value) for value in context["tool_protocols"]))
            provenance["row_specific_protocol_established"] = False
        if "current_protocol_evidence" in context:
            provenance["current_protocol_evidence"] = _public_copy(context["current_protocol_evidence"])
        if provenance:
            context_provenance[str(number)] = provenance
        for row in context.get("training_results", []):
            metrics.append({"history_context": number,
                            **{key: _public_copy(row[key]) for key in
                            ("revision_id", "attempts", "successes", "execution_complete") if key in row}})
        for revision in context.get("revisions", []):
            validation = revision.get("static_validation", {})
            if isinstance(validation, dict) and validation.get("passed") is False:
                errors.append({"history_context": number, "revision_id": revision.get("revision_id"),
                               "static_validation": {key: _public_copy(validation[key]) for key in
                                                     ("passed", "error") if key in validation}})
    result = {"partition": "train", "results": metrics, "static_errors": errors,
              "proposal_claims_and_failed_source_excluded": True}
    if context_provenance:
        result.update(context_provenance=context_provenance, tool_protocols=protocols,
                      protocol_scope="Each result references its history_context. A context's protocol set "
                                     "does not identify the protocol of every individual result or pool old scores with the current method.")
    return result


def _successful_programs(prompt: dict) -> list[dict]:
    """Retain only the runner's explicit positive, completed-training receipts."""
    programs = []
    for row in prompt.get("successful_programs", []):
        successes = row.get("completed_train_successes", 0)
        attempts = row.get("completed_train_attempts", 0)
        if (not isinstance(successes, int) or isinstance(successes, bool)
                or not isinstance(attempts, int) or isinstance(attempts, bool)
                or successes <= 0 or attempts < successes or not isinstance(row.get("program"), str)
                or not row["program"].strip()):
            continue
        programs.append({key: _public_copy(row[key]) for key in (
            "revision_id", "program", "completed_train_successes", "completed_train_attempts",
            "perception", "pointing", "grasping", "source_path") if key in row})
    return programs


def _base(prompt: dict) -> dict:
    return {
        **{key: _public_copy(prompt[key]) for key in (
            "task", "tool_availability", "protocol", "budget", "debug_evidence",
            "attached_camera_frames", "perception_history", "current_repair_target",
            "method_requirements", "verified_edit_contract", "external_public_review",
            "experiment_iteration_rules", "experiment_memory", "information_access", "generation_evidence")
            if key in prompt and (key != "generation_evidence"
                or prompt.get("information_access", {}).get("world_fact_read"))},
        "evidence_semantics": dict(_EVIDENCE_SEMANTICS),
        "training_summary": _training_summary(prompt),
        "successful_programs": _successful_programs(prompt),
    }


def _repair_targets(prompt: dict) -> list[dict]:
    """Copy explicitly supplied repair candidates only for the implementation role.

    The runner owns source/provenance validation. This function does not certify
    the program, infer progress, or promote a candidate into successful_programs.
    Additional target metadata is ignored, not rejected as an invalid request.
    """
    targets = prompt.get("repair_targets", [])
    if not isinstance(targets, (list, tuple)):
        return []
    return [{key: _public_copy(row[key]) for key in _REPAIR_TARGET_FIELDS if key in row}
            for row in targets if isinstance(row, dict) and isinstance(row.get("program"), str)
            and row["program"].strip()]


def build_planner_prompt(actor_prompt: dict, *, include_repair_source: bool = False) -> dict:
    """Diagnose public evidence, optionally inspecting registered repair source.

    Source describes attempted computations and control flow, never measured
    geometry. Old proposal claims remain excluded in both modes.
    """
    result = {
        **_base(actor_prompt),
        "stage": "independent_public_plan",
        "role": "Read the supplied public API and training evidence independently, then choose one testable change.",
        "output_contract": "Return only a short final JSON decision record, ideally under 6000 characters. "
                           "Do not return program code, a chain of thought, or internal deliberation.",
        "required_output": {
            "contract_checks": [{"contract": "one relevant documented API rule", "implication": "a concise constraint on this proposal"}],
            "observed_facts": [{"claim": "one checkable observation, without an appended causal claim",
                                "evidence_id": "an exact supplied evidence ID", "field_path_or_frame": "a field/frame reference",
                                "kind": "direct_numeric | visual_observation | inference"}],
            "discarded_assumptions": ["unsupported assumptions that must not enter the implementation"],
            "hypothesis": "one unverified but falsifiable explanation to test",
            "expected_change": "a measurable public observation that would distinguish this attempt",
            "falsification": "a public observation that would reject the selected hypothesis",
            "measurement_plan": [{"stage": "when to observe", "public_api": "the available observation tool",
                                  "observable": "what value/image to record", "decision": "continue, stop, or reject the hypothesis"}],
            "implementation_requirements": ["concrete constraints the implementation must preserve"],
            "evidence_gaps": ["unknowns; do not fill these with invented geometry"],
        },
        "instructions": "Use the API contract as the definition of coordinates and tool semantics. "
                        "Compare measurements of the same quantity before claiming a discrepancy. "
                        "A gripper position and an object/table position are different quantities; their difference does not estimate calibration. "
                        "A negative coordinate alone does not identify a frame error. "
                        "Treat old commands and program-printed derived values as attempted decisions, not successful measurements. "
                        "Propose observations that can reject your own explanation before the full sequence continues. "
                        "Use native training outcomes to preserve actual successes; repeated failures alone do not prove a particular cause. "
                        "Keep at most six evidence observations, four contract checks, and four measurement stages. "
                        "Do not access hidden state or propose seed-specific policies. The plan remains unvalidated until physical execution.",
    }
    if actor_prompt.get("experiment_iteration_rules"):
        result["instructions"] += " Follow experiment_iteration_rules. Use experiment_memory only as historical command evidence; identify the actual action intervention and whether its test condition was reached."
    targets = _repair_targets(actor_prompt) if include_repair_source else []
    if targets:
        result["repair_targets"] = targets
        result["training_summary"]["proposal_claims_and_failed_source_excluded"] = False
        result["training_summary"]["proposal_claims_excluded"] = True
        result["evidence_semantics"]["repair_targets"] = (
            "Registered failed source for diagnosis, not a positive example or a measurement. "
            "Its constants, comments, variable names and claims are unverified attempted choices.")
        result["required_output"]["source_repairs"] = [{
            "source_sha256": "exact supplied candidate hash",
            "code_location": "function or statement responsible for the attempted behavior",
            "observed_behavior": "what the code actually computes or conditions on, linked to public evidence",
            "required_change": "one concrete change implementing the selected testable hypothesis",
        }]
        result["instructions"] += (
            " Inspect the supplied repair source to distinguish implemented gates from merely claimed changes. "
            "Check observation times, reference frames, actual data dependencies and fallback branches against "
            "the public API and measured trace. A function name or comment is not evidence that its intended "
            "check occurs. Explain the smallest relevant source repair; preserve compatible code, but do not "
            "preserve a disproven assumption. Repeating an already tested computation is not a new repair. "
            "Do not return code; identify the source span and observable condition for the implementer.")
    if actor_prompt.get("current_repair_target"):
        result["instructions"] += (
            " The current_repair_target identifies the only program to repair in this round. "
            "Diagnose its latest measured failure and inspect its actual source. Historical traces are "
            "comparisons, not alternative repair targets. Do not diagnose an old implementation defect "
            "as current if it has already changed in the current source; show current evidence that "
            "the defect persists. source_repairs must include the exact current source_sha256. "
            "A robot frame, an object pose, and a prediction retain different meanings even if they "
            "share coordinates. Explicitly distinguish measurement, command and prediction.")
    if actor_prompt.get("method_requirements") is not None:
        result["required_output"]["method_alignment"] = [{
            "public_api": "an exact function name from method_requirements.required_public_tools",
            "stage": "when this required public tool will actually be called",
            "planned_check": "the public result to inspect and the decision it will inform",
        }]
        result["evidence_semantics"]["method_requirements"] = (
            "The required method specification, not evidence that any tool has executed or succeeded.")
        result["instructions"] += (
            " Satisfy the supplied method_requirements as well as the public API contract. "
            "In method_alignment, cover every required_public_tools function by its exact name, "
            "with a nonempty stage and planned_check. Put other observation tools in measurement_plan. "
            "Missing required tools or substituting a different tool requires a new plan before implementation. "
            "An alignment declaration is only a plan; it is not evidence of a real tool call or a successful check.")
        method = actor_prompt["method_requirements"]
        if isinstance(method, dict) and "required_public_tool_stages" in method:
            stages = validate_required_public_tool_stages(
                method["required_public_tool_stages"], method.get("required_public_tools", []))
            if stages:
                template = result["required_output"]["method_alignment"][0]
                result["required_output"]["method_alignment"] = [
                    {**template, "public_api": api, "stage_id": stage_id, "required_if_stage_reached": True}
                    for api, stage_ids in stages.items() for stage_id in stage_ids
                ] + [{**template, "public_api": api} for api in method["required_public_tools"] if api not in stages]
                result["instructions"] += (
                    " For every (public_api, stage_id) pair in required_public_tool_stages, supply a separate "
                    "method_alignment row with that exact stage_id and required_if_stage_reached=true (JSON boolean), "
                    "plus the nonempty stage description and planned_check. A tool-name-only row, an optional/false "
                    "row, a duplicate pair, or a missing stage fails the plan gate. The call is required if execution "
                    "reaches that stage; do not require execution of an unreached stage. This checks explicit plan "
                    "coverage only, not semantic correctness, actual execution or native success.")
    if actor_prompt.get("external_public_review"):
        result["instructions"] += (
            " The external_public_review is a separately authored review of the current failed source and cited public training outputs. "
            "Check its arithmetic against those records, and use its evidence_id with kind=inference for review-derived claims. "
            "Do not promote its interpretations to logged local variables, physical safety certificates, or current-tool success. "
            "Its source-tool protocol may differ from the current service; retain that distinction.")
    if actor_prompt.get("verified_edit_contract"):
        result["instructions"] += (
            " The implementation stage uses exact localized source edits under verified_edit_contract. "
            "Plan a bounded repair of the current source within those edit limits and identify the necessary spans. "
            "Preserved source is not certified correct. If the limits prevent the necessary repair, state that "
            "deficiency explicitly rather than requesting an unrelated full rewrite.")
    if actor_prompt.get("information_access", {}).get("world_fact_read"):
        from tools.fede.aspire_information import OFFLINE_CONTRACT

        result["instructions"] = result["instructions"].replace("Do not access hidden state or propose seed-specific policies.",
            "Use the supplied world facts and read-only information tools; keep their provenance.")
        result["information_contract"] = OFFLINE_CONTRACT
    return result


def _decode_public_fields(content: str) -> tuple[dict, bool, str | None]:
    """Recover only already-complete top-level JSON values; never repair a fragment."""
    candidate = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n?```", candidate, flags=re.DOTALL)
    if fence:
        candidate = fence.group(1).strip()
    elif candidate.startswith("```"):
        opening = re.match(r"```(?:json)?\s*\n", candidate)
        if opening:
            candidate = candidate[opening.end():].strip()
    try:
        result = json.loads(candidate)
    except (ValueError, TypeError):
        result = None
    if isinstance(result, dict):
        return result, True, None
    if not candidate.startswith("{"):
        return {}, False, "public content is not a JSON object"
    decoder, values, position = json.JSONDecoder(), {}, 1
    while position < len(candidate):
        while position < len(candidate) and candidate[position].isspace():
            position += 1
        if position >= len(candidate) or candidate[position] == "}":
            break
        try:
            key, position = decoder.raw_decode(candidate, position)
            if not isinstance(key, str):
                break
            while position < len(candidate) and candidate[position].isspace():
                position += 1
            if position >= len(candidate) or candidate[position] != ":":
                break
            position += 1
            while position < len(candidate) and candidate[position].isspace():
                position += 1
            value, position = decoder.raw_decode(candidate, position)
        except ValueError:
            break
        if key not in _PRIVATE_FIELDS:
            values[key] = value
        while position < len(candidate) and candidate[position].isspace():
            position += 1
        if position >= len(candidate) or candidate[position] != ",":
            break
        position += 1
    return values, False, "only complete JSON fields recovered; incomplete values were not reconstructed"


def validate_required_public_tool_stages(value: Any, required_tools: list) -> dict:
    """Validate optional per-tool stage IDs without inferring any task behavior."""
    if not isinstance(value, dict) or not isinstance(required_tools, list):
        # Keep invalid configuration within the runner's ValueError boundary.
        raise ValueError("method.required_public_tool_stages must be a mapping alongside required_public_tools list")  # noqa: TRY004
    result = {}
    for api, stages in value.items():
        if not isinstance(api, str) or api not in required_tools:
            raise ValueError("method.required_public_tool_stages keys must belong to required_public_tools")
        if (not isinstance(stages, list) or not stages
                or any(not isinstance(stage, str) or re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", stage) is None
                       for stage in stages) or len(set(stages)) != len(stages)):
            raise ValueError("method.required_public_tool_stages values must be nonempty lists of unique lower_snake stage IDs")
        result[api] = list(stages)
    return result


def _method_preconditions(actor_prompt: dict, plan: dict) -> dict:
    """Check only explicit plan coverage; never certify actual method execution."""
    method = actor_prompt.get("method_requirements")
    if method is None:
        return {}
    tools = method.get("required_public_tools") if isinstance(method, dict) else None
    well_formed = (isinstance(tools, list) and bool(tools)
                   and all(isinstance(name, str) and name.isidentifier() for name in tools)
                   and len(set(tools)) == len(tools))
    errors, covered = [], set()
    required_tools = tools if well_formed else []
    if not well_formed:
        errors.append("method_requirements.required_public_tools must be a nonempty list of distinct exact function names")
    has_stage_map = isinstance(method, dict) and "required_public_tool_stages" in method
    stage_map, covered_stages = {}, set()
    if has_stage_map:
        try:
            stage_map = validate_required_public_tool_stages(method["required_public_tool_stages"], required_tools)
        except ValueError as exc:
            well_formed = False
            errors.append(str(exc))
    alignment = plan.get("method_alignment")
    if not isinstance(alignment, list):
        errors.append("method_alignment must be a list of planned tool calls")
    else:
        for index, row in enumerate(alignment):
            if not isinstance(row, dict):
                errors.append(f"method_alignment[{index}] must be an object")
                continue
            api = row.get("public_api")
            if not isinstance(api, str) or api not in required_tools:
                errors.append(f"method_alignment[{index}].public_api must exactly name a required public tool")
                continue
            if any(not isinstance(row.get(key), str) or not row[key].strip()
                   for key in ("stage", "planned_check")):
                errors.append(f"method_alignment[{index}] needs a nonempty stage and planned_check")
                continue
            if api in stage_map:
                stage_id = row.get("stage_id")
                if not isinstance(stage_id, str) or stage_id not in stage_map[api]:
                    errors.append(f"method_alignment[{index}].stage_id must exactly name a required stage for {api}")
                    continue
                if row.get("required_if_stage_reached") is not True:
                    errors.append(f"method_alignment[{index}].required_if_stage_reached must be true")
                    continue
                if (api, stage_id) in covered_stages:
                    errors.append(f"method_alignment[{index}] duplicates a required tool-stage pair")
                    continue
                covered_stages.add((api, stage_id))
            covered.add(api)
    missing = [name for name in required_tools if name not in covered]
    missing_stages = [{"public_api": api, "stage_id": stage_id}
                      for api, stages in stage_map.items() for stage_id in stages
                      if (api, stage_id) not in covered_stages]
    return {"method_requirements_well_formed": well_formed,
            "method_alignment_complete": well_formed and not errors and not missing and not missing_stages,
            "missing_required_public_tools": missing,
            **({"missing_required_public_tool_stages": missing_stages} if has_stage_map else {}),
            "method_alignment_errors": errors,
            "method_execution_verified": False}


def build_implementation_prompt(
    actor_prompt: dict,
    planner_public_content: str,
    *,
    plan_id: str,
    finish_reason: str | None = None,
    plan_source_sha256: str | None = None,
) -> dict:
    """Implement a public plan; partial final content is explicitly uncertified.

    Pass ``response.text`` only, never a raw provider response. A missing public
    hypothesis requests replanning instead of inventing a replacement explanation.
    Syntactic completeness does not establish semantic or physical correctness.
    """
    if not isinstance(planner_public_content, str):
        raise TypeError("planner_public_content must be the public final-content string, not a provider response")
    if not isinstance(plan_id, str) or not plan_id.strip():
        raise ValueError("a nonempty plan_id is required")
    decoded, complete_json, extraction_note = _decode_public_fields(planner_public_content)
    plan = {key: _public_copy(decoded[key]) for key in _PLAN_FIELDS if key in decoded}
    complete = complete_json and finish_reason != "length"
    hypothesis = plan.get("selected_hypothesis") or plan.get("hypothesis")
    usable = isinstance(hypothesis, str) and bool(hypothesis.strip())
    evidence = actor_prompt.get("debug_evidence", {}).get("evidence", [])
    available_ids = {row["evidence_id"] for row in evidence
                     if isinstance(row, dict) and isinstance(row.get("evidence_id"), str)}
    if actor_prompt.get("information_access", {}).get("world_fact_read"):
        available_ids.update(row["evidence_id"] for row in actor_prompt.get("generation_evidence", [])
            if isinstance(row, dict) and isinstance(row.get("evidence_id"), str))
    review = actor_prompt.get("external_public_review")
    if isinstance(review, dict) and isinstance(review.get("evidence_id"), str):
        available_ids.add(review["evidence_id"])
    memory = actor_prompt.get("experiment_memory")
    if isinstance(memory, dict):
        if isinstance(memory.get("evidence_id"), str):
            available_ids.add(memory["evidence_id"])
        available_ids.update(row["evidence_id"] for row in memory.get("attempts", [])
                             if isinstance(row, dict) and isinstance(row.get("evidence_id"), str))
    claims = plan.get("observed_facts", [])
    claimed_ids = {str(row.get("evidence_id")) for row in claims if isinstance(row, dict)} if isinstance(claims, list) else set()
    unknown_ids = sorted(str(identity) for identity in claimed_ids if identity not in available_ids)
    required = _public_copy(actor_prompt.get("required_output", {}))
    edit_mode = "verified_edit_contract" in actor_prompt
    if not edit_mode:
        required["program"] = "complete Python source using the documented API"
    required.update({"hypothesis": "the supplied public plan's selected hypothesis, without replacing its cause",
                     "plan_id": plan_id,
                     "plan_completion_notes": ["implementation details completed from an uncertified partial plan, if any"],
                     "measurement_implementation": [{"planned_measurement": "a plan observation requirement",
                                                      "code_location": "the corresponding function or code span"}],
                     "implementation_status": "ready_for_static_validation | needs_new_plan"})
    repair_targets = _repair_targets(actor_prompt)
    current = actor_prompt.get("current_repair_target")
    current_hash = current.get("source_sha256") if isinstance(current, dict) else None
    current_digest = _sha256_digest(current_hash)
    repairs = plan.get("source_repairs", [])
    if not isinstance(repairs, list):
        repairs = []
    current_identified = (not (isinstance(current, dict) and "source_sha256" in current)
                          or (current_digest is not None and any(
                              isinstance(row, dict)
                              and _sha256_digest(row.get("source_sha256")) == current_digest
                              for row in repairs)))
    method_preconditions = _method_preconditions(actor_prompt, plan)
    if repair_targets:
        required["repair_changes"] = [{
            "source_sha256": "the exact source_sha256 of the supplied repair target",
            "code_location": "the repaired function or code span in the complete returned program",
            "change_reason": "the public evidence or API rule motivating this concrete change",
            "planned_condition": "the supplied public plan observation and conditional decision implemented here",
        }]
    result = {
        **_base(actor_prompt),
        "stage": "implement_public_plan",
        "plan_id": plan_id,
        "public_plan": plan,
        "plan_provenance": {
            "plan_id": plan_id,
            "public_content_sha256": "sha256:" + hashlib.sha256(planner_public_content.encode()).hexdigest(),
            "plan_source_sha256": plan_source_sha256,
            "finish_reason": finish_reason,
            "public_content_characters": len(planner_public_content),
            "complete_json": complete_json,
            "status": "unvalidated_complete_public_plan" if complete else "uncertified_partial_public_content",
            "extraction_note": extraction_note,
            "recovered_fields": list(plan),
            "unexpected_program_omitted": "program" in decoded,
            "private_reasoning_read": False,
            "semantic_or_physical_validation_performed": False,
        },
        "plan_preconditions": {"has_public_selected_hypothesis": usable,
                               "unknown_evidence_ids": unknown_ids,
                               "references_semantically_verified": False,
                               "current_source_repair_identified": current_identified,
                               **method_preconditions,
                               "requires_new_plan": (not usable or not current_identified
                                                     or method_preconditions.get("method_alignment_complete") is False)},
        "required_output": required,
        "instructions": ("Return one JSON localized-edit proposal. " if edit_mode else "Return one complete JSON program proposal. ") + "Implement the supplied public plan using the API contract; "
                        "do not replace its causal hypothesis, resubmit an unchanged failed policy, or invent coordinate offsets or geometry. "
                        "A partial plan is uncertified: complete software/control-flow details only when its public selected hypothesis exists. "
                        "Never invent missing causal premises, measurements or reference IDs. If the hypothesis is missing, the plan contradicts "
                        "the API, or critical facts have only unknown evidence IDs, return implementation_status=needs_new_plan and explain "
                        "the precise public deficiency instead of fabricating a runnable repair. "
                        "Implement each required intermediate observation and conditional decision, with freshly acquired public snapshots. "
                        "A syntax-valid program is still unvalidated. Keep skill candidates under_test and claim no new success before execution. "
                        "Do not output internal reasoning; provide the requested implementation and concise public provenance fields.",
    }
    if actor_prompt.get("experiment_iteration_rules"):
        result["instructions"] += " Follow experiment_iteration_rules. Implement the action intervention, not only a predicate describing its desired end state; distinguish unexecuted changes and unreached tests from measured failures."
    if repair_targets:
        # Outside _base: the planner only receives source with its explicit option.
        result["repair_targets"] = repair_targets
        result["training_summary"]["proposal_claims_and_failed_source_excluded"] = False
        result["training_summary"]["proposal_claims_excluded"] = True
        result["evidence_semantics"]["repair_targets"] = (
            "Runner-supplied source candidates for repair, not success examples. Their constants, comments, "
            "and model-authored explanations are attempted decisions, not verified measurements or true geometry. "
            "Public training progress or an execution prefix is not native task success.")
        result["instructions"] += (
            " Repair the supplied candidate source to implement the new public plan; preserve compatible software details "
            "without treating the old constants, comments, or assumptions as facts. "
            + ("Return localized edits matching verified_edit_contract, without a program field. " if edit_mode else
               "Return the complete revised program, not a patch. ") +
            "It must satisfy the existing duplicate-program guard; cosmetic "
            "comment-only changes do not implement a new decision. For each repair, supply repair_changes linking the exact "
            "source hash, changed function/code span, public reason, and corresponding planned observation/condition. "
            "Keep repair targets distinct from successful_programs: partial execution or measured intermediate change "
            "does not establish native success.")
    if edit_mode:
        result["required_output"].pop("program", None)
        result["instructions"] += (
            " Use the exact base_source_sha256 and unique old snippets from the current repair target. "
            "All snippets match the original source independently, with no overlapping spans. "
            "Respect max_edits and max_replaced_fraction; preserve all unrelated source bytes. "
            "Do not silently change initial grasp or other controls unrelated to the selected public repair. "
            "If the plan needs changes beyond these limits, report needs_new_plan instead of a full rewrite. "
            "Verified edit application does not prove that preserved or changed code is correct.")
    if method_preconditions:
        result["evidence_semantics"]["method_alignment"] = (
            "A planner's intended public tool calls and checks, not execution receipts or evidence of success.")
        result["instructions"] += (
            " Preserve the supplied method_requirements and public_plan.method_alignment in the implementation. "
            "Implement the actual required public tool calls at the planned stages, and inspect their returned "
            "public results as planned. A tool name, declaration, comment, or unreachable call does not establish "
            "that the method was executed. Only subsequent public execution traces can supply that evidence. "
            "If method_alignment_complete is false, return implementation_status=needs_new_plan; do not invent "
            "missing method decisions or substitute another tool.")
    return result
