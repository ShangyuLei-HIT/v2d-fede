"""Sealed development usage -> existing SkillRegistry revision/retirement.

Workflow adapted from ASPIRE iterative-debugging coordinator guidance at
fa00f0ef2bc1d91d594b9aa502c22133c9f538f7; no second skill registry exists here.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path


def sealed_rows(rows, seal_ref):
    path = Path(seal_ref["path"])
    if "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() != seal_ref["sha256"]:
        raise ValueError("development seal hash changed")
    seal = json.loads(path.read_text())
    if seal.get("split") != "dev" or seal.get("all_primary_evaluations_closed") is not True:
        raise ValueError("skill maintenance requires a closed development seal; formal evidence is forbidden")
    if seal.get("results") != list(rows):
        raise ValueError("skill maintenance requires the exact sealed development results")
    return seal


def maintain(coordinator, rows, *, seal_ref, revise=None, verifier=None):
    sealed_rows(rows, seal_ref)
    registry = coordinator.library.native_registry
    if registry is None:
        raise ValueError("skill maintenance uses the existing evidence-bound SkillRegistry")
    decisions, seen, grouped = [], set(), {}
    for source in rows:
        expected = "aspire_reference" if source.get("agent") == "aspire" else "offline_data_engine"
        if source.get("agent") and expected != coordinator.agent_profile:
            continue
        if source.get("split", "dev") != "dev":
            raise ValueError("held-out results cannot maintain global skills")
        for report in source.get("skill_usage_reports", []):
            key = (report["skill_id"],report["version"],report["skill_hash"],report["rating"],
                   source["task_id"],json.dumps(report.get("evidence"),sort_keys=True))
            key += (report.get('usage_physical_episode_id'),)
            # Imported priors are not registry releases. Keep their feedback in
            # the sealed Actor report, without falsely publishing a FEDE skill.
            if report["skill_id"].startswith("aspire."):
                decisions.append({"skill_id":report["skill_id"],"status":"imported_prior_feedback_recorded","report":report})
                continue
            if key in seen: continue
            seen.add(key)
            skill = registry.get(report["skill_id"],report["version"])
            refs = [seal_ref,report.get('usage_native_result_ref',source['native_result_ref']),
                    report.get('usage_comparison_result_ref',source['comparison_result_ref'])]
            registry.record_usage(skill["skill_id"],skill["version"],report,evidence_refs=refs)
            grouped.setdefault((skill['skill_id'],skill['version'],skill['skill_hash']),[]).append((source,report,refs))
    for entries in grouped.values():
        # One revision per frozen parent and sealed round. Preserve all
        # tasks' feedback so a later useful report cannot hide a failure.
        source,report,_ = max(entries,key=lambda entry:{'not-applicable':0,'useful':1,'misleading':2,'wrong':3}[entry[1]['rating']])
        report = copy.deepcopy(report)
        report['usage_reports'] = [{'task_id':entry[0]['task_id'],**copy.deepcopy(entry[1])} for entry in entries]
        refs = []
        for _,_,evidence in entries:
            for item in evidence:
                if item not in refs: refs.append(item)
        skill = registry.get(report['skill_id'],report['version'])
        decision = {"skill_id":skill["skill_id"],"version":skill["version"],"rating":report["rating"],"status":"evidence_recorded","usage_count":len(entries)}
        if report["rating"] == "wrong" and skill["status"] != "retired":
            registry.transition(skill["skill_id"],skill["version"],"retired",reason="sealed development counterexample: "+str(report.get("counterexample") or report["evidence"]),evidence_refs=refs)
            decision["status"] = "retired"
        if report["rating"] in {"wrong","misleading"} and revise is not None:
            definition = revise(skill=copy.deepcopy(skill), report=copy.deepcopy(report), seal_ref=copy.deepcopy(seal_ref))
            if not isinstance(definition,dict):
                raise ValueError("skill revision callback must return a definition")
            old = skill["definition"]
            if definition == old: raise ValueError("skill revision must address its counterexample")
            adapted = {"kind":definition.get("kind",old["kind"]),"scope":definition.get("scope",old["scope"]),
                "failure_signature":str(report.get("counterexample") or report["evidence"]),
                "when_to_apply":definition.get("preconditions"),"repair_strategy":definition.get("implementation"),
                "postconditions":definition.get("postconditions"),"failure_exits":definition.get("failure_exits",[]),
                "source_examples":definition.get("source_examples",[]),"counterexamples":definition.get("counterexamples",[])}
            if not adapted["when_to_apply"] or not adapted["repair_strategy"]:
                raise ValueError("skill revision lacks corrected trigger or implementation")
            proposal = {"skill_id":skill["skill_id"],"parent_version":skill["version"],"definition":adapted,
                "source_task":source["task_id"],"source_candidate":source.get("selected_candidate_id","usage_revision"),
                "evidence_refs":refs}
            admission = coordinator._admit_skill_proposals([{**source,"skill_proposals":[proposal]}],verifier=verifier)
            decision.update(status="revision_processed",admission=admission)
        decisions.append(decision)
    coordinator.library._refresh_manifest()
    return decisions
