"""Real native evolution, fresh evaluation, and independent skill verification.

The caller supplies frozen TaskProgram execution and model-backed proposal
callbacks. There is no planning-only or single-run fallback.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
from collections.abc import Mapping
from pathlib import Path

from fede.eal.full_workflow import Candidate, EvolutionarySearch, PrimitiveTrace
from fede.eal.workflow_timing import workflow_timed
from fede.eal.timing import timing_span
from fede.rsi.round_archive import native_fields, write_once


class NativeInfrastructureError(RuntimeError):
    """A new TaskProgram cannot repair this native substrate failure."""


def file_ref(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}


def _receipt(ref):
    if not isinstance(ref, Mapping) or not isinstance(ref.get("path"), str):
        raise ValueError("native workflow requires a hash-bound receipt reference")
    actual = file_ref(ref["path"])
    if actual["sha256"] != ref.get("sha256"):
        raise ValueError("native workflow receipt hash mismatch")
    value = json.loads(Path(actual["path"]).read_text())
    if not isinstance(value, dict):
        raise ValueError("native receipt must be a JSON object")
    return value, actual


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", value):
        raise ValueError("unsafe native candidate identifier")
    return value


def _program_key(program):
    try:
        value = json.loads(program)
    except (TypeError, json.JSONDecodeError):
        return program.strip()
    if isinstance(value, dict) and "instructions" in value:
        if "source" in value:
            import ast
            return ast.dump(ast.parse(value["source"]), include_attributes=False)
        value = value["instructions"]
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class _FrozenLibrary:
    """The actor reads one released snapshot throughout all search iterations."""
    def __init__(self, snapshot, *, task=None, robot=None):
        self.snapshot = copy.deepcopy(snapshot)
        self.task, self.robot = task, robot

    def retrieve(self, **kwargs):
        limit = kwargs.get("limit", 8)
        if type(limit) is not int or limit < 1:
            raise ValueError("skill retrieval limit must be positive")
        query = " ".join(kwargs.get("failure_signatures", ())).lower()
        tokens = {token for token in re.split(r"[^a-z0-9_.:-]+", query) if token}
        rows = []
        for skill in self.snapshot:
            definition = skill.get("definition", {})
            scope = definition.get("scope", skill.get("scope", {}))
            if not isinstance(scope, Mapping):
                continue
            guards = {"task": self.task or kwargs.get("task_id"), "robot": self.robot or kwargs.get("robot")}
            def allowed(key, value):
                names = scope.get(key, ())
                names = (names,) if isinstance(names, str) else names
                return value is None or not names or value in names
            if any(not allowed(key, value) for key, value in guards.items()):
                continue
            searchable = " ".join(str(definition.get(key, skill.get(key, ""))) for key in (
                "failure_signature", "when_to_apply", "repair_strategy", "kind", "implementation", "preconditions"))
            score = len(tokens & {token for token in re.split(r"[^a-z0-9_.:-]+", searchable.lower()) if token})
            rows.append({**copy.deepcopy(skill), "retrieval_score": score})
        rows.sort(key=lambda row: (-row["retrieval_score"], row["skill_id"], row["version"]))
        return rows[:limit]


class NativeWorkflowActor:
    """Callback adapter consumed by Coordinator.

    execute_candidate(task, program, candidate_id, output, purpose, seed,
    library_snapshot, seed_skill_context) returns comparison_result,
    comparison_result_ref, native_result_ref and physical_episode_id.

    propose_candidates(task, context, library_snapshot, seed_skill_context)
    returns exactly K Candidate records or matching dictionaries.

    reconstruct_program(task, skill_definition, library_snapshot,
    seed_skill_context, attempt, prior_feedback) generates a fresh TaskProgram
    without receiving the proposer's program or transcript.
    """

    def __init__(self, *, execute_candidate, propose_candidates, output, reconstruct_program=None, extract_repair_skill=None):
        self.execute_candidate = execute_candidate
        self.propose_candidates = propose_candidates
        self.reconstruct_program = reconstruct_program
        self.extract_repair_skill = extract_repair_skill
        self.output = Path(output)
        self._tasks, self._roots, self._lock = {}, set(), threading.Lock()

    def _execute(self, *, task, program, candidate_id, output, purpose, seed,
                 library_snapshot, seed_skill_context, engine):
        _identifier(candidate_id)
        if not isinstance(program, str) or not program.strip():
            raise ValueError("native TaskProgram must be nonempty")
        raw = self.execute_candidate(task=copy.deepcopy(task), program=program,
            candidate_id=candidate_id, output=Path(output), purpose=purpose, seed=seed,
            library_snapshot=copy.deepcopy(library_snapshot),
            seed_skill_context=copy.deepcopy(seed_skill_context))
        comparison, comparison_ref = _receipt(raw.get("comparison_result_ref"))
        native, native_ref = _receipt(raw.get("native_result_ref"))
        if raw.get("comparison_result") != comparison:
            raise ValueError("callback outcome differs from archived comparison receipt")
        physical_id = raw.get("physical_episode_id")
        if (not physical_id or comparison.get("physical_episode_id") != physical_id
                or native.get("physical_episode_id") != physical_id):
            raise ValueError("comparison receipt does not match the dispatched physical root")
        if native.get("synthetic") is True or comparison.get("synthetic") is True:
            raise ValueError("synthetic receipts cannot score a native workflow")
        if native.get("agent_profile", task.get("agent_profile")) != task.get("agent_profile"):
            raise ValueError("native receipt changed the frozen information profile")
        with self._lock:
            if physical_id in self._roots:
                raise ValueError("search/evaluation/verifier reused a physical root")
            self._roots.add(physical_id)
        fields = native_fields(native)
        if (comparison.get("status") == "infra_error" or fields["infrastructure_failure"]
                or native.get("failure_class") == "physics_unstable"
                or comparison.get("provider_outcome_unknown") is True):
            raise NativeInfrastructureError(
                f"{physical_id}: {comparison.get('failure_class') or native.get('failure_class') or 'infrastructure'}")
        success = comparison.get("task_success") is True and comparison.get("valid_for_metrics") is True
        if success and not (fields["task_success"] is True and fields["native_terminal_confirmed"] is True
                            and type(fields["native_action_count"]) is int and fields["native_action_count"] > 0):
            raise ValueError("successful comparison lacks authoritative terminal native actions")
        failure = str(comparison.get("failure_class") or comparison.get("status") or "native_task_failed")
        progress = comparison.get("progress_fraction", 0.0)
        progress = float(progress) if isinstance(progress, (int, float)) else 0.0
        score = (1.0 if success else max(0.0, min(progress, .999))) if comparison.get("valid_for_metrics") is True else 0.0
        primitive_refs = copy.deepcopy(raw.get("primitive_trace_refs", []))
        for ref in primitive_refs:
            _receipt(ref)
        trace = PrimitiveTrace(actor_id=str(task.get("agent", "actor")), task_id=task["task_id"],
            candidate_id=candidate_id, primitive_id="native_root", api="native_task_execution",
            inputs={"purpose": purpose, "seed": seed, "program_sha256":
                    "sha256:" + hashlib.sha256(program.encode()).hexdigest()},
            outputs={"physical_episode_id": physical_id, "task_success": success,
                     "comparison_result_ref": comparison_ref, "native_result_ref": native_ref},
            status="ok" if success else "error", failure_signature=None if success else failure,
            multimodal_refs=tuple(primitive_refs))
        trace_ref = engine.record(trace)
        final = copy.deepcopy(raw.get("final_program"))
        reusable_program = None
        verification_program_unchanged = None
        if final is not None:
            source_ref = final.get("source_ref")
            if not isinstance(source_ref, Mapping) or file_ref(source_ref["path"]) != source_ref:
                raise ValueError("final TaskProgram source reference changed")
            source = Path(source_ref["path"]).read_text()
            if (source != final.get("source") or "sha256:" + hashlib.sha256(source.encode()).hexdigest() != final.get("source_sha256")
                    or final.get("physical_episode_id") != physical_id):
                raise ValueError("final TaskProgram does not bind the actual physical root")
            if final.get("reusable_from_fresh_root") is True and final.get("reuse_scope") == "fresh_root":
                from tools.fede.focused_full_workflow import task_program
                plan = task_program(program)
                plan["source"] = source
                reusable_program = json.dumps(task_program(plan), ensure_ascii=False, sort_keys=True)
                if _program_key(reusable_program) == _program_key(program):
                    reusable_program = None
        if purpose == "skill_verification":
            plan = json.loads(program)
            diagnostics = raw.get("diagnostics", {})
            verification_program_unchanged = (
                isinstance(plan.get("source"), str) and isinstance(final, Mapping)
                and final.get("source") == plan["source"]
                and diagnostics.get("repair_count", 0) == 0
                and diagnostics.get("preaction_repairs", 0) == 0
                and diagnostics.get("repairs", 0) == 0
                and diagnostics.get("pre_action_repairs", 0) == 0)
        return {"score": score, "task_success": success,
                "valid_for_metrics": comparison.get("valid_for_metrics") is True,
                "physical_episode_id": physical_id, "purpose": purpose,
                "native_result_ref": native_ref, "comparison_result_ref": comparison_ref,
                "root_seal_ref": copy.deepcopy(raw.get("root_seal_ref")),
                "native_output": str(Path(native_ref["path"]).parent),
                "native_action_count": fields["native_action_count"],
                "native_terminal_confirmed": fields["native_terminal_confirmed"],
                "residual_failures": [] if success else [failure],
                "diagnostics": copy.deepcopy(raw.get("diagnostics", {})),
                "final_program": final, "reusable_program": reusable_program,
                "verification_program_unchanged": verification_program_unchanged,
                "skill_usage_reports": copy.deepcopy(raw.get("skill_usage_reports", [])),
                "native_trace_refs": [trace_ref]}

    @workflow_timed("trajectory.task_workflow", "orchestration")
    def __call__(self, *, task, engine, agent_profile, actor_dir, library,
                 library_snapshot=None, seed_skill_context=None):
        task = copy.deepcopy(dict(task))
        expected = "aspire_reference" if task.get("agent") == "aspire" else "offline_data_engine"
        if agent_profile != expected or task.get("agent_profile", expected) != expected:
            raise ValueError("native actor information profile does not match its agent")
        task.setdefault("agent_profile", expected)
        if task.get("split", "dev") != "dev":
            raise ValueError("development search may not consume held-out task evidence")
        root, workflow = Path(actor_dir), task.get("workflow", {})
        k, rounds = int(workflow.get("candidate_count", 8)), int(workflow.get("search_rounds", 4))
        seeds = tuple(task.get("search_seeds", [int(task["execution_seed"])]))
        if not seeds or any(type(seed) is not int for seed in seeds):
            raise ValueError("search requires preregistered integer development seeds")
        library_snapshot = copy.deepcopy(library_snapshot or [])
        seed_skill_context = copy.deepcopy(seed_skill_context or {})
        if agent_profile == "aspire_reference":
            from fede.eal.skill_seed import load_skill_context
            seed_skill_context = load_skill_context(task=task.get("task"), robot=task.get("robot"),
                                                   agent_profile="aspire_reference")
        with self._lock:
            self._tasks[task["task_id"]] = (task, seed_skill_context)
        used_ids, used_programs = {"initial"}, {_program_key(task["initial_program"])}

        def propose(context):
            for row in context.get("top_candidates", []):
                used_ids.add(row["candidate_id"])
                used_programs.add(_program_key(row["program"]))
            values = self.propose_candidates(task=copy.deepcopy(task), context=copy.deepcopy(context),
                seed_skill_context=copy.deepcopy(seed_skill_context),
                library_snapshot=copy.deepcopy(library_snapshot))
            candidates, prior_ids = [], frozenset(used_ids)
            for row in values:
                candidate = row if isinstance(row, Candidate) else Candidate(
                    row["candidate_id"], row["program"], tuple(row.get("parent_ids", ())))
                _identifier(candidate.candidate_id)
                key = _program_key(candidate.program)
                if candidate.candidate_id in used_ids or key in used_programs:
                    raise ValueError("candidate reuses a prior identifier or unchanged instructions")
                if any(parent not in prior_ids for parent in candidate.parent_ids):
                    raise ValueError("candidate refers to an unknown parent")
                candidates.append(candidate)
                used_ids.add(candidate.candidate_id)
                used_programs.add(key)
            return candidates

        def runner(*, candidate_id, program, seeds, **_):
            outcomes = [self._execute(task=task, program=program, candidate_id=candidate_id,
                output=root / "search_native" / candidate_id / f"seed_{seed}", purpose="search", seed=seed,
                library_snapshot=library_snapshot, seed_skill_context=seed_skill_context, engine=engine)
                for seed in seeds]
            reusable = {row["reusable_program"] for row in outcomes if row.get("reusable_program")}
            return {"score": sum(row["score"] for row in outcomes) / len(outcomes),
                    "derived_program": next(iter(reusable)) if len(reusable) == 1 and all(row.get("reusable_program") for row in outcomes) else None,
                    "task_success": all(row["task_success"] for row in outcomes),
                    "residual_failures": sorted({failure for row in outcomes for failure in row["residual_failures"]}),
                    'observed_program_failures':[event for row in outcomes
                        for event in row.get('diagnostics',{}).get('program_failure_evidence',[])],
                    # Reuse the actual root summaries already recorded above.
                    # The engine's traces path publishes them idempotently and
                    # propagates their references into search iteration evidence.
                    "traces": [PrimitiveTrace(**{key: value for key, value in json.loads(Path(ref).read_text()).items()
                                                if key != "schema"})
                               for row in outcomes for ref in row["native_trace_refs"]],
                    "seed_results": outcomes}

        search = EvolutionarySearch(engine, _FrozenLibrary(library_snapshot, task=task.get("task"), robot=task.get("robot")), root / "evolution", k=k, rounds=rounds)
        evolution = search.search(actor_id=str(task.get("agent", "actor")), task_id=task["task_id"],
            seeds=seeds, initial=Candidate("initial", task["initial_program"]), propose=propose, runner=runner)
        write_once(root / "evolution_result.json", evolution)
        best = evolution["best"]
        evaluation = self._execute(task=task, program=best["program"], candidate_id="selected_evaluation",
            output=root / "evaluation", purpose="evaluation", seed=int(task.get("evaluation_seed", task["execution_seed"])),
            library_snapshot=library_snapshot, seed_skill_context=seed_skill_context, engine=engine)
        selected_program = evaluation.get("reusable_program") or best["program"]
        selected_id = (best["candidate_id"] + ".evaluation_repair." + hashlib.sha256(selected_program.encode()).hexdigest()[:12]
                       if evaluation.get("reusable_program") else best["candidate_id"])
        selected_record = {"schema": "fede.eal.derived_task_program.v1", "candidate_id": selected_id,
            "parent_candidate_id": best["candidate_id"] if selected_id != best["candidate_id"] else None,
            "program": selected_program, "program_sha256": "sha256:" + hashlib.sha256(selected_program.encode()).hexdigest(),
            "discovery_native_result_ref": evaluation["native_result_ref"],
            "actual_final_program": evaluation.get("final_program"),
            "imports_memory": False, "imports_physical_prefix": False, "imports_simulator_state": False}
        write_once(root / "selected_task_program.json", selected_record)
        with timing_span("skill.extract_proposal", category="skill", task_id=task["task_id"], agent=task.get("agent"), robot=task.get("robot")) as skill_timing:
            proposals = []
            initial_result = evolution["history"][0]["result"]
            failures = [*initial_result.get('residual_failures',[]),
                        *[str(event.get('error_type'))+': '+str(event.get('error'))
                          for event in initial_result.get('observed_program_failures',[])]]
            if (task.get("allow_skill_proposals", True) and evaluation["task_success"]
                    and failures and selected_id != "initial"):
                try:
                    plan = json.loads(selected_program)
                except json.JSONDecodeError:
                    plan = {}
                instructions = plan.get("instructions") if isinstance(plan, dict) else None
                if isinstance(instructions, list) and instructions and all(isinstance(x, str) for x in instructions):
                    suffix = hashlib.sha256((task["task_id"] + best["program"]).encode()).hexdigest()[:16]
                    definition = {
                        "kind": "debug", "failure_signature": "; ".join(failures),
                        "when_to_apply": "; ".join(failures), "repair_strategy": "\n".join(instructions),
                        "scope": {"task": [task.get("task", task["task_id"])], "robot": [task["robot"]]},
                        "postconditions": "authoritative native task success after physical actions",
                        "failure_exits": ["stop on infrastructure failure; do not manufacture success"],
                        "source_examples": [evaluation["physical_episode_id"]],
                        "counterexamples": [row["physical_episode_id"] for row in initial_result["seed_results"]]}
                    if self.extract_repair_skill is not None:
                        definition = self.extract_repair_skill(task=copy.deepcopy(task),
                            initial_program=task['initial_program'],selected_program=selected_program,
                            initial_failures=copy.deepcopy(failures),evaluation=copy.deepcopy(evaluation))
                    proposals.append({"skill_id": f"native_repair_{suffix}", "definition": definition,
                        "source_task": task["task_id"], "source_candidate": best["candidate_id"],
                        "evidence_refs": [evaluation["native_result_ref"], evaluation["comparison_result_ref"],
                                          *[row["native_result_ref"] for row in initial_result["seed_results"]]]})
            skill_timing["metrics"]["proposals_generated"] = len(proposals)
        def usage_reports(outcome):
            return [{**copy.deepcopy(report),'usage_physical_episode_id':outcome['physical_episode_id'],
                     'usage_native_result_ref':outcome['native_result_ref'],
                     'usage_comparison_result_ref':outcome['comparison_result_ref']}
                    for report in outcome.get('skill_usage_reports',[])]
        result = {"schema": "fede.eal.full_workflow.native_actor_result.v2", "task_id": task["task_id"],
                  "backward_transfer": task.get("backward_transfer", False),
                  "agent": task.get("agent"), "robot": task.get("robot"), **evaluation,
                  "score": 1.0 if evaluation["task_success"] else 0.0,
                  "status": "success" if evaluation["task_success"] else "failed",
                  "selected_candidate_id": selected_id,
                  "selected_program": selected_program,
                  "selected_task_program_ref": file_ref(root / "selected_task_program.json"),
                  "input_selected_program": best["program"],
                  "evolution_result_ref": file_ref(root / "evolution_result.json"),
                  "candidate_count_executed": sum(not row["result"].get("derived_from_same_physical_root") for row in evolution["history"]),
                  "skill_proposals": proposals,
                  "skill_usage_reports": [report for row in evolution["history"]
                      if not row["result"].get("derived_from_same_physical_root")
                      for outcome in row["result"].get("seed_results", [])
                      for report in usage_reports(outcome)] + usage_reports(evaluation),
                  "score_semantics": "fresh selected-program evaluation; search roots excluded"}
        write_once(root / "actor_result.json", result)
        return result

    @workflow_timed("skill.verifier", "skill")
    def verify(self, *, task_id, proposal, candidate, engine, library, agent_profile):
        if self.reconstruct_program is None:
            return {"passed": False, "reason": "independent program reconstruction callback unavailable"}
        task, seed_context = copy.deepcopy(self._tasks[task_id])
        task.pop("initial_program", None)
        task.pop("development_evidence", None)
        definition = copy.deepcopy(candidate["definition"])
        seeds = task.get("verification_seeds", [int(task["execution_seed"]) + i for i in range(1, 6)])
        if len(seeds) != 5 or len(set(seeds)) != 5 or any(type(seed) is not int for seed in seeds):
            raise ValueError("skill verification requires five distinct development seeds")
        root = self.output / "verification" / candidate["skill_id"] / f"v{candidate['version']}"
        snapshot = library.retrieve(task_id=task.get("task", task_id), robot=task.get("robot"), limit=10_000)
        all_outcomes, prior, passes, program_attempts = [], [], 0, []
        for attempt in range(2):
            program = self.reconstruct_program(task=copy.deepcopy(task), skill_definition=copy.deepcopy(definition),
                library_snapshot=copy.deepcopy(snapshot), seed_skill_context=copy.deepcopy(seed_context),
                attempt=attempt, prior_feedback=copy.deepcopy(prior))
            from tools.fede.focused_full_workflow import task_program
            plan = task_program(program)
            if not isinstance(plan.get("source"), str):
                raise ValueError("skill verification requires one complete reconstructed source per attempt")
            outcomes = [self._execute(task=task, program=program, candidate_id=f"verify_a{attempt}_s{seed}",
                output=root / f"attempt_{attempt}" / f"seed_{seed}", purpose="skill_verification", seed=seed,
                library_snapshot=snapshot, seed_skill_context=seed_context, engine=engine) for seed in seeds]
            all_outcomes.extend(outcomes)
            passes = sum(row["task_success"] and row["verification_program_unchanged"] is True for row in outcomes)
            program_attempts.append({"attempt": attempt + 1,
                "program_sha256": "sha256:" + hashlib.sha256(program.encode()).hexdigest(),
                "source_sha256": "sha256:" + hashlib.sha256(plan["source"].encode()).hexdigest(),
                "passes": passes,
                "seed_results": [{"seed": seed, "physical_episode_id": row["physical_episode_id"],
                    "task_success": row["task_success"],
                    "program_unchanged": row["verification_program_unchanged"],
                    "counts_as_verification_pass": row["task_success"] and row["verification_program_unchanged"] is True}
                    for seed, row in zip(seeds, outcomes)]})
            prior = [{"seed": seed, "residual_failures": row["residual_failures"], "diagnostics": row["diagnostics"],
                      "verification_program_unchanged": row["verification_program_unchanged"]}
                     for seed, row in zip(seeds, outcomes)]
            if passes >= 4:
                break
        refs = [row["native_result_ref"] for row in all_outcomes]
        report = {"schema": "fede.eal.independent_skill_verification.v1", "validation_unit": "individual_skill",
                  "skill_id": candidate["skill_id"], "version": candidate["version"],
                  "skill_hash": candidate["skill_hash"], "scope": definition["scope"],
                  "independent_validation": True, "independent_session_id": str(root.resolve()),
                  "native_execution_verified": passes >= 4,
                  "synthetic": False, "passed": passes >= 4, "evidence_refs": refs,
                  "verification_seeds": seeds, "attempt_limit": 2, "attempts_used": attempt + 1,
                  "passes": passes, "pass_criterion": "at least 4 of 5 on one program attempt",
                  "program_attempts": program_attempts,
                  "seed_local_model_repairs_allowed": False,
                  "proposer_program_provided": False, "outcomes": all_outcomes}
        write_once(root / "verification_report.json", report)
        return {**report, "report_ref": file_ref(root / "verification_report.json")}
