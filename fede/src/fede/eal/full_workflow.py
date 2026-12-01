"""ASPIRE-style coordinator/actor workflow primitives for EAL campaigns.

The native EAL backend remains authoritative for physics, actions, and frozen
predicates.  This module supplies the outer workflow missing from the focused
runner: primitive traces, verifier-gated skills, candidate evolution,
curriculum ordering, and backward transfer.  CaP and ASPIRE inject their own
actor/provider callbacks, so CaP keeps its offline world-fact access.
"""
from __future__ import annotations

import copy
import concurrent.futures
import inspect
import hashlib
import json
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..rsi.curriculum import curriculum_weights
from .timing import timing_span
from .workflow_timing import workflow_timed

SCHEMA = "fede.eal.full_workflow.v1"


def _safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("non-finite workflow evidence")
        return value
    if isinstance(value, Mapping):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    raise TypeError(f"workflow evidence is not JSON-safe: {type(value).__name__}")


def _hash(value: Any) -> str:
    data = json.dumps(_safe(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _skill_hash(value: Mapping[str, Any]) -> str:
    """Hash immutable implementation identity, excluding lifecycle metadata."""
    return _hash({k: v for k, v in value.items()
                  if k not in {"skill_hash", "status", "verification", "release_reason"}})


def _write_once(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    part = path.with_suffix(path.suffix + ".part")
    part.write_text(json.dumps(_safe(value), ensure_ascii=False, sort_keys=True,
                               indent=2) + "\n", encoding="utf-8")
    part.replace(path)


@dataclass(frozen=True)
class PrimitiveTrace:
    """Actor-facing trace for one perception/planning/grasp/control call."""

    actor_id: str
    task_id: str
    candidate_id: str
    primitive_id: str
    api: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    outputs: Mapping[str, Any] = field(default_factory=dict)
    status: str = "ok"
    failure_signature: str | None = None
    multimodal_refs: tuple[Mapping[str, Any], ...] = ()
    start_tick: int | None = None
    end_tick: int | None = None
    trace_id: str = ""

    def as_dict(self) -> dict[str, Any]:
        row = {"schema": "fede.eal.primitive_trace.v1", "actor_id": self.actor_id,
               "task_id": self.task_id, "candidate_id": self.candidate_id,
               "primitive_id": self.primitive_id, "api": self.api,
               "inputs": _safe(self.inputs), "outputs": _safe(self.outputs),
               "status": self.status, "failure_signature": self.failure_signature,
               "multimodal_refs": _safe(list(self.multimodal_refs)),
               "start_tick": self.start_tick, "end_tick": self.end_tick}
        row["trace_id"] = self.trace_id or _hash(row)
        return row


class RobotExecutionEngine:
    """Trace-producing adapter around a caller-owned native execution callback."""

    def __init__(self, output: str | Path):
        self.output = Path(output)
        self.trace_root = self.output / "primitive_traces"
        self.trace_root.mkdir(parents=True, exist_ok=True)

    def record(self, trace: PrimitiveTrace) -> str:
        row = trace.as_dict()
        path = self.trace_root / f"{row['trace_id'].removeprefix('sha256:')}.json"
        if not path.exists():
            _write_once(path, row)
        elif _hash(json.loads(path.read_text())) != _hash(row):
            raise ValueError("primitive trace identity collision")
        return str(path.resolve())

    @workflow_timed("search.candidate_execution", "search")
    def execute(self, *, actor_id: str, task_id: str, candidate_id: str,
                program: str, seeds: Sequence[int], runner: Callable[..., Mapping[str, Any]]) -> dict[str, Any]:
        """Run a candidate through the existing native engine.

        The callback returns JSON-safe result fields and may include ``traces``
        containing PrimitiveTrace objects/dicts, residual failures, and native
        receipt references. It still owns native actions and task predicates.
        """
        raw = runner(actor_id=actor_id, task_id=task_id, candidate_id=candidate_id,
                     program=program, seeds=tuple(seeds), trace_engine=self)
        if not isinstance(raw, Mapping):
            raise TypeError("native execution callback must return a mapping")
        refs = []
        for item in raw.get("traces", ()):
            trace = item if isinstance(item, PrimitiveTrace) else PrimitiveTrace(**dict(item))
            refs.append(self.record(trace))
        result = dict(raw)
        result.pop("traces", None)
        result.update(candidate_id=candidate_id, task_id=task_id, seeds=list(seeds), trace_refs=refs)
        result["result_hash"] = _hash(result)
        return _safe(result)


class SkillLibraryView:
    """Read-only actor view of the coordinator-owned shared library."""

    def __init__(self, library: "SharedSkillLibrary"):
        self._library = library

    def retrieve(self, **kwargs):
        return self._library.retrieve(**kwargs)

    def retrieval_context(self, **kwargs):
        if self._library.native_registry is not None:
            return self._library.native_registry.retrieval_context(**kwargs)
        return {"schema": "fede.eal.skill_retrieval_context.v1",
                "skills": self.retrieve(**kwargs)}

    @property
    def manifest_path(self):
        return self._library.manifest_path


class SharedSkillLibrary:
    """Append-only skill store with verifier-gated release and retrieval."""

    def __init__(self, root: str | Path, *, archive: str | Path | None = None):
        self.root = Path(root)
        (self.root / "skills").mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "library_manifest.json"
        # Full research campaigns pass their RoundArchive root here.  Reuse
        # the existing evidence-bound SkillRegistry in that mode; the small
        # local store remains useful for CPU workflow tests and previews.
        self.native_registry = None
        if archive is not None:
            from ..rsi.agent_updates import SkillRegistry
            self.native_registry = SkillRegistry(archive)
        self._refresh_manifest()

    def _directory(self, skill_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", skill_id):
            raise ValueError("unsafe skill id")
        return self.root / "skills" / skill_id

    def read_only(self) -> SkillLibraryView:
        """Return the only library interface an actor should receive."""
        return SkillLibraryView(self)

    def _versions(self, skill_id: str) -> list[dict[str, Any]]:
        rows = []
        for path in sorted((self._directory(skill_id) / "versions").glob("*.json")):
            row = json.loads(path.read_text())
            if _skill_hash(row) != row.get("skill_hash"):
                raise ValueError("skill hash mismatch")
            rows.append(row)
        return rows

    def propose(self, skill_id: str, definition: Mapping[str, Any], *, evidence_refs: Sequence[Mapping[str, Any]],
                source_task: str, source_candidate: str, parent_version: int | None = None) -> dict[str, Any]:
        required = {"failure_signature", "when_to_apply", "repair_strategy", "scope"}
        if not required.issubset(definition):
            raise ValueError("skill lacks failure signature, trigger, repair, or scope")
        if self.native_registry is not None:
            scope = definition["scope"]
            if isinstance(scope, str):
                scope = {"task": [scope]}
            if not isinstance(scope, Mapping):
                raise ValueError("native Skill scope must be a mapping")
            typed = {"kind": definition.get("kind", "debug"), "scope": copy.deepcopy(dict(scope)),
                     "implementation": definition["repair_strategy"],
                     "preconditions": definition["when_to_apply"],
                     "postconditions": definition.get("postconditions", "native task predicate"),
                     "failure_exits": definition.get("failure_exits", []),
                     "source_examples": definition.get("source_examples", [source_candidate]),
                     "counterexamples": definition.get("counterexamples", [])}
            return self.native_registry.register(skill_id, typed, evidence_refs=evidence_refs, parent_version=parent_version)
        version = len(self._versions(skill_id)) + 1
        if version > 1 and parent_version is None:
            raise ValueError("skill revision requires parent_version")
        if parent_version is not None and not any(row["version"] == parent_version for row in self._versions(skill_id)):
            raise ValueError("unknown skill parent_version")
        identity = {"schema": "fede.eal.skill_revision.v1", "skill_id": skill_id,
                    "version": version, "status": "under_test", "source_task": source_task,
                    "source_candidate": source_candidate, "definition": copy.deepcopy(dict(definition)),
                    "evidence_refs": copy.deepcopy(list(evidence_refs))}
        if parent_version is not None:
            identity["parent_version"] = parent_version
        row = {**identity, "skill_hash": _skill_hash(identity)}
        _write_once(self._directory(skill_id) / "versions" / f"{version:06d}.json", row)
        self._refresh_manifest()
        return row

    def verify(self, skill_id: str, version: int, report: Mapping[str, Any]) -> dict[str, Any]:
        if self.native_registry is not None:
            report_ref = report.get("report_ref")
            if not isinstance(report_ref, Mapping):
                raise ValueError("native skill verification requires a hash-bound report_ref")
            return self.native_registry.verify(skill_id, version, report_ref)
        row = next((x for x in self._versions(skill_id) if x["version"] == version), None)
        if row is None or row["status"] != "under_test":
            raise ValueError("only an under_test skill can be verified")
        checks = (report.get("independent_validation") is True,
                  report.get("native_execution_verified") is True,
                  report.get("synthetic") is not True,
                  report.get("passed") is True,
                  report.get("skill_hash") == row["skill_hash"])
        if not all(checks):
            raise ValueError("skill verifier did not reproduce native repair")
        row = {**row, "status": "verified", "verification": copy.deepcopy(dict(report))}
        path = self._directory(skill_id) / "versions" / f"{version:06d}.json"
        path.unlink()
        _write_once(path, row)
        self._refresh_manifest()
        return row

    def release(self, skill_id: str, version: int, *, reason: str,
                evidence_refs: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
        if not reason:
            raise ValueError("skill release requires a reason")
        if self.native_registry is not None:
            if not evidence_refs:
                raise ValueError("native skill release requires hash-bound evidence_refs")
            released = self.native_registry.transition(skill_id, version, "released",
                                                       reason=reason, evidence_refs=evidence_refs)
            self._refresh_manifest()
            return released
        row = next((x for x in self._versions(skill_id) if x["version"] == version), None)
        if row is None or row["status"] != "verified":
            raise ValueError("only independently verified skills can be released")
        row = {**row, "status": "released", "release_reason": reason}
        path = self._directory(skill_id) / "versions" / f"{version:06d}.json"
        path.unlink()
        _write_once(path, row)
        _write_once(self._directory(skill_id) / "active.json", {"version": version,
                                                                   "skill_hash": row["skill_hash"]})
        self._refresh_manifest()
        return row

    def retire(self, skill_id, version, *, reason, evidence_refs):
        if self.native_registry is None:
            raise ValueError("retirement requires the evidence-bound SkillRegistry")
        result = self.native_registry.transition(skill_id, version, "retired", reason=reason, evidence_refs=evidence_refs)
        self._refresh_manifest()
        return result

    def rollback(self, skill_id, version, *, reason, evidence_refs):
        if self.native_registry is None:
            raise ValueError("rollback requires the evidence-bound SkillRegistry")
        result = self.native_registry.rollback(skill_id, version, reason=reason, evidence_refs=evidence_refs)
        self._refresh_manifest()
        return result

    @workflow_timed("skill.retrieve", "skill")
    def retrieve(self, *, task_id: str, failure_signatures: Iterable[str] = (),
                 robot: str | None = None, limit: int = 8) -> list[dict[str, Any]]:
        if self.native_registry is not None:
            context = self.native_registry.retrieval_context(
                task=str(task_id) if task_id else None,
                robot=robot,
                failure_signature=" ".join(str(item) for item in failure_signatures),
                limit=limit,
            )
            return copy.deepcopy(context.get("skills", []))
        wanted = {str(x).lower() for x in failure_signatures}
        scored = []
        for directory in sorted((self.root / "skills").glob("*")):
            active = directory / "active.json"
            if not active.exists():
                continue
            pointer = json.loads(active.read_text())
            row = next((x for x in self._versions(directory.name) if x["version"] == pointer["version"]), None)
            if row is None or row.get("status") != "released":
                continue
            definition = row["definition"]
            signature = str(definition.get("failure_signature", "")).lower()
            scope = definition.get("scope", {})
            if isinstance(scope, Mapping):
                tasks = [scope["task"]] if isinstance(scope.get("task"), str) else scope.get("task", ())
                robots = [scope["robot"]] if isinstance(scope.get("robot"), str) else scope.get("robot", ())
                if task_id and tasks and task_id not in tasks:
                    continue
                if robot and robots and robot not in robots:
                    continue
            elif task_id and scope != task_id:
                continue
            score = (3 if signature in wanted else 0) + (1 if scope in ({}, task_id, {"task": task_id}) else 0)
            scored.append((score, row))
        scored.sort(key=lambda x: (-x[0], x[1]["skill_id"], x[1]["version"]))
        return [copy.deepcopy(row) for _, row in scored[:limit]]

    def _refresh_manifest(self) -> None:
        released = []
        if self.native_registry is not None:
            for directory in sorted(self.native_registry.root.glob("*")):
                if not directory.is_dir() or directory.name.startswith("."):
                    continue
                try:
                    active = self.native_registry.active(directory.name)
                except (FileNotFoundError, ValueError):
                    continue
                if active is not None and active.get("status") == "released":
                    released.append({"skill_id": active["skill_id"], "version": active["version"],
                                     "skill_hash": active["skill_hash"]})
        else:
            for directory in sorted((self.root / "skills").glob("*")):
                active = directory / "active.json"
                if active.exists():
                    released.append({"skill_id": directory.name, **json.loads(active.read_text())})
        value = {"schema": "fede.eal.skill_library.v1", "updated_unix": time.time(), "released": released}
        part = self.manifest_path.with_suffix(".tmp")
        part.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
        part.replace(self.manifest_path)


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    program: str
    parent_ids: tuple[str, ...] = ()
    score: float | None = None
    result: Mapping[str, Any] = field(default_factory=dict)

    @property
    def program_hash(self) -> str:
        return _hash(self.program)


class EvolutionarySearch:
    """Algorithm-1 style population search over the native engine."""

    def __init__(self, engine: RobotExecutionEngine, library: SharedSkillLibrary,
                 output: str | Path, *, k: int = 8, rounds: int = 5, threshold: float = 1.0):
        if k < 1 or rounds < 1:
            raise ValueError("evolutionary search requires positive k and rounds")
        self.engine, self.library = engine, library
        self.output, self.k, self.rounds, self.threshold = Path(output), k, rounds, threshold
        self.output.mkdir(parents=True, exist_ok=True)

    @workflow_timed("search.evolution", "search")
    def search(self, *, actor_id: str, task_id: str, seeds: Sequence[int], initial: Candidate,
               propose: Callable[[Mapping[str, Any]], Sequence[Candidate]], runner: Callable[..., Mapping[str, Any]],
               extract_skills: Callable[[Sequence[Candidate]], Sequence[Mapping[str, Any]]] | None = None) -> dict[str, Any]:
        history: list[Candidate] = []

        def current_programs():
            superseded = {c.result['input_candidate_id'] for c in history
                          if c.result.get('derived_from_same_physical_root') is True}
            return [c for c in history if c.candidate_id not in superseded]

        def execute(candidate: Candidate) -> Candidate:
            result = self.engine.execute(actor_id=actor_id, task_id=task_id, candidate_id=candidate.candidate_id,
                                         program=candidate.program, seeds=seeds, runner=runner)
            evaluated = Candidate(candidate.candidate_id, candidate.program, candidate.parent_ids,
                                  float(result.get("score", 0.0)), result)
            history.append(evaluated)
            derived = result.get("derived_program")
            if isinstance(derived, str) and derived != candidate.program:
                # Preserve the immutable input candidate and explicitly name
                # the resulting source. Its score is discovery evidence from
                # the parent's physical roots, then fresh evaluation is still
                # mandatory before it becomes a task result.
                identity = candidate.candidate_id + ".repair." + _hash(derived)[7:19]
                derived_result = {**copy.deepcopy(result), "derived_from_same_physical_root": True,
                                  "input_candidate_id": candidate.candidate_id,
                                  "score_semantics": "discovery score; requires fresh evaluation"}
                evaluated = Candidate(identity, derived, (candidate.candidate_id,), evaluated.score, derived_result)
                history.append(evaluated)
            return evaluated

        best = execute(initial)
        for index in range(self.rounds):
            # The initial physical candidate is already evaluated. Respect the
            # same convergence threshold before proposing another population;
            # the actor still performs its separate fresh evaluation afterward.
            if (best.score or 0.0) >= self.threshold:
                break
            top = sorted(current_programs(), key=lambda c: (c.score or 0.0, c.candidate_id), reverse=True)[:3]
            context = {"task_id": task_id, "round": index, "k": self.k,
                       "top_candidates": [c.__dict__ for c in top],
                       "residual_failure_traces": [c.result.get("residual_failures", []) for c in top],
                       "skills": self.library.retrieve(task_id=task_id,
                           failure_signatures=[f for c in top for f in c.result.get("residual_failures", [])])}
            with timing_span("search.population_proposal", category="search", task_id=task_id, search_iteration=index, candidate_count=self.k):
                proposed = list(propose(context))
            if len(proposed) != self.k:
                raise ValueError(f"proposal callback returned {len(proposed)} candidates, expected {self.k}")
            if any(not isinstance(candidate, Candidate) for candidate in proposed):
                raise TypeError("evolutionary proposals must be Candidate records")
            if len({candidate.candidate_id for candidate in proposed}) != self.k:
                raise ValueError("evolutionary proposals must have distinct candidate ids")
            if len({candidate.program_hash for candidate in proposed}) != self.k:
                raise ValueError("evolutionary proposals must contain diverse programs")
            with timing_span("search.population_evaluation", category="search", task_id=task_id, search_iteration=index, candidate_count=self.k):
                evaluated = [execute(c) for c in proposed]
            with timing_span("search.selection", category="search", task_id=task_id, search_iteration=index):
                winner = max(evaluated, key=lambda c: c.score or 0.0)
            if (winner.score or 0.0) > (best.score or 0.0):
                best = winner
            _write_once(self.output / f"iteration_{index:04d}.json", {
                "schema": "fede.eal.evolution_iteration.v1", "round": index,
                "candidate_ids": [c.candidate_id for c in evaluated], "winner": winner.__dict__,
                "best": best.__dict__, "trace_refs": [ref for c in evaluated for ref in c.result.get("trace_refs", [])]})
            if (best.score or 0.0) >= self.threshold:
                break
        proposals = list(extract_skills(current_programs()) if extract_skills else ())
        return {"schema": "fede.eal.evolution_result.v1", "task_id": task_id,
                "best": best.__dict__, "history": [c.__dict__ for c in history],
                "skill_proposals": [_safe(p) for p in proposals]}


class Coordinator:
    """Task curriculum and backward-transfer coordinator."""

    def __init__(self, output: str | Path, *, library: SharedSkillLibrary,
                 engine: RobotExecutionEngine, agent_profile: str,
                 actor_parallelism: int = 1):
        if agent_profile not in {"offline_data_engine", "aspire_reference"}:
            raise ValueError("unknown workflow agent profile")
        self.output, self.library, self.engine = Path(output), library, engine
        self.agent_profile = agent_profile
        if type(actor_parallelism) is not int or actor_parallelism < 1:
            raise ValueError("actor_parallelism must be a positive integer")
        self.actor_parallelism = actor_parallelism
        self.output.mkdir(parents=True, exist_ok=True)

    def _admit_skill_proposals(self, rows: Sequence[Mapping[str, Any]], *, verifier=None) -> list[dict[str, Any]]:
        """Promote only independently verified actor proposals.

        Actors may return repair knowledge, but they do not get to mutate the
        shared library's released view.  The coordinator performs the paper's
        proposal -> independent verification -> release sequence after the
        actor frontier has joined.  A rejected proposal is retained as a
        bounded diagnostic and is never made retrievable.
        """
        proposals = []
        for row in rows:
            value = row.get("skill_proposals", ())
            if not value and isinstance(row.get("evolution_result"), Mapping):
                value = row["evolution_result"].get("skill_proposals", ())
            if isinstance(value, Mapping):
                value = [value]
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                proposals.extend((row, item) for item in value if isinstance(item, Mapping))
        admissions: list[dict[str, Any]] = []
        for source, proposal in proposals:
            skill_id = proposal.get("skill_id")
            definition = proposal.get("definition")
            evidence_refs = proposal.get("evidence_refs", ())
            verification = proposal.get("verification")
            if not isinstance(skill_id, str) or not isinstance(definition, Mapping):
                admissions.append({"status": "rejected", "reason": "malformed_skill_proposal",
                                   "task_id": source.get("task_id")})
                continue
            if self.library.native_registry is not None and verifier is None:
                admissions.append({"status": "rejected", "skill_id": skill_id,
                                   "reason": "independent_verifier_required",
                                   "task_id": source.get("task_id")})
                continue
            if verifier is None and not isinstance(verification, Mapping):
                admissions.append({"status": "rejected", "skill_id": skill_id,
                                   "reason": "missing_independent_verification",
                                   "task_id": source.get("task_id")})
                continue
            try:
                with timing_span("skill.register_proposal", category="skill", skill_id=skill_id, task_id=source.get("task_id")):
                    candidate = self.library.propose(
                        skill_id, definition, evidence_refs=evidence_refs,
                        source_task=str(proposal.get("source_task", source.get("task_id", ""))),
                        source_candidate=str(proposal.get("source_candidate", "")),
                        parent_version=proposal.get("parent_version"),
                    )
                version = int(candidate["version"])
                if verifier is not None:
                    verifier_kwargs = {
                        "task_id": str(source.get("task_id", proposal.get("source_task", ""))),
                        "proposal": copy.deepcopy(proposal), "candidate": copy.deepcopy(candidate),
                        "library": self.library.read_only(), "engine": self.engine,
                        "agent_profile": self.agent_profile,
                    }
                    accepted = inspect.signature(verifier).parameters
                    accepts_kwargs = any(parameter.kind is inspect.Parameter.VAR_KEYWORD
                                         for parameter in accepted.values())
                    with timing_span("skill.independent_verification", category="skill", skill_id=skill_id,
                                     skill_version=version, task_id=source.get("task_id")):
                        verification = _safe(verifier(**{key: value for key, value in verifier_kwargs.items()
                                                         if key in accepted or accepts_kwargs}))
                if not isinstance(verification, Mapping):
                    raise ValueError("independent verifier returned no report")
                with timing_span("skill.verify_evidence", category="skill", skill_id=skill_id, skill_version=version):
                    verified = self.library.verify(skill_id, version, verification)
                release_refs = proposal.get("release_evidence_refs") or verification.get("evidence_refs") or evidence_refs
                with timing_span("skill.release", category="skill", skill_id=skill_id, skill_version=version):
                    released = self.library.release(
                        skill_id, version,
                        reason=str(proposal.get("release_reason", "independent native verifier reproduced repair")),
                        evidence_refs=release_refs,
                    )
                admissions.append({"status": "released", "skill_id": skill_id,
                                   "version": version, "skill_hash": released.get("skill_hash"),
                                   "task_id": source.get("task_id"),
                                   "verification": verified.get("status")})
            except (OSError, TypeError, ValueError, KeyError) as exc:
                admissions.append({"status": "rejected", "skill_id": skill_id,
                                   "task_id": source.get("task_id"),
                                   "reason": f"{type(exc).__name__}: {exc}"})
        return admissions

    def admit_skill_proposals(self, rows: Sequence[Mapping[str, Any]], *, verifier=None) -> list[dict[str, Any]]:
        """Admit after a caller seals a multi-profile development round."""
        return self._admit_skill_proposals(rows, verifier=verifier)

    def maintain_skills(self, rows, *, seal_ref, revise=None, verifier=None):
        from .skill_maintenance import maintain
        return maintain(self, rows, seal_ref=seal_ref, revise=revise, verifier=verifier)

    @workflow_timed("workflow.coordinator", "orchestration")
    def run(self, tasks: Sequence[Mapping[str, Any]], *, actor: Callable[..., Mapping[str, Any]],
            verifier: Callable[..., Mapping[str, Any]] | None = None,
            retry_threshold: float = 0.5, defer_skill_admission: bool = False) -> dict[str, Any]:
        if not tasks:
            raise ValueError("coordinator requires at least one task")
        if defer_skill_admission and retry_threshold > 0:
            raise ValueError("deferred skill admission requires deferred backward transfer (retry_threshold=0)")
        _write_once(self.output / "coordinator_manifest.json", {
            "schema": "fede.eal.coordinator_manifest.v1",
            "agent_profile": self.agent_profile,
            "task_ids": [str(task.get("task_id")) for task in tasks],
            "actor_parallelism": self.actor_parallelism,
            "independent_verifier": verifier is not None,
            "candidate_count": [task.get("workflow", {}).get("candidate_count") for task in tasks],
            "search_rounds": [task.get("workflow", {}).get("search_rounds") for task in tasks],
            "retry_threshold": retry_threshold,
            "admissions_deferred": defer_skill_admission,
            "library_manifest": str(self.library.manifest_path.resolve()),
        })
        rows, rates = [], {str(t["task_id"]): float(t.get("prior_success_rate", 0.0)) for t in tasks}
        pending = [copy.deepcopy(dict(t)) for t in tasks]
        curriculum_order: list[str] = []
        while pending:
            pending_rates = {str(t["task_id"]): rates[str(t["task_id"])] for t in pending}
            # A floor of 1/N consumes all probability mass and silently makes
            # the curriculum uniform. Reserve only 10% for minimum coverage.
            weights = curriculum_weights(pending_rates, min_share=.1 / len(pending))
            # The coordinator selects a curriculum frontier, then dispatches
            # that frontier as independent actors against one immutable
            # library snapshot.  Promotions occur only after all actors return.
            frontier = sorted(pending, key=lambda t: (-weights.get(str(t["task_id"]), 0.0), str(t["task_id"])))
            frontier = frontier[:self.actor_parallelism]
            pending = [task for task in pending if task not in frontier]
            curriculum_order.extend(str(task["task_id"]) for task in frontier)

            def run_actor(task):
                from .skill_seed import load_skill_context
                seed_context = (copy.deepcopy(task["seed_skill_context"]) if "seed_skill_context" in task
                    else load_skill_context(task=str(task.get("task", task.get("task_id", ""))),
                                            robot=task.get("robot")))
                actor_dir = self.output / "actors" / str(task["task_id"])
                actor_engine = RobotExecutionEngine(actor_dir / "execution_engine")
                kwargs = {"task": task, "library": self.library.read_only(), "engine": actor_engine,
                          "agent_profile": self.agent_profile,
                          "library_snapshot": (copy.deepcopy(task["library_snapshot"]) if "library_snapshot" in task
                              else self.library.retrieve(
                              task_id=str(task.get("skill_scope", task.get("task", task["task_id"]))),
                              robot=task.get("robot"), limit=10_000)),
                          "seed_skill_context": seed_context,
                          "actor_dir": str(actor_dir.resolve())}
                accepted = inspect.signature(actor).parameters
                accepts_kwargs = any(parameter.kind is inspect.Parameter.VAR_KEYWORD
                                     for parameter in accepted.values())
                for optional in ("library_snapshot", "seed_skill_context", "actor_dir"):
                    if optional not in accepted and not accepts_kwargs:
                        kwargs.pop(optional, None)
                with timing_span("workflow.actor", category="orchestration", task_id=task["task_id"],
                                 agent=task.get("agent"), robot=task.get("robot")):
                    return _safe(actor(**kwargs))

            if len(frontier) == 1:
                completed = [run_actor(frontier[0])]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(frontier)) as pool:
                    completed = list(pool.map(run_actor, frontier))
            for task, result in zip(frontier, completed):
                rows.append(result)
                rates[str(task["task_id"])] = float(result.get("score", 0.0))
        # All primary actors have now joined.  The resulting released library
        # is therefore the only state visible to backward-transfer retries.
        skill_admissions = [] if defer_skill_admission else self._admit_skill_proposals(rows, verifier=verifier)
        backward = []
        for row in rows:
            if float(row.get("score", 0.0)) < retry_threshold:
                task = next(t for t in tasks if str(t["task_id"]) == str(row.get("task_id")))
                actor_dir = self.output / "backward_transfer" / str(task["task_id"])
                actor_engine = RobotExecutionEngine(actor_dir / "execution_engine")
                from .skill_seed import load_skill_context
                seed_context = (copy.deepcopy(task["seed_skill_context"]) if "seed_skill_context" in task
                    else load_skill_context(task=str(task.get("task", task.get("task_id", ""))),
                                            robot=task.get("robot")))
                kwargs = {"task": {**task, "backward_transfer": True}, "library": self.library.read_only(),
                          "engine": actor_engine, "agent_profile": self.agent_profile,
                          "library_snapshot": self.library.retrieve(
                              task_id=str(task.get("skill_scope", task.get("task", task["task_id"]))),
                              robot=task.get("robot"), limit=10_000),
                          "seed_skill_context": seed_context,
                          "actor_dir": str(actor_dir.resolve())}
                accepted = inspect.signature(actor).parameters
                accepts_kwargs = any(parameter.kind is inspect.Parameter.VAR_KEYWORD
                                     for parameter in accepted.values())
                for optional in ("library_snapshot", "seed_skill_context", "actor_dir"):
                    if optional not in accepted and not accepts_kwargs:
                        kwargs.pop(optional, None)
                with timing_span("workflow.backward_transfer", category="orchestration", task_id=task["task_id"],
                                 agent=task.get("agent"), robot=task.get("robot")):
                    backward.append(_safe(actor(**kwargs)))
        result = {"schema": SCHEMA, "agent_profile": self.agent_profile, "tasks": rows,
                  "skill_admissions": skill_admissions, "backward_transfer": backward,
                  "admissions_deferred": defer_skill_admission,
                  "curriculum_order": curriculum_order, "actor_parallelism": self.actor_parallelism,
                  "library_manifest": str(self.library.manifest_path.resolve())}
        _write_once(self.output / "workflow_result.json", result)
        return result
