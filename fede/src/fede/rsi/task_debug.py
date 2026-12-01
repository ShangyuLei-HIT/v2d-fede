"""Backend-independent, task-local program learning with a sealed holdout.

This module records evidence; it neither executes policies nor judges physical
success. Native backend receipts supply ``success``. Test results deliberately
have no ingestion API, and reset trials are always independent physical roots.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _hash(value: Any) -> str:
    return "sha256:" + hashlib.sha256(_json(value).encode()).hexdigest()


def _write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(_json(value) + "\n")
    temporary.replace(path)


@dataclass(frozen=True)
class TaskDebugProtocol:
    task: str
    train_seeds: tuple[int, ...] = tuple(range(101, 126))
    selection_seeds: tuple[int, ...] = tuple(range(126, 151))
    test_seeds: tuple[int, ...] = tuple(range(1, 101))
    max_revisions: int = 8
    max_episodes: int = 500
    max_provider_calls: int = 32
    max_input_tokens: int = 1_000_000
    max_output_tokens: int = 200_000
    max_sim_steps: int = 2_000_000
    max_wall_seconds: float = 86_400
    min_skill_verification_seeds: int = 5
    backend: str = "aspire_robosuite"
    backend_version: str = ""
    evaluator_hash: str = ""
    model: str = ""

    def __post_init__(self):
        if not self.task or not isinstance(self.task, str):
            raise ValueError("a task identity is required")
        partitions = []
        for name, expected in (("train_seeds", tuple(range(101, 126))),
                               ("selection_seeds", tuple(range(126, 151))),
                               ("test_seeds", tuple(range(1, 101)))):
            actual = tuple(getattr(self, name))
            # ASPIRE is a versioned adapter protocol. Other backends may bind
            # their own disjoint case indices without inheriting its seed map.
            if self.backend == "aspire_robosuite" and actual != expected:
                raise ValueError(f"{name} differs from the frozen Robosuite partition")
            if any(type(seed) is not int or seed < 0 for seed in actual) or len(set(actual)) != len(actual):
                raise ValueError(f"{name} requires unique nonnegative integer case indices")
            object.__setattr__(self, name, actual)
            partitions.append(set(actual))
        if not self.train_seeds or any(partitions[a] & partitions[b] for a, b in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("development and holdout partitions must be disjoint and training nonempty")
        for name, value in self.limits.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"budget {name} must be finite and positive")
            if name != "wall_seconds" and type(value) is not int:
                raise ValueError(f"budget {name} must be an integer")
        if not 1 <= self.min_skill_verification_seeds <= len(self.train_seeds):
            raise ValueError("invalid independent Skill verification seed count")

    @property
    def limits(self) -> dict[str, int | float]:
        return {name: getattr(self, "max_" + name) for name in (
            "revisions", "episodes", "provider_calls", "input_tokens", "output_tokens",
            "sim_steps", "wall_seconds")}

    def as_dict(self) -> dict[str, Any]:
        return json.loads(_json(asdict(self)))


@dataclass(frozen=True)
class TaskProgramRevision:
    revision_id: str
    version: int
    task: str
    source: str
    source_hash: str
    revision_hash: str
    parent_revision_id: str | None
    hypothesis_json: str

    @property
    def hypothesis(self) -> dict[str, Any]:
        return json.loads(self.hypothesis_json)

    def as_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["hypothesis"] = result.pop("hypothesis_json")
        result["hypothesis"] = json.loads(result["hypothesis"])
        return result


class TaskDebugSession:
    """Single-writer immutable lineage, physical trial ledger, and retention gate.

    ``record_episode`` consumes one episode budget unit; callers must check the
    remaining budget before starting a simulator. Other spending is charged by
    ``charge_budget``. A native policy failure is complete evidence; simulator
    outages use ``execution_complete=False`` and never support a promotion.
    """

    def __init__(self, output: str | Path, protocol: TaskDebugProtocol):
        self.output = Path(output)
        self.protocol = protocol
        self.protocol_hash = _hash(protocol.as_dict())
        self.session_id = "td_" + uuid.uuid4().hex[:16]
        self.output.mkdir(parents=True, exist_ok=True)
        protocol_path = self.output / "protocol.json"
        frozen = {"schema": "fede.task_debug.protocol.v1", "protocol": protocol.as_dict(),
                  "protocol_hash": self.protocol_hash}
        if protocol_path.exists():
            if json.loads(protocol_path.read_text()) != frozen:
                raise ValueError("frozen task debug protocol changed")
        else:
            _write(protocol_path, frozen)
        state_path = self.output / "state.json"
        if state_path.exists():
            state = json.loads(state_path.read_text())
            digest = state.pop("state_hash", None)
            if digest != _hash(state) or state.get("protocol_hash") != self.protocol_hash:
                raise ValueError("task debug state integrity mismatch")
            self._state = state
            self.session_id = state["session_id"]
            self._verify_artifacts()
        else:
            self._state = {"schema": "fede.task_debug.state.v1", "protocol_hash": self.protocol_hash,
                           "session_id": self.session_id, "revisions": [], "episodes": [],
                           "latest_revision_id": None, "best_validated_revision_id": None,
                           "selection_revision_id": None, "selection_decisions": [],
                           "decisions": [], "skills": [], "skill_verifications": [],
                           "budget": dict.fromkeys(protocol.limits, 0), "budget_events": [],
                           "cost_settlements": {},
                           "holdout_seal": None}
            self._save()

    def _verify_artifacts(self):
        for kind, key, identity in (("revisions", "revisions", "revision_id"),
                                    ("episodes", "episodes", "episode_id")):
            for row in self._state[key]:
                path = self.output / kind / (row[identity] + ".json")
                if not path.is_file() or json.loads(path.read_text()) != row:
                    raise ValueError(f"immutable {kind} artifact changed")
        seal = self._state["holdout_seal"]
        if seal and json.loads((self.output / "holdout_seal.json").read_text()) != seal:
            raise ValueError("holdout seal changed")

    def _save(self):
        _write(self.output / "state.json", {**self._state, "state_hash": _hash(self._state)})

    def _mutable(self):
        if self._state["holdout_seal"] is not None:
            raise ValueError("holdout is sealed; learning and feedback are frozen")

    @property
    def latest_revision_id(self) -> str | None:
        return self._state["latest_revision_id"]

    @property
    def best_validated_revision_id(self) -> str | None:
        return self._state["best_validated_revision_id"]

    @property
    def selection_revision_id(self) -> str | None:
        return self._state.get("selection_revision_id")

    @property
    def revisions(self) -> tuple[TaskProgramRevision, ...]:
        return tuple(self.get_revision(row["revision_id"]) for row in self._state["revisions"])

    @property
    def episodes(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._state["episodes"])

    @property
    def budget(self) -> dict[str, int | float]:
        return dict(self._state["budget"])

    def remaining_budget(self, kind: str) -> int | float:
        return self.protocol.limits[kind] - self._state["budget"][kind]

    def charge_budget(self, kind: str, amount: float, *, purpose: str = "") -> None:
        self._mutable()
        if kind not in self.protocol.limits:
            raise ValueError(f"unknown budget counter: {kind}")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount < 0:
            raise ValueError("budget charges must be finite and nonnegative")
        if kind != "wall_seconds" and type(amount) is not int:
            raise ValueError("count budgets require integer charges")
        if amount > self.remaining_budget(kind):
            raise ValueError(f"task debug budget exhausted: {kind}")
        self._state["budget"][kind] += amount
        self._state["budget_events"].append({"kind": kind, "amount": amount, "purpose": purpose})
        self._save()

    def settle_costs(self, cost_id: str, costs: Mapping[str, int | float]) -> dict[str, Any]:
        """Atomically account completed work, including any actual budget overrun.

        Callers reserve/check limits before dispatch. A response or completed
        probe is an observed cost and cannot be discarded when it exceeds that
        estimate. The returned ``exceeded`` counters require stopping subsequent
        work; retrying the same cost identity never charges it a second time.
        """
        if not isinstance(cost_id, str) or not cost_id or len(cost_id) > 256:
            raise ValueError("a nonempty bounded cost_id is required")
        costs = dict(costs)
        if not costs or set(costs) - self.protocol.limits.keys():
            raise ValueError("settlement requires known nonempty budget counters")
        for kind, amount in costs.items():
            if (isinstance(amount, bool) or not isinstance(amount, (int, float))
                    or not math.isfinite(amount) or amount < 0):
                raise ValueError("settled costs must be finite and nonnegative")
            if kind != "wall_seconds" and type(amount) is not int:
                raise ValueError("settled count budgets require integers")
        previous = self._state.get("cost_settlements", {}).get(cost_id)
        if previous is not None:
            if previous["costs"] != costs:
                raise ValueError("cost_id reused with conflicting cost evidence")
            return copy.deepcopy(previous)
        self._mutable()
        before = copy.deepcopy(self._state)
        for kind, amount in costs.items():
            self._state["budget"][kind] += amount
            self._state["budget_events"].append({"kind": kind, "amount": amount,
                                                  "purpose": cost_id, "cost_id": cost_id,
                                                  "event": "actual_cost_settlement"})
        exceeded = sorted(kind for kind, limit in self.protocol.limits.items()
                          if self._state["budget"][kind] > limit)
        receipt = {"cost_id": cost_id, "costs": costs, "over_budget": bool(exceeded),
                   "exceeded": exceeded, "budget_after": dict(self._state["budget"])}
        self._state.setdefault("cost_settlements", {})[cost_id] = receipt
        try:
            self._save()
        except BaseException:
            self._state = before
            raise
        return copy.deepcopy(receipt)

    def get_revision(self, revision_id: str) -> TaskProgramRevision:
        row = next((r for r in self._state["revisions"] if r["revision_id"] == revision_id), None)
        if row is None:
            raise KeyError(revision_id)
        values = dict(row)
        values["hypothesis_json"] = _json(values.pop("hypothesis"))
        return TaskProgramRevision(**values)

    def add_revision(self, source: str, hypothesis: Mapping[str, Any] | str,
                     parent_revision_id: str | None = None) -> TaskProgramRevision:
        self._mutable()
        if not isinstance(source, str) or not source.strip():
            raise ValueError("program source must be nonempty")
        hypothesis = {"expected_effect": hypothesis} if isinstance(hypothesis, str) else dict(hypothesis)
        if not hypothesis:
            raise ValueError("a repair hypothesis or initial generation rationale is required")
        parent_revision_id = parent_revision_id or self.latest_revision_id
        if parent_revision_id is not None:
            self.get_revision(parent_revision_id)
        version = len(self._state["revisions"]) + 1
        identity = {"task": self.protocol.task, "protocol_hash": self.protocol_hash,
                    "version": version, "source": source, "hypothesis": hypothesis,
                    "parent_revision_id": parent_revision_id}
        revision_hash = _hash(identity)
        revision = TaskProgramRevision(
            f"r{version:03d}_{revision_hash[7:19]}", version, self.protocol.task, source,
            "sha256:" + hashlib.sha256(source.encode()).hexdigest(), revision_hash,
            parent_revision_id, _json(hypothesis))
        self.charge_budget("revisions", 1, purpose=revision.revision_id)
        row = revision.as_dict()
        _write(self.output / "revisions" / (revision.revision_id + ".json"), row)
        self._state["revisions"].append(row)
        self._state["latest_revision_id"] = revision.revision_id
        self._save()
        return revision

    def record_episode(self, revision_id: str, seed: int, partition: str = "train", *,
                       success: bool | None, execution_complete: bool = True,
                       error: str | None = None, evidence: Mapping[str, Any] | None = None,
                       initial_state_hash: str | None = None, purpose: str = "evaluation",
                       physical_episode_id: str | None = None,
                       parent_attempt_id: str | None = None,
                       attempt_kind: str = "initial",
                       costs: Mapping[str, int | float] | None = None) -> dict[str, Any]:
        self._mutable()
        revision = self.get_revision(revision_id)
        if partition not in {"train", "selection"}:
            raise ValueError("test/holdout feedback cannot enter a TaskDebugSession")
        if type(seed) is not int or seed not in getattr(self.protocol, partition + "_seeds"):
            raise ValueError("episode seed is outside its frozen partition")
        if parent_attempt_id is not None or attempt_kind != "initial":
            raise ValueError("each reset is a new physical root, never an episode recovery")
        if purpose not in {"evaluation", "probe", "skill_verification"}:
            raise ValueError("unknown physical episode purpose")
        if type(execution_complete) is not bool or (success is not None and type(success) is not bool):
            raise ValueError("success and execution_complete must be native boolean verdicts")
        if execution_complete and success is None:
            raise ValueError("complete execution requires a native success verdict")
        costs = dict(costs or {})
        if set(costs) - {"sim_steps", "wall_seconds"}:
            raise ValueError("episode costs only support sim_steps and wall_seconds")
        for kind, amount in costs.items():
            if (isinstance(amount, bool) or not isinstance(amount, (int, float))
                    or not math.isfinite(amount) or amount < 0):
                raise ValueError("episode costs must be finite and nonnegative")
            if kind == "sim_steps" and type(amount) is not int:
                raise ValueError("simulation step costs must be integers")
        inputs = {"revision_id": revision_id, "seed": seed, "partition": partition,
                  "success": success, "execution_complete": execution_complete, "error": error,
                  "evidence": dict(evidence or {}), "initial_state_hash": initial_state_hash,
                  "purpose": purpose, "parent_attempt_id": None, "attempt_kind": "initial",
                  "costs": costs}
        if physical_episode_id:
            previous = next((row for row in self._state["episodes"]
                             if row["physical_episode_id"] == physical_episode_id), None)
            if previous is not None:
                if any(previous.get(key, {} if key == "costs" else None) != value
                       for key, value in inputs.items()):
                    raise ValueError("physical episode identity reused with conflicting evidence or costs")
                return copy.deepcopy(previous)
        charges = {"episodes": 1, **costs}
        for kind, amount in charges.items():
            if amount > self.remaining_budget(kind):
                raise ValueError(f"task debug budget exhausted: {kind}")
        episode_id = f"{self.session_id}_ep{len(self._state['episodes']) + 1:05d}"
        physical_episode_id = physical_episode_id or episode_id
        row = {"episode_id": episode_id, "physical_episode_id": physical_episode_id,
               "attempt_id": episode_id + "_initial", "parent_attempt_id": None,
               "attempt_kind": "initial", "session_id": self.session_id,
               "task": self.protocol.task, "revision_id": revision_id,
               "revision_hash": revision.revision_hash, "seed": seed, "partition": partition,
               "success": success, "execution_complete": execution_complete,
               "outcome": (("first_success" if success else "complete_fail")
                           if execution_complete else "infrastructure_incomplete"),
               "error": error, "evidence": dict(evidence or {}),
               "initial_state_hash": initial_state_hash, "purpose": purpose, "costs": costs}
        collisions = [r["episode_id"] for r in self._state["episodes"]
                      if initial_state_hash and r["initial_state_hash"] == initial_state_hash
                      and r["partition"] != partition]
        row["initial_state_collision"] = bool(collisions)
        row["colliding_episode_ids"] = collisions
        _json(row)
        path = self.output / "episodes" / (episode_id + ".json")
        if path.exists():
            if json.loads(path.read_text()) != row:
                raise ValueError("interrupted episode artifact has conflicting immutable evidence")
        else:
            _write(path, row)
        before = copy.deepcopy(self._state)
        self._state["episodes"].append(row)
        for kind, amount in charges.items():
            self._state["budget"][kind] += amount
            self._state["budget_events"].append({"kind": kind, "amount": amount, "purpose": episode_id})
        try:
            self._save()
        except BaseException:
            self._state = before
            raise
        return copy.deepcopy(row)

    def _collided_initial_states(self) -> set[str]:
        seen_partitions: dict[str, set[str]] = {}
        for row in self._state["episodes"]:
            if row["initial_state_hash"]:
                seen_partitions.setdefault(row["initial_state_hash"], set()).add(row["partition"])
        return {digest for digest, partitions in seen_partitions.items() if len(partitions) > 1}

    def _evaluation_rows(self, revision_id: str, partition: str) -> dict[int, dict[str, Any]]:
        self.get_revision(revision_id)
        rows: dict[int, dict[str, Any]] = {}
        collided = self._collided_initial_states()
        for row in self._state["episodes"]:
            if (row["revision_id"] == revision_id and row["partition"] == partition
                    and row["purpose"] == "evaluation" and row["execution_complete"]
                    and row["initial_state_hash"] not in collided):
                # Repeated complete evaluations are retained as evidence. All
                # repetitions must succeed; retries cannot manufacture best-of-N.
                if row["seed"] not in rows:
                    rows[row["seed"]] = copy.deepcopy(row)
                else:
                    rows[row["seed"]]["success"] &= row["success"]
        return rows

    def consider_revision(self, revision_id: str, seeds=None) -> dict[str, Any]:
        self._mutable()
        seeds = tuple(self.protocol.train_seeds if seeds is None else seeds)
        if seeds != self.protocol.train_seeds:
            raise ValueError("retention requires all frozen training seeds")
        proposed = self._evaluation_rows(revision_id, "train")
        best_id = self.best_validated_revision_id
        baseline = self._evaluation_rows(best_id, "train") if best_id else {}
        missing = sorted(set(seeds) - set(proposed))
        missing_baseline = sorted(set(seeds) - set(baseline)) if best_id else []
        regressions = [seed for seed in seeds if seed in baseline and baseline[seed]["success"]
                       and seed in proposed and not proposed[seed]["success"]]
        successes = sum(bool(proposed[s]["success"]) for s in seeds if s in proposed)
        previous = sum(bool(baseline[s]["success"]) for s in seeds if s in baseline)
        eligible = (not missing and not missing_baseline and not regressions
                    and (best_id is None or successes >= previous))
        accepted = eligible and (best_id is None or successes > previous)
        reason = ("inconclusive: incomplete training evidence" if missing or missing_baseline else
                  "rejected: regresses previously successful seeds" if regressions else
                  "accepted: initial fully evaluated incumbent" if best_id is None else
                  "accepted: improved without seed regressions" if accepted else
                  "retained incumbent: no demonstrated improvement")
        decision = {"revision_id": revision_id, "baseline_revision_id": best_id,
                    "accepted": accepted, "status": "inconclusive" if missing or missing_baseline else
                    "accepted" if accepted else "rejected", "reason": reason,
                    "eligible_for_selection": eligible,
                    "successes": successes, "previous_successes": previous, "total": len(seeds),
                    "missing_seeds": missing, "missing_baseline_seeds": missing_baseline,
                    "regression_seeds": regressions,
                    "evidence_episode_ids": [r["episode_id"] for r in self._state["episodes"]
                        if r["revision_id"] in {revision_id, best_id} and r["partition"] == "train"]}
        self._state["decisions"].append(decision)
        if accepted and self.selection_revision_id is None:
            self._state["best_validated_revision_id"] = revision_id
        self._save()
        return copy.deepcopy(decision)

    def selection_scores(self, revision_ids=None) -> list[dict[str, Any]]:
        """Return selection scores for choosing a frozen program, without traces."""
        identities = (list(revision_ids) if revision_ids is not None else
                      [row["revision_id"] for row in self._state["revisions"]])
        result = []
        for identity in identities:
            rows = self._evaluation_rows(identity, "selection")
            complete = set(rows) == set(self.protocol.selection_seeds)
            result.append({"revision_id": identity, "complete": complete,
                           "successes": sum(bool(row["success"]) for row in rows.values()),
                           "evaluated": len(rows), "total": len(self.protocol.selection_seeds)})
        return result

    def select_revision(self, revision_id: str) -> dict[str, Any]:
        """Select on complete held-aside development scores; never expose traces.

        A train-score tie may enter selection. Once a selection incumbent exists,
        its pointer changes only for a strict selection improvement with no loss
        of its previously successful training seeds.
        """
        self._mutable()
        candidate = self._evaluation_rows(revision_id, "selection")
        incumbent_id = self.selection_revision_id or self.best_validated_revision_id
        incumbent = self._evaluation_rows(incumbent_id, "selection") if incumbent_id else {}
        eligible = any(row["revision_id"] == revision_id and row.get("eligible_for_selection")
                       for row in self._state["decisions"])
        train_candidate = self._evaluation_rows(revision_id, "train")
        train_incumbent = self._evaluation_rows(incumbent_id, "train") if incumbent_id else {}
        train_complete = set(train_candidate) == set(self.protocol.train_seeds)
        no_regression = all(not row["success"] or train_candidate.get(seed, {}).get("success")
                            for seed, row in train_incumbent.items())
        complete = set(candidate) == set(self.protocol.selection_seeds)
        baseline_complete = (incumbent_id == revision_id or
                             set(incumbent) == set(self.protocol.selection_seeds))
        successes = sum(bool(row["success"]) for row in candidate.values())
        previous = sum(bool(row["success"]) for row in incumbent.values())
        first = self.selection_revision_id is None and incumbent_id == revision_id
        accepted = (eligible and train_complete and no_regression and complete and baseline_complete
                    and (first or successes > previous))
        inconclusive = not complete or not baseline_complete or not train_complete
        decision = {"revision_id": revision_id, "baseline_revision_id": incumbent_id,
                    "accepted": accepted, "status": "inconclusive" if inconclusive else
                    "accepted" if accepted else "rejected", "successes": successes,
                    "previous_successes": previous, "total": len(self.protocol.selection_seeds),
                    "reason": "inconclusive: complete paired development evidence required" if inconclusive
                    else "rejected: training retention gate not satisfied" if not eligible or not no_regression
                    else "accepted: selection incumbent established" if first
                    else "accepted: selection score improved" if accepted
                    else "retained incumbent: selection score did not improve"}
        self._state.setdefault("selection_decisions", []).append(decision)
        if accepted:
            self._state["selection_revision_id"] = revision_id
            self._state["best_validated_revision_id"] = revision_id
        self._save()
        return copy.deepcopy(decision)

    def feedback_context(self) -> dict[str, Any]:
        self._mutable()
        training = [row for row in self._state["episodes"] if row["partition"] == "train"]
        train_ids = {row["episode_id"] for row in training}
        verifications = [row for row in self._state["skill_verifications"]
                         if set(row["episode_ids"]) <= train_ids]
        return copy.deepcopy({"task": self.protocol.task, "session_id": self.session_id,
                              "revisions": self._state["revisions"], "episodes": training,
                              "decisions": self._state["decisions"],
                              "latest_revision_id": self.latest_revision_id,
                              "best_validated_revision_id": self.best_validated_revision_id,
                              "skills": self._state["skills"],
                              "skill_verifications": verifications})

    def register_skill(self, skill_id: str, *, kind: str, procedure: str,
                       source_revision_id: str, triggers: tuple[str, ...] = (),
                       counterexamples: tuple[str, ...] = ()) -> dict[str, Any]:
        self._mutable()
        self.get_revision(source_revision_id)
        if kind not in {"generation", "debug", "executable"} or not skill_id or not procedure:
            raise ValueError("a Skill requires an identity, supported kind, and procedure")
        if any(skill["skill_id"] == skill_id for skill in self._state["skills"]):
            raise ValueError("Skill candidate identifiers are immutable")
        skill = {"skill_id": skill_id, "version": 1, "kind": kind, "procedure": procedure,
                 "scope": {"task": self.protocol.task, "backend": self.protocol.backend},
                 "status": "under_test", "shared_verified": False,
                 "source_revision_id": source_revision_id, "triggers": list(triggers),
                 "counterexamples": list(counterexamples)}
        skill["skill_hash"] = _hash(skill)
        self._state["skills"].append(skill)
        self._save()
        return copy.deepcopy(skill)

    def record_skill_verification(self, skill_id: str, *, independent_session_id: str,
                                  episode_ids: list[str], source_history_visible: bool = False
                                  ) -> dict[str, Any]:
        self._mutable()
        skill = next((s for s in self._state["skills"] if s["skill_id"] == skill_id), None)
        if skill is None:
            raise KeyError(skill_id)
        if (not independent_session_id or independent_session_id == self.session_id
                or source_history_visible):
            raise ValueError("Skill verification requires a fresh session without author history")
        by_id = {row["episode_id"]: row for row in self._state["episodes"]}
        if not episode_ids or len(set(episode_ids)) != len(episode_ids) or any(e not in by_id for e in episode_ids):
            raise ValueError("Skill verification requires existing unique episode evidence")
        rows = [by_id[identity] for identity in episode_ids]
        if (len({row["partition"] for row in rows}) != 1 or any(
               row["partition"] not in {"train", "selection"} or row["purpose"] != "skill_verification"
               or row["revision_id"] == skill["source_revision_id"] for row in rows)):
            raise ValueError("Skill verification must execute independent code in one development partition")
        independent = all(row["evidence"].get("independent_session_id") == independent_session_id
                          and row["evidence"].get("skill_id") == skill_id for row in rows)
        enough = len({row["seed"] for row in rows}) >= self.protocol.min_skill_verification_seeds
        collided = self._collided_initial_states()
        valid = all(row["execution_complete"] and row["success"]
                    and row["initial_state_hash"] not in collided for row in rows)
        passed = independent and enough and valid
        receipt = {"skill_id": skill_id, "independent_session_id": independent_session_id,
                   "episode_ids": list(episode_ids), "source_history_visible": False,
                   "status": "task_local_verified" if passed else "inconclusive" if not enough or not independent
                   or any(not row["execution_complete"] for row in rows) else "rejected",
                   "passed": passed, "scope": copy.deepcopy(skill["scope"]),
                   "partition": rows[0]["partition"],
                   "shared_verified": False}
        self._state["skill_verifications"].append(receipt)
        self._save()
        return copy.deepcopy(receipt)

    def seal_holdout(self, revision_id: str | None = None) -> dict[str, Any]:
        existing = self._state["holdout_seal"]
        if existing:
            if revision_id is not None and revision_id != existing["revision_id"]:
                raise ValueError("a different revision cannot replace the holdout seal")
            return copy.deepcopy(existing)
        revision_id = revision_id or self.best_validated_revision_id
        if revision_id is None:
            raise ValueError("no validated revision is available to freeze")
        revision = self.get_revision(revision_id)
        train = self._evaluation_rows(revision_id, "train")
        selection = self._evaluation_rows(revision_id, "selection")
        if set(train) != set(self.protocol.train_seeds) or set(selection) != set(self.protocol.selection_seeds):
            raise ValueError("holdout seal requires complete training and selection evidence")
        accepted_ids = {d["revision_id"] for d in self._state["decisions"] if d["accepted"]}
        accepted_ids.update(d["revision_id"] for d in self._state.get("selection_decisions", [])
                            if d["accepted"])
        if (revision_id not in accepted_ids or
                (self.selection_revision_id and revision_id != self.selection_revision_id)):
            raise ValueError("holdout revision has not passed the training retention gate")
        seal = {"schema": "fede.task_debug.holdout_seal.v1", "session_id": self.session_id,
                "protocol_hash": self.protocol_hash, "task": self.protocol.task,
                "revision_id": revision_id, "revision_hash": revision.revision_hash,
                "source_hash": revision.source_hash, "test_seeds": list(self.protocol.test_seeds),
                "development_initial_state_hashes": sorted({row["initial_state_hash"]
                    for row in self._state["episodes"] if row["initial_state_hash"]}),
                "budget_at_seal": dict(self._state["budget"]),
                "learning_state_hash": _hash(self._state), "test_feedback_allowed": False,
                "test_result_location": "external_sealed_evaluation"}
        seal["seal_hash"] = _hash(seal)
        _write(self.output / "holdout_seal.json", seal)
        self._state["holdout_seal"] = seal
        self._save()
        return copy.deepcopy(seal)
