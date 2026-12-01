"""Paired, evidence-based RSI gate and generator promotion."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from fede.evaluation.stats import paired_bootstrap
from fede.usage import logical_tokens
from fede_runtime.ids import canonical_json

from .gate import validate_patch
from .lessons import Lesson, transition


def _hash(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode()).hexdigest()


@dataclass(frozen=True)
class Patch:
    patch_id: str
    cluster_key: tuple[str, ...]
    fields: dict[str, Any]
    evidence_attempt_ids: tuple[str, ...] = ()
    expected_effect: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"patch_id": self.patch_id, "cluster_key": list(self.cluster_key),
                "fields": self.fields, "evidence_attempt_ids": list(self.evidence_attempt_ids),
                "expected_effect": self.expected_effect}


@dataclass(frozen=True)
class DevDecision:
    patch_id: str
    accepted: bool
    reason: str
    delta_ultimate: float = 0.0
    ci95: tuple[float, float] = (0.0, 0.0)
    cost_ratio: float = 1.0
    family_regressions: dict[str, float] = field(default_factory=dict)
    paired_items: int = 0
    complete_fail_ci95: tuple[float, float] = (0.0, 0.0)
    candidate_hash: str = ""

    def as_dict(self):
        return {**self.__dict__, "ci95": list(self.ci95),
                "complete_fail_ci95": list(self.complete_fail_ci95)}


def _index(rows):
    result = {}
    for row in rows:
        key = str(row.get("item_id", ""))
        if not key or key in result:
            raise ValueError("dev rows require unique nonempty item_id")
        result[key] = dict(row)
    return result


def _success(row):
    return row.get("outcome") in {"first_success", "episode_recovery_success"}


def _cost(row):
    usage = row.get("cost", row)
    values = [*logical_tokens(usage), float(usage.get("sim_seconds", 0))]
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("invalid dev cost counters")
    return values[0] + 4 * values[1] + 2000 * values[2]


class RSIController:
    def __init__(self, spec: Mapping[str, Any], *, grader_hash: str, split_hash: str,
                 test_tasks: Iterable[str] = ()):
        self.spec = copy.deepcopy(dict(spec))
        self.grader_hash, self.split_hash = str(grader_hash), str(split_hash)
        self.test_tasks = tuple(test_tasks)
        self.lessons: list[Lesson] = []
        self.tabu: list[dict[str, Any]] = []
        self.rounds: list[dict[str, Any]] = []
        self._candidates: dict[str, dict[str, Any]] = {}
        self._accepted: dict[str, DevDecision] = {}

    def validate(self, patch: Patch) -> list[str]:
        errors = validate_patch(patch.fields, test_tasks=self.test_tasks)
        fingerprint = _hash(patch.fields)
        if any(patch.patch_id == item.get("patch_id") or fingerprint == item.get("fields_hash")
               for item in self.tabu):
            errors.append("patch is tabu")
        return errors

    def apply(self, patch: Patch) -> dict[str, Any]:
        errors = self.validate(patch)
        if errors:
            raise ValueError("invalid RSI patch: " + "; ".join(errors))
        candidate = copy.deepcopy(self.spec)
        candidate.update(copy.deepcopy(patch.fields))
        candidate["candidate"] = True
        if "lessons" in patch.fields:
            for lesson in candidate["lessons"]:
                if isinstance(lesson, dict) and lesson.get("status") != "retired":
                    lesson["status"] = "under_test"
                    lesson.setdefault("evidence", {})["support"] = list(patch.evidence_attempt_ids)
        candidate["grader_hash"], candidate["split_hash"] = self.grader_hash, self.split_hash
        candidate["generator_version"] = _hash({k: v for k, v in candidate.items()
                                                if k != "generator_version"})
        return candidate

    def evaluate(self, patch: Patch, *, keep_current: Mapping[str, Any],
                 evaluate: Callable[[Mapping[str, Any]], Mapping[str, Any]]) -> DevDecision:
        if _hash(keep_current) != _hash(self.spec):
            raise ValueError("keep_current must match the registered generator")
        candidate = self.apply(patch)
        baseline, proposed = dict(evaluate(keep_current)), dict(evaluate(candidate))
        # Aggregates and user-supplied confidence intervals cannot establish a
        # paired improvement, even when their point estimate looks promising.
        if "rows" not in baseline or "rows" not in proposed:
            return self._record(patch, candidate, DevDecision(
                patch.patch_id, False, "insufficient evidence: paired dev rows required"))
        before, after = _index(baseline["rows"]), _index(proposed["rows"])
        if set(before) != set(after):
            raise ValueError("candidate and keep_current dev item identities differ")
        valid = []
        allowed_outcomes = {"first_success", "episode_recovery_success",
                            "correction_still_fail", "complete_fail"}
        for key in sorted(before):
            a, b = before[key], after[key]
            for field_name in ("task", "seed", "embodiment", "sample_idx", "family"):
                if a.get(field_name) != b.get(field_name):
                    raise ValueError(f"paired dev identity mismatch: {key}/{field_name}")
            if a.get("expert_valid") != b.get("expert_valid"):
                raise ValueError("candidate changed the frozen expert-valid denominator")
            if (a.get("expert_result_hash") is not None or b.get("expert_result_hash") is not None) and (
                    a.get("expert_result_hash") != b.get("expert_result_hash")):
                raise ValueError("candidate changed the frozen expert calibration receipt")
            if a.get("expert_valid") is not True or b.get("expert_valid") is not True:
                continue
            from fede.evaluation.campaign import evaluated_policy
            if (not evaluated_policy(a) or not evaluated_policy(b)
                    or a.get("execution_complete") is False or b.get("execution_complete") is False):
                return self._record(patch, candidate, DevDecision(
                    patch.patch_id, False, "inconclusive: dev infrastructure/invalid rows"))
            if a.get("outcome") not in allowed_outcomes or b.get("outcome") not in allowed_outcomes:
                raise ValueError("dev row missing closed outcome")
            valid.append((a, b))
        count = len(valid)
        if count < max(240, int(self.spec.get("min_dev_items", 240))):
            return self._record(patch, candidate, DevDecision(
                patch.patch_id, False, "inconclusive: fewer than 240 paired expert-valid dev items",
                paired_items=count))
        stats = paired_bootstrap([int(_success(a)) for a, _ in valid],
                                 [int(_success(b)) for _, b in valid], samples=10000, seed=0)
        fail = paired_bootstrap([int(a["outcome"] == "complete_fail") for a, _ in valid],
                                [int(b["outcome"] == "complete_fail") for _, b in valid],
                                samples=10000, seed=1)
        base_cost, new_cost = sum(_cost(a) for a, _ in valid), sum(_cost(b) for _, b in valid)
        if base_cost <= 0:
            return self._record(patch, candidate, DevDecision(
                patch.patch_id, False, "inconclusive: missing baseline cost evidence",
                paired_items=count))
        families = defaultdict(list)
        for a, b in valid:
            labels = a.get("family", "unknown")
            for label in labels if isinstance(labels, (list, tuple)) else [labels]:
                families[str(label)].append(int(_success(b)) - int(_success(a)))
        regressions = {name: sum(v) / len(v) for name, v in families.items()
                       if len(v) >= 30 and sum(v) < 0}
        ratio, delta = new_cost / base_cost, stats["delta"]
        gain = (stats["lo"] > 0 and delta >= max(3, self.spec.get("min_gain_pp", 3)) / 100
                or fail["hi"] < 0)
        accepted = (gain and ratio <= min(1.25, self.spec.get("max_cost_ratio", 1.25))
                    and all(v >= -min(5, self.spec.get("max_family_regression_pp", 5)) / 100
                            for v in regressions.values()))
        decision = DevDecision(
            patch.patch_id, accepted, "passed" if accepted else "dev gate rejected",
            delta, (stats["lo"], stats["hi"]), ratio, regressions, count,
            (fail["lo"], fail["hi"]), _hash(candidate),
        )
        return self._record(patch, candidate, decision)

    def _record(self, patch, candidate, decision):
        self._candidates[patch.patch_id] = copy.deepcopy(candidate)
        self.rounds.append({"patch": patch.as_dict(), "decision": decision.as_dict()})
        if decision.accepted:
            self._accepted[patch.patch_id] = decision
        else:
            self.tabu.append({"patch_id": patch.patch_id, "fields_hash": _hash(patch.fields),
                              "reason": decision.reason})
        return decision

    def release(self, decision: DevDecision) -> dict[str, Any]:
        if not decision.accepted or self._accepted.get(decision.patch_id) != decision:
            raise ValueError("cannot release an unregistered or rejected decision")
        candidate = self._candidates[decision.patch_id]
        if _hash(candidate) != decision.candidate_hash:
            raise ValueError("candidate changed after evaluation")
        self.spec = copy.deepcopy(candidate)
        self.spec.pop("candidate", None)
        for lesson in self.spec.get("lessons", []):
            if isinstance(lesson, dict) and lesson.get("status") == "under_test":
                ci = decision.ci95 if decision.ci95[0] > 0 else (
                    -decision.complete_fail_ci95[1], -decision.complete_fail_ci95[0])
                lesson["status"] = "verified"
                lesson.setdefault("evidence", {})["dev_ablation"] = {
                    "delta_ultimate": decision.delta_ultimate, "ci95": list(ci),
                    "metric": "ultimate_success" if decision.ci95[0] > 0 else "complete_fail_reduction",
                    "patch_id": decision.patch_id,
                }
        self.spec["evaluation_source_hash"] = decision.candidate_hash
        self.spec["generator_version"] = _hash({k: v for k, v in self.spec.items()
                                                if k != "generator_version"})
        self._accepted.clear()
        return copy.deepcopy(self.spec)

    def add_lesson(self, lesson: Lesson) -> None:
        self.lessons.append(lesson)

    def promote_lesson(self, lesson_id: str, status: str, *, reason: str | None = None) -> Lesson:
        for index, lesson in enumerate(self.lessons):
            if lesson.lesson_id == lesson_id:
                updated = transition(lesson, status, reason=reason)
                self.lessons[index] = updated
                return updated
        raise KeyError(lesson_id)

    def decision_json(self) -> str:
        return json.dumps({"schema": "fede.rsi.decision.v1", "rounds": self.rounds}, sort_keys=True)
