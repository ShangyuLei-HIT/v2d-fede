"""Outcome metrics with valid-only denominators and episode-level recovery ITT."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from fede_runtime.contracts import AttemptKind, Outcome, Status, Verdict


def _value(x):
    return getattr(x, "value", x)


def _get(item, name, default=None):
    return item.get(name, default) if isinstance(item, Mapping) else getattr(item, name, default)


def _valid(x):
    if isinstance(x, Mapping) and _get(x, "status") == "budget_exhausted":
        from .campaign import validate_budget_stop
        return validate_budget_stop(x)
    return _value(_get(x, "status")) == Status.VALID.value


def _success(x):
    return _value(_get(_get(x, "verdict", {}), "hb_strict")) == Verdict.SUCCESS.value


def _result(row):
    return _value(_get(row, "result", _get(row, "outcome")))


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def success_rates(episodes: Iterable[Any]) -> dict[str, Any]:
    valid = [e for e in episodes if _valid(e)]
    tasks = defaultdict(list)
    for episode in valid:
        if _result(episode) not in {item.value for item in Outcome}:
            raise ValueError("valid episode requires a closed-enum result/outcome")
        tasks[str(_get(episode, "task", "unknown"))].append(episode)
    initial = lambda e: bool(_get(e, "initial_success", _result(e) == Outcome.FIRST_SUCCESS.value))
    ultimate = lambda e: _result(e) in {
        Outcome.FIRST_SUCCESS.value, Outcome.EPISODE_RECOVERY_SUCCESS.value}
    micro = {"initial_success_rate": _rate(sum(map(initial, valid)), len(valid)),
             "ultimate_success_rate": _rate(sum(map(ultimate, valid)), len(valid))}
    macro = {name: (sum(sum(fn(e) for e in rows) / len(rows) for rows in tasks.values())
                    / len(tasks) if tasks else None)
             for name, fn in (("initial_success_rate", initial),
                              ("ultimate_success_rate", ultimate))}
    for rates in (micro, macro):
        rates["complete_fail_rate"] = (
            1 - rates["ultimate_success_rate"] if rates["ultimate_success_rate"] is not None else None)
    return {"n": len(valid), "tasks": len(tasks), **macro, "micro": micro,
            "averaging": "task_macro"}


def pass_at_k(n: int, c: int, k: int) -> float:
    import math
    if not (0 <= c <= n and 0 <= k <= n):
        raise ValueError("require 0 <= c <= n and 0 <= k <= n")
    if k == 0:
        return 0.0
    return 1.0 if n - c < k else 1 - math.comb(n - c, k) / math.comb(n, k)


def conditional_recovery(attempts: Iterable[Any]) -> dict[str, Any]:
    """Count a recovered root once, even when several branches succeed.

    Link children through parent_attempt_id, falling back to a unique episode
    root. Ambiguous/orphan children are exposed and never inflate the ITT rate.
    """
    rows = list(attempts)
    by_id = {str(_get(a, "attempt_id")): a for a in rows if _get(a, "attempt_id")}
    roots = [a for a in rows if _valid(a)
             and _value(_get(a, "attempt_kind")) == AttemptKind.INITIAL.value]
    failed = {str(_get(a, "attempt_id") or f"root:{i}"): a
              for i, a in enumerate(roots) if not _success(a)}
    root_by_object = {id(a): key for key, a in failed.items()}
    episode_roots = defaultdict(list)
    for key, root in failed.items():
        if _get(root, "episode_id"):
            episode_roots[str(_get(root, "episode_id"))].append(key)
    launched, recovered = set(), set()
    branches, orphaned = [], 0
    latency = {}
    missing_cost_branches = 0
    breakdown = {key: defaultdict(lambda: [0, 0])
                 for key in ("failure_type", "stage", "checkpoint_kind", "depth")}
    extra_cost = defaultdict(float)
    for child in rows:
        if _value(_get(child, "attempt_kind")) != AttemptKind.RECOVERY.value:
            continue
        ancestor, seen = child, set()
        while _get(ancestor, "parent_attempt_id"):
            parent_id = str(_get(ancestor, "parent_attempt_id"))
            if parent_id in seen or parent_id not in by_id:
                break
            seen.add(parent_id)
            ancestor = by_id[parent_id]
        root_id = root_by_object.get(id(ancestor))
        if root_id is None:
            candidates = episode_roots.get(str(_get(child, "episode_id", "")), [])
            if len(candidates) == 1:
                root_id = candidates[0]
        if root_id is None:
            orphaned += 1
            continue
        launched.add(root_id)
        if not _get(child, "cost"):
            missing_cost_branches += 1
        for key, value in dict(_get(child, "cost", {}) or {}).items():
            if isinstance(value, (int, float)):
                extra_cost[key] += value
        if not _valid(child):
            continue
        branches.append(child)
        failure = _get(failed[root_id], "failure", {}) or {}
        if _success(child):
            recovered.add(root_id)
            success_tick = _get(_get(child, "verdict", {}), "first_success_tick")
            failure_tick = _get(failure, "first_detected_tick")
            sim_seconds = ((success_tick - failure_tick) / 250
                           if success_tick is not None and failure_tick is not None
                           and success_tick >= failure_tick else None)
            measured = _get(child, "recovery_latency", {}) or {}
            latency.setdefault(root_id, {"root_attempt_id": root_id,
                "task": _get(failed[root_id], "task", "unknown"),
                "sim_seconds": sim_seconds, "wall_seconds": _get(measured, "wall_seconds")})
        for dimension, value in {
            "failure_type": _value(_get(failure, "type", "unknown")),
            "stage": _value(_get(failure, "stage", "unknown")),
            "checkpoint_kind": _value(_get(child, "checkpoint_kind", "unknown")),
            "depth": _get(child, "depth", 0),
        }.items():
            counts = breakdown[dimension][str(value)]
            counts[0] += int(_success(child))
            counts[1] += 1
    recoverable = {key for key, a in failed.items()
                   if _get(_get(a, "failure", {}) or {}, "recoverable", False)}
    branch_successes = sum(_success(a) for a in branches)
    return {
        "failed_roots": len(failed), "recovery_successes": len(recovered),
        "itt": _rate(len(recovered), len(failed)),
        "recoverable_roots": len(recoverable),
        "recoverable_rate": _rate(len(recovered & recoverable), len(recoverable)),
        "launched_roots": len(launched),
        "launched_rate": _rate(len(recovered & launched), len(launched)),
        "launched": len(branches), "branch_successes": branch_successes,
        "branch_success_rate": _rate(branch_successes, len(branches)),
        "orphaned_branches": orphaned, "extra_cost": dict(extra_cost),
        "missing_cost_branches": missing_cost_branches,
        "recovery_latency": list(latency.values()),
        "branch_breakdown": {
            dimension: {name: {"successes": s, "n": n, "rate": _rate(s, n)}
                        for name, (s, n) in values.items()}
            for dimension, values in breakdown.items()},
    }
