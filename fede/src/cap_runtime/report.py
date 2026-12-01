"""Auditable M4/M6 report metrics.

The report accepts JSON-like episode and recovery rows and keeps infrastructure
rows out of every denominator.  It is deliberately independent of RoboTwin,
so the same contract can be checked on the fake ledger before a campaign.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from .metrics_core import bootstrap

SUCCESS = {"first_success", "episode_recovery_success", "success"}


def _get(row: Mapping[str, Any] | Any, key: str, default: Any = None) -> Any:
    if isinstance(row, Mapping):
        return row.get(key, default)
    return getattr(row, key, default)


def _valid(rows: Iterable[Mapping[str, Any] | Any]) -> list[Mapping[str, Any] | Any]:
    return [row for row in rows if str(_get(row, "status", "valid")) == "valid"]


def _success(row: Mapping[str, Any] | Any, *keys: str) -> bool:
    for key in keys:
        value = _get(row, key)
        if value is not None:
            return str(getattr(value, "value", value)) in SUCCESS or value is True
    outcome = _get(row, "outcome")
    return str(getattr(outcome, "value", outcome)) in SUCCESS


def _rate(values: list[float], *, samples: int, seed: int) -> dict[str, Any]:
    mean, lo, hi = bootstrap(values, samples=samples, seed=seed)
    return {"n": len(values), "rate": mean, "ci95": [lo, hi]}


def _stratified_rate(rows: list[Any], key: str, *, success_keys: tuple[str, ...], samples: int, seed: int) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[str(_get(row, key, "unknown"))].append(float(_success(row, *success_keys)))
    strata = {name: _rate(values, samples=samples, seed=seed + index) for index, (name, values) in enumerate(sorted(groups.items()))}
    means = [item["rate"] for item in strata.values()]
    return {"by_" + key: strata, "task_mean": sum(means) / len(means) if means else 0.0, "micro": _rate([v for values in groups.values() for v in values], samples=samples, seed=seed)}


def _mcnemar(rows: Iterable[Mapping[str, Any] | Any], left: str, right: str) -> dict[str, Any]:
    paired: dict[str, dict[str, float]] = defaultdict(dict)
    for row in _valid(rows):
        item = str(_get(row, "item_id", ""))
        group = str(_get(row, "group", ""))
        if item and group in {left, right}:
            paired[item][group] = float(_success(row))
    pairs = [(value[left], value[right]) for value in paired.values() if left in value and right in value]
    b = sum(a == 1 and c == 0 for a, c in pairs)
    c = sum(a == 0 and c == 1 for a, c in pairs)
    return {"left": left, "right": right, "n": len(pairs), "discordant_left_only": b, "discordant_right_only": c, "reference_p_value": (2 * min(1.0, min(b, c) / max(1, b + c)) if b + c else 1.0)}


def build_report(
    episodes: Iterable[Mapping[str, Any] | Any] = (),
    branches: Iterable[Mapping[str, Any] | Any] = (),
    *,
    matrix_rows: Iterable[Mapping[str, Any] | Any] = (),
    bootstrap_samples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Build every metric listed in plan §10.6.

    ``episodes`` are one row per root episode. ``branches`` are recovery
    attempts. ``matrix_rows`` optionally supplies paired group rows for the
    bootstrap and McNemar reference comparison.
    """

    roots = _valid(episodes)
    recovery = _valid(branches)
    initial = [float(_success(row, "initial_success")) for row in roots]
    ultimate = [float(_success(row, "ultimate_success")) for row in roots]
    complete = [1.0 - value for value in ultimate]
    root_failed = [row for row in roots if not _success(row, "initial_success")]
    recovered = [row for row in root_failed if str(_get(row, "outcome", "")) == "episode_recovery_success"]
    recoverable = [row for row in root_failed if bool(_get(row, "recoverable", False))]
    attempted = [row for row in root_failed if bool(_get(row, "recovery_attempted", False))]
    branch_values = [float(_success(row)) for row in recovery]
    by_dimensions: dict[str, dict[str, dict[str, Any]]] = {}
    for dimension in ("failure_type", "stage", "checkpoint_kind", "depth"):
        grouped: dict[str, list[float]] = defaultdict(list)
        for row in recovery:
            grouped[str(_get(row, dimension, "unknown"))].append(float(_success(row)))
        by_dimensions[dimension] = {name: _rate(values, samples=bootstrap_samples, seed=seed + i) for i, (name, values) in enumerate(sorted(grouped.items()))}
    sim_latency = [float(_get(row, "sim_seconds", _get(row, "recovery_sim_seconds", 0.0)) or 0.0) for row in recovery]
    wall_latency = [float(_get(row, "wall_seconds", _get(row, "recovery_wall_seconds", 0.0)) or 0.0) for row in recovery]
    cost_fields = ("input_tokens", "output_tokens", "ticks", "plan_calls", "wall_seconds")
    extra_cost = {field: sum(float(_get(row, field, _get(row, "cost", {}).get(field, 0.0) if isinstance(_get(row, "cost", {}), Mapping) else 0.0) or 0.0) for row in recovery) for field in cost_fields}
    matrix = list(matrix_rows)
    paired = {"A_vs_B": _mcnemar(matrix, "A", "B"), "A_k_vs_D": _mcnemar(matrix, "A_k", "D")}
    return {
        "schema": "cap.report.v2",
        "valid_episode_count": len(roots),
        "initial_success_rate": {"micro": _rate(initial, samples=bootstrap_samples, seed=seed), "task_stratified": _stratified_rate(roots, "task", success_keys=("initial_success",), samples=bootstrap_samples, seed=seed)},
        "ultimate_success_rate": {"micro": _rate(ultimate, samples=bootstrap_samples, seed=seed + 1), "task_stratified": _stratified_rate(roots, "task", success_keys=("ultimate_success",), samples=bootstrap_samples, seed=seed + 1)},
        "complete_fail_rate": _rate(complete, samples=bootstrap_samples, seed=seed + 2),
        "conditional_recovery_success_rate": {
            "itt": _rate([float(row in recovered) for row in root_failed], samples=bootstrap_samples, seed=seed + 3),
            "recoverable_only": _rate([float(row in recovered) for row in recoverable], samples=bootstrap_samples, seed=seed + 4),
            "attempted_only": _rate([float(row in recovered) for row in attempted], samples=bootstrap_samples, seed=seed + 5),
        },
        "branch_success_rate": {"overall": _rate(branch_values, samples=bootstrap_samples, seed=seed + 6), "by": by_dimensions},
        "recovery_latency": {"sim_seconds": _rate(sim_latency, samples=bootstrap_samples, seed=seed + 7), "wall_seconds": _rate(wall_latency, samples=bootstrap_samples, seed=seed + 8)},
        "extra_cost": extra_cost,
        "paired_comparison": paired,
    }


__all__ = ["build_report"]
