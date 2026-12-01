"""Deterministic task-cluster bootstrap and paired binary comparisons."""
from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence


def _interval(values, estimate, *, confidence, samples, n):
    ordered = sorted(values)
    alpha = (1 - confidence) / 2
    return {
        "mean": estimate,
        "lo": ordered[max(0, int(alpha * len(ordered)))],
        "hi": ordered[min(len(ordered) - 1, int((1 - alpha) * len(ordered)))],
        "samples": samples, "n": n,
    }


def _validate(samples, confidence):
    if samples < 1 or not 0 < confidence < 1:
        raise ValueError("samples must be positive and confidence in (0, 1)")


def bootstrap_mean(values: Sequence[float], *, samples=10000, seed=0, confidence=0.95):
    _validate(samples, confidence)
    values = list(values)
    if not values:
        return {"mean": None, "lo": None, "hi": None, "samples": 0, "n": 0}
    if not all(math.isfinite(v) for v in values):
        raise ValueError("bootstrap values must be finite")
    rng = random.Random(seed)
    n = len(values)
    means = [sum(rng.choice(values) for _ in values) / n for _ in range(samples)]
    return _interval(means, sum(values) / n, confidence=confidence, samples=samples, n=n)


def paired_bootstrap(a, b, **kwargs):
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    result = bootstrap_mean([y - x for x, y in zip(a, b)], **kwargs)
    result["delta"] = result["mean"]
    return result


def cluster_bootstrap(groups: Mapping[str, Sequence[float]], *, samples=10000,
                      seed=0, confidence=0.95):
    """Resample tasks as clusters, then observations within each selected task.

    Every task contributes equally to the point estimate. Unequal numbers of
    valid seeds therefore cannot turn the macro headline into a micro average.
    """
    _validate(samples, confidence)
    groups = {k: list(v) for k, v in sorted(groups.items()) if v}
    if not groups:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "tasks": 0, "samples": 0}
    if not all(math.isfinite(x) for values in groups.values() for x in values):
        raise ValueError("bootstrap values must be finite")
    rng = random.Random(seed)
    tasks = list(groups)
    estimates = []
    for _ in range(samples):
        total = 0.0
        for _ in tasks:
            values = groups[rng.choice(tasks)]
            total += sum(rng.choice(values) for _ in values) / len(values)
        estimates.append(total / len(tasks))
    mean = sum(sum(v) / len(v) for v in groups.values()) / len(tasks)
    result = _interval(estimates, mean, confidence=confidence, samples=samples,
                       n=sum(map(len, groups.values())))
    result["tasks"] = len(tasks)
    result["method"] = "hierarchical_task_cluster_bootstrap"
    return result


def paired_cluster_bootstrap(pairs: Mapping[str, Sequence[tuple[float, float]]], **kwargs):
    result = cluster_bootstrap({k: [b - a for a, b in v] for k, v in pairs.items()}, **kwargs)
    result["delta"] = result["mean"]
    return result


def mcnemar_exact(a, b):
    """Two-sided exact binomial McNemar reference test on paired outcomes."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    lost = sum(bool(x) and not bool(y) for x, y in zip(a, b))
    gained = sum(not bool(x) and bool(y) for x, y in zip(a, b))
    n = lost + gained
    # lgamma avoids overflowing on large campaigns.
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1)
                        - math.lgamma(n - i + 1) - n * math.log(2))
               for i in range(min(lost, gained) + 1)) if n else 0.5
    return {"lost": lost, "gained": gained, "discordant": n,
            "p_value": min(1.0, 2 * tail), "method": "exact_binomial"}
