"""Pure metrics shared by orchestrator and worker tests."""

from __future__ import annotations

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    if min(n, c, k) < 0 or c > n or k > n:
        raise ValueError("invalid pass@k arguments")
    if k == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def bootstrap(values, *, samples=10000, seed=0):
    values = list(values)
    if not values:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    draws = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return (
        sum(values) / n,
        draws[int(0.025 * samples)],
        draws[min(samples - 1, int(0.975 * samples))],
    )


def paired_bootstrap(a, b, **kwargs):
    if len(a) != len(b):
        raise ValueError("paired arrays must have equal length")
    return bootstrap([y - x for x, y in zip(a, b)], **kwargs)
