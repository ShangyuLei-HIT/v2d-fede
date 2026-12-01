"""Train-only sampling weights with a minimum task allocation."""
from __future__ import annotations


def curriculum_weights(task_rates, *, previous_zero_tasks=(), branch_successes=None,
                       epsilon=0.05, min_share=0.01):
    if not task_rates:
        return {}
    if min_share < 0 or min_share * len(task_rates) > 1:
        raise ValueError("infeasible curriculum minimum share")
    branch_successes = branch_successes or {}
    weights = {}
    for task, rate in sorted(task_rates.items()):
        p = float(rate)
        if not 0 <= p <= 1:
            raise ValueError("success rate must be in [0,1]")
        weight = p * (1 - p) + epsilon
        if p == 1 or (p == 0 and task in previous_zero_tasks and not branch_successes.get(task)):
            weight *= 0.25
        weights[task] = weight
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("curriculum weights must have positive mass")
    remaining = 1 - min_share * len(weights)
    return {task: min_share + remaining * weight / total for task, weight in weights.items()}
