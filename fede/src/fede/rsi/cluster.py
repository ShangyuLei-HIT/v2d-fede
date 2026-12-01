"""Deterministic train-only failure signatures and bounded examples."""
from __future__ import annotations

import ast
import difflib
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any


def _get(item, name, default=None):
    return item.get(name, default) if isinstance(item, Mapping) else getattr(item, name, default)


def code_signature(source: str) -> tuple[str, ...]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return ("syntax_error",)
    features = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            features.add(node.func.attr)
            for keyword in node.keywords:
                if keyword.arg in {"pre_dis_axis", "constrain", "contact_point_id"}:
                    features.add(f"{node.func.attr}.{keyword.arg}={ast.dump(keyword.value)}")
    return tuple(sorted(features))


@dataclass(frozen=True)
class FailureCluster:
    key: tuple[str, ...]
    attempt_ids: tuple[str, ...]
    count: int
    success_count: int = 0
    eligible: bool = True
    ast_diff: tuple[str, ...] = ()

    def as_dict(self):
        return {"key": list(self.key), "attempt_ids": list(self.attempt_ids),
                "count": self.count, "success_count": self.success_count,
                "recovery_success_rate": self.success_count / self.count if self.count else 0,
                "eligible": self.eligible, "ast_diff": list(self.ast_diff)}


def cluster_attempts(attempts: Iterable[Any], *, min_cluster_size=8, include_observations=False):
    groups = defaultdict(list)
    rows = list(attempts)
    successes = {}
    for row in rows:
        if _get(row, "split", "train") != "train":
            raise ValueError("RSI clustering accepts train evidence only")
        outcome = _get(row, "outcome", "")
        if outcome in {"first_success", "episode_recovery_success"}:
            successes.setdefault(_get(row, "task", ""), row)
        failure = _get(row, "failure")
        if not failure:
            continue
        val = lambda x: str(getattr(x, "value", x))
        family = _get(row, "task_family", _get(row, "family", ""))
        if isinstance(family, (list, tuple)):
            family = ",".join(sorted(family))
        key = (val(_get(failure, "type", "unknown")), val(_get(failure, "stage", "program")),
               str(_get(failure, "api", _get(row, "api", "unknown"))), str(family),
               str(_get(row, "embodiment", "")), *code_signature(_get(row, "source", "")))
        groups[key].append(row)
    result = []
    for key, members in sorted(groups.items()):
        eligible = len(members) >= min_cluster_size
        if not eligible and not include_observations:
            continue
        diffs = []
        for row in members:
            success = successes.get(_get(row, "task", ""))
            if success is not None:
                before, after = _get(row, "source", ""), _get(success, "source", "")
                try:
                    before, after = ast.dump(ast.parse(before)), ast.dump(ast.parse(after))
                    diffs.extend(difflib.unified_diff(before.splitlines(), after.splitlines(),
                                                     fromfile="failure_ast", tofile="success_ast"))
                except SyntaxError:
                    pass
                break
        result.append(FailureCluster(
            key, tuple(sorted(str(_get(a, "attempt_id", "")) for a in members)), len(members),
            sum(_get(a, "outcome") == "episode_recovery_success" for a in members),
            eligible, tuple(diffs[:12]),
        ))
    return result
