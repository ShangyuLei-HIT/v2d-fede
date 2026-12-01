"""Fail-closed target and episode accounting for paired EAL comparisons.

This module only grades already recorded evidence. It never invokes a policy,
simulator, agent, or repair. In a long task, freeze the complete target set at
episode start and pass its final physical boundary as ``final_state_id`` so
success cannot be assembled from targets that were true at different times.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any

PENDING = frozenset({"pending", "unavailable", "native_validation_pending", "incomplete"})


def _identities(values: Iterable[str], label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{label} must be a nonempty sequence of identities")
    identities = tuple(values)
    if not identities or any(not isinstance(value, str) or not value.strip()
                             for value in identities):
        raise ValueError(f"{label} must contain nonempty string identities")
    if len(set(identities)) != len(identities):
        raise ValueError(f"{label} contains duplicate identities")
    return identities


def _rows_by_id(rows: Iterable[Mapping[str, Any]], identities: tuple[str, ...], key: str):
    indexed = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise TypeError("evidence rows must be mappings")
        identity = row.get(key)
        if not isinstance(identity, str) or identity not in identities:
            raise ValueError(f"unknown or missing {key}: {identity!r}")
        if identity in indexed:
            raise ValueError(f"duplicate {key}: {identity}")
        indexed[identity] = row
    return indexed


def grade_target_set(target_ids: Iterable[str], rows: Iterable[Mapping[str, Any]], *,
                     final_state_id: str | None = None) -> dict[str, Any]:
    """Require explicit native evidence for every member of a frozen goal set.

    A target row has ``target_id``, ``status``, ``task_success`` (a real bool),
    ``native_execution={"executed": True}``, and a nonempty ``evidence_ref``.
    Unknown/duplicate identities are rejected. Missing targets and pending
    execution remain inconclusive; malformed or invalid evidence is an
    infrastructure result. Only a complete, valid set enters success metrics.
    Optional ``native_validation`` must be ``passed``; pending is inconclusive
    and a failed or unknown validation status invalidates that target.

    When ``final_state_id`` is supplied, every valid target row must name that
    final boundary. Historical per-target successes alone cannot pass a long
    task that requires all targets to remain correct at episode end.
    """
    identities = _identities(target_ids, "target_ids")
    if final_state_id is not None and (
        not isinstance(final_state_id, str) or not final_state_id.strip()
    ):
        raise ValueError("final_state_id must be a nonempty string")
    indexed = _rows_by_id(rows, identities, "target_id")
    missing = [identity for identity in identities if identity not in indexed]
    pending, invalid, successful, failed = [], [], [], []
    for identity in identities:
        if identity not in indexed:
            continue
        row = indexed[identity]
        status = row.get("status")
        validation = row.get("native_validation")
        if (isinstance(status, str) and status in PENDING) or validation in (
            "pending", "native_validation_pending", "unavailable"
        ):
            pending.append(identity)
            continue
        native = row.get("native_execution")
        reference = row.get("evidence_ref")
        valid = (status == "valid" and type(row.get("task_success")) is bool
                 and isinstance(native, Mapping) and native.get("executed") is True
                 and isinstance(reference, str) and bool(reference.strip())
                 and validation in (None, "passed")
                 and (final_state_id is None or row.get("final_state_id") == final_state_id))
        if not valid:
            invalid.append(identity)
        elif row["task_success"]:
            successful.append(identity)
        else:
            failed.append(identity)
    complete = not (missing or pending or invalid)
    status = "infra_error" if invalid else "incomplete" if missing or pending else "valid"
    return {
        "schema": "fede.eal.comparison_target_result.v1",
        "status": status,
        "task_success": not failed if complete else None,
        "valid_for_metrics": complete,
        "target_ids": list(identities),
        "target_count": len(identities),
        "successful_target_ids": successful,
        "failed_target_ids": failed,
        "missing_target_ids": missing,
        "pending_target_ids": pending,
        "invalid_target_ids": invalid,
        "progress_fraction": len(successful) / len(identities),
        "final_state_id": final_state_id,
    }


def _eligible_result(row):
    """Validate the aggregate's complete partition before counting an episode."""
    if (row.get("schema") != "fede.eal.comparison_target_result.v1"
            or row.get("status") != "valid" or row.get("valid_for_metrics") is not True
            or type(row.get("task_success")) is not bool
            or type(row.get("target_count")) is not int or row["target_count"] < 1):
        return False
    lists = ("target_ids", "successful_target_ids", "failed_target_ids", "missing_target_ids",
             "pending_target_ids", "invalid_target_ids")
    if any(not isinstance(row.get(key), list) for key in lists):
        return False
    try:
        targets = _identities(row["target_ids"], "target_ids")
        successful, failed = row["successful_target_ids"], row["failed_target_ids"]
        if any(not isinstance(value, str) for value in successful + failed):
            return False
        global_success = row.get("global_native_success", True)
        if type(global_success) is not bool:
            return False
        return (len(targets) == row["target_count"]
                and len(successful + failed) == len(set(successful + failed))
                and set(successful + failed) == set(targets)
                and row["task_success"] == (not failed and global_success)
                and not any(row[key] for key in lists[-3:]))
    except ValueError:
        return False


def comparison_summary(expected_episode_ids: Iterable[str],
                       rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Account for a fixed campaign without hiding absent or invalid episodes.

    Each row must carry the result of ``grade_target_set`` plus ``episode_id``.
    The fixed-denominator completion/success counts are reported alongside a
    conditional success rate over valid native episodes. No missing result is
    silently converted to a failure, and no run can overwrite another episode.
    """
    identities = _identities(expected_episode_ids, "expected_episode_ids")
    indexed = _rows_by_id(rows, identities, "episode_id")
    statuses, successes, failures, generation_failures = Counter(), [], [], []
    missing, invalid = [], []
    for identity in identities:
        row = indexed.get(identity)
        if row is None:
            missing.append(identity)
            continue
        status = row.get("status")
        if _eligible_result(row):
            statuses["valid"] += 1
            (successes if row["task_success"] else failures).append(identity)
        elif (row.get("schema") == "fede.eal.comparison_target_result.v1" and status == "generation_failure"
                and row.get("valid_for_metrics") is False and type(row.get("native_action_count")) is int
                and row["native_action_count"] == 0
                and row.get("task_success") is False and isinstance(row.get("generation_failure"), Mapping)
                and row["generation_failure"].get("schema") == "fede.eal.policy_rejection.v1"
                and row["generation_failure"].get("kind") in {"invalid_policy_action", "policy_program_error", "policy_no_action", "budget_exhausted"}
                and row["generation_failure"].get("attributable_to_agent") is True):
            statuses["generation_failure"] += 1
            generation_failures.append(identity)
        elif isinstance(status, str) and status in PENDING:
            statuses["incomplete"] += 1
        else:
            statuses["infra_error"] += 1
            invalid.append(identity)
    eligible_count = len(successes) + len(failures)
    return {
        "schema": "fede.eal.comparison_summary.v1",
        "planned_episodes": len(identities),
        "received_episodes": len(indexed),
        "valid_episodes": eligible_count,
        "successful_episodes": len(successes),
        "failed_episodes": len(failures),
        "generation_failed_episodes": len(generation_failures),
        "generation_failed_episode_ids": generation_failures,
        "infrastructure_episodes": len(invalid),
        "incomplete_episodes": statuses["incomplete"],
        "missing_episodes": len(missing),
        "matrix_complete": not missing and not invalid and not statuses["incomplete"],
        "native_matrix_complete": not missing and not invalid and not statuses["incomplete"] and not generation_failures,
        "valid_episode_success_rate": len(successes) / eligible_count if eligible_count else None,
        "planned_episode_success_fraction": len(successes) / len(identities),
        "missing_episode_ids": missing,
        "infrastructure_episode_ids": invalid,
        "status_counts": dict(statuses),
    }


__all__ = ["comparison_summary", "grade_target_set"]
