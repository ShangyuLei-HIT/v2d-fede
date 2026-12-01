"""Split taxonomy metadata, kept separate from generation prompts and grading."""
from __future__ import annotations

from collections import Counter

from fede_runtime.ids import sha256

FAMILIES = frozenset({"pick_place", "stacking", "articulated", "latched_contact",
                      "bimanual_handover", "tool_use", "container"})


def approval_scope_hash(split):
    """Bind a protocol approval to the existing task, label, and seed choices."""
    return sha256({key: split.get(key) for key in (
        "splits", "families", "family_definitions", "seed_ranges", "seed_interval", "embodiments")})


def split_taxonomy(split, *, validate=False):
    """Distinguish the original coverage requirement from approved exceptions.

    An exception requires a scoped user approval and cannot hide a new gap.
    Old frozen manifests retain their original pending-review interpretation.
    Source inspection remains an offline audit, never generation context.
    """
    tasks = split.get("splits", split.get("tasks", {}))
    labels = split.get("families", {})
    members = {task for values in tasks.values() for task in values}
    if validate and set(labels) != members:
        raise ValueError("family taxonomy must name every split task exactly once")
    for task in members:
        value = labels.get(task, [])
        if validate and (not isinstance(value, list) or not value
                         or len(value) != len(set(value)) or set(value) - FAMILIES):
            raise ValueError(f"invalid family labels for {task}")
    partitions = {}
    actual_gaps = set()
    for partition, task_names in tasks.items():
        counts = Counter(family for task in task_names for family in labels.get(task, []))
        missing = sorted(FAMILIES - counts.keys())
        actual_gaps.update((partition, family) for family in missing)
        partitions[partition] = {"tasks": len(task_names), "covered": sorted(counts),
                                 "missing": missing,
                                 "task_counts": {f: counts[f] for f in sorted(FAMILIES)}}
    exceptions = split.get("coverage_exceptions", [])
    declared = set()
    for exception in exceptions:
        pair = exception.get("partition"), exception.get("family")
        if validate and (pair in declared or not exception.get("reason")
                         or not exception.get("evidence") or not exception.get("constraint")):
            raise ValueError("coverage exception requires unique partition/family and audit evidence")
        declared.add(pair)
    if validate and actual_gaps != declared:
        raise ValueError(f"incomplete family coverage must match documented exceptions: {actual_gaps}")
    approval = split.get("protocol_approval") or {}
    approved_pairs = {(item.get("partition"), item.get("family"))
                      for item in approval.get("allowed_coverage_exceptions", [])}
    approved = (split.get("review_status") == "user_approved_exception"
                and approval.get("status") == "approved"
                and approval.get("approved_by") == "user"
                and approval.get("authority") == "current_conversation"
                and bool(approval.get("date"))
                and approval.get("scope_sha256") == approval_scope_hash(split)
                and bool(actual_gaps) and approved_pairs == actual_gaps == declared)
    if validate and split.get("review_status") == "user_approved_exception" and not approved:
        raise ValueError("user protocol approval does not match the frozen scope and exact coverage gaps")
    reviewed = split.get("review_status") == "human_reviewed" or approved
    return {"review_status": split.get("review_status", "not_recorded"),
            "human_reviewed": reviewed, "family_coverage_complete": not actual_gaps,
            "human_review_scope": "protocol_exception_only" if approved else
                                  "family_taxonomy" if reviewed else "not_recorded",
            "protocol_conformant": reviewed and (not actual_gaps or approved),
            "original_plan_conformant": reviewed and not actual_gaps,
            "protocol_approval": approval if approved else None,
            "unapproved_coverage_gaps": [{"partition": p, "family": f}
                                         for p, f in sorted(actual_gaps - (approved_pairs if approved else set()))],
            "partitions": partitions, "coverage_exceptions": exceptions,
            "audit": split.get("taxonomy_audit"),
            "interpretation": "Multi-label capabilities; direct handover excludes dual-arm co-manipulation."}
