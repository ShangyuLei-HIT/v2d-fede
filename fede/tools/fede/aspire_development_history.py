"""Carry development evidence and costs across explicit harness revisions.

Previous runs stay immutable. Only an unsealed task session can be continued;
the actor-facing view is still constructed exclusively from training evidence.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fede.rsi.task_debug import TaskDebugProtocol, TaskDebugSession


def digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_previous_development(current_root, previous_root, *, _seen=()):
    current_root, previous_root = Path(current_root).resolve(), Path(previous_root).resolve()
    if current_root == previous_root or previous_root in _seen:
        raise ValueError("development ancestry must be acyclic")
    protocol = json.loads((previous_root / "learning/protocol.json").read_text())["protocol"]
    session = TaskDebugSession(previous_root / "learning", TaskDebugProtocol(**protocol))
    if ((previous_root / "sealed_test.json").exists()
            or (previous_root / "learning/holdout_seal.json").exists()
            or (previous_root / "sealed_evaluation").exists()):
        raise ValueError("previous development used holdout; a new split protocol is required")
    snapshot = previous_root / "stage1_snapshot.json"
    if (not snapshot.exists() or json.loads(snapshot.read_text()).get("state_sha256")
            != digest(previous_root / "learning/state.json")):
        raise ValueError("previous development requires a closed, matching state snapshot")
    # The runtime may have changed in the working tree. Its original source is required.
    archived = json.loads((previous_root / "runtime_sources/index.json").read_text())
    expected = json.loads((previous_root / "runtime_manifest.json").read_text())
    if {row["source"]: row["sha256"] for row in archived} != expected:
        raise ValueError("previous runtime source archive does not match its manifest")
    if any(digest(row["archived"]) != row["sha256"] for row in archived):
        raise ValueError("previous runtime source archive changed")
    roots = [previous_root]
    ancestor_context = None
    parent_record = previous_root / "previous_development.json"
    if parent_record.exists():
        saved = json.loads(parent_record.read_text())
        ancestor_root = saved["previous_root"]
        ancestor, ancestors, ancestor_context = load_previous_development(
            previous_root, ancestor_root, _seen=(*_seen, previous_root))
        if ancestor != saved:
            raise ValueError("previous development ancestry changed")
        roots = ancestors + roots
    if current_root in roots or len(set(roots)) != len(roots):
        raise ValueError("development ancestry must be acyclic")
    record = {
        "schema": "fede.aspire.development-continuation.v1",
        "previous_root": str(previous_root),
        "development_roots": [str(root) for root in roots],
        "state_sha256": digest(previous_root / "learning/state.json"),
        "protocol_sha256": digest(previous_root / "learning/protocol.json"),
        "configuration_sha256": digest(previous_root / "config.toml"),
        "runtime_sha256": digest(previous_root / "runtime_manifest.json"),
        "archived_source_index_sha256": digest(previous_root / "runtime_sources/index.json"),
        "all_previous_costs": session.budget,
        "holdout_used": False,
        "feedback_partitions": ["train"],
        "scope": "prior attempts remain prior attempts, never rerun or counted as new successes",
    }
    context = session.feedback_context()
    if ancestor_context:
        if ancestor_context["task"] != context["task"]:
            raise ValueError("development ancestry contains another task")
        for key in ("revisions", "episodes", "decisions", "skills", "skill_verifications"):
            context[key] = ancestor_context.get(key, []) + context.get(key, [])
        for key in ("latest_revision_id", "best_validated_revision_id"):
            context[key] = context.get(key) or ancestor_context.get(key)
        context["history_scope"] = "all prior development campaigns; training feedback only"
    return record, roots, context
