"""Verified campaign JSON and self-contained HTML reports."""
from __future__ import annotations

import html
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from fede_runtime.contracts import FailureType

from .metrics import conditional_recovery, success_rates
from .stats import cluster_bootstrap


def build_report(episodes=(), attempts=(), *, metadata: dict[str, Any] | None = None,
                 bootstrap_samples=10000):
    episodes = [r.to_dict() if hasattr(r, "to_dict") else dict(r) for r in episodes]
    attempts = [r.to_dict() if hasattr(r, "to_dict") else dict(r) for r in attempts]
    from .campaign import evaluated_policy
    valid = [row for row in episodes if evaluated_policy(row)]
    confidence = {}
    for metric, extract in {
        "initial_success_rate": lambda r: float(r.get("initial_success", r.get("result") == "first_success")),
        "ultimate_success_rate": lambda r: float(r.get("result", r.get("outcome")) in
                                                  {"first_success", "episode_recovery_success"}),
        "complete_fail_rate": lambda r: float(r.get("result", r.get("outcome")) not in
                                               {"first_success", "episode_recovery_success"}),
    }.items():
        by_task = defaultdict(list)
        for row in valid:
            by_task[row.get("task", "unknown")].append(extract(row))
        confidence[metric] = cluster_bootstrap(by_task, samples=bootstrap_samples)
    failures = Counter((a.get("failure") or {}).get("type", "unknown") for a in attempts
                       if a.get("status") == "valid" and a.get("attempt_kind") == "initial"
                       and a.get("verdict", {}).get("hb_strict") != "success")
    return {
        "schema": "fede.report.v2", "metadata": dict(metadata or {}),
        "metrics": {"success": success_rates(episodes),
                    "recovery": conditional_recovery(attempts), "ci95": confidence},
        "failure_type_coverage": {t.value: {"root_failures": failures[t.value],
                                           "required": 20, "met": failures[t.value] >= 20}
                                  for t in FailureType},
        "replay_fidelity": replay_fidelity(attempts, bootstrap_samples=bootstrap_samples),
        "outcome_coverage": dict(Counter(a.get("outcome", "unlabelled") for a in attempts
                                         if a.get("status") == "valid")),
    }



def replay_fidelity(attempts, *, bootstrap_samples=10000):
    """Use pre-replay execution validity, so a mismatch cannot shrink the denominator."""
    from .campaign import validate_nonexecuted_failure
    attempts = list(attempts)
    excluded = [a for a in attempts if a.get("executed") is False and
                a.get("execution_status", a.get("status")) == "valid"]
    for row in excluded:
        validate_nonexecuted_failure(row)
    eligible = [a for a in attempts if a.get("execution_status", a.get("status")) == "valid"
                and a.get("executed") is not False]
    result = {"eligible_attempts": len(eligible), "nonexecuted_code_rejections": len(excluded),
              "mismatches": []}
    for name, check in (("digest", "digest_match"), ("state_equivalence", "state_match"),
                        ("verdict", "verdict_match")):
        values = defaultdict(list)
        for row in eligible:
            replay = row.get("replay") or {}
            matched = (replay.get(check) is True or
                       (name == "state_equivalence" and replay.get("digest_match") is True))
            matched = matched and replay.get("fresh_worker") is True
            values[row.get("task", "unknown")].append(float(matched))
        metric = cluster_bootstrap(values, samples=bootstrap_samples)
        metric["matched"] = sum(sum(v) for v in values.values())
        metric["micro"] = metric["matched"] / len(eligible) if eligible else None
        result[name] = metric
    for row in eligible:
        replay = row.get("replay") or {}
        if not all(replay.get(k) is True for k in ("digest_match", "verdict_match", "fresh_worker")):
            result["mismatches"].append({"attempt_id": row.get("attempt_id"),
                "execution_status": row.get("execution_status", row.get("status")),
                "final_status": row.get("status"), "reason": replay.get("reason", row.get("error")),
                "digest_match": replay.get("digest_match"),
                "state_match": replay.get("state_match"),
                "state_comparison": replay.get("state_comparison"),
                "verdict_match": replay.get("verdict_match"),
                "fresh_worker": replay.get("fresh_worker")})
    result["acceptance_passed"] = (bool(eligible) and result["state_equivalence"]["micro"] >= .99
                                   and result["verdict"]["micro"] == 1)
    result["raw_digest_acceptance_passed"] = (bool(eligible) and result["digest"]["micro"] >= .99
                                              and result["verdict"]["micro"] == 1)
    result["state_equivalence_policy"] = "raw digest match OR recorded state_match (frozen atol=1e-6)"
    return result

def write_report(report: dict[str, Any], path: str | Path) -> Path:
    from .campaign import write_json
    target = Path(path)
    write_json(target, report)
    return target


def _html_report(report):
    payload = html.escape(json.dumps(report, ensure_ascii=False, indent=2))
    status = html.escape(str(report.get("status", "unknown")))
    # Escaping the entire evidence payload also makes provider text safe to view.
    return ("<!doctype html><html lang='en'><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>FEDE campaign report</title><style>body{font:16px system-ui;"
            "max-width:1100px;margin:40px auto;padding:0 24px;color:#18222a}"
            "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f5f7;"
            "padding:24px;border-radius:8px}h1{font-size:28px}</style>"
            f"<h1>FEDE campaign report</h1><p>Status: {status}</p>"
            f"<p>Only verified receipts enter this report.</p><pre>{payload}</pre></html>\n")


def report_campaign(path, *, output=None, bootstrap_samples=10000):
    """Recompute from immutable receipts; never trust a previously written summary."""
    from .artifacts import POLICY, verify_finalization
    from .campaign import (
        _artifact_hash,
        completed_observation,
        evaluated_policy,
        fingerprint,
        summarise_matrix,
    )
    from .taxonomy import split_taxonomy

    root = Path(path).resolve()
    plan = json.loads((root / "plan.json").read_text())
    plan_hash = fingerprint({k: v for k, v in plan.items() if k != "sha256"})
    if plan_hash != plan["sha256"]:
        raise ValueError("campaign plan hash mismatch")
    expected = {cell["cell_id"] for cell in plan["cells"]}
    with sqlite3.connect((root / "campaign.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        paths = db.execute("SELECT cell_id, receipt FROM cells WHERE receipt IS NOT NULL").fetchall()
    rows = []
    finalized = 0
    for cell_id, relative in paths:
        if cell_id not in expected:
            raise ValueError("unexpected cell in campaign database")
        receipt_path = (root / relative).resolve()
        if not receipt_path.is_relative_to(root):
            raise ValueError("unsafe receipt path")
        receipt = json.loads(receipt_path.read_text())
        if receipt.get("plan_sha256") != plan_hash or receipt["row"]["cell_id"] != cell_id:
            raise ValueError("receipt is not bound to its frozen campaign cell")
        if fingerprint({k: v for k, v in receipt.items() if k != "sha256"}) != receipt["sha256"]:
            raise ValueError("receipt content hash mismatch")
        for name, digest in receipt["artifacts"].items():
            artifact = (root / name).resolve()
            if (not artifact.is_relative_to(root) or not artifact.is_file()
                    or _artifact_hash(artifact) != digest):
                raise ValueError(f"missing or changed campaign artifact: {name}")
        row = receipt["row"]
        finalized += verify_finalization(root, receipt, required=plan.get("artifact_policy") == POLICY)
        if row.get("backend") != plan["backend"]:
            raise ValueError("mixed backend evidence")
        rows.append(row)
    result = summarise_matrix(rows, bootstrap_samples=bootstrap_samples)
    if plan.get("frozen", {}).get("split"):
        result["split_taxonomy"] = split_taxonomy(plan["frozen"]["split"])
    attempts = [a for row in rows for a in row.get("attempts", [])]
    detail = build_report(rows, attempts, metadata={"plan_sha256": plan_hash},
                          bootstrap_samples=bootstrap_samples)
    invalid = sum(r.get("status") != "valid" for r in rows)
    unresolved = sum(not completed_observation(r) for r in rows)
    pending = len(expected) - len(rows)
    execution_incomplete = sum(r.get("execution_complete") is False for r in rows)
    result.update({"plan_sha256": plan_hash, "backend": plan["backend"],
                   "artifact_policy": plan.get("artifact_policy", "legacy_plan"),
                   "finalized_cells": finalized, "legacy_unfinalized_cells": len(rows) - finalized,
                   "expected_cells": len(expected), "recorded_cells": len(rows),
                   "pending_cells": pending, "invalid_cells": invalid,
                   "terminal_exclusions": sum(not evaluated_policy(r) and completed_observation(r)
                                              for r in rows),
                   "policy_budget_stops": sum(r.get("status") == "budget_exhausted" for r in rows),
                   "execution_incomplete_cells": execution_incomplete,
                   "status": "partial" if pending or unresolved else "complete",
                   "details": detail})
    if output is not None:
        target = Path(output)
        json_path = target if target.suffix == ".json" else target / "report.json"
        write_report(result, json_path)
        json_path.with_suffix(".html").write_text(_html_report(result), encoding="utf-8")
    return result
