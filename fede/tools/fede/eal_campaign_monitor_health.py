"""Read-only health projection for the frozen two-model EAL campaign.

This module never dispatches a model, changes a trial or signals a process.
Physical task failures and exhausted trial budgets remain evaluation outcomes.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from fede.eal.native_certification import process_still_live
from fede.eal.scenes.native import phase_watchdog_deadline
from fede.providers.base import scrub_secrets
from fede.rsi.round_archive import RoundArchive

SCHEMA = "fede.eal.hourly_health_snapshot.v1"
MODELS = ("gpt-6.1-sol", "deepseek-v4.1-flash")
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_EDGE_TAIL = 128 * 1024
MAX_SEAL_VERIFY_BYTES = 128 * 1024 * 1024
INFRA_FAILURES = {"dependency_error", "source_error", "protocol_violation", "provider_error",
                  "provider_failure", "provider_timeout", "infrastructure_error"}
PROVIDER_ERRORS = {"ProviderError", "ProviderTimeout", "BusyError", "ConnectionError",
                   "TimeoutError", "HTTPError", "URLError"}


def _read(path, default=None):
    try:
        path = Path(path)
        if path.stat().st_size > MAX_JSON_BYTES:
            return default
        return json.loads(path.read_text())
    except (OSError, ValueError, UnicodeError):
        return default


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _resolve(path, base):
    value = Path(path)
    return (value if value.is_absolute() else base / value).resolve()


def _live(identity):
    if (not isinstance(identity, dict) or set(identity) != {"pid", "start_ticks", "boot_id"}
            or type(identity["pid"]) is not int or identity["pid"] <= 1
            or type(identity["start_ticks"]) is not int or identity["start_ticks"] <= 0):
        return False
    try:
        return process_still_live(identity)
    except (OSError, ValueError, KeyError):
        return False


def _edge_progress(path):
    """Read only a bounded tail of the live edge stream; ignore a partial row."""
    result = {"bytes": 0, "mtime_unix": None, "last_committed_physics_tick": None}
    try:
        stat = path.stat()
        result.update(bytes=stat.st_size, mtime_unix=stat.st_mtime)
        with path.open("rb") as stream:
            start = max(0, stat.st_size - MAX_EDGE_TAIL)
            stream.seek(start)
            data = stream.read(MAX_EDGE_TAIL)
        rows = data.splitlines()
        if start and rows:
            rows = rows[1:]
        for line in reversed(rows):
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if isinstance(row, dict) and row.get("phase") == "commit":
                result["last_committed_physics_tick"] = row.get("physics_tick_end", row.get("physics_tick"))
                break
    except OSError:
        pass
    return result


def _ordinary_program_error(value):
    text = str(value.get("reason", value.get("error", "")))
    return (value.get("error_type") in {"TrialProgramError", "AgentPolicyError", "ActionRejected"}
            or any(token in text for token in ("ASPIRE callback exhausted", "frozen trial program repair policy",
                                               "invalid_policy_action", "TrialProgramError:", "AgentPolicyError:")))


def _problem(path, model, case, kind):
    value = _read(path, {})
    if not isinstance(value, dict):
        value = {}
    key = "/".join((model, case, kind, path.name)) + ":" + _hash(path)
    return {"key": key, "kind": kind, "model": model, "case_id": case,
            "evidence_ref": str(path.resolve()),
            "error_type": value.get("error_type", value.get("failure_class")),
            "reason": scrub_secrets(str(value.get("reason", value.get("error", "")))[:800])}


def _trial_progress(episode, now):
    native = episode / "native"
    report = _read(native / "agent_trial/report.json", {}) or {}
    requests = list((native / "provider_usage").glob("*_request.json"))
    responses = list((native / "provider_usage").glob("*_response.json"))
    failures = list((native / "provider_usage").glob("*_failure.json"))
    unknown = sum(bool((_read(p, {}) or {}).get("reserved_usage_retained"))
                  or (_read(p, {}) or {}).get("error_type") in {"ProviderTimeout", "TimeoutError"}
                  for p in failures)
    process = _read(native / "process.json", {}) or {}
    identity = process.get("identity")
    request = _read(native / "native_request.json", {}) or {}
    budget = request.get("effective_budget")
    start = _read(native / "budget_policy_start.json", {}) or {}
    end = _read(native / "budget_policy_end.json", {}) or {}
    phase = "finalize" if end else "policy" if start else "setup"
    deadline = None
    boundary_error = None
    if isinstance(budget, dict) and identity:
        try:
            origin = (start["policy_started_monotonic"] - start["setup_wall_seconds"]
                      if start else identity["start_ticks"] / os.sysconf("SC_CLK_TCK"))
            phase, deadline = phase_watchdog_deadline(native, budget, origin=origin, now=time.monotonic())
        except (OSError, ValueError, TypeError, KeyError) as exc:
            boundary_error = type(exc).__name__ + ": " + str(exc)
    edges = _edge_progress(native / "native_edges.jsonl")
    progress = {"case_id": episode.name, "physical_episode_id": report.get("physical_episode_id"),
        "phase": phase, "phase_deadline_monotonic": deadline, "phase_boundary_error": boundary_error,
        "native_process_identity": identity, "native_process_alive": _live(identity),
        "native_edges": edges, "provider_requests": len(requests), "provider_responses": len(responses),
        "provider_failures": len(failures), "provider_unknown_requests": unknown,
        "provider_pending_requests": max(0, len(requests) - len(responses) - len(failures)),
        "callback_count": report.get("callback_count", report.get("program_decisions", 0)),
        "returned_native_commands": report.get("returned_native_commands", report.get("commands_emitted", 0)),
        "program_revisions": len(report.get("program_revisions", report.get("programs", []))),
        "native_receipt_available": (native / "native_receipt.json").is_file(),
        "terminal_result_available": (native / "result.json").is_file(),
        "watchdog_stop": _read(native / "watchdog_stop.json")}
    progress["progress_fingerprint"] = hashlib.sha256(json.dumps({key: progress[key] for key in (
        "case_id", "phase", "provider_requests", "provider_responses", "provider_failures", "callback_count",
        "returned_native_commands", "program_revisions", "native_receipt_available", "terminal_result_available")}
        | {"edges": edges}, sort_keys=True).encode()).hexdigest()
    return progress


def _verify_round_seal(archive_root, round_id):
    """Full hash verification for small receipts; bounded metadata check otherwise."""
    archive = RoundArchive(archive_root)
    directory = archive.directory(round_id)
    seal = _read(directory / "round_seal.json")
    if not isinstance(seal, dict) or seal.get("status") != "complete":
        raise ValueError("round is not normally sealed")
    files = seal.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("round seal lacks its immutable file index")
    total = 0
    for name in files:
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("round seal references outside its archive")
        total += path.stat().st_size
    if total <= MAX_SEAL_VERIFY_BYTES:
        archive.verify_seal(round_id)
        return {"verification": "all_indexed_file_hashes", "indexed_bytes": total}
    for name in ("round_manifest.json", "case_ledger.jsonl", "metrics.json", "trajectory_inventory.parquet"):
        if name not in files or _hash(directory / name) != files[name]:
            raise ValueError("round seal metadata hash mismatch")
    return {"verification": "manifest_ledger_metrics_inventory_hashes", "indexed_bytes": total,
            "full_verification_deferred": True}


def inspect_campaign(path, previous=None, now=None):
    """Return a bounded JSON health snapshot; perform no repair or dispatch."""
    root = Path(path).resolve()
    now = time.time() if now is None else float(now)
    previous = previous or {}
    issues, details, observed = [], [], []

    def issue(code, detail=None):
        if code not in issues:
            issues.append(code)
        if detail:
            details.append({"code": code, **detail})

    manifest = _read(root / "manifest.json")
    state = _read(root / "supervisor/status.json")
    launch = _read(root / "background_launch.json", {}) or {}
    identity = launch.get("identity")
    supervisor_alive = _live(identity)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("models"), list):
        issue("campaign_manifest_missing_or_invalid")
        manifest = {"models": []}
    if (len(manifest["models"]) != 2 or
            {row.get("model") for row in manifest["models"] if isinstance(row, dict)} != set(MODELS)):
        issue("campaign_model_set_invalid")
    if not isinstance(state, dict):
        issue("supervisor_status_missing_or_invalid")
        state = {}
    terminal = state.get("status") == "complete"
    if not terminal:
        if not identity:
            issue("supervisor_identity_missing")
        elif not supervisor_alive:
            issue("supervisor_process_not_live")
        if state.get("status") in {"stopped", "failed", "interrupted", "unknown"}:
            issue("supervisor_stopped_before_full_matrix", {"status": state.get("status")})
    old_observed = set(previous.get("observed_problem_keys", []))
    models, active = [], None
    for registered in manifest["models"]:
        if not isinstance(registered, dict):
            issue("model_registration_invalid")
            continue
        model = registered.get("model", "unknown")
        try:
            config_path = _resolve(registered["config"], root)
            config = _read(config_path)
            if not isinstance(config, dict):
                issue("model_configuration_missing_or_invalid", {"model": model})
                config = {}
            campaign = _resolve(registered["campaign_output"], root)
        except (KeyError, ValueError, TypeError):
            issue("model_registration_invalid", {"model": model})
            continue
        episodes = sorted((campaign / "episodes").glob("*"), key=lambda p: p.name)
        commits = sum((p / "comparison_commit.json").is_file() for p in episodes)
        results = sum((p / "native/result.json").is_file() for p in episodes)
        intents = sum((p / "intent.json").is_file() for p in episodes)
        provider_responses = provider_failures = unknown_requests = 0
        native_statuses = {}
        unresolved = []
        for episode in episodes:
            native = episode / "native"
            responses = list((native / "provider_usage").glob("*_response.json"))
            failures = list((native / "provider_usage").glob("*_failure.json"))
            if not failures:
                failures = list((native / "agent_trial/generation").glob("*/failure.json"))
            provider_responses += len(responses)
            provider_failures += len(failures)
            for failure in failures:
                value = _read(failure, {}) or {}
                unknown_requests += int(value.get("reserved_usage_retained") is True
                    or value.get("outcome") == "unknown" or value.get("error_type") in {"ProviderTimeout", "TimeoutError"})
                if (value.get("error_type") in PROVIDER_ERRORS or value.get("outcome") == "unknown"
                        or value.get("reserved_usage_retained") is True):
                    problem = _problem(failure, model, episode.name, "provider_failure")
                    observed.append(problem["key"])
                    if problem["key"] not in old_observed:
                        issue("new_provider_transport_failure", problem)
            for failure_name in ("launcher_failure.json", "reconciliation_failure.json"):
                failure = episode / failure_name
                if failure.is_file():
                    problem = _problem(failure, model, episode.name, failure_name)
                    observed.append(problem["key"])
                    if problem["key"] not in old_observed:
                        issue("new_launcher_or_reconciliation_failure", problem)
            raw = _read(native / "result.json")
            if isinstance(raw, dict):
                status = raw.get("failure_class") or raw.get("status", "unknown")
                native_statuses[status] = native_statuses.get(status, 0) + 1
                if raw.get("failure_class") in INFRA_FAILURES and not _ordinary_program_error(raw):
                    problem = _problem(native / "result.json", model, episode.name, "native_infrastructure_failure")
                    observed.append(problem["key"])
                    if problem["key"] not in old_observed:
                        issue("new_native_infrastructure_failure", problem)
            elif (episode / "intent.json").is_file():
                unresolved.append(episode)
        if unresolved:
            latest = max(unresolved, key=lambda p: (p / "intent.json").stat().st_mtime)
            progress = _trial_progress(latest, now)
            progress["model"] = model
            if active is None or (latest / "intent.json").stat().st_mtime > active[0]:
                active = ((latest / "intent.json").stat().st_mtime, progress)
        summary = _read(campaign / "summary.json", {}) or {}
        models.append({"model": model, "campaign_output": str(campaign), "registered_intents": intents,
            "native_results": results, "committed_cases": commits, "provider_responses": provider_responses,
            "provider_failures": provider_failures, "provider_unknown_requests": unknown_requests,
            "native_status_counts": native_statuses, "summary_status": summary.get("status"),
            "unresolved_intent_case_ids": [p.name for p in unresolved],
            "physical_matrix_complete": summary.get("physical_matrix_complete"),
            "round_accounting": summary.get("round_accounting"), "round_seal_verification": {}})
        if terminal:
            row = models[-1]
            if (commits != 144 or results != 144 or intents != 144 or summary.get("status") != "complete"
                    or summary.get("all_trials_accounted") is not True or summary.get("committed_episodes") != 144):
                issue("supervisor_complete_with_incomplete_matrix", {"model": model})
            for agent in ("cap", "aspire"):
                try:
                    round_id = config["round_ids"][agent]
                    archive = _resolve(config["agent_snapshots"][agent]["archive_root"], config_path.parent)
                    row["round_seal_verification"][agent] = _verify_round_seal(archive, round_id)
                    sealed = _read(RoundArchive(archive).directory(round_id) / "round_seal.json", {}) or {}
                    if sealed.get("N_planned") != 72:
                        raise ValueError("round seal denominator differs from 72")
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    issue("round_seal_verification_failed", {"model": model, "agent": agent,
                        "reason": type(exc).__name__ + ": " + str(exc)})
    current = active[1] if active else None
    if current:
        before = previous.get("active_trial") or {}
        no_progress_hour = (now - previous.get("checked_unix", now) >= 3600
            and before.get("case_id") == current["case_id"] and before.get("model") == current["model"]
            and before.get("progress_fingerprint") == current["progress_fingerprint"])
        if current["phase_boundary_error"]:
            issue("invalid_native_phase_boundary", {"case_id": current["case_id"],
                "reason": current["phase_boundary_error"]})
        if (no_progress_hour and current["phase_deadline_monotonic"] is not None
                and time.monotonic() > current["phase_deadline_monotonic"]):
            issue("no_native_progress_beyond_frozen_phase_deadline", {"case_id": current["case_id"],
                "phase": current["phase"], "automatic_replay": False})
    complete = terminal and not any(code in issues for code in (
        "supervisor_complete_with_incomplete_matrix", "round_seal_verification_failed",
        "campaign_manifest_missing_or_invalid", "campaign_model_set_invalid", "model_registration_invalid",
        "model_configuration_missing_or_invalid")) and {r["model"] for r in models} == set(MODELS)
    if terminal:
        seal = _read(root / "supervisor/supervisor_seal.json", {}) or {}
        try:
            if (seal.get("status") != "complete"
                    or seal.get("status_sha256") != _hash(root / "supervisor/status.json")
                    or seal.get("lifecycle_sha256") != _hash(root / "supervisor/lifecycle.jsonl")):
                raise ValueError("supervisor seal hash mismatch")
        except (OSError, ValueError):
            issue("supervisor_seal_verification_failed")
            complete = False
    issue_payload = {"campaign": str(root), "issues": sorted(issues),
                     "details": sorted(details, key=lambda r: json.dumps(r, sort_keys=True))}
    fingerprint = hashlib.sha256(json.dumps(issue_payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return {"schema": SCHEMA, "checked_unix": now, "campaign": str(root),
        "supervisor_status": state.get("status", "unknown"), "supervisor_process_identity": identity,
        "supervisor_alive": supervisor_alive, "complete": complete, "healthy": not issues,
        "issues": sorted(issues), "issue_details": details, "issue_fingerprint": fingerprint,
        "observed_problem_keys": sorted(set(observed)), "models": models, "active_trial": current,
        "automatic_replay": False, "interval_seconds": 3600,
        "definition": "No source/task tuning or replay; ordinary physical, program and trial-budget outcomes remain evaluation data."}
