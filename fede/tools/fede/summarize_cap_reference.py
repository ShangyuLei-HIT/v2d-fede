#!/usr/bin/env python3
"""Archive observed official-ASPIRE results without inventing missing verdicts.

Inputs are read-only. Rebuildable projections have immutable content-addressed
revisions and captured source bytes, including logs that an upstream retry may
subsequently overwrite. Timeout, Python sandbox status and task success remain
separate facts. This tool never controls a service or resubmits a model request.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.continuous_runtime import _publish


def digest(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


class Sources:
    def __init__(self):
        self.bytes = {}
        self.errors = []

    def read(self, path, *, default=None):
        path = Path(path)
        if not path.is_file():
            return default
        try:
            data = path.read_bytes()
            self.bytes[str(path.resolve())] = data
            return json.loads(data)
        except json.JSONDecodeError:
            self.errors.append({"path": str(path), "error": "incomplete_or_invalid_json"})
            return default

    def text(self, path):
        path = Path(path)
        if not path.is_file():
            return ""
        data = path.read_bytes()
        self.bytes[str(path.resolve())] = data
        return data.decode("utf-8", errors="replace")

    def reference(self, path):
        data = self.bytes.get(str(Path(path).resolve()))
        return {"path": str(Path(path).resolve()), "sha256": digest(data), "bytes": len(data)} if data is not None else None


def numbers(values):
    ordered = sorted(x for x in values if type(x) in (int, float) and math.isfinite(x) and x >= 0)
    if not ordered:
        return {"count": 0, "mean_seconds": None, "median_seconds": None, "p95_seconds": None,
                "min_seconds": None, "max_seconds": None, "cumulative_seconds": 0.}
    position = (len(ordered) - 1) * .95
    low = math.floor(position)
    high = math.ceil(position)
    p95 = ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return {"count": len(ordered), "mean_seconds": statistics.mean(ordered),
            "median_seconds": statistics.median(ordered), "p95_seconds": p95,
            "min_seconds": ordered[0], "max_seconds": ordered[-1],
            "cumulative_seconds": sum(ordered)}


def _boolean(value):
    if value in {"True", "true", "1"}:
        return True
    if value in {"False", "false", "0"}:
        return False
    return None


def trial_summary(path, sources):
    text = sources.text(path)
    folder = path.parent.name
    match = re.search(r"trial_(\d+)_sandboxrc_(-?\d+)_reward_([-\d.]+)_taskcompleted_([01])", folder)
    task = re.findall(r"Task Completed:\s*(True|False|true|false|None)", text)
    timed_out = bool(re.search(r"timed out after \d+ seconds|exceeded \d+s wall-clock limit", text))
    row = {"path": str(path.parent.resolve()), "summary_ref": sources.reference(path),
           "trial": int(match[1]) if match else None,
           "sandbox_rc": int(match[2]) if match else None,
           "task_completed": _boolean(task[-1]) if task else _boolean(match[4]) if match else None,
           "reward": float(match[3]) if match else None, "timed_out": timed_out,
           "classification": "truncated_unscored" if timed_out else "observed_trial_artifact",
           "native_action_count": None, "api_call_count": None}
    # TraceLogger.step enumerates API calls; it is not a simulator step counter.
    trace = sources.read(path.parent / "trace.json")
    if isinstance(trace, list):
        row["api_call_count"] = len(trace)
        row["trace_ref"] = sources.reference(path.parent / "trace.json")
    counters = sources.read(path.parent / "native_counters.json")
    if isinstance(counters, dict) and type(counters.get("native_action_count")) is int:
        row["native_action_count"] = counters["native_action_count"]
        row["native_counters_ref"] = sources.reference(path.parent / "native_counters.json")
    for name in ("code.py", "ensemble_candidates.txt", "ensemble_synthesis.txt"):
        sources.text(path.parent / name)
    return row


def aggregate_summary(reference, sources):
    candidates = []
    for name in ("summaries.json", "summary.json", "trial_results.json", "evaluation_summary.json"):
        for path in sorted(reference.rglob(name)):
            if "summary_revisions" in path.parts or "summary_sources" in path.parts:
                continue
            data = sources.read(path)
            if isinstance(data, dict) and ("trial_results" in data or "task_completed_count" in data or "executed_trials" in data):
                candidates.append((path, data))
    if candidates:
        path, data = candidates[-1]
        trials = data.get("trial_results", [])
        task_count = data.get("task_completed_count")
        if task_count is None and trials and all(type(r.get("task_completed")) is bool for r in trials):
            task_count = sum(r["task_completed"] for r in trials)
        return {"source": sources.reference(path), "executed_trials": data.get("executed_trials", len(trials) or None),
                "native_task_success_count": task_count, "sandbox_success_count": data.get("success_count"),
                "format": "official_json"}
    for path in sorted(reference.rglob("summaries.txt")):
        text = sources.text(path)
        n = re.search(r"Total number of trials:\s*(\d+)", text)
        values = re.search(r"Code generation success rate / Average reward / Task completed:\s*\n\s*([\d.]+)/([\d.]+)/(\d+)", text)
        if n and values:
            return {"source": sources.reference(path), "executed_trials": int(n[1]),
                    "native_task_success_count": int(values[3]), "sandbox_success_rate": float(values[1]),
                    "average_reward": float(values[2]), "format": "official_text"}
    return None


def relay_summary(relay, sources, *, started_unix=None, ended_unix=None, observed_unix=None):
    observed_unix = time.time() if observed_unix is None else observed_unix
    rows, excluded = [], []
    for directory in sorted(Path(relay).glob("request_*")):
        if not directory.is_dir():
            continue
        metadata = sources.read(directory / "request_meta.json", default={})
        events = []
        for line in sources.text(directory / "lifecycle.jsonl").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        request_start = events[0].get("at_unix") if events else None
        if request_start is None:
            match = re.match(r"request_(\d+)_", directory.name)
            request_start = int(match[1]) / 1e9 if match else None
        if request_start is not None and ((started_unix is not None and request_start < started_unix) or
                (ended_unix is not None and request_start > ended_unix)):
            excluded.append(directory.name)
            continue
        command = sources.read(directory / "command.json", default={})
        error = sources.read(directory / "error.json")
        response = sources.read(directory / "response_meta.json")
        native_events = sources.read(directory / "events.json", default=[])
        native_errors = [row for row in native_events if isinstance(row, dict) and row.get("method") == "error"]
        rate_limited = any(re.search(r"429|Too Many Requests", json.dumps(row)) for row in native_errors)
        queue_events = []
        for line in sources.text(directory / "queue_lifecycle.jsonl").splitlines():
            try:
                queue_events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        state = events[-1].get("state") if events else None
        if state is None:
            state = "completed" if response is not None else "failed" if error else (
                "queued" if queue_events and queue_events[-1].get("state") == "submitted" else "unknown")
        duration = command.get("duration_s")
        if duration is None and events and state in {"completed", "failed", "cancelled", "unknown"}:
            duration = events[-1].get("at_monotonic", 0.) - events[0].get("at_monotonic", 0.)
        if duration is None and error:
            duration = error.get("duration_s")
        cancelled = any(row.get("state") == "cancel_requested" for row in events)
        rows.append({"request_id": directory.name, "state": state, "started_unix": request_start,
            "duration_seconds": duration, "first_message_seconds": command.get("first_message_s"),
            "queue_wall_seconds": command.get("queue_wall_seconds"),
            "total_request_wall_seconds": command.get("total_request_wall_seconds", duration),
            "queue_events": queue_events, "native_provider_errors": native_errors, "native_429_observed": rate_limited,
            "observed_age_seconds": max(0., observed_unix - request_start) if request_start else None,
            "model_requested": metadata.get("model_requested"), "model_used": metadata.get("model_used"),
            "reasoning_effort": metadata.get("reasoning_effort"), "prompt_chars": metadata.get("prompt_chars"),
            "image_count": metadata.get("image_count"), "image_bytes": metadata.get("image_bytes"),
            "cancel_requested": cancelled, "cancellation_confirmed": events[-1].get("cancellation_confirmed") if events else None,
            "error": error, "response_present": response is not None,
            "source_refs": [sources.reference(directory / name) for name in
                ("request_meta.json", "command.json", "error.json", "response_meta.json", "lifecycle.jsonl", "events.json", "queue_lifecycle.jsonl")
                if sources.reference(directory / name) is not None]})
    counts = Counter(row["state"] for row in rows)
    return {"schema": "fede.cap.reference_relay_timing.v1", "requests": len(rows), "state_counts": dict(counts),
        "completed_latency": numbers(row["duration_seconds"] for row in rows if row["state"] == "completed"),
        "terminal_request_latency": numbers(row["duration_seconds"] for row in rows
            if row["state"] in {"completed", "failed", "cancelled"}),
        "pending_request_ids": [row["request_id"] for row in rows if row["state"] not in {"completed", "failed", "cancelled"}],
        "cancel_requested_count": sum(row["cancel_requested"] for row in rows),
        "confirmed_cancelled_count": sum(row["cancellation_confirmed"] is True for row in rows),
        "requests_with_native_429": [row["request_id"] for row in rows if row["native_429_observed"]],
        "completed_after_upstream_500s": [row["request_id"] for row in rows if row["state"] == "completed" and row["total_request_wall_seconds"] is not None and row["total_request_wall_seconds"] > 500.],
        "first_message_latency": numbers(row["first_message_seconds"] for row in rows),
        "requested_model_aliases": dict(Counter(row["model_requested"] for row in rows)),
        "actual_models": dict(Counter(row["model_used"] for row in rows)),
        "excluded_outside_reference_request_window": excluded, "request_inventory": rows,
        "timing_is_cumulative_per_request_not_process_wall": True,
        "pending_durations_are_censored": True}


def summarize(reference, relay, *, round_archive=None, fede_config=None):
    reference, relay = Path(reference).resolve(), Path(relay).resolve()
    sources = Sources()
    registration = sources.read(reference / "execution_registration.json", default={})
    lifecycle = sources.read(reference / "lifecycle.json")
    console = sources.text(reference / "console.log")
    config_text = sources.text(reference / "official_seed101.yaml")
    sources.read(reference / "launch_command.json")
    process = sources.read(reference / "process.json", default={})
    scheduling_delta = sources.read(reference / "service_scheduling_protocol_delta.json")
    aggregate = aggregate_summary(reference, sources)
    trials = [trial_summary(path, sources) for path in sorted(reference.rglob("summary.txt"))]
    timeout_events = len(re.findall(r"Trial \d+: soft timeout after \d+s, interrupting worker", console))
    retries = [{"attempt": int(a), "maximum": int(b)} for a, b in
               re.findall(r"Trial \d+: timeout on attempt (\d+)/(\d+), retrying", console)]
    ended = registration.get("started_unix", 0.) + lifecycle["wall_seconds"] if lifecycle and lifecycle.get("wall_seconds") is not None else None
    timing = relay_summary(relay, sources, started_unix=registration.get("started_unix"), ended_unix=ended)
    finalized = lifecycle is not None and aggregate is not None
    quota_events = [line for line in console.splitlines() if re.search(r"EDQUOT|Disk quota exceeded|Errno 122", line, re.IGNORECASE)]
    for row in timing["request_inventory"]:
        if row["error"] and re.search(r"EDQUOT|Disk quota exceeded|Errno 122", str(row["error"]), re.IGNORECASE):
            quota_events.append({"request_id": row["request_id"], "error": row["error"]})
    horizon = registration.get("native_horizon")
    horizon_source = ROOT / "renference/code/ASPIRE-paper/aspire/sim/cap/envs/simulators/robosuite_handover.py"
    source_text = sources.text(horizon_source)
    match = re.search(r"max_steps\s*:\s*int\s*=\s*(\d+)", source_text)
    if horizon is None and match:
        horizon = int(match[1])
    result = {"schema": "fede.cap.reference_validation.v2", "reference_root": str(reference),
        "status": "finalized" if finalized else "incomplete" if lifecycle else "running", "finalized": finalized,
        "task": registration.get("task"), "seed": registration.get("seed"),
        "task_completed": bool(aggregate["native_task_success_count"]) if finalized and aggregate.get("native_task_success_count") is not None else None,
        "native_task_success_count": aggregate.get("native_task_success_count") if finalized else None,
        "native_task_success_rate": aggregate["native_task_success_count"] / aggregate["executed_trials"]
            if finalized and aggregate.get("executed_trials") and aggregate.get("native_task_success_count") is not None else None,
        "planned_seed_slots": 1, "official_aggregate": aggregate, "trial_observations": trials,
        "lifecycle": lifecycle, "launcher_process_record": process,
        "service_scheduling_protocol_delta": scheduling_delta,
        "soft_timeout_events": timeout_events, "timeout_retry_announcements": retries,
        "attempt_slots_entered_by_retry_loop": 1 + len(retries) if registration else None,
        "attempts_with_surviving_trial_artifacts": len(trials),
        "physical_episode_ids": None, "native_reset_inventory_complete": False,
        "native_action_count": sum(row["native_action_count"] for row in trials)
            if trials and len(trials) == 1 + len(retries) and all(row["native_action_count"] is not None for row in trials) else None,
        "native_execution_inventory_gap": "Upstream trial artifacts lack authoritative per-reset physical IDs/action counters; API trace steps are not physics ticks.",
        "budget": {"per_attempt_wall_seconds": registration.get("runner_timeout_s", 1000),
            "maximum_attempts": max((row["maximum"] for row in retries), default=2),
            "retry_policy": "one fresh-reset retry only after timeout; do not report retries as independent benchmark seeds",
            "native_horizon": horizon,
            "native_horizon_source": sources.reference(horizon_source),
            "process_wall_seconds": lifecycle.get("wall_seconds") if lifecycle else None},
        "condition": {"paper_commit": registration.get("paper_commit"),
            "information_boundary": "pinned upstream ASPIRE API; not FEDE offline_data_engine full-information access",
            "actual_model": registration.get("relay", {}).get("model"),
            "reasoning_effort": registration.get("relay", {}).get("reasoning_effort"),
            "model_alias_difference": registration.get("model_identity_difference"),
            "paper_model_condition_reproduction": False,
            "sam31": registration.get("sam31"),
            "ensemble": "use_parallel_ensemble: true" in config_text,
            "multimodel": "use_multimodel: true" in config_text},
        "quota_stop": {"observed": bool(quota_events), "events": quota_events,
                       "policy": "EDQUOT stops affected writes and dispatch; never fall back to Personal"},
        "reporting_rule": "sandbox success, native task success and timeout/infra closure are separate; an incomplete run is not 0/1",
        "source_parse_errors": sources.errors}
    result["implementation_sha256"] = digest(Path(__file__).read_bytes())
    if round_archive:
        comparison = compare_rounds(round_archive, result, sources, fede_config=fede_config)
        result["fede_comparison"] = comparison
    result["source_manifest"] = [sources.reference(path) for path in sorted(sources.bytes)]
    return result, timing, sources


def compare_rounds(archive, reference, sources, *, fede_config=None):
    config = sources.read(fede_config, default={}) if fede_config else {}
    template = config.get("session_template", config)
    budget = template.get("contracts", {}).get("budget", {})
    total_wall = template.get("session_limits", {}).get("max_wall_seconds", budget.get("session_wall_seconds"))
    rows = []
    for path in sorted((Path(archive) / "rounds").glob("*/round_manifest.json")):
        manifest = sources.read(path, default={})
        local_config = config or sources.read(path.parent / "driver_config.json", default={})
        local_template = local_config.get("session_template", local_config)
        local_budget = local_template.get("contracts", {}).get("budget", {})
        wall = local_template.get("session_limits", {}).get("max_wall_seconds", local_budget.get("session_wall_seconds", total_wall))
        protocol = manifest.get("protocol", {})
        retries = protocol.get("max_timeout_retries")
        metrics = sources.read(path.parent / "metrics.json")
        selected = [case for case in manifest.get("cases", []) if case.get("task") == reference["task"] and
                    case.get("execution_seed", case.get("seed")) == reference["seed"]]
        rows.append({"round_id": manifest.get("round_id"), "agent_revision": manifest.get("agent_revision"),
            "selected_matching_task_seed_cases": selected, "metrics": metrics,
            "status": "sealed" if (path.parent / "round_seal.json").is_file() else "running",
            "total_wall_seconds_per_root": wall, "information_profile": protocol.get("information_role", "offline_data_engine"),
            "native_horizon": protocol.get("native_horizon_steps", local_budget.get("native_horizon_steps", local_template.get("max_steps"))),
            "maximum_timeout_retries": retries,
            "maximum_case_wall_seconds": wall * (1 + retries) if wall is not None and retries is not None else None,
            "actual_model": protocol.get("model", local_template.get("model")),
            "reasoning_effort": protocol.get("reasoning_effort", local_template.get("reasoning_effort")),
            "automatic_timeout_retry": bool(retries) if retries is not None else None,
            "slot_aggregation": protocol.get("slot_aggregation"),
            "budget_rule": "generation and native execution share each root deadline; a timeout retry is a separate fresh-reset root"})
    return {"rounds": rows, "task_seed_comparison_available": bool(rows),
        "same_benchmark_condition": False,
        "differences": ["FEDE full-information access differs from pinned upstream ASPIRE inputs",
            "official requested ensemble model aliases route to gpt-6.1-sol medium; this is not the original paper model ensemble",
            "reference allows 1000 seconds per attempt and one timeout-only fresh-reset retry; FEDE total-root budget and retry policy are reported separately",
            "reference task success remains unknown without a finalized aggregate; sandbox_rc is not task completion"],
        "reference_finalized": reference["finalized"]}


def write_reports(reference, result, timing, sources):
    output = Path(reference)
    source_index = {}
    for path, data in sources.bytes.items():
        key = digest(data)[7:]
        # JSON stores exact source bytes losslessly, including non-JSON console
        # fragments. Avoid writing to any input path or copying model weights.
        import base64
        _publish(output / "summary_sources" / (key + ".json"), {
            "sha256": "sha256:" + key, "bytes": len(data), "base64": base64.b64encode(data).decode("ascii")})
        source_index[path] = "summary_sources/" + key + ".json"
    for name, payload in (("validation_result", result), ("timing_summary", timing)):
        payload = {**payload, "captured_source_blobs": source_index}
        data = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        _publish(output / "summary_revisions" / (name + "_" + digest(data)[7:] + ".json"), payload)
        _publish(output / (name + ".json"), payload, replace=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--relay-root", type=Path, required=True)
    parser.add_argument("--round-archive", type=Path)
    parser.add_argument("--fede-config", type=Path)
    args = parser.parse_args(argv)
    result, timing, sources = summarize(args.reference, args.relay_root,
        round_archive=args.round_archive, fede_config=args.fede_config)
    write_reports(args.reference, result, timing, sources)
    print(json.dumps({"status": result["status"], "finalized": result["finalized"],
        "task_completed": result["task_completed"], "soft_timeout_events": result["soft_timeout_events"],
        "request_states": timing["state_counts"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
