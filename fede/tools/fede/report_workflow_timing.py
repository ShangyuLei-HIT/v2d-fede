#!/usr/bin/env python3
"""Report observed native-workflow timing without treating worker sums as wall.

Example: .venv/bin/python tools/fede/report_workflow_timing.py \
    --input runs/CAMPAIGN --output runs/CAMPAIGN/analysis/timing_v1

Reads timing_*.jsonl recursively. Outputs report.json and phase/task/root/round/
span CSVs. Incomplete intervals and malformed trailing writes remain explicit.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

DIMENSIONS = ("campaign_id", "round_id", "task_id", "root_id", "purpose", "agent", "robot", "candidate_id")
ROOT_GROUP = ("root_id", "purpose", "round_id", "task_id", "agent", "robot")
SKIP_DIRECTORIES = {".git", ".cache", ".runtime", "__pycache__", "node_modules", "execution_tree",
                    "agent_revisions", "source", "source_snapshot", "source_snapshots", "scene_deployments",
                    "assets", "vendor", "src", "tools"}


def _percentile(values, percentile):
    if not values:
        return None
    values = sorted(values)
    point = (len(values) - 1) * percentile
    lo, hi = math.floor(point), math.ceil(point)
    return values[lo] + (values[hi] - values[lo]) * (point - lo)


def _union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if end < start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return sum(end - start for start, end in merged) / 1e9


def _dimensions(metadata):
    result = {key: metadata.get(key) for key in DIMENSIONS}
    result["root_id"] = metadata.get("physical_episode_id", metadata.get("root_id"))
    result["task_id"] = metadata.get("task_id", metadata.get("episode_id", metadata.get("task")))
    if result["round_id"] is None and metadata.get("round_index") is not None:
        result["round_id"] = f"H{int(metadata['round_index']):04d}"
    return result


def read_events(inputs):
    paths = set()
    for name in inputs:
        path = Path(name)
        if path.is_file():
            paths.add(path.resolve())
        elif path.is_dir():
            for directory, children, names in os.walk(path, followlinks=False):
                children[:] = [name for name in children if name not in SKIP_DIRECTORIES]
                paths.update((Path(directory) / name).resolve() for name in names
                             if name.startswith("timing_") and name.endswith(".jsonl"))
        else:
            raise FileNotFoundError(path)
    events, warnings, seen = [], [], {}
    for path in sorted(paths):
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    if row.get("schema") != "fede.timing.event.v1":
                        raise ValueError("unsupported timing schema")
                except (ValueError, AttributeError) as exc:
                    warnings.append({"file": str(path), "line": number, "error": type(exc).__name__,
                                     "reason": "unreadable timing event; prior complete events retained"})
                    continue
                key = row.get("recorder_id"), row.get("sequence")
                encoded = json.dumps(row, sort_keys=True)
                if key in seen:
                    if seen[key] != encoded:
                        raise ValueError("conflicting timing events with the same recorder/sequence")
                    continue
                seen[key] = encoded
                events.append(row)
    return events, warnings, [str(path) for path in sorted(paths)]


def summarize_timing(inputs):
    events, warnings, files = read_events(inputs)
    recorder_starts = {row['recorder_id']:row for row in events if row['event_type']=='recorder_start'}
    cpu_intervals = []
    for row in events:
        if row['event_type']!='recorder_close':
            continue
        start = recorder_starts.get(row['recorder_id'],{})
        first,last = start.get('process_cpu_ns'),row.get('process_cpu_ns')
        if type(first) is int and type(last) is int and last>=first:
            cpu_intervals.append({'process_id':row['process_id'],'recorder_id':row['recorder_id'],
                'start':first,'end':last,**_dimensions(start.get('context',{}))})

    def cpu_summary(keys=(),values=()):
        # Attribute a complete recorder only when its frozen context identifies
        # this exact group. Never assign a campaign parent's CPU to each child.
        selected = [row for row in cpu_intervals if all(row.get(k)==v for k,v in zip(keys,values))]
        processes = defaultdict(list)
        for row in selected:
            processes[row['process_id']].append((row['start'],row['end']))
        return {'observed_process_cpu_seconds':sum(_union(intervals) for intervals in processes.values()) if selected else None,
                'cpu_completed_recorder_count':len(selected),
                'cpu_time_scope':'CPU clock union per process across closed recorders with matching frozen context; child processes separate; GPU device time excluded'}

    beginnings, endings, last_clock = {}, {}, {}
    for row in events:
        recorder = row["recorder_id"]
        if row.get("monotonic_ns", 0) >= last_clock.get(recorder, {}).get("monotonic_ns", 0):
            last_clock[recorder] = row
        if row["event_type"] == "span_begin":
            beginnings[row["span_id"]] = row
        elif row["event_type"] == "span_end":
            endings[row["span_id"]] = row
    nodes = {**beginnings, **endings}
    resolved = {}

    def metadata_for(span_id, visiting=()):
        if span_id in resolved:
            return resolved[span_id]
        if span_id is None or span_id not in nodes:
            return {}, []
        if span_id in visiting:
            raise ValueError("cyclic timing parent references")
        row = nodes[span_id]
        ancestor, stages = metadata_for(row.get("parent_span_id"), (*visiting, span_id))
        metadata = {**ancestor, **row.get("context", {}), **row.get("attributes", {})}
        metadata.update({key: value for key, value in row.get("metrics", {}).items()
                         if key in (*DIMENSIONS, "physical_episode_id", "round_index", "episode_id", "task")})
        result = metadata, [*stages, row["stage"]]
        resolved[span_id] = result
        return result

    measurements = []
    for span_id in sorted(nodes):
        begin, end = beginnings.get(span_id), endings.get(span_id)
        source = end or begin
        metadata, ancestry = metadata_for(span_id)
        started = source["start_monotonic_ns"]
        endpoint = end or last_clock[source["recorder_id"]]
        ended = end["end_monotonic_ns"] if end else max(started, endpoint["monotonic_ns"])
        elapsed = max(0, ended - started) / 1e9
        complete = bool(end and end.get("complete", True))
        clock_offset = endpoint["utc_unix_ns"] - endpoint["monotonic_ns"]
        measurements.append({"kind": "span", "span_id": span_id, "parent_span_id": source.get("parent_span_id"),
            **_dimensions(metadata), "stage": source["stage"], "category": source.get("category"),
            "process_id": source["process_id"], "boot_id": source.get("boot_id"),
            "recorder_id": source["recorder_id"], "thread_id": source.get("thread_id"),
            "count": 1, "complete": complete, "status": end.get("status", "ok") if end else "open",
            "exception_count": int(bool(end and end.get("status") == "error")), "partial_count": int(not complete),
            "inclusive_wall_seconds": elapsed,
            "exclusive_wall_seconds": end.get("exclusive_wall_seconds") if end else None,
            "duration_is_lower_bound": not complete, "missing_begin_event": begin is None,
            "start_monotonic_ns": started, "end_monotonic_ns": ended,
            "start_utc_unix_ns": started + clock_offset, "end_utc_unix_ns": ended + clock_offset,
            "metrics": end.get("metrics", {}) if end else {}, "ancestor_stages": ancestry[:-1]})
    for event in events:
        if event["event_type"] != "aggregate_flush":
            continue
        if event.get("snapshot_mode") != "delta":
            raise ValueError("aggregate timing input must explicitly declare delta semantics")
        for item in event.get("aggregates", []):
            ancestor, ancestry = metadata_for(item.get("parent_span_id"))
            metadata = {**ancestor, **event.get("context", {}), **item.get("attributes", {})}
            started, ended = item["first_start_monotonic_ns"], item["last_end_monotonic_ns"]
            offset = event["utc_unix_ns"] - event["monotonic_ns"]
            measurements.append({"kind": "aggregate", "aggregation_id": item["aggregation_id"],
                "span_id": None, "parent_span_id": item.get("parent_span_id"), **_dimensions(metadata),
                "stage": item["stage"], "category": item.get("category"),
                "process_id": event["process_id"], "boot_id": event.get("boot_id"),
                "recorder_id": event["recorder_id"], "thread_id": None,
                "count": item["count"], "complete": item["partial_count"] == 0,
                "status": "aggregate", "exception_count": item["exception_count"], "partial_count": item["partial_count"],
                "inclusive_wall_seconds": item["inclusive_wall_seconds"],
                "exclusive_wall_seconds": item["exclusive_wall_seconds"],
                "duration_is_lower_bound": item["partial_count"] > 0,
                "start_monotonic_ns": started, "end_monotonic_ns": ended,
                "start_utc_unix_ns": started + offset, "end_utc_unix_ns": ended + offset,
                "metrics": item["metric_totals"], "metric_observation_counts": item.get("metric_observation_counts", {}),
                "metric_unavailable_counts": item.get("metric_unavailable_counts", {}),
                "ancestor_stages": [*ancestry, *item.get("measure_path", [])]})

    def group_by(keys):
        groups = defaultdict(list)
        for row in measurements:
            key = tuple(row.get(name) for name in keys)
            if all(value is None for value in key):
                continue
            groups[key].append(row)
        result = []
        for key, values in groups.items():
            spans = [row["inclusive_wall_seconds"] for row in values if row["kind"] == "span" and row["complete"]]
            # Inclusive measurements are useful within a phase. Across phases,
            # parent and child intervals count the same wall time repeatedly.
            span_ids = {row["span_id"] for row in values if row["kind"] == "span"}
            aggregate_paths = {(row["recorder_id"], row["parent_span_id"],
                                tuple([*row["ancestor_stages"], row["stage"]]))
                               for row in values if row["kind"] == "aggregate"}
            nested_overlap = False
            for row in values:
                parent = row["parent_span_id"]
                while parent in nodes:
                    if parent in span_ids:
                        nested_overlap = True
                        break
                    parent = nodes[parent].get("parent_span_id")
                if row["kind"] == "aggregate":
                    path = tuple(row["ancestor_stages"])
                    nested_overlap |= any((row["recorder_id"], row["parent_span_id"], path[:length])
                                          in aggregate_paths for length in range(1, len(path) + 1))
            boots = {row["boot_id"] for row in values}
            clock = "monotonic" if len(boots) == 1 and None not in boots else "utc"
            start_key, end_key = ("start_monotonic_ns", "end_monotonic_ns") if clock == "monotonic" else ("start_utc_unix_ns", "end_utc_unix_ns")
            starts, ends = [row[start_key] for row in values], [row[end_key] for row in values]
            counters, unavailable = {}, defaultdict(int)
            for row in values:
                for name, count in row.get("metric_unavailable_counts", {}).items():
                    unavailable[name] += count
                for name, value in row["metrics"].items():
                    if value is None:
                        counters.setdefault(name, None)
                        if name not in row.get("metric_unavailable_counts", {}):
                            unavailable[name] += 1
                    elif isinstance(value, (int, float)) and not isinstance(value, bool):
                        counters[name] = (counters.get(name) or 0) + value
            result.append({**dict(zip(keys, key)), "measurement_count": sum(row["count"] for row in values),
                **cpu_summary(keys,key),
                "completed_span_count": len(spans), "aggregate_measurement_count": sum(row["count"] for row in values if row["kind"] == "aggregate"),
                "failed_count": sum(row["exception_count"] for row in values), "partial_count": sum(row["partial_count"] for row in values),
                "inclusive_worker_seconds": sum(row["inclusive_wall_seconds"] for row in values),
                "inclusive_sum_has_nested_overlap": nested_overlap,
                "inclusive_worker_seconds_definition": "legacy field: sum of inclusive span and aggregate durations; nested intervals overlap; not total worker time or elapsed wall",
                "exclusive_worker_seconds": sum(row["exclusive_wall_seconds"] or 0 for row in values),
                "exclusive_unknown_count": sum(row["exclusive_wall_seconds"] is None for row in values),
                "observed_wall_makespan_seconds": (max(ends) - min(starts)) / 1e9, "makespan_clock": clock,
                "p50_completed_span_seconds": _percentile(spans, .5), "p95_completed_span_seconds": _percentile(spans, .95),
                "percentile_note": ("completed coarse spans of this stage only; aggregate-only distributions unavailable"
                                    if "stage" in keys else
                                    "legacy mixed-stage span quantiles, not physical-root latency; use completed_physical_root_latency fields"),
                "metric_totals": counters, "metric_unavailable_counts": dict(unavailable)})
        return sorted(result, key=lambda row: tuple(str(row.get(name, "")) for name in keys))

    phases = group_by(("stage", "category"))
    tasks = group_by(("round_id", "task_id", "agent", "robot"))
    rounds = group_by(("round_id",))
    roots = group_by(ROOT_GROUP)
    roots = [row for row in roots if row["root_id"] is not None]
    root_measurements = defaultdict(list)
    for row in measurements:
        if row.get("root_id"):
            root_measurements[tuple(row.get(key) for key in ROOT_GROUP)].append(row)
    successful, valid_completed, terminal_intervals = set(), set(), []
    for root in roots:
        entries = root_measurements[tuple(root.get(key) for key in ROOT_GROUP)]
        attempts = [row for row in entries if row["kind"] == "span" and row["stage"] == "trajectory.iteration"]
        attempt = max(attempts, key=lambda row: row["end_utc_unix_ns"]) if attempts else None
        terminals = [row for row in attempts if row["complete"]
                     and type(row["metrics"].get("task_success")) is bool]
        terminal = max(terminals, key=lambda row: row["end_utc_unix_ns"]) if terminals else None
        root["task_success"] = terminal["metrics"].get("task_success") if terminal else None
        root["valid_for_metrics"] = terminal["metrics"].get("valid_for_metrics") if terminal else None
        evaluation_completed = terminal["metrics"].get("evaluation_completed") if terminal else None
        root["evaluation_completed"] = (evaluation_completed if type(evaluation_completed) is bool
                                        else root["purpose"] == "evaluation" if terminal else None)
        root["evaluation_completed_source"] = ("terminal_metric" if type(evaluation_completed) is bool
                                                else "legacy_terminal_status_and_purpose" if terminal else None)
        root["terminal_trajectory_span_id"] = terminal["span_id"] if terminal else None
        root["completed_physical_root_latency_seconds"] = terminal["inclusive_wall_seconds"] if terminal else None
        root["physical_root_latency_definition"] = "completed terminal trajectory.iteration wall duration, including measured queue wait; one sample per physical root and purpose"
        root["trajectory_attempt_elapsed_seconds"] = attempt["inclusive_wall_seconds"] if attempt else None
        root["trajectory_attempt_duration_is_lower_bound"] = attempt["duration_is_lower_bound"] if attempt else None
        root["trajectory_attempt_status"] = attempt["status"] if attempt else None
        root["trajectory_attempt_count"] = len(attempts)
        root["attempt_cost_note"] = "latest observed trajectory.iteration includes failed/open attempts; all attempt costs remain in inclusive/exclusive sums and observed makespan, but absent terminal task status cannot enter completed-root latency or success counts"
        queue = [row for row in entries if row["kind"] == "span"
                 and (row["stage"] == "resource.native_slot_wait" or row["category"] == "queue")]
        queue_boots = {row["boot_id"] for row in queue}
        queue_clock = "monotonic" if len(queue_boots) == 1 and None not in queue_boots else "utc"
        queue_start, queue_end = (("start_monotonic_ns", "end_monotonic_ns") if queue_clock == "monotonic"
                                  else ("start_utc_unix_ns", "end_utc_unix_ns"))
        root["queue_wait_seconds"] = _union([(row[queue_start], row[queue_end]) for row in queue]) if queue else None
        root["queue_wait_clock"] = queue_clock if queue else None
        root["queue_wait_is_lower_bound"] = any(not row["complete"] for row in queue) if queue else None
        root["queue_wait_source"] = "union_of_measured_queue_spans" if queue else "unmeasured"
        if (root["purpose"] == "evaluation" and terminal and root["evaluation_completed"] is True
                and root["valid_for_metrics"] is True):
            valid_completed.add(root["root_id"])
            terminal_intervals.append(terminal)
            if root["task_success"] is True:
                successful.add(root["root_id"])
        physics = [row for row in entries if row["kind"] == "aggregate"
                   and isinstance(row["metrics"].get("actual_sim_seconds"), (int, float))]
        policy_physics = [row for row in physics if any("policy" in stage for stage in row["ancestor_stages"])]
        missing_clock = sum(row.get("metric_unavailable_counts", {}).get("actual_sim_seconds", 0)
                            for row in entries if row["kind"] == "aggregate")
        missing_policy_clock = sum(row.get("metric_unavailable_counts", {}).get("actual_sim_seconds", 0)
                                   for row in entries if row["kind"] == "aggregate"
                                   and any("policy" in stage for stage in row["ancestor_stages"]))
        sim_seconds = sum(row["metrics"]["actual_sim_seconds"] for row in physics) if physics else None
        physics_wall = sum(row["inclusive_wall_seconds"] for row in physics) if physics else None
        policy_sim = sum(row["metrics"]["actual_sim_seconds"] for row in policy_physics) if policy_physics else None
        root.update(measured_simulation_seconds=sim_seconds, physics_worker_seconds=physics_wall,
            simulation_clock_unavailable_count=missing_clock,
            physics_realtime_factor=sim_seconds / physics_wall if physics_wall and not missing_clock else None,
            measured_policy_simulation_seconds=policy_sim,
            policy_end_to_end_realtime_factor=policy_sim / terminal["inclusive_wall_seconds"]
                if policy_sim is not None and not missing_policy_clock and terminal and terminal["inclusive_wall_seconds"] > 0 else None,
            native_reported_simulation_seconds=terminal["metrics"].get("simulated_seconds") if terminal else None)

    # Task/round latency samples are completed physical roots, never arbitrary
    # nested spans. Keep evaluation roots separate from search and skill trials.
    for groups, keys in ((tasks, ("round_id", "task_id", "agent", "robot")), (rounds, ("round_id",))):
        for group in groups:
            completed = [root for root in roots
                         if all(root.get(key) == group.get(key) for key in keys)
                         and root["completed_physical_root_latency_seconds"] is not None]
            evaluations = [root for root in completed if root["purpose"] == "evaluation"
                           and root["evaluation_completed"] is True]
            for prefix, cohort in (("completed_physical_root", completed),
                                   ("completed_evaluation_physical_root", evaluations)):
                durations = [root["completed_physical_root_latency_seconds"] for root in cohort]
                group[prefix + "_latency_count"] = len(durations)
                group["p50_" + prefix + "_latency_seconds"] = _percentile(durations, .5)
                group["p95_" + prefix + "_latency_seconds"] = _percentile(durations, .95)
            group["physical_root_latency_note"] = "one terminal trajectory.iteration per root and purpose, including queue; evaluation cohort excludes search and verification, includes invalid outcomes"
    for group in rounds:
        boundaries = [row for row in measurements if row["kind"] == "span"
                      and row["stage"] == "workflow.round" and row["round_id"] == group["round_id"]]
        complete_boundaries = bool(boundaries) and all(row["complete"] for row in boundaries)
        if complete_boundaries:
            boots = {row["boot_id"] for row in boundaries}
            clock = "monotonic" if len(boots) == 1 and None not in boots else "utc"
            start, end = (("start_monotonic_ns", "end_monotonic_ns") if clock == "monotonic"
                          else ("start_utc_unix_ns", "end_utc_unix_ns"))
            group["round_wall_seconds"] = (max(row[end] for row in boundaries) - min(row[start] for row in boundaries)) / 1e9
            group["round_wall_clock"] = clock
        else:
            group["round_wall_seconds"] = group["observed_wall_makespan_seconds"]
            group["round_wall_clock"] = group["makespan_clock"]
        group["round_wall_source"] = "workflow.round" if complete_boundaries else "observed_makespan_lower_bound"
        group["round_wall_is_lower_bound"] = not complete_boundaries
        group["round_boundary_span_count"] = len(boundaries)

    if events:
        boots = {row.get("boot_id") for row in events}
        wall_clock = "monotonic" if len(boots) == 1 and None not in boots else "utc"
        clock_key = "monotonic_ns" if wall_clock == "monotonic" else "utc_unix_ns"
        wall = (max(row[clock_key] for row in events) - min(row[clock_key] for row in events)) / 1e9
    else:
        wall, wall_clock = None, None
    terminal_boots = {row["boot_id"] for row in terminal_intervals}
    active_clock = "monotonic" if len(terminal_boots) == 1 and None not in terminal_boots else "utc"
    active_start, active_end = (("start_monotonic_ns", "end_monotonic_ns") if active_clock == "monotonic"
                                else ("start_utc_unix_ns", "end_utc_unix_ns"))
    active_eval = _union([(row[active_start], row[active_end]) for row in terminal_intervals])
    started_recorders = {row["recorder_id"] for row in events if row["event_type"] == "recorder_start"}
    closed_recorders = {row["recorder_id"] for row in events if row["event_type"] == "recorder_close"}
    open_spans = sorted(set(beginnings) - set(endings))
    partial_spans = sorted(row["span_id"] for row in measurements
                           if row["kind"] == "span" and row["span_id"] in endings and not row["complete"])
    missing_beginnings = sorted(set(endings) - set(beginnings))
    incomplete = bool(warnings or open_spans or partial_spans or missing_beginnings
                      or started_recorders - closed_recorders)
    return {"schema": "fede.workflow_timing_report.v1", "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": files, "event_count": len(events), "warnings": warnings,
        "coverage": "instrumented intervals only; missing historical timing is not reconstructed",
        "coverage_status": "no_events" if not events else "incomplete" if incomplete else "complete_for_observed_recorders",
        "coverage_details": {"open_recorder_ids": sorted(started_recorders - closed_recorders),
            "open_span_ids": open_spans, "closed_partial_span_ids": partial_spans,
            "missing_begin_span_ids": missing_beginnings, "unreadable_event_count": len(warnings),
            "historical_uninstrumented_duration_seconds": None,
            "directory_exclusions": sorted(SKIP_DIRECTORIES)},
        "incomplete_span_count": sum(row["kind"] == "span" and not row["complete"] for row in measurements),
        "accounting": {"wall_makespan_seconds": wall, "wall_clock": wall_clock,
            **cpu_summary(),
            "exclusive_worker_seconds": sum(row["exclusive_wall_seconds"] or 0 for row in measurements),
            "exclusive_unknown_interval_count": sum(row["exclusive_wall_seconds"] is None for row in measurements),
            "instrumentation_write_worker_seconds": sum(row.get("serialization_write_wall_seconds", 0)
                for row in events if row["event_type"] == "recorder_close"),
            "instrumentation_write_measurement_coverage": {"closed_recorders": len(closed_recorders),
                "started_recorders": len(started_recorders),
                "scope": "recorded serialization/write time at close only; timer bookkeeping and unclosed recorders excluded",
                "full_instrumentation_overhead_measured": False},
            "worker_seconds_definition": "sum of observed exclusive instrumented intervals across concurrent workers; not CPU time or elapsed wall",
            "network_seconds": None, "model_service_seconds": None,
            "unobservable_latency_note": "no network/model decomposition inferred; observable subphases remain in phase rows"},
        "throughput": {"evaluation_roots_seen": len({row["root_id"] for row in roots if row["purpose"] == "evaluation"}),
            "completed_valid_evaluation_trajectories": len(valid_completed), "successful_evaluation_trajectories": len(successful),
            "completed_valid_evaluation_trajectories_per_hour": len(valid_completed) * 3600 / wall if wall and wall > 0 else None,
            "successful_evaluation_trajectories_per_hour": len(successful) * 3600 / wall if wall and wall > 0 else None,
            "observed_evaluation_active_wall_seconds": active_eval,
            "evaluation_active_wall_clock": active_clock if terminal_intervals else None,
            "successful_per_evaluation_active_hour": len(successful) * 3600 / active_eval if active_eval > 0 else None,
            "search_roots_seen": len({row["root_id"] for row in roots if row["purpose"] == "search"}),
            "verification_roots_seen": len({row["root_id"] for row in roots if row["purpose"] == "skill_verification"}),
            "denominator": "observed campaign wall makespan; search and verifier successes excluded",
            "window_end_utc_unix_ns": max((row["utc_unix_ns"] for row in events), default=None),
            "rate_scope": "retrospective observed window; unfinished intervals after the last event are not extrapolated"},
        "phases": phases, "tasks": tasks, "roots": roots, "rounds": rounds, "spans": measurements}


def write_report(inputs, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    report = summarize_timing(inputs)
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    for name in ("phases", "tasks", "roots", "rounds", "spans"):
        entries = report[name]
        columns = list(dict.fromkeys(key for row in entries for key in row))
        with (output / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in entries:
                writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                                 for key, value in row.items()})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, action="append", type=Path, help="campaign directory or timing JSONL; repeatable")
    parser.add_argument("--output", required=True, type=Path, help="new report directory; existing results are never overwritten")
    args = parser.parse_args(argv)
    report = write_report(args.input, args.output)
    print(json.dumps({"output": str(args.output.resolve()), "throughput": report["throughput"],
                      "incomplete_span_count": report["incomplete_span_count"], "warnings": len(report["warnings"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
