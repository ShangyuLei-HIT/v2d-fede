#!/usr/bin/env python3
"""Read-only timing collector for already running, frozen workflow versions.

Exact existing clocks and provider latency receipts are reused. Missing fine
timers stay null. Artifact timestamps are explicitly estimates. The collector
does not edit executable snapshots, native results, budgets or task predicates.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from fede.eal.provider_wait_clock import process_identity, read_provider_wait_clock
from tools.fede.run_eal_two_model_campaign import _atomic_json


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def mtime(path):
    try:
        return Path(path).stat().st_mtime
    except FileNotFoundError:
        return None


def live(identity):
    try:
        state = Path(f"/proc/{identity['pid']}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state not in {"Z", "X"} and process_identity(identity["pid"]) == identity
    except (FileNotFoundError, KeyError, ProcessLookupError):
        return False


def atomic_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=keys)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    temp = Path(path).with_suffix(".tmp")
    temp.write_text(buffer.getvalue())
    temp.replace(path)


def hardware_sample():
    """Shared host load is context, never attributed to an individual root."""
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemTotal", "MemAvailable"}:
            memory[key + "_bytes"] = int(value.split()[0]) * 1024
    gpu = None
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.draw",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4)
        if result.returncode == 0:
            gpu = [{"index": row[0].strip(), "name": row[1].strip(), "memory_used_mib": row[2].strip(),
                    "memory_total_mib": row[3].strip(), "utilization_percent": row[4].strip(), "power_watts": row[5].strip()}
                   for row in csv.reader(result.stdout.splitlines()) if len(row) == 6]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return {"sample_unix": time.time(), "scope": "shared host/device snapshot; includes other jobs",
            "logical_cpus": os.cpu_count(), "platform": platform.platform(), "python": platform.python_version(),
            "load_average": os.getloadavg(), "memory": memory, "gpus": gpu}


def intents(campaign):
    root = Path(campaign) / "full_workflow"
    patterns = ("*/*/actors/*/search_native/*/*/intent.json",
                "*/*/actors/*/evaluation/intent.json",
                "*/*/verification/*/*/*/*/intent.json")
    return sorted({p for pattern in patterns for p in root.glob(pattern)})


def _proc_sample(identity):
    if not live(identity):
        return None
    root = Path("/proc") / str(identity["pid"])
    fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
    status = dict(line.split(":", 1) for line in (root / "status").read_text().splitlines() if ":" in line)
    counters = dict(line.split(":", 1) for line in (root / "io").read_text().splitlines())
    ticks = os.sysconf("SC_CLK_TCK")
    return {"identity": identity, "cpu_seconds_since_process_start": (int(fields[11]) + int(fields[12])) / ticks,
            "rss_bytes": int(status.get("VmRSS", "0 kB").split()[0]) * 1024,
            "peak_rss_bytes": int(status.get("VmHWM", "0 kB").split()[0]) * 1024,
            "read_bytes": int(counters.get("read_bytes", 0)), "write_bytes": int(counters.get("write_bytes", 0)),
            "io_scope": "kernel process counters; shared caches and child processes are not attributed"}


def proc_sample(identity):
    try:
        return _proc_sample(identity)
    except (FileNotFoundError, ProcessLookupError):
        return None  # worker exited between the identity check and sample


def progress_tail(native):
    """Bounded observed prefix; never used as terminal or training evidence."""
    path = Path(native) / "native_edges.jsonl"
    if not path.exists():
        return {}
    from fede.eal.native_edge_progress import is_compressed, progress
    if is_compressed(path):
        try:
            return progress(path)
        except (ValueError, OSError, KeyError):
            return {"raw_journal_bytes": path.stat().st_size, "progress_source": "compressed watermark unavailable"}
    with path.open("rb") as stream:
        first = stream.readline(2 * 1024 * 1024)
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size - 2 * 1024 * 1024))
        tail = stream.read().splitlines()
    try:
        start = json.loads(first).get("physics_tick")
    except (ValueError, UnicodeError):
        start = None
    for line in reversed(tail):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if row.get("phase") == "commit":
            end = row.get("physics_tick_end")
            return {"observed_initial_tick": start, "observed_last_tick": end,
                    "observed_ticks": end - start if type(start) is int and type(end) is int else None,
                    "raw_journal_bytes": size, "progress_source": "visible journal prefix, not independently certified"}
    return {"raw_journal_bytes": size}


def root_row(path, now):
    root, intent = path.parent, read_json(path)
    native = root / "native"
    episode = intent.get("episode", {})
    binding = intent.get("execution_binding", {})
    request = read_json(native / "native_request.json")
    result = read_json(native / "result.json")
    comparison = read_json(root / "comparison_result.json")
    begin, end = read_json(native / "budget_policy_start.json"), read_json(native / "budget_policy_end.json")
    phases = read_json(native / "budget_phase_timings.json")
    if isinstance(phases.get("phases"), dict):
        phases = phases["phases"]
    wait = read_provider_wait_clock(native, binding.get("budget_hash")) if request else {}
    wait_seconds = wait.get("provider_wait_seconds") if wait.get("valid") else None
    policy_start = begin.get("policy_started_monotonic")
    policy_end = end.get("finalize_started_monotonic", end.get("policy_ended_monotonic"))
    owner = read_json(native / "worker_identity.json")
    identity = owner.get("process", owner.get("identity", owner))
    is_live = live(identity) if identity else False
    if isinstance(policy_start, (int, float)):
        policy_raw = max(0., (policy_end if isinstance(policy_end, (int, float)) else time.monotonic()) - policy_start) if policy_end is not None or is_live else None
    else:
        policy_raw = None
    policy_raw = phases.get("raw_policy_wall_seconds", policy_raw)
    policy_active = phases.get("policy_wall_seconds")
    if policy_active is None and policy_raw is not None and wait_seconds is not None:
        policy_active = max(0., policy_raw - wait_seconds)
    parts = path.parts
    round_id = parts[parts.index("full_workflow") + 1]
    logical_task = "{}__{}__r{}__{}".format(episode.get("scene_id"), episode.get("robot"), episode.get("repetition"), episode.get("agent"))
    row = {"round_id": round_id, "task_id": logical_task,
           "physical_episode_id": binding.get("physical_episode_id"), "agent": episode.get("agent"),
           "robot": episode.get("robot"), "task": episode.get("task"), "candidate_id": intent.get("candidate_id"),
           "purpose": intent.get("purpose"), "root_path": str(root.resolve()),
           "state": "completed" if result else ("running" if is_live else "queued_or_unresolved"),
           "strict_success": comparison.get("valid_for_metrics") is True and comparison.get("task_success") is True if comparison else None,
           "native_status": result.get("status"), "intent_unix_estimate": mtime(path),
           "dispatch_wait_and_preparation_seconds_estimate": max(0., (mtime(native / "native_request.json") or now) - mtime(path)),
           "dispatch_wait_scope": "slot queue plus native request construction; exact historical split unavailable",
           "result_unix_estimate": mtime(native / "result.json"),
           "native_wall_seconds": result.get("lifecycle", {}).get("wall_seconds"),
           "setup_wall_seconds": begin.get("setup_wall_seconds", phases.get("setup_wall_seconds")),
           "policy_raw_wall_seconds": policy_raw, "policy_non_provider_wall_seconds": policy_active,
           "finalize_wall_seconds": phases.get("raw_finalize_wall_seconds", phases.get("finalize_wall_seconds")),
           "provider_wait_seconds": wait_seconds, "network_only_seconds": None,
           "model_server_queue_seconds": None, "model_inference_seconds": None,
           "physics_step_wall_seconds": None, "state_readback_wall_seconds": None,
           "recording_wall_seconds": None, "program_compile_wall_seconds": None,
           "simulated_seconds": comparison.get("physics_seconds"),
           "native_action_count": comparison.get("native_action_count"),
           "missing_fine_timers": "frozen pre-instrumentation version; non-provider wall is NOT pure simulation time",
           "timestamp_estimate_source": "artifact mtime, not an instrumented phase boundary"}
    if not result:
        row.update(progress_tail(native))
        hz = request.get("effective_budget", {}).get("physics_hz")
        if row.get("observed_ticks") is not None and hz:
            row["observed_simulated_seconds"] = row["observed_ticks"] / hz
    row["worker_sample"] = proc_sample(identity) if is_live else None
    return row


def provider_rows(campaign, roots):
    paths = []
    root_mapping = {}
    for root in roots:
        base = Path(root["root_path"])
        for path in (base / "native/agent_trial/generation").glob("*/request.json"):
            paths.append((path, "program_generation_or_repair", root))
        root_mapping[str(base)] = root
    for directory, stage in (("proposal_requests", "candidate_generation"), ("verifier_requests", "verifier_program_generation")):
        paths.extend((p, stage, {"round_id": p.relative_to(Path(campaign) / "full_workflow").parts[0]})
                     for p in (Path(campaign) / "full_workflow").glob(f"*/{directory}/*/*/request.json"))
    paths.extend((p, "outer_agent_strategy_generation", {"round_id": p.relative_to(Path(campaign) / "full_workflow").parts[0]})
                 for p in (Path(campaign) / "full_workflow").glob("*/outer_update/*/request.json"))
    rows = []
    for request_path, stage, root in paths:
        path = request_path.with_name("response.json")
        response = read_json(path)
        request = read_json(request_path)
        meta = request.get("metadata", {})
        rows.append({"response_path": str(path.resolve()), "round_id": root.get("round_id"),
            "physical_episode_id": root.get("physical_episode_id"), "agent": root.get("agent"),
            "robot": root.get("robot"), "candidate_id": root.get("candidate_id"), "stage": stage,
            "program_parent_revision": meta.get("program_parent_revision"),
            "requested_model": request.get("model"), "returned_model": response.get("model_id"),
            "request_id": meta.get("request_id", response.get("request_id")),
            "provider_latency_seconds": response.get("latency_s"),
            "state": "completed" if response else ("failed" if path.with_name("failure.json").exists() else "awaiting_or_unknown"),
            "network_only_seconds": None, "server_queue_seconds": None, "model_inference_seconds": None,
            "latency_scope": "client-observed complete provider request, includes unseparated network/queue/inference",
            "input_tokens": response.get("usage", {}).get("input_tokens"),
            "output_tokens": response.get("usage", {}).get("output_tokens"),
            "request_unix_estimate": mtime(path.with_name("request.json")), "response_unix_estimate": mtime(path)})
    return rows


def collect_fine_timings(campaign, output, now):
    """Refresh measured phases at most once per two minutes, outside physics.

    Restrict inputs to execution events: preserved qualification evidence is a
    separate cohort. Raw span events remain authoritative on disk.
    """
    target = output / "fine_timings.json"
    if mtime(target) is not None and now - mtime(target) < 120:
        return read_json(target)
    inputs = [campaign / name for name in ("timing", "full_workflow") if (campaign / name).is_dir()]
    if not inputs:
        return {}
    from tools.fede.report_workflow_timing import summarize_timing
    started = time.monotonic()
    report = summarize_timing(inputs)
    if not report["event_count"]:
        return {}
    report.pop("spans", None)
    report["updated_unix"] = now
    report["collector_wall_seconds"] = time.monotonic() - started
    report["raw_spans_retained_in_input_files"] = True
    _atomic_json(target, report)
    for name in ("phases", "tasks", "roots", "rounds"):
        atomic_csv(output / ("fine_" + name + ".csv"), report[name])
    return report


def collect(campaign, output):
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    now = time.time()
    fine = collect_fine_timings(campaign, output, now)
    rows = [root_row(path, now) for path in intents(campaign)]
    measured_roots = {row["root_id"] for row in fine.get("roots", [])}
    for row in rows:
        if row["physical_episode_id"] in measured_roots:
            row["missing_fine_timers"] = None
            row["fine_timings_ref"] = "fine_roots.csv and fine_phases.csv; raw timing events retained"
    providers = provider_rows(campaign, rows)
    registration = read_json(campaign / "workflow_supervisor.json")
    start = registration.get("registered_unix")
    seconds = now - start if isinstance(start, (int, float)) else None
    evaluations = [r for r in rows if r["purpose"] == "evaluation" and r["state"] == "completed"]
    successes = sum(r["strict_success"] is True for r in evaluations)
    summary = {"schema": "fede.eal.legacy_live_timing.v1", "campaign": str(campaign),
        "updated_unix": now, "supervisor_alive": live(registration.get("identity", {})),
        "elapsed_campaign_wall_seconds": seconds, "physical_roots_by_purpose": dict(Counter(r["purpose"] for r in rows)),
        "completed_evaluations": len(evaluations), "successful_evaluations": successes,
        "successful_evaluation_trajectories_per_hour_so_far": successes * 3600 / seconds if seconds and seconds > 0 else None,
        "provider_requests": len(providers), "provider_responses": sum(r["state"] == "completed" for r in providers),
        "provider_request_worker_seconds": sum(r["provider_latency_seconds"] for r in providers if isinstance(r["provider_latency_seconds"], (int, float))),
        "network_only_seconds": None,
        "fine_timing_ref": "fine_timings.json" if fine else None,
        "fine_timing_updated_unix": fine.get("updated_unix"),
        "measurement_limits": ["No edits or restarts of frozen running code", "Artifact timestamps are estimates",
            "Provider latency cannot separate network, server queue and inference",
            "Measured fine phases are in fine_timings.json; absent measurements remain unavailable" if fine else "Fine timers unavailable",
            "Parallel worker seconds are not campaign wall time", "Incomplete roots remain incomplete; success only from comparison receipts"],
        "roots": rows}
    _atomic_json(output / "summary.json", summary)
    atomic_csv(output / "trajectories.csv", [{k: v for k, v in r.items() if k != "worker_sample"} for r in rows])
    atomic_csv(output / "provider_requests.csv", providers)
    round_rows = []
    for round_id in sorted({r["round_id"] for r in rows}):
        own = [r for r in rows if r["round_id"] == round_id]
        begin = mtime(campaign / "full_workflow" / round_id / "round_manifest.json")
        end = mtime(campaign / "full_workflow" / round_id / "summary.json")
        primary_end = end
        manifest = read_json(campaign / "full_workflow" / round_id / "round_manifest.json")
        sealed = read_json(campaign / "full_workflow" / round_id / "summary.json")
        update_end = mtime(campaign / "full_workflow" / round_id / "agent_update.json")
        if "agent_strategy_hash" in manifest and end is not None and sealed.get("score", {}).get("target_met") is False:
            end = update_end
        round_rows.append({"round_id": round_id, "start_unix_estimate": begin, "end_unix_estimate": end,
            "primary_end_unix_estimate": primary_end, "outer_agent_update_end_unix_estimate": update_end,
            "wall_seconds_estimate": (end or now) - begin if begin is not None else None,
            "complete": end is not None, "physical_roots": len(own),
            "successful_evaluations": sum(r["purpose"] == "evaluation" and r["strict_success"] is True for r in own),
            "timestamp_source": "artifact mtimes; estimates"})
    atomic_csv(output / "rounds.csv", round_rows)
    hardware = None
    hardware_path = output / "hardware_latest.json"
    if mtime(hardware_path) is None or now - mtime(hardware_path) >= 60:
        hardware = hardware_sample()
        _atomic_json(hardware_path, hardware)
    with (output / "samples.jsonl").open("a") as stream:
        stream.write(json.dumps({"sample_unix": now, "load_average": os.getloadavg(), "logical_cpus": os.cpu_count(),
            "hardware": hardware,
            "roots": [{k: r.get(k) for k in ("physical_episode_id", "state", "worker_sample", "observed_ticks", "raw_journal_bytes")}
                      for r in rows if r["state"] != "completed"]}, ensure_ascii=False) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=20.)
    args = parser.parse_args(argv)
    if args.interval < 5:
        parser.error("sampling interval must be at least 5 seconds")
    if not args.output.resolve().is_relative_to(Path("/workspace")):
        parser.error("timing output must be in Public storage")
    args.output.mkdir(parents=True, exist_ok=True)
    _atomic_json(args.output / "collector_process.json", {"identity": process_identity(), "command": sys.argv,
        "started_unix": time.time(), "read_only_campaign": str(args.campaign.resolve()), "interval_seconds": args.interval})
    while True:
        report = collect(args.campaign, args.output)
        if not args.watch or not report["supervisor_alive"]:
            break
        time.sleep(args.interval)
    print(json.dumps({k: v for k, v in report.items() if k != "roots"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
