#!/usr/bin/env python3
"""Read-only completion gate for one review of the frozen 75 + 4 campaign.

Evaluation evidence is never modified. A durable one-shot claim starts a detached
worker which resumes an explicitly named existing Codex session. Raw model events
are discarded; only safe state transitions and exit codes are retained.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
import uuid
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from fede.evaluation.campaign import fingerprint, read_receipt

PROJECT = Path(__file__).resolve().parents[2]
NATIVE_CLASSIFICATIONS = {"native_success", "native_failure", "infrastructure_incomplete"}
TERMINAL_REVIEW_STATES = {"complete", "failed", "review_incomplete", "halted"}
RUNNERS = ("run_quality_campaign.py", "subset_quality_campaign.py", "run_logistics_long_horizon.py")
REVIEW_ARTIFACTS = {"baseline": "01_experiment_findings.md", "ASPIRE": "02_ASPIRE_comparison.md",
                    "RSI-Anything": "03_RSI_Anything_comparison.md", "roadmap": "04_prioritized_roadmap.md"}


class EvidenceError(ValueError):
    """A fixed public reason code; never embed evidence/model text in errors."""


def read_object(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise EvidenceError("missing_evidence") from None
    except (OSError, ValueError, UnicodeError):
        raise EvidenceError("unreadable_evidence") from None
    if not isinstance(value, dict):
        raise EvidenceError("malformed_evidence")
    return value


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def append_event(root, event):
    with (root / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"timestamp_unix": time.time(), **event}, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def publish_state(root, state):
    """Unchanged polling results produce neither writes nor repeated events."""
    try:
        previous = read_object(root / "status.json")
    except EvidenceError:
        previous = {}
    if previous.get("snapshot") == state:
        return False
    atomic_json(root / "status.json", {"updated_at_unix": time.time(), "snapshot": state})
    append_event(root, {"event": "state_changed", "snapshot": state})
    return True


def read_lock(stack, path):
    """An existing reader lock cannot create or alter evaluation outputs."""
    try:
        handle = stack.enter_context(Path(path).open("rb"))  # noqa: SIM115 - ExitStack owns this lock.
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return "missing_lock"
    except BlockingIOError:
        return "active_lock"
    except OSError:
        return "unreadable_lock"
    return None


def process_table():
    table = []
    for directory in Path("/proc").iterdir():
        if not directory.name.isdecimal():
            continue
        try:
            if (directory / "stat").read_text().split(") ", 1)[1].startswith("Z"):
                continue
            args = [part.decode(errors="replace") for part in
                    (directory / "cmdline").read_bytes().split(b"\0") if part]
            if args:
                table.append((int(directory.name), args, (directory / "cwd").resolve()))
        except (OSError, IndexError):
            continue
    return table


def path_argument_belongs(args, cwd, root):
    for argument in args:
        if not argument or argument.startswith("-"):
            continue
        try:
            candidate = (cwd / argument).resolve()
            if candidate == root or candidate.is_relative_to(root):
                return True
        except (OSError, ValueError):
            pass
    return False


def python_entry_script(args):
    """Identify the executed script, excluding later flags which reference tools."""
    if not args:
        return None
    executable = Path(args[0]).name
    if executable in RUNNERS:  # Direct executable/shebang invocation.
        return executable
    if not re.fullmatch(r"(?:python|pypy)(?:\d+(?:\.\d+)*)?", executable):
        return None
    index = 1
    while index < len(args):
        argument = args[index]
        if argument == "--":
            return Path(args[index + 1]).name if index + 1 < len(args) else None
        if argument in {"-c", "-m"} or argument.startswith(("-c", "-m")):
            return None
        if argument in {"-W", "-X", "--check-hash-based-pycs"}:
            index += 2
        elif argument.startswith("-"):
            index += 1
        else:
            return Path(argument).name
    return None


def evaluation_processes(root, processes):
    return [pid for pid, args, cwd in processes
            if python_entry_script(args) in RUNNERS
            and path_argument_belongs(args, cwd, root)]


def reviewer_process_alive(pid, root, processes=None):
    if type(pid) is not int or pid <= 1:
        return False
    for found, args, cwd in process_table() if processes is None else processes:
        if found == pid and path_argument_belongs(args, cwd, root):
            return any("codex" in Path(argument).name or Path(argument).name == Path(__file__).name
                       for argument in args)
    return False


def frozen_robotwin_plan(root):
    plan = read_object(root / "quality-plan.json")
    if fingerprint({key: value for key, value in plan.items() if key != "sha256"}) != plan.get("sha256"):
        raise EvidenceError("robotwin_plan_hash_mismatch")
    cells = plan.get("cells", [])
    if (plan.get("expected_generated_episodes") != 75 or plan.get("paired_expert_controls") != 75
            or plan.get("episodes_per_task") != 5 or len(plan.get("tasks", [])) != 15
            or len(cells) != 150 or len({cell["cell_id"] for cell in cells}) != 150
            or Counter(cell["group"] for cell in cells) != {"E0": 75, "B_prime": 75}
            or any(sum(cell["task"] == task and cell["group"] == group for cell in cells) != 5
                   for task in plan["tasks"] for group in ("E0", "B_prime"))):
        raise EvidenceError("robotwin_scope_is_not_75_plus_75")
    return plan


def inspect_robotwin(root, stack, processes):
    result = {"ready": False, "active_pids": evaluation_processes(root, processes),
              "expected_cells": 150, "terminal_cells": 0, "expected_generated": 75}
    reasons = []
    lock_reason = read_lock(stack, root / "quality.lock")
    if lock_reason:
        reasons.append(lock_reason)
    try:
        plan = frozen_robotwin_plan(root)
        result["plan_sha256"] = plan["sha256"]
        expected = {cell["cell_id"]: cell for cell in plan["cells"]}
        pointers = []
        for task in plan["tasks"]:
            shard = root / "tasks" / task
            if not (shard / "campaign.sqlite").is_file():
                reasons.append("missing_task_shard")
                continue
            task_lock = read_lock(stack, shard / "campaign.lock")
            if task_lock:
                reasons.append(task_lock)
            shard_plan = read_object(shard / "plan.json")
            cells = [cell for cell in plan["cells"] if cell["task"] == task]
            if (shard_plan.get("frozen", {}).get("quality_plan_sha256") != plan["sha256"]
                    or shard_plan.get("cells") != cells):
                raise EvidenceError("robotwin_shard_plan_mismatch")
            wal = shard / "campaign.sqlite-wal"
            if wal.is_file() and wal.stat().st_size:
                reasons.append("robotwin_uncheckpointed_sqlite_wal")
            # immutable avoids SQLite creating WAL/SHM sidecars in the source run.
            # A surviving WAL blocks readiness until its owning coordinator closes.
            with sqlite3.connect((shard / "campaign.sqlite").as_uri() + "?mode=ro&immutable=1", uri=True) as db:
                rows = db.execute("SELECT cell_id, state, receipt FROM cells").fetchall()
            if {row[0] for row in rows} != {cell["cell_id"] for cell in cells}:
                raise EvidenceError("robotwin_sqlite_scope_mismatch")
            for cid, state, relative in rows:
                if state == "done" and isinstance(relative, str) and relative:
                    path = (shard / relative).resolve()
                    if not path.is_relative_to(shard) or not path.is_file():
                        raise EvidenceError("robotwin_missing_or_unsafe_receipt")
                    pointers.append((cid, shard, relative, path))
        result["terminal_cells"] = len(pointers)
        report = read_object(root / "quality.json")
        counts = report.get("counts", {})
        result["reported_generated"] = counts.get("observed")
        result["infrastructure_roots"] = counts.get("infra_affected_roots", 0)
        result["incomplete_roots"] = counts.get("execution_incomplete", 0)
        if len(pointers) != 150:
            reasons.append("robotwin_cells_not_all_terminal")
        full_counts = {"planned": 75, "observed": 75, "expert_observed": 75,
                       "expected_cells": 150, "observed_cells": 150, "pending_cells": 0,
                       "pending_roots": 0}
        if (any(counts.get(key) != value for key, value in full_counts.items())
                or report.get("collection_done") is not True):
            reasons.append("robotwin_report_incomplete")
        if report.get("metadata", {}).get("quality_plan_sha256") != plan["sha256"]:
            raise EvidenceError("robotwin_report_plan_mismatch")
        generated = {cid for cid, cell in expected.items() if cell["group"] == "B_prime"}
        records = report.get("records", [])
        if len(records) != 75 or {row.get("cell_id") for row in records} != generated:
            raise EvidenceError("robotwin_report_scope_mismatch")
        if pointers and (root / "quality.json").stat().st_mtime_ns < max(
                path.stat().st_mtime_ns for _, _, _, path in pointers):
            reasons.append("robotwin_report_stale")
        # Full media/CAS hashing happens only after all cheap checks pass.
        if not reasons and not result["active_pids"]:
            report_rows = {row["cell_id"]: row for row in records}
            statuses = Counter()
            for cid, shard, relative, _ in pointers:
                row = read_receipt(shard, relative)
                cell = expected[cid]
                if (any(row.get(key) != value for key, value in cell.items() if key != "options")
                        or not isinstance(row.get("status"), str)
                        or row["status"] in {"pending", "running", "queued"}):
                    raise EvidenceError("robotwin_receipt_identity_or_state_mismatch")
                if cell["group"] == "B_prime":
                    saved = report_rows[cid]
                    if (saved.get("observed") is not True or saved.get("expert_observed") is not True
                            or any(saved.get(key) != row.get(key) for key in
                                   ("task", "seed", "group", "item_id", "sample_idx", "status")
                                   if key != "sample_idx" or key in saved)):
                        raise EvidenceError("robotwin_report_receipt_mismatch")
                statuses[row["status"]] += 1
            result["receipt_statuses"] = dict(sorted(statuses.items()))
            result["ready"] = True
    except EvidenceError as error:
        reasons.append(str(error))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        reasons.append("robotwin_invalid_evidence")
    result["reasons"] = sorted(set(reasons))
    return result


def frozen_logistics_plan(root):
    plan = read_object(root / "campaign.json")
    episodes = plan.get("episodes", [])
    if (plan.get("expected_episodes") != 4 or len(episodes) != 4
            or len({episode["id"] for episode in episodes}) != 4
            or plan.get("protocol") != "continuous" or plan.get("no_reset_between_parcels") is not True
            or plan.get("run_task_calls_per_episode") != 1 or plan.get("jobs") != 1):
        raise EvidenceError("logistics_scope_is_not_four_continuous_episodes")
    for episode in episodes:
        scope = episode.get("scope", {})
        ids = scope.get("parcel_ids", [])
        if (not isinstance(episode["id"], str) or not episode["id"].isidentifier()
                or episode.get("repeat") != 1 or scope.get("complete") is not True
                or not ids or len(set(ids)) != len(ids) or scope.get("parcel_count") != len(ids)
                or not scope.get("supply_fixtures") or not scope.get("sources")
                or any(set(values) != set(ids) for values in scope["sources"].values())):
            raise EvidenceError("logistics_incomplete_parcel_scope")
    return plan


def inspect_logistics(root, stack, processes):
    result = {"ready": False, "active_pids": evaluation_processes(root, processes),
              "expected_episodes": 4, "terminal_episodes": 0}
    reasons, classifications, limitations = [], {}, []
    lock_reason = read_lock(stack, root / ".campaign.lock")
    if lock_reason:
        reasons.append(lock_reason)
    try:
        plan = frozen_logistics_plan(root)
        result["plan_sha256"] = fingerprint(plan)
        for spec in plan["episodes"]:
            episode = root / spec["id"]
            if not (episode / "result.json").is_file():
                reasons.append("logistics_results_missing")
                continue
            row = read_object(episode / "result.json")
            classification = row.get("classification")
            if (classification not in NATIVE_CLASSIFICATIONS or not isinstance(row.get("spec"), dict)
                    or any(row["spec"].get(key) != value for key, value in spec.items())):
                raise EvidenceError("logistics_result_scope_mismatch")
            process = read_object(episode / "process.json")
            if type(process.get("returncode")) is not int:
                reasons.append("logistics_worker_not_reaped")
                continue
            if classification != "infrastructure_incomplete":
                finalization = read_object(episode / "finalization.json")
                status = read_object(episode / "status.json")
                if (status.get("status") != "finished" or status.get("classification") != classification
                        or row.get("scope_complete") is not True
                        or set(row.get("per_parcel", {})) != set(spec["scope"]["parcel_ids"])
                        or not isinstance(finalization.get("errors"), dict)):
                    raise EvidenceError("logistics_invalid_native_finalization")
            elif not (episode / "finalization.json").is_file():
                limitations.append({"id": spec["id"], "reason": "terminal_infrastructure_stub_without_native_finalization"})
            classifications[spec["id"]] = classification
        result["terminal_episodes"] = len(classifications)
        result["classifications"] = classifications
        result["limitations"] = limitations
        if len(classifications) != 4:
            reasons.append("logistics_episodes_not_all_terminal")
        summary = read_object(root / "summary.json")
        summary_rows = summary.get("episodes", [])
        if (summary.get("expected_episodes") != 4 or summary.get("finished_episodes") != 4
                or len(summary_rows) != 4
                or {row.get("id"): row.get("classification") for row in summary_rows} != classifications):
            reasons.append("logistics_summary_incomplete")
        if not reasons and not result["active_pids"]:
            result["ready"] = True
    except EvidenceError as error:
        reasons.append(str(error))
    except (OSError, ValueError, KeyError, TypeError):
        reasons.append("logistics_invalid_evidence")
    result["reasons"] = sorted(set(reasons))
    return result


def inspect_inputs(robotwin, logistics, stack):
    processes = process_table()
    scopes = {"robotwin": inspect_robotwin(robotwin, stack, processes),
              "logistics": inspect_logistics(logistics, stack, processes)}
    ready = all(scope["ready"] for scope in scopes.values())
    active = any(scope["active_pids"] or "active_lock" in scope["reasons"] for scope in scopes.values())
    return {"state": "ready" if ready else "waiting" if active else "halted", **scopes}


def required_paths(root, values):
    paths = []
    for value in values:
        path = (root / value).resolve()
        if path == root or not path.is_relative_to(root):
            raise ValueError("required outputs must be inside the review output directory")
        paths.append(str(path))
    return sorted(set(paths))


def missing_outputs(paths, *, since=None):
    missing = []
    for name in paths:
        path = Path(name)
        try:
            valid = path.is_file() and path.stat().st_size > 0
            if valid and since is not None:
                valid = path.stat().st_mtime_ns >= int(since * 1_000_000_000)
            if valid and path.suffix == ".json":
                valid = isinstance(json.loads(path.read_text()), dict)
        except (OSError, ValueError, UnicodeError):
            valid = False
        if not valid:
            missing.append(str(path))
    return missing


def completion_manifest_valid(root, marker):
    if not any(Path(name).name == "phase_state.json" for name in marker.get("required_outputs", [])):
        return True
    try:
        value = read_object(root / "phase_state.json")
        sequence = list(REVIEW_ARTIFACTS)
        if (value.get("schema") != "fede.quality.postrun_review.v1"
                or value.get("input_scope") != {"robotwin_generated": 75, "expert_controls": 75,
                                                "logistics_episodes": 4, "total_generated": 79}
                or value.get("input_plan_hashes") != marker["input_plan_hashes"]
                or value.get("sequence") != sequence or set(value.get("stages", {})) != set(sequence)):
            return False
        previous = marker["created_at_unix"]
        for stage, artifact in REVIEW_ARTIFACTS.items():
            item = value["stages"][stage]
            completed = item.get("completed_at_unix")
            if (item.get("status") != "complete" or item.get("artifact") != artifact
                    or type(completed) not in (int, float) or not math.isfinite(completed)
                    or completed < previous):
                return False
            previous = completed
        return not missing_outputs([str(root / name) for name in REVIEW_ARTIFACTS.values()],
                                   since=marker["created_at_unix"])
    except (EvidenceError, OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def claim_dispatch(root, configuration, snapshot):
    prompt = Path(configuration["prompt_file"]).read_bytes()
    if not prompt.strip() or len(prompt) > 2 * 1024 * 1024:
        raise ValueError("review prompt must be nonempty and at most 2 MiB")
    prompt.decode("utf-8")
    marker = {"schema": "fede.quality.review_dispatch.v1", "state": "claimed",
              "dispatch_id": uuid.uuid4().hex, "created_at_unix": time.time(),
              "prompt_sha256": hashlib.sha256(prompt).hexdigest(), **configuration,
              "input_plan_hashes": {key: snapshot[key]["plan_sha256"] for key in ("robotwin", "logistics")}}
    with (root / "dispatched.json").open("x", encoding="utf-8") as stream:
        json.dump(marker, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    sync_directory(root)
    return marker


def spawn_dispatch_worker(root):
    return subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                             "--dispatch-worker", str(root)], cwd=PROJECT,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)


def finish_dispatch(root, marker, state, **details):
    marker = {**marker, "state": state, "finished_at_unix": time.time(), **details}
    atomic_json(root / "dispatched.json", marker)
    publish_state(root, {"state": state, "dispatch_id": marker["dispatch_id"], **details})
    return marker


def dispatch_worker(root):
    """The independent wrapper survives the polling supervisor's restart."""
    root = Path(root).resolve()
    with (root / "dispatch-worker.lock").open("a") as singleton:
        try:
            fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        marker = read_object(root / "dispatched.json")
        if marker.get("state") not in {"claimed", "dispatched"}:
            return 0
        try:
            prompt = Path(marker["prompt_file"]).read_bytes()
            if hashlib.sha256(prompt).hexdigest() != marker["prompt_sha256"]:
                raise EvidenceError("prompt_changed_after_dispatch_claim")
            command = ["codex", "exec", "--sandbox", "danger-full-access", "-c", 'approval_policy="never"',
                       "resume", marker["thread_id"], "--json", "-o", str(root / "final_response.md"), "-"]
            child = subprocess.Popen(command, cwd=PROJECT, stdin=subprocess.PIPE,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            marker = {**marker, "state": "running", "worker_pid": os.getpid(), "codex_pid": child.pid}
            atomic_json(root / "dispatched.json", marker)
            publish_state(root, {"state": "running", "dispatch_id": marker["dispatch_id"],
                                 "worker_pid": os.getpid(), "codex_pid": child.pid})
            child.communicate(input=prompt)
            code = child.returncode
            if code != 0:
                finish_dispatch(root, marker, "failed", reason="codex_cli_failed", returncode=code)
                return 3
            missing = missing_outputs([str(root / "final_response.md"), *marker.get("required_outputs", [])],
                                      since=marker["created_at_unix"])
            if missing:
                finish_dispatch(root, marker, "review_incomplete", reason="required_outputs_missing_or_invalid",
                                returncode=code, missing_outputs=missing)
                return 3
            if not completion_manifest_valid(root, marker):
                finish_dispatch(root, marker, "review_incomplete", reason="review_completion_manifest_invalid",
                                returncode=code)
                return 3
            finish_dispatch(root, marker, "complete", returncode=code)
            return 0
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            reason = str(error) if isinstance(error, EvidenceError) else "codex_dispatch_exception"
            finish_dispatch(root, marker, "failed", reason=reason, error_type=type(error).__name__)
            return 3


def saved_snapshot(root):
    """Read persisted state without creating a directory, lock, or event."""
    try:
        saved = read_object(root / "status.json").get("snapshot", {})
    except EvidenceError:
        saved = {"state": "not_started"}
    if not (root / "dispatched.json").exists():
        return saved
    try:
        marker = read_object(root / "dispatched.json")
    except EvidenceError:
        return {"state": "halted", "reason": "unreadable_dispatch_claim"}
    stage = marker.get("state")
    result = {**saved, "state": stage, "dispatch_id": marker.get("dispatch_id"),
              "thread_id": marker.get("thread_id")}
    if stage in {"claimed", "dispatched", "running"}:
        processes = process_table()
        worker_alive = reviewer_process_alive(marker.get("worker_pid"), root, processes)
        reviewer_alive = reviewer_process_alive(marker.get("codex_pid"), root, processes)
        result.update(worker_alive=worker_alive, reviewer_alive=reviewer_alive)
        if not worker_alive and time.time() - marker.get("created_at_unix", 0) > 60:
            result.update(state="halted", reason="dispatch_supervisor_exited_without_terminal_result")
    for key in ("reason", "returncode", "missing_outputs", "error_type"):
        if key in marker:
            result[key] = marker[key]
    return result


def check_once(root, configuration, *, dry_run=False):
    if (root / "dispatched.json").exists():
        return saved_snapshot(root), True
    with ExitStack() as stack:
        snapshot = inspect_inputs(Path(configuration["robotwin_output"]),
                                  Path(configuration["logistics_output"]), stack)
        if dry_run:
            return {**snapshot, "would_dispatch": snapshot["state"] == "ready"}, False
        publish_state(root, snapshot)
        if snapshot["state"] != "ready":
            return snapshot, False
        marker = claim_dispatch(root, configuration, snapshot)
        try:
            child = spawn_dispatch_worker(root)
        except OSError as error:
            finish_dispatch(root, marker, "failed", reason="dispatch_worker_spawn_failed",
                            error_type=type(error).__name__)
            return saved_snapshot(root), True
        # Only the independent worker updates the claim, avoiding a publication race.
        append_event(root, {"event": "dispatch_started", "dispatch_id": marker["dispatch_id"],
                            "worker_pid": child.pid, "thread_id": configuration["thread_id"]})
        return saved_snapshot(root), True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-output", type=Path)
    parser.add_argument("--logistics-output", type=Path)
    parser.add_argument("--review-output", type=Path)
    parser.add_argument("--thread-id")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--required-output", action="append", default=[])
    parser.add_argument("--interval", type=float, default=300)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--snapshot", action="store_true", help="read saved safe status; never dispatch or write")
    parser.add_argument("--dispatch-worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.dispatch_worker:
        return dispatch_worker(args.dispatch_worker)
    if args.review_output is None:
        parser.error("--review-output is required")
    review = args.review_output.resolve()
    if args.snapshot:
        print(json.dumps(saved_snapshot(review), sort_keys=True))
        return 0
    if any(value is None for value in (args.robotwin_output, args.logistics_output,
                                       args.thread_id, args.prompt_file)):
        parser.error("campaign outputs, --thread-id, and --prompt-file are required")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive")
    robotwin, logistics = args.robotwin_output.resolve(), args.logistics_output.resolve()
    if any(review == source or review.is_relative_to(source) or source.is_relative_to(review)
           for source in (robotwin, logistics)):
        parser.error("review output must be separate from both evaluation evidence trees")
    try:
        uuid.UUID(args.thread_id)
    except ValueError:
        parser.error("--thread-id must identify an explicit existing session UUID")
    configuration = {"robotwin_output": str(robotwin), "logistics_output": str(logistics),
                     "thread_id": args.thread_id, "prompt_file": str(args.prompt_file.resolve()),
                     "required_outputs": required_paths(review, args.required_output)}
    if args.dry_run:
        snapshot, _ = check_once(review, configuration, dry_run=True)
        print(json.dumps(snapshot, sort_keys=True))
        return 0
    review.mkdir(parents=True, exist_ok=True)
    with (review / "watcher.lock").open("a") as singleton:
        try:
            fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        stop = False

        def request_stop(signum, frame):
            nonlocal stop
            stop = True

        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        while not stop:
            try:
                snapshot, dispatched = check_once(review, configuration)
            except (OSError, ValueError, KeyError, TypeError) as error:
                snapshot = {"state": "halted", "reason": "watcher_check_failed", "error_type": type(error).__name__}
                publish_state(review, snapshot)
                dispatched = (review / "dispatched.json").exists()
            if args.once or dispatched:
                print(json.dumps(snapshot, sort_keys=True))
                return 3 if snapshot["state"] in {"failed", "review_incomplete", "halted"} else 0
            deadline = time.monotonic() + args.interval
            while not stop and time.monotonic() < deadline:
                time.sleep(min(1, deadline - time.monotonic()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
