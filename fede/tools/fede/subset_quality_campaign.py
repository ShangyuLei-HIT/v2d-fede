#!/usr/bin/env python3
"""Derive a smaller quality campaign without replacing observed policy failures.

The parent remains read-only. Selected finalized observations are republished
through CampaignRunner, with their original evidence and complete API accounting.
Source changes require explicit path-prefix approval and remain in the audit.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import fcntl
import json
import os
import shutil
import sqlite3
import time
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

try:
    from . import run_quality_campaign as driver
except ImportError:  # Direct script invocation.
    import run_quality_campaign as driver

from fede.evaluation.campaign import CampaignRunner, fingerprint, read_receipt, write_json
from fede.execution import file_hash

PROJECT = Path(__file__).resolve().parents[2]
SCOPE_FIELDS = {"tasks", "cells", "full_task_coverage", "expected_generated_episodes",
                "paired_expert_controls", "protocol_call_upper_bound", "sha256"}
PROTECTED_EAL = {str(PROJECT / "src/fede/eal" / path) for path in
                 ("__init__.py", "backends/__init__.py", "backends/robotwin.py", "runtime.py")}


def load_plan(root):
    plan = json.loads((root / "quality-plan.json").read_text())
    if fingerprint({key: value for key, value in plan.items() if key != "sha256"}) != plan["sha256"]:
        raise ValueError("quality plan hash mismatch")
    return plan


def source_files(plan):
    """Normalize the duplicate source inventories and reject a torn snapshot."""
    result = {str(PROJECT / path): digest for path, digest in plan["source_files"].items()}
    for name, digest in plan["runtime_sources"]["files"].items():
        if name in result and result[name] != digest:
            raise ValueError(f"inconsistent frozen source hashes: {name}")
        result[name] = digest
    for name, digest in plan["installed_tasks"]["files"].items():
        if name in result and result[name] != digest:
            raise ValueError(f"inconsistent frozen source hashes: {name}")
        result[name] = digest
    result[str(Path(driver.__file__).resolve())] = plan["driver_sha256"]
    return result


def approved_prefixes(prefixes):
    result = []
    for prefix in prefixes:
        path = PurePosixPath(prefix)
        if path.is_absolute() or ".." in path.parts or not path.parts or str(path) == ".":
            raise ValueError("source approvals must be project-relative directory prefixes")
        if not any(path == base or path.is_relative_to(base) for base in
                   (PurePosixPath("src/fede/eal"), PurePosixPath("src/fede/robots"))):
            raise ValueError("only unrelated EaL and robot-asset source prefixes can be approved")
        result.append(str(PROJECT / str(path)) + "/")
    return result


def source_changes(before, after, prefixes=()):
    old, new = source_files(before), source_files(after)
    changes = {path: {"before": old.get(path), "after": new.get(path)}
               for path in sorted(old.keys() | new.keys()) if old.get(path) != new.get(path)}
    allowed = approved_prefixes(prefixes)
    forbidden = [path for path in changes if path in PROTECTED_EAL
                 or not any(path.startswith(prefix) for prefix in allowed)]
    if forbidden:
        raise ValueError("unapproved source changes: " + ", ".join(forbidden))
    return changes


def subset_plan(parent, tasks, *, allow_source_prefix=()):
    if not tasks or len(tasks) != len(set(tasks)) or not set(tasks).issubset(parent["tasks"]):
        raise ValueError("tasks must be a nonempty unique subset of the parent tasks")
    plan = driver.make_plan(parent["config"], seeds=parent["seeds"],
                            embodiment=parent["embodiment"], tasks=sorted(tasks), media=parent["media"])
    expected = [cell for cell in parent["cells"] if cell["task"] in tasks]
    if sorted(plan["cells"], key=lambda cell: cell["cell_id"]) != sorted(
            expected, key=lambda cell: cell["cell_id"]):
        raise ValueError("subset changed the frozen cell identities or options")
    old, new = copy.deepcopy(parent), copy.deepcopy(plan)
    for value in (old, new):
        for key in SCOPE_FIELDS | {"source_files"}:
            value.pop(key, None)
        value["runtime_sources"].pop("files")
    if old != new:
        raise ValueError("subset changed protocol, configuration, driver, or task registry")
    return plan, source_changes(parent, plan, allow_source_prefix)


def remap_paths(value, old, new):
    if isinstance(value, str):
        return new + value[len(old):] if value == old or value.startswith(old + "/") else value
    if isinstance(value, list):
        return [remap_paths(item, old, new) for item in value]
    if isinstance(value, dict):
        return {key: remap_paths(item, old, new) for key, item in value.items()}
    return value


def observations(parent, plan, tasks):
    """Preserve every sealed failure; only unobserved infrastructure roots requeue."""
    expected = {cell["cell_id"]: cell for cell in plan["cells"]}
    imported, requeued = [], []
    for task in tasks:
        shard = parent / "tasks" / task
        database = shard / "campaign.sqlite"
        if not database.exists():
            continue
        shard_plan = json.loads((shard / "plan.json").read_text())
        if (shard_plan.get("frozen", {}).get("quality_plan_sha256") != plan["sha256"]
                or shard_plan.get("cells") != [cell for cell in plan["cells"] if cell["task"] == task]):
            raise ValueError("parent task shard belongs to another quality plan")
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
            for cid, relative in db.execute(
                    "SELECT cell_id, receipt FROM cells WHERE receipt IS NOT NULL ORDER BY cell_id"):
                row = read_receipt(shard, relative)
                cell = expected.get(cid)
                if (cell is None or cell["task"] != task or row.get("cell_id") != cid
                        or any(row.get(key) != value for key, value in cell.items() if key != "options")):
                    raise ValueError("parent receipt does not match the frozen quality cell")
                receipt_path = shard / relative
                original = json.loads(receipt_path.read_text())
                record = {"cell_id": cid, "task": task, "row": row,
                          "source_shard": str(shard),
                          "source_receipt": str(receipt_path),
                          "source_receipt_sha256": file_hash(receipt_path),
                          "source_receipt_fingerprint": original["sha256"]}
                # A failed physical sample must never turn into a fresh sample.
                # Already observed incomplete branches stay explicitly incomplete.
                (requeued if driver.retryable_infra(row) else imported).append(record)
    return imported, requeued


def link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


async def import_observations(output, plan, records):
    lookup = {record["cell_id"]: record for record in records}
    for task in plan["tasks"]:
        cells = [cell for cell in plan["cells"] if cell["task"] == task]
        with CampaignRunner(output / "tasks" / task, cells,
                            frozen={"quality_plan_sha256": plan["sha256"]}) as runner:
            runner.cells = [cell for cell in cells if cell["cell_id"] in lookup]

            async def execute(cell, directory):
                record = lookup[cell["cell_id"]]
                original = Path(record["source_receipt"])
                evidence = json.loads(original.read_text())
                target = directory / "source_evidence"
                target.mkdir()
                shard = Path(record["source_shard"])
                for relative in [*evidence["artifacts"], str(original.relative_to(shard))]:
                    source = (shard / relative).resolve()
                    if not source.is_relative_to(original.parent) or not source.is_file():
                        raise ValueError("source artifact escapes the sealed cell directory")
                    destination = target / source.relative_to(original.parent)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    link_or_copy(source, destination)
                row = remap_paths(copy.deepcopy(record["row"]), str(original.parent), str(target))
                row["subset_import"] = {key: value for key, value in record.items() if key != "row"}
                row["subset_import"]["original_wall_seconds"] = record["row"].get("wall_seconds")
                write_json(directory / "import-provenance.json", row["subset_import"])
                return row

            await runner.run(execute, concurrency=1)
            rows = {row["cell_id"]: row for row in runner.rows()}
            for cell in runner.cells:
                if rows[cell["cell_id"]].get("subset_import") is None:
                    raise ValueError("observation import failed; inspect the new output before resuming")


def lock_existing(stack, path):
    handle = stack.enter_context(path.open("rb"))
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"campaign or provider is still active: {path}") from None


def audit_records(records):
    return [{key: value for key, value in record.items() if key != "row"} for record in records]


def derive(parent, output, *, tasks=None, task_count=15, allow_source_prefix=(), dry_run=False):
    parent, output = Path(parent).resolve(), Path(output).resolve()
    if parent == output or parent.is_relative_to(output) or output.is_relative_to(parent):
        raise ValueError("subset output must be separate from its read-only parent")
    if output.exists():
        raise FileExistsError("subset output must not exist")
    with ExitStack() as stack:
        lock_existing(stack, parent / "quality.lock")
        frozen = load_plan(parent)
        if tasks is None:
            if not 1 <= task_count <= len(frozen["tasks"]):
                raise ValueError("task-count exceeds the parent task count")
            tasks = sorted(frozen["tasks"])[:task_count]
        plan, changes = subset_plan(frozen, tasks, allow_source_prefix=allow_source_prefix)
        for task in sorted(tasks):
            shard = parent / "tasks" / task
            if (shard / "campaign.sqlite").exists():
                lock_existing(stack, shard / "campaign.lock")
        ledger = parent / "provider_calls.jsonl"
        if ledger.exists():
            lock_existing(stack, ledger.with_suffix(ledger.suffix + ".lock"))
        if plan["config"].get("budget", {}).get("ledger_path"):
            raise ValueError("explicit provider ledger_path requires a separate budget migration")
        records, requeued = observations(parent, frozen, sorted(tasks))
        summary = {"parent": str(parent), "output": str(output), "tasks": sorted(tasks),
                   "parent_plan_sha256": frozen["sha256"], "plan_sha256": plan["sha256"],
                   "expected_generated_episodes": plan["expected_generated_episodes"],
                   "paired_expert_controls": plan["paired_expert_controls"],
                   "imported_cells": len(records), "requeued_infrastructure_cells": len(requeued),
                   "configured_call_limit": plan["configured_call_limit"], "source_changes": changes,
                   "allowed_source_prefixes": list(allow_source_prefix)}
        if dry_run:
            return summary
        output.mkdir(parents=True)
        with (output / "quality.lock").open("a") as output_lock:
            fcntl.flock(output_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            write_json(output / "quality-plan.json", plan)
            driver.snapshot_sources(output, plan)
            tool = Path(__file__).resolve()
            shutil.copyfile(tool, output / "subset-quality-tool.py")
            accounting = {}
            for name in ("provider_cache.json", "provider_calls.jsonl"):
                source = parent / name
                if source.exists():
                    shutil.copyfile(source, output / name)
                    accounting[name] = {"source": str(source), "sha256": file_hash(source)}
            write_json(output / "subset-provenance.json", {
                "schema": "fede.quality.subset.v1", **summary,
                "tool_sha256": file_hash(tool), "tool_snapshot": "subset-quality-tool.py",
                "selection": "explicit task subset or alphabetical prefix; no success filtering",
                "sampling": "preserve sealed policy observations; requeue only unobserved infrastructure roots",
                "api_accounting": "complete parent cache and ledger; original authorized spending ceiling retained",
                "accounting_files": accounting, "imported": audit_records(records),
                "requeued": audit_records(requeued)})
            asyncio.run(import_observations(output, plan, records))
            report, _ = driver.report_progress(output, plan)
            write_json(output / "status.json", {
                "schema": "fede.quality.status.v1", "status": "partial", "pid": None,
                "phase": "subset_imported", "plan_sha256": plan["sha256"],
                "expected_generated_episodes": plan["expected_generated_episodes"],
                "recorded_generated_episodes": report["counts"]["observed"],
                "paired_expert_controls": plan["paired_expert_controls"]})
        return summary


def resume_saved_plan(output, *, allow_source_prefix=(), retry_infra=False, config=None):
    root = Path(output).resolve()
    with (root / "quality.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = load_plan(root)
        if config is not None and driver.load_config(config).to_dict() != plan["config"]:
            raise ValueError("resume configuration differs from the saved quality plan")
        current = driver.make_plan(plan["config"], seeds=plan["seeds"],
                                   embodiment=plan["embodiment"], tasks=plan["tasks"], media=plan["media"])
        changes = source_changes(plan, current, allow_source_prefix)
        old, new = copy.deepcopy(plan), copy.deepcopy(current)
        for value in (old, new):
            for key in ("sha256", "source_files"):
                value.pop(key)
            value["runtime_sources"].pop("files")
        if old != new:
            raise ValueError("saved plan protocol, configuration, driver, or task registry changed")
        with (root / "resume-audit.jsonl").open("a") as audit:
            audit.write(json.dumps({"time_unix": time.time(), "plan_sha256": plan["sha256"],
                "allowed_source_prefixes": list(allow_source_prefix), "source_changes": changes},
                sort_keys=True) + "\n")
            audit.flush()
            os.fsync(audit.fileno())
        return asyncio.run(driver.run_plan(root, plan, resume=True, retry_infra=retry_infra))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--parent")
    mode.add_argument("--resume-saved-plan", "--resume", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", help="optional resume configuration to verify against the saved plan")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task-count", type=int, default=15)
    selection.add_argument("--tasks", nargs="+")
    parser.add_argument("--allow-source-prefix", action="append", default=[],
                        help="explicitly approve a project-relative directory of unrelated source changes")
    parser.add_argument("--retry-infra", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.resume_saved_plan:
        if args.dry_run or args.tasks or args.task_count != 15:
            parser.error("resume uses the saved plan and does not accept selection or dry-run")
        return resume_saved_plan(args.output, allow_source_prefix=args.allow_source_prefix,
                                 retry_infra=args.retry_infra, config=args.config)
    if args.config:
        parser.error("new subsets inherit configuration from --parent")
    if args.retry_infra:
        parser.error("--retry-infra requires --resume-saved-plan")
    summary = derive(args.parent, args.output, tasks=args.tasks, task_count=args.task_count,
                     allow_source_prefix=args.allow_source_prefix, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
