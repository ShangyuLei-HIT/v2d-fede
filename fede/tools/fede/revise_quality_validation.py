#!/usr/bin/env python3
"""Derive a transparent validator-only revision without resampling completed roots.

The parent run is read-only. Completed observations and previously rejected
execution_result.json files are imported with their original evidence, while
unfinished infrastructure failures stay queued. The API cache and dispatch
ledger continue from the parent so the original spending ceiling still holds.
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
from pathlib import Path

from run_quality_campaign import make_plan, report_progress, snapshot_sources

from fede.evaluation.campaign import (
    CampaignRunner,
    completed_observation,
    fingerprint,
    read_receipt,
    validate_nonexecuted_failure,
    write_json,
)
from fede.execution import file_hash

CORRECTION = "src/fede/evaluation/campaign.py"
DRIVER = "tools/fede/run_quality_campaign.py"
ERROR = "ValueError: invalid nonexecuted code_contract failure evidence"


def validate_revision(parent, revised):
    """Require identical protocol/generator/physics and exactly the declared fix."""
    before, after = copy.deepcopy(parent), copy.deepcopy(revised)
    changes = {}
    for key in ("source_files",):
        old, new = before.pop(key), after.pop(key)
        changes.update({path: {"before": old.get(path), "after": new.get(path)}
                        for path in old.keys() | new.keys() if old.get(path) != new.get(path)})
    old_runtime, new_runtime = before["runtime_sources"]["files"], after["runtime_sources"]["files"]
    runtime_changes = {path for path in old_runtime.keys() | new_runtime.keys()
                       if old_runtime.get(path) != new_runtime.get(path)}
    if (len(runtime_changes) != 1 or not next(iter(runtime_changes)).endswith("/" + CORRECTION)
            or {old_runtime[next(iter(runtime_changes))], new_runtime[next(iter(runtime_changes))]}
            != {changes.get(CORRECTION, {}).get("before"), changes.get(CORRECTION, {}).get("after")}):
        raise ValueError("runtime changed outside the declared validator correction")
    before["runtime_sources"]["files"] = {}
    after["runtime_sources"]["files"] = {}
    changes[DRIVER] = {"before": before.pop("driver_sha256"), "after": after.pop("driver_sha256")}
    for plan in (before, after):
        plan.pop("sha256")
    if before != after or set(changes) != {CORRECTION, DRIVER}:
        raise ValueError("revision requires exactly the declared validator fix; protocol or runtime changed")
    return changes


def remap_paths(value, old, new):
    if isinstance(value, str):
        if value == old or value.startswith(old + "/"):
            return new + value[len(old):]
        return value
    if isinstance(value, list):
        return [remap_paths(item, old, new) for item in value]
    if isinstance(value, dict):
        return {key: remap_paths(item, old, new) for key, item in value.items()}
    return value


def observations(parent, plan):
    """Verify authoritative receipts, then adjudicate only the exact known error."""
    result = []
    expected = {cell["cell_id"]: cell for cell in plan["cells"]}
    for task in plan["tasks"]:
        shard = parent / "tasks" / task
        database = shard / "campaign.sqlite"
        if not database.exists():
            continue
        shard_plan = json.loads((shard / "plan.json").read_text())
        if shard_plan.get("frozen", {}).get("quality_plan_sha256") != plan["sha256"]:
            raise ValueError("parent task shard belongs to another quality plan")
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
            for cid, relative in db.execute(
                    "SELECT cell_id, receipt FROM cells WHERE receipt IS NOT NULL ORDER BY cell_id"):
                row = read_receipt(shard, relative)
                cell = expected.get(cid)
                if (cell is None or cell["task"] != task or row.get("cell_id") != cid
                        or any(row.get(key) != cell[key] for key in (
                            "task", "seed", "embodiment", "split", "item_id", "sample_idx", "group"))):
                    raise ValueError("parent receipt does not match the frozen quality cell")
                receipt_path = shard / relative
                original = json.loads(receipt_path.read_text())
                kind = "unchanged_completed_observation"
                if row.get("error") == ERROR:
                    raw_path = receipt_path.parent / "execution_result.json"
                    key = str(raw_path.relative_to(shard))
                    if original["artifacts"].get(key) != file_hash(raw_path):
                        raise ValueError("adjudicated execution result is not bound to the original receipt")
                    raw = json.loads(raw_path.read_text())
                    if any(raw.get(key) != cell[key] for key in (
                            "task", "seed", "embodiment", "split", "item_id", "sample_idx", "group")):
                        raise ValueError("adjudicated execution result belongs to another cell")
                    validate_nonexecuted_failure(raw, episode=True)
                    if raw.get("status") != "valid":
                        continue
                    if raw.get("executed") is not False and not (
                            (raw.get("replay_digest_match") or raw.get("replay_state_match"))
                            and raw.get("replay_verdict_match")):
                        raise ValueError("adjudicated physical root has no verified replay")
                    row = {**raw, **{key: row[key] for key in (
                        "cell_id", "eligible_for_rsi_training", "wall_seconds") if key in row}}
                    media = receipt_path.parent / "quality_media" / "receipt.json"
                    if media.exists():
                        media_key = str(media.relative_to(shard))
                        if original["artifacts"].get(media_key) != file_hash(media):
                            raise ValueError("adjudicated media is not bound to the original receipt")
                        row["quality_media"] = json.loads(media.read_text())
                    kind = "corrected_feedback_replay_cost_validation"
                if row.get("status") != "valid" and not completed_observation(row):
                    continue
                result.append({"cell_id": cid, "task": task, "row": row,
                               "source_receipt": str(receipt_path),
                               "source_receipt_sha256": file_hash(receipt_path),
                               "source_receipt_fingerprint": original["sha256"],
                               "kind": kind})
    return result


async def import_observations(output, plan, records):
    lookup = {record["cell_id"]: record for record in records}
    for task in plan["tasks"]:
        cells = [cell for cell in plan["cells"] if cell["task"] == task]
        selected = {cell["cell_id"] for cell in cells} & lookup.keys()
        if not selected:
            continue
        with CampaignRunner(output / "tasks" / task, cells,
                            frozen={"quality_plan_sha256": plan["sha256"]}) as runner:
            # Run the normal receipt publication/validation path for imported rows.
            runner.cells = [cell for cell in cells if cell["cell_id"] in selected]

            async def execute(cell, directory):
                record = lookup[cell["cell_id"]]
                original = Path(record["source_receipt"])
                source = directory / "source_evidence"
                shutil.copytree(original.parent, source, copy_function=os.link)
                row = remap_paths(copy.deepcopy(record["row"]), str(original.parent), str(source))
                row["validation_revision"] = {key: record[key] for key in (
                    "kind", "source_receipt", "source_receipt_sha256", "source_receipt_fingerprint")}
                write_json(directory / "import-provenance.json", row["validation_revision"])
                return row

            await runner.run(execute, concurrency=1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    parent, output = Path(args.parent).resolve(), Path(args.output).resolve()
    if parent == output or output.is_relative_to(parent):
        raise ValueError("revision output must be a separate sibling of its read-only parent")
    if output.exists():
        raise FileExistsError("revision output must not exist")
    with (parent / "quality.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = json.loads((parent / "quality-plan.json").read_text())
        if fingerprint({k: v for k, v in frozen.items() if k != "sha256"}) != frozen["sha256"]:
            raise ValueError("parent plan hash mismatch")
        plan = make_plan(frozen["config"], seeds=frozen["seeds"], embodiment=frozen["embodiment"],
                         tasks=frozen["tasks"], media=frozen["media"])
        changes = validate_revision(frozen, plan)
        records = observations(parent, frozen)
        summary = {"parent": str(parent), "output": str(output), "source_changes": changes,
                   "imported_cells": len(records),
                   "adjudicated_cells": sum(record["kind"] != "unchanged_completed_observation"
                                            for record in records),
                   "parent_plan_sha256": frozen["sha256"], "plan_sha256": plan["sha256"]}
        if args.dry_run:
            print(json.dumps(summary, indent=2))
            return 0
        output.mkdir(parents=True)
        write_json(output / "quality-plan.json", plan)
        snapshot_sources(output, plan)
        tool = Path(__file__).resolve()
        shutil.copyfile(tool, output / "validation-revision-tool.py")
        write_json(output / "validation-revision.json", {
            "schema": "fede.quality.validation_revision.v1", **summary,
            "adjudicator_sha256": file_hash(tool),
            "adjudicator_snapshot": "validation-revision-tool.py",
            "reason": "gate rejections may incur feedback replay cost; infra retries must preserve observed policies",
            "sampling": "completed observations imported without new provider calls or physical policy attempts",
            "api_accounting": "provider cache and ledger copied; parent dispatches retain the original call ceiling",
            "records": [{k: v for k, v in record.items() if k != "row"} for record in records]})
        for name in ("provider_cache.json", "provider_calls.jsonl"):
            source = parent / name
            if source.exists():
                shutil.copyfile(source, output / name)
        asyncio.run(import_observations(output, plan, records))
        report, _ = report_progress(output, plan)
        write_json(output / "status.json", {"schema": "fede.quality.status.v1", "status": "partial",
            "phase": "validation_revision_imported", "plan_sha256": plan["sha256"],
            "pid": None, "expected_generated_episodes": plan["expected_generated_episodes"],
            "recorded_generated_episodes": report["counts"]["observed"]})
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
