#!/usr/bin/env python3
"""Evaluate five fixed CaP episodes per installed RoboTwin task, without success filtering.

Each task has its own immutable CampaignRunner shard with paired expert controls.
The generation and bounded recovery path is the production NativeExecutor.
Completed observations, scientific acceptance, and media availability are separate.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import copy
import fcntl
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

from fede.cli import _source_hashes
from fede.config import load_config
from fede.evaluation.campaign import (
    CampaignRunner,
    fingerprint,
    group_options,
    read_receipt,
    write_json,
)
from fede.execution import NativeExecutor, file_hash
from fede.providers.base import scrub_secrets
from fede.rsi.campaign import frozen_sources


def discover_tasks(backend_root):
    """Read only task names from public registry literals; do not execute expert code."""
    root = Path(backend_root).resolve()
    registry = root / "code_gen/task_info.py"
    tree = ast.parse(registry.read_text(encoding="utf-8"))
    names = []
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not any(
                isinstance(target, ast.Name) and target.id.isupper() for target in node.targets):
            continue
        value = ast.literal_eval(node.value)
        if isinstance(value, dict) and value:
            name = value.get("task_name")
            if not isinstance(name, str) or not name.isidentifier() or name.startswith("_"):
                raise ValueError("invalid public task registry entry")
            names.append(name)
    if not names or len(names) != len(set(names)):
        raise ValueError("task registry must contain unique tasks")
    files = {str(registry): file_hash(registry)}
    for task in sorted(names):
        source = root / "envs" / f"{task}.py"
        instruction = root / "description/task_instruction" / f"{task}.json"
        ast.parse(source.read_text())
        public = json.loads(instruction.read_text())
        if not public.get("full_description"):
            raise ValueError(f"task has no public instruction: {task}")
        files.update({str(source): file_hash(source), str(instruction): file_hash(instruction)})
    return {"tasks": sorted(names), "count": len(names), "root": str(root),
            "registry": str(registry), "files": files,
            "discovery": "uppercase public registry dictionaries, matched to env and instruction files"}


def build_cells(tasks, seeds, embodiment, config):
    if len(set(tasks)) != len(tasks) or len(set(seeds)) != len(seeds) or not tasks or not seeds:
        raise ValueError("tasks and seeds must be unique and nonempty")
    if any(seed < 0 for seed in seeds):
        raise ValueError("seeds must be nonnegative")
    recovery = config["recovery"]
    cells = []
    for task in tasks:
        for sample, seed in enumerate(seeds):
            identity = {"task": task, "seed": seed, "embodiment": embodiment,
                        "split": "quality", "sample_idx": sample}
            item_id = fingerprint(identity)
            for group in ("E0", "B_prime"):
                options = group_options(group,
                    attempt_budget=int(recovery.get("max_attempts_per_episode", 7)),
                    n_recovery=int(recovery.get("n_recovery", 3)))
                if group != "E0":
                    options["feedback"] = list(recovery.get("feedback", ["F0", "F1", "F2"]))
                cell = {**identity, "item_id": item_id, "group": group,
                        "eligible_for_rsi_training": False, "options": options}
                cell["cell_id"] = fingerprint(cell)
                cells.append(cell)
    return cells


def make_plan(config, *, seeds, embodiment="aloha-agilex", tasks=None, media=True):
    def reject_credentials(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key.lower() in {"api_key", "apikey", "authorization", "password", "access_token", "secret"}:
                    raise ValueError("literal credentials are not allowed in the quality configuration")
                reject_credentials(item)
        elif isinstance(value, list):
            for item in value:
                reject_credentials(item)
    reject_credentials(config)
    if config["backend"].get("name") != "robotwin2" or config["generation"].get("provider") == "fake":
        raise ValueError("quality campaign requires native RoboTwin and a real provider")
    if config["generation"].get("mode", "oneshot") != "oneshot":
        raise ValueError("this protocol evaluates oneshot CaP with bounded episode recovery")
    if int(config["generation"].get("n_initial", 1)) != 1:
        raise ValueError("one independent initial candidate is required per logical episode")
    if embodiment != "aloha-agilex":
        raise ValueError("this delivery protocol is calibrated for aloha-agilex")
    if "F3" in config["recovery"].get("feedback", []):
        raise ValueError("quality protocol uses F0/F1/F2; independent F3 needs its own frozen budget protocol")
    manifest = discover_tasks(config["backend"]["root"])
    selected = sorted(tasks or manifest["tasks"])
    if not set(selected).issubset(manifest["tasks"]):
        raise ValueError("unknown requested task")
    cells = build_cells(selected, seeds, embodiment, config)
    attempts = int(config["recovery"].get("max_attempts_per_episode", 7))
    per_episode_calls = 1 + int(config["generation"].get("max_gate_repairs", 2)) + attempts - 1
    declared = int(config.get("budget", {}).get("max_llm_calls", 0))
    if declared <= 0:
        raise ValueError("a positive persistent API call limit is required")
    protocol = {"schema": "fede.quality.protocol.v1", "tasks": selected,
        "installed_tasks": manifest, "full_task_coverage": selected == manifest["tasks"],
        "seeds": list(seeds), "episodes_per_task": len(seeds), "embodiment": embodiment,
        "expected_generated_episodes": len(selected) * len(seeds),
        "paired_expert_controls": len(selected) * len(seeds),
        "group": "B_prime", "generator": "frozen_base_cap_with_episode_recovery",
        "rsi_promoted": False, "eligible_for_rsi_training": False,
        "sampling": "fixed seeds and five independent sample indices; no replacement of failed episodes",
        "selection": "first verified successful path, otherwise last valid physical path; every root is reported",
        "seed_protocol": "separate quality cohort; not the sealed RSI release test",
        "media": media, "max_uncached_dispatches_per_episode": per_episode_calls,
        "protocol_call_upper_bound": len(selected) * len(seeds) * per_episode_calls,
        "configured_call_limit": declared, "config": copy.deepcopy(config),
        "source_files": _source_hashes(),
        "runtime_sources": frozen_sources(config, {"splits": {"quality": selected}}),
        "driver_sha256": file_hash(__file__), "cells": cells}
    protocol["sha256"] = fingerprint(protocol)
    return protocol


def verified_rows(root, plan):
    """Only authoritative, finalized shard receipts can enter a quality report."""
    rows = []
    expected = {cell["cell_id"]: cell for cell in plan["cells"]}
    for task in plan["tasks"]:
        shard = root / "tasks" / task
        if not (shard / "campaign.sqlite").is_file():
            continue
        frozen = json.loads((shard / "plan.json").read_text())
        if frozen["frozen"].get("quality_plan_sha256") != plan["sha256"]:
            raise ValueError("task shard belongs to a different quality protocol")
        with sqlite3.connect((shard / "campaign.sqlite").as_uri() + "?mode=ro", uri=True) as db:
            for cell_id, receipt in db.execute("SELECT cell_id, receipt FROM cells WHERE receipt IS NOT NULL"):
                if cell_id not in expected or expected[cell_id]["task"] != task:
                    raise ValueError("unexpected cell in task shard")
                row = read_receipt(shard, receipt)
                if row["cell_id"] != cell_id:
                    raise ValueError("task shard cell/receipt mismatch")
                rows.append(row)
    return rows


def snapshot_sources(root, plan):
    """Preserve exact source bytes, including external task code, for this frozen run."""
    project = Path(__file__).resolve().parents[2]
    files = {str(project / name): digest for name, digest in plan["source_files"].items()}
    files.update(plan["runtime_sources"]["files"])
    files.update(plan["installed_tasks"]["files"])
    files[str(Path(__file__).resolve())] = plan["driver_sha256"]
    manifest = {}
    for name, digest in sorted(files.items()):
        if digest is None:
            continue
        source = Path(name)
        if file_hash(source) != digest:
            raise ValueError("source changed while freezing the quality campaign")
        target = root / "source_snapshot" / "blobs" / digest.split(":", 1)[1]
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        if file_hash(target) != digest:
            raise ValueError("frozen quality source snapshot changed")
        manifest[name] = {"sha256": digest, "preserved": str(target.relative_to(root))}
    write_json(root / "source_snapshot/manifest.json", manifest)


def retryable_infra(row):
    """Never resample a policy merely because its physics failed."""
    # A recovery-side outage cannot erase the already-observed initial sample.
    # Such roots remain explicitly incomplete until their saved branch is repaired.
    return (row.get("status") == "infra_error" and not any(
        attempt.get("stream_ref") and attempt.get("ticks", 0) > 0
        for attempt in row.get("attempts", [])))


def provider_ledger(root):
    path = root / "provider_calls.jsonl"
    result = {"reserved_calls": 0, "response_count": 0, "input_tokens": 0,
              "output_tokens": 0, "usd": None, "source": str(path), "status": "verified",
              "scope": "uncached dispatched requests including failed requests"}
    if not path.exists():
        return result
    with path.with_suffix(path.suffix + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "busy", "source": str(path), "scope": result["scope"]}
        for line in path.read_text().splitlines():
            record = json.loads(line)
            result["reserved_calls"] += record.get("event") == "reserved"
            if record.get("event") == "response":
                result["response_count"] += 1
                for key in ("input_tokens", "output_tokens"):
                    result[key] += int(record.get(key, 0))
    return result


def report_progress(root, plan, *, bootstrap_samples=1000):
    from fede.evaluation.quality import build_quality_report, write_quality_report
    rows = verified_rows(root, plan)
    report = build_quality_report(rows, plan["cells"], metadata={
        "quality_plan_sha256": plan["sha256"], "backend": "robotwin2",
        "tasks": plan["tasks"], "full_task_coverage": plan["full_task_coverage"],
        "episodes_per_task": plan["episodes_per_task"], "seeds": plan["seeds"],
        "embodiment": plan["embodiment"], "generator": plan["generator"],
        "rsi_promoted": False, "media_required": plan["media"],
        "provider_ledger": provider_ledger(root),
        "configured_call_limit": plan["configured_call_limit"]}, bootstrap_samples=bootstrap_samples)
    write_quality_report(report, root)
    return report, rows


async def run_plan(root, plan, *, resume=False, retry_infra=False, executor_factory=NativeExecutor):
    from fede.export.quality_media import export_cell_media
    config = copy.deepcopy(plan["config"])
    executor = executor_factory(config, output=root)
    status = {"schema": "fede.quality.status.v1", "status": "running", "pid": os.getpid(),
              "plan_sha256": plan["sha256"], "started_at_unix": time.time(),
              "expected_generated_episodes": plan["expected_generated_episodes"]}
    write_json(root / "status.json", status)
    try:
        # Publish the full planned denominator before the first long simulation.
        report_progress(root, plan)
        # A task shard runs its five E0 controls before its five generated roots.
        # This preserves calibration pairing without postponing all generation
        # until every task's controls have finished.
        for task in plan["tasks"]:
            cells = [cell for cell in plan["cells"] if cell["task"] == task]
            shard = root / "tasks" / task
            status.update(task=task, phase="execute")
            write_json(root / "status.json", status)
            with CampaignRunner(shard, cells, frozen={"quality_plan_sha256": plan["sha256"]},
                                resume=resume and (shard / "plan.json").exists()) as runner:
                async def execute(cell, directory):
                    status.update(task=cell["task"], seed=cell["seed"], group=cell["group"],
                                  phase="execute", cell_id=cell["cell_id"])
                    write_json(root / "status.json", status)
                    if cell["group"] != "E0":
                        expert = next((r for r in runner.rows()
                            if r["item_id"] == cell["item_id"] and r["group"] == "E0"), None)
                        cell["expert_valid"] = (expert.get("status") == "valid" and bool(expert.get("success"))) if expert else None
                    row = await executor.execute_cell(cell, directory)
                    if cell["group"] != "E0" and plan["media"]:
                        status["phase"] = "render_export"
                        write_json(root / "status.json", status)
                        try:
                            row["quality_media"] = await export_cell_media(executor, cell, row, directory / "quality_media")
                        except Exception as exc:  # noqa: BLE001 - retain valid simulation evidence if media fails
                            row["quality_media"] = {"status": "error", "reason": scrub_secrets(
                                f"{type(exc).__name__}: {exc}")}
                            write_json(directory / "quality_media_error.json", row["quality_media"])
                    return row
                # Do not retry physics-invalid policies or replace failure seeds
                # to manufacture five successes. Resume only unfinished cells.
                concurrency = sum(int(slot.get("workers", 1)) if isinstance(slot, dict) else 1
                    for slot in config["backend"].get("gpu_slots", [{"workers": 1}]))
                await runner.run(execute, concurrency=concurrency, retry_infra=retry_infra,
                                 retry_filter=retryable_infra)
            report, rows = report_progress(root, plan)
            generated = [r for r in rows if r["group"] != "E0"]
            status.update(phase="task_complete", recorded_generated_episodes=len(generated),
                          task=task, updated_at_unix=time.time())
            write_json(root / "status.json", status)
            print(json.dumps({"task": task, "recorded_generated_episodes": len(generated),
                "expected_generated_episodes": plan["expected_generated_episodes"]}), flush=True)
        report, rows = report_progress(root, plan, bootstrap_samples=10000)
        collected = len(rows) == len(plan["cells"])
        status.update(status="complete" if collected else "partial", phase="collection_finished",
                      collection_done=collected, finished_at_unix=time.time(),
                      scientific_acceptance=report.get("campaign_acceptance"),
                      quality_report=str(root / "quality.html"))
        write_json(root / "status.json", status)
        return 0 if collected else 2
    except BaseException as exc:
        status.update(status="partial", error_type=type(exc).__name__, error=scrub_secrets(str(exc)),
                      finished_at_unix=time.time())
        write_json(root / "status.json", status)
        try:
            report_progress(root, plan)
        except Exception as reporting_error:  # noqa: BLE001 - preserve the original boundary failure
            status["report_error"] = scrub_secrets(f"{type(reporting_error).__name__}: {reporting_error}")
            write_json(root / "status.json", status)
        raise
    finally:
        executor.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes-per-task", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=50000)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--embodiment", default="aloha-agilex")
    parser.add_argument("--no-media", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-infra", action="store_true",
                        help="on resume, create new revisions only for infrastructure failures")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.output).resolve()
    if args.report_only:
        plan = json.loads((root / "quality-plan.json").read_text())
        if fingerprint({k: v for k, v in plan.items() if k != "sha256"}) != plan["sha256"]:
            raise ValueError("quality plan hash mismatch")
        report, _ = report_progress(root, plan, bootstrap_samples=10000)
        print(json.dumps({"quality_report": str(root / "quality.html"), "status": report.get("status")}))
        return 0
    if not 1 <= args.episodes_per_task <= 100:
        raise ValueError("episodes-per-task must be between 1 and 100")
    if args.retry_infra and not args.resume:
        raise ValueError("--retry-infra requires --resume")
    config = load_config(args.config).to_dict()
    plan = make_plan(config, seeds=list(range(args.seed_start, args.seed_start + args.episodes_per_task)),
                     embodiment=args.embodiment, tasks=args.tasks, media=not args.no_media)
    if args.dry_run:
        print(json.dumps({"status": "planned", "output": str(root), "plan": plan}, indent=2))
        return 0
    root.mkdir(parents=True, exist_ok=True)
    with (root / "quality.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "quality-plan.json"
        if path.exists():
            if not args.resume:
                raise FileExistsError("quality campaign exists; use --resume")
            if json.loads(path.read_text()) != plan:
                raise ValueError("quality source/config/protocol changed; use a new output")
        else:
            write_json(path, plan)
        snapshot_sources(root, plan)
        print(json.dumps({"status": "starting", "tasks": len(plan["tasks"]),
            "generated_episodes": plan["expected_generated_episodes"], "plan_sha256": plan["sha256"]}), flush=True)
        return asyncio.run(run_plan(root, plan, resume=args.resume, retry_infra=args.retry_infra))


if __name__ == "__main__":
    raise SystemExit(main())
