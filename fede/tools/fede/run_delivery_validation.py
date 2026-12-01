#!/usr/bin/env python3
"""Run the real E1 -> train -> RSI -> M6 -> release campaign, with resumable stages.

Credentials remain in the inherited environment. This command never installs,
deletes, fabricates observations, or advances past a failed stage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

from fede.cli import _source_hashes
from fede.config import load_config
from fede.evaluation.campaign import fingerprint, load_split, read_receipt, write_json
from fede.evaluation.report import report_campaign
from fede.providers.base import scrub_secrets
from fede.rsi.campaign import RSICampaign, frozen_sources


def inventory(root):
    result, checked = {}, {}
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file() or path.name.endswith(("-shm", "-wal", ".lock")):
            continue
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino)
        if key not in checked:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            checked[key] = "sha256:" + digest.hexdigest()
        result[str(path.relative_to(root))] = checked[key]
    return result


def delivery_budget_scope(config, root):
    budget = config.get("budget", {})
    calls = int(budget.get("global_max_llm_calls", budget.get("max_llm_calls", 0)))
    vision_calls = int(config.get("generation", {}).get("vision", {}).get("max_calls", 100))
    if calls <= 0 or vision_calls <= 0:
        raise ValueError("formal delivery requires positive global and vision call budgets")
    scope = {"schema": "fede.delivery.budget.v1", "global_max_llm_calls": calls,
             "global_ledger_path": str(root / "budget/global_calls.jsonl"),
             "global_max_llm_usd": 0, "usd_policy": "disabled_without_global_model_pricing",
             "vision_max_calls": vision_calls, "vision_ledger_path": str(root / "budget/vision_calls.jsonl"),
             "participants": ["native_generation", "rsi_proposer", "vision"],
             "accounting": "one reservation per dispatched uncached request; failed requests retain reservation"}
    scope["sha256"] = fingerprint(scope)
    return scope


def collect_train(campaign, output):
    """Use only the current verified revision of each completed generated cell."""
    campaign = Path(campaign).resolve()
    report = report_campaign(campaign)
    if report["backend"] != "robotwin2":
        raise ValueError("formal train evidence requires the native robotwin2 backend")
    if report["status"] != "complete":
        raise ValueError("train campaign is incomplete")
    with sqlite3.connect((campaign / "campaign.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        receipts = db.execute("SELECT cell_id, receipt FROM cells WHERE receipt IS NOT NULL ORDER BY cell_id").fetchall()
    rows = []
    for cell_id, relative in receipts:
        cell = read_receipt(campaign, relative)
        if cell.get("cell_id") != cell_id:
            raise ValueError("train database/receipt identity mismatch")
        if (cell.get("split") != "train" or cell.get("group") == "E0"
                or cell.get("status") != "valid" or cell.get("execution_complete") is False):
            continue
        receipt = json.loads((campaign / relative).read_text())
        artifacts = receipt["artifacts"]
        revision = (campaign / relative).parent.resolve()
        for attempt in cell.get("attempts", []):
            row = dict(attempt)
            replay = row.get("replay", {})
            if (row.get("status") != "valid" or row.get("executed") is False or
                    not (replay.get("digest_match") is True and replay.get("verdict_match") is True
                         and replay.get("fresh_worker") is True)):
                continue
            directory = Path(row.get("attempt_dir", "")).resolve()
            path, source = directory / "attempt.json", directory / "program.py"
            if not directory.is_relative_to(revision):
                raise ValueError("train attempt is outside its authoritative receipt revision")
            if any(str(p.relative_to(campaign)) not in artifacts for p in (path, source)):
                raise ValueError("train attempt/source was not sealed by its receipt")
            if not row.get("model_id"):
                continue
            rows.append({**row, "source": source.read_text(), "origin": "generated",
                         "artifact_path": str(path), "artifact_sha256": artifacts[str(path.relative_to(campaign))],
                         "campaign_receipt": relative, "campaign_receipt_sha256": receipt["sha256"]})
    if not rows:
        raise ValueError("no replay-verified generated train evidence; RSI cannot start")
    if len({r["attempt_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate authoritative train attempt identities")
    output = Path(output)
    result = {"rows": rows}
    if output.exists() and json.loads(output.read_text()) != result:
        raise ValueError("sealed train evidence changed; use a new delivery output")
    if not output.exists():
        write_json(output, result)
    return len(rows)


def verify_rsi(output):
    if not (output / "state.json").is_file():
        raise ValueError("RSI state is missing; refusing to recreate completed evidence")
    frozen = json.loads((output / "frozen.json").read_text())
    campaign = RSICampaign(output, frozen["spec"], frozen["split"],
                           frozen["grader_hash"], frozen["dev_items"])
    campaign.completed_rounds()
    return json.loads((output / "state.json").read_text())


def stage_inventory(output, stage):
    artifacts = inventory(output)
    if stage == "rsi":
        # Release legitimately updates state, provider ledgers/cache and worker
        # logs. The completed training/round evidence remains immutable.
        artifacts = {name: digest for name, digest in artifacts.items() if
                     name in {"frozen.json", "frozen_sources.json", "evaluation-snapshot.json"}
                     or name.split("/")[0].startswith("round-")
                     or name.split("/")[0] in {"train", "proposer"}}
    return artifacts


def verify_stage(output, stage):
    if stage in {"train", "dev_matrix"}:
        report = report_campaign(output)
        if report["status"] != "complete" or report["backend"] != "robotwin2":
            raise ValueError(f"stage has incomplete verified receipts: {stage}")
    elif stage == "e1":
        plans = list(output.rglob("evaluation/plan.json"))
        reports = [report_campaign(p.parent) for p in plans]
        if not reports or any(r["status"] != "complete" or r["backend"] != "robotwin2" for r in reports):
            raise ValueError("E1 has missing or incomplete verified round receipts")
    else:
        state = verify_rsi(output)
        if state["round_index"] != 2:
            raise ValueError("delivery RSI requires exactly two completed rounds")
        snapshot_path = output / "evaluation-snapshot.json"
        if snapshot_path.exists():
            snapshot = json.loads(snapshot_path.read_text())
            if state["round_receipts"] != snapshot["state"]["round_receipts"]:
                raise ValueError("RSI completed round index changed after evaluation")
        elif stage == "rsi":
            write_json(snapshot_path, {"state": state,
                "summary": json.loads((output / "summary.json").read_text())})


def publish_stage_status(root, status):
    """A completed stage is still an in-progress delivery until all stages pass."""
    write_json(root / (status["stage"] + "-status.json"), status)
    write_json(root / "status.json", {**status, "stage_status": status["status"],
        "status": "partial" if status["status"] == "partial" else "running"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-seeds", type=int, default=8)
    parser.add_argument("--dev-seeds", type=int, default=40)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.output).resolve()
    config_path = Path(args.config).resolve()
    config = load_config(config_path).to_dict()
    if config["generation"].get("provider", "fake") == "fake":
        raise ValueError("delivery validation requires a real provider")
    if min(args.train_seeds, args.dev_seeds) < 1:
        raise ValueError("seed counts must be positive")
    common = [sys.executable, "-m", "fede"]
    cfg = ["--config", str(config_path)]
    stages = [
        ("e1", [*common, "baseline", *cfg, "--modes", "vanilla", "fb", "mmfb"]),
        ("train", [*common, "matrix", *cfg, "--groups", "E0", "A", "B",
                   "--partitions", "train", "--seeds", str(args.train_seeds)]),
        ("rsi", [*common, "rsi", "evaluate", *cfg, "--rounds", "2", "--seeds-per-task",
                 str(args.dev_seeds), "--train-evidence", str(root / "train-evidence.json")]),
        ("dev_matrix", [*common, "matrix", *cfg, "--groups", "E0", "A", "A_k", "B", "B_prime", "C", "D",
                        "--partitions", "dev", "--seeds", str(args.dev_seeds), "--ablations",
                        "--generator-spec", str(root / "generator.json")]),
        ("release", [*common, "rsi", "release", *cfg, "--rounds", "2", "--seeds-per-task",
                     str(args.dev_seeds), "--train-evidence", str(root / "train-evidence.json")]),
    ]
    split = load_split()
    budget_scope = delivery_budget_scope(config, root)
    identity = {"schema": "fede.delivery.validation.v1", "config": config,
                "source_files": _source_hashes(), "runtime_sources": frozen_sources(config, split), "split": split,
                "budget_scope": budget_scope,
                "driver_sha256": "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "train_seeds": args.train_seeds, "dev_seeds": args.dev_seeds,
                "stages": [name for name, _ in stages]}
    identity["sha256"] = fingerprint(identity)
    if args.dry_run:
        print(json.dumps({"status": "planned", "plan": identity,
                          "commands": {name: cmd for name, cmd in stages}}, indent=2))
        return 0
    root.mkdir(parents=True, exist_ok=True)
    plan_path = root / "delivery-plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != identity:
        raise ValueError("delivery source/config/split changed; use a new output")
    write_json(plan_path, identity)
    scope_path = root / "budget-scope.json"
    if scope_path.exists() and json.loads(scope_path.read_text()) != budget_scope:
        raise ValueError("delivery budget scope changed; use a new output")
    if not scope_path.exists():
        write_json(scope_path, budget_scope)
    # Pass only the path and public scope hash explicitly. Credentials stay in
    # the inherited environment and never enter the frozen plan or budget file.
    child_env = {**os.environ, "FEDE_BUDGET_SCOPE_FILE": str(scope_path),
                 "FEDE_BUDGET_SCOPE_SHA256": budget_scope["sha256"]}
    for name, command in stages:
        status_path = root / (name + "-status.json")
        output = root / ("rsi" if name == "release" else name)
        command = [*command, "--output", str(output)]
        status = {"stage": name, "status": "running", "phase": "prepare", "pid": os.getpid(),
                  "started_at_unix": time.time(), "command": command,
                  "plan_sha256": identity["sha256"], "budget_scope_sha256": budget_scope["sha256"]}
        try:
            previous = json.loads(status_path.read_text()) if status_path.exists() else None
            if previous and previous.get("status") == "complete":
                # Preserve the previous completion receipt before changing the
                # mutable status to show that its evidence is being rechecked.
                snapshot = root / "logs" / f"{name}-{time.time_ns()}-previous-completion.json"
                write_json(snapshot, previous)
                status.update(phase="verify_resume", previous_completion={
                    "path": str(snapshot.relative_to(root)), "sha256": fingerprint(previous),
                    "plan_sha256": previous.get("plan_sha256"),
                    "finished_at_unix": previous.get("finished_at_unix")})
                publish_stage_status(root, status)
                if (previous.get("plan_sha256") != identity["sha256"]
                        or stage_inventory(output, name) != previous["artifacts"]):
                    raise ValueError(f"completed stage evidence changed: {name}")
                verify_stage(output, name)
                status.update(status="complete", phase="complete", artifacts=previous["artifacts"],
                              returncode=previous.get("returncode", 0), finished_at_unix=time.time())
                publish_stage_status(root, status)
                continue
            publish_stage_status(root, status)
            if name == "rsi":
                collect_train(root / "train", root / "train-evidence.json")
            if name == "dev_matrix":
                state = verify_rsi(root / "rsi")
                generator = root / "generator.json"
                if generator.exists() and json.loads(generator.read_text()) != state["spec"]:
                    raise ValueError("frozen dev matrix generator changed")
                if not generator.exists():
                    write_json(generator, state["spec"])
            if name in {"e1", "train", "dev_matrix"} and output.exists():
                command += ["--resume"]
                if name != "e1":
                    command += ["--retry-infra"]
            log_root = root / "logs"
            log_root.mkdir(exist_ok=True)
            log_path = log_root / f"{name}-{time.time_ns()}.log"
            status.update(phase="execute", command=command, log=str(log_path))
            publish_stage_status(root, status)
            print(json.dumps({"stage": name, "status": "running", "log": str(log_path)}), flush=True)
            with log_path.open("x") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False, env=child_env)
            status["returncode"] = result.returncode
            if result.returncode:
                status.update(status="partial", finished_at_unix=time.time(), driver_returncode=result.returncode)
                publish_stage_status(root, status)
                return result.returncode
            status["phase"] = "verify"
            publish_stage_status(root, status)
            verify_stage(output, name)
            status["phase"] = "inventory"
            publish_stage_status(root, status)
            status["artifacts"] = stage_inventory(output, name)
            status.update(status="complete", phase="complete", finished_at_unix=time.time())
            publish_stage_status(root, status)
        except Exception as exc:  # noqa: BLE001 - persist every failed stage boundary, then stop
            status.update(status="partial", driver_returncode=2, finished_at_unix=time.time(),
                          error_type=type(exc).__name__, error=scrub_secrets(str(exc)))
            publish_stage_status(root, status)
            print(json.dumps({key: status[key] for key in
                              ("stage", "status", "phase", "error_type", "error")}), flush=True)
            return 2
    write_json(root / "status.json", {"status": "complete", "plan_sha256": identity["sha256"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
