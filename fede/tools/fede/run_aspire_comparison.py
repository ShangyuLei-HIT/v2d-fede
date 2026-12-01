#!/usr/bin/env python3
"""Run and report the frozen 25 + 2 ASPIRE/DeepSeek matched benchmark port."""
from __future__ import annotations

import argparse
import asyncio
import copy
import fcntl
import html
import json
import os
import sqlite3
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for entry in (ROOT, ROOT / "src"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from tools.fede.aspire_common import (
    ASPIRE_ROOT, digest_file, ensure_key, read_json, validate_output, write_json,
)
from fede.evaluation.campaign import CampaignRunner, fingerprint, read_receipt
from fede.evaluation.stats import mcnemar_exact, paired_cluster_bootstrap
from fede.providers.base import scrub_secrets

DEFAULT_OUTPUT = ROOT / "runs/fede/aspire_deepseek_matched_5x5_2x1_20261023"
REPORT_LOCK = threading.RLock()
RECEIPT_CACHE = {}


def short_rows(output):
    directory = Path(output) / "robotwin"
    database = directory / "campaign.sqlite"
    if not database.exists():
        return []
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as db:
        receipts = [row[0] for row in db.execute("SELECT receipt FROM cells WHERE receipt IS NOT NULL")]
    rows = []
    for receipt in receipts:
        key = (str(directory), receipt)
        if key not in RECEIPT_CACHE:
            RECEIPT_CACHE[key] = read_receipt(directory, receipt)
        rows.append(RECEIPT_CACHE[key])
    return rows


def assessed(row):
    return (row.get("status") == "valid" and row.get("execution_complete") is not False
            and not any(item.get("status") == "infra_error" for item in row.get("attempts", [])))


def _build_report(output, protocol):
    output = Path(output)
    baseline = read_json(output / "paired_baseline.json", {})
    original = {(row["task"], row["seed"]): row for row in baseline.get("short_episodes", [])}
    observed = {(row["task"], row["seed"]): row for row in short_rows(output)}
    pairs, table, per_task = {}, [], []
    for task in protocol["selection"]["short_task_ids"]:
        task_rows = []
        for seed in protocol["selection"]["short_seeds"]:
            key = (task, seed)
            old, new = original[key], observed.get(key)
            paired_valid = bool(new and assessed(new) and old.get("valid")
                                and old.get("execution_complete") is not False
                                and not old.get("infra_affected"))
            if paired_valid:
                pairs.setdefault(task, []).append((float(old["ultimate_success"]), float(new["success"])))
            item = {"task": task, "seed": seed,
                    "baseline_success": old["ultimate_success"],
                    "baseline_initial_success": old["initial_success"],
                    "baseline_infra_affected": old.get("infra_affected", False),
                    "aspire_status": new.get("status") if new else "pending",
                    "aspire_success": bool(new.get("success")) if new else None,
                    "aspire_initial_success": bool(new.get("initial_success")) if new else None,
                    "aspire_assessed": assessed(new) if new else False,
                    "aspire_attempts": len(new.get("attempts", [])) if new else 0,
                    "paired_valid": paired_valid,
                    "media_status": (new.get("quality_media") or {}).get("status") if new else None}
            table.append(item)
            task_rows.append(item)
        per_task.append({"task": task, "planned": len(task_rows),
                         "observed": sum(row["aspire_status"] != "pending" for row in task_rows),
                         "baseline_success": sum(row["baseline_success"] for row in task_rows),
                         "aspire_success": sum(row["aspire_success"] is True for row in task_rows),
                         "aspire_assessed": sum(row["aspire_assessed"] for row in task_rows)})
    long_summary = read_json(output / "logistics/summary.json", {})
    planned = int(protocol["selection"]["short_episodes"])
    successes = sum(bool(row.get("success")) for row in observed.values())
    long_planned = int(protocol["selection"]["long_episodes"])
    long_finished = int(long_summary.get("finished_episodes", 0))
    complete = len(observed) == planned and long_finished == long_planned
    valid_pairs = [pair for values in pairs.values() for pair in values]
    failure_types = Counter()
    attempt_failure_types = Counter()
    for row in observed.values():
        if not row.get("success"):
            failure_types[(row.get("failure") or {}).get("type") or row.get("status", "unknown")] += 1
        for attempt in row.get("attempts", []):
            if not attempt.get("success"):
                attempt_failure_types[(attempt.get("failure") or {}).get("type")
                                      or attempt.get("status", "unknown")] += 1
    report = {"schema": "fede.aspire.matched_comparison.v1", "updated_at_unix": time.time(),
              "status": "complete" if complete else "running", "collection_done": complete,
              "treatment": protocol["treatment"],
              "short": {"planned": planned, "observed": len(observed),
                        "pending": planned - len(observed), "successful": successes,
                        "initial_successful": sum(bool(row.get("initial_success")) for row in observed.values()),
                        "assessed": sum(assessed(row) for row in observed.values()),
                        "confirmed_success_per_planned": successes / planned,
                        "baseline": baseline.get("short_summary", {}), "per_task": per_task,
                        "failure_types": dict(failure_types),
                        "attempt_failure_types": dict(attempt_failure_types),
                        "paired_valid_count": len(valid_pairs),
                        "paired_valid_delta": paired_cluster_bootstrap(pairs, samples=10000) if valid_pairs else None,
                        "paired_valid_mcnemar": mcnemar_exact([a for a, _ in valid_pairs],
                                                              [b for _, b in valid_pairs]) if valid_pairs else None,
                        "episodes": table},
              "long": {"planned": long_planned, "finished": long_finished,
                       "successful": long_summary.get("successful_episodes", 0),
                       "baseline": baseline.get("long_summary", {}),
                       "episodes": long_summary.get("episodes", [])},
              "limitations": protocol["treatment"].get("required_disclosures", []),
              "attribution_limit": protocol["reporting"]["attribution_limit"]}
    write_json(output / "comparison.json", report)
    lines = ["# ASPIRE / DeepSeek matched comparison", "",
             f"Status: {report['status']}. Short episodes: {len(observed)}/{planned}; "
             f"long episodes: {long_finished}/{long_planned}.", "",
             "The treatment uses upstream ASPIRE ProgramExecutor and iterative debugging with custom "
             "RoboTwin/G1 benchmark adapters. It is a matched budget port, not the full upstream "
             "training and held-out evaluation campaign.", "",
             "| Original task | Baseline success | ASPIRE confirmed success | Collected | Assessed |",
             "|---|---:|---:|---:|---:|"]
    for row in per_task:
        lines.append(f"| {row['task']} | {row['baseline_success']}/5 | {row['aspire_success']}/5 | "
                     f"{row['observed']}/5 | {row['aspire_assessed']}/5 |")
    lines.extend(["", f"Short baseline: {baseline.get('short_summary', {}).get('ultimate_success', 0)}/{planned}. "
                  f"ASPIRE confirmed: {successes}/{planned}; {planned-len(observed)} pending. "
                  "Infrastructure-incomplete episodes are recorded separately and are not treated as observed policy failures.",
                  "", f"Long baseline: 0/{long_planned}. ASPIRE: "
                  f"{long_summary.get('successful_episodes', 0)}/{long_planned}; "
                  f"{long_planned-long_finished} pending.", "",
                  str(protocol["reporting"]["attribution_limit"])])
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    tr = "".join("<tr>" + "".join(f"<td>{html.escape(str(row[k]))}</td>" for k in
                  ("task", "planned", "observed", "baseline_success", "aspire_success", "aspire_assessed"))
                  + "</tr>" for row in per_task)
    document = ("<!doctype html><html lang='zh'><meta charset='utf-8'><meta http-equiv='refresh' content='60'>"
                "<title>ASPIRE matched comparison</title><style>body{font:16px system-ui;max-width:1080px;"
                "margin:40px auto;padding:0 24px;color:#182630;background:#f8fafb}table{border-collapse:collapse;"
                "width:100%;background:white}th,td{padding:12px;border:1px solid #d7e0e5;text-align:left}"
                "pre{white-space:pre-wrap;line-height:1.6}</style><h1>ASPIRE × DeepSeek 对照实验</h1>"
                f"<p>状态：{report['status']} · 普通任务 {len(observed)}/{planned} · "
                f"长程任务 {long_finished}/{long_planned}</p>"
                "<p>上游 ASPIRE 执行器与调试流程 + 原任务环境适配；种子、场景、预算和评分沿用原实验。</p>"
                "<table><tr><th>原任务</th><th>计划</th><th>完成</th><th>原 Harness 成功</th>"
                f"<th>ASPIRE 成功</th><th>完整有效</th></tr>{tr}</table>"
                f"<pre>{html.escape(chr(10).join(lines[1:]))}</pre>"
                "<p><a href='protocol.json'>冻结协议</a> · <a href='comparison.json'>结构化结果</a> · "
                "<a href='paired_baseline.json'>逐条基线</a></p></html>")
    (output / "comparison.html").write_text(document)
    return report


def build_report(output, protocol):
    with REPORT_LOCK:
        return _build_report(output, protocol)


def freeze_implementation(output, protocol):
    manifest_path = output / "implementation_manifest.json"
    sources = [ROOT / "tools/fede" / name for name in (
        "aspire_common.py", "run_aspire_comparison.py", "aspire_robotwin.py",
        "aspire_robotwin_worker.py", "aspire_logistics.py")]
    sources.extend(ASPIRE_ROOT / name for name in (
        "src/cap_harness/runtime.py", "src/cap_harness/registry.py", "src/cap_harness/contracts.py"))
    for relative, expected in protocol["aspire"]["upstream_prompt_skill_and_executor_files"].items():
        path = ASPIRE_ROOT / relative
        if digest_file(path) != expected:
            raise ValueError(f"Upstream ASPIRE source changed since cohort freeze: {relative}")
        sources.append(path)
    hashes = {str(path): digest_file(path) for path in sources}
    seal = {"schema": "fede.aspire.implementation.v1", "protocol_sha256": fingerprint(protocol),
            "files": hashes}
    if manifest_path.exists():
        prior = read_json(manifest_path)
        if prior != seal:
            raise ValueError("Frozen ASPIRE implementation/protocol changed; preserve this run and use a new campaign")
        return
    for path, digest in hashes.items():
        target = output / "implementation_snapshot" / digest.split(":", 1)[1]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(Path(path).read_bytes())
    write_json(manifest_path, seal)


async def run_short(output, protocol, *, resume=False, smoke=False):
    from tools.fede.aspire_robotwin import AspireRobotwinExecutor
    from fede.export.quality_media import export_cell_media
    config = copy.deepcopy(protocol["short"]["original_execution_configuration"])
    cells = [copy.deepcopy(cell) for cell in protocol["short"]["episode_cells"] if cell["group"] == "B_prime"]
    if smoke:
        cells = cells[:1]
    paired = read_json(output / "paired_baseline.json")
    baseline = {(row["task"], row["seed"]): row for row in paired["short_episodes"]}
    executor = AspireRobotwinExecutor(config, output=output / "robotwin")
    try:
        with CampaignRunner(output / "robotwin", cells,
                            frozen={"aspire_protocol_sha256": fingerprint(protocol),
                                    "implementation": read_json(output / "implementation_manifest.json")},
                            resume=resume and (output / "robotwin/plan.json").exists()) as runner:
            async def execute(cell, directory):
                paired_row = baseline[(cell["task"], cell["seed"])]
                cell["expert_valid"] = paired_row["expert_valid"]
                cell["expected_setup_digest"] = paired_row.get("initial_setup_digest")
                write_json(output / "short_status.json", {"status": "running", "pid": os.getpid(),
                           "task": cell["task"], "seed": cell["seed"], "phase": "execute"})
                row = await executor.execute_cell(cell, directory)
                if protocol["short"]["original_media_required"]:
                    try:
                        row["quality_media"] = await export_cell_media(executor, cell, row, directory / "quality_media")
                    except Exception as error:
                        row["quality_media"] = {"status": "error", "reason": scrub_secrets(str(error))}
                        write_json(directory / "quality_media_error.json", row["quality_media"])
                print(json.dumps({"task": cell["task"], "seed": cell["seed"],
                                  "success": row.get("success"), "status": row.get("status")}), flush=True)
                return row
            concurrency = sum(int(slot.get("workers", 1)) if isinstance(slot, dict) else 1
                              for slot in config["backend"].get("gpu_slots", [{"workers": 1}]))
            await runner.run(execute, concurrency=concurrency)
        write_json(output / "short_status.json", {"status": "complete", "pid": os.getpid(),
                                                   "observed": len(short_rows(output))})
    finally:
        executor.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--short-only", action="store_true")
    parser.add_argument("--long-only", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    output = validate_output(args.output, test=args.test)
    protocol = read_json(args.protocol or output / "protocol.json")
    if not protocol:
        raise ValueError("A frozen protocol is required")
    if args.smoke and not args.test:
        parser.error("--smoke requires --test")
    if args.short_only and args.long_only:
        parser.error("Choose at most one phase")
    if args.report_only:
        report = build_report(output, protocol)
        print(json.dumps({"status": report["status"], "short_observed": report["short"]["observed"],
                          "long_finished": report["long"]["finished"]}), flush=True)
        return 0
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".driver.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_key()
        freeze_implementation(output, protocol)
        started = time.time()
        write_json(output / "status.json", {"status": "running", "pid": os.getpid(),
                   "started_at_unix": started, "expected_episodes": 27, "phase": "starting"})
        build_report(output, protocol)
        stop_reporting = threading.Event()

        def refresh_report():
            while not stop_reporting.wait(30):
                try:
                    build_report(output, protocol)
                except Exception as error:
                    write_json(output / "report_error.json", {"error": scrub_secrets(str(error)),
                                                               "updated_at_unix": time.time()})

        reporter = threading.Thread(target=refresh_report, name="aspire-report", daemon=True)
        reporter.start()
        try:
            if not args.long_only:
                write_json(output / "status.json", {"status": "running", "pid": os.getpid(), "phase": "robotwin"})
                asyncio.run(run_short(output, protocol, resume=args.resume, smoke=args.smoke))
                build_report(output, protocol)
            if not args.short_only and not args.smoke:
                from tools.fede.aspire_logistics import run_campaign
                write_json(output / "status.json", {"status": "running", "pid": os.getpid(), "phase": "logistics"})
                run_campaign(output / "logistics", protocol, resume=args.resume, test=args.test)
            report = build_report(output, protocol)
            write_json(output / "status.json", {"status": "complete" if report["collection_done"] else "partial",
                       "pid": os.getpid(), "finished_at_unix": time.time(), "collection_done": report["collection_done"]})
        except BaseException as error:
            write_json(output / "status.json", {"status": "interrupted", "pid": os.getpid(),
                       "error": scrub_secrets(f"{type(error).__name__}: {error}"), "updated_at_unix": time.time()})
            build_report(output, protocol)
            raise
        finally:
            stop_reporting.set()
            reporter.join(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
