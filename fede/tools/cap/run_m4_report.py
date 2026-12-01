#!/usr/bin/env python3
"""Generate a small fake report covering every §10.6 metric."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cap_runtime.report import build_report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/test/cap-m4-final/report.json"))
    args = parser.parse_args()
    episodes = [
        {"status": "valid", "task": "stack", "initial_success": True, "ultimate_success": True, "outcome": "first_success"},
        {"status": "valid", "task": "stack", "initial_success": False, "ultimate_success": True, "outcome": "episode_recovery_success", "recoverable": True, "recovery_attempted": True},
        {"status": "valid", "task": "place", "initial_success": False, "ultimate_success": False, "outcome": "complete_fail", "recoverable": True, "recovery_attempted": True},
    ]
    branches = [
        {"status": "valid", "failure_type": "grasp_miss", "stage": "grasp", "checkpoint_kind": "failure_settled", "depth": 0, "outcome": "success", "sim_seconds": 1.5, "wall_seconds": 2.0, "ticks": 10, "plan_calls": 2},
        {"status": "valid", "failure_type": "timeout", "stage": "place", "checkpoint_kind": "pre_failure_block", "depth": 1, "outcome": "complete_fail", "sim_seconds": 2.5, "wall_seconds": 3.0, "ticks": 20, "plan_calls": 1},
    ]
    report = build_report(episodes, branches, bootstrap_samples=100)
    report["evidence_scope"] = "fake ledger/world; metric contract only"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
