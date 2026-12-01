#!/usr/bin/env python3
"""One operational handoff: successful native preflight -> frozen workflow.

No candidate replay, Agent mutation, source edits, or model calls. A failed or
unknown preflight stops the handoff. This supervisor may live outside the
frozen execution tree because it only validates receipts and invokes its
existing, source-verifying detached launcher once.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import time


def read(path): return json.loads(Path(path).read_text())


def write_once(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write("\n")


def live(identity):
    try:
        fields = Path(f"/proc/{identity['pid']}/stat").read_text().rsplit(")", 1)[1].split()
        return (fields[0] != "Z" and int(fields[19]) == identity["start_ticks"]
            and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == identity["boot_id"])
    except FileNotFoundError: return False


def validate_summary(summary):
    if summary.get("status") != "passed" or summary.get("contributes_to_campaign_success") is not False:
        raise ValueError("native recording preflight is not passed and unscored")
    rows = summary.get("runs", [])
    expected = {(robot, profile) for robot in ("g1_dex3", "pal_tiago_dual") for profile in ("baseline", "compact")}
    if len(rows) != 4 or {(r["robot"], r["profile"]) for r in rows} != expected:
        raise ValueError("missing or duplicate native preflight roots")
    for row in rows:
        if (row.get("status") != "passed_recording_preflight" or row.get("native_action_count") != 200
                or row.get("observation_count") != 201 or row.get("native_task_success") is not False):
            raise ValueError("native hold evidence differs from the preflight contract")
        for name in ("native_result", "sealed_execution"):
            ref = row[name]; data = Path(ref["path"]).read_bytes()
            if "sha256:" + hashlib.sha256(data).hexdigest() != ref["sha256"]:
                raise ValueError("native preflight evidence changed")
    for robot in ("g1_dex3", "pal_tiago_dual"):
        baseline = next(r for r in rows if r["robot"] == robot and r["profile"] == "baseline")
        candidate = next(r for r in rows if r["robot"] == robot and r["profile"] == "compact")
        if baseline["action_digest"] != candidate["action_digest"]:
            raise ValueError("recording profiles changed the motor action digest")
        if candidate["recording_bytes"] > .4 * baseline["recording_bytes"]:
            raise ValueError("recording reduction did not meet the 60% gate")
        # Single short-run timing is noisy. This is a non-regression gate,
        # never a claim of a statistically significant throughput improvement.
        # Journal/history selection takes effect after setup. Report cold-start
        # totals intact, but do not attribute its unrelated JIT/physics settling
        # variation to a codec that has not started capturing yet.
        baseline_after_setup = baseline["elapsed_total_seconds"] - baseline["setup_wall_seconds"]
        candidate_after_setup = candidate["elapsed_total_seconds"] - candidate["setup_wall_seconds"]
        if min(baseline_after_setup,candidate_after_setup) <= 0:
            raise ValueError("native preflight setup exceeds its total duration")
        if (candidate["policy_wall_seconds"] > 1.05 * baseline["policy_wall_seconds"]
                or candidate_after_setup > 1.05 * baseline_after_setup):
            raise ValueError("new recording failed the 5% timing non-regression gate")
    return {"status": "passed", "recording_reduction_minimum": .6,
        "timing_non_regression_tolerance": .05, "end_to_end_speedup_claimed": False}


def preserve_evidence(preflight, campaign, *, label="recording"):
    """Selected qualification evidence must survive disposal of runs/test."""
    destination = campaign / (label + "_qualification_evidence")
    # Both directories are in Public. Hard links preserve exact complete bytes
    # without another data copy; never delete or rewrite diagnostic originals.
    shutil.copytree(preflight, destination, copy_function=os.link, symlinks=True)
    checks = []
    for name in ("summary.json", "preflight_plan.json", "hold_program.py", "intent.json"):
        a, b = preflight / name, destination / name
        if not a.exists(): continue
        if a.read_bytes() != b.read_bytes(): raise ValueError("qualification preservation changed bytes")
        checks.append({"path": str(b), "sha256": "sha256:" + hashlib.sha256(b.read_bytes()).hexdigest()})
    write_once(campaign / (label + "_qualification_preservation.json"), {
        "source": str(preflight), "destination": str(destination), "method": "complete_tree_hardlinks",
        "checks": checks, "originals_deleted": False, "contributes_to_success_rate": False})
    return str(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--preflight-owner", type=Path, required=True)
    parser.add_argument("--tote-smoke", type=Path)
    parser.add_argument("--qualification-parent", type=Path)
    parser.add_argument("--handoff-name", default="post_preflight_handoff")
    args = parser.parse_args(argv)
    campaign, preflight = args.campaign.resolve(), args.preflight.resolve()
    if not campaign.is_relative_to(Path("/workspace")):
        raise ValueError("formal workflow must remain in Public")
    if not args.handoff_name.replace("_", "").isalnum(): raise ValueError("unsafe handoff name")
    control = campaign / args.handoff_name; control.mkdir(exist_ok=True)
    with (control / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner = read(args.preflight_owner)
        write_once(control / "intent.json", {"preflight": str(preflight), "owner": owner,
            "campaign": str(campaign), "automatic_replay": False, "unix": time.time()})
        while live(owner): time.sleep(5)
        try:
            summary = read(preflight / "summary.json")
            gate = validate_summary(summary)
            if args.qualification_parent is not None:
                from tools.fede.qualification_compatibility import validate
                compatibility = validate(args.qualification_parent, campaign)
                write_once(control / "qualification_compatibility.json", compatibility)
                gate["qualification_parent"] = compatibility["parent_campaign"]
            if args.tote_smoke is not None:
                tote = read(args.tote_smoke / "summary.json")
                if (tote.get("status") != "passed" or tote.get("model_calls") != 0
                        or tote.get("exchange_success_claimed") is not False
                        or len(tote.get("robots", [])) != 2
                        or {r["robot"] for r in tote["robots"]} != {"g1_dex3", "pal_tiago_dual"}
                        or any(r.get("status") != "passed" or r.get("native_ticks_advanced", 0) <= 0 for r in tote["robots"])):
                    raise ValueError("native tote full-workflow interface checks did not pass")
                for row in tote["robots"]:
                    for key in ("driver_report", "root_seal"):
                        ref = row[key]
                        if "sha256:" + hashlib.sha256(Path(ref["path"]).read_bytes()).hexdigest() != ref["sha256"]:
                            raise ValueError("native tote interface evidence changed")
                gate["tote_interface_evidence"] = preserve_evidence(args.tote_smoke.resolve(), campaign, label="tote_interface")
            gate["preserved_evidence"] = preserve_evidence(preflight, campaign)
            write_once(control / "gate.json", gate)
            tree = campaign / "execution_tree"
            command = [str(tree / ".venv/bin/python"), str(tree / "tools/fede/start_focused_workflow.py"),
                "--output", str(campaign)]
            result = subprocess.run(command, cwd=tree, stdin=subprocess.DEVNULL, check=True,
                env=dict(os.environ, PYTHONPATH=str(tree / "src") + os.pathsep + str(tree)))
            write_once(control / "launched.json", {"status": "launched", "command": command, "unix": time.time()})
        except Exception as error:
            write_once(control / "stopped.json", {"status": "stopped_without_replay", "reason": str(error), "unix": time.time()})
            raise
    return 0


if __name__ == "__main__": raise SystemExit(main())
