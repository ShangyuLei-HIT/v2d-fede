#!/usr/bin/env python3
"""Compare recording profiles with short native controller holds, never task scores.

The default only prepares reviewable inputs. --execute runs four new native
roots from the selected frozen execution tree. No model calls or old-root replay
are permitted; this diagnostic does not replace the full workflow campaign.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.eal.comparison import deployment_work_order, validate_plan
from fede.eal.native_certification import _attempt, _sorting_result
from fede.eal.native_history_stream import bounded_alignment
from fede.eal.scenes.contracts import file_sha256
from fede.eal.scenes.generator import load_scene, write_new_json
from fede.eal.scenes.native import run_native_attempt, source_versions
from fede.eal.sorting_actuators import validate_drive_result
from fede.eal.sorting_replay import controller_reconstruction_plan

ROBOTS = ("g1_dex3", "pal_tiago_dual")
PROFILES = {"baseline": ("streaming_zstd_v3", "jsonl"),
            "compact": ("streaming_zstd_all_v5", "zstd_rows_v1")}
JOURNAL_POLICY = {"mode": "periodic_fsync", "durable_interval_s": .5,
                  "max_pending_records": 512, "max_pending_bytes": 4 * 1024 * 1024}
PROGRAM = """def run(api):
    state = api.get_robot_state()
    if len(state['arms']) != 2:
        raise ValueError('native dual-arm state missing')
    for arm in ('left', 'right'):
        measured = state['arms'][arm]
        if len(measured['joint_positions']) != 7:
            raise ValueError('native seven-joint readback missing')
        solved = api.solve_ik(measured['end_effector_pose'], arm=arm)
        if not solved['ok']:
            raise ValueError('source IK could not reproduce its measured FK')
        planned = api.plan_motion(solved['joint_positions'], arm=arm)
        if not planned['ok']:
            raise ValueError('native current-state planning failed')
    localized = api.localize_object('parcel_020', source='world_fact', target_frame='world')
    if not localized['ok']:
        raise ValueError('native localization unavailable')
    api.command({'seconds': 0.2, 'base_velocity': [0.0, 0.0, 0.0]})
"""


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    return {"path": str(Path(path).resolve()), "sha256": file_sha256(path)}


def prepare(campaign, output):
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    allowed = Path("/workspace/fede/runs/test").resolve()
    if not output.is_relative_to(allowed):
        raise ValueError("recording preflight output must be under runs/test")
    if output.exists():
        raise FileExistsError("recording preflight requires a new output directory")
    plan = validate_plan(read(campaign / "source_plan.json"))
    focused = read(campaign / "focused_plan.json")
    materialized = read(campaign / "materialized_deployments.json")
    scenes = {row["scene_id"]: row for row in plan["scenes"]}
    deployments = {row["deployment_id"]: row for row in plan["deployments"]}
    jobs = []
    for robot in ROBOTS:
        selected = [row for row in focused["episodes"]
                    if row["task"] == "logistics_sorting" and row["robot"] == robot and row["agent"] == "cap"]
        if len(selected) != 1:
            raise ValueError("preflight requires exactly one focused CaP slot per robot")
        episode = selected[0]
        deployment = deployments[episode["deployment_id"]]
        entry = materialized[episode["deployment_id"]]
        manifest = Path(entry["scene_manifest"])
        scene = load_scene(manifest)
        if (file_sha256(manifest) != entry["scene_manifest_sha256"]
                or scene["embodiment"]["id"] != robot
                or scene["scene_content_hash"] != entry["scene_content_hash"]
                or deployment["budget"]["physics_hz"] != 1000):
            raise ValueError("preflight materialized scene/robot/physics clock differs")
        for label, (history, journal) in PROFILES.items():
            jobs.append({"job_id": robot + "__" + label, "robot": robot, "profile": label,
                "scene_manifest": str(manifest.resolve()), "scene_ref": ref(manifest),
                "episode": episode, "effective_budget": deployment["budget"],
                "budget_hash": episode["budget_hash"],
                "work_order": deployment_work_order(scenes[episode["scene_id"]], deployment),
                "sorting_history": history, "sorting_journal_codec": journal,
                "expected_native_actions": 200})
    output.mkdir(parents=True, exist_ok=False)
    (output / "hold_program.py").write_text(PROGRAM)
    prepared = {"schema": "fede.compact_recording_preflight.v1", "campaign": str(campaign),
        "output": str(output), "jobs": jobs, "program": ref(output / "hold_program.py"),
        "source_refs": [ref(campaign / name) for name in (
            "source_plan.json", "focused_plan.json", "materialized_deployments.json", "execution_tree.json")],
        "model_calls": 0, "contributes_to_campaign_success": False,
        "native_t1_certified": False, "automatic_request_replay": False}
    write_new_json(output / "preflight_plan.json", prepared)
    return prepared


def verify_prepared(prepared):
    for item in [*prepared["source_refs"], prepared["program"],
                 *(job["scene_ref"] for job in prepared["jobs"])]:
        if ref(item["path"]) != item:
            raise ValueError("preflight input changed: " + item["path"])
    frozen = read(Path(prepared["campaign"]) / "execution_tree.json")
    if Path(frozen["tree"]).resolve() != ROOT.resolve():
        raise ValueError("execute preflight from its campaign's frozen execution tree")
    for relative, digest in frozen["copied_files"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT.resolve()) or file_sha256(path) != digest:
            raise ValueError("frozen preflight source changed: " + relative)


def summarize_native(job, result, native, elapsed):
    if (result.get("status") != "valid" or not result.get("bundle")
            or result.get("native_execution_verification_status") != "passed"):
        raise ValueError("native recording preflight did not produce a valid sealed attempt")
    attempt = _attempt(result["bundle"])
    logical = _sorting_result(attempt)
    bounded_alignment(logical["actions"], observations=logical["observations"], events=logical["events"])
    mode = validate_drive_result(logical)
    units = list(controller_reconstruction_plan(logical["native_edges"]))
    count = len(logical["actions"])
    if (count != job["expected_native_actions"] or len(logical["native_edges"]) != count
            or len(logical["observations"]) != count + 1 or logical.get("uncertain_tail")
            or logical.get("task_success") is not False):
        raise ValueError("native hold counts/completion differ from the diagnostic contract")
    from fede.eal.adapters.base import action_digest
    if action_digest(logical["actions"]) != logical["action_digest"]:
        raise ValueError("decoded motor actions differ from the sealed action digest")
    metadata = read(attempt / "execution_result.json")
    paths = {native / "native_edges.jsonl"}
    for descriptor in metadata["sorting_history"]["streams"].values():
        for name in ("path", "index_path"):
            if name in descriptor:
                paths.add(attempt / descriptor[name])
    start = read(native / "budget_policy_start.json")
    end = read(native / "budget_policy_end.json")
    return {"job_id": job["job_id"], "robot": job["robot"], "profile": job["profile"],
        "status": "passed_recording_preflight", "native_action_count": count,
        "observation_count": len(logical["observations"]), "controller_units": len(units),
        "control_mode": mode, "action_digest": logical["action_digest"],
        "recording_bytes": sum(path.stat().st_size for path in paths),
        "recording_bytes_scope": "raw_journal_and_sealed_history_streams_and_indices; excludes_media_and_metadata",
        "elapsed_total_seconds": elapsed, "setup_wall_seconds": start["setup_wall_seconds"],
        "policy_wall_seconds": end["policy_wall_seconds"],
        "native_result": ref(native / "result.json"), "sealed_execution": ref(attempt / "execution_result.json"),
        "native_task_success": False, "contributes_to_campaign_success": False, "native_t1_certified": False}


def execute(prepared, *, runner=run_native_attempt):
    verify_prepared(prepared)
    output, campaign = Path(prepared["output"]), Path(prepared["campaign"])
    with (campaign / ".native_full_workflow.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((output / job["job_id"]).exists() for job in prepared["jobs"]):
            raise ValueError("preflight intent already exists; automatic replay is forbidden")
        rows = []
        for job in prepared["jobs"]:
            verify_prepared(prepared)
            directory = output / job["job_id"]
            directory.mkdir()
            versions = source_versions("logistics_sorting", job["scene_manifest"])
            write_new_json(directory / "intent.json", {**job, "expected_versions": versions,
                "contributes_to_campaign_success": False, "automatic_replay": False})
            started = time.monotonic()
            result = runner(job["scene_manifest"], directory / "native",
                cap_program=prepared["program"]["path"], cap_generate=False,
                agent_profile="offline_data_engine", expected_versions=versions,
                effective_budget=job["effective_budget"], budget_hash=job["budget_hash"],
                work_order=job["work_order"], journal_policy=JOURNAL_POLICY,
                sorting_history=job["sorting_history"], sorting_journal_codec=job["sorting_journal_codec"],
                episode_context={"episode_id": "recording_preflight__" + job["job_id"],
                    "execution_seed": job["episode"]["execution_seed"], "split": "dev", "repetition": 0},
                timing_context={"purpose": "recording_preflight", "robot": job["robot"],
                    "candidate_id": job["profile"], "task_id": "logistics_sorting"})
            row = summarize_native(job, result, directory / "native", time.monotonic() - started)
            write_new_json(directory / "summary.json", row)
            rows.append(row)
        comparisons = []
        for robot in ROBOTS:
            baseline, compact = [row for row in rows if row["robot"] == robot]
            comparisons.append({"robot": robot, "counts_equal": baseline["native_action_count"] == compact["native_action_count"],
                "motor_action_digest_equal": baseline["action_digest"] == compact["action_digest"],
                "recording_byte_ratio_compact_over_baseline": compact["recording_bytes"] / baseline["recording_bytes"],
                "policy_speedup": baseline["policy_wall_seconds"] / compact["policy_wall_seconds"],
                "note": "Independent native roots may differ numerically; exact codec equivalence is tested separately on identical captured input."})
        summary = {"status": "passed", "runs": rows, "comparisons": comparisons,
            "contributes_to_campaign_success": False, "native_t1_certified": False}
        write_new_json(output / "summary.json", summary)
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    prepared_path = args.output / "preflight_plan.json"
    prepared = read(prepared_path) if args.execute and prepared_path.exists() else prepare(args.campaign, args.output)
    if Path(prepared["campaign"]).resolve() != args.campaign.resolve() or Path(prepared["output"]).resolve() != args.output.resolve():
        raise ValueError("prepared preflight belongs to a different campaign/output")
    result = execute(prepared) if args.execute else {"status": "prepared_not_executed", "jobs": len(prepared["jobs"])}
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
