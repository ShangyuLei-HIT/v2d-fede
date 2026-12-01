#!/usr/bin/env python3
"""Unscored, model-free native checks through the actual frozen CaP workflow.

This exercises the tote factory, full-information task/provider binding,
same-thread continuation, RGB-D segmentation and synchronized native commands.
It never claims to complete an exchange, publish a skill, or score a campaign.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from tools.fede.focused_full_workflow import WorkflowCampaign, reference
from fede.eal.skill_seed import load_skill_context
from fede.eal.research_campaign import _materialized
from fede.rsi.round_archive import write_once
from fede.eal.timing import configure_timing

SOURCE = """def policy(api, memory, public_task):
    before = api.observe()
    state = get_robot_state()
    targets = {}
    for arm in ('left', 'right'):
        solved = api.solve_ik(state['arms'][arm]['end_effector_pose'], arm=arm)
        if not solved['ok']:
            raise ValueError('native tote source IK failed at its measured pose')
        targets[arm] = solved['joint_positions']
    for identity in before['world_fact']['tote_exchange']['bins']:
        localized = api.localize_object(identity, source='world_fact', target_frame='world')
        if not localized['ok']:
            raise ValueError('native tote pose unavailable')
        break
    segmented = api.segment_text('head', 'box')
    memory['visible_masks'] = len(segmented['masks'])
    if segmented['masks']:
        cloud = api.mask_to_point_cloud(segmented['masks'][0], 'head', 'world')
        memory['measured_points'] = len(cloud['points'])
    memory['segmentation_backend'] = segmented['backend']
    plan = api.plan_synchronized_motion(targets)
    if not plan['ok']:
        raise ValueError('native synchronized plan failed')
    executed = api.execute_trajectory(plan['trajectory'])
    if not executed['ok']:
        raise ValueError('native synchronized command failed')
    api.set_grippers({'left': 1.0, 'right': 1.0})
    api.mark('native_tote_interface_preflight')
    api.command({'hold_ticks': 4})
    after = api.observe()
    memory['resumed_after_native_commands'] = after['physics_tick'] > before['physics_tick']
    memory['native_ticks_advanced'] = after['physics_tick'] - before['physics_tick']
"""


def read(path): return json.loads(Path(path).read_text())


def execute(campaign, output, *, reuse_g1_root=None):
    campaign, output = Path(campaign).resolve(), Path(output).resolve()
    if not output.is_relative_to((ROOT / "runs/test").resolve()):
        raise ValueError("native interface checks must remain under runs/test")
    if output.exists(): raise FileExistsError("native interface intent already exists; never replay")
    manifest = read(campaign / "execution_tree.json")
    if Path(manifest["tree"]).resolve() != ROOT.resolve():
        raise ValueError("execute from the selected frozen execution tree")
    for name, expected in manifest["copied_files"].items():
        if reference(ROOT / name)["sha256"] != expected:
            raise ValueError("frozen native interface source changed: " + name)
    output.mkdir(parents=True)
    private = output / "workflow"
    private.mkdir()
    for name in ("focused_plan.json", "source_plan.json", "boundary_pin.json", "materialized_deployments.json"):
        shutil.copy2(campaign / name, private / name)
    write_once(output / "intent.json", {"campaign": str(campaign), "source": SOURCE,
        "purpose": "native_interface_preflight", "model_calls_permitted": 0,
        "contributes_to_campaign_success": False, "automatic_replay": False})
    recorder = configure_timing(output / "timing", context={"purpose": "tote_native_interface_preflight"})
    try:
        from tools.fede.run_eal_two_model_campaign import _install_pyarrow_overlay
        _install_pyarrow_overlay(output)
        owner = WorkflowCampaign(private)
        owner.prepare_round(0, owner.focused["episodes"], disable_repairs_for_preflight=True)
        owner.materialized = _materialized(owner.plan, owner.source["materialization"])
        rows = []
        for robot in ("g1_dex3", "pal_tiago_dual"):
            if robot == "g1_dex3" and reuse_g1_root is not None:
                source = Path(reuse_g1_root).resolve()
                old = read(source / "interface_summary.json")
                report = read(source / "native/agent_trial/report.json")
                grade = read(source / "comparison_result.json")
                if (old.get("status") != "passed" or old.get("robot") != robot or old.get("model_calls") != 0
                        or report.get("provider_requests") != 0 or report.get("final_memory", {}).get("resumed_after_native_commands") is not True
                        or grade.get("valid_for_metrics") is not True or grade.get("task_success") is not False):
                    raise ValueError("only a known closed passed G1 interface root can be reused")
                for name,ref in (("native/agent_trial/report.json",old["driver_report"]),("root_seal.json",old["root_seal"])):
                    if reference(source/name) != ref: raise ValueError("reused G1 receipt changed")
                reused = output / robot
                shutil.copytree(source,reused,copy_function=__import__('os').link,symlinks=True)
                row = {**old,"driver_report":reference(reused/"native/agent_trial/report.json"),
                       "root_seal":reference(reused/"root_seal.json"),"reused_physical_root":True,
                       "source_interface_summary":reference(source/"interface_summary.json"),
                       "new_native_actions_executed":0}
                write_once(reused / "reuse_receipt.json",row)
                rows.append(row)
                continue
            episode = next(e for e in owner.plan["episodes"] if e["task"] == "tote_exchange"
                and e["robot"] == robot and e["repetition"] == 1 and e["scene_id"] == "tote_exchange_s01")
            task = {**episode, "task_id": episode["episode_id"], "episode_fields": list(episode), "split": "dev"}
            root = output / robot
            result = owner.execute_candidate(task=task,
                program={"instructions": ["Check native interfaces only; no exchange success claim"], "source": SOURCE},
                candidate_id="native_interface_preflight", output=root, purpose="native_interface_preflight",
                seed=episode["execution_seed"], library_snapshot=[],
                seed_skill_context=load_skill_context(task="tote_exchange", robot=robot))
            report = read(root / "native/agent_trial/report.json")
            comparison = result["comparison_result"]
            if (report["provider_requests"] != 0 or report["final_memory"].get("resumed_after_native_commands") is not True
                    or comparison["task_success"] is not False or comparison["valid_for_metrics"] is not True):
                raise ValueError("native tote interface did not complete the model-free, unscored command check")
            rows.append({"robot": robot, "status": "passed", "model_calls": 0,
                "native_ticks_advanced": report["final_memory"]["native_ticks_advanced"],
                "visible_masks": report["final_memory"]["visible_masks"],
                "driver_report": reference(root / "native/agent_trial/report.json"),
                "root_seal": reference(root / "root_seal.json"), "contributes_to_campaign_success": False})
            write_once(root / "interface_summary.json", rows[-1])
        summary = {"status": "passed", "robots": rows, "model_calls": 0,
            "contributes_to_campaign_success": False, "exchange_success_claimed": False}
        write_once(output / "summary.json", summary)
        return summary
    finally:
        recorder.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--reuse-g1-root", type=Path)
    args = parser.parse_args(argv)
    if not args.execute:
        print(json.dumps({"status": "not_executed", "requires": "--execute", "model_calls": 0})); return 0
    print(json.dumps(execute(args.campaign, args.output, reuse_g1_root=args.reuse_g1_root)))
    return 0


if __name__ == "__main__": raise SystemExit(main())
