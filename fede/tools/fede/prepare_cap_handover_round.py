#!/usr/bin/env python3
"""Freeze the handover panel shared with repaired full-ASPIRE validation.

Does not start a model turn or simulation. Native reference information/action
restrictions stay upstream; FEDE's offline access is an explicit treatment.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def prepare(output, *, seeds=(101,), parent_agent_revision=None):
    from fede.rsi.program import digest
    from fede.rsi.round_archive import snapshot_agent, write_once
    from tools.fede.aspire_information import OFFLINE_CONTRACT
    from tools.fede.aspire_native_worker import PAPER_COMMIT, ROBOSUITE_COMMIT
    paper = ROOT / "renference/code/ASPIRE-paper"
    source_config = paper / "aspire/sim/env_configs/robosuite/two_arm_handover_multimodel_aspire_traced.yaml"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:8117/metadata", timeout=15) as response:
        segmentation = json.load(response)
    if not segmentation.get("fully_loaded") or segmentation.get("input_session_mode") != "native_single_image_file":
        raise ValueError("the repaired single-image SAM3.1 service is required")
    dependencies = {}
    workspace_sources = []
    for folder in ("src/fede", "src/fede_runtime"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            name = str(path.relative_to(ROOT))
            dependencies["workspace/" + name] = str(path)
            workspace_sources.append(name)
    tool_names = ("run_cap_continuous.py", "run_cap_agent_round.py", "prepare_cap_handover_round.py",
                  "cap_agent_strategy.py", "cap_round_commands.py", "aspire_native_worker.py",
                  "aspire_checkpoint.py", "aspire_information.py", "aspire_service_protocol.py",
                  "aspire_data_engine.py", "aspire_program_edits.py", "aspire_recorder.py",
                  "aspire_actuator_fault.py", "run_cap_release_validation.py")
    for name in tool_names:
        relative = "tools/fede/" + name
        dependencies["workspace/" + relative] = str(ROOT / relative)
        workspace_sources.append(relative)
    paper_names = (
        "aspire/sim/cap/envs/tasks/franka/two_arm_handover.py",
        "aspire/sim/cap/envs/simulators/robosuite_handover.py",
        "aspire/sim/cap/integrations/franka/control_reduced.py",
        "aspire/sim/cap/integrations/franka/control_reduced_skill_library.py",
        "aspire/sim/cap/third_party/robosuite/robosuite/environments/manipulation/two_arm_handover.py",
        "aspire/sim/cap/integrations/robosuite/controllers/config/robots/panda_joint_ctrl.json",
        "aspire/sim/env_configs/robosuite/two_arm_handover_multimodel_aspire_traced.yaml")
    for name in paper_names:
        dependencies["paper/" + name] = str(paper / name)
    for path in sorted((paper / "aspire/sim/.claude/robosuite/fix-loop/skills").glob("*.md")):
        dependencies["paper/" + str(path.relative_to(paper))] = str(path)
    # The selected source hashes and runtime package identities accompany native
    # worker versions/model XML hashes. OS/driver installation stays external.
    interpreter = ROOT / ".venv-aspire-paper/bin/python"
    versions = json.loads(subprocess.check_output([str(interpreter), "-c",
        "import importlib.metadata,json,sys; print(json.dumps({'python':sys.version,'packages':{n:importlib.metadata.version(n) for n in ['numpy','mujoco','scipy','imageio']}}))"], text=True))
    source_hashes = {name: digest(Path(path).read_bytes()) for name, path in dependencies.items()}
    budget = {"session_wall_seconds": 1000., "per_attempt_wall_seconds": 1000.,
              "native_horizon_steps": 5000, "max_provider_calls": 3,
              "generation_timeout_seconds": 600., "finalization_reserve_seconds": 5.,
              "provider_output_ceiling": "advisory; native CLI cannot enforce an exact output cap"}
    cases = [{"case_id": f"handover-seed{seed}", "task": "two_arm_handover",
        "scene_manifest": str(source_config), "scene_manifest_hash": digest(source_config.read_bytes()),
        "scene_seed": seed, "execution_seed": seed, "asset_family": "robosuite:TwoArmHandover:hammer",
        "condition": "FEDE:offline_data_engine:SAM3.1-single-image"} for seed in seeds]
    contracts = {"action_contract": {"API": "FrankaControlApiReducedSkillLibraryBimanualHandover",
                    "source_sha256": source_hashes["paper/aspire/sim/cap/integrations/franka/control_reduced_skill_library.py"],
                    "native_actions_only": True, "horizon_steps": 5000},
        "information_contract": {"role": "offline_data_engine", "text": OFFLINE_CONTRACT},
        "grader": {"source_sha256": source_hashes["paper/aspire/sim/cap/third_party/robosuite/robosuite/environments/manipulation/two_arm_handover.py"], "unchanged": True},
        "runtime": {"paper_commit": PAPER_COMMIT, "robosuite_commit": ROBOSUITE_COMMIT,
                    "packages": versions, "segmentation_metadata_hash": digest(segmentation)},
        "harness": {"source_files": source_hashes}, "budget": budget}
    template = {"task": "two_arm_handover", "backend": "aspire_robosuite", "evidence_mode": "native",
        "model": "gpt-6.1-sol", "reasoning_effort": "medium", "cases": cases,
        "contracts": contracts, "dependencies": dependencies,
        "generation_source_names": [name for name in dependencies if name.startswith("paper/")],
        "generation_context": {"task_intent": "Complete native two-arm hammer handover with exact read-only world facts and physical motor actions.",
                               "starting_program_bank": {}, "memory_snapshot": {},
                               "controller_reuse": "published robot API/geometry; provenance retained"},
        "session_limits": {"max_wall_seconds": 1000., "max_provider_calls": 3,
                           "max_input_tokens": 1_000_000, "max_output_tokens": 100_000},
        "attempt_wall_seconds": 1000., "generation_timeout_seconds": 600.,
        "session_finalize_reserve_seconds": 5., "repetitions": 1, "release_min_successes": len(cases),
        "worker_settings": {"segmentation_service_url": "http://127.0.0.1:8117",
                            "segmentation_metadata_hash": digest(segmentation)}}
    protocol = {"schema": "fede.cap.handover.matched_workload.v1", "task": "two_arm_handover",
        "slot_aggregation": "last_timeout_retry_root", "max_timeout_retries": 1,
        "case_total_wall_seconds": 1000., "native_horizon_steps": 5000, "seeds": list(seeds),
        "model": "gpt-6.1-sol", "reasoning_effort": "medium", "information_role": "offline_data_engine",
        "reference": {"runner": "repaired full ASPIRE", "ensemble": True, "multiturn": True,
                      "image_differencing": True, "sam31_metadata_hash": digest(segmentation),
                      "per_attempt_wall_seconds": 1000, "max_timeout_retries": 1},
        "protocol_delta": ["FEDE reads world facts; the reference retains pinned robot-only boundaries",
                           "FEDE Agent independently generates a native policy per case; reference uses its full ensemble/multiturn harness",
                           "all upstream reference model aliases route to gpt-6.1-sol medium; this is not the paper ensemble model condition"],
        "comparison_panel": "development/seen-panel growth", "scope": "selected handover pilot",
        "pre_registered_promotion_policy": {"minimum_paired_cases": 25, "minimum_net_new_successes": 2,
            "allowed_success_regressions": 0, "maximum_mcnemar_p_value": .05, "scope": "handover development panel"},
        "fixed_initial_resources": {"program_bank": {}, "memory": {}}, "stop_rule": "one bootstrap and native execution per attempt; only external case/native timeout permits the original single retry"}
    agent = snapshot_agent(output, ROOT, workspace_sources, {
        "model": template["model"], "reasoning_effort": "medium", "agent_profile": "offline_data_engine",
        "runtime": contracts["runtime"], "budget": budget,
        "program_bank": {}, "memory_snapshot": {}, "strategy": "tools/fede/cap_agent_strategy.py"},
        parent_agent_revision=parent_agent_revision,
        provenance={"workspace": str(ROOT), "isolated_source_manifest": str(ROOT / "isolated_source_manifest.json")})
    config = {"schema": "fede.cap.agent_round.config.v1", "session_template": template,
              "protocol": protocol, "starting_program_bank": {}, "memory_snapshot": {},
              "agent_revision": agent["agent_revision"]}
    write_once(Path(output) / "protocol" / ("handover_" + agent["agent_revision"][7:19] + ".json"), config)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", default="101")
    parser.add_argument("--parent-agent-revision")
    args = parser.parse_args(argv)
    seeds = tuple(int(value) for value in args.seeds.split(","))
    if not seeds or len(seeds) != len(set(seeds)) or any(not 101 <= seed <= 125 for seed in seeds):
        parser.error("the selected comparison uses unique development seeds 101–125")
    config = prepare(args.output.resolve(), seeds=seeds, parent_agent_revision=args.parent_agent_revision)
    print(json.dumps({"agent_revision": config["agent_revision"], "cases": len(seeds),
        "config": str(args.output.resolve() / "protocol" / ("handover_" + config["agent_revision"][7:19] + ".json"))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
