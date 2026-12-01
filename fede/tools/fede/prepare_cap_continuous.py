#!/usr/bin/env python3
"""Prepare an explicit EAL protocol from existing manifests and runtime inputs.

This only reads identities. It does not qualify a scene, start a simulator, or
claim a successful trajectory. Freeze the resulting config with the unified CLI.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def prepare(manifests: list[Path], *, attempt_wall_seconds=7200., generation_timeout_seconds=600.,
            model="gpt-6.1-sol", agent_bundle_hash=None) -> dict:
    from fede.eal.information_access import information_contract
    from fede.eal.scenes.generator import load_scene
    from fede.eal.scenes.native import execution_identity
    from fede.rsi.program import digest
    cases, dependencies, identities = [], {}, []
    task = None
    for index, path in enumerate(manifests):
        path = path.resolve()
        manifest = load_scene(path)
        current_task = manifest["task"]["id"]
        if current_task != "logistics_sorting" or (task and task != current_task):
            raise ValueError("the current EAL CaP native adapter requires logistics_sorting")
        task = current_task
        identity = execution_identity(task, path)
        identities.append(identity)
        for name, value in identity["locators"].items():
            # Scene-local names may repeat across several frozen manifests.
            logical = f"case-{index}/" + name if name.startswith("scene/") else name
            dependencies[logical] = value
        seed = manifest.get("scene_seed", manifest.get("seed", index))
        if type(seed) is not int:
            seed = index
        cases.append({"case_id": f"case-{index:03d}", "task": task,
            "scene_manifest": str(path), "scene_manifest_hash": digest(path.read_bytes()),
            "asset_family": manifest.get("asset_family", "logistics_sorting:existing_manifest"),
            "scene_seed": seed, "execution_seed": seed, "condition": "offline_data_engine:authored_primitives",
            "expected_versions": identity["versions"]})
    versions = identities[0]["versions"]
    harness_paths = [*sorted((ROOT / "src/fede/rsi").glob("*.py")),
        ROOT / "tools/fede/run_cap_continuous.py", ROOT / "tools/fede/prepare_cap_continuous.py",
        ROOT / "tools/fede/aspire_program_edits.py", ROOT / "tools/fede/cap_round_commands.py",
        ROOT / "tools/fede/cap_agent_strategy.py"]
    harness_files = {}
    for path in harness_paths:
        name = "workspace/" + path.relative_to(ROOT).as_posix()
        dependencies[name] = str(path)
        harness_files[name] = digest(path.read_bytes())
    relevant = [name for name in dependencies if name.endswith(("/scripted.py", "/offline_cap.py", "/tasks/logistics_sorting.py"))]
    budget = {"attempt_wall_seconds": attempt_wall_seconds, "generation_timeout_seconds": generation_timeout_seconds,
              "session_wall_seconds": 86400., "native_horizon": "unchanged manifest task budget",
              "token_limit_enforcement": "provider reports actual usage; configured output ceiling is advisory for Codex CLI"}
    return {"schema": "fede.continuous_program.input_config.v1", "task": task, "backend": "eal",
        "evidence_mode": "native", "model": model, "reasoning_effort": "medium",
        "agent_bundle_hash": agent_bundle_hash, "attempt_wall_seconds": attempt_wall_seconds,
        "generation_timeout_seconds": generation_timeout_seconds, "repetitions": 1,
        "release_min_successes": len(cases), "cases": cases, "dependencies": dependencies,
        "generation_source_names": relevant,
        "contracts": {"action_contract": versions["action_contract"], "information_contract": information_contract("offline_data_engine"),
            "grader": {"versions": [i["versions"]["grader"] for i in identities]},
            "runtime": {"versions": [i["versions"] for i in identities]},
            "harness": {"entrypoint": "tools/fede/run_cap_continuous.py", "version": "continuous-program-v1",
                        "files": harness_files},
            "budget": budget}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--attempt-wall-seconds", type=float, default=7200.)
    parser.add_argument("--generation-timeout-seconds", type=float, default=600.)
    parser.add_argument("--agent-bundle-hash")
    args = parser.parse_args(argv)
    config = prepare(args.scene_manifest, attempt_wall_seconds=args.attempt_wall_seconds,
                     generation_timeout_seconds=args.generation_timeout_seconds, model=args.model,
                     agent_bundle_hash=args.agent_bundle_hash)
    from fede.rsi.program import write_new
    write_new(args.output.resolve(), config)
    print(json.dumps({"config": str(args.output.resolve()), "cases": len(config["cases"]),
                      "dependency_files": len(config["dependencies"]), "generation_source_names": config["generation_source_names"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
