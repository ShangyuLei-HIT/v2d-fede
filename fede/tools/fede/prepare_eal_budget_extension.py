#!/usr/bin/env python3
"""Derive an explicit budget condition without resampling the sealed EAL matrix.

This prepares receipts only. It neither starts a provider/native worker nor edits
the parent preparation or any prior evaluation result.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fede.eal.comparison import admission_report, budget_for, deployment_work_order, validate_plan
from fede.eal.scenes.contracts import file_sha256, scene_spec_hash
from fede.eal.scenes.generator import load_scene, write_new_json
from fede.eal.schema import sha256


PROVIDER_TIMEOUT_SECONDS = 500
MAX_INPUT_TOKENS_PER_CALL = 400000
MAX_OUTPUT_TOKENS_PER_CALL = 20480
_CHANGED_BUDGET_FIELDS = {
    "max_input_tokens_per_call", "max_output_tokens_per_call", "provider_timeout_seconds"
}
ASPIRE_REPOSITORY = ROOT / "renference/code/ASPIRE-paper"
ASPIRE_REVISION = "7ba73d3bcac8f6b6d4a7d67ed4040988f768d282"
ASPIRE_SOURCE_HASHES = {
    "aspire/sim/cap/envs/launch.py": "sha256:88b2a7a40811dad29111de9ca01f806c3bc0c940bd3c0c2def589df420c8a8f3",
    "aspire/sim/cap/envs/runner.py": "sha256:6656c932a63da71adb1234d0669f520031d30460cae6c914a292dcb3687444fb",
    "aspire/sim/cap/envs/trial.py": "sha256:aea2a0ae6f7791b3422cd1b2131d51a8d6e2a4809004f5ff9952fe79afe10866",
    "aspire/sim/cap/llm/client.py": "sha256:08ca72c0f4bdc5ffbf5cf49607f33f5671725ee96ee96ce0fecf852d4d284a34",
}
USER_AUTHORIZATION = {
    "source": "user_message_20261026",
    "instruction": "超时是因为网络问题吗？能不能通过延长时间和提高token预算的上限来解决？",
    "scope": "Match ASPIRE request timeout and completion target; preserve the sealed matrix, aggregate unit budgets and parent results",
    "followup_constraints_summary": "One parcel or one complete original-shelf-tote exchange is one budget unit; long episodes scale by actual target count; keep thinking effort unchanged",
}


def matrix_identity(plan):
    """Hash every field that this budget extension must leave unchanged.

    In particular, native horizons, all wall and aggregate token budgets, calls,
    decisions, world/deployment specifications, work orders, seeds and list
    order remain part of this identity. Only the three authorized per-request
    limits and their config inputs/hash references are omitted.
    """
    value = copy.deepcopy(plan)
    value.pop("plan_hash", None)
    for name in _CHANGED_BUDGET_FIELDS:
        value["config"]["shared_budget"].pop(name, None)
    for row in value["scenes"] + value["deployments"]:
        for name in _CHANGED_BUDGET_FIELDS:
            if row['budget'] is not None:
                row["budget"].pop(name, None)
    for row in value["episodes"]:
        row.pop("budget_hash", None)
    return sha256(value)


def derive_plan(parent):
    """Recompute only the authorized budget descendant of a valid frozen plan."""
    validate_plan(parent)
    plan = copy.deepcopy(parent)
    config = plan["config"]
    config["shared_budget"]["provider_timeout_seconds"] = PROVIDER_TIMEOUT_SECONDS
    config["shared_budget"]["max_input_tokens_per_call"] = MAX_INPUT_TOKENS_PER_CALL
    config["shared_budget"]["max_output_tokens_per_call"] = MAX_OUTPUT_TOKENS_PER_CALL
    scenes = {row["scene_id"]: row for row in plan["scenes"]}
    for row in plan["scenes"]:
        row["budget"] = budget_for(config, row["task"], row["work_order"]["target_count"],
                                   row["budget"]["physics_hz"])
    for row in plan["deployments"]:
        scene = scenes[row["scene_id"]]
        count = deployment_work_order(scene,row)['target_count']
        # Floor-only G1 deployments retain their frozen reachable subset.
        # Recomputing from the scene's full inventory changes native horizons
        # and incorrectly charges skipped upper totes as executable work.
        row["budget"] = budget_for(config, scene["task"], count,
                                   row["budget"]["physics_hz"]) if count else None
    deployments = {row["deployment_id"]: row for row in plan["deployments"]}
    for row in plan["episodes"]:
        row["budget_hash"] = sha256(deployments[row["deployment_id"]]["budget"])
    plan["plan_hash"] = sha256({key: value for key, value in plan.items() if key != "plan_hash"})
    validate_plan(plan)
    if matrix_identity(plan) != matrix_identity(parent):
        raise ValueError("budget extension changed the frozen matrix or another resource limit")
    if plan["plan_hash"] == parent["plan_hash"]:
        raise ValueError("parent already uses this budget condition; no descendant was created")
    return plan


def aspire_reference():
    """Record verified pinned source values, separating defaults from port deltas."""
    for name, digest in ASPIRE_SOURCE_HASHES.items():
        if file_sha256(ASPIRE_REPOSITORY / name) != digest:
            raise ValueError("pinned ASPIRE budget reference changed: " + name)
    return {
        "repository": str(ASPIRE_REPOSITORY), "revision": ASPIRE_REVISION,
        "source_files": ASPIRE_SOURCE_HASHES,
        "max_completion_tokens": {"value": 20480, "source": "aspire/sim/cap/envs/launch.py:61",
                                  "scope": "LaunchArgs default; GPT completion includes reasoning and output (llm/client.py:213)"},
        "request_timeout_seconds": {"value": 500, "source": "aspire/sim/cap/llm/client.py:254",
                                    "scope": "non-streaming query_model used by the trial runner"},
        "trial_wall_seconds": {"value": 1000, "source": "aspire/sim/cap/envs/runner.py:49"},
        "reasoning_effort": {"value": "medium", "source": "aspire/sim/cap/envs/launch.py:64"},
        "multiturn_limit": {"value": 10, "source": "aspire/sim/cap/envs/trial.py:61",
                            "loop_source": "aspire/sim/cap/envs/trial.py:791",
                            "scope": "code-block limit, not a universal API-call limit; <= permits up to 11 executed blocks"},
        "cumulative_input_token_limit": None,
        "cumulative_input_limit_note": "No aggregate input-token cap is specified by these pinned launch/trial/client sources; the preserved EAL aggregate budgets are an explicit research condition",
        "ensemble_note": "The pinned multi-model mode has 6 candidate calls plus synthesis per query stage; single-model ensemble has 9 plus synthesis. These modes and optional VDM add calls and must not be equated to the 10-turn constant",
        "codex_output_limit_enforcement": "Requested completion target is advisory where Codex Pro cannot enforce a hard output limit; retain actual usage and overruns",
    }


def unit_budget_receipt(plan):
    """Define physical work units independently of replacement-object counts."""
    return {
        "unit_definitions": {
            "logistics_sorting": "One original parcel transported to the conveyor with its native scan/transport/final checks",
            "tote_exchange": "One complete exchange for one original shelf tote: deliver the old tote with its original products, place a distinct empty replacement in the original slot, acknowledge the transaction and satisfy final checks",
        },
        "target_count_authority": "frozen scene work_order.target_count; not the count of all physical totes or all scene objects",
        "tote_replacement_counting": "An old tote and its spare form one complete exchange unit, not two units; 8 original shelf targets remain 8 units even when 16 physical tote bodies exist",
        "unit_budgets": copy.deepcopy(plan["config"]["unit_budgets"]),
        "multiplied_fields": ["input_tokens", "output_tokens", "provider_calls", "high_level_decisions",
                              "sim_seconds", "policy_wall_seconds", "native_commands", "finalize_wall_seconds"],
        "per_request_limits_are_not_multiplied": sorted(_CHANGED_BUDGET_FIELDS),
        "setup_and_watchdog_are_once_per_episode": True,
        "scenes": [{"scene_id": row["scene_id"], "task": row["task"], "horizon": row["horizon"],
                    "target_count": row["work_order"]["target_count"],
                    "actual_target_ids": [target["target_id"] for target in row["work_order"]["targets"]],
                    "budget_multiplier": row["work_order"]["target_count"],
                    "effective_scene_budget_hash": sha256(row["budget"])} for row in plan["scenes"]],
        "long_scene_target_counts": {row["task"]: row["work_order"]["target_count"]
                                     for row in plan["scenes"] if row["horizon"] == "long"},
    }


def _read(path):
    return json.loads(Path(path).read_text())


def _inside(directory, name):
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("preparation file name must be a contained relative path: " + name)
    path = (directory / name).resolve()
    if not path.is_relative_to(directory) or not path.is_file():
        raise ValueError("preparation file escapes its frozen directory: " + name)
    return path


def _verify_preparation(preparation):
    manifest = _read(preparation / "preparation_manifest.json")
    plan = validate_plan(_read(preparation / "plan.json"))
    if manifest.get("plan_hash") != plan["plan_hash"] or "plan.json" not in manifest.get("files", {}):
        raise ValueError("parent preparation manifest does not bind the parent plan")
    for name, digest in manifest["files"].items():
        if file_sha256(_inside(preparation, name)) != digest:
            raise ValueError("parent preparation evidence changed: " + name)
    for row in plan["scenes"] + plan["deployments"]:
        kind = "deployment" if "deployment_id" in row else "scene"
        name = row[kind + "_spec_ref"]
        if name not in manifest["files"]:
            raise ValueError("parent preparation does not freeze a physical specification: " + name)
        if scene_spec_hash(_read(_inside(preparation, name))) != row[kind + "_spec_hash"]:
            raise ValueError("parent physical specification changed: " + name)
    return plan, manifest


def _verify_materialization(parent, materialization):
    material = _read(materialization)
    expected = {row["deployment_id"] for row in parent["deployments"]}
    if (material.get("schema") != "fede.eal.comparison_materialization.v1"
            or material.get("plan_hash") != parent["plan_hash"]
            or set(material.get("deployments", {})) != expected):
        raise ValueError("parent materialization must cover the exact sealed matrix")
    evidence, paths = [], {}
    scenes = {row["scene_id"]: row for row in parent["scenes"]}
    for row in parent["deployments"]:
        name = row["deployment_id"]
        path = Path(material["deployments"][name])
        path = path if path.is_absolute() else materialization.parent / path
        path = path.resolve()
        path = path / "scene_manifest.json" if path.is_dir() else path
        scene = load_scene(path)  # Verifies the complete, existing native file closure.
        spec = _read(path.parent / scene["scene_spec_path"])
        if (scene_spec_hash(spec) != row["deployment_spec_hash"]
                or spec["embodiment"]["id"] != row["robot"]
                or scene["task"]["id"] != scenes[row["scene_id"]]["task"]):
            raise ValueError("materialized physical deployment changed: " + name)
        paths[name] = str(path)
        evidence.append({"deployment_id": name, "scene_manifest": str(path),
                         "scene_manifest_sha256": file_sha256(path),
                         "scene_content_hash": scene["scene_content_hash"],
                         "deployment_spec_hash": row["deployment_spec_hash"],
                         "closure_verified": True})
    return material, paths, evidence


def _copy_bytes(source, destination):
    # Only the small preparation receipts/specs are copied, never the native
    # scene/runtime packages. Exclusive creation preserves earlier evidence.
    if source.stat().st_size > 10 * 1024 * 1024:
        raise ValueError("supporting preparation file exceeds the small-file budget: " + str(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, destination.open("xb") as writer:
        writer.write(reader.read())
    if file_sha256(source) != file_sha256(destination):
        raise ValueError("preparation copy changed bytes: " + str(source))


def prepare(preparation, materialization, output):
    preparation, materialization = Path(preparation).resolve(), Path(materialization).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("budget condition output already exists; select a fresh formal version")
    if output.parent != (ROOT / "runs").resolve() or output.name == "test":
        raise ValueError("budget condition must be a formal sibling directory under runs/")
    parent_plan_bytes = (preparation / "plan.json").read_bytes()
    parent, parent_manifest = _verify_preparation(preparation)
    plan = derive_plan(parent)
    paper_reference = aspire_reference()
    material, paths, closure = _verify_materialization(parent, materialization)
    # All read validation finishes before publishing a new formal preparation.
    if (preparation / "plan.json").read_bytes() != parent_plan_bytes:
        raise ValueError("parent plan changed during budget preparation")
    output.mkdir(parents=True, exist_ok=False)
    _copy_bytes(preparation / "plan.json", output / "parent_plan.json")
    _copy_bytes(preparation / "preparation_manifest.json", output / "parent_preparation_manifest.json")
    for name in parent_manifest["files"]:
        if name in {"plan.json", "admission.json"} or name.startswith("integrations/"):
            continue
        _copy_bytes(_inside(preparation, name), output / name)
    for agent in parent["config"]["agents"]:
        name = "integrations/" + agent + ".example.json"
        if name not in parent_manifest["files"]:
            raise ValueError("parent preparation does not freeze its integration example: " + name)
        example = _read(_inside(preparation, name))
        example["plan_hash"] = plan["plan_hash"]
        example["effective_budget_hashes"] = {
            row["deployment_id"]: sha256(row["budget"]) for row in plan["deployments"]}
        write_new_json(output / name, example)
    write_new_json(output / "plan.json", plan)
    write_new_json(output / "admission.json", admission_report(plan))
    write_new_json(output / "materialization.json", {
        **material, "plan_hash": plan["plan_hash"], "deployments": paths,
        "source_lineage": {
            "parent_materialization": str(materialization),
            "parent_materialization_sha256": file_sha256(materialization),
            "parent_plan_hash": parent["plan_hash"],
            "physical_worlds_reused_without_resampling": True,
            "physical_specifications_changed": False,
        }})
    delta = {
        "schema": "fede.eal.budget_protocol_delta.v1",
        "parent_preparation": str(preparation), "parent_plan_ref": "parent_plan.json",
        "parent_plan_hash": parent["plan_hash"],
        "parent_plan_file_sha256": file_sha256(preparation / "plan.json"),
        "plan_hash": plan["plan_hash"], "matrix_identity": matrix_identity(parent),
        "descendant_matrix_identity": matrix_identity(plan),
        "user_authorization": USER_AUTHORIZATION,
        "pinned_aspire_budget_reference": paper_reference,
        "physical_unit_budget_contract": unit_budget_receipt(plan),
        "changes": {
            "provider_timeout_seconds": {"before": parent["config"]["shared_budget"]["provider_timeout_seconds"],
                                         "after": PROVIDER_TIMEOUT_SECONDS},
            "max_input_tokens_per_call": {"before": parent["config"]["shared_budget"]["max_input_tokens_per_call"],
                                          "after": MAX_INPUT_TOKENS_PER_CALL},
            "max_output_tokens_per_call": {"before": parent["config"]["shared_budget"]["max_output_tokens_per_call"],
                                           "after": MAX_OUTPUT_TOKENS_PER_CALL},
        },
        "aggregate_token_budget_policy": "Preserve the sealed per-unit input budgets (1.5M sorting / 3M tote) and output budgets (786432 sorting / 1M tote); scale only by actual frozen target_count. Do not replace aggregate budgets by per-call context limit times maximum calls",
        "engineering_differences_from_paper": {
            "per_call_input_allowance": "400000 tokens is a model-context engineering allowance, not an ASPIRE paper input cap; cumulative budgets remain binding",
            "unit_policy_wall_seconds": {task: unit["policy_wall_seconds"]
                                         for task, unit in plan["config"]["unit_budgets"].items()},
            "wall_status": "Existing EAL ceilings of 4h per parcel / 24h per complete tote exchange are provisional and unqualified; they are not the paper's 1000-second trial budget and are not evidence of improved efficiency",
            "native_horizons_calls_and_decisions": "Preserved from the sealed EAL plan; not asserted to equal the upstream paper settings",
            "thinking_effort": "Unchanged by this budget preparation; generation/provider snapshots must record the actual model-specific setting separately",
        },
        "superseded_unrun_preparation": ({
            "path": str((ROOT / "runs/eal_budget_extension_20261026").resolve()),
            "status": "superseded_preparation_only", "original_directory_preserved": True,
            "reason": "Earlier 600s timeout and 16M/38.4M per-unit input ceilings were engineering proposals, not ASPIRE defaults; latest user constraints select 500s/20480 and preserve original aggregate budgets",
        } if (ROOT / "runs/eal_budget_extension_20261026").exists() else None),
        "invariants": {
            "worlds_deployments_targets_seeds_episode_order": True,
            "physical_specifications_and_native_predicates": True,
            "sim_physics_native_command_limits": True,
            "wall_calls_decisions_aggregate_token_limits": True,
            "same_budget_for_both_agents": True,
            "parent_plan_bytes_preserved": True,
            "parent_results_unchanged": True,
            "sealed_test_not_used_for_agent_tuning": True,
        },
        "claim": "ASPIRE-aligned per-request timeout/completion target with explicit EAL context and workload extensions; not the original paper benchmark or an efficiency gain",
        "native_execution": False, "agent_requests_sent": 0,
        "materialization_closure": closure,
    }
    write_new_json(output / "protocol_delta.json", delta)
    # A concurrent source edit must not become an apparently frozen descendant.
    # Keep a partial directory for diagnosis, without its completion manifest.
    for name, digest in parent_manifest["files"].items():
        if file_sha256(_inside(preparation, name)) != digest:
            raise ValueError("parent preparation changed during budget preparation: " + name)
    files = {path.relative_to(output).as_posix(): file_sha256(path)
             for path in sorted(output.rglob("*.json"))}
    write_new_json(output / "preparation_manifest.json", {
        "schema": "fede.eal.comparison_preparation.v1", "plan_hash": plan["plan_hash"],
        "parent_plan_hash": parent["plan_hash"], "matrix_identity": matrix_identity(plan),
        "files": files, "native_execution": False, "agent_requests_sent": 0,
        "scene_stage_materialization": "reused_verified_parent_closure",
        "formal_evaluation_started": False})
    if (preparation / "plan.json").read_bytes() != parent_plan_bytes:
        raise ValueError("parent plan changed during budget preparation")
    return {"preparation": str(output), "plan_hash": plan["plan_hash"],
            "parent_plan_hash": parent["plan_hash"], "matrix_identity": matrix_identity(plan),
            "materialization": str(output / "materialization.json"),
            "native_execution": False, "agent_requests_sent": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path,
                        default=ROOT / "runs/aspire_cap_benchmark_preparation_20261026_v2")
    parser.add_argument("--materialization", type=Path,
                        default=ROOT / "runs/eal_cap_aspire_full_rsi_20261026_v3/materialization.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/eal_budget_extension_20261026_v2")
    args = parser.parse_args(argv)
    print(json.dumps(prepare(args.preparation, args.materialization, args.output), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
