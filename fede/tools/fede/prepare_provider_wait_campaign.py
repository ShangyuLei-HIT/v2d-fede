#!/usr/bin/env python3
"""Version a focused dev campaign's waiting clock without changing its worlds."""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.eal.comparison import budget_for, validate_plan
from fede.eal.provider_wait_clock import POLICY
from fede.eal.schema import sha256
from fede.eal.scenes.contracts import file_sha256
from fede.eal.scenes.generator import write_new_json


def compatible_comparison(base_tree):
    """Keep the frozen native backend matrix; add only the waiting-clock option."""
    path = Path(base_tree) / "src/fede/eal/comparison.py"
    code = path.read_text()
    old = '    budget["calibration_status"] = config["budget_status"]\n'
    new = old + ('    if "provider_wait_policy" in config:\n'
        '        from .provider_wait_clock import validate_provider_wait_policy\n'
        '        budget["provider_wait_policy"] = validate_provider_wait_policy(config["provider_wait_policy"])\n')
    if code.count(old) != 1:
        raise ValueError("prior comparison budget hook differs from reviewed clock patch")
    code = code.replace(old, new)
    module = types.ModuleType("fede.eal._frozen_wait_comparison")
    module.__package__ = "fede.eal"
    exec(compile(code, str(path), "exec"), module.__dict__)
    return module, code


def updated_plan(original, *, finalize_seconds, comparison=None):
    check = comparison.validate_plan if comparison is not None else validate_plan
    derive = comparison.budget_for if comparison is not None else budget_for
    plan = copy.deepcopy(check(original))
    plan["config"]["provider_wait_policy"] = dict(POLICY)
    plan["config"]["shared_budget"]["finalize_wall_seconds"] = finalize_seconds
    for scene in plan["scenes"]:
        scene["budget"] = derive(plan["config"], scene["task"],
            scene["work_order"]["target_count"], scene["budget"]["physics_hz"])
    scenes = {s["scene_id"]: s for s in plan["scenes"]}
    for deployment in plan["deployments"]:
        scene = scenes[deployment["scene_id"]]
        deployment["budget"] = derive(plan["config"], scene["task"],
            scene["work_order"]["target_count"], deployment["budget"]["physics_hz"])
    deployments = {d["deployment_id"]: d for d in plan["deployments"]}
    for episode in plan["episodes"]:
        episode["budget_hash"] = sha256(deployments[episode["deployment_id"]]["budget"])
    plan["plan_hash"] = sha256({k: v for k, v in plan.items() if k != "plan_hash"})
    return check(plan)


def prepare(prior_campaign, output, *, finalize_seconds=1800):
    prior, output = Path(prior_campaign).resolve(), Path(output).absolute()
    if (not output.resolve().is_relative_to(Path("/workspace"))
            or output.resolve().is_relative_to((ROOT / "runs/test").resolve())):
        raise ValueError("formal revised campaign requires Public outside runs/test")
    if type(finalize_seconds) is not int or finalize_seconds < 600:
        raise ValueError("finalization allowance must retain at least the prior 600 seconds")
    previous = json.loads((prior / "focused_plan.json").read_text())
    source = json.loads(Path(previous["source_config"]).read_text())
    original = json.loads((prior / "source_plan.json").read_text())
    base_registration = json.loads((prior / "execution_tree.json").read_text())
    base_tree = Path(base_registration["tree"])
    comparison, comparison_source = compatible_comparison(base_tree)
    summary = json.loads((prior / "rounds/H0000/summary.json").read_text())
    from fede.rsi.round_archive import RoundArchive
    for agent in ("cap", "aspire"):
        RoundArchive(prior / (agent + "_archive")).verify_seal("H0000_" + agent)
    revised = updated_plan(original, finalize_seconds=finalize_seconds, comparison=comparison)
    output.mkdir(parents=True, exist_ok=True)
    preparation = output / "preparation"
    preparation.mkdir(exist_ok=False)
    shutil.copytree(Path(source["preparation"]) / "scene_specs", preparation / "scene_specs")
    write_new_json(preparation / "plan.json", revised)
    material = json.loads(Path(source["materialization"]).read_text())
    material["plan_hash"] = revised["plan_hash"]
    write_new_json(output / "materialization.json", material)
    # The prior private tree is immutable. Reuse its exact physical stack and
    # overlay only the reviewed clock/provider/archival integration changes.
    registration = base_tree.parent / "execution_tree.json"
    patches = [
        "src/fede/eal/comparison.py", "src/fede/eal/native_budget.py",
        "src/fede/eal/provider_wait_clock.py", "src/fede/eal/scenes/native.py",
        "src/fede/eal/native_history_stream.py", "src/fede/providers/codex_cli.py",
        "src/fede/eal/interactive_trial.py", "tools/fede/focused_parcel_rsi.py",
    ]
    overlay_root = output / "source_overlays"
    for name in patches:
        target = overlay_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name == "src/fede/eal/comparison.py":
            target.write_text(comparison_source)
        else:
            shutil.copy2(ROOT / name, target)
    controls = {"codex_capacity_retry": {"mode": "until_admitted",
        "initial_backoff_seconds": 5, "max_backoff_seconds": 60},
        "codex_response_wait_policy": {"mode": "wait_until_terminal"}}
    source.update(preparation=str(preparation.resolve()), materialization=str((output / "materialization.json").resolve()),
        provider_controls=controls, execution_base_registration=str(registration),
        execution_overlay_files=patches, execution_overlay_root=str(overlay_root.resolve()))
    write_new_json(output / "source_config.json", source)
    delta = {"schema": "fede.eal.focused_wait_protocol_delta.v1", "prior_campaign": str(prior),
        "prior_plan_hash": original["plan_hash"], "plan_hash": revised["plan_hash"],
        "previous_summary_sha256": file_sha256(prior / "rounds/H0000/summary.json"),
        "previous_score": summary["score"], "old_results_preserved": True,
        "same_worlds_and_targets": True, "task_predicates_changed": False,
        "physical_limits_changed": False, "token_budgets_changed": False,
        "provider_wait_policy": dict(POLICY), "provider_controls": controls,
        "provider_wait_scope": "full synchronous model-request latency; network vs generation cannot be separated",
        "wait_timeout": "none until terminal provider outcome; external cancellation remains available",
        "finalization_allowance_before_seconds": original["config"]["shared_budget"]["finalize_wall_seconds"],
        "finalization_allowance_after_seconds": finalize_seconds,
        "finalization_reason": "Both TIAGo H0 archives sealed after about 372s but post-seal validation exceeded the 600s phase ceiling; classify this separately from model waiting.",
        "source_overlays": {p: file_sha256(overlay_root / p) for p in patches},
        "campaign_kind": "new_development_round_from_preserved_sealed_H0"}
    write_new_json(output / "protocol_delta.json", delta)
    return {"source_config": str((output / "source_config.json").resolve()),
            "plan_hash": revised["plan_hash"], "prior_score": summary["score"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--finalize-wall-seconds", type=int, default=1800)
    args = parser.parse_args()
    print(json.dumps(prepare(args.prior_campaign, args.output, finalize_seconds=args.finalize_wall_seconds), indent=2))


if __name__ == "__main__":
    main()
