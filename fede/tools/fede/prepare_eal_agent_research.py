#!/usr/bin/env python3
"""Freeze two-model EAL Agent rounds without changing the sealed world matrix."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.eal.aspire_trial import build_boundary_pin, native_action_contract, public_robot_contract
from fede.eal.comparison import validate_plan
from fede.eal.comparison_campaign import attach_agent
from fede.eal.research_protocol import research_protocol
from fede.eal.schema import sha256
from fede.eal.scenes.contracts import file_sha256
from fede.eal.offline_cap import CONTRACT as SORTING_API_CONTRACT, TIAGO_CONTRACT
from fede.rsi.round_archive import RoundArchive, snapshot_agent, verify_agent, write_once


def provider_configuration(model, *, timeout_seconds=180, output_tokens=32768):
    if model == "gpt-6.1-sol":
        generation = {"model": model, "reasoning_effort": "medium",
            "max_output_tokens_per_call": output_tokens,
            "generation_provider": {"provider": "codex-cli"}}
        contract = {"provider_kind": "codex_cli", "model_id": model,
            "context_window_tokens": 500000, "model_max_output_tokens": 500000,
            "provider_timeout_seconds": timeout_seconds, "output_limit_parameter": None,
            "output_limit_enforcement": "observed_after_response",
            "model_output_limit_known": False,
            "limits_source": "Installed Codex model metadata: context 500000; separate output maximum unavailable; context bound recorded, requested output target is advisory"}
    elif model == "deepseek-v4.1-flash":
        generation = {"model": model, "reasoning_effort": "high",
            "max_output_tokens_per_call": output_tokens,
            "generation_provider": {"provider": "openai-compatible",
                "endpoint": "https://llm.example.com/plan/v1/chat/completions",
                "connect_to": {"host": "127.0.0.1", "port": 18443},
                "api_key_env": "DEEPSEEK_API_KEY", "use_proxy": False,
                "thinking_type": "enabled", "reasoning_effort": "high",
                "allowed_response_models": ["deepseek-v4-1-flash-261017"]}}
        contract = {"provider_kind": "openai_compatible", "model_id": model,
            "context_window_tokens": 1048576, "model_max_output_tokens": 393216,
            "provider_timeout_seconds": timeout_seconds, "output_limit_parameter": "max_tokens",
            "output_limit_enforcement": "provider_enforced",
            "limits_source": "Recorded model metadata runs/validation/model_endpoints.json; reverse-tunnel live response pinned to deepseek-v4-1-flash-261017"}
    else:
        raise ValueError("only the two user-selected models are registered")
    generation["generation_timeout_seconds"] = timeout_seconds
    return generation, contract


def authored_sources(task, robot):
    if task == "logistics_sorting":
        names = ["assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/scripted.py",
                 "src/fede/eal/offline_cap.py"]
        names.append("src/fede/eal/g1_kinematics.py" if robot == "g1_dex3" else "src/fede/eal/tiago_kinematics.py")
    else:
        names = ["src/fede/eal/tote_work_order.py", "src/fede/eal/tiago_kinematics.py"]
        names.append("src/fede/eal/g1_exchange_policy.py" if robot == "g1_dex3" else "src/fede/eal/tiago_exchange_program.py")
        if robot == "g1_dex3":
            names.extend(["src/fede/eal/g1_kinematics.py", "src/fede/eal/g1_tote_grasp_probe.py",
                          "src/fede/eal/g1_clearance_rest_v2.py"])
    return {name: {"source": (ROOT / name).read_text(), "source_sha256": file_sha256(ROOT / name)}
            for name in names}


def trial_configurations(plan, preparation, generation, pin):
    from tools.fede.cap_agent_strategy import development_instructions
    cap, aspire = {}, {}
    harness = sha256({name: file_sha256(ROOT / name) for name in (
        "tools/fede/run_cap_agent_round.py", "tools/fede/run_cap_continuous.py",
        "tools/fede/cap_agent_strategy.py", "src/fede/rsi/program.py",
        "src/fede/eal/interactive_trial.py", "src/fede/eal/research_entrypoints.py")})
    skill_manifest = {"strategy": file_sha256(ROOT / "tools/fede/cap_agent_strategy.py"),
        "global_memory_update": "only after sealed round using allowed development evidence"}
    for task in plan["config"]["tasks"]:
        for robot in plan["config"]["robots"]:
            key = task + "/" + robot
            deployment = next(d for d in plan["deployments"] if d["robot"] == robot
                and d["scene_id"].startswith(task + "_"))
            spec = json.loads((Path(preparation) / deployment["deployment_spec_ref"]).read_text())
            clock = {k: spec["initialization"][k] for k in ("physics_hz", "control_hz")
                     if k in spec["initialization"]}
            action = native_action_contract(task, robot, public_robot=public_robot_contract(robot))
            if task == "logistics_sorting":
                action["duration_quantum_seconds"] = 1. / clock.get("control_hz", clock["physics_hz"])
                action["example_valid_seconds"] = .1
                action["unavailable_fields"] = ["joint_efforts"] if robot == "pal_tiago_dual" else ["joint_positions"]
            initial = {"action_contract": action, "native_clock": clock,
                "physical_goal": "use fresh observations; native evaluator decides success",
                "policy_api": "policy(observation,memory,public_task) -> one native command or None"}
            cap[key] = {"schema": "fede.eal.frozen_trial_policy.v1", "task": task,
                "agent_revision_id": "bound_to_frozen_Agent_snapshot_at_worker_start",
                "harness_sha256": harness, "skill_manifest": skill_manifest,
                "execution_mode": "native_api_program" if task == "logistics_sorting" or plan["config"].get("native_tote_api") else "motor_callback",
                "initial_memory": {}, "initial_contract": {**initial, "robot": robot,
                    "policy_api": ("policy(api,memory,public_task) -> None; actions through native API"
                        if task == "logistics_sorting" or plan["config"].get("native_tote_api") else initial["policy_api"]),
                    "native_api_contract": ((TIAGO_CONTRACT if robot == "pal_tiago_dual" else SORTING_API_CONTRACT)
                        .replace("defining run(api)", "defining policy(api,memory,public_task)")
                        .replace("Choose a useful physical plan for the full existing inventory.",
                            "Choose a physical plan for the exact frozen targets in public_task/job_instruction. "
                            "Short trials select one target; long trials contain the full authored work order.")
                        if task == "logistics_sorting" else
                        "api.controller_step(observation,public_task) returns the frozen body-specific authored controller's next native command without executing physics. "
                        "api.solve_ik(targets) plans from measured joints/odometry. api.knowledge(name) and api.source_excerpt(name,start,end) are read-only. "
                        "Controller state is trial-local and survives TaskProgram repairs; a patch must inspect current state and continue the remaining suffix."),
                    "agent_strategy": development_instructions({"mode": "bootstrap"}),
                    "authored_sources": authored_sources(task, robot)},
                "generation_config": generation,
                "strategy": {"allow_detection": True, "allow_replan": True,
                    "allow_program_patch": True, "allow_live_continue": True, "max_repairs": 8}}
            aspire[key] = {"task": task, "robot": robot, "model": generation["model"],
                "reasoning_effort": generation["reasoning_effort"],
                "request_metadata": {"reasoning_effort": generation["reasoning_effort"],
                    **({"thinking_type": "enabled"} if generation["model"] == "deepseek-v4.1-flash" else {})},
                "allowed_response_models": generation["generation_provider"].get(
                    "allowed_response_models", [generation["model"]]),
                "generation_config": generation, "max_output_tokens": generation["max_output_tokens_per_call"],
                "boundary_pin": pin, "initial_memory": {}, "initial_contract": initial,
                "review_every_commands": 20, "max_debug_rounds_per_callback": 8}
    if plan["config"].get("native_tote_api"):
        from fede.eal.offline_cap import _ADDITIONAL_SKILLS
        for key, value in cap.items():
            if key.startswith("tote_exchange/"):
                value["initial_contract"]["native_api_contract"] += _ADDITIONAL_SKILLS + (
                    "\nTote native API preserves the program stack across physical commands. "
                    "Use policy(api,memory,public_task). api.command accepts the tote's original hold_ticks/joint_positions "
                    "or seconds/arm_targets/hand_targets with native-clock alignment. "
                    "The authored controller helper is available as api.controller_step(api.observe(),public_task); "
                    "apply its returned command through api.command until it returns None. "
                    "Never restart completed phases or reset the physical scene.")
    for key, config in cap.items():
        if not key.startswith("tote_exchange/"):
            continue
        value = config["initial_contract"]
        value["agent_profile"] = "offline_data_engine"
        value["controller_protocols"] = {
            "default": "legacy", "supported": (["legacy", "native_rest_preparation_v1", "loaded_tote_tools_v1", "loaded_tote_tools_clearance_v2"]
                if value["robot"] == "g1_dex3" else ["legacy", "loaded_tote_tools_v1"]),
            "locked_after_first_controller_construction": True,
            "agent_profile": "offline_data_engine",
            "handoff_information_channel": "world_fact",
            "rest_targets_information_channel": "control_geometry",
            "rest_body_readback_information_channel": "robot_observable",
            "short_scope": "unscored loaded pickup, actual contained-cargo tools and guarded original-support return",
            "full_rest_scope": "G1 only; original complete exchange controller and unchanged workorder/grader; no pickup handoff shortcut",
            "completed_exchange_claimed": False,
            "request_schema": "fede.native_controller.rest_preparation_request.v1",
            "request_scope": "G1 only; TIAGO short pickup has no rest handshake",
            "request_token_scope": "host_controller_instance_root_local; actual root bound by native seal",
            "readable_skill_id": "fede.native.loaded_tote_tools"}
        if value["robot"] == "g1_dex3":
            value["controller_protocols"]["clearance_v2_request_schema"] = "fede.native_controller.clearance_rest_sequence_request.v2"
            value["controller_protocols"]["clearance_v2_scope"] = "G1-only real source-clear retreat, three original-cuRobo arm stages, real redock then unchanged host/full4; explicit shared400/16s, navigation20s each, total60s; root/task budgets unchanged"
            value["native_api_contract"] += " G1 may explicitly select loaded_tote_tools_clearance_v2 at first construction. Read its typed parent/stage request and frozen guide. Each stage uses move_synchronized(curobo,max_sim_seconds=remaining_time) so actual decoded period and endpoint tracking share the finite arm budget; no replay or hypothetical scene execution."
        value["native_api_contract"] += (

            "\nDefault protocol='legacy' preserves the complete original controller. G1 may instead use "
            "protocol='native_rest_preparation_v1' for complete original exchange with per-pick typed rest recovery; "
            "this full mode does not shortcut dispatch or handoff at pickup. TIAGO rejects this G1-only mode. "
            "Optional controller_step(...,protocol='loaded_tote_tools_v1') selects an unscored short loaded-tote "
            "tool qualification; legacy full controller remains default. Mode locks at first construction. "
            "This is not completed exchange or native task success. TIAGO reuses only original loaded pickup "
            "prefix, without preplanning unused dispatch/spare/scans. In loaded_tote_tools_v1, G1 retains original full4 pickup and "
            "requests collision-aware rest recovery first: read typed controller_status.request and frozen "
            "fede.native.loaded_tote_tools skill. Fulfil each token once with existing move_synchronized(curobo) "
            "using requested measured joint_goals; do not double-add motor offsets. After physical movement "
            "discard the older controller command and observe fresh. Host keeps original .004m/.06rad full4 "
            "and .08m lift, with explicit v1 15s protocol_request_unfulfilled failure. Complete physical lift/cargo "
            "tools/guarded original-support return independently. Never change public_task, reset or clear failure.")
    return {"cap": cap, "aspire": aspire}


def selected_sources(pin):
    """Archive the executing Python dependencies, with no environment secrets."""
    names = set()
    for directory in ("src/fede", "src/fede_runtime", "tools",
                      "renference/code/ASPIRE/src/cap_harness",
                      "assets/real2sim/logistics_sorting_benchmark/src"):
        names.update(str(path.relative_to(ROOT)) for path in (ROOT / directory).rglob("*.py"))
    names.add("tools/run_isaac_python.sh")
    names.update({
        "assets/robots/pal_tiago_dual/grasp_calibration.json",
        "assets/real2sim/logistics_sorting_benchmark/assets/robot/calibration.json",
        "configs/fede/skills/native_protocols/loaded_tote_tools_v1.md",
    })
    names.update(str(path.relative_to(ROOT)) for path in (ROOT / "configs/eal/planning").rglob("*") if path.is_file())
    for path in pin["source_files"]:
        names.add(str(Path(path).relative_to(ROOT)))
    for path in (ROOT / "assets/real2sim/logistics_sorting_benchmark/configs").glob("*.toml"):
        names.add(str(path.relative_to(ROOT)))
    return sorted(names)


def preserve_materialization(material, source_path, output):
    """Give selected compiled worlds durable formal paths without duplicating GB."""
    from fede.eal.scenes.generator import load_scene
    directory = output / "scene_deployments"
    directory.mkdir()
    preserved, evidence = {}, []
    for identity, original in material["deployments"].items():
        source = Path(original).resolve()
        source = source / "scene_manifest.json" if source.is_dir() else source
        destination = directory / identity
        # Sources are idle and self-contained. Native workers only read them.
        # Independent directory entries preserve these bytes if test is pruned.
        # EDQUOT propagates; there is no Personal or byte-copy fallback.
        shutil.copytree(source.parent, destination, copy_function=os.link)
        manifest_path = destination / source.name
        scene = load_scene(manifest_path)
        if file_sha256(manifest_path) != file_sha256(source):
            raise ValueError("formal scene preservation changed the compiled manifest")
        preserved[identity] = str(manifest_path.resolve())
        evidence.append({"deployment_id": identity, "source": str(source),
            "formal_manifest": str(manifest_path.resolve()),
            "manifest_sha256": file_sha256(manifest_path),
            "scene_content_hash": scene["scene_content_hash"],
            "closure_verified": True, "method": "hard links with independent formal directory entries"})
    path = output / "materialization.json"
    write_once(path, {**material, "deployments": preserved})
    write_once(output / "materialization_preservation.json", {
        "schema": "fede.eal.formal_materialization_preservation.v1",
        "original_index": str(source_path), "original_index_sha256": file_sha256(source_path),
        "deployments": evidence, "test_directory_deletion_required": False,
        "existing_outputs_deleted": False})
    return path.resolve()


def _reference(path, parent):
    value = Path(path)
    return (value if value.is_absolute() else parent / value).resolve()


def verified_prior_execution(path, plan_hash, *, parent_plan_hash=None):
    path = Path(path).resolve()
    prior = json.loads(path.read_text())
    allowed_plan_hashes = {plan_hash}
    if parent_plan_hash is not None:
        allowed_plan_hashes.add(parent_plan_hash)
    if prior.get("plan_hash") not in allowed_plan_hashes:
        raise ValueError("compatibility correction cannot change the sealed matrix")
    supervisor = path.parent / "supervisor"
    seal_path = supervisor / "supervisor_seal.json"
    if not seal_path.is_file():
        raise ValueError("seal the previous execution before preparing a compatibility correction")
    seal = json.loads(seal_path.read_text())
    if (seal.get("status") not in {"stopped", "failed", "interrupted", "complete"}
            or seal.get("status_sha256") != file_sha256(supervisor / "status.json")
            or seal.get("lifecycle_sha256") != file_sha256(supervisor / "lifecycle.jsonl")):
        raise ValueError("previous supervisor seal or its evidence changed")
    for row in prior["models"]:
        config_path = _reference(row["config"], path.parent)
        config = json.loads(config_path.read_text())
        campaign = _reference(row["campaign_output"], path.parent)
        for agent, snapshot in config["agent_snapshots"].items():
            archive_root = _reference(snapshot["archive_root"], config_path.parent)
            verify_agent(archive_root, snapshot["agent_revision"])
            if (campaign / "campaign.json").exists():
                RoundArchive(archive_root).verify_seal(config["round_ids"][agent])
    return prior


def prepare(preparation, materialization, output, *, prior_manifest=None,
            correction_kind="upstream parser and trial failure isolation compatibility",
            compatibility_evidence="pinned upstream prompt/parser and independent synthetic regression fixtures"):
    preparation, materialization = Path(preparation).resolve(), Path(materialization).resolve()
    # Keep the logical workspace path for snapshot names while all output bytes
    # follow the existing runs -> Public link.
    output = Path(output).absolute()
    if not output.is_relative_to(ROOT / "runs") or output.is_relative_to(ROOT / "runs/test"):
        raise ValueError("formal preparation belongs to a new runs/ sibling directory")
    if not output.resolve().is_relative_to(Path("/workspace")):
        raise ValueError("formal output must resolve to Public storage")
    plan = validate_plan(json.loads((preparation / "plan.json").read_text()))
    original_plan_file_hash = file_sha256(preparation / "plan.json")
    material = json.loads(materialization.read_text())
    if (material.get("plan_hash") != plan["plan_hash"] or
            set(material.get("deployments", {})) != {d["deployment_id"] for d in plan["deployments"]}):
        raise ValueError("materialization must cover the unchanged complete matrix")
    prior = None
    delta_path = preparation / "protocol_delta.json"
    delta = json.loads(delta_path.read_text()) if delta_path.exists() else None
    parent_plan_hash = None
    if delta is not None:
        from tools.fede.prepare_eal_budget_extension import matrix_identity
        parent_plan = validate_plan(json.loads((preparation / "parent_plan.json").read_text()))
        identity = matrix_identity(plan)
        if (matrix_identity(parent_plan) != identity
                or delta.get("plan_hash") != plan["plan_hash"]
                or delta.get("parent_plan_hash") != parent_plan["plan_hash"]
                or delta.get("matrix_identity") != identity):
            raise ValueError("budget extension changed the frozen physical matrix")
        parent_plan_hash = parent_plan["plan_hash"]
    if prior_manifest is not None:
        prior_manifest = Path(prior_manifest).resolve()
        prior = verified_prior_execution(prior_manifest, plan["plan_hash"], parent_plan_hash=parent_plan_hash)
    pin = build_boundary_pin(public_robots={robot: public_robot_contract(robot)
                                          for robot in plan["config"]["robots"]})
    sources = selected_sources(pin)
    output.mkdir(parents=True, exist_ok=False)
    materialization = preserve_materialization(material, materialization, output)
    write_once(output / "boundary_pin.json", pin)
    write_once(output / "execution_protocol.json", research_protocol(plan["plan_hash"]))
    rows = []
    for model, tag in (("gpt-6.1-sol", "gpt_6_1_sol"),
                       ("deepseek-v4.1-flash", "deepseek_v4_1_flash")):
        generation, contract = provider_configuration(model,
            timeout_seconds=plan["config"]["shared_budget"]["provider_timeout_seconds"],
            output_tokens=plan["config"]["shared_budget"]["max_output_tokens_per_call"])
        configurations = trial_configurations(plan, preparation, generation, pin)
        directory = output / "models" / tag
        assets = directory / "agent_assets"
        assets.mkdir(parents=True)
        integrations, snapshots, resources = {}, {}, {}
        prior_config = None
        if prior is not None:
            prior_model = next(row for row in prior["models"] if row["model"] == model)
            prior_config = json.loads(_reference(prior_model["config"], prior_manifest.parent).read_text())
            if prior_config.get("physical_episode_namespace") == output.name + "_" + tag:
                raise ValueError("a new physical execution requires a fresh episode namespace")
        for agent in ("cap", "aspire"):
            resource_path = assets / (agent + "_resources.json")
            write_once(resource_path, configurations[agent])
            resources[agent] = sha256(configurations[agent])
            module = "eal_" + tag + "_" + agent
            wrapper = assets / (module + ".py")
            source = (
                '"""Frozen native Agent entrypoint; one instance per physical worker."""\n'
                "import json\nfrom pathlib import Path\n"
                "from fede.eal.research_entrypoints import FrozenNativeAgent\n"
                f"_resources = json.loads(Path({str(resource_path.resolve())!r}).read_text())\n"
                f"_agent = FrozenNativeAgent({agent!r}, _resources, {resources[agent]!r})\n"
                "def sorting(observation):\n    return _agent.sorting_policy(observation)\n"
                "def tote(observation, public_task):\n    return _agent.tote_policy(observation, public_task)\n"
                "def record_native_feedback(feedback, *, repair=True):\n"
                "    return _agent.record_native_feedback(feedback, repair=repair)\n")
            if agent == "cap":
                source += "sorting.run_sorting_program = _agent.run_sorting_program\n"
            wrapper.write_text(source)
            files = sources + [str(wrapper.relative_to(ROOT)), str(resource_path.relative_to(ROOT))]
            integration = attach_agent(preparation, directory / (agent + "_integration.json"),
                agent=agent, entrypoints={"logistics_sorting": module + ":sorting",
                                         "tote_exchange": module + ":tote"},
                source_files=[ROOT / name for name in files], provider_contract=contract,
                upstream_boundary=pin if agent == "aspire" else None)
            integrations[agent] = integration
            archive = directory / (agent + "_archive")
            provenance = {"source": "user-authorized EAL offline Data Engine comparison",
                "development_evidence": [], "test_feedback_used_for_performance_tuning": False}
            parent = None
            if prior_config is not None:
                parent = prior_config["agent_snapshots"][agent]["agent_revision"]
                provenance.update(correction_kind=correction_kind,
                    compatibility_evidence=compatibility_evidence,
                    prior_execution_diagnostics_observed=True,
                    prior_task_programs_imported=False, prior_trial_memory_imported=False,
                    prior_scores_used_for_selection=False,
                    parent_snapshot=prior_config["agent_snapshots"][agent],
                    prior_manifest_sha256=file_sha256(prior_manifest),
                    performance_improvement_claimed=False)
            snapshot = snapshot_agent(archive, ROOT, files, {
                "model": model, "provider": generation, "provider_contract": contract,
                "integration_revision_sha256": integration["revision_sha256"],
                "frozen_resources_hash": resources[agent], "plan_hash": plan["plan_hash"],
                "global_skill_and_initial_memory_frozen": True,
                "initial_memory": {}, "trial_local_rsi": True,
                "physical_recovery": "live_continue", "test_feedback_to_outer_rsi": False},
                parent_agent_revision=parent, provenance=provenance)
            snapshots[agent] = {"archive_root": str(archive.resolve()),
                "agent_revision": snapshot["agent_revision"], "workspace": str(ROOT)}
        config = {"schema": "fede.eal.agent_research_config.v1",
            "preparation": str(preparation), "materialization": str(materialization),
            "integrations": integrations, "agent_snapshots": snapshots,
            "frozen_resources_hash": resources,
            "provider_failure_policy": "record_trial_and_continue",
            "physical_episode_namespace": output.name + "_" + tag,
            "research_protocol": research_protocol(plan["plan_hash"]),
            "round_ids": {agent: tag + "_H0_" + agent for agent in integrations}}
        path = directory / "research_config.json"
        write_once(path, config)
        # Validate source attachment, body deployments and archived bytes before
        # any model or simulation dispatch. This does not establish task success.
        from fede.eal.research_campaign import validate_research_config
        validate_research_config(config)
        rows.append({"model": model, "config": str(path.resolve()),
                     "campaign_output": str((directory / "campaign").resolve()),
                     "agent_revisions": {a: s["agent_revision"] for a, s in snapshots.items()}})
    if file_sha256(preparation / "plan.json") != original_plan_file_hash:
        raise ValueError("sealed plan changed during preparation")
    manifest = {"schema": "fede.eal.two_model_research_manifest.v1",
        "plan_hash": plan["plan_hash"], "plan_file_sha256": original_plan_file_hash,
        "models": rows, "planned_trajectories_per_model": 144,
        "planned_trajectories_total": 288, "automatic_unknown_request_replay": False,
        "comparison_claim": plan["comparison_claim"],
        "reasoning_settings": {"gpt-6.1-sol": "medium (paper launch default)",
            "deepseek-v4.1-flash": "thinking enabled, high (endpoint supported effort)",
            "same_reasoning_effort_semantics_claimed": False},
        "outer_rsi": "freeze H0 for each complete round; any next version requires sealing plus permitted development evidence; sealed test never feeds tuning",
        "inner_rsi": "frozen detection, replanning, parent-bound TaskProgram repair and live physical recovery",
        "unsupported_codex_hard_output_cap": "advisory target plus measured usage; no fake native enforcement"}
    if prior is not None:
        manifest["prior_campaign"] = {"manifest": str(prior_manifest),
            "manifest_sha256": file_sha256(prior_manifest),
            "previous_results_preserved": True, "same_experimental_round": False,
            "correction_kind": correction_kind,
            "compatibility_evidence": compatibility_evidence,
            "test_programs_memory_or_scores_used_to_optimize_agent": False,
            "engineering_diagnostics_from_previous_run_observed": True,
            "performance_improvement_claimed": False}
    if delta is not None:
        manifest["protocol_delta"] = {"path": str(delta_path), "sha256": file_sha256(delta_path),
            "parent_plan_hash": parent_plan_hash, "physical_matrix_unchanged": True}
    write_once(output / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", required=True, type=Path)
    parser.add_argument("--materialization", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prior-manifest", type=Path,
                        help="Preserved sealed execution; register compatibility correction provenance")
    parser.add_argument("--correction-kind", default="upstream parser and trial failure isolation compatibility")
    parser.add_argument("--compatibility-evidence", default="pinned upstream prompt/parser and independent synthetic regression fixtures")
    args = parser.parse_args(argv)
    result = prepare(args.preparation, args.materialization, args.output,
                     prior_manifest=args.prior_manifest, correction_kind=args.correction_kind,
                     compatibility_evidence=args.compatibility_evidence)
    print(json.dumps({"manifest": str((args.output / "manifest.json").absolute()),
        "plan_hash": result["plan_hash"], "planned_trajectories_total": 288}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
