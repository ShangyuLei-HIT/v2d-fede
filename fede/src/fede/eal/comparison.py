"""Frozen paired design and evidence-based admission for ASPIRE/CaP.

Worlds are sampled once. Each deployment has its own actual robot spec and
content closure; native qualification remains separate from implementation.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections import Counter

from .information_access import ASPIRE_REFERENCE, OFFLINE_DATA_ENGINE, information_contract
from .schema import sha256

TASK_ROBOTS = {"logistics_sorting": "g1_dex3", "tote_exchange": "pal_tiago_dual"}
ROBOTS = ("g1_dex3", "pal_tiago_dual")
AGENTS = ("aspire", "cap")
NATIVE_RECORDING = {"tote_contact_journal_codec": "zstd_command_frames_v1", "sorting_history": "streaming_zstd_v3",
                    "sorting_journal_codec": "jsonl"}

# Explicit native contracts for every task/robot cell.  These identities are
# carried into the frozen plan so a cross-embodiment run cannot silently use
# the task's default controller or contact vocabulary.
BACKEND_MATRIX = {
    ("logistics_sorting", "g1_dex3"): {
        "backend": "isaac_sorting",
        "controller": "g1_amo_balance_and_dex3_native_grasp",
        "contact_contract": "g1_hand_contact_pairs_and_parcel_contacts_v1",
        "cross_embodiment": False,
    },
    ("logistics_sorting", "pal_tiago_dual"): {
        "backend": "isaac_sorting",
        "controller": "tiago_wheel_velocity_and_dual_arm_position_sorting",
        "contact_contract": "tiago_finger_palm_and_parcel_contacts_v1",
        "cross_embodiment": True,
    },
    ("tote_exchange", "pal_tiago_dual"): {
        "backend": "isaac_tote_exchange",
        "controller": "tiago_wheel_velocity_and_dual_arm_position_tote",
        "contact_contract": "tiago_finger_palm_tote_and_ground_contacts_v2",
        "environment_support_policy": "ground_only_no_elevation",
        "cross_embodiment": False,
    },
    ("tote_exchange", "g1_dex3"): {
        "backend": "isaac_tote_exchange",
        "controller": "g1_amo_balance_and_dual_arm_tote",
        "contact_contract": "g1_hand_tote_and_ground_contacts_v2",
        "environment_support_policy": "ground_only_no_elevation",
        "cross_embodiment": True,
    },
}


def native_recording_options(plan, task):
    if task == "tote_exchange":
        return {"journal_codec": plan.get("native_recording", {}).get("tote_contact_journal_codec", "jsonl")}
    return {"sorting_history": plan.get("native_recording", {}).get("sorting_history", "legacy_json_v1"),
            "sorting_journal_codec": plan.get("native_recording", {}).get("sorting_journal_codec", "jsonl")}


def native_recording_matches(plan, task, request):
    defaults = {"journal_codec": "jsonl", "sorting_history": "legacy_json_v1", "sorting_journal_codec": "jsonl"}
    return all(request.get(key, defaults[key]) == value for key, value in native_recording_options(plan, task).items())

CONDITIONS = {
    "aspire": {"agent_profile": ASPIRE_REFERENCE, "condition_id": "aspire_pinned_upstream",
               "information_boundary": "pinned_upstream_observations_and_tools",
               "action_boundary": "pinned_upstream_actions_lowered_to_native", "boundary_pin_required": True},
    "cap": {"agent_profile": OFFLINE_DATA_ENGINE, "condition_id": "fede_offline_data_engine",
            "information_boundary": "world_fact_and_robot_observable_with_scene_task_controller_context",
            "action_boundary": "native_physical_actions_and_frozen_predicates", "boundary_pin_required": False},
}
COMPARISON_CLAIM = {"kind": "system_generation_under_distinct_information_conditions",
                    "same_information_boundary": False, "same_upstream_benchmark": False,
                    "pooled_success_rate": False, "default_training_export_profile": "online_runtime"}
UNIT_FIELDS = ("input_tokens", "output_tokens", "provider_calls", "high_level_decisions", "sim_seconds",
               "policy_wall_seconds", "native_commands")
SHARED_FIELDS = ("setup_wall_seconds", "finalize_wall_seconds", "provider_timeout_seconds",
                 "max_output_tokens_per_call", "max_input_tokens_per_call", "watchdog_grace_seconds")


def _positive(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(label + " must be a positive integer")
    return value


def derived_seed(root_seed, *parts):
    """Stable seed independent of agent, robot, process, and Python hash salt."""
    if type(root_seed) is not int or not 0 <= root_seed < 2**64:
        raise ValueError("root_seed must be uint64")
    material = json.dumps(["eal.comparison.seed.v1", root_seed, *parts], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(material.encode()).digest()[:8], "big")


def validate_config(value):
    config = copy.deepcopy(value)
    if config.get("schema") != "fede.eal.comparison_config.v2":
        raise ValueError("unsupported comparison config")
    if not isinstance(config.get("campaign_id"), str) or not config["campaign_id"]:
        raise ValueError("campaign_id required")
    derived_seed(config["root_seed"])
    agents = config["agents"]
    if (agents not in (list(AGENTS), ["cap"]) or config["robots"] != list(ROBOTS)
            or config["tasks"] != list(TASK_ROBOTS) or config["repetitions"] != 3):
        raise ValueError("comparison must contain two agents, two tasks, two robots and three repetitions")
    if config.get("conditions") != {agent: CONDITIONS[agent] for agent in agents} or config.get("comparison_claim") != COMPARISON_CLAIM:
        raise ValueError("comparison information conditions must remain explicit and distinct")
    scenes = config["scenes"]
    if (len(scenes) != 6 or [row["slot"] for row in scenes] != list(range(1, 7))
            or [row["horizon"] for row in scenes] != ["short"] * 5 + ["long"]):
        raise ValueError("each task requires five short scenes and one long scene")
    if config["split"] not in {"test", "dev"}:
        raise ValueError("comparison split must be test or dev")
    if "provider_wait_policy" in config:
        from .provider_wait_clock import validate_provider_wait_policy
        validate_provider_wait_policy(config["provider_wait_policy"])
    if any(row["profile"] not in {"clean", "randomized", "stress"} for row in scenes):
        raise ValueError("unsupported scene profile")
    for task in TASK_ROBOTS:
        unit = config["unit_budgets"][task]
        if set(unit) != set(UNIT_FIELDS):
            raise ValueError("unit budget fields differ")
        for key, number in unit.items():
            _positive(number, key)
    if set(config["shared_budget"]) != set(SHARED_FIELDS):
        raise ValueError("shared budget fields differ")
    for key, number in config["shared_budget"].items():
        _positive(number, key)
    expected_fairness = {
        "same_world_and_inventory_across_agents_and_robots": True,
        "same_effective_budget_across_agents": True,
        "scene_resampling_between_repetitions": False,
        "reset_between_targets_in_long_episode": False,
        "revision_changes_during_campaign": False,
        "information_access_per_condition": True,
        "record_world_and_robot_channels_separately": True,
        "automatic_retries_in_primary_metric": False,
    }
    if config["fairness"] != expected_fairness:
        raise ValueError("comparison fairness contract differs")
    return config


def budget_for(config, task, target_count, physics_hz):
    """Budget scales with frozen physical work, including all long-task targets.

    These are ceilings, not runtime predictions. Native command count, physics
    ticks, policy calls, and facade ticks are distinct and must be acknowledged
    by a future integration. No old worker default may silently replace them.
    """
    _positive(target_count, "target_count")
    _positive(physics_hz, "physics_hz")
    unit, shared = config["unit_budgets"][task], config["shared_budget"]
    budget = {key: unit[key] * target_count for key in UNIT_FIELDS}
    budget.update(shared)
    budget["finalize_wall_seconds"] *= target_count
    budget["total_tokens"] = budget["input_tokens"] + budget["output_tokens"]
    budget["physics_hz"] = physics_hz
    budget["physics_ticks"] = budget["sim_seconds"] * physics_hz
    if budget["native_commands"] < budget["physics_ticks"]:
        raise ValueError("native command ceiling cannot cover worst-case one-tick actions")
    budget["facade_ticks"] = budget["native_commands"]
    budget["facade_plan_calls"] = budget["native_commands"]
    budget["block_timeout_seconds"] = budget["policy_wall_seconds"]
    budget["attempt_timeout_seconds"] = budget["policy_wall_seconds"]
    budget["process_wall_seconds"] = (budget["policy_wall_seconds"] + budget["setup_wall_seconds"]
                                      + budget["finalize_wall_seconds"] + budget["watchdog_grace_seconds"])
    budget["calibration_status"] = config["budget_status"]
    if "provider_wait_policy" in config:
        from .provider_wait_clock import validate_provider_wait_policy
        budget["provider_wait_policy"] = validate_provider_wait_policy(config["provider_wait_policy"])
    # The first provider request must fit its conservative input reservation.
    if (budget["input_tokens"] < budget["max_input_tokens_per_call"]
            or budget["output_tokens"] < budget["max_output_tokens_per_call"]
            or budget["provider_timeout_seconds"] >= budget["policy_wall_seconds"]):
        raise ValueError("episode cannot fit even one bounded provider call")
    return budget


def work_order(task, horizon, spec, *, seed):
    """Freeze exact target identities before either policy observes the scene."""
    native = spec["task_binding"]["native_manifest"]
    if task == "logistics_sorting":
        inventory = sorted(native["objects"])
        ids = inventory if horizon == "long" else [inventory[derived_seed(seed, "target") % len(inventory)]]
        targets = [{"target_id": identity, "entity_id": identity} for identity in ids]
        operation = "empty_entire_supply_to_conveyor" if horizon == "long" else "one_parcel_to_conveyor"
        final_checks = ["every_target_physically_on_conveyor_or_native_retired",
                        "scanner_contract_passed_for_every_target", "no_damage_or_terminal_safety_failure"]
        if horizon == "long":
            final_checks.append("supply_fixture_empty_of_initial_inventory")
    else:
        bins = native["bins"]
        from .scenes.tote_floor_reach import validate_floor_projection
        projection = validate_floor_projection(native["task_spec"])
        shelf = sorted((item for item in bins if item.get("shelf_slot_id")), key=lambda b: b["shelf_slot_id"])
        if not shelf:
            raise ValueError("tote comparison requires explicit complete shelf inventory")
        selected = ([next(b for b in shelf if b["id"] == t["old_bin_id"]) for t in projection["selected_targets"]]
                    if projection else shelf if horizon == "long" else [next(b for b in shelf if b["id"] == "loaded_tote")])
        goals = {g["old_bin_id"]: g for g in native["task_spec"]["goal"].get("targets", [])}
        default_goal = native["task_spec"]["goal"]
        targets = [{"target_id": item["physical_tote_id"], "entity_id": item["id"],
                    "slot_id": item["shelf_slot_id"], "tote_code": item["code"],
                    "replacement_entity_ids": list(goals.get(item["id"], default_goal)["spare_bin_ids"]),
                    "reserve_id": goals.get(item["id"], default_goal)["reserve_id"],
                    "destination_id": goals.get(item["id"], default_goal)["destination_id"],
                    "product_ids": [p["id"] for p in native["products"] + native.get("inventory_products", [])
                                    if p["belongs_to"] == item["id"]]} for item in selected]
        inventory = [item["physical_tote_id"] for item in shelf]
        operation = "exchange_every_initial_shelf_tote" if horizon == "long" else "one_tote_exchange"
        if projection:
            operation = "exchange_authored_floor_reachable_subset"
        final_checks = ["each_old_tote_delivered_with_its_original_products",
                        "distinct_empty_replacement_stable_in_each_original_slot",
                        "each_slot_has_unique_acknowledged_terminal_transaction",
                        "all_targets_still_satisfy_conditions_at_same_final_boundary",
                        "no_damage_or_terminal_safety_failure"]
    projection = projection if task == "tote_exchange" else None
    if ((not targets and not projection) or len({item["target_id"] for item in targets}) != len(targets)):
        raise ValueError("empty or duplicate physical target roster")
    order = {"schema": "fede.eal.comparison_work_order.v1", "task": task, "horizon": horizon,
            "operation": operation, "targets": targets, "target_count": len(targets),
            "initial_inventory_ids": inventory, "final_checks": final_checks,
            "continuous_native_episode": True, "reset_between_targets": False,
            "task_success_requires": "all_targets_and_global_final_state",
            "partial_completion_metric": "completed_targets / target_count"}
    if projection:
        by_old = {b["id"]:b for b in bins}
        requested = projection["requested_goal"].get("targets") or [projection["requested_goal"]]
        order.update(evaluation_scope=projection["evaluation_scope"],
            requested_target_ids=[by_old[t["old_bin_id"]]["physical_tote_id"] for t in requested],
            skipped_targets=[{**copy.deepcopy(t),"target_id":by_old[t["old_bin_id"]]["physical_tote_id"]}
                             for t in projection["skipped_targets"]],
            projection_sha256=projection["projection_sha256"],
            no_eligible_targets=not targets,
            partial_completion_metric="completed_selected_targets / selected_target_count" if targets else None,
            historical_entire_shelf_task_success_claimed=False)
    return order


def deployment_work_order(scene, deployment):
    """New deployments freeze their own roster; old plans retain scene order."""
    return deployment.get("work_order", scene["work_order"])


def _scene_blockers(task, horizon, spec, order):
    reasons = []
    if task == "tote_exchange" and horizon == "long":
        native = spec["task_binding"]["native_manifest"]
        spares = native["task_spec"]["goal"]["spare_bin_ids"]
        if len(spares) < order["target_count"]:
            reasons.append({"code": "insufficient_distinct_spares", "available": len(spares),
                            "required": order["target_count"]})
        from .scenes.tote_full_shelf import full_shelf_binding_report
        report = full_shelf_binding_report(native)
        reasons.extend({"code": code} for code in report["errors"])
    return reasons


def build_comparison(config, *, sampler=None):
    """Sample 12 worlds once; expand to 24 deployments and 144 paired episodes."""
    from .scenes.contracts import scene_spec_hash, validate_scene_spec
    from .scenes.generator import sample_scene
    from .scenes.catalog import compilation_inputs

    config = validate_config(config)
    source_identity = compilation_inputs()
    sampler = sampler or sample_scene
    scenes, deployments, episodes, specs = [], [], [], {}
    for task, template_robot in TASK_ROBOTS.items():
        for slot in config["scenes"]:
            scene_id = f"{task}_s{slot['slot']:02d}"
            seed = derived_seed(config["root_seed"], task, slot["slot"], "world")
            spec = sampler(task=task, robot=template_robot, seed=seed, profile=slot["profile"],
                           split=config["split"], repetition=0, candidate_index=0)
            if task == "tote_exchange" and slot["horizon"] == "long":
                from .scenes.tote_full_shelf import prepare_full_shelf_spec
                spec = prepare_full_shelf_spec(spec)
            if task == "tote_exchange":
                from .scenes.tote_access import prepare_common_access_spec
                spec = prepare_common_access_spec(spec)
                from .scenes.tote_mass import prepare_mass_provenance
                spec = prepare_mass_provenance(spec)
            validate_scene_spec(spec)
            order = work_order(task, slot["horizon"], spec, seed=seed)
            budget = budget_for(config, task, order["target_count"], spec["initialization"]["physics_hz"])
            specs[scene_id] = spec
            spec_hash = scene_spec_hash(spec)
            scenes.append({"scene_id": scene_id, "task": task, "slot": slot["slot"],
                           "horizon": slot["horizon"], "seed": seed, "profile": slot["profile"],
                           "template_robot": template_robot, "scene_spec_hash": spec_hash,
                           "scene_spec_ref": f"scene_specs/{scene_id}.json", "work_order": order,
                           "work_order_hash": sha256(order), "budget": budget,
                           "blockers": _scene_blockers(task, slot["horizon"], spec, order)})
            for robot in ROBOTS:
                from .scenes.embodiments import deploy_scene_spec
                deployment_spec = deploy_scene_spec(spec, robot)
                validate_scene_spec(deployment_spec)
                deployed_order = work_order(task, slot["horizon"], deployment_spec, seed=seed)
                eligible_count = deployed_order["target_count"]
                deployment_id = scene_id + "__" + robot
                backend_requirement = copy.deepcopy(BACKEND_MATRIX[(task, robot)])
                specs[deployment_id] = deployment_spec
                deployments.append({"deployment_id": deployment_id, "scene_id": scene_id,
                    "robot": robot, "scene_spec_hash": spec_hash,
                    "deployment_spec_hash": scene_spec_hash(deployment_spec),
                    "backend_requirement": backend_requirement,
                    "deployment_spec_ref": f"scene_specs/{deployment_id}.json",
                    "work_order":deployed_order,"work_order_hash":sha256(deployed_order),
                    "source_work_order_hash":sha256(order),
                    "target_condition":"authored_floor_reachable_subset_v1" if deployed_order != order else "source_work_order_unchanged",
                    "cross_robot_identical_target_roster":deployed_order == order,
                    "budget": budget_for(config, task, eligible_count,
                                         deployment_spec["initialization"]["physics_hz"]) if eligible_count else None,
                    "status": "native_qualification_required" if eligible_count else "no_eligible_targets",
                    "scene_manifest_ref": None, "qualification_ref": None,
                    "requires": ["correct_robot_usd_and_live_controller", "native_rgbd_and_proprioception",
                                 "per_target_ik_and_contact", "task_specific_native_grader",
                                 "cold_reset_and_initialization_hash", "budget_pilot"]})
                for repetition in range(3):
                    pair_id = f"{deployment_id}__r{repetition + 1}"
                    for agent in config["agents"]:
                        condition = config["conditions"][agent]
                        episodes.append({"episode_id": pair_id + "__" + agent, "pair_id": pair_id,
                            "agent": agent, "task": task, "robot": robot, "scene_id": scene_id,
                            "agent_profile": condition["agent_profile"], "condition_id": condition["condition_id"],
                            "condition_hash": sha256(condition),
                            "information_contract": information_contract(condition["agent_profile"]),
                            "deployment_id": deployment_id, "repetition": repetition + 1,
                            "horizon": slot["horizon"], "scene_spec_hash": spec_hash,
                            "scene_seed": seed, "execution_seed": derived_seed(seed, repetition, "execution"),
                            "agent_seed": derived_seed(seed, repetition, "agent"),
                            "work_order_hash": sha256(deployed_order), "budget_hash": sha256(deployments[-1]["budget"]),
                            "launchable":bool(eligible_count),"target_condition":deployments[-1]["target_condition"],
                            "launch_order": list(config["agents"] if repetition % 2 == 0 else reversed(config["agents"]))})
    if compilation_inputs() != source_identity:
        raise ValueError("scene preparation source/configuration changed during matrix generation")
    plan = {"schema": "fede.eal.comparison_plan.v2", "campaign_id": config["campaign_id"],
            "preparation_source_hash": sha256(source_identity),
            "config": config, "scenes": scenes, "deployments": deployments, "episodes": episodes,
            "comparison_claim": copy.deepcopy(COMPARISON_CLAIM),
            "native_recording": copy.deepcopy(NATIVE_RECORDING),
            "counts": {"worlds": 12, "robot_deployments": 24, "paired_trials": 72,
                       "trajectories_per_agent": 72, "total_trajectories": 72 * len(config["agents"]),
                       "short_per_agent": 60, "long_per_agent": 12},
            "native_execution": False, "policy_generation": False, "readiness": "qualification_required"}
    plan["plan_hash"] = sha256(plan)
    validate_plan(plan)
    return plan, specs


def validate_plan(plan):
    if plan.get("schema") != "fede.eal.comparison_plan.v2":
        raise ValueError("unsupported comparison plan")
    if sha256({key: value for key, value in plan.items() if key != "plan_hash"}) != plan.get("plan_hash"):
        raise ValueError("comparison plan changed")
    config = validate_config(plan["config"])
    if plan.get("comparison_claim") != COMPARISON_CLAIM:
        raise ValueError("plan cannot claim matched information or pooled benchmark scores")
    if "native_recording" in plan:
        from .native_journal_codec import validate_journal_codec
        from .native_history_stream import validate_sorting_history
        recording = plan["native_recording"]
        if not isinstance(recording, dict) or set(recording) - set(NATIVE_RECORDING):
            raise ValueError("unsupported native recording protocol")
        validate_journal_codec(recording.get("tote_contact_journal_codec", "jsonl"))
        validate_sorting_history(recording.get("sorting_history", "legacy_json_v1"))
        if recording.get("sorting_journal_codec", "jsonl") not in {"jsonl", "compact_delta_v1", "zstd_rows_v1"}:
            raise ValueError("unsupported sorting native journal codec")
    scenes = {row["scene_id"]: row for row in plan["scenes"]}
    deployments = {row["deployment_id"]: row for row in plan["deployments"]}
    rows = plan["episodes"]
    agents = config["agents"]
    total = 72 * len(agents)
    if (len(scenes) != 12 or len(deployments) != 24 or len(rows) != total
            or len({row["episode_id"] for row in rows}) != total):
        raise ValueError("comparison matrix incomplete or duplicate")
    for deployment in deployments.values():
        task = scenes[deployment["scene_id"]]["task"]
        expected_backend = BACKEND_MATRIX.get((task, deployment.get("robot")))
        if expected_backend is None or deployment.get("backend_requirement") != expected_backend:
            raise ValueError("deployment native backend contract differs from frozen task/robot cell")
        source_scene = scenes[deployment["scene_id"]]
        selected_order = deployment_work_order(source_scene, deployment)
        if "work_order" in deployment:
            if deployment.get("work_order_hash") != sha256(selected_order):
                raise ValueError("deployment work order hash changed")
            selected_ids = [t["target_id"] for t in selected_order["targets"]]
            if selected_order.get("evaluation_scope") == "floor_reachable_subset_v1":
                skipped = [t["target_id"] for t in selected_order["skipped_targets"]]
                requested = [t["target_id"] for t in source_scene["work_order"]["targets"]]
                if (deployment.get("robot") != "g1_dex3" or task != "tote_exchange"
                        or len(set(selected_ids)) != len(selected_ids) or len(set(skipped)) != len(skipped)
                        or set(selected_ids) & set(skipped) or set(selected_ids) | set(skipped) != set(requested)
                        or selected_order["requested_target_ids"] != requested
                        or deployment.get("target_condition") != "authored_floor_reachable_subset_v1"):
                    raise ValueError("deployment floor selection is not the exact requested target partition")
            elif selected_order != source_scene["work_order"]:
                raise ValueError("deployment changed targets without an authored floor selection")
            if selected_order["target_count"] != len(selected_ids):
                raise ValueError("deployment target denominator changed")
            if not selected_ids and (deployment.get("status") != "no_eligible_targets" or deployment.get("budget") is not None):
                raise ValueError("empty floor deployment must remain blocked without an execution budget")
    for task, template_robot in TASK_ROBOTS.items():
        for slot in config["scenes"]:
            scene_id = f"{task}_s{slot['slot']:02d}"
            scene = scenes.get(scene_id, {})
            if (scene.get("task") != task or scene.get("slot") != slot["slot"]
                    or scene.get("template_robot") != template_robot
                    or scene.get("horizon") != slot["horizon"] or scene.get("profile") != slot["profile"]
                    or scene.get("seed") != derived_seed(config["root_seed"], task, slot["slot"], "world")):
                raise ValueError("scene differs from frozen factorial design")
            order = scene["work_order"]
            identities = [target["target_id"] for target in order["targets"]]
            if (not identities or len(set(identities)) != len(identities)
                    or order["target_count"] != len(identities)
                    or order["reset_between_targets"] is not False
                    or order["continuous_native_episode"] is not True
                    or order["horizon"] != scene["horizon"]
                    or scene["work_order_hash"] != sha256(order)):
                raise ValueError("work order does not preserve its physical target roster")
            if slot["horizon"] == "short" and len(identities) != 1:
                raise ValueError("short scene requires exactly one target")
            if slot["horizon"] == "long" and set(identities) != set(order["initial_inventory_ids"]):
                raise ValueError("long scene must include the entire initial inventory")
    expected = {(task, robot, slot, repeat, agent) for task in TASK_ROBOTS for robot in ROBOTS
                for slot in range(1, 7) for repeat in range(1, 4) for agent in agents}
    observed = set()
    pairs = {}
    for row in rows:
        condition = config["conditions"].get(row["agent"])
        if (condition is None or row.get("condition_id") != condition["condition_id"]
                or row.get("agent_profile") != condition["agent_profile"]
                or row.get("condition_hash") != sha256(condition)
                or row.get("information_contract") != information_contract(condition["agent_profile"])):
            raise ValueError("episode information condition differs from frozen agent condition")
        scene = scenes[row["scene_id"]]
        deployment = deployments[row["deployment_id"]]
        selected_order = deployment_work_order(scene, deployment)
        if (deployment["scene_id"] != scene["scene_id"] or deployment["robot"] != row["robot"]
                or row["task"] != scene["task"] or row["scene_seed"] != scene["seed"]
                or row["horizon"] != scene["horizon"] or row["scene_spec_hash"] != scene["scene_spec_hash"]
                or row["budget_hash"] != sha256(deployment.get("budget", scene["budget"]))
                or row["work_order_hash"] != sha256(selected_order)
                or row.get("launchable", True) != bool(selected_order["target_count"])):
            raise ValueError("episode differs from frozen scene/work/budget")
        if (row["agent_seed"] != derived_seed(scene["seed"], row["repetition"] - 1, "agent")
                or row["execution_seed"] != derived_seed(scene["seed"], row["repetition"] - 1, "execution")):
            raise ValueError("repeat seed differs from frozen plan")
        if scene["budget"] != budget_for(config, scene["task"], scene["work_order"]["target_count"],
                                          scene["budget"]["physics_hz"]):
            raise ValueError("episode budget not derived from full target count")
        if ("budget" in deployment and selected_order["target_count"] and deployment["budget"] != budget_for(
                config, scene["task"], selected_order["target_count"], deployment["budget"]["physics_hz"])):
            raise ValueError("deployment budget not derived from actual physics clock")
        observed.add((row["task"], row["robot"], scene["slot"], row["repetition"], row["agent"]))
        pairs.setdefault(row["pair_id"], []).append(row)
    if observed != expected or len(pairs) != 72:
        raise ValueError("comparison matrix differs from required factorial design")
    for pair in pairs.values():
        if len(pair) != len(agents) or {row["agent"] for row in pair} != set(agents):
            raise ValueError("unpaired comparison trial")
        condition_fields = {"agent", "episode_id", "agent_profile", "condition_id", "condition_hash", "information_contract"}
        if len(pair) == 2 and ({k: v for k, v in pair[0].items() if k not in condition_fields}
                != {k: v for k, v in pair[1].items() if k not in condition_fields}):
            raise ValueError("agents do not share the exact frozen trial")
    return plan


def admission_report(plan, *, integrations=None, qualifications=None, calibrations=None):
    """Describe blockers before launch; this never certifies a new robot/task.

    Integration descriptions are budget acknowledgements, not native proof.
    Native support and qualification are independently required even when an
    agent claims it can handle every task.
    """
    validate_plan(plan)
    integrations = integrations or {}
    qualifications = qualifications or {}
    calibrations = calibrations or {}
    issues = []
    for deployment in plan["deployments"]:
        scene = next(row for row in plan["scenes"] if row["scene_id"] == deployment["scene_id"])
        if deployment.get("status") == "no_eligible_targets":
            issues.append({"scope":deployment["deployment_id"],"code":"no_eligible_targets",
                           "skipped_targets":deployment_work_order(scene,deployment).get("skipped_targets",[])})
            continue
        proof = qualifications.get(deployment["deployment_id"])
        qualified = False
        if proof:
            try:
                from .comparison_campaign import verify_deployment
                verify_deployment(plan, deployment, proof)
                qualified = True
            except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
                issues.append({"scope": deployment["deployment_id"], "code": "native_qualification_invalid",
                               "reason": str(exc)})
        else:
            issues.append({"scope": deployment["deployment_id"], "code": "native_qualification_required"})
        for agent in plan["config"]["agents"]:
            calibration = calibrations.get(deployment["deployment_id"])
            if isinstance(calibration, dict):
                calibration = calibration.get(agent)
            calibration = calibration or calibrations.get(deployment["deployment_id"] + "__" + agent)
            scope = deployment["deployment_id"] + "/" + agent
            if calibration and qualified and integrations.get(agent, {}).get("revision_sha256"):
                try:
                    from .native_calibration import load_calibration
                    load_calibration(calibration, budget=deployment.get("budget", scene["budget"]), task=scene["task"],
                        robot=deployment["robot"], plan_hash=plan["plan_hash"],
                        horizon=scene["horizon"], target_count=deployment_work_order(scene,deployment)["target_count"],
                        journal_codec=native_recording_options(plan, scene["task"]).get("journal_codec", "jsonl"),
                        sorting_history=native_recording_options(plan, scene["task"]).get("sorting_history", "legacy_json_v1"),
                        agent_profile=plan["config"]["conditions"][agent]["agent_profile"],
                        agent_revision_sha256=integrations[agent]["revision_sha256"])
                except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
                    issues.append({"scope": scope, "code": "budget_calibration_invalid", "reason": str(exc)})
            else:
                issues.append({"scope": scope, "code": "budget_calibration_required"})
    for scene in plan["scenes"]:
        issues.extend({"scope": scene["scene_id"], **reason} for reason in scene["blockers"])
    for agent in plan["config"]["agents"]:
        integration = integrations.get(agent)
        if not integration:
            issues.append({"scope": agent, "code": "agent_integration_not_attached"})
            continue
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(integration.get("revision_sha256", ""))):
            issues.append({"scope": agent, "code": "agent_revision_not_frozen"})
        if integration.get("plan_hash") != plan["plan_hash"]:
            issues.append({"scope": agent, "code": "agent_plan_hash_mismatch"})
        condition = plan["config"]["conditions"][agent]
        if (integration.get("agent_profile") != condition["agent_profile"]
                or integration.get("condition_id") != condition["condition_id"]
                or integration.get("condition_hash") != sha256(condition)):
            issues.append({"scope": agent, "code": "agent_information_condition_not_acknowledged"})
        if condition["boundary_pin_required"]:
            pin = integration.get("upstream_boundary") or {}
            if (not isinstance(pin, dict) or not pin.get("repository") or not pin.get("revision")
                    or any(not re.fullmatch(r"sha256:[0-9a-f]{64}", str(pin.get(field, ""))) for field in
                           ("information_contract_sha256", "action_contract_sha256"))):
                issues.append({"scope": agent, "code": "aspire_upstream_boundary_not_pinned"})
        for deployment in plan["deployments"]:
            scene = next(row for row in plan["scenes"] if row["scene_id"] == deployment["scene_id"])
            budget = deployment.get("budget", scene["budget"])
            acknowledgements = integration.get("effective_budget_hashes", {})
            acknowledged = acknowledgements.get(deployment["deployment_id"])
            if acknowledged is None and budget == scene["budget"]:
                acknowledged = acknowledgements.get(scene["scene_id"])
            if acknowledged != sha256(budget):
                issues.append({"scope": agent + "/" + deployment["deployment_id"], "code": "effective_budget_not_acknowledged"})
        try:
            from .comparison_campaign import verify_integration
            verify_integration(plan, agent, integration)
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            issues.append({"scope": agent, "code": "agent_entrypoint_invalid", "reason": str(exc)})
    return {"schema": "fede.eal.comparison_admission.v1", "plan_hash": plan["plan_hash"],
            "ready_to_launch": not issues, "status": "blocked" if issues else "ready",
            "counts": plan["counts"], "blocker_counts": dict(Counter(row["code"] for row in issues)),
            "conditions": copy.deepcopy(plan["config"]["conditions"]),
            "comparison_claim": copy.deepcopy(COMPARISON_CLAIM),
            "blockers": issues, "native_execution": False, "agent_requests_sent": 0}


def conditioned_summary(plan, rows):
    """Report separate agent conditions; never pool unequal information regimes."""
    from .comparison_outcomes import comparison_summary

    validate_plan(plan)
    expected = {row["episode_id"]: row for row in plan["episodes"]}
    received, seen = {agent: [] for agent in plan["config"]["agents"]}, set()
    for row in rows:
        identity = row.get("episode_id")
        if identity not in expected or identity in seen:
            raise ValueError("unknown or duplicate comparison episode")
        seen.add(identity)
        frozen = expected[identity]
        if any(row.get(key) != frozen[key] for key in ("agent_profile", "condition_id", "condition_hash")):
            raise ValueError("result information condition differs from frozen episode")
        received[frozen["agent"]].append(row)
    return {"schema": "fede.eal.conditioned_comparison_summary.v1", "plan_hash": plan["plan_hash"],
            "comparison_claim": copy.deepcopy(COMPARISON_CLAIM), "pooled_success_rate": None,
            "conditions": {agent: {"condition": copy.deepcopy(plan["config"]["conditions"][agent]),
                           "metrics": comparison_summary(
                               [row["episode_id"] for row in plan["episodes"] if row["agent"] == agent],
                               received[agent])} for agent in plan["config"]["agents"]}}


class WorkBudget:
    """Reserve a complete next work unit before its first call or native action.

    Integration must supply actual combined usage (including cached, failed,
    perception, repair, and retry requests); wall uses monotonic elapsed time.
    Uncertain work retains its reservation until its usage is recovered.
    """

    def __init__(self, budget):
        self.limits = {key: _positive(budget[key], key) for key in UNIT_FIELDS}
        self.used = dict.fromkeys(UNIT_FIELDS, 0)
        self.pending = {}

    def reserve(self, unit_id, requirement):
        if not isinstance(unit_id, str) or not unit_id or unit_id in self.pending:
            raise ValueError("work unit needs a new nonempty identity")
        if set(requirement) != set(UNIT_FIELDS):
            raise ValueError("complete work-unit budget reservation required")
        amounts = {key: _positive(requirement[key], key) for key in UNIT_FIELDS}
        remaining = {key: self.limits[key] - self.used[key]
                     - sum(row[key] for row in self.pending.values()) for key in UNIT_FIELDS}
        if any(amounts[key] > remaining[key] for key in UNIT_FIELDS):
            raise RuntimeError("budget_insufficient_before_work_unit:" + unit_id)
        self.pending[unit_id] = amounts
        return copy.deepcopy(amounts)

    def settle(self, unit_id, actual):
        reservation = self.pending[unit_id]
        if set(actual) != set(UNIT_FIELDS):
            raise ValueError("actual usage counters missing")
        for key, number in actual.items():
            if (isinstance(number, bool) or not isinstance(number, (int, float))
                    or not math.isfinite(number) or number < 0 or number > reservation[key]):
                raise ValueError("invalid or overrun budget usage:" + key)
            if key not in {"policy_wall_seconds", "sim_seconds"} and type(number) is not int:
                raise ValueError("token/call/command usage requires exact integer counts")
        for key, number in actual.items():
            self.used[key] += number
        del self.pending[unit_id]
