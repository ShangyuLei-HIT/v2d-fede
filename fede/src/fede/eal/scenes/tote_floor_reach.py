"""Author a G1 floor-only target roster before its episode is frozen.

The complete inventory and both information channels remain present. An IK
miss is unknown, never a proof of unreachability or a reason to skip a target.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import math
from functools import lru_cache
from pathlib import Path

from ..schema import sha256

SCHEMA = "fede.eal.tote_floor_target_projection.v1"
SCOPE = "floor_reachable_subset_v1"


def inventory_geometry_hash(native):
    """Bind authored reach inputs without including compiler-added evidence."""
    keys = ("id","position_xyz","rotation_xyzw","half_extents_xyz","belongs_to","position_local_xyz")
    return sha256({group:[{key:row[key] for key in keys if key in row} for row in native.get(group,[])]
                   for group in ("bins","products","inventory_products")})


def validate_floor_projection(task, native=None):
    """Validate the declared partition; this never certifies native motion."""
    audit = task.get("floor_target_projection")
    if audit is None:
        return None
    if (task.get("evaluation_scope") != SCOPE or audit.get("schema") != SCHEMA
            or audit.get("evaluation_scope") != SCOPE
            or audit.get("projection_sha256") != sha256({k:v for k,v in audit.items() if k != "projection_sha256"})
            or audit.get("requested_goal_sha256") != sha256(audit.get("requested_goal"))):
        raise ValueError("invalid frozen floor target projection scope or hash")
    if native is not None and audit.get("inventory_geometry_sha256") != inventory_geometry_hash(native):
        raise ValueError("floor reach projection no longer matches its authored inventory geometry")
    requested = audit["requested_goal"].get("targets") or [audit["requested_goal"]]
    wanted = {t["old_bin_id"]:t for t in requested}
    if len(wanted) != len(requested) or len({t["slot_id"] for t in requested}) != len(requested):
        raise ValueError("floor requested targets must have unique physical identities")
    selected = audit["selected_targets"]
    skipped = audit["skipped_targets"]
    kept = [t["old_bin_id"] for t in selected]
    omitted = [t["old_bin_id"] for t in skipped]
    if (len(set(kept)) != len(kept) or len(set(omitted)) != len(omitted)
            or set(kept) & set(omitted) or set(kept) | set(omitted) != set(wanted)
            or any(t != wanted[t["old_bin_id"]] for t in selected)):
        raise ValueError("selected and skipped floor targets are not an exact requested partition")
    for row in skipped:
        proof = row.get("reason", {})
        qualified = audit["target_qualifications"].get(row["old_bin_id"], {})
        required, bound = proof.get("required_palm_height_m"), proof.get("maximum_native_floor_palm_height_m")
        if (row.get("status") != "proven_floor_unreachable" or qualified.get("status") != "proven_floor_unreachable"
                or qualified.get("reason") != proof or row.get("slot_id") != wanted[row["old_bin_id"]]["slot_id"]
                or proof.get("code") != "native_floor_palm_height_upper_bound"
                or type(required) not in (float,int) or type(bound) not in (float,int)
                or not math.isfinite(required) or not math.isfinite(bound) or required <= bound + .004):
            raise ValueError("unknown or unproven floor target cannot be skipped")
    products = audit["inventory_product_ids"]
    bins = audit["inventory_bin_ids"]
    if (len(set(products)) != len(products) or len(set(bins)) != len(bins)
            or not set(task["goal"]["product_ids"]) <= set(products)):
        raise ValueError("floor projection must retain a unique complete inventory")
    if selected:
        actual = task["goal"].get("targets") or [task["goal"]]
        if actual != selected or set(task["goal"]["product_ids"]) != {p for t in selected for p in t["product_ids"]}:
            raise ValueError("frozen selected native goal differs from its authoring projection")
    elif audit.get("status") != "no_eligible_targets":
        raise ValueError("empty floor projection must block native execution explicitly")
    return audit


@lru_cache(maxsize=8)
def _source_model(identity):
    from .embodiments import BENCHMARK, native_profile
    from ..g1_kinematics import G1Kinematics
    from ..g1_tote_grasp_probe import G1ToteGraspProbe
    import json

    profile = native_profile("g1_dex3")
    probe = object.__new__(G1ToteGraspProbe)
    probe.profile = profile
    probe.calibration = json.loads((BENCHMARK / "assets/robot/calibration.json").read_text())
    return G1Kinematics(), profile, probe


@lru_cache(maxsize=256)
def _assess_target(tote_json, identity):
    import json
    import numpy as np
    from scipy.spatial.transform import Rotation
    from .catalog import sorting_runtime_contract

    kin, profile, prototype = _source_model(identity)
    probe = copy.copy(prototype)
    probe.tote = json.loads(tote_json)
    frames = probe._grasp_targets(outside=0.)
    physics = sorting_runtime_contract()["runtime_settings"]["effective"]["physics"]
    # Every native-valid floor pose already obeys this unchanged hard guard.
    # The triangle inequality then bounds every waist/base/arm orientation;
    # this is deliberately more conservative than nominal standing FK.
    torso_radius = sum(float(np.linalg.norm(fixed[:3,3])) +
        sum(2*float(np.linalg.norm(anchor)) for _,_,anchor in moving)
        for fixed,moving in kin.native_torso_chain)
    bounds = {side:float(physics["max_base_height"] + torso_radius +
        np.linalg.norm(arm.shoulder) + arm.reach) for side,arm in kin.arms.items()}
    violations = [(side,float(target["position"][2]),bounds[side]) for side,target in frames.items()
                  if target["position"][2] > bounds[side]+.004]
    common = {"native_reachability_verified":False,"native_physics_executed":False,
        "source_identity":identity,"native_floor_pelvis_height_ceiling_m":physics["max_base_height"],
        "pelvis_to_torso_radius_bound_m":torso_radius,"per_arm_floor_palm_height_bounds_m":bounds,
        "original_calibrated_insert_targets":{s:{k:np.asarray(v).tolist() for k,v in t.items()} for s,t in frames.items()}}
    if violations:
        side, required, maximum = max(violations,key=lambda x:x[1]-x[2])
        return {**common,"status":"proven_floor_unreachable","reason":{
            "code":"native_floor_palm_height_upper_bound","side":side,
            "required_palm_height_m":required,"maximum_native_floor_palm_height_m":maximum,
            "impossible_height_margin_m":required-maximum,
            "proof":"native floor pelvis hard height ceiling + MJCF waist chain triangle bound + source shoulder radius + source arm-chain length; no joint orientation can exceed it",
            "scope":"original native-valid floor support, no raised platform; no claim about changed physics or climbing fixtures"}}
    q = profile["native_robot_manifest"]["initial_joint_positions"]
    floor_z = float(profile["native_robot_manifest"]["initial_position"][2])
    rotation = Rotation.from_quat(probe.tote["rotation_xyzw"]).as_matrix()
    forward = rotation[:,1]
    yaw = math.atan2(forward[1],forward[0])
    base = np.eye(4);base[:3,:3] = Rotation.from_euler("z",yaw).as_matrix()
    base[:3,3] = [*(np.asarray(probe.tote["position_xyz"][:2])-forward[:2]*.52),floor_z]
    phases = {}; seed = dict(q); solved = None
    for name,outside,lift in (("pre8",.08,0.),("insert",0.,0.),("lift8",0.,.08)):
        goals = probe._grasp_targets(outside=outside,lift=lift)
        solved,quality = kin.solve(goals,seed,base=base,max_nfev=100)
        quality["strict_original_planning_passed"] = bool(quality.get("converged") is True
            and max(quality["position_errors_m"].values()) <= .004
            and max(quality["rotation_errors_rad"].values(),default=0.) <= .06)
        phases[name] = quality
        if not quality["strict_original_planning_passed"]:
            break
        seed.update(solved)
    passed = len(phases)==3 and all(p["strict_original_planning_passed"] for p in phases.values())
    return {**common,"status":"source_insert_IK_candidate" if passed else "unknown",
        "reason":{"code":"nominal_floor_source_IK_candidate" if passed else "nominal_floor_IK_miss_is_not_unreachable"},
        "nominal_floor_pelvis_height_m":floor_z,"nominal_floor_pelvis_provenance":"captured source USD native manifest initial_position (not MJCF magic offset)",
        "candidate_base_world":base.tolist(),"original_6D_pre8_insert_lift8_IK":phases,
        "candidate_arm_joint_positions":solved if passed else None,
        "whole_path_contact_grasp_or_dynamic_qualification":False}


def project_floor_targets(spec):
    """Return a new authoring spec; never change an already frozen episode."""
    from .catalog import digest, file_hash
    from .embodiments import BENCHMARK
    from ..g1_tote_grasp_probe import G1ToteGraspProbe
    import json

    result = copy.deepcopy(spec)
    if result["task"]["id"] != "tote_exchange" or result["embodiment"]["id"] != "g1_dex3":
        return result
    binding = result["task_binding"];native = binding["native_manifest"];task = native["task_spec"]
    if task.get("floor_target_projection"):
        validate_floor_projection(task,native)
        return result
    if binding.get("elevation_station") or native.get("elevation_stations"):
        raise ValueError("G1 floor target projection cannot author an elevation scene")
    source = {"physical_MJCF":file_hash(BENCHMARK/"assets/robot/g1_grasp/g1_closd_grasp_deploy.xml"),
        "arm_URDF":file_hash(BENCHMARK/"assets/robot/g1_29dof_with_hand.urdf"),
        "jaw_calibration":file_hash(BENCHMARK/"assets/robot/calibration.json"),
        "native_source_manifest":file_hash(BENCHMARK/"logistics_sorting_isaac/isaac_manifest.json"),
        "simulation_config":file_hash(BENCHMARK/"configs/simulation.toml"),
        "effective_tote_health_guard":file_hash(Path(__file__).resolve().parents[1]/"backends/isaac_tote.py"),
        "original_calibrated_target_function":"sha256:"+hashlib.sha256(inspect.getsource(G1ToteGraspProbe._grasp_targets).encode()).hexdigest()}
    identity = tuple(sorted(source.items()))
    requested = copy.deepcopy(task["goal"])
    targets = requested.get("targets") or [requested]
    lookup = {b["id"]:b for b in native["bins"]}
    qualifications = {t["old_bin_id"]:copy.deepcopy(_assess_target(json.dumps(lookup[t["old_bin_id"]],sort_keys=True),identity)) for t in targets}
    skipped = [{"old_bin_id":t["old_bin_id"],"slot_id":t["slot_id"],"status":"proven_floor_unreachable",
                "reason":qualifications[t["old_bin_id"]]["reason"]} for t in targets
               if qualifications[t["old_bin_id"]]["status"] == "proven_floor_unreachable"]
    selected = [t for t in targets if t["old_bin_id"] not in {s["old_bin_id"] for s in skipped}]
    binding["floor_reach_preflight"] = {"source_files":source,"target_qualifications":qualifications,
        "native_reachability_verified":False,"scope":"source bounds and nominal original 6D insert IK; unknown targets retained"}
    if not skipped:
        return result  # The ordinary lower single-exchange goal remains byte-for-byte unchanged.
    if requested.get("targets"):
        task["goal"]["targets"] = copy.deepcopy(selected)
        task["goal"]["product_ids"] = [p for t in selected for p in t["product_ids"]]
        task["goal"]["spare_bin_ids"] = [s for t in selected for s in t["spare_bin_ids"]]
    audit = {"schema":SCHEMA,"evaluation_scope":SCOPE,"status":"selected_targets" if selected else "no_eligible_targets",
        "requested_evaluation_scope":task.get("evaluation_scope"),
        "requested_goal":requested,"requested_goal_sha256":sha256(requested),
        "selected_targets":copy.deepcopy(selected),"skipped_targets":skipped,
        "source_files":source,"target_qualifications":qualifications,
        "inventory_product_ids":[p["id"] for p in native["products"]],
        "inventory_background_product_ids":[p["id"] for p in native.get("inventory_products",[])],
        "inventory_bin_ids":[b["id"] for b in native["bins"]],
        "inventory_geometry_sha256":inventory_geometry_hash(native),
        "native_reachability_verified":False,"native_task_success_claimed":False,
        "original_inventory_geometry_and_information_channels_preserved":True,
        "comparison_condition":"new authored floor-reachable subset, not the historical entire-shelf benchmark"}
    audit["projection_sha256"] = sha256(audit)
    task.update(evaluation_scope=SCOPE,floor_target_projection=audit)
    binding["floor_target_projection_sha256"] = audit["projection_sha256"]
    validate_floor_projection(task,native)
    return result


def restore_requested_targets_for_other_robot(spec):
    """Restore the sampled roster only in a new non-G1 authoring copy."""
    result = copy.deepcopy(spec)
    binding = result.get("task_binding", {})
    task = binding.get("native_manifest", {}).get("task_spec", {})
    audit = validate_floor_projection(task,binding.get("native_manifest"))
    if audit is None:
        return result
    task["goal"] = copy.deepcopy(audit["requested_goal"])
    scope = audit.get("requested_evaluation_scope")
    task.pop("floor_target_projection")
    if scope is None:
        task.pop("evaluation_scope",None)
    else:
        task["evaluation_scope"] = scope
    binding.pop("floor_target_projection_sha256",None)
    binding.pop("floor_reach_preflight",None)
    return result
