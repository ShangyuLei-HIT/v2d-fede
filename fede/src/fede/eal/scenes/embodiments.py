"""Explicit industrial robot deployments over an unchanged sampled world.

Deployment is an implementation choice, not evidence of task qualification.
The compiler captures the actual replacement articulation and its dependencies.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .catalog import ROOT, digest, file_hash

ROBOTS = ("g1_dex3", "pal_tiago_dual")
DEFAULT_ROBOTS = {"logistics_sorting": "g1_dex3", "tote_exchange": "pal_tiago_dual"}
BENCHMARK = ROOT / "assets/real2sim/logistics_sorting_benchmark"


def native_profile(robot):
    """Resolve installed motor limits/contact hierarchies without importing Kit."""
    if robot == "pal_tiago_dual":
        from fede.robots.registry import require_robot_capabilities
        return require_robot_capabilities(robot, ["mobile_base", "dual_arm", "bimanual_grasp"],
                                          root=ROOT, require_physics=True)
    if robot != "g1_dex3":
        raise ValueError("unsupported industrial embodiment: " + str(robot))
    source = BENCHMARK / "logistics_sorting_isaac"
    manifest = json.loads((source / "isaac_manifest.json").read_text())
    declared = manifest["robot"]
    calibration = json.loads((BENCHMARK / "assets/robot/calibration.json").read_text())
    groups = {"wheels": []}
    for side in ("left", "right"):
        groups[side + "_arm"] = [name for name in declared["joint_paths"]
            if name.startswith(side + "_") and any(part in name for part in ("shoulder", "elbow", "wrist"))]
        groups[side + "_gripper"] = calibration["hand_joints"][side]
    allowed = {name for key, names in groups.items() if key != "wheels" for name in names}
    joints = {name: {"path": declared["joint_paths"][name], "control": "position",
        "limits": [limit["lower_rad"], limit["upper_rad"]], "max_force_or_torque": limit["effort_nm"]}
        for name, limit in declared["joint_limits"].items() if name in allowed}
    from .catalog import sorting_runtime_contract
    runtime_contract = sorting_runtime_contract()
    motion = runtime_contract["runtime_settings"]["effective"]["motion"]
    physical_kinematics = BENCHMARK / "assets/robot/g1_grasp/g1_closd_grasp_deploy.xml"
    compatible_arms = BENCHMARK / "assets/robot/g1_29dof_with_hand.urdf"
    return {"id": robot, "root_prim": "/World/Robot", "usd_path": str(source / "scene.usda"),
        "usd_sha256": file_hash(source / "scene.usda").split(":", 1)[1],
        "base": {"root_link": declared["pelvis_prim"], "drive": "AMO_balance_efforts",
                 "physics_hz": runtime_contract["physics_hz"],
                 "velocity_limits": [motion["drive_speed"], motion["drive_speed"], motion["turn_speed"]]},
        "joints": joints, "joint_groups": groups,
        "kinematics": {"physical_source": physical_kinematics.relative_to(ROOT).as_posix(),
            "physical_source_sha256": file_hash(physical_kinematics),
            "compatible_arm_source": compatible_arms.relative_to(ROOT).as_posix(),
            "compatible_arm_source_sha256": file_hash(compatible_arms),
            "torso_frame_authority": "native_physical_MJCF_pelvis_to_torso_body_and_joint_chain",
            "arm_frame_contract": "URDF_torso_to_palm_matches_captured_native_MJCF_arms"},
        "end_effectors": {side: {"wrist_path": declared["link_paths"][side + "_wrist_yaw_link"],
            "contact_paths": [path for name, paths in declared["collision_prims"].items()
                              if name.startswith(side + "_hand_") for path in paths],
            "gripper_joints": groups[side + "_gripper"]} for side in ("left", "right")},
        "contact_calibration": {"source": "sorting_runtime_contract.runtime_settings.effective.physics",
            "hand_friction": runtime_contract["runtime_settings"]["effective"]["physics"]["hand_friction"],
            "native_mapping": "source_G1_Dex3_pad_only_static_dynamic_friction_and_max_combine",
            "implementation_sha256": file_hash(BENCHMARK / "src/logistics_benchmark/runtime/backends/isaac_hand_contacts.py")},
        "native_robot_manifest": declared, "native_qualification": "required"}


def deploy_scene_spec(spec, robot):
    """Select a robot without resampling fixtures, inventory or work orders."""
    if robot not in ROBOTS or spec["task"]["id"] not in DEFAULT_ROBOTS:
        raise ValueError("unsupported industrial task/embodiment")
    result = copy.deepcopy(spec)
    if robot != "g1_dex3" and result["task"]["id"] == "tote_exchange":
        from .tote_floor_reach import restore_requested_targets_for_other_robot
        result = restore_requested_targets_for_other_robot(result)
    if result["embodiment"]["id"] == robot:
        if robot == "g1_dex3" and result["task"]["id"] == "tote_exchange":
            from .tote_floor_reach import project_floor_targets
            return project_floor_targets(result)
        return result
    profile = native_profile(robot)
    original = result["task_binding"]["native_manifest"]["robot"]
    default = DEFAULT_ROBOTS[result["task"]["id"]]
    assembly = {"robot": robot, "profile_sha256": digest(profile),
        "source_path": profile["usd_path"], "source_prim": profile["root_prim"],
        "source_sha256": "sha256:" + profile["usd_sha256"],
        "world_sampling_robot": default, "qualification_status": "native_witness_required"}
    if robot == "g1_dex3":
        native = copy.deepcopy(profile["native_robot_manifest"])
        native.update(position_xyz=list(original["position_xyz"]),
                      rotation_xyzw=list(original["rotation_xyzw"]),
                      asset_reference=profile["usd_path"], embodiment=robot)
    else:
        native = copy.deepcopy(original)
        native.update(embodiment=robot, prim_path="/World/Robot",
            pelvis_prim="/World/Robot/Geometry/base_link",
            torso_prim="/World/Robot/Geometry/base_link/torso_lift_link",
            camera_prim="/World/Robot/Geometry/base_link/head_2_link/EalEgo",
            asset_reference=profile["usd_path"],
            initial_joint_positions={}, joint_paths={name: joint["path"].replace(profile["root_prim"], "/World/Robot", 1)
                for name, joint in profile["joints"].items()})
        for key in ("mass_properties", "total_mass_kg", "source_urdf_sha256", "initial_seed_adjustment"):
            native.pop(key, None)
        native.update(actuated_joint_count=len(profile["joints"]),
            articulation_root_prim=profile["articulation_root"].replace(profile["root_prim"], "/World/Robot", 1),
            link_paths={}, rigid_body_prims=[], collision_prims={},
            joint_limits={name: {"lower_rad": joint["control_limits"][0], "upper_rad": joint["control_limits"][1],
                                 "effort_nm": joint["max_force_or_torque"]} for name, joint in profile["joints"].items()},
            source_mjcf_sha256=file_hash(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml").split(":", 1)[1],
            physics_source="captured source TIAGo USD articulation; actual inertials measured at compilation",
            license_provenance={"catalog": "configs/robots/catalog.json", "robot_id": robot,
                "license_path": "assets/robots/pal_tiago_dual/source/LICENSE",
                "license_sha256": file_hash(ROOT / "assets/robots/pal_tiago_dual/source/LICENSE")})
        native["position_xyz"] = list(original.get("initial_position", [0., 0., 0.]))
        native["position_xyz"][2] = 0.
        q = original.get("initial_quaternion_wxyz", [1., 0., 0., 0.])
        native["rotation_xyzw"] = [*q[1:], q[0]]
        # A wheeled base occupies a larger disk than the standing G1 feet.
        # Start it behind the same approach line with explicit clearance;
        # moving either inventory or fixtures would destroy the paired world.
        import math
        yaw = 2 * math.atan2(q[3], q[0])
        native["position_xyz"][0] -= .45 * math.cos(yaw)
        native["position_xyz"][1] -= .45 * math.sin(yaw)
        native["spawn_clearance_policy"] = "0.45m_behind_common_approach_line_for_wheeled_footprint"
        native["initial_position"] = native["position_xyz"][:]
        native["initial_quaternion_wxyz"] = [native["rotation_xyzw"][3], *native["rotation_xyzw"][:3]]
    result["embodiment"] = {"id": robot, "profile_sha256": digest(profile),
                            "asset_sha256": assembly["source_sha256"]}
    result["task_binding"]["robot_assembly"] = assembly
    result["task_binding"]["native_manifest"]["robot"] = native
    result["initialization"]["robot"] = copy.deepcopy(native)
    if robot == "g1_dex3":
        from .catalog import sorting_runtime_contract
        result["initialization"].update(sorting_runtime_contract())
        result["initialization"]["settle_ticks"] = round(
            result["initialization"]["settle_seconds"] * result["initialization"]["physics_hz"])
        result["task_binding"]["native_manifest"]["physics_hz"] = 1000
    result["constraints"]["native_qualification"] = "not_certified"
    if robot == "g1_dex3" and result["task"]["id"] == "tote_exchange":
        from .tote_floor_reach import project_floor_targets
        result = project_floor_targets(result)
    return result


def compile_robot_assembly(stage, spec, destination, dependencies, mapping):
    """Capture a real articulation in a separate immutable dependency closure."""
    from pxr import Usd, UsdGeom, UsdPhysics
    from .compiler import _copy_dependencies, _set_world_pose
    assembly = spec["task_binding"].get("robot_assembly")
    if not assembly:
        return
    source = Path(assembly["source_path"])
    if not source.is_absolute():
        source = ROOT / source
    if file_hash(source) != assembly["source_sha256"]:
        raise ValueError("replacement robot source changed")
    target = destination / "robot_assembly"
    target.mkdir()
    robot_stage, records, _ = _copy_dependencies(Usd.Stage.Open(str(source)), target)
    for row in records:
        row["logical_path"] = "robot_assembly/" + row["logical_path"]
        dependencies.append(row)
    dependencies.append({"logical_path": "robot_assembly/scene.usda", "sha256": file_hash(target / "scene.usda"),
        "kind": "usd_layer", "source_path": str(source), "storage_commitment": "self_contained_export"})
    stage.RemovePrim("/World/Robot")
    robot = UsdGeom.Xform.Define(stage, "/World/Robot").GetPrim()
    robot.GetReferences().AddReference("robot_assembly/scene.usda", assembly["source_prim"])
    # Subtree references do not import sibling /Looks materials. Preserve each
    # source visual/physics binding explicitly under a deployment namespace.
    from pxr import Sdf
    for prim in Usd.PrimRange(robot):
        source_path = str(prim.GetPath()).replace("/World/Robot", assembly["source_prim"], 1)
        original = robot_stage.GetPrimAtPath(source_path)
        if not original:
            continue
        for relation in original.GetRelationships():
            if not relation.GetName().startswith("material:binding"):
                continue
            targets = []
            for material_path in relation.GetTargets():
                logical = "/World/RobotMaterials/" + assembly["robot"] + "/" + str(material_path).strip("/").replace("/", "_")
                material = stage.GetPrimAtPath(logical)
                if not material:
                    material = stage.DefinePrim(logical)
                    material.GetReferences().AddReference("robot_assembly/scene.usda", str(material_path))
                targets.append(Sdf.Path(logical))
            prim.CreateRelationship(relation.GetName()).SetTargets(targets)
    native = copy.deepcopy(spec["task_binding"]["native_manifest"]["robot"])
    _set_world_pose(stage, robot, native["position_xyz"], native["rotation_xyzw"])
    # Profile verification hashes the original captured source bytes.
    native["asset_reference"] = next(row["logical_path"] for row in dependencies
        if row["source_path"] == str(source) and row["logical_path"] != "robot_assembly/scene.usda")
    mapping[str(source)] = native["asset_reference"]
    if assembly["robot"] == "pal_tiago_dual":
        links, collisions, joint_paths, joint_limits, masses, articulations = {}, {}, {}, {}, {}, []
        for prim in Usd.PrimRange(robot):
            path, name = str(prim.GetPath()), prim.GetName()
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                semantic = name
                if name.startswith("gripper_"):
                    side = "left" if "left" in name.split("_")[1:2] else "right"
                    semantic = side + "_hand_" + name
                links[semantic] = path
                collisions[semantic] = []
                for child in Usd.PrimRange(prim):
                    if child.HasAPI(UsdPhysics.CollisionAPI):
                        owner = child
                        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                            owner = owner.GetParent()
                        if owner == prim:
                            collisions[semantic].append(str(child.GetPath()))
                mass = UsdPhysics.MassAPI(prim)
                inertia, axes, center, kilograms = (mass.GetDiagonalInertiaAttr().Get(),
                    mass.GetPrincipalAxesAttr().Get(), mass.GetCenterOfMassAttr().Get(), mass.GetMassAttr().Get())
                if kilograms is None or kilograms <= 0 or inertia is None or center is None:
                    raise ValueError("TIAGo rigid link lacks its captured source inertial: " + path)
                masses[semantic] = {"mass_kg": float(kilograms), "center_of_mass_m": list(center),
                    "diagonal_inertia_kg_m2": list(inertia),
                    "principal_axes_wxyz": [float(axes.GetReal()), *map(float, axes.GetImaginary())],
                    "source": "captured source TIAGo USD authored MJCF inertial"}
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                articulations.append(path)
            if prim.IsA(UsdPhysics.Joint):
                joint_paths[name] = path
            if name == "torso_lift_link":
                native["torso_prim"] = path
            if name == "head_2_link":
                camera = UsdGeom.Camera.Define(stage, path + "/EalEgo")
                from fede.eal.tiago_camera import tiago_head_camera_mount
                from pxr import Gf
                camera.AddTransformOp().Set(Gf.Matrix4d(tiago_head_camera_mount().T.tolist()))
                camera.CreateFocalLengthAttr(18.)
                camera.CreateHorizontalApertureAttr(20.955)
                camera.CreateVerticalApertureAttr(15.71625)
                camera.CreateClippingRangeAttr(Gf.Vec2f(.02, 30.))
                native["camera_prim"] = str(camera.GetPath())
        profile = native_profile(assembly["robot"])
        for name, value in profile["joints"].items():
            limits = value.get("control_limits") or value.get("limits") or [-1e9, 1e9]
            joint_limits[name] = {"lower_rad": limits[0], "upper_rad": limits[1],
                                  "effort_nm": value["max_force_or_torque"]}
        if len(articulations) != 1:
            raise ValueError("TIAGo deployment needs exactly one source articulation root")
        native.update(link_paths=links, rigid_body_prims=list(links.values()), collision_prims=collisions,
                      joint_paths=joint_paths, joint_limits=joint_limits, base_height_bounds_m=[-.05, .4],
                      articulation_root_prim=articulations[0], actuated_joint_count=len(profile["joints"]),
                      mass_properties=masses, total_mass_kg=sum(value["mass_kg"] for value in masses.values()))
    from .compiler import write_json
    write_json(target / "native_robot.json", native)
