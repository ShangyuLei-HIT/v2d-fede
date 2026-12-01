"""Repair MJCF-imported drives from compiled source and export a portable TIAGo++.

No geometry, kinematic topology, inertial, or source limit is synthesized. The
installed Isaac importer does not resolve MJCF position actuator dampratio; MuJoCo's own
compiler supplies the missing gain/bias values. Run with Isaac Sim's python.sh
without starting SimulationApp (CPU-only authoring).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict, deque
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    root = args.root.resolve()
    package = root / "assets/robots/pal_tiago_dual"
    import mujoco
    import numpy as np
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    model = mujoco.MjModel.from_xml_path(str(package / "source/tiago_dual_position.xml"))
    stage = Usd.Stage.Open(str(package / "usd/tiago_dual_position/tiago_dual_position.usda"))
    # Author over imported layers, then flatten; preserve the upstream import.
    stage.SetEditTarget(stage.GetSessionLayer())
    physics_material = UsdShade.Material.Get(stage, "/tiago_dual/Physics/PhysicsMaterial")
    # The importer authors out-of-reference-scope bindings inside geometry
    # instances. Bind the same source material at the robot ancestor so every
    # collision shape inherits a valid binding without de-instancing meshes.
    UsdShade.MaterialBindingAPI.Apply(stage.GetDefaultPrim()).Bind(
        physics_material, bindingStrength=UsdShade.Tokens.strongerThanDescendants,
        materialPurpose="physics")
    # MuJoCo has one sliding-friction coefficient; its static friction must not
    # be left at the USD default zero while dynamic friction is one.
    friction = float(model.geom_friction[0, 0])
    UsdPhysics.MaterialAPI(physics_material.GetPrim()).CreateStaticFrictionAttr(friction)
    joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
    bodies = {p.GetName(): p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    joint_profile = {}
    for actuator in range(model.nu):
        j = int(model.actuator_trnid[actuator, 0])
        name = model.joint(j).name
        prim = joints[name]
        linear = prim.IsA(UsdPhysics.PrismaticJoint)
        drive = UsdPhysics.DriveAPI.Apply(prim, "linear" if linear else "angular")
        kp = max(0.0, float(-model.actuator_biasprm[actuator, 1]))
        kd = max(0.0, float(-model.actuator_biasprm[actuator, 2]))
        limits = []
        if model.actuator_forcelimited[actuator]:
            limits.append(float(np.max(np.abs(model.actuator_forcerange[actuator]))))
        if model.jnt_actfrclimited[j]:
            limits.append(float(np.max(np.abs(model.jnt_actfrcrange[j]))))
        if not limits:
            raise ValueError(f"Missing source effort limit: {name}")
        force = min(limits)
        drive.CreateTypeAttr("force")
        # USD angular drives use torque/degree, whereas compiled MJCF and the
        # native tensor API use torque/radian. Preserve the physical gains.
        usd_factor = 1.0 if linear else math.pi / 180.0
        drive.CreateStiffnessAttr(kp * usd_factor)
        drive.CreateDampingAttr(kd * usd_factor)
        drive.CreateMaxForceAttr(force)
        drive.CreateTargetPositionAttr(0.0)
        drive.CreateTargetVelocityAttr(0.0)
        joint_profile[name] = {
            "path": str(prim.GetPath()),
            "kind": "prismatic" if linear else "revolute",
            "control": "position" if kp else "velocity",
            "position_unit": "m" if linear else "rad",
            "usd_target_unit": "m" if linear else "deg",
            "limits": model.jnt_range[j].tolist() if model.jnt_limited[j] else None,
            "control_limits": model.actuator_ctrlrange[actuator].tolist(),
            "max_force_or_torque": force, "stiffness": kp, "damping": kd,
            "usd_stiffness": kp * usd_factor, "usd_damping": kd * usd_factor,
        }
    end_effectors = {}
    for side, sign in (("left", -1), ("right", 1)):
        wrist = bodies[f"arm_{side}_7_link"]
        site = UsdGeom.Xform.Define(stage, str(wrist.GetPath()) + "/grasp_frame")
        # Midpoint between the fingertips, 149mm past the palm mount. The
        # translation is derived from the model finger inertial/geometry frame;
        # this is an initial geometric grasp frame, not contact calibration.
        offset = [0.0, 0.0, sign * 0.2257]
        site.AddTranslateOp().Set(Gf.Vec3d(*offset))
        site.GetPrim().AddAppliedSchema("IsaacSiteAPI")
        site.GetPrim().CreateAttribute("fede:frameCalibration", Sdf.ValueTypeNames.String).Set(
            "geometric estimate; task contact calibration required")
        end_effectors[side] = {"wrist_path": str(wrist.GetPath()),
                               "grasp_frame_path": str(site.GetPath()),
                               "grasp_offset_m": offset,
                               "gripper_joints": [f"gripper_{side}_{finger}_finger_joint"
                                                  for finger in ("left", "right")],
                               "open_position_m": 0.045, "closed_position_m": 0.0,
                               "max_opening_m": 0.09, "contact_calibrated": False}
    output = package / "robot.usd"
    flat = stage.Flatten()
    flat.documentation = (
        "Derived from PAL TIAGo++ in MuJoCo Menagerie, Apache-2.0. "
        "FEDE modifications: recover compiled source actuator gains and effort limits; "
        "add estimated grasp frames; flatten imported layers. See source_manifest.json."
    )
    flat.Export(str(output))
    stage = Usd.Stage.Open(str(output))
    roots = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    assert len(roots) == 1
    graph = defaultdict(set)
    for joint in (UsdPhysics.Joint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)):
        b0, b1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        assert len(b0) == len(b1) == 1, f"Unanchored joint {joint.GetPath()}"
        graph[str(b0[0])].add(str(b1[0]))
        graph[str(b1[0])].add(str(b0[0]))
    visited, queue = set(), deque([str(roots[0].GetPath())])
    while queue:
        node = queue.popleft()
        if node not in visited:
            visited.add(node)
            queue.extend(graph[node] - visited)
    rigid_paths = {str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    assert visited == rigid_paths, sorted(rigid_paths - visited)
    assert len(joint_profile) == 25 and len(rigid_paths) == 26
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    receipt_path = root / "runs/eal_expansion_20261022/robots/tiago_validation.json"
    receipt = {"schema_version": "1.0", "usd_sha256": digest,
               "structural_pass": True, "physics_pass": False,
               "physics_status": "not_run", "connected_rigid_bodies": len(visited),
               "articulation_roots": [str(p.GetPath()) for p in roots],
               "joints": len(joint_profile), "all_drives_have_source_effort_limits": True,
               "source_compiler": f"MuJoCo {mujoco.__version__}",
               "task_qualified": [], "drive_repair": "compiled MJCF gain/bias and effort limits"}
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    profile = {"schema_version": "1.0", "id": "pal_tiago_dual",
               "usd_path": str(output.relative_to(root)), "usd_sha256": digest,
               "root_prim": "/tiago_dual", "articulation_root": str(roots[0].GetPath()),
               "joint_groups": {
                   "wheels": [name for name in joint_profile if name.startswith("wheel_")],
                   "left_arm": [f"arm_left_{i}_joint" for i in range(1, 8)],
                   "right_arm": [f"arm_right_{i}_joint" for i in range(1, 8)],
                   "torso": ["torso_lift_joint"], "head": ["head_1_joint", "head_2_joint"],
                   "left_gripper": end_effectors["left"]["gripper_joints"],
                   "right_gripper": end_effectors["right"]["gripper_joints"],
               }, "joints": joint_profile, "end_effectors": end_effectors,
               "base": {"root_link": str(roots[0].GetPath()), "wheel_radius_m": 0.0762,
                        "wheel_track_m": 0.44635, "wheelbase_m": 0.488,
                        "collision_model": "four cylindrical wheels; no mecanum rollers",
                        "navigation_qualified": False},
               "validation": {"receipt": str(receipt_path.relative_to(root))},
               "limitations": ["Upstream describes this as a simplified robot model.",
                               "No task or payload qualification is implied by structure validation.",
                               "Fingertip grasp frames require contact calibration.",
                               "Omnidirectional wheel slip is not mechanically modeled."]}
    (package / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
