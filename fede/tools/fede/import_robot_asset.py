"""Convert an acquired robot description with the installed Isaac Sim importer.

Run through tools/run_isaac_python.sh; source files are never rewritten. This
script only converts and inspects articulation structure. Dynamic validation
and task qualification are recorded separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--robot-type", default="Mobile Manipulators")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 1280, "height": 720,
                         "renderer": "RayTracedLighting"})
    try:
        import omni.kit.app

        manager = omni.kit.app.get_app().get_extension_manager()
        for extension in ("omni.scene.optimizer.core", "isaacsim.robot.schema",
                          "isaacsim.asset.importer.mjcf", "isaacsim.asset.importer.urdf"):
            manager.set_extension_enabled_immediate(extension, True)
        if source.suffix == ".urdf":
            from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

            config = URDFImporterConfig(
                urdf_path=str(source), usd_path=str(output), fix_base=False,
                merge_fixed_joints=False, robot_type=args.robot_type,
                run_asset_transformer=True, run_multi_physics_conversion=True,
            )
            result = URDFImporter(config).import_urdf()
        else:
            from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig

            config = MJCFImporterConfig(
                mjcf_path=str(source), usd_path=str(output), import_scene=False,
                fix_base=False, robot_type=args.robot_type,
                run_asset_transformer=True, run_multi_physics_conversion=True,
            )
            result = MJCFImporter(config).import_mjcf()
        print("IMPORT_RESULT", repr(result), flush=True)
        from pxr import Usd, UsdPhysics

        usd_path = Path(result) if isinstance(result, (str, Path)) else None
        if not usd_path or not usd_path.is_file():
            candidates = sorted(output.glob("*.usd")) + sorted(output.glob("*.usda"))
            if len(candidates) != 1:
                raise RuntimeError(f"Cannot unambiguously identify imported root: {candidates}")
            usd_path = candidates[0]
        stage = Usd.Stage.Open(str(usd_path))
        roots, joints, rigid_bodies = [], [], []
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                roots.append(str(prim.GetPath()))
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                rigid_bodies.append(str(prim.GetPath()))
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                joints.append({"name": prim.GetName(), "path": str(prim.GetPath()),
                               "type": prim.GetTypeName(),
                               "body0": [str(p) for p in joint.GetBody0Rel().GetTargets()],
                               "body1": [str(p) for p in joint.GetBody1Rel().GetTargets()]})
        if len(roots) != 1 or not joints or not rigid_bodies:
            raise RuntimeError(f"Invalid imported articulation: roots={roots}, joints={len(joints)}")
        report = {"schema_version": "1.0", "status": "converted_static_inspection",
                  "source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                  "usd_path": str(usd_path), "default_prim": str(stage.GetDefaultPrim().GetPath()),
                  "articulation_roots": roots, "rigid_bodies": rigid_bodies, "joints": joints,
                  "dynamic_validation": "not_run", "task_qualified": False}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"usd_path": str(usd_path), "roots": roots, "joint_count": len(joints)}), flush=True)
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
