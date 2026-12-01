"""Run a native PhysX hold/wheel test, with four robot inspection views.

This is an articulation smoke test, not a loaded-tote task qualification. No
poses or joint states are rewritten after initialization; motion comes only
from the imported drives. All measurements are read from the physics backend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    profile = json.loads((root / "assets/robots/pal_tiago_dual/profile.json").read_text())
    usd = root / profile["usd_path"]
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "width": 1280, "height": 960,
                         "renderer": "RayTracedLighting"})
    try:
        import carb
        import numpy as np
        from isaacsim.core.api import World
        from isaacsim.core.api.robots import Robot
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.core.utils.types import ArticulationAction
        from PIL import Image
        from pxr import Gf, UsdGeom, UsdLux

        carb.settings.get_settings().set("/rtx/post/tonemap/op", 4)
        world = World(stage_units_in_meters=1.0, physics_dt=1 / 60, rendering_dt=1 / 60)
        world.scene.add_default_ground_plane()
        add_reference_to_stage(str(usd), "/World/Robot")
        robot_prim = world.stage.GetPrimAtPath("/World/Robot")
        UsdGeom.Xformable(robot_prim).AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.005))
        dome = UsdLux.DomeLight.Define(world.stage, "/World/DomeLight")
        dome.CreateIntensityAttr(700)
        distant = UsdLux.DistantLight.Define(world.stage, "/World/DistantLight")
        distant.CreateIntensityAttr(2000)
        UsdGeom.Xformable(distant).AddRotateXYZOp().Set(Gf.Vec3f(-35, 25, 20))
        robot = world.scene.add(Robot(prim_path="/World/Robot", name="tiago"))
        world.reset()
        names = list(robot.dof_names)
        native_kp, native_kd = robot.get_articulation_controller().get_gains()
        native_kp, native_kd = np.asarray(native_kp).reshape(-1), np.asarray(native_kd).reshape(-1)
        source_kp = np.array([profile["joints"][name]["stiffness"] for name in names])
        source_kd = np.array([profile["joints"][name]["damping"] for name in names])
        wheel_ids = np.array([names.index(n) for n in profile["joint_groups"]["wheels"]])
        arm_ids = np.array([names.index(n) for side in ("left_arm", "right_arm")
                            for n in profile["joint_groups"][side]])
        states = []

        def sample(phase: str, frame: int):
            position, orientation = robot.get_world_pose()
            row = {"phase": phase, "frame": frame, "time_s": float(world.current_time),
                   "base_position_m": position.tolist(), "base_quaternion_wxyz": orientation.tolist(),
                   "joint_positions": robot.get_joint_positions().tolist(),
                   "joint_velocities": robot.get_joint_velocities().tolist()}
            if not np.isfinite(position).all() or not np.isfinite(row["joint_positions"]).all():
                raise RuntimeError("Native physics produced nonfinite state")
            states.append(row)

        sample("initial", 0)
        for frame in range(240):
            world.step(render=False)
            if frame % 20 == 19:
                sample("hold", frame + 1)
        hold = states[-1]
        image_metrics = {}
        if not args.skip_render:
            import omni.replicator.core as rep

            camera = UsdGeom.Camera.Define(world.stage, "/World/InspectionCamera")
            camera.CreateFocalLengthAttr(35)
            camera.CreateHorizontalApertureAttr(36)
            product = rep.create.render_product(str(camera.GetPath()), (1280, 960))
            rgb = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb.attach([product])
            for name, eye in {"front": (3, 0, 1.1), "side": (0, 3, 1.1),
                              "three_quarter": (2.5, 2.5, 1.8), "top": (0.01, 0, 3.4)}.items():
                matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(0, 0, 0.8), Gf.Vec3d(0, 0, 1))
                UsdGeom.Xformable(camera).MakeMatrixXform().Set(matrix.GetInverse())
                for _ in range(12):
                    app.update()
                rep.orchestrator.step(rt_subframes=4, pause_timeline=True)
                data = np.asarray(rgb.get_data())[:, :, :3]
                path = output / f"tiago_{name}.png"
                Image.fromarray(data).save(path)
                image_metrics[name] = {"path": str(path), "mean_rgb": float(data.mean()),
                                       "pixel_variance": float(data.var()), "bytes": path.stat().st_size}
            rgb.detach([product])
            world.play()
        # The only runtime control commands are wheel velocity targets.
        robot.apply_action(ArticulationAction(joint_velocities=np.full(4, 1.0), joint_indices=wheel_ids))
        drive_start = np.asarray(robot.get_world_pose()[0])
        for frame in range(120):
            world.step(render=False)
            if frame % 20 == 19:
                sample("drive", 241 + frame)
        drive_end = np.asarray(robot.get_world_pose()[0])
        robot.apply_action(ArticulationAction(joint_velocities=np.zeros(4), joint_indices=wheel_ids))
        for frame in range(90):
            world.step(render=False)
            if frame % 15 == 14:
                sample("stop", 361 + frame)
        wheel_velocities = np.asarray([row["joint_velocities"] for row in states if row["phase"] == "drive"])
        movement = float(np.linalg.norm((drive_end - drive_start)[:2]))
        hold_drift = float(np.linalg.norm(np.asarray(hold["base_position_m"])[:2]))
        hold_arm_error = float(np.max(np.abs(np.asarray(hold["joint_positions"])[arm_ids])))
        wheel_response = float(np.mean(np.abs(wheel_velocities[-3:, wheel_ids])))
        upright = all(abs(row["base_quaternion_wxyz"][0]) > 0.95 for row in states)
        checks = {"at_least_200_hold_frames": True, "native_dof_count_25": len(names) == 25,
                  "native_gains_match_compiled_source": bool(
                      np.allclose(native_kp, source_kp, rtol=1e-5, atol=1e-5)
                      and np.allclose(native_kd, source_kd, rtol=1e-5, atol=1e-5)),
                  "hold_base_drift_under_0_1m": hold_drift < 0.1,
                  "hold_arm_error_under_0_5rad": hold_arm_error < 0.5,
                  "upright": upright, "wheel_velocity_response": wheel_response > 0.2,
                  "wheel_motion_moves_base": movement > 0.02}
        result = {"schema_version": "1.0", "usd_sha256": hashlib.sha256(usd.read_bytes()).hexdigest(),
                  "physics_pass": all(checks.values()), "checks": checks,
                  "hold_frames": 240, "controlled_physics_steps": 450,
                  "actual_simulated_time_s": states[-1]["time_s"] - states[0]["time_s"],
                  "wheel_motion_distance_m": movement, "hold_base_drift_m": hold_drift,
                  "hold_arm_error_rad": hold_arm_error, "wheel_speed_rad_s": wheel_response,
                  "joint_names": names, "pose_writes_after_initialization": False,
                  "native_stiffnesses": native_kp.tolist(), "native_dampings": native_kd.tolist(),
                  "image_metrics": image_metrics, "task_qualified": []}
        (output / "native_validation.json").write_text(json.dumps(result, indent=2) + "\n")
        (output / "native_trace.json").write_text(json.dumps(states, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
        return 0 if result["physics_pass"] else 1
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
