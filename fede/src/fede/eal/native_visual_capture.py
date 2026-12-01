"""Optional sparse measured body poses for presentation, never actor RGB.

Set FEDE_NATIVE_VISUAL_POSE_PERIOD_S before freezing/launching a native worker.
The default is disabled. Only native readbacks are used; no FK, state setters,
physics steps or success predicates occur here.
"""
from __future__ import annotations

import math
import os
import hashlib
from pathlib import Path

import numpy as np

ENVIRONMENT_VARIABLE = "FEDE_NATIVE_VISUAL_POSE_PERIOD_S"
SCHEMA = "fede.eal.native_visual_pose.v1"


def recording_profile(period_s=None):
    """Explicit frozen recording configuration; absence always means disabled."""
    if period_s is not None:
        period_s = SparseNativeVisualCapture(period_s).period_s
    return {"schema": "fede.eal.native_visual_recording_profile.v1", "period_s": period_s,
        "environment_variable": ENVIRONMENT_VARIABLE,
        "source_sha256": "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source": "native_PhysX_measured_link_and_rigid_body_transforms"}


class SparseNativeVisualCapture:
    def __init__(self, period_s):
        if (isinstance(period_s, bool) or not isinstance(period_s, (int, float))
                or not math.isfinite(period_s) or period_s < .02):
            raise ValueError("native visual pose period must be finite and at least 0.02s")
        self.period_s = float(period_s)
        self.last_time = None
        self.last_sample = None

    def capture(self, time_s, articulation, read_objects):
        """Call SDK readers at most once per period; reuse same-clock boundaries."""
        time_s = float(time_s)
        if not math.isfinite(time_s):
            raise ValueError("native visual pose clock must be finite")
        if self.last_time is not None:
            if time_s < self.last_time - 1e-9:
                raise ValueError("native visual pose clock moved backwards")
            if abs(time_s - self.last_time) <= 1e-9:
                return self.last_sample
            if time_s < self.last_time + self.period_s - 1e-9:
                return {"native_visual_pose_capture": False}
        view = articulation._articulation_view
        names = list(view.body_names)
        poses = _poses(view._physics_view.get_link_transforms(), len(names), "robot")
        if len(set(names)) != len(names) or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("native robot body names are absent or duplicated")
        objects = read_objects()
        for identity, body in objects.items():
            paths = body["prim_paths"]
            if len(set(paths)) != len(paths) or not paths or any(not path.startswith("/") for path in paths):
                raise ValueError("native object body paths are absent or duplicated: " + identity)
            body["world_transforms_xyzw"] = _poses(body["world_transforms_xyzw"], len(paths), identity)
        sample = {"native_visual_pose_capture": True, "native_visual_pose_schema": SCHEMA,
            "native_visual_pose_period_s": self.period_s, "robot_link_names": names,
            "robot_link_transforms_xyzw": poses, "parcel_native_body_poses": objects}
        self.last_time, self.last_sample = time_s, sample
        return sample


def _poses(value, count, label):
    poses = np.asarray(value, dtype=float).reshape(-1, 7)
    if poses.shape != (count, 7) or not np.isfinite(poses).all():
        raise ValueError("native body poses are incomplete or nonfinite: " + label)
    if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1., atol=1e-4, rtol=0.):
        raise ValueError("native body quaternion is not normalized: " + label)
    return poses.tolist()


def sorting_visual_pose_sample(native, time_s):
    """Add optional measured data to sorting's world-fact physics record only."""
    if not hasattr(native, "_eal_visual_capture"):
        raw = os.environ.get(ENVIRONMENT_VARIABLE)
        native._eal_visual_capture = SparseNativeVisualCapture(float(raw)) if raw else None
    capture = native._eal_visual_capture
    if capture is None:
        return {}

    def read_objects():
        return {identity: {"prim_paths": list(bodies.prim_paths),
                          "world_transforms_xyzw": bodies._physics_view.get_transforms()}
                for identity, (_, bodies) in native._views.items()
                if identity not in native._retired}

    return capture.capture(time_s, native.articulation, read_objects)


def tote_visual_pose_sample(native, time_s, world):
    """Reuse measured cargo state and capture actual tote robot link tensors."""
    if not hasattr(native, "_eal_visual_capture"):
        raw = os.environ.get(ENVIRONMENT_VARIABLE)
        native._eal_visual_capture = SparseNativeVisualCapture(float(raw)) if raw else None
    capture = native._eal_visual_capture
    if capture is None:
        return {}

    def read_objects():
        states = {**world["tote_exchange"]["bins"], **world["tote_exchange"]["products"],
                  **world["inventory_products"], **world.get("dynamic_distractors", {})}
        return {identity: {"prim_paths": [native.bodies[identity].prim_path],
            "world_transforms_xyzw": [[*state["position"], *state["quaternion_xyzw"]]]}
            for identity, state in states.items()}

    sample = capture.capture(time_s, native.robot, read_objects)
    if sample["native_visual_pose_capture"]:
        if not hasattr(native, "_eal_visual_robot_paths"):
            from pxr import UsdPhysics
            native._eal_visual_robot_paths = {prim.GetName(): str(prim.GetPath())
                for prim in native.stage.Traverse()
                if str(prim.GetPath()).startswith("/World/Robot/")
                and prim.HasAPI(UsdPhysics.RigidBodyAPI)}
        names = sample["robot_link_names"]
        paths = [native._eal_visual_robot_paths[name] for name in names]
        sample = {**sample, "robot_link_paths": paths,
            "native_visual_base_prim": native.base.prim_path}
        if native.camera is not None:
            sample["native_visual_camera"] = {"prim_path": native.camera.prim_path,
                "mount_prim_path": native.camera_mount.prim_path,
                "mount_local_matrix": np.asarray(native.camera_local).tolist(),
                "focal_length_mm": 18., "horizontal_aperture_mm": 20.955,
                "vertical_aperture_mm": 20.955 * 480 / 640}
    return sample
