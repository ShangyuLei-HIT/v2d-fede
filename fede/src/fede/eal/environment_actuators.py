"""Read source machine limits and actual native position-drive references.

These helpers never submit a command or write a simulation state. Motor force
limits describe the authored drive; they do not claim measured drive forces.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .adapters.base import canonical_hash as sha256

PROFILE_SCHEMA = "fede.eal.environment_actuator_profile.v1"
READBACK_SCHEMA = "fede.eal.environment_native_drives.v1"


def bind_environment_body_paths(stage, root_path, body_names):
    """Bind existing native link names to unique active USD rigid-body paths."""
    from pxr import Usd, UsdPhysics

    names = list(body_names)
    root = stage.GetPrimAtPath(root_path)
    if not root or not root.IsActive() or not names or len(names) != len(set(names)):
        raise ValueError("native machine body inventory is unavailable or ambiguous")
    paths = {}
    for prim in Usd.PrimRange(root):
        if (not prim.IsActive() or not prim.HasAPI(UsdPhysics.RigidBodyAPI)
                or UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is False):
            continue
        name = prim.GetName()
        if name in paths:
            raise ValueError("machine rigid-body basenames are ambiguous")
        paths[name] = str(prim.GetPath())
    if set(paths) != set(names):
        raise ValueError("actual native machine links differ from source rigid bodies")
    return paths


def read_environment_body_poses(actuation, body_paths):
    """Read all existing articulation link transforms without creating a view."""
    view = actuation._articulation_view
    names = list(view.body_names)
    if (not view.is_physics_handle_valid() or not names or len(names) != len(set(names))
            or not isinstance(body_paths, Mapping) or set(body_paths) != set(names)
            or len(set(body_paths.values())) != len(names)
            or any(not isinstance(path, str) or not path.startswith("/")
                   or path.rsplit("/", 1)[-1] != name for name, path in body_paths.items())):
        raise ValueError("native machine body pose binding is incomplete or unavailable")
    values = np.asarray(view._physics_view.get_link_transforms())
    if (values.dtype.name not in {"float32", "float64"}
            or values.shape != (1, len(names), 7) or not np.isfinite(values).all()):
        raise ValueError("native machine link transform tensor is incomplete or nonfinite")
    values = values[0].copy()
    if np.any(np.abs(np.linalg.norm(values[:, 3:7], axis=1) - 1.) > 1e-4):
        raise ValueError("native machine link transform has an invalid quaternion")
    return {body_paths[name]: {"position": row[:3].tolist(), "quaternion_xyzw": row[3:7].tolist(),
            "native_dtype": values.dtype.name, "source": "active_PhysX_articulation_link_transform_tensors"}
            for name, row in zip(names, values)}


def environment_actuator_profile(stage, station_id, joint_configs, joint_order):
    """Freeze actual USD prismatic limits plus declared reference slew rates."""
    from pxr import UsdGeom, UsdPhysics

    names = list(joint_order)
    if (not isinstance(station_id, str) or not station_id or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(names) != len(set(names)) or set(names) != set(joint_configs)):
        raise ValueError("machine profile must cover every native DOF exactly once")
    if not math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1., rel_tol=0., abs_tol=1e-12):
        raise ValueError("native machine references require a metre-scale stage")
    joints = {}
    paths = set()
    for name in names:
        config = joint_configs[name]
        path, rate = config["source_joint_path"], config["max_target_rate_m_s"]
        if (not isinstance(path, str) or not path.startswith("/") or path in paths
                or path.rsplit("/", 1)[-1] != name
                or type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0):
            raise ValueError("machine joint source or reference rate is invalid")
        paths.add(path)
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsActive() or not prim.IsA(UsdPhysics.PrismaticJoint):
            raise ValueError("machine actuator is not an active source prismatic joint: " + path)
        joint = UsdPhysics.PrismaticJoint(prim)
        if joint.GetJointEnabledAttr().Get() is False:
            raise ValueError("machine source joint is disabled: " + path)
        limits = [float(joint.GetLowerLimitAttr().Get()), float(joint.GetUpperLimitAttr().Get())]
        drive = UsdPhysics.DriveAPI(prim, "linear")
        force = drive.GetMaxForceAttr().Get()
        if (not all(math.isfinite(value) for value in limits) or limits[0] >= limits[1]
                or force is None or not math.isfinite(float(force)) or force <= 0
                or drive.GetTypeAttr().Get() != "force"):
            raise ValueError("machine source travel or force-drive limit is invalid: " + path)
        joints[name] = {"kind": "prismatic", "limits_m": limits,
            "max_target_rate_m_s": float(rate), "max_force_n": float(force),
            "source_joint_path": path}
    return {"schema": PROFILE_SCHEMA, "station_id": station_id,
            "joint_order": names, "joints": joints}


def read_environment_actuator_targets(actuation, profile, requested):
    """Read and verify every PhysX target tensor at its actual native dtype."""
    names = profile["joint_order"]
    if (profile.get("schema") != PROFILE_SCHEMA or list(actuation.dof_names) != names
            or not isinstance(requested, Mapping) or set(requested) != set(names)):
        raise ValueError("native machine DOF order or reference coverage differs")
    view = actuation._articulation_view
    if not view.is_physics_handle_valid():
        raise ValueError("native machine target tensor handle is unavailable")
    values = np.asarray(view._physics_view.get_dof_position_targets())
    if (values.dtype.name not in {"float32", "float64"}
            or values.shape not in {(len(names),), (1, len(names))}
            or not np.isfinite(values).all()):
        raise ValueError("native machine target tensor shape, dtype or values are invalid")
    values = values.reshape(-1).copy()
    refs = {}
    for name in names:
        value = requested[name]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("machine submitted reference is not finite SI data")
        lower, upper = profile["joints"][name]["limits_m"]
        if not lower <= value <= upper:
            raise ValueError("machine submitted reference exceeds source travel: " + name)
        refs[name] = float(value)
    if not np.array_equal(values, np.asarray([refs[name] for name in names], dtype=values.dtype)):
        raise ValueError("native machine target differs from the submitted reference")
    return {"schema": READBACK_SCHEMA, "source": "active_PhysX_articulation_drive_target_tensors",
            "profile_sha256": sha256(profile), "native_dtype": values.dtype.name,
            "joint_names": list(names), "requested_position_targets": refs,
            "position_targets": {name: float(value) for name, value in zip(names, values)}}
