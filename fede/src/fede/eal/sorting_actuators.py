"""Separate native sorting effort and implicit-drive evidence contracts."""
from __future__ import annotations

import math
from functools import lru_cache

from .schema import sha256

EFFORT = "articulation_joint_efforts"
DRIVES = "articulation_joint_position_velocity"
DRIVE_FIELDS = frozenset({"joint_positions", "joint_velocities"})
LIMIT_BASIS = {"joint_positions": "source_physical_limits", "joint_velocities": "source_control_limits",
               "actor_commands": "source_control_limits"}


@lru_cache(maxsize=1)
def drive_profile():
    # Each worker pins and rechecks source/profile bytes around its lifetime.
    # Avoid rereading the USD asset on every millisecond apply boundary.
    from .scenes.embodiments import native_profile
    return native_profile("pal_tiago_dual")


def control_mode(begin):
    value = begin.get("control_mode", EFFORT)
    if value not in {EFFORT, DRIVES}:
        raise ValueError("unknown sorting native actuator mode")
    for field in ("requested", "clipped"):
        if field in begin and (not isinstance(begin[field], dict) or
                set(begin[field]) != (DRIVE_FIELDS if value == DRIVES else {"joint_efforts"})):
            raise ValueError("sorting native action fields disagree with its actuator mode")
    return value


def validate_drive_begin(begin, profile=None):
    mode = control_mode(begin)
    if mode != DRIVES:
        return mode
    profile = drive_profile() if profile is None else profile
    names = begin.get("dof_names")
    if (not isinstance(names, list) or any(not isinstance(name, str) for name in names)
            or len(names) != len(set(names)) or set(names) != set(profile["joints"])
            or begin.get("hold_ticks") != 1 or type(begin.get("control_boundary")) is not bool):
        raise ValueError("TIAGo native drive ordered DOFs or one-tick boundary are incomplete")
    for field, source_mode in (("joint_positions", "position"), ("joint_velocities", "velocity")):
        expected = {name for name, spec in profile["joints"].items() if spec["control"] == source_mode}
        requested, clipped = begin["requested"][field], begin["clipped"][field]
        if not isinstance(requested, dict) or not isinstance(clipped, dict) or set(requested) != expected or set(clipped) != expected:
            raise ValueError("TIAGo native drive maps must cover every source actuator in its declared mode")
        for name in expected:
            value, actual = requested[name], clipped[name]
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in (value, actual)):
                raise ValueError("TIAGo native drive targets must be finite SI values")
            lower, upper = profile["joints"][name]["limits" if field == "joint_positions" else "control_limits"]
            if actual != min(upper, max(lower, value)):
                raise ValueError("TIAGo native drive target differs from frozen source clipping")
    return mode


def validate_drive_applied(begin, applied, profile=None):
    if validate_drive_begin(begin, profile) != DRIVES:
        if set(applied.get("applied", {})) != {"joint_efforts"}:
            raise ValueError("effort native edge cannot claim position/velocity drive application")
        return EFFORT
    import numpy as np
    readback = applied.get("native_readback")
    required = {"source", "position_native_dtype", "velocity_native_dtype"}
    if (applied.get("control_mode") != DRIVES or applied.get("hold_ticks") != 1
            or not isinstance(readback, dict) or set(readback) != required
            or readback["source"] != "active_PhysX_articulation_drive_target_tensors"
            or any(readback[key] not in {"float32", "float64"} for key in required - {"source"})
            or not isinstance(applied.get("applied"), dict) or set(applied["applied"]) != DRIVE_FIELDS):
        raise ValueError("TIAGo drive application requires exact native target-tensor provenance")
    for field, dtype_key in (("joint_positions", "position_native_dtype"), ("joint_velocities", "velocity_native_dtype")):
        actual, clipped = applied["applied"][field], begin["clipped"][field]
        if not isinstance(actual, dict) or set(actual) != set(clipped):
            raise ValueError("TIAGo applied drive dimensions differ from source actuator targets")
        for name, value in actual.items():
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value != float(np.asarray(clipped[name], dtype=readback[dtype_key]))):
                raise ValueError("TIAGo applied target differs from actual native dtype readback")
    return DRIVES


def validate_drive_result(result):
    """Bind the new drive stream to the actual source body/profile and clock."""
    mode = result.get("native_execution", {}).get("control_source", EFFORT)
    if mode not in {EFFORT, DRIVES}:
        raise ValueError("unknown sorting native result control source")
    if mode != DRIVES:
        if any(control_mode(edge.get("begin", {})) != EFFORT for edge in result.get("native_edges", [])):
            raise ValueError("effort result cannot relabel an implicit native drive stream")
        return EFFORT
    profile = drive_profile()
    schema, context = result.get("native_action_schema", {}), result.get("native_episode_context", {})
    names = schema.get("joint_order")
    if (schema.get("control_mode") != DRIVES or schema.get("limit_basis") != LIMIT_BASIS
            or schema.get("actuator_profile_sha256") != sha256(profile)
            or context.get("embodiment") != "pal_tiago_dual" or context.get("actuator_profile_sha256") != sha256(profile)
            or not isinstance(names, list) or len(names) != len(set(names)) or set(names) != set(profile["joints"])
            or schema.get("units") != {"joint_positions": {name: spec["position_unit"] for name, spec in profile["joints"].items() if spec["control"] == "position"},
                "joint_velocities": {name: "rad/s" for name, spec in profile["joints"].items() if spec["control"] == "velocity"}}
            or schema.get("sampling_policy") != "every_native_action_edge"
            or schema.get("action_timing") != "pre_physics_step"
            or schema.get("applied_field") != ["joint_positions", "joint_velocities"]
            or type(schema.get("physics_hz")) not in (int, float)
            or schema["physics_hz"] <= 0 or not math.isclose(schema["physics_hz"] * context.get("physics_timestep_s", 0), 1., rel_tol=0., abs_tol=1e-12)):
        raise ValueError("TIAGo sorting drive result lacks its frozen body/profile/clock contract")
    for edge in result.get("native_edges", []):
        if edge["begin"].get("dof_names") != names or validate_drive_applied(edge["begin"], edge["applied"], profile) != DRIVES:
            raise ValueError("TIAGo sorting drive edge differs from frozen actuator schema")
    return DRIVES
