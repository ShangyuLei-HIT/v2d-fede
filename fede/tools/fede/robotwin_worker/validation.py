"""Public action-domain checks; never inspect actors or grader state.

Workspace boxes are in metres in the world frame. Explicit episode/embodiment
boxes take precedence; otherwise a conservative URDF chain envelope is used.
The envelope is an input guard, not a claim that every point is IK reachable.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from numbers import Real


class ApiArgumentError(ValueError):
    pass


def scalar(value, name, *, lower=None, upper=None):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ApiArgumentError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except (OverflowError, ValueError):
        raise ApiArgumentError(f"{name} must be finite") from None
    if not math.isfinite(value):
        raise ApiArgumentError(f"{name} must be finite")
    if lower is not None and value < lower or upper is not None and value > upper:
        raise ApiArgumentError(f"{name} must be in [{lower}, {upper}]")
    return value


def vector(value, length, name, *, nonzero=False):
    if isinstance(value, (str, bytes, dict)):
        raise ApiArgumentError(f"{name} must contain {length} finite values")
    try:
        values = list(value)
    except TypeError:
        raise ApiArgumentError(f"{name} must contain {length} finite values") from None
    if len(values) != length:
        raise ApiArgumentError(f"{name} must contain {length} finite values")
    values = [scalar(item, name) for item in values]
    if nonzero and not any(values):
        raise ApiArgumentError(f"{name} must be nonzero")
    return values


def quaternion(value, name="quaternion"):
    values = vector(value, 4, name, nonzero=True)
    # Scaling before the norm handles even finite values near float64's limit.
    scale = max(abs(item) for item in values)
    values = [item / scale for item in values]
    norm = math.hypot(*values)
    return [item / norm for item in values]


def integer(value, name, *, lower=0, upper=None):
    number = scalar(value, name, lower=lower, upper=upper)
    if not number.is_integer():
        raise ApiArgumentError(f"{name} must be an integer")
    return int(number)


def arm(value):
    name = str(value).lower()
    if name not in {"left", "right"}:
        raise ApiArgumentError("arm_tag must be left or right")
    return name


def choice(value, options, name):
    if not isinstance(value, str) or value not in options:
        raise ApiArgumentError(f"{name} must be one of {', '.join(sorted(options))}")
    return value


def pose(value, name="target_pose", *, workspace=None, arm_tag=None):
    if hasattr(value, "p") and hasattr(value, "q"):
        values = [*vector(value.p, 3, name), *quaternion(value.q, name)]
    else:
        try:
            length = len(value)
        except TypeError:
            length = 0
        if length not in {3, 7}:
            raise ApiArgumentError(f"{name} must contain 3 or 7 finite values")
        values = vector(value, length, name)
        values = values[:3] + (
            quaternion(values[3:], name) if length == 7 else [1.0, 0.0, 0.0, 0.0]
        )
    box = (workspace or {}).get("bounds", {}).get(arm_tag)
    if box and any(
        x < lo - 1e-6 or x > hi + 1e-6
        for x, lo, hi in zip(values[:3], box["min"], box["max"], strict=True)
    ):
        raise ApiArgumentError(f"{name} is outside the public {arm_tag} workspace box")
    return values


def distance(value, name, workspace, arm_tag):
    limit = (workspace or {}).get("max_distance_m", {}).get(arm_tag)
    return scalar(value, name, lower=-limit if limit is not None else None, upper=limit)


def _box(value):
    if isinstance(value, dict):
        if value.get("frame", "world") != "world":
            raise ApiArgumentError("workspace frame must be world")
        lo, hi = value.get("min"), value.get("max")
    else:
        try:
            lo, hi = value
        except (TypeError, ValueError):
            raise ApiArgumentError("workspace requires min/max three-vectors") from None
    lo, hi = vector(lo, 3, "workspace.min"), vector(hi, 3, "workspace.max")
    if any(a >= b for a, b in zip(lo, hi, strict=True)):
        raise ApiArgumentError("workspace.min must be smaller than workspace.max on every axis")
    return {"min": lo, "max": hi}


def _select_box(value, side):
    if value is None:
        return None
    if isinstance(value, dict):
        if value.get("frame", "world") != "world":
            raise ApiArgumentError("workspace frame must be world")
        value = value.get("bounds", value)
        if "left" in value or "right" in value:
            value = value.get(side)
    return None if value is None else _box(value)


def urdf_envelope(path, ee_joint, origin, tool_offset):
    """Sum chain lengths to enclose all joint rotations without reading state."""
    root = ET.parse(path).getroot()
    joints = {node.get("name"): node for node in root.findall("joint")}
    by_child = {node.find("child").get("link"): node for node in joints.values()}
    node = joints.get(ee_joint)
    if node is None:
        raise ValueError("EE joint missing from public URDF")
    reach, visited = abs(scalar(tool_offset, "tool_offset")), set()
    while node is not None:
        name = node.get("name")
        if name in visited:
            raise ValueError("cyclic URDF joint chain")
        visited.add(name)
        xyz = node.find("origin")
        reach += math.hypot(
            *[float(x) for x in (xyz.get("xyz", "0 0 0") if xyz is not None else "0 0 0").split()]
        )
        if node.get("type") == "prismatic":
            limit = node.find("limit")
            if limit is None:
                raise ValueError("unbounded prismatic joint")
            reach += max(abs(float(limit.get(key))) for key in ("lower", "upper"))
        elif node.get("type") not in {"fixed", "revolute", "continuous"}:
            raise ValueError("unsupported public URDF joint type")
        node = by_child.get(node.find("parent").get("link"))
    if not math.isfinite(reach) or reach <= 0:
        raise ValueError("invalid public URDF chain length")
    origin = vector(origin, 3, "robot_origin")
    return {"min": [x - reach for x in origin], "max": [x + reach for x in origin]}


def public_workspace(spec, args, robot):
    """Resolve public configuration, falling back to robot-only kinematics."""
    result = {"frame": "world", "bounds": {}, "source": {}, "max_distance_m": {}}
    explicit = spec.get("workspace", spec.get("workspace_bounds"))
    for side in ("left", "right"):
        config = args.get(f"{side}_embodiment_config", {})
        box = _select_box(explicit, side)
        source = "episode_config"
        if box is None:
            box = _select_box(config.get("workspace", config.get("workspace_bounds")), side)
            source = "embodiment_config"
        if box is None:
            try:
                # RoboTwin reports the grasp EE at bias - 0.12 from this joint.
                # Enclose both the grasp frame and tool end, without task poses.
                bias = float(getattr(robot, f"{side}_gripper_bias"))
                box = urdf_envelope(
                    getattr(robot, f"{side}_urdf_path"),
                    getattr(robot, f"{side}_ee_name"),
                    getattr(robot, f"{side}_entity_origion_pose").p,
                    max(abs(bias), abs(bias - 0.12)),
                )
                source = "public_urdf_chain_envelope"
            except (AttributeError, OSError, TypeError, ValueError, ET.ParseError):
                # Unsupported embodiments must provide an explicit box. Keeping
                # this visible avoids silently inventing arbitrary robot limits.
                source = "unavailable_finite_checks_only"
        result["source"][side] = source
        if box is not None:
            result["bounds"][side] = box
            result["max_distance_m"][side] = math.dist(box["min"], box["max"])
    return result
