"""Read-only JSON snapshots for the privileged offline Data Engine role."""

from __future__ import annotations

import math
from collections.abc import Mapping


def snapshot_value(value, *, actor_names=None, seen=None):
    """Copy physical/authored data while keeping simulator handles out of code."""
    actor_names = actor_names or {}
    seen = set() if seen is None else seen
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"available": False, "reason": "non-finite"}
    if id(value) in actor_names:
        return {"actor_ref": actor_names[id(value)]}
    if id(value) in seen:
        return {"available": False, "reason": "cyclic reference"}
    seen = seen | {id(value)}
    if isinstance(value, Mapping):
        return {str(key): snapshot_value(item, actor_names=actor_names, seen=seen)
                for key, item in value.items() if isinstance(key, (str, int))}
    if isinstance(value, (list, tuple)):
        return [snapshot_value(item, actor_names=actor_names, seen=seen) for item in value]
    if hasattr(value, "p") and hasattr(value, "q"):
        return {"position": snapshot_value(list(value.p), seen=seen),
                "quaternion": snapshot_value(list(value.q), seen=seen)}
    # NumPy arrays/scalars are data; modules, callables and native simulator
    # objects are not returned as live capabilities.
    if type(value).__module__.split(".")[0] == "numpy":
        return snapshot_value(value.tolist(), actor_names=actor_names, seen=seen)
    return {"available": False, "reason": "live object is represented by typed read APIs",
            "type": type(value).__name__}


def task_context(task, actors):
    names = {id(actor): name for name, actor in actors.items()}
    return {"available": True, "basis": "world_fact", "authored_state": {
        name: snapshot_value(value, actor_names=names)
        for name, value in vars(task).items()
        if name not in {"scene", "robot", "viewer", "renderer", "engine"} and not callable(value)
    }}
