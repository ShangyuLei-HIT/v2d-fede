"""Explicit, bounded program-memory snapshots for blockwise worker release."""
from __future__ import annotations

import json

import numpy as np

from .actors import ActorProxy, Pose
from .facade import ArmTag


def pack(value, depth=0, memo=None, arrays=None):
    memo = {} if memo is None else memo
    arrays = [] if arrays is None else arrays
    if depth > 32:
        raise ValueError("blockwise memory nesting exceeds 32")
    mutable = isinstance(value, (np.ndarray, list, dict, tuple))
    if mutable and id(value) in memo:
        return {"kind": "ref", "id": memo[id(value)]}
    tag = {}
    if mutable:
        tag = {"id": len(memo)}
        memo[id(value)] = tag["id"]
    def child(item):
        return pack(item, depth + 1, memo, arrays)
    if isinstance(value, ArmTag):
        return {"kind": "arm", "value": str(value)}
    if value is None or (isinstance(value, (bool, str, int, float)) and not isinstance(value, np.generic)):
        return {"kind": "scalar", "value": value}
    if isinstance(value, np.generic):
        if value.dtype.kind not in "biuf":
            raise ValueError("unsupported memory scalar dtype")
        return {"kind": "numpy_scalar", "dtype": str(value.dtype), "value": value.item()}
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        if any(np.shares_memory(value, previous) for previous in arrays):
            raise ValueError("distinct shared-memory array views cannot cross a block boundary")
        arrays.append(value)
        return {**tag, "kind": "array", "dtype": str(value.dtype),
                "shape": list(value.shape), "value": value.tolist()}
    if isinstance(value, Pose):
        return {"kind": "pose", "p": list(value.p), "q": list(value.q)}
    if isinstance(value, ActorProxy):
        return {"kind": "actor", "name": value.name}
    if isinstance(value, (list, tuple)):
        return {**tag, "kind": "tuple" if isinstance(value, tuple) else "list",
                "value": [child(v) for v in value]}
    if isinstance(value, dict):
        return {**tag, "kind": "dict", "value": [[child(k), child(v)] for k, v in value.items()]}
    raise ValueError("blockwise self.mem only supports numeric values, containers, Pose, ArmTag and actors")


def unpack(value, registry, depth=0, memo=None):
    memo = {} if memo is None else memo
    if depth > 32:
        raise ValueError("blockwise memory nesting exceeds 32")
    kind = value["kind"]
    def child(item):
        return unpack(item, registry, depth + 1, memo)
    if kind == "ref":
        if value["id"] not in memo:
            raise ValueError("cyclic tuples or invalid memory references are unsupported")
        return memo[value["id"]]
    if kind == "scalar":
        return value["value"]
    if kind == "numpy_scalar":
        dtype = np.dtype(value["dtype"])
        if dtype.kind not in "biuf":
            raise ValueError("unsupported memory scalar dtype")
        return dtype.type(value["value"])
    if kind == "array":
        dtype = np.dtype(value["dtype"])
        if dtype.kind not in "biuf":
            raise ValueError("unsupported memory array dtype")
        result = np.asarray(value["value"], dtype=dtype).reshape(value["shape"])
    elif kind == "pose":
        return Pose(tuple(value["p"]), tuple(value["q"]))
    elif kind == "arm":
        return ArmTag(value["value"])
    elif kind == "actor":
        return registry.get(value["name"])
    elif kind == "list":
        result = []
        memo[value["id"]] = result
        result.extend(child(v) for v in value["value"])
    elif kind == "tuple":
        result = tuple(child(v) for v in value["value"])
    elif kind == "dict":
        result = {}
        memo[value["id"]] = result
        result.update((child(k), child(v)) for k, v in value["value"])
    else:
        raise ValueError("unsupported memory snapshot kind")
    memo[value["id"]] = result
    return result


def snapshot(facade):
    state = {"schema": "fede.block_memory.v1", "memory": pack(facade.mem),
             "rng": pack(facade.rng.bit_generator.state)}
    if len(json.dumps(state, allow_nan=False).encode()) > 1024 * 1024:
        raise ValueError("blockwise memory exceeds 1 MiB")
    # Validate that reconstruction is possible before declaring a paused boundary.
    unpack(state["memory"], facade.registry)
    return state


def restore(facade, state):
    if state.get("schema") != "fede.block_memory.v1":
        raise ValueError("unsupported blockwise memory schema")
    if len(json.dumps(state, allow_nan=False).encode()) > 1024 * 1024:
        raise ValueError("blockwise memory exceeds 1 MiB")
    memory = unpack(state["memory"], facade.registry)
    if not isinstance(memory, dict):
        raise TypeError("blockwise memory must be a dictionary")
    facade.mem = memory
    facade.rng.bit_generator.state = unpack(state["rng"], facade.registry)
