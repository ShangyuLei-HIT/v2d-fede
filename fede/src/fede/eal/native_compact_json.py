"""Lossless JSON tree deltas for native evidence, without resampling physics.

None means an unchanged subtree. Explicit replacement operations keep JSON null,
list values, scalar types, signed zero and dictionary order unambiguous. Readers
must bind the surrounding sequence/keyframe/hash before applying these patches.
"""
from __future__ import annotations

import math

CODEC = "fede.native_json_delta.v1"


def _scalar(value):
    kind = type(value)
    if kind is float and not math.isfinite(value):
        raise ValueError("native compact evidence cannot contain nonfinite floats")
    return kind in (type(None), bool, int, float, str)


def clone_json(value):
    """Detach a validated JSON tree; no mutable result aliases its source."""
    if _scalar(value):
        return value
    if isinstance(value, dict):
        if any(type(key) is not str for key in value):
            raise TypeError("native compact JSON object keys must be strings")
        return {key: clone_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_json(item) for item in value]
    raise TypeError("native compact evidence requires a JSON tree")


def encode_delta(current, previous, *, trusted_immutable=False):
    """Return a lossless patch. Inputs are read only and must remain immutable."""
    if _scalar(current):
        if type(current) is type(previous) and current == previous:
            if type(current) is not float or current != 0. or math.copysign(1., current) == math.copysign(1., previous):
                return None
        return ["v", current]
    if trusted_immutable and current is previous and isinstance(current, (dict, list)):
        return None
    if isinstance(current, dict):
        if any(type(key) is not str for key in current):
            raise TypeError("native compact JSON object keys must be strings")
        if not isinstance(previous, dict):
            return ["v", clone_json(current)]
        changes = {}
        for key, item in current.items():
            patch = encode_delta(item, previous[key], trusted_immutable=trusted_immutable) if key in previous else ["v", clone_json(item)]
            if patch is not None:
                changes[key] = patch
        removed = [key for key in previous if key not in current]
        order = list(current) if tuple(current) != tuple(previous) else None
        return ["d", changes, removed, order] if changes or removed or order is not None else None
    if isinstance(current, list):
        if not isinstance(previous, list) or len(current) != len(previous):
            return ["v", clone_json(current)]
        changes = []
        for index, (item, old) in enumerate(zip(current, previous)):
            patch = encode_delta(item, old, trusted_immutable=trusted_immutable)
            if patch is not None:
                changes.append([index, patch])
        if not changes:
            return None
        # Dense changing vectors are cheaper as values than per-element patches.
        if len(changes) * 3 > len(current) * 2:
            return ["v", clone_json(current)]
        return ["l", len(current), changes]
    raise TypeError("native compact evidence requires a JSON tree")


def apply_delta(previous, patch):
    """Apply a validated patch without mutating its base or replacement values.

    Unchanged subtrees may be shared with the base. Public mutable readers should
    clone the result before yielding it, or retain immutable bases internally.
    """
    if patch is None:
        return previous
    if not isinstance(patch, list) or not patch:
        raise ValueError("invalid native compact patch")
    op = patch[0]
    if op == "v" and len(patch) == 2:
        return clone_json(patch[1])
    if op == "d" and len(patch) == 4 and isinstance(previous, dict):
        changes, removed, order = patch[1:]
        if (not isinstance(changes, dict) or not isinstance(removed, list)
                or any(type(key) is not str for key in changes)
                or any(type(key) is not str for key in removed)
                or len(set(removed)) != len(removed) or set(changes).intersection(removed)):
            raise ValueError("invalid native compact object patch")
        result = dict(previous)
        for key in removed:
            if key not in result:
                raise ValueError("native compact deletion lacks a base key")
            del result[key]
        for key, value in changes.items():
            if key not in previous and (not isinstance(value, list) or len(value) != 2 or value[0] != "v"):
                raise ValueError("new native compact key requires an explicit value")
            result[key] = apply_delta(previous.get(key), value)
        if order is not None:
            if (not isinstance(order, list) or any(type(key) is not str for key in order)
                    or len(order) != len(result) or set(order) != set(result)):
                raise ValueError("native compact object order differs from its keys")
            result = {key: result[key] for key in order}
        return result
    if op == "l" and len(patch) == 3 and isinstance(previous, list):
        length, changes = patch[1:]
        if type(length) is not int or length != len(previous) or not isinstance(changes, list):
            raise ValueError("native compact list base length differs")
        result, seen = list(previous), set()
        for item in changes:
            if (not isinstance(item, list) or len(item) != 2 or type(item[0]) is not int
                    or not 0 <= item[0] < length or item[0] in seen):
                raise ValueError("invalid native compact list patch")
            seen.add(item[0])
            result[item[0]] = apply_delta(previous[item[0]], item[1])
        return result
    raise ValueError("native compact patch/base types differ")
