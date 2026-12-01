"""Bounded primitive evidence without copying RGB-D, clouds or source text."""
from __future__ import annotations
import hashlib
import json
import numpy as np


def bounded_diagnostic_text(value, *, limit=32768):
    """Bound generated error prose before it is duplicated in durable traces.

    Hash the complete UTF-8 text in chunks. A generated replan can include an
    entire geometry/history mapping; encoding it as one byte string and then
    JSON-escaping it in several artifacts can consume gigabytes per failure.
    This bounds diagnostics only, never observations, sources or task facts.
    """
    value = str(value)
    if len(value) <= limit:
        return value
    digest = hashlib.sha256()
    for offset in range(0, len(value), 65536):
        digest.update(value[offset:offset + 65536].encode("utf-8"))
    marker = (f"\n[diagnostic truncated; original_characters={len(value)}; "
              f"utf8_sha256={digest.hexdigest()}]\n")
    prefix = (limit - len(marker)) * 3 // 4
    suffix = limit - len(marker) - prefix
    return value[:prefix] + marker + value[-suffix:]


def array_summary(value):
    if value.dtype.hasobject:
        return {"unsupported_array": "object_dtype", "shape": list(value.shape)}
    return {"array_sha256": "sha256:" + hashlib.sha256(value.tobytes(order="C")).hexdigest(),
            "dtype": value.dtype.str, "shape": list(value.shape)}


def digest(value):
    def default(item):
        if isinstance(item, np.ndarray): return array_summary(item)
        if isinstance(item, np.generic): return item.item()
        raise TypeError(type(item).__name__)
    try:
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                         allow_nan=False, default=default).encode()
        return {"value_sha256": "sha256:" + hashlib.sha256(raw).hexdigest(), "json_bytes": len(raw)}
    except (TypeError, ValueError):
        return {"summary_unavailable": "unsupported_or_nonfinite_value"}


def primitive_summary(value, *, depth=0):
    if isinstance(value, np.ndarray): return array_summary(value)
    if isinstance(value, np.generic): return primitive_summary(value.item(), depth=depth)
    if isinstance(value, str) and len(value) > 512:
        return {"text_chars": len(value), "text_sha256": "sha256:" + hashlib.sha256(value.encode()).hexdigest()}
    if isinstance(value, dict):
        if len(value) > 16 or depth >= 5:
            # A wide mapping's key list is itself the payload: the scene
            # contract carries 605 asset paths and 60 entity records. Name a
            # bounded prefix and hash the whole mapping, so a trace stays a
            # few hundred bytes instead of tens of kilobytes.
            keys = [str(key) for key in value]
            return {"mapping_keys": keys[:8], "mapping_key_count": len(keys),
                    "mapping_keys_sha256": "sha256:" + hashlib.sha256(
                        "\n".join(keys).encode()).hexdigest(), **digest(value)}
        return {str(key): primitive_summary(item, depth=depth+1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        if len(value) > 16 or depth >= 5:
            return {"sequence_length": len(value), **digest(value),
                    "preview": [primitive_summary(item, depth=depth+1) for item in value[:3]] if depth < 5 else []}
        return [primitive_summary(item, depth=depth+1) for item in value]
    return value
