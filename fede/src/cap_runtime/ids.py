"""Stable identifiers and content hashes used by CAP artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "value"):
        return value.value
    raise TypeError(f"unsupported JSON value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Return deterministic compact JSON suitable for hashing."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=_json_default)


def canonical_bytes(value: Any) -> bytes:
    return canonical_json(value).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def sha256(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def new_id(prefix: str, *, now_ms: int | None = None) -> str:
    """Create a sortable, URL-safe id without an external ULID dependency."""

    timestamp = int(time.time() * 1000) if now_ms is None else int(now_ms)
    # UUID bytes preserve uniqueness while the millisecond prefix preserves order.
    entropy = os.urandom(10).hex()
    return f"{prefix}{timestamp:013x}{entropy}"


def state_digest(*arrays: Any, names: tuple[str, ...] = ()) -> str:
    """Hash float64 state arrays and optional names in a shape-aware format."""

    try:
        import numpy as np
    except ImportError:  # pragma: no cover - cap_runtime always has numpy
        np = None
    digest = hashlib.sha256()
    if names:
        digest.update(canonical_bytes(list(names)))
    for value in arrays:
        if np is not None:
            arr = np.asarray(value, dtype=np.float64)
            digest.update(canonical_bytes(list(arr.shape)))
            digest.update(arr.tobytes(order="C"))
        else:  # pragma: no cover
            digest.update(canonical_bytes(value))
    return "sha256:" + digest.hexdigest()

