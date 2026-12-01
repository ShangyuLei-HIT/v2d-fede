"""Canonical identifiers and content hashes.

No external ULID implementation is required.  IDs remain sortable by their
millisecond prefix while retaining enough random entropy for concurrent jobs.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Any


def _json_default(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if hasattr(value, "value"):
        return value.value
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"unsupported value for canonical JSON: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Serialize a value deterministically for hashes and wire payloads."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=_json_default,
    )


def canonical_bytes(value: Any) -> bytes:
    return canonical_json(value).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def sha256(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def new_id(prefix: str, *, now_ms: int | None = None) -> str:
    """Return a sortable, URL-safe identifier (``prefix`` is kept verbatim)."""

    timestamp = int(time.time() * 1000) if now_ms is None else int(now_ms)
    return f"{prefix}{timestamp:013x}{os.urandom(10).hex()}"


def state_digest(*arrays: Any, names: tuple[str, ...] = ()) -> str:
    """Hash float64 arrays with shape and optional names included.

    Including shape prevents concatenation ambiguities.  The conversion to
    float64 mirrors FEDE's replay digest definition.
    """

    import numpy as np

    digest = hashlib.sha256()
    digest.update(canonical_bytes(list(names)))
    for value in arrays:
        array = np.asarray(value, dtype=np.float64)
        digest.update(canonical_bytes(list(array.shape)))
        digest.update(array.tobytes(order="C"))
    return "sha256:" + digest.hexdigest()
