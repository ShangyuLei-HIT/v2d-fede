"""Versioned posthoc sidecars; legacy Pass-B readers keep their v1 contract."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

SCHEMA = "fede.posthoc_semantic.v1"


def build_sidecar(attempt_id: str, segments: list[Mapping[str, Any]], *,
                  source: str = "native_blocks") -> dict[str, Any]:
    normalized = []
    for index, segment in enumerate(segments):
        row = dict(segment)
        row.setdefault("segment_id", index)
        row.setdefault("label", "unknown")
        row.setdefault("confidence", None)
        normalized.append(row)
    value = {"schema": SCHEMA, "attempt_id": attempt_id, "segments": normalized,
             "source": source, "vlm_called": False}
    errors = validate_sidecar(value)
    if errors:
        raise ValueError("invalid sidecar: " + ", ".join(errors))
    return value


def validate_sidecar(value: Mapping[str, Any]) -> list[str]:
    errors = []
    if value.get("schema") != SCHEMA:
        errors.append("schema")
    if not isinstance(value.get("attempt_id"), str) or not value["attempt_id"]:
        errors.append("attempt_id")
    if value.get("vlm_called") is not False:
        errors.append("vlm_called must be false for the M7 sidecar")
    if not isinstance(value.get("source"), str) or not value["source"]:
        errors.append("source")
    segments = value.get("segments")
    if not isinstance(segments, list):
        return [*errors, "segments"]
    ids = set()
    for index, row in enumerate(segments):
        prefix = f"segments[{index}]"
        if not isinstance(row, Mapping):
            errors.append(prefix)
            continue
        identifier = row.get("segment_id")
        if type(identifier) not in (str, int) or identifier in ids:
            errors.append(prefix + ".segment_id")
        else:
            ids.add(identifier)
        if not isinstance(row.get("label"), str) or not row["label"]:
            errors.append(prefix + ".label")
        confidence = row.get("confidence")
        if confidence is not None and (type(confidence) not in (float, int)
                or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            errors.append(prefix + ".confidence")
        if "start_tick" in row or "end_tick" in row:
            start, end = row.get("start_tick"), row.get("end_tick")
            if type(start) is not int or type(end) is not int or not 0 <= start <= end:
                errors.append(prefix + ".tick_range")
    return errors


def write_sidecar(value: Mapping[str, Any], path: str | Path) -> Path:
    errors = validate_sidecar(value)
    if errors:
        raise ValueError("invalid sidecar: " + ", ".join(errors))
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(dict(value), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    # Deterministic reruns are allowed; changing an existing artifact is not.
    if target.exists():
        if target.read_text() != encoded:
            raise FileExistsError(target)
        return target
    with target.open("x") as handle:
        handle.write(encoded)
    return target


def annotate_native_attempt(path: str | Path, output: str | Path, *,
                            action_schema: Mapping[str, Any] | None = None) -> Path:
    """Create a separate v2 continuous annotation from a verified EAL bundle.

    This entry point never changes the sealed source or upgrades a legacy
    unknown action schema by guessing its motor ordering.
    """
    from .annotations import annotate_attempt, write_annotation
    from .export.continuous import load_eal_attempt

    record = load_eal_attempt(path, action_schema=action_schema)
    return write_annotation(annotate_attempt(record), output)


__all__ = ["annotate_native_attempt", "build_sidecar", "validate_sidecar", "write_sidecar"]
