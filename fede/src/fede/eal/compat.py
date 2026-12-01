"""Loss-aware readers for legacy ``fede.*.v1`` and benchmark records."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .schema import canonical_json, sha256


def read_legacy(document: Mapping[str, Any], *, source: str = "legacy") -> dict[str, Any]:
    """Normalize an old record without inventing missing evidence."""

    value = dict(document)
    source_schema = str(value.get("schema", "unknown"))
    return {
        "schema": "fede.eal.compat.v1",
        "source_schema": source_schema,
        "source": source,
        "source_sha256": sha256(value),
        "availability": {
            "world_fact": bool(value.get("world_fact") or value.get("state") or value.get("physics")),
            "robot_observable": bool(value.get("robot_observable") or value.get("observations") or value.get("frames")),
            "native_action": bool(value.get("actions") or value.get("trajectory") or value.get("commands")),
            "checkpoint": bool(value.get("checkpoint") or value.get("snapshot")),
            "contact": bool(value.get("contact") or value.get("contacts") or value.get("events")),
        },
        "source_fidelity": "partial",
        "loss_report": {
            "missing": [
                field
                for field, present in {
                    "ego": bool(value.get("ego") or value.get("frames")),
                    "contact": bool(value.get("contact") or value.get("contacts")),
                    "checkpoint": bool(value.get("checkpoint") or value.get("snapshot")),
                }.items()
                if not present
            ],
            "privileged_possible": True,
        },
        "payload": value,
    }


def migrate_file(source: str | Path, destination: str | Path) -> dict[str, Any]:
    """Write a new canonical compatibility bundle; never mutate ``source``."""

    source_path, destination_path = Path(source), Path(destination)
    if destination_path.exists():
        raise FileExistsError(destination_path)
    document = json.loads(source_path.read_text(encoding="utf-8"))
    migrated = read_legacy(document, source=str(source_path))
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    destination_path.write_text(canonical_json(migrated) + "\n", encoding="utf-8")
    return migrated


__all__ = ["migrate_file", "read_legacy"]

