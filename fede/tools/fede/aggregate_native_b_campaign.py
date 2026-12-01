#!/usr/bin/env python3
"""Aggregate the partitioned formal native-B campaign receipts.

The runner is intentionally single-worker, so the formal campaign may be
partitioned across task groups.  This tool only reads the immutable partition
manifests and source E0 rows; it never starts a worker or contacts a provider.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _source_pairs(root: Path) -> set[tuple[str, int]]:
    pairs: set[tuple[str, int]] = set()
    for path in sorted(root.rglob("result.json")):
        row = _read_json(path)
        if row.get("status") != "valid":
            continue
        pairs.add((str(row.get("task", "")), int(row["seed"])))
    return pairs


def _gate_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    def gate(name: str, field: str = "pass") -> int:
        return sum(1 for row in rows if ((row.get("gates") or {}).get(name) or {}).get(field) is True)

    return {
        "expert_digest_match": sum(
            1
            for row in rows
            if ((row.get("gates") or {}).get("expert_stream") or {}).get("digest_match") is True
        ),
        "fresh_replay_pass": gate("fresh_replay"),
        "fresh_replay_digest_match": sum(
            1
            for row in rows
            if ((row.get("gates") or {}).get("fresh_replay") or {}).get("digest_match") is True
        ),
        "fresh_replay_verdict_match": sum(
            1
            for row in rows
            if ((row.get("gates") or {}).get("fresh_replay") or {}).get("verdict_match") is True
        ),
        "render_replay_pass": gate("render_replay"),
        "render_frame_ok": sum(
            1
            for row in rows
            if ((row.get("gates") or {}).get("render_replay") or {}).get("frame_ok") is True
        ),
        "hdf5_export_pass": sum(
            1
            for row in rows
            if ((row.get("gates") or {}).get("hdf5_export") or {}).get("status") == "pass"
        ),
    }


def _summarize(
    embodiment: str,
    source_root: Path,
    manifest_paths: list[Path],
) -> dict[str, Any]:
    source = _source_pairs(source_root)
    rows: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    for path in manifest_paths:
        manifest = _read_json(path)
        manifests.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "records": len(manifest.get("records", [])),
                "summary": manifest.get("summary"),
            }
        )
        rows.extend(manifest.get("records", []))

    key_counts = Counter((str(row.get("task", "")), int(row.get("seed", 0))) for row in rows)
    keys = set(key_counts)
    duplicate_keys = sorted([key for key, count in key_counts.items() if count != 1])
    valid_rows = [row for row in rows if row.get("status") == "valid"]
    gates = _gate_counts(valid_rows)
    loader_rows = [
        int(((row.get("gates") or {}).get("hdf5_export") or {}).get("loader", {}).get("rows", 0))
        for row in valid_rows
    ]
    elapsed = [float(row["elapsed_seconds"]) for row in valid_rows if row.get("elapsed_seconds") is not None]
    task_counts = Counter(str(row.get("task", "")) for row in valid_rows)
    expected = len(source)
    complete = (
        len(rows) == expected
        and keys == source
        and not duplicate_keys
        and len(valid_rows) == expected
        and all(value == expected for value in gates.values())
    )
    return {
        "embodiment": embodiment,
        "source_root": str(source_root),
        "expected_valid_source_rows": expected,
        "partition_manifests": manifests,
        "records": len(rows),
        "unique_task_seed_pairs": len(keys),
        "duplicate_task_seed_pairs": [list(key) for key in duplicate_keys],
        "status_counts": dict(Counter(str(row.get("status")) for row in rows)),
        "gate_counts": gates,
        "hdf5_rows": sum(loader_rows),
        "hdf5_schema": "xpolicylab.xspark.v1.0",
        "task_counts": dict(sorted(task_counts.items())),
        "elapsed_seconds": {
            "min": min(elapsed) if elapsed else None,
            "max": max(elapsed) if elapsed else None,
            "mean": statistics.mean(elapsed) if elapsed else None,
        },
        "provider": None,
        "recovery": "unsupported",
        "complete": complete,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aloha-source", type=Path, required=True)
    parser.add_argument("--franka-source", type=Path, required=True)
    parser.add_argument("--aloha-manifest", type=Path, nargs=2, required=True)
    parser.add_argument("--franka-manifest", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    result = {
        "schema": "fede.native_b.formal.aggregate.v1",
        "campaign": "native-B-10task-20seed-2embodiment",
        "aloha": _summarize("aloha-agilex", args.aloha_source, args.aloha_manifest),
        "franka": _summarize("franka-panda", args.franka_source, args.franka_manifest),
    }
    result["complete"] = bool(result["aloha"]["complete"] and result["franka"]["complete"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "complete": result["complete"]}, ensure_ascii=False))
    return 0 if result["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
