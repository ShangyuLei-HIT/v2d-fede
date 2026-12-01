#!/usr/bin/env python3
"""Stat a formal run without following links or hashing large media files.

This is a working observation of existing files, never a quota query, capacity
estimate, GPU timer, or an assertion that a still-running output is complete.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import stat
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from tools.fede.build_cap_inventory import publish


def snapshot_storage(root, output=None):
    root, output = Path(root).resolve(), Path(output or root).resolve()
    started = time.time()
    index = root / "reports/global_trajectory_inventory.csv"
    native, source = {}, None
    if index.is_file():
        raw = index.read_bytes()
        source = {"path": str(index), "sha256": "sha256:" + hashlib.sha256(raw).hexdigest()}
        for row in csv.DictReader(raw.decode().splitlines()):
            directory = Path(row["source_path"])
            if row["entity_kind"] != "attempt_segment" or not directory.is_relative_to(root):
                continue
            native[directory] = {key: row.get(key) for key in ("source_path", "physical_episode_id", "execution_role", "experiment_scope")}
    totals, per_native, per_top, seen, errors = Counter(), {}, {}, set(), []

    def on_error(exc):
        errors.append({"path": exc.filename, "error": type(exc).__name__ + ": " + str(exc)})

    for directory, names, files in os.walk(root, followlinks=False, onerror=on_error):
        directory = Path(directory)
        owner = None
        for candidate in (directory, *directory.parents):
            if candidate in native:
                owner = candidate
                break
            if candidate == root:
                break
        # os.walk lists symlinked directories in names even with followlinks=False.
        entries = [directory / name for name in files]
        for name in names:
            path = directory / name
            if path.is_symlink():
                entries.append(path)
        for path in entries:
            try:
                item = path.lstat()
            except OSError as exc:
                on_error(exc)
                continue
            values = Counter()
            if stat.S_ISLNK(item.st_mode):
                values.update(symlink_entries=1, symlink_entry_bytes=item.st_size)
            elif stat.S_ISREG(item.st_mode):
                inode = (item.st_dev, item.st_ino)
                values.update(regular_file_entries=1, apparent_bytes=item.st_size, allocated_bytes_by_path=item.st_blocks * 512)
                if inode not in seen:
                    values["allocated_bytes_unique_inodes"] = item.st_blocks * 512
                    values["regular_unique_inodes"] = 1
                    seen.add(inode)
                else:
                    values["hardlink_duplicate_entries"] = 1
            else:
                values["other_file_entries"] = 1
            totals.update(values)
            top = path.relative_to(root).parts[0]
            per_top.setdefault(top, Counter()).update(values)
            if owner is not None:
                per_native.setdefault(owner, Counter()).update(values)
    result = {"schema": "fede.cap.storage_snapshot.v1", "status": "working", "source_root": str(root),
        "scan_started_unix": started, "scan_finished_unix": time.time(), "scan_is_atomic": False,
        "method": "os.walk(followlinks=False) plus lstat; no media hash reads, no df or quota inference",
        "totals": dict(totals), "by_top_directory": {key: dict(value) for key, value in sorted(per_top.items())},
        "by_native_attempt": [{**native[path], "stats": dict(per_native.get(path, {}))} for path in sorted(native)],
        "inventory_source": source, "account_available_bytes": None, "actual_platform_quota_known": False,
        "gpu_time_seconds": None, "gpu_time_source": "No GPU execution-time telemetry was recorded",
        "errors": errors, "notes": ["Apparent bytes are logical file lengths; allocated bytes use st_blocks*512",
            "By-path allocated totals can count hardlinks repeatedly; global unique-inode total removes this duplication",
            "Per-native allocation uses longest containing registered output directory; copied exports remain separate files",
            "Running files can change during scan; missing files/errors remain explicit; this does not certify a completed dataset",
            "Symlink targets are excluded, including directory symlinks; account quota and available bytes remain unknown"]}
    publish(output / "reports/storage_snapshot.json", (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode())
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="formal root receiving reports/storage_snapshot.json")
    parser.add_argument("--root", type=Path, help="source formal root, defaults to output")
    args = parser.parse_args(argv)
    result = snapshot_storage(args.root or args.output, args.output)
    print(json.dumps({key: result[key] for key in ("status", "totals", "account_available_bytes", "gpu_time_seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
