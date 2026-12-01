#!/usr/bin/env python3
"""Replay identical native journal records to measure serialization and fsync.

This is an I/O diagnostic, not a new physical trajectory or a task result.
Both implementations must emit byte-identical journals; periodic durability
also verifies the completed prefix against its final fsync watermark.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-journal", type=Path, required=True)
    parser.add_argument("--baseline-module", type=Path, required=True)
    parser.add_argument("--candidate-module", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=100)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args(argv)
    if not 1 <= args.ticks <= 1000 or not 1 <= args.trials <= 5:
        parser.error("bounded diagnostics allow 1–1000 ticks and 1–5 trials")
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    with args.source_journal.open() as stream:
        for line in stream:
            records.append(json.loads(line))
            if len(records) == 3 * args.ticks:
                break
    if len(records) != 3 * args.ticks or any(records[i]["phase"] != ("begin", "applied", "commit")[i % 3]
                                             for i in range(len(records))):
        raise ValueError("source does not contain the registered complete physical prefix")
    started = time.perf_counter()
    payload = b"".join((json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
                       for row in records)
    serialization_s = time.perf_counter() - started
    payload_hash = hashlib.sha256(payload).hexdigest()
    baseline, candidate = module(args.baseline_module, "journal_before"), module(args.candidate_module, "journal_after")
    registration = {"schema": "fede.journal.io_diagnostic.v1", "physical_execution": False,
        "source_journal": str(args.source_journal.resolve()), "source_prefix_sha256": payload_hash,
        "native_source_ticks": args.ticks, "new_native_actions": 0, "records": len(records), "bytes_per_trial": len(payload),
        "baseline_source_sha256": hashlib.sha256(args.baseline_module.read_bytes()).hexdigest(),
        "candidate_source_sha256": hashlib.sha256(args.candidate_module.read_bytes()).hexdigest(),
        "candidate_policy": {"durable_interval_s": .25, "max_pending_records": 256, "max_pending_bytes": 8 * 1024 * 1024},
        "trials": args.trials, "order": "alternate first implementation each trial", "serialization_only_seconds": serialization_s}
    (args.output / "registration.json").write_text(json.dumps(registration, indent=2) + "\n")
    observations = []
    original_fsync = os.fsync
    for trial in range(args.trials):
        for label in (("baseline", "periodic") if trial % 2 == 0 else ("periodic", "baseline")):
            counters = {"fsync_calls": 0, "fsync_seconds": 0.}

            def measured_fsync(fd, counters=counters):
                start = time.perf_counter()
                try:
                    return original_fsync(fd)
                finally:
                    counters["fsync_calls"] += 1
                    counters["fsync_seconds"] += time.perf_counter() - start

            path = args.output / f"{trial:02d}_{label}.jsonl"
            start = time.perf_counter()
            os.fsync = measured_fsync
            try:
                cls = baseline.NativeEdgeJournal if label == "baseline" else candidate.NativeEdgeJournal
                kwargs = {} if label == "baseline" else registration["candidate_policy"]
                with cls(path, **kwargs) as journal:
                    for row in records:
                        journal(row)
            finally:
                os.fsync = original_fsync
            elapsed = time.perf_counter() - start
            if hashlib.sha256(path.read_bytes()).hexdigest() != payload_hash:
                raise ValueError("journal optimization changed recorded native facts")
            prefix = candidate.read_committed_prefix(path)
            if len(prefix["committed"]) != args.ticks or prefix["uncertain_tail"]:
                raise ValueError("closed journal lost a committed native edge")
            observations.append({"trial": trial, "mode": label, "wall_seconds": elapsed, **counters,
                                 "sha256": payload_hash, "native_source_ticks": args.ticks})
            (args.output / "observations.json").write_text(json.dumps(observations, indent=2) + "\n")
    means = {label: statistics.mean(row["wall_seconds"] for row in observations if row["mode"] == label)
             for label in ("baseline", "periodic")}
    result = {**registration, "measurements": observations, "mean_wall_seconds": means,
        "diagnostic_wall_ratio_baseline_over_candidate": means["baseline"] / means["periodic"],
        "all_raw_records_byte_identical": True, "all_closed_prefixes_verified": True,
        "limitations": ["I/O replay excludes physics, native state readback, media, deep-copy and final bundle serialization",
                        "A microbenchmark ratio is not a measured end-to-end simulation throughput gain"]}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"mean_wall_seconds": means, "wall_ratio": result["diagnostic_wall_ratio_baseline_over_candidate"],
                      "bytes_per_trial": len(payload), "physical_execution": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
