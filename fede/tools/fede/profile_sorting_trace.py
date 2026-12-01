#!/usr/bin/env python3
"""Bounded CPU replay of native trace capture; never runs physics or a policy.

The exact same committed journal prefix drives both trace implementations.
Raw journal bytes, retained history bytes and evaluator outputs must agree.
This measures capture overhead, not end-to-end native task throughput.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location("fede.eal.backends." + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(value):
    return hashlib.sha256(value).hexdigest()


def prefix(path, ticks):
    raw, rows = [], []
    with path.open("rb") as stream:
        for index in range(ticks * 3):
            line = stream.readline(8 * 1024 * 1024)
            if not line.endswith(b"\n"):
                raise ValueError("prefix is missing a complete, bounded journal row")
            raw.append(line)
            if sum(map(len, raw)) > 64 * 1024 * 1024:
                raise ValueError("diagnostic prefix exceeds its 64 MiB bound")
            row = json.loads(line)
            if row.get("schema") != "logistics.native_edge.v1" or row.get("phase") != ("begin", "applied", "commit")[index % 3]:
                raise ValueError("prefix is not consecutive complete native edges")
            rows.append(row)
    origin = rows[0]["physics_tick"]
    for index, row in enumerate(rows):
        tick = origin + index // 3
        if row["physics_tick"] != tick or row["phase"] == "commit" and row["physics_tick_end"] != tick + 1:
            raise ValueError("prefix has a physics clock gap")
    return b"".join(raw), rows


def signature(trace, evaluator):
    result = {}
    for name in ("observations", "actions", "events", "raw_edges"):
        history = getattr(trace, name).snapshot()
        checksum = hashlib.sha256()
        for row in history:
            # Both key order and exact scalar JSON spelling remain evidence.
            checksum.update(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n")
        result[name] = {"count": len(history), "logical_bytes_sha256": checksum.hexdigest()}
    result["evaluator"] = digest(json.dumps(evaluator.report(ended=False), sort_keys=True, allow_nan=False).encode())
    return result


def run_trial(module, rows, output, traced, *, history='streaming_zstd_v3', journal_codec='jsonl', owned=False):
    from logistics_benchmark.evaluator import SortingEvaluator
    from logistics_benchmark.runtime.backends.native_edges import NativeEdgeJournal, read_committed_prefix
    output.mkdir()
    previous_spool = os.environ.get("FEDE_EAL_HISTORY_SPOOL_DIR")
    os.environ["FEDE_EAL_HISTORY_SPOOL_DIR"] = str(output / "history")
    evaluator = SortingEvaluator(rows[0]["pre"]["physics"]["objects"], target="parcel_020",
                                 task="physical_sorting_single_v1", profile="realistic_v1")
    journal = NativeEdgeJournal(output / "native_edges.jsonl", durable_interval_s=.5,
                                max_pending_records=512, max_pending_bytes=4 * 1024 * 1024, codec=journal_codec)
    trace = module.NativeSortingTrace("cpu-prefix", journal=journal, evaluator=evaluator,
                                     sorting_history=history)
    if owned:
        from fede.eal.native_compact_json import clone_json
        rows = [clone_json(row) for row in rows]

    def policy_tracer(frame, event, arg):
        if frame.f_code.co_filename != "fixture_generated_program.py":
            return None
        return policy_tracer

    old_trace = sys.gettrace()
    wall, cpu = time.perf_counter(), time.process_time()
    try:
        if traced:
            sys.settrace(policy_tracer)
        for row in rows:
            trace.accept_owned_native_record(row) if owned else trace(row)
    finally:
        sys.settrace(old_trace)
        elapsed, cpu_elapsed = time.perf_counter() - wall, time.process_time() - cpu
        journal.close()
        if previous_spool is None:
            os.environ.pop("FEDE_EAL_HISTORY_SPOOL_DIR", None)
        else:
            os.environ["FEDE_EAL_HISTORY_SPOOL_DIR"] = previous_spool
    logical = read_committed_prefix(output / 'native_edges.jsonl')
    if logical['uncertain_tail'] or len(logical['committed']) != len(rows) // 3:
        raise ValueError('CPU capture lost a complete native edge')
    expanded = b''.join((json.dumps(edge[phase], sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
                        for edge in logical['committed'] for phase in ('begin', 'applied', 'commit'))
    result = {"wall_seconds": elapsed, "cpu_seconds": cpu_elapsed, "history_profile": history,
            "journal_codec": journal_codec, "owned_emission_input": owned,
            "signature": signature(trace, evaluator), "expanded_journal_sha256": digest(expanded),
            "journal_sha256": digest((output / "native_edges.jsonl").read_bytes())}
    result['saved_capture_bytes'] = sum(path.stat().st_size for path in output.rglob('*') if path.is_file())
    result['journal_bytes'] = (output / 'native_edges.jsonl').stat().st_size
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source-journal", "baseline-module", "candidate-module", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=10)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument('--candidate-history', default='streaming_zstd_v3')
    parser.add_argument('--candidate-journal-codec', choices=('jsonl', 'compact_delta_v1', 'zstd_rows_v1'), default='jsonl')
    parser.add_argument('--candidate-owned', action='store_true')
    args = parser.parse_args(argv)
    if not 1 <= args.ticks <= 100 or not 1 <= args.trials <= 5:
        parser.error("CPU diagnostics permit 1..100 ticks and 1..5 trials")
    if not args.output.resolve().is_relative_to((ROOT / "runs/test").resolve()):
        parser.error("disposable CPU replay output must remain under runs/test")
    args.output.mkdir(parents=True, exist_ok=False)
    # A diagnostic child must not append to a parent's formal timing output.
    os.environ.pop("FEDE_TIMING_DIR", None)
    os.environ.pop("FEDE_TIMING_CONTEXT_JSON", None)
    raw, rows = prefix(args.source_journal, args.ticks)
    (args.output / "input_prefix.jsonl").write_bytes(raw)
    modules = {name: load_module(path, "_profile_trace_" + name) for name, path in
               (("baseline", args.baseline_module), ("candidate", args.candidate_module))}
    metadata = {"physical_execution": False, "new_native_actions": 0, "source": str(args.source_journal.resolve()),
                "source_prefix_sha256": digest(raw), "source_ticks": args.ticks, "prefix_bytes": len(raw),
                "baseline_module_sha256": digest(args.baseline_module.read_bytes()),
                "candidate_module_sha256": digest(args.candidate_module.read_bytes()), "trials_per_mode": args.trials}
    (args.output / "registration.json").write_text(json.dumps(metadata, indent=2) + "\n")
    observations, expected = [], None
    for traced in (False, True):
        for trial in range(args.trials):
            for name in (("baseline", "candidate") if trial % 2 == 0 else ("candidate", "baseline")):
                options = ({'history': args.candidate_history, 'journal_codec': args.candidate_journal_codec,
                            'owned': args.candidate_owned} if name == 'candidate' else {})
                result = run_trial(modules[name], rows, args.output / f"traced{int(traced)}_{trial}_{name}", traced, **options)
                if result["expanded_journal_sha256"] != digest(raw):
                    raise ValueError("trace optimization changed expanded native journal bytes")
                if expected is None:
                    expected = result["signature"]
                elif result["signature"] != expected:
                    raise ValueError("trace optimization changed native histories or evaluator outputs")
                observations.append({"mode": name, "policy_tracing": traced, "trial": trial, **result})
                (args.output / "observations.json").write_text(json.dumps(observations, indent=2) + "\n")
    medians = {str(traced): {name: statistics.median(row["wall_seconds"] for row in observations
        if row["mode"] == name and row["policy_tracing"] is traced) for name in modules} for traced in (False, True)}
    sizes = {name: statistics.median(row['saved_capture_bytes'] for row in observations if row['mode'] == name) for name in modules}
    result = {**metadata, "all_journals_byte_identical": args.candidate_journal_codec == 'jsonl',
        "all_expanded_journals_byte_identical": True, "all_histories_and_evaluator_outputs_identical": True,
        "saved_capture_bytes": sizes, "saved_capture_reduction_fraction": 1 - sizes['candidate'] / sizes['baseline'],
        "median_seconds": medians, "replay_speedup": {key: value["baseline"] / value["candidate"] for key, value in medians.items()},
        "observations": observations, "limitations": ["Offline CPU capture replay; no physics, SDK readback or camera encoding",
            "Evaluator uses realistic_v1 with the prefix's object roster and no scene_config; compares identical inputs in both modes",
            "Final close and signature traversal excluded from measured loop in both modes; periodic fsync inside the loop remains measured",
            "Owned emission input conversion occurs before capture timing and is measured separately by the native emission benchmark",
            "A replay speedup is not an observed end-to-end trajectory throughput gain"]}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("median_seconds", "replay_speedup", "saved_capture_bytes", "saved_capture_reduction_fraction", "all_expanded_journals_byte_identical", "physical_execution")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
