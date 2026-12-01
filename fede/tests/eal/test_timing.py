from __future__ import annotations

import contextvars
import errno
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from fede.eal import timing


def rows(recorder):
    return [json.loads(line) for line in recorder.path.read_text().splitlines()]


class Clock:
    value = 1_000_000_000
    def __call__(self):
        return self.value
    def advance(self, seconds):
        self.value += int(seconds * 1e9)


def test_nested_inclusive_exclusive_and_observed_metrics(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(timing.time, "monotonic_ns", clock)
    with timing.TimingRecorder(tmp_path) as rec:
        with rec.span("round", round_id="H0") as outer:
            clock.advance(1)
            with rec.span("provider", category="model") as inner:
                inner["metrics"].update(network_seconds=None, model_seconds=None, output_tokens=12)
                clock.advance(2)
            clock.advance(1)
    end = {row["stage"]: row for row in rows(rec) if row["event_type"] == "span_end"}
    assert end["round"]["inclusive_wall_seconds"] == 4
    assert end["round"]["exclusive_wall_seconds"] == 2
    assert end["provider"]["exclusive_wall_seconds"] == 2
    assert end["provider"]["parent_span_id"] == outer["span_id"]
    assert end["provider"]["metrics"]["network_seconds"] is None


def test_overlapping_children_subtract_union_not_sum(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(timing.time, "monotonic_ns", clock)
    with timing.TimingRecorder(tmp_path) as rec:
        with rec.span("parent"):
            first_context, second_context = contextvars.copy_context(), contextvars.copy_context()
            first, second = rec.span("child_a"), rec.span("child_b")
            first_context.run(first.__enter__)
            clock.advance(1)
            second_context.run(second.__enter__)
            clock.advance(1)
            first_context.run(first.__exit__, None, None, None)
            clock.advance(1)
            second_context.run(second.__exit__, None, None, None)
            clock.advance(1)
    end = {row["stage"]: row for row in rows(rec) if row["event_type"] == "span_end"}
    assert end["child_a"]["inclusive_wall_seconds"] == end["child_b"]["inclusive_wall_seconds"] == 2
    assert end["parent"]["child_union_wall_seconds"] == 3
    assert end["parent"]["exclusive_wall_seconds"] == 1


def test_microtimers_aggregate_without_per_tick_events(tmp_path):
    with timing.TimingRecorder(tmp_path, flush_interval_seconds=3600) as rec:
        with rec.span("native"):
            for _ in range(10_000):
                with rec.measure("physics_step", category="physics") as item:
                    item["metrics"].update(physics_ticks=1, actual_sim_seconds=.001, network_seconds=None)
        rec.flush()
        rec.flush()
    events = rows(rec)
    assert len(events) == 5  # recorder, two coarse events, one aggregate delta, close
    aggregate = next(row["aggregates"][0] for row in events if row["event_type"] == "aggregate_flush")
    assert aggregate["count"] == 10_000
    assert aggregate["metric_totals"]["physics_ticks"] == 10_000
    assert aggregate["metric_totals"]["actual_sim_seconds"] == pytest.approx(10)
    assert aggregate["metric_totals"]["network_seconds"] is None
    assert aggregate["metric_unavailable_counts"]["network_seconds"] == 10_000


def test_exception_and_partial_intervals_are_explicit(tmp_path):
    rec = timing.TimingRecorder(tmp_path)
    with pytest.raises(ValueError):
        with rec.span("failed"):
            with rec.measure("operation"):
                raise ValueError("secret text must not be logged")
    with rec.span("interrupted"):
        rec.close()
    events = rows(rec)
    end = {row["stage"]: row for row in events if row["event_type"] == "span_end"}
    assert end["failed"]["status"] == "error" and end["failed"]["error_type"] == "ValueError"
    assert end["interrupted"]["status"] == "partial" and not end["interrupted"]["complete"]
    assert "secret text" not in rec.path.read_text()
    aggregate = next(row["aggregates"][0] for row in events if row["event_type"] == "aggregate_flush")
    assert aggregate["exception_count"] == 1


def test_threaded_measurements_are_not_lost(tmp_path):
    with timing.TimingRecorder(tmp_path, flush_interval_seconds=3600) as rec:
        def work(_):
            for _ in range(500):
                with rec.measure("readback") as interval:
                    interval["metrics"]["bytes"] = 2
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(work, range(4)))
    aggregate = next(row["aggregates"][0] for row in rows(rec) if row["event_type"] == "aggregate_flush")
    assert aggregate["count"] == 2000 and aggregate["metric_totals"]["bytes"] == 4000


def test_edquot_propagates_without_retry_or_fallback(tmp_path, monkeypatch):
    rec = timing.TimingRecorder(tmp_path)
    writes = []
    def fail(fd, data):
        writes.append(fd)
        raise OSError(errno.EDQUOT, "quota")
    monkeypatch.setattr(timing.os, "write", fail)
    with pytest.raises(OSError) as error:
        with rec.span("blocked"):
            pytest.fail("body cannot run if begin event could not be written")
    assert error.value.errno == errno.EDQUOT
    with pytest.raises(OSError):
        rec.flush()
    rec.close()
    assert len(writes) == 1


def test_disabled_and_environment_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr(timing, "_DEFAULT", None)
    monkeypatch.delenv("FEDE_TIMING_DIR", raising=False)
    with timing.timing_span("disabled") as item:
        assert item["span_id"] is None
    assert list(tmp_path.iterdir()) == []
    monkeypatch.setenv("FEDE_TIMING_DIR", str(tmp_path))
    monkeypatch.setenv("FEDE_TIMING_CONTEXT_JSON", json.dumps({"parent_span_id": "upstream", "round_id": "H0"}))
    with timing.timing_span("child"):
        pass
    rec = timing.get_timing_recorder()
    rec.close()
    begin = next(row for row in rows(rec) if row["event_type"] == "span_begin")
    assert begin["parent_span_id"] == "upstream" and begin["context"]["round_id"] == "H0"


def test_periodic_flushes_are_deltas(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(timing.time, "monotonic_ns", clock)
    with timing.TimingRecorder(tmp_path, flush_interval_seconds=5) as rec:
        for _ in range(12):
            with rec.measure("step"):
                clock.advance(1)
    deltas = [row for row in rows(rec) if row["event_type"] == "aggregate_flush"]
    assert [row["aggregates"][0]["count"] for row in deltas] == [5, 5, 2]
    assert all(row["snapshot_mode"] == "delta" for row in deltas)


def test_counter_only_records_do_not_claim_operation_duration(tmp_path):
    with timing.TimingRecorder(tmp_path) as rec:
        rec.increment("completed", {"trajectories": 2})
    aggregate = next(row["aggregates"][0] for row in rows(rec) if row["event_type"] == "aggregate_flush")
    assert aggregate["inclusive_wall_seconds"] == 0
    assert aggregate["metric_totals"]["trajectories"] == 2


def test_atexit_preserves_aggregates_and_marks_open_interval_partial(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path
    script = """import sys
from fede.eal.timing import TimingRecorder
rec = TimingRecorder(sys.argv[1])
span = rec.span('unfinished')
span.__enter__()
for index in range(10):
    with rec.measure('step') as value:
        value['metrics']['ticks'] = 1
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2] / "src"))
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], env=env, check=True)
    events = [json.loads(line) for path in tmp_path.glob("timing_*.jsonl") for line in path.read_text().splitlines()]
    assert sum(row["aggregates"][0]["count"] for row in events if row["event_type"] == "aggregate_flush") == 10
    assert next(row for row in events if row["event_type"] == "span_end")["status"] == "partial"
    assert events[-1]["event_type"] == "recorder_close"
