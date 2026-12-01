"""Timing measures real advancement without changing native execution evidence."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from fede.eal import timing
from fede.eal.native_timing import timed_physics_step


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    monkeypatch.delenv("FEDE_TIMING_DIR", raising=False)
    monkeypatch.setattr(timing, "_DEFAULT", None)
    recorder = timing.configure_timing(tmp_path / "timing", context={"purpose": "test"},
                                       flush_interval_seconds=600)
    yield recorder
    recorder.close()


def aggregates(recorder):
    recorder.flush()
    return [item for row in map(json.loads, recorder.path.read_text().splitlines())
            if row["event_type"] == "aggregate_flush" for item in row["aggregates"]]


def test_physics_step_measures_actual_partial_advancement_and_preserves_error(recorder):
    world = SimpleNamespace(current_time=0., current_time_step_index=0)
    calls = []

    def step(*, render):
        calls.append(render)
        world.current_time += .001
        world.current_time_step_index += 1
        return "native-result"

    world.step = step
    assert timed_physics_step(world) == "native-result"
    assert timed_physics_step(world) == "native-result"

    def partial(*, render):
        calls.append(render)
        world.current_time += .00025
        raise RuntimeError("original native failure")

    world.step = partial
    with pytest.raises(RuntimeError, match="original native failure"):
        timed_physics_step(world)
    rows = [row for row in aggregates(recorder) if row["stage"] == "native.physics.step"]
    assert sum(row["count"] for row in rows) == 3
    assert sum(row["exception_count"] for row in rows) == 1
    assert sum(row["metric_totals"]["physics_ticks"] for row in rows) == 2
    assert sum(row["metric_totals"]["actual_sim_seconds"] for row in rows) == pytest.approx(.00225)
    assert calls == [False, False, False]


def test_disabled_timing_does_not_request_clock_or_change_step(monkeypatch):
    monkeypatch.delenv("FEDE_TIMING_DIR", raising=False)
    monkeypatch.setattr(timing, "_DEFAULT", None)

    class World:
        def __getattr__(self, name):
            raise AssertionError("disabled diagnostic read: " + name)

        def step(self, *, render):
            assert render is False
            return 17

    assert timed_physics_step(World()) == 17


def test_missing_clock_is_unknown_and_does_not_mask_native_failure(recorder):
    def fail(**kwargs):
        raise LookupError("physics failure")
    with pytest.raises(LookupError, match="physics failure"):
        timed_physics_step(SimpleNamespace(step=fail))
    row = aggregates(recorder)[0]
    assert row["metric_totals"]["actual_sim_seconds"] is None
    assert row["metric_unavailable_counts"]["physics_ticks"] == 1


def test_hot_physics_timing_aggregates_without_per_step_json(recorder):
    world = SimpleNamespace(current_time=0., current_time_step_index=0)

    def step(*, render):
        world.current_time += .001
        world.current_time_step_index += 1

    world.step = step
    for _ in range(1000):
        timed_physics_step(world)
    # The long test interval keeps the periodic flush disabled. Only recorder
    # registration exists until an explicit flush; ticks stay in counters.
    assert len(recorder.path.read_text().splitlines()) == 1
    rows = aggregates(recorder)
    assert len(rows) == 1
    assert rows[0]["count"] == 1000
    assert rows[0]["metric_totals"]["physics_ticks"] == 1000
    assert rows[0]["metric_totals"]["actual_sim_seconds"] == pytest.approx(1.)


def test_journal_bytes_and_committed_prefix_unchanged_with_timing(tmp_path, monkeypatch):
    from logistics_benchmark.runtime.backends.native_edges import NativeEdgeJournal, read_committed_prefix

    monkeypatch.delenv("FEDE_TIMING_DIR", raising=False)
    monkeypatch.setattr(timing, "_DEFAULT", None)
    records = [{"schema": "logistics.native_edge.v1", "phase": phase, "physics_tick": 0,
                **({"physics_tick_end": 1} if phase == "commit" else {})}
               for phase in ("begin", "applied", "commit")]
    plain, measured = tmp_path / "plain.jsonl", tmp_path / "measured.jsonl"
    with NativeEdgeJournal(plain) as journal:
        for row in records:
            journal(row)
    recorder = timing.configure_timing(tmp_path / "timing", flush_interval_seconds=600)
    try:
        with NativeEdgeJournal(measured) as journal:
            for row in records:
                journal(row)
    finally:
        recorder.close()
    assert measured.read_bytes() == plain.read_bytes()
    assert read_committed_prefix(measured) == read_committed_prefix(plain)
    events = list(map(json.loads, recorder.path.read_text().splitlines()))
    assert all(row["event_type"] not in {"span_begin", "span_end"} for row in events)


def test_native_child_timing_ids_are_isolated_and_do_not_enter_task_request(tmp_path, monkeypatch):
    from fede.eal.scenes import native
    import os

    monkeypatch.delenv("FEDE_TIMING_DIR", raising=False)
    monkeypatch.delenv("FEDE_TIMING_CONTEXT_JSON", raising=False)
    monkeypatch.setattr(timing, "_DEFAULT", None)
    monkeypatch.setattr(native, "load_scene", lambda _: {
        "task": {"id": "logistics_sorting"}, "embodiment": {"id": "g1_dex3"}})
    monkeypatch.setattr(native, "source_versions", lambda *args: {})
    children = []

    def supervise(command, *, output, env, **kwargs):
        children.append((output, env.copy()))
        (output / "native_receipt.json").write_text(json.dumps({"status": "failed"}))
        return 1, False

    monkeypatch.setattr(native, "supervise_process", supervise)
    for candidate in ("a", "b"):
        native.run_native_attempt(tmp_path / "scene.json", tmp_path / candidate,
            mode="initialization", timing_context={"candidate_id": candidate,
                "campaign_id": "test", "credentials": "must_not_propagate"})
    assert "FEDE_TIMING_DIR" not in os.environ
    assert "FEDE_TIMING_CONTEXT_JSON" not in os.environ
    for output, env in children:
        context = json.loads(env["FEDE_TIMING_CONTEXT_JSON"])
        assert context["candidate_id"] == output.name
        assert context["robot"] == "g1_dex3"
        assert "credentials" not in context
        assert env["FEDE_TIMING_DIR"] == str(output / "timing")
        assert "timing_context" not in json.loads((output / "native_request.json").read_text())
