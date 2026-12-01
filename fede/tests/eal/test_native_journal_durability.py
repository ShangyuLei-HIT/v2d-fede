"""Crash-visible data must never outrun the last confirmed durable boundary."""
import json

import pytest

from logistics_benchmark.runtime.backends.native_edges import (
    NativeEdgeJournal,
    read_committed_prefix,
)


def edge(tick):
    return [
        {"schema": "logistics.native_edge.v1", "phase": "begin", "physics_tick": tick, "pre": {"qpos": [0.]}},
        {"schema": "logistics.native_edge.v1", "phase": "applied", "physics_tick": tick, "applied": {"joint_efforts": [1.]}},
        {"schema": "logistics.native_edge.v1", "phase": "commit", "physics_tick": tick,
         "physics_tick_end": tick + 1, "post": {"qpos": [1.]}},
    ]


def test_visible_complete_tail_is_not_a_durable_training_prefix(tmp_path):
    path = tmp_path / "edges.jsonl"
    journal = NativeEdgeJournal(path, durable_interval_s=10., clock=lambda: 0.)
    for row in edge(0):
        journal(row)
    assert path.stat().st_size > 0
    prefix = read_committed_prefix(path)
    assert prefix["committed"] == []
    assert prefix["last_committed_physics_tick"] is None
    assert prefix["uncertain_tail"][0]["reason"] == "tail_not_confirmed_durable"
    journal._stream.close()  # Model abrupt death: intentionally skip close/fsync.
    assert read_committed_prefix(path)["committed"] == []


def test_sync_close_and_per_record_mode_preserve_identical_raw_actions(tmp_path):
    old, new = tmp_path / "strict.jsonl", tmp_path / "periodic.jsonl"
    with NativeEdgeJournal(old) as strict, NativeEdgeJournal(new, durable_interval_s=100., clock=lambda: 0.) as periodic:
        for tick in range(3):
            for row in edge(tick):
                strict(row)
                periodic(row)
        periodic.sync()
        assert read_committed_prefix(new)["last_committed_physics_tick"] == 3
    assert old.read_bytes() == new.read_bytes()
    assert len(read_committed_prefix(new)["committed"]) == 3
    assert not read_committed_prefix(new)["uncertain_tail"]


def test_partial_durable_edge_does_not_get_a_fabricated_commit(tmp_path):
    journal = NativeEdgeJournal(tmp_path / "edges.jsonl", durable_interval_s=100., clock=lambda: 0.)
    for row in edge(7)[:2]:
        journal(row)
    journal.sync()
    prefix = read_committed_prefix(journal.path)
    assert not prefix["committed"]
    assert prefix["uncertain_tail"][0]["reason"] == "uncommitted_native_edge"
    journal.close()


def test_durable_prefix_checksum_rejects_changed_native_state(tmp_path):
    with NativeEdgeJournal(tmp_path / "edges.jsonl", durable_interval_s=1.) as journal:
        for row in edge(0):
            journal(row)
    journal.path.write_bytes(journal.path.read_bytes().replace(b'"qpos":[0.0]', b'"qpos":[9.0]'))
    with pytest.raises(ValueError, match="checksum"):
        read_committed_prefix(journal.path)


def test_edquot_keeps_previous_durable_watermark_and_propagates(tmp_path, monkeypatch):
    import logistics_benchmark.runtime.backends.native_edges as module
    journal = NativeEdgeJournal(tmp_path / "edges.jsonl", durable_interval_s=100., clock=lambda: 0.)
    for row in edge(0):
        journal(row)
    before = journal.watermark_path.read_bytes()

    def exhausted(fd):
        raise OSError(122, "simulated quota")

    monkeypatch.setattr(module.os, "fsync", exhausted)
    with pytest.raises(OSError) as caught:
        journal.sync()
    assert caught.value.errno == 122
    assert journal.watermark_path.read_bytes() == before
    journal._stream.close()
    assert not read_committed_prefix(journal.path)["committed"]


def test_count_interval_and_byte_limits_trigger_sync(tmp_path):
    now = [0.]
    with NativeEdgeJournal(tmp_path / "edges.jsonl", durable_interval_s=1., max_pending_records=3,
                           max_pending_bytes=10000, clock=lambda: now[0]) as journal:
        for row in edge(0):
            journal(row)
        assert read_committed_prefix(journal.path)["last_committed_physics_tick"] == 1
        now[0] = 2.
        journal(edge(1)[0])
        marker = json.loads(journal.watermark_path.read_text())
        assert marker["record_count"] == 4
        assert marker["last_committed_physics_tick"] == 1
    with NativeEdgeJournal(tmp_path / "small.jsonl", durable_interval_s=100.,
                           max_pending_bytes=10, clock=lambda: 0.) as journal:
        journal(edge(0)[0])
        assert json.loads(journal.watermark_path.read_text())["record_count"] == 1


@pytest.mark.parametrize("kwargs", [
    {"durable_interval_s": 0}, {"durable_interval_s": float("nan")},
    {"durable_interval_s": 1., "fsync": False}, {"max_pending_records": True},
])
def test_invalid_durability_policy_never_opens_output(tmp_path, kwargs):
    path = tmp_path / "edges.jsonl"
    with pytest.raises(ValueError):
        NativeEdgeJournal(path, **kwargs)
    assert not path.exists()
