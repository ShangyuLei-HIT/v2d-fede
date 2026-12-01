import json
import math

import pytest

from fede.eal.native_compact_json import apply_delta, clone_json, encode_delta
from logistics_benchmark.runtime.backends.native_edges import NativeEdgeJournal, read_committed_prefix


def test_delta_preserves_order_scalar_types_signed_zero_and_detachment():
    previous = {"static": {"long": [0.] * 100}, "value": 1, "zero": 0., "removed": 2}
    current = {"zero": -0., "value": 1., "static": previous["static"], "new": [None, True, "字"]}
    before = clone_json(previous)
    expanded = apply_delta(previous, encode_delta(current, previous))
    assert list(expanded) == list(current)
    assert type(expanded["value"]) is float
    assert math.copysign(1., expanded["zero"]) == -1.
    assert previous == before
    assert json.dumps(expanded, ensure_ascii=False) == json.dumps(current, ensure_ascii=False)
    public = clone_json(expanded)
    public["static"]["long"][0] = 9
    assert previous["static"]["long"][0] == 0.


@pytest.mark.parametrize("value", [float("nan"), {"a": float("inf")}, [float("-inf")], {1: "bad"}, (1, 2)])
def test_non_json_input_rejected(value):
    with pytest.raises((ValueError, TypeError)):
        encode_delta(value, None)


@pytest.mark.parametrize("patch", [
    ["d", {}, ["missing"], None], ["d", {"new": None}, [], None],
    ["d", {}, [], ["wrong"]], ["l", 2, [[0, ["v", 1]], [0, ["v", 2]]]],
    ["v", float("nan")], ["unknown"],
])
def test_malformed_patch_rejected(patch):
    base = [0, 0] if patch[0] == "l" else {"old": 1}
    with pytest.raises((ValueError, TypeError)):
        apply_delta(base, patch)


def records(ticks):
    for tick in range(ticks):
        state = {"static": {str(i): [0.] * 32 for i in range(20)}, "time": tick / 1000}
        yield {"schema": "logistics.native_edge.v1", "phase": "begin", "physics_tick": tick, "pre": state}
        yield {"schema": "logistics.native_edge.v1", "phase": "applied", "physics_tick": tick,
               "applied": {"joint_efforts": [float(tick)]}}
        yield {"schema": "logistics.native_edge.v1", "phase": "commit", "physics_tick": tick,
               "physics_tick_end": tick + 1, "post": {**state, "time": (tick + 1) / 1000}}


def test_compact_journal_expands_same_native_edges_and_reduces_bytes(tmp_path):
    baseline, compact = tmp_path / "baseline.jsonl", tmp_path / "compact.jsonl"
    with NativeEdgeJournal(baseline, durable_interval_s=1.) as first, NativeEdgeJournal(
            compact, codec="compact_delta_v1", durable_interval_s=1.) as second:
        for row in records(140):
            first(row)
            second.consume_readonly(row)
    old, new = read_committed_prefix(baseline), read_committed_prefix(compact)
    assert old["committed"] == new["committed"]
    assert not new["uncertain_tail"]
    assert new["last_committed_physics_tick"] == 140
    assert compact.stat().st_size < baseline.stat().st_size / 4
    new["committed"][0]["begin"]["pre"]["static"]["0"][0] = 10
    assert new["committed"][1]["begin"]["pre"]["static"]["0"][0] == 0.


def test_generic_journal_snapshots_mutable_caller(tmp_path):
    path = tmp_path / "compact.jsonl"
    with NativeEdgeJournal(path, codec="compact_delta_v1") as journal:
        for row in records(3):
            journal(row)
            if "pre" in row:
                row["pre"]["static"]["0"][0] = 10
    assert len(read_committed_prefix(path)["committed"]) == 3


def test_compact_durability_does_not_promote_visible_or_partial_tail(tmp_path):
    path = tmp_path / "compact.jsonl"
    journal = NativeEdgeJournal(path, codec="compact_delta_v1", durable_interval_s=100., clock=lambda: 0.)
    for row in records(1):
        journal(row)
    assert not read_committed_prefix(path)["committed"]
    journal.sync()
    assert len(read_committed_prefix(path)["committed"]) == 1
    journal(list(records(2))[3])
    journal.close()
    prefix = read_committed_prefix(path)
    assert prefix["uncertain_tail"]


def test_compact_tampered_base_rejected_even_without_watermark(tmp_path):
    path = tmp_path / "compact.jsonl"
    with NativeEdgeJournal(path, codec="compact_delta_v1", fsync=False) as journal:
        for row in records(2):
            journal(row)
    rows = [json.loads(raw) for raw in path.read_text().splitlines()]
    rows[3]["base"] = 99
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(ValueError, match="base"):
        read_committed_prefix(path)
