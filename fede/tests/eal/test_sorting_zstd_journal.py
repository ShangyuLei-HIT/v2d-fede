"""Native journal equivalence and crash boundaries, with no simulation claims."""
import json
import pytest
from logistics_benchmark.runtime.backends.native_edges import NativeEdgeJournal, read_committed_prefix, ZSTD_MAGIC
from test_native_journal_durability import edge


def test_same_native_edges_and_durable_watermark_in_compressed_stream(tmp_path):
    paths = [tmp_path / name for name in ("plain", "zstd")]
    for path, codec in zip(paths, ("jsonl", "zstd_rows_v1")):
        with NativeEdgeJournal(path, codec=codec, durable_interval_s=100, clock=lambda: 0.) as writer:
            for tick in range(3):
                for row in edge(tick): writer(row)
            assert not read_committed_prefix(path)["committed"]
            writer.sync()
            assert read_committed_prefix(path)["last_committed_physics_tick"] == 3
    a, b = [read_committed_prefix(path) for path in paths]
    assert a["committed"] == b["committed"] and b["uncertain_tail"] == []
    assert b["durability"]["codec"] == "zstd_rows_v1"
    from fede.eal.native_edge_progress import progress
    live = progress(paths[1]); sealed = progress(paths[1], verify=True)
    assert live["observed_ticks"] == sealed["observed_ticks"] == 3
    assert not live["durability_verified"] and sealed["durability_verified"]
    from fede.eal.scenes.native import last_native_prefix
    paths[1].rename(tmp_path / "native_edges.jsonl")
    paths[1].with_name(paths[1].name + ".durability.json").rename(tmp_path / "native_edges.jsonl.durability.json")
    assert last_native_prefix(tmp_path)["native_action_count"] == 3


@pytest.mark.parametrize("cut", [1, 5, 10])
def test_truncated_frame_is_never_promoted_to_commit(tmp_path, cut):
    path = tmp_path / "zstd"
    with NativeEdgeJournal(path, codec="zstd_rows_v1", fsync=False) as writer:
        for row in edge(0): writer(row)
    path.write_bytes(path.read_bytes()[:-cut])
    result = read_committed_prefix(path)
    assert not result["committed"] and result["uncertain_tail"]


def test_checksum_damage_and_bad_durable_offset_fail_closed(tmp_path):
    path = tmp_path / "zstd"
    with NativeEdgeJournal(path, codec="zstd_rows_v1", durable_interval_s=100) as writer:
        for row in edge(0): writer(row)
    marker = path.with_name(path.name + ".durability.json")
    data = json.loads(marker.read_text()); data["durable_offset"] -= 1
    marker.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="frame boundary"):
        read_committed_prefix(path)
    damaged = bytearray(path.read_bytes()); damaged[-1] ^= 1; path.write_bytes(damaged)
    with pytest.raises(ValueError, match="corrupt"):
        read_committed_prefix(path, durable_only=False)


def test_empty_compressed_stream_has_no_invented_tick(tmp_path):
    path = tmp_path / "empty"
    with NativeEdgeJournal(path, codec="zstd_rows_v1", durable_interval_s=100): pass
    assert path.read_bytes() == ZSTD_MAGIC
    result = read_committed_prefix(path)
    assert result["committed"] == [] and result["uncertain_tail"] == []
