"""Bounded-memory progress for compressed native journals, never task evidence."""
import hashlib
import json
from collections import deque
from pathlib import Path

MAGIC = b"LOGISTICS_NATIVE_ZSTD_ROWS_v1\n"
MAX_FRAME_BYTES = 256 * 1024 * 1024


def is_compressed(path):
    with Path(path).open("rb") as stream: return stream.read(len(MAGIC)) == MAGIC


def progress(path, *, verify=False):
    path = Path(path)
    size = path.stat().st_size
    marker = json.loads(path.with_name(path.name + ".durability.json").read_text())
    boundary = marker["durable_offset"]
    if (marker.get("codec") != "zstd_rows_v1" or marker.get("schema") != "logistics.native_edge.durability.v1"
            or type(boundary) is not int or not len(MAGIC) <= boundary <= size
            or type(marker.get("record_count")) is not int or marker["record_count"] < 0):
        raise ValueError("invalid compressed progress watermark")
    import zstandard
    def decode(frame):
        if not zstandard.get_frame_parameters(frame).has_checksum: raise ValueError("missing native checksum")
        return json.loads(zstandard.ZstdDecompressor().decompress(frame, allow_extra_data=False))
    first, last = {}, None
    with path.open("rb", buffering=64 * 1024) as stream:
        header = stream.read(len(MAGIC))
        if header != MAGIC: raise ValueError("native compressed journal header differs")
        digest, count, recent = hashlib.sha256(header), 0, deque(maxlen=4)
        while stream.tell() < boundary:
            raw_length = stream.read(8)
            if len(raw_length) != 8: raise ValueError("partial native frame length")
            length = int.from_bytes(raw_length, "little")
            if not 0 < length <= MAX_FRAME_BYTES or stream.tell() + length > boundary:
                raise ValueError("native durable boundary splits a frame")
            frame = stream.read(length)
            if len(frame) != length: raise ValueError("truncated native frame")
            if not count: first = decode(frame)
            if not verify: break  # Live monitoring reads one frame, not the growing journal.
            digest.update(raw_length); digest.update(frame); recent.append(frame); count += 1
        if verify:
            if digest.hexdigest() != marker["prefix_sha256"] or count != marker["record_count"]:
                raise ValueError("native compressed progress checksum/count mismatch")
            last = next((row for row in (decode(frame) for frame in reversed(recent)) if row.get("phase") == "commit"), None)
            if marker["last_committed_physics_tick"] != (last.get("physics_tick_end") if last else None):
                raise ValueError("native compressed progress tick mismatch")
    begin, end = first.get("physics_tick"), marker["last_committed_physics_tick"]
    if first and first.get("phase") != "begin": raise ValueError("native journal first phase is not begin")
    return {"observed_initial_tick": begin, "observed_last_tick": end,
        "observed_ticks": end - begin if type(begin) is int and type(end) is int else None,
        "raw_journal_bytes": size, "durable_journal_bytes": boundary, "unknown_tail_bytes": size - boundary,
        "durability_verified": verify, "trace_prefix_training_valid": False,
        "progress_source": "hash-verified compressed durable prefix" if verify else "unverified writer watermark; monitoring only"}
