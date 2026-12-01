"""Byte identity and seal safety for post-execution bulk persistence."""
import io
import json
import os

import numpy as np
import pytest
from PIL import Image

from fede.eal.recorder import BundleRecorder, ImmutableBundleError, RecorderError, read_finalized
from fede.eal.schema import SchemaError
from tools.run_tote_exchange_eal import write_native_media


def test_batched_jsonl_matches_single_rows_and_fsyncs_every_bounded_batch(tmp_path, monkeypatch):
    rows = [{"sample": i, "text": "快递\nparcel", "values": [i / 3, True, None]} for i in range(513)]
    single = BundleRecorder(tmp_path, "single")
    for row in rows:
        single.append_jsonl("data.jsonl", row)
    batch = BundleRecorder(tmp_path, "batch")
    calls, fsync = [], os.fsync

    def sync(fd):
        calls.append(fd)
        return fsync(fd)

    monkeypatch.setattr(os, "fsync", sync)
    batch.append_jsonl_batch("data.jsonl", iter(rows))
    assert len(calls) == 3
    assert (batch.path / "data.jsonl").read_bytes() == (single.path / "data.jsonl").read_bytes()
    assert [json.loads(s) for s in (batch.path / "data.jsonl").read_text().splitlines()] == rows
    batch.seal()
    read_finalized(batch.final_path)
    with pytest.raises(ImmutableBundleError):
        batch.append_jsonl_batch("data.jsonl", rows[:1])


def test_batch_checks_schema_and_paths_before_persisting_a_partial_batch(tmp_path):
    recorder = BundleRecorder(tmp_path, "invalid")
    with pytest.raises(SchemaError):
        recorder.append_jsonl_batch("data.jsonl", [{"ok": 1}, {"schema": "fede.eal.observation.v1"}])
    assert not (recorder.path / "data.jsonl").exists()
    with pytest.raises(RecorderError):
        recorder.append_jsonl_batch("../escape.jsonl", [])
    assert recorder.append_jsonl_batch("empty.jsonl", []) is None
    assert not (recorder.path / "empty.jsonl").exists()


@pytest.mark.parametrize("size", [0, -1, 1025, True, 1.5])
def test_batch_size_is_bounded_before_writing(tmp_path, size):
    recorder = BundleRecorder(tmp_path, "size")
    with pytest.raises(ValueError):
        recorder.append_jsonl_batch("data.jsonl", [{"sample": 1}], batch_size=size)
    assert not (recorder.path / "data.jsonl").exists()


def test_parallel_native_media_matches_original_png_and_numpy_bytes(tmp_path):
    recorder = BundleRecorder(tmp_path, "media")
    rng = np.random.default_rng(18)
    rgb = [(f"media/rgb/{i}.png", rng.integers(0, 256, (17, 23, 3), dtype=np.uint8)) for i in range(40)]
    depth = [(f"media/depth/{i}.npy", rng.random((17, 23)).astype(np.float32)) for i in range(40)]
    depth[0][1][0, :2] = [np.nan, np.inf]
    write_native_media(recorder, rgb, depth)
    for name, pixels in rgb:
        buffer = io.BytesIO()
        Image.fromarray(pixels).save(buffer, format="PNG")
        assert (recorder.path / name).read_bytes() == buffer.getvalue()
    for name, pixels in depth:
        buffer = io.BytesIO()
        np.save(buffer, pixels, allow_pickle=False)
        assert (recorder.path / name).read_bytes() == buffer.getvalue()
    recorder.seal()
    read_finalized(recorder.final_path)


def test_duplicate_media_refs_retain_sequential_immutable_conflict(tmp_path):
    recorder = BundleRecorder(tmp_path, "duplicates")
    a = np.zeros((3, 4, 3), dtype=np.uint8)
    with pytest.raises(ImmutableBundleError):
        write_native_media(recorder, [("media/a.png", a), ("media/./a.png", a + 1)], [])
    buffer = io.BytesIO()
    Image.fromarray(a).save(buffer, format="PNG")
    assert (recorder.path / "media/a.png").read_bytes() == buffer.getvalue()
    assert not recorder.final_path.exists()


def test_linked_media_rejects_same_size_different_bytes_and_preserves_existing(tmp_path):
    recorder = BundleRecorder(tmp_path, "linked")
    source = tmp_path / "source.png"
    source.write_bytes(b"original")
    target = recorder.link_bytes("media/frame.png", source)
    assert target.stat().st_ino == source.stat().st_ino
    assert recorder.link_bytes("media/frame.png", source) == target
    duplicate = tmp_path / "same.png"
    duplicate.write_bytes(b"original")
    assert recorder.link_bytes("media/frame.png", duplicate) == target
    conflicting = tmp_path / "conflict.png"
    conflicting.write_bytes(b"conflict")
    with pytest.raises(ImmutableBundleError):
        recorder.link_bytes("media/frame.png", conflicting)
    assert target.read_bytes() == b"original"


def test_linked_media_never_replaces_dangling_symlink(tmp_path):
    recorder = BundleRecorder(tmp_path, "symlink")
    source = tmp_path / "source.png"
    source.write_bytes(b"image")
    target = recorder.path / "frame.png"
    target.symlink_to(recorder.path / "missing.png")
    with pytest.raises(ImmutableBundleError):
        recorder.link_bytes("frame.png", source)
    assert target.is_symlink()


def test_linked_media_rejects_symlink_source(tmp_path):
    recorder = BundleRecorder(tmp_path, "source_symlink")
    origin = tmp_path / "origin.png"
    origin.write_bytes(b"image")
    alias = tmp_path / "alias.png"
    alias.symlink_to(origin)
    with pytest.raises(RecorderError, match="regular file"):
        recorder.link_bytes("frame.png", alias)
    assert not (recorder.path / "frame.png").exists()
