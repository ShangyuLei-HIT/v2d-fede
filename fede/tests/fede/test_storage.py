from __future__ import annotations

import os
import shutil

import pytest

from fede.execution import NativeExecutor
from fede.storage import unique_file_bytes


def executor(root, quota_bytes):
    return NativeExecutor({"storage": {"disk_quota_gb": quota_bytes / (1024 ** 3),
                                      "min_free_bytes": 0}}, output=root)


def test_cas_hardlinks_count_once_but_independent_copy_counts(tmp_path):
    attempt = tmp_path / "attempt"
    cas = tmp_path / "cas"
    attempt.mkdir()
    cas.mkdir()
    stream = attempt / "stream.npz"
    stream.write_bytes(b"x" * 80)
    os.link(stream, cas / "sha256-blob")
    os.link(stream, tmp_path / "finalized-stream.npz")
    current = executor(tmp_path, 100)
    current.check_storage()
    assert current._recorded_bytes == unique_file_bytes(tmp_path) == 80
    shutil.copyfile(stream, tmp_path / "independent-copy.npz")
    with pytest.raises(RuntimeError, match="disk quota exhausted"):
        current.check_storage()
    assert current._recorded_bytes == 160


def test_media_written_after_attempt_counts_at_next_admission(tmp_path):
    stream = tmp_path / "stream.npz"
    stream.write_bytes(b"x" * 40)
    current = executor(tmp_path, 100)
    current.check_storage()
    assert current._recorded_bytes == 40
    media = tmp_path / "quality_media"
    media.mkdir()
    (media / "episode.h5").write_bytes(b"h" * 70)
    with pytest.raises(RuntimeError, match="disk quota exhausted"):
        current.check_storage()
    assert current._recorded_bytes == 110
    assert stream.read_bytes() == b"x" * 40
    assert (media / "episode.h5").read_bytes() == b"h" * 70


def test_resume_uses_existing_unique_bytes_and_subsequent_file_growth(tmp_path):
    data = tmp_path / "existing.npz"
    data.write_bytes(b"x" * 80)
    os.link(data, tmp_path / "cas-link")
    first = executor(tmp_path, 100)
    first.check_storage()
    resumed = executor(tmp_path, 100)
    resumed.check_storage()
    assert resumed._recorded_bytes == first._recorded_bytes == 80
    with data.open("ab") as handle:
        handle.write(b"x" * 20)
    with pytest.raises(RuntimeError, match="disk quota exhausted"):
        resumed.check_storage()
    assert resumed._recorded_bytes == 100


def test_missing_root_and_external_symlinks_do_not_invent_stored_bytes(tmp_path):
    root = tmp_path / "campaign"
    assert unique_file_bytes(root) == 0
    root.mkdir()
    outside = tmp_path / "unrelated.bin"
    outside.write_bytes(b"x" * 100)
    (root / "external-file").symlink_to(outside)
    (root / "cycle").symlink_to(root, target_is_directory=True)
    (root / "dangling").symlink_to(tmp_path / "missing")
    (root / "own.bin").write_bytes(b"x" * 7)
    assert unique_file_bytes(root) == 7
