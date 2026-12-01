"""Typed/log child-quota simulations; no platform quota is actually exhausted."""
from __future__ import annotations

import errno
import json

import pytest

from fede.storage_quota import native_quota_evidence, raise_if_native_quota


def test_reads_typed_child_edquot_without_writing_any_fallback(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"error": {"type": "OSError", "errno": 122}}))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    evidence = native_quota_evidence(tmp_path)
    assert evidence["errno"] == errno.EDQUOT and evidence["path"].endswith("result.json")
    with pytest.raises(OSError) as raised:
        raise_if_native_quota(tmp_path)
    assert raised.value.errno == errno.EDQUOT
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_reads_os_error_from_worker_log_when_final_json_is_torn(tmp_path):
    (tmp_path / "result.json").write_text('{"error":')
    (tmp_path / "worker.log").write_text("Traceback (most recent call last):\nOSError: [Errno 122] Disk quota exceeded\n")
    assert native_quota_evidence(tmp_path)["kind"] == "native_log_explicit_edquot"
    assert native_quota_evidence(tmp_path)["line"] == 2


def test_other_io_errors_and_budget_exhaustion_are_not_edquot(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps({"error": {"errno": 28}, "failure_class": "budget_exhausted"}))
    (tmp_path / "worker.log").write_text("OSError: [Errno 1220] unrelated; no success; wall budget exhausted\n")
    assert native_quota_evidence(tmp_path) is None
