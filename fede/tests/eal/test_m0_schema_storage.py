"""Pure-Python M0 gate for canonical EaL contracts and storage."""

from __future__ import annotations

import pytest

from fede.eal.recorder import ImmutableBundleError, RunRecorder, read_finalized
from fede.eal.schema import (
    ActionRecord,
    RunManifest,
    SchemaError,
    validate_document,
)
from fede.eal.storage import EALStore


def test_contract_roundtrip_and_closed_unknown_fields():
    contract = RunManifest(run_id="r0", engine={"name": "fake"})
    payload = contract.to_dict()
    assert RunManifest.from_dict(payload).to_dict() == payload
    assert validate_document(payload)["schema"] == "fede.eal.run.v1"
    with pytest.raises(SchemaError):
        RunManifest.from_dict({**payload, "unexpected": 1})
    with pytest.raises(SchemaError):
        RunManifest.from_dict({**payload, "status": "not-a-status"})


def test_action_jsonl_has_real_lf_and_atomic_immutable_seal(tmp_path):
    recorder = RunRecorder(tmp_path, "run0", manifest=RunManifest(run_id="run0"))
    recorder.append_jsonl("steps.jsonl", ActionRecord(native_action_index=0))
    raw = (recorder.path / "steps.jsonl").read_bytes()
    assert raw.endswith(b"\n") and b"\\n" not in raw
    marker = recorder.seal()
    assert marker["manifest_sha256"] == read_finalized(tmp_path / "run0")["manifest_sha256"]
    with pytest.raises(ImmutableBundleError):
        RunRecorder(tmp_path, "run0")


def test_eal_store_index_visible_before_and_after_restart(tmp_path):
    store = EALStore(tmp_path)
    recorder = store.begin_run(RunManifest(run_id="run1", engine={"name": "fake"}))
    assert store.get_run("run1")["finalized"] == 0
    store.finalize_run(recorder)
    store.close()

    restarted = EALStore(tmp_path)
    row = restarted.get_run("run1")
    assert row and row["finalized"] == 1
    with pytest.raises(ImmutableBundleError):
        restarted.begin_run(RunManifest(run_id="run1", engine={"name": "different"}))
    restarted.close()

