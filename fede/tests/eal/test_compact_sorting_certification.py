"""Compact archive integration fixtures; these never certify native physics."""
from copy import deepcopy
import json

import pytest

from fede.eal.native_certification import _sorting_result
from fede.eal.native_history_stream import (
    STREAMS, append_auxiliary_rows, encode_auxiliary_streams, history_hash,
    history_schema, history_stream_paths, is_disk_sequence,
)
from fede.eal.recorder import BundleRecorder, RecorderError
from fede.eal.sorting_replay import compare_sorting_execution, controller_reconstruction_plan


PROFILE = "compact_native_v4"


def _fixture(robot):
    if robot == "tiago":
        from test_sorting_implicit_drives import fixture
        return fixture()
    from test_sorting_controller_reconstruction import source_and_backend
    source, backend, _ = source_and_backend()
    backend._validator_cold_start = lambda actual, state: {
        "status": "passed", "scope": "actual_reconstructed_native_world"}
    return backend.replay({"source": source, "attempt_id": "fixture_replayed"})


def _seal(result, root):
    recorder = BundleRecorder(root, "fixture")
    descriptors = {}
    for name, filename in history_stream_paths(PROFILE).items():
        descriptors[name] = append_auxiliary_rows(
            recorder, filename, result.get(name, []), profile=PROFILE)
    metadata = {key: value for key, value in result.items() if key not in STREAMS}
    metadata["sorting_history"] = {
        "schema": history_schema(PROFILE), "profile": PROFILE, "streams": descriptors}
    recorder.write_json("execution_result.json",
        encode_auxiliary_streams(recorder, metadata, profile=PROFILE), validate=False)
    recorder.seal()
    return recorder.final_path


@pytest.mark.parametrize("robot", ["g1", "tiago"])
def test_compact_archive_preserves_existing_controller_and_certification_inputs(tmp_path, robot):
    source = _fixture(robot)
    loaded = _sorting_result(_seal(source, tmp_path / "archive"))
    for name in STREAMS:
        assert is_disk_sequence(loaded[name])
        assert list(loaded[name]) == list(source.get(name, []))
        assert history_hash(loaded[name], normalise=False) == history_hash(
            source.get(name, []), normalise=False)
    assert list(controller_reconstruction_plan(loaded["native_edges"])) == list(
        controller_reconstruction_plan(source["native_edges"]))
    comparison = compare_sorting_execution(source, loaded, audit_directory=tmp_path / "audit")
    assert comparison["status"] == "pass"
    assert comparison["native_t1_certified"] is False
    assert comparison["scope"] == "full_native_stream_events_grader; independent_process_gate_pending"
    # Reading a row must not expose the retained state for subsequent mutation.
    detached = loaded["native_edges"][0]
    detached["begin"]["pre"]["physics"]["qpos"][0] = 123456.
    assert loaded["native_edges"][0] == source["native_edges"][0]


@pytest.mark.parametrize("robot", ["g1", "tiago"])
@pytest.mark.parametrize("damage", ["substep", "clock", "grader", "missing_state"])
def test_compact_storage_does_not_weaken_existing_semantic_rejections(tmp_path, robot, damage):
    source = _fixture(robot)
    changed = deepcopy(source)
    if damage == "substep":
        changed["native_edges"][1]["begin"]["reconstruction"]["substep_index"] = 999
    elif damage == "clock":
        changed["native_edges"][0]["commit"]["post"]["physics"]["time"] += .01
    elif damage == "grader":
        changed["task_verdict"]["success"] = not bool(changed["task_verdict"].get("success"))
    else:
        changed["native_edges"][0]["begin"]["pre"]["physics"].pop("objects")
    loaded = _sorting_result(_seal(changed, tmp_path / "archive"))
    result = compare_sorting_execution(source, loaded, audit_directory=tmp_path / "audit")
    assert result["status"] == "fail"
    assert result["native_t1_certified"] is False


def test_compact_attempt_tampering_fails_before_native_certification(tmp_path):
    root = _seal(_fixture("tiago"), tmp_path)
    metadata = json.loads((root / "execution_result.json").read_text())
    stream = root / metadata["sorting_history"]["streams"]["native_edges"]["path"]
    with stream.open("ab") as target:
        target.write(b"altered_after_seal")
    with pytest.raises((ValueError, OSError, RecorderError)):
        _sorting_result(root)
