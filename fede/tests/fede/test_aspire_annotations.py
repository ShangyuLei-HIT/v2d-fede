"""Synthetic annotation evidence; physical categories have separate raw roots."""
from __future__ import annotations

import hashlib
import json

import pytest

from fede.aspire_annotations import annotate_aspire_attempt, write_aspire_annotation


def fixture(tmp_path, *, success=True):
    stream = tmp_path / "native_stream"
    stream.mkdir()
    samples = [{"sample_id": f"s{i}", "env_tick": i, "native_predicates": {
        "arm0_grasp_any": bool(success and i == 3), "arm1_grasp_handle": bool(success and i == 4),
        "native_success": bool(success and i == 4)}} for i in range(5)]
    tools = ["close_gripper_arm0", "open_gripper_arm0", "close_gripper_arm0", "move_to_joints_arm0"]
    actions, events = [], []
    for index, tool in enumerate(tools):
        actions.append({"start_env_tick": index, "end_env_tick": index + 1,
            "pre_sample_id": f"s{index}", "post_sample_id": f"s{index + 1}",
            "program_span": {"call_index": index, "tool": tool}})
        events.extend([{"kind": "tool_start", "call_index": index, "tool": tool, "start_env_tick": index},
            {"kind": "tool_end", "call_index": index, "tool": tool, "start_env_tick": index,
             "end_env_tick": index + 1, "ok": True}])
    for name, values in (("actions", actions), ("samples", samples), ("events", events)):
        (stream / (name + ".jsonl")).write_text(''.join(json.dumps(v) + '\n' for v in values))
    def sha(p):
        return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {"schema": "fede.aspire.native_stream.v1", "native_action_count": 4, "sample_count": 5,
        "execution_valid": True, "physics_valid": True, "terminated": True, "truncated": False,
        "termination_reason": "program_completed", "files": {p.name: sha(p) for p in stream.iterdir()}}
    (stream / "stream_manifest.json").write_text(json.dumps(manifest))
    result = {"native_success": success, "execution_complete": True, "physical_episode_id": "one-root",
        "execution_role": "challenge_collection", "native_stream": {
            "manifest_ref": "native_stream/stream_manifest.json", "manifest_sha256": sha(stream / "stream_manifest.json")}}
    (tmp_path / "result.json").write_text(json.dumps(result))
    return stream


@pytest.mark.parametrize("success,outcome", [(True, "episode_recovery_success"), (False, "correction_still_fail")])
def test_retry_category_uses_failed_native_grasp_and_same_root_retry_not_fault_mode(tmp_path, success, outcome):
    fixture(tmp_path, success=success)
    annotation = annotate_aspire_attempt(tmp_path)
    assert annotation['outcome'] == outcome and annotation['recovery_count'] == 1
    assert len(annotation['segments']) == 4
    assert [segment['start_tick'] for segment in annotation['segments']] == list(range(4))
    assert annotation['recovery_events'][0]['failure_evidence']['value'] is False
    assert annotation['recovery_events'][0]['retry_grasp_observed'] is success
    assert annotation['recovery_events'][0]['physical_episode_id'] == 'one-root'
    path = write_aspire_annotation(annotation, tmp_path / 'annotations')
    assert path == write_aspire_annotation(annotation, tmp_path / 'annotations')
    modified = {**annotation, 'outcome': 'invented_success'}
    with pytest.raises(ValueError, match='hash'):
        write_aspire_annotation(modified, tmp_path / 'annotations')


def test_source_corruption_does_not_produce_new_evidence_labels(tmp_path):
    stream = fixture(tmp_path)
    (stream / 'actions.jsonl').write_text('{}\n')
    with pytest.raises(ValueError, match='source hash'):
        annotate_aspire_attempt(tmp_path)
