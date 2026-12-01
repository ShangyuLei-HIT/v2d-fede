"""Live observer copies must preserve native values and remain unqualified."""
import copy
import json

import pytest

from fede.eal.tote_live_evidence import NativeLiveEvidence


def sample(attempt="source", epoch=0):
    return {"attempt_id": attempt, "branch_epoch": epoch, "sample_id": attempt + "_s0",
        "world_fact": {"position": [1., 2., 3.], "held_by": ["right"]},
        "robot_observable": {"joint_positions": [.1, .2]}}


def test_live_copies_are_visible_before_close_and_do_not_mutate_inputs(tmp_path):
    row = sample()
    context = {"stage_sha256": "a" * 64}
    expected = copy.deepcopy((row, context))
    sink = NativeLiveEvidence(tmp_path / "live", context=context)
    sink.observe(row)
    path = sink.output / "source/epoch_0000/observations.jsonl"
    assert json.loads(path.read_text()) == row
    index = json.loads((sink.output / "index.json").read_text())
    assert index["state"] == "live_unsealed"
    assert index["policy_feedback"] is False
    assert index["extra_physics_ticks"] == 0
    assert index["counts_are_final"] is False
    assert (row, context) == expected
    sink.close()
    index = json.loads((sink.output / "index.json").read_text())
    assert index["state"] == "closed_unsealed"
    assert index["counts_are_final"] is True
    assert index["sealed_eal_qualified"] is False


def test_duplicate_identity_cannot_hide_changed_native_state(tmp_path):
    sink = NativeLiveEvidence(tmp_path / "live", context={})
    row = sample()
    sink.observe(row)
    sink.observe(copy.deepcopy(row))
    changed = copy.deepcopy(row)
    changed["world_fact"]["held_by"] = []
    with pytest.raises(ValueError, match="identity changed"):
        sink.observe(changed)
    sink.close()
    path = sink.output / "source/epoch_0000/observations.jsonl"
    assert len(path.read_text().splitlines()) == 1
    assert json.loads(path.read_text())["world_fact"]["held_by"] == ["right"]


def test_source_replay_and_branches_keep_separate_ordered_action_streams(tmp_path):
    sink = NativeLiveEvidence(tmp_path / "live", context={})
    for attempt, epoch in (("source", 0), ("source_replay", 0), ("source", 1)):
        sink.observe(sample(attempt, epoch))
        for index in range(2):
            sink.action({"attempt_id": attempt, "branch_epoch": epoch,
                "action_index": index, "applied": {"hold_ticks": 6}})
    with pytest.raises(ValueError, match="original sequence"):
        sink.action({"attempt_id": "source", "branch_epoch": 0, "action_index": 1})
    sink.close()
    index = json.loads((sink.output / "index.json").read_text())
    assert len(index["streams"]) == 3
    assert all(row["observations"] == 1 and row["actions"] == 2 for row in index["streams"])


@pytest.mark.parametrize("attempt,epoch", [("../outside", 0), ("..", 0), ("source", True), ("source", -1)])
def test_unsafe_stream_keys_are_rejected(tmp_path, attempt, epoch):
    sink = NativeLiveEvidence(tmp_path / "live", context={})
    with pytest.raises(ValueError):
        sink.observe(sample(attempt, epoch))
    sink.close()
    assert not (tmp_path / "outside").exists()


def test_existing_outputs_and_closed_writers_are_not_reused(tmp_path):
    sink = NativeLiveEvidence(tmp_path / "live", context={})
    sink.close()
    with pytest.raises(FileExistsError):
        NativeLiveEvidence(tmp_path / "live", context={})
    with pytest.raises(RuntimeError, match="already closed"):
        sink.observe(sample())
