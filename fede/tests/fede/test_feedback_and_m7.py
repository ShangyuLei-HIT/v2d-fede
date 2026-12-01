from __future__ import annotations

import json

import numpy as np
import pytest

from fede.augmentation import augment_frame, augment_observations
from fede.generation.feedback import build_recovery_feedback
from fede.mining.candidates import extract_skill_candidates
from fede.posthoc import build_sidecar, validate_sidecar, write_sidecar


def test_feedback_native_artifacts_and_privacy(tmp_path):
    source = ("PROGRAM = {'intent': 'move'}\n"
              "def block_01_grasp(self):\n    self.close_gripper('left')\n"
              "def block_02_lift(self):\n    self.delay(1)\n"
              "def block_03_place(self):\n    self.delay(1)\n")
    (tmp_path / "program.py").write_text(source)
    (tmp_path / "stdout.txt").write_text("x" * 5000 + "\ncheck_success threshold .99\napi_key=hidden-secret")
    (tmp_path / "api_calls.jsonl").write_text(json.dumps({
        "api": "move_to_pose", "tick": 12, "kwargs": {"arm_tag": "left", "target_pose": [.11, .22, .33]}}) + "\n")
    parent = {"attempt_dir": str(tmp_path), "verdict": {"hb_strict": "fail", "threshold": .99},
              "blocks": [{"block_id": "block_01_grasp", "error": None},
                         {"block_id": "block_02_lift", "error": "PlanningError"}],
              "robot_summary": {"left": {"ee_pose": [0, 0, 0, 1, 0, 0, 0], "gripper": .1,
                                            "held_actor": "private_hidden"}},
              "checkpoint": {"frames": {"head": "frame:recorded"}},
              "events": [{"type": "grasp_slip", "tick": 12, "observability": "observable_equivalent",
                          "payload": {"actor": "cup", "arm": "left", "impulse": 987.654}},
                         {"type": "object_drop", "tick": 13, "observability": "privileged"},
                         {"type": "unreviewed_event", "observability": "observable", "payload": {"threshold": .99}}]}
    result = build_recovery_feedback(parent, remaining_budget={"tokens": 500, "threshold": .99})
    assert [b["marker"] for b in result["tiers"]["F0"]["blocks"]] == ["✔", "✘", "·"]
    assert result["tiers"]["F0"]["source"] == source.rstrip("\n")
    assert len(result["tiers"]["F0"]["stdout"].encode()) <= 4096
    assert result["tiers"]["F0"]["api_summary"] == [{"api": "move_to_pose", "tick": 12, "arm": "left"}]
    assert result["frame_refs"] == ["frame:recorded"]
    assert result["tiers"]["F1"]["image_content_included"] is False
    assert len(result["tiers"]["F2"]["events"]) == 1
    assert "slipped" in result["tiers"]["F2"]["text"]
    serialized = json.dumps(result)
    for forbidden in ("987.654", "target_pose", "hidden-secret", "check_success", "private_hidden", "threshold", "unreviewed_event"):
        assert forbidden not in serialized
    assert result["remaining_budget"] == {"tokens": 500}


def test_feedback_ablation_and_missing_observations_are_explicit():
    result = build_recovery_feedback({"events": [{"type": "grasp_miss", "observability": "observable"}]}, tiers=("F0", "F1"))
    assert "F2" not in result["tiers"]
    assert result["tiers"]["F1"]["images_available"] is False
    assert result["frame_refs"] == []
    with pytest.raises(ValueError, match="unknown feedback"):
        build_recovery_feedback({}, tiers=("oracle",))


def _attempt(identifier, **extra):
    return {"attempt_id": identifier, "status": "valid", "embodiment": "aloha",
            "verdict": {"hb_strict": "success"},
            "replay": {"digest_match": True, "verdict_match": True}, **extra}


def test_mining_native_api_block_ids_and_file_backed_ticks(tmp_path):
    blocks = [{"block_id": "block_01", "start_tick": 0, "end_tick": 10},
              {"block_id": "block_02", "start_tick": 10, "end_tick": 20}]
    calls = [{"api": "grasp_actor", "block_idx": 0, "tick": 0, "args": [{"actor": "cup"}]},
             {"api": "move", "block_id": "block_01", "tick": 1},
             {"api": "open_gripper", "block_id": "block_02", "tick": 10}]
    (tmp_path / "api_calls.jsonl").write_text("".join(json.dumps(row) + "\n" for row in calls))
    rows = [_attempt("a", blocks=blocks, api_calls=calls),
            _attempt("b", blocks=blocks, stream_ref=str(tmp_path / "stream.npz"))]
    candidates = extract_skill_candidates(rows)
    assert len(candidates) == 2
    grasp = next(c for c in candidates if "grasp_actor" in c["api_sequence"])
    assert grasp["api_sequence"] == ["grasp_actor", "move"]
    assert grasp["objects"] == ["cup"]
    assert grasp["source_attempt_ids"] == ["a", "b"]
    assert grasp["embodiments"] == ["aloha"]
    assert grasp["deployment_ready"] is False and not grasp["postcondition_verified"]
    interior_calls = [{"api": "move", "tick": 3}]
    assert extract_skill_candidates([_attempt(x, blocks=blocks[:1], api_calls=interior_calls) for x in ("a", "b")])


def test_mining_does_not_claim_ambiguous_unverified_or_failed_blocks():
    blocks = [{"block_id": "block_01", "start_tick": 0, "end_tick": 10},
              {"block_id": "block_02", "start_tick": 10, "end_tick": 20}]
    assert not extract_skill_candidates([_attempt(x, blocks=blocks, api_calls=[{"api": "move", "tick": 10}]) for x in ("a", "b")])
    rows = [_attempt("a", api_sequence=["move"]),
            _attempt("b", api_sequence=["move"], replay={"digest_match": False, "verdict_match": True})]
    assert not extract_skill_candidates(rows)
    assert not extract_skill_candidates([_attempt(x, blocks=[{"api_sequence": ["move"], "error": "slip"}]) for x in ("a", "b")])


def test_sidecar_validates_native_segments_without_claiming_labels(tmp_path):
    value = build_sidecar("attempt", [{"block_id": "block_01", "start_tick": 0, "end_tick": 10}])
    assert value["segments"][0]["label"] == "unknown"
    assert value["vlm_called"] is False and not validate_sidecar(value)
    path = write_sidecar(value, tmp_path / "semantic.json")
    assert write_sidecar(value, path) == path
    assert validate_sidecar({**value, "vlm_called": True})
    with pytest.raises(ValueError, match="tick_range"):
        build_sidecar("attempt", [{"start_tick": 2, "end_tick": 1}])
    with pytest.raises(FileExistsError):
        write_sidecar({**value, "source": "changed"}, path)


def test_pass_b_augmentation_preserves_rng_physics_and_alignment(tmp_path):
    frame = np.full((20, 20, 4), 128, dtype=np.uint8)
    np.random.seed(1234)
    state = np.random.get_state()
    augmented, receipt = augment_frame(frame, seed=3, episode_id="e", camera="head")
    after = np.random.get_state()
    assert state[0] == after[0] and np.array_equal(state[1], after[1]) and state[2:] == after[2:]
    assert np.array_equal(augmented[:, :, 3], frame[:, :, 3])
    assert np.array_equal(augmented, augment_frame(frame, seed=3, episode_id="e", camera="head")[0])
    assert not np.array_equal(augmented, augment_frame(frame, seed=3, episode_id="e", camera="wrist")[0])
    assert receipt["schema"] == "fede.pass_b_augmentation.v1"
    arrays = {"frame_tick": np.array([1, 15]), "head__rgb": np.stack([frame, frame]),
              "head__depth": np.ones((2, 20, 20), dtype=np.float32),
              "head__segmentation": np.ones((2, 20, 20), dtype=np.int32),
              "qpos": np.array([[1., 2.], [3., 4.]])}
    source, target = tmp_path / "obs.npz", tmp_path / "obs_aug.npz"
    np.savez(source, **arrays)
    bundle = augment_observations(source, target, seed=3, episode_id="e")
    assert bundle["frame_count"] == 2 and not bundle["physics_changed"]
    with np.load(target, allow_pickle=False) as result:
        for key, value in arrays.items():
            if key != "head__rgb":
                assert np.array_equal(result[key], value)
        assert not np.array_equal(result["head__rgb"][0], result["head__rgb"][1])
    with pytest.raises(FileExistsError):
        augment_observations(source, source, seed=3, episode_id="e")


def test_pass_b_augmentation_rejects_misaligned_frames(tmp_path):
    source = tmp_path / "bad.npz"
    np.savez(source, frame_tick=np.array([1, 2]), head__rgb=np.zeros((1, 2, 2, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="align"):
        augment_observations(source, tmp_path / "out.npz", seed=0, episode_id="e")
