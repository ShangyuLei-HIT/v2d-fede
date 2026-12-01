"""Synthetic public-evidence fixtures; never execute or score robot policies."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.fede.aspire_debug_evidence import build_debug_evidence, compact_history


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def episode(root, revision, seed=101, *, success=False, error=None, calls=None, feedback=None):
    directory = root / "revisions" / revision / "train" / f"seed_{seed:03d}"
    payload = {"stdout": "", "stderr": "", "error": error, "calls": calls or [],
               "images": {}, "observations": {}, "observation_steps": {}}
    payload.update(feedback or {})
    write(directory / "public_feedback.json", payload)
    write(directory / "result.json", {"native_success": success, "execution_complete": True,
                                      "error": error, "host_secret_not_public": "DO_NOT_INCLUDE"})
    return directory


def motion(index=0, tool="move_to_joints_arm0"):
    return {"index": index, "tool": tool, "ok": True,
            "inputs": {"args": [[0.1] * 7]}, "outputs": None}


def test_keeps_physical_failure_when_recent_static_failures_accumulate(tmp_path):
    episode(tmp_path, "r001", calls=[motion()])
    for seed in (101, 102, 103):
        episode(tmp_path, "r002", seed, error={"type": "AttributeError", "message": "percentile forbidden"})
        episode(tmp_path, "r003", seed, error={"type": "ValueError", "message": "name '_' forbidden"})
    episode(tmp_path, "r004", success=True, calls=[motion()])
    episode(tmp_path, "r005", calls=[motion(tool="move_to_joints_arm1")])
    pack = build_debug_evidence([tmp_path])
    revisions = {row["revision_id"] for row in pack["evidence"]}
    assert revisions == {"r001", "r002", "r003", "r004", "r005"}
    assert pack["coverage"]["episodes_seen"] == 9
    assert next(row for row in pack["evidence"] if row["revision_id"] == "r002")["matching_signature_episodes"] == 3
    assert "first_complete_physical_failure" in pack["evidence"][0]["selection_reasons"]
    assert all(row["signature_is_causal_diagnosis"] is False for row in pack["evidence"])


def test_only_explicit_public_training_files_and_safe_media_are_read(tmp_path, monkeypatch):
    directory = episode(tmp_path, "r001", calls=[motion()])
    forbidden = [directory / "host/trajectory.jsonl",
                 tmp_path / "revisions/r001/selection/seed_126/public_feedback.json",
                 tmp_path / "sealed_evaluation/seed_001/public_feedback.json"]
    for path in forbidden:
        write(path, {"private": "SECRET_NOT_ALLOWED"})
    media = directory / "media"
    media.mkdir()
    (media / "before.png").write_bytes(b"public fixture image")
    (media / "evil.png").symlink_to(forbidden[0])
    feedback = json.loads((directory / "public_feedback.json").read_text())
    feedback["images"] = {"before": "media/before.png", "evil": "media/evil.png",
                          "host": str(forbidden[0]), "selection": str(forbidden[1])}
    write(directory / "public_feedback.json", feedback)
    other = tmp_path / "revisions/r002/train/seed_101"
    other.mkdir(parents=True)
    (other / "public_feedback.json").symlink_to(forbidden[1])
    write(other / "result.json", {"native_success": True})
    actual_read = Path.read_bytes
    reads = []

    def guarded_read(path):
        assert path not in forbidden
        assert "host" not in path.parts and "selection" not in path.parts and "sealed_evaluation" not in path.parts
        reads.append(path)
        return actual_read(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    pack = build_debug_evidence([tmp_path])
    text = json.dumps(pack)
    assert pack["coverage"]["episodes_seen"] == 1
    assert pack["image_paths"] == [str(media / "before.png")]
    assert "SECRET_NOT_ALLOWED" not in text and "DO_NOT_INCLUDE" not in text
    assert {path.name for path in reads} == {"public_feedback.json", "result.json", "before.png"}


def test_segmentation_has_top_three_original_indices_and_no_raw_array_copy(tmp_path):
    candidates = [{"score": score / 200, "mask": [[True] * 64] * 64, "box": [1, 2, 3, 4]}
                  for score in range(200)]
    episode(tmp_path, "r001", calls=[{
        "index": 17, "tool": "segment_sam3_text_prompt", "ok": True,
        "inputs": {"kwargs": {"text_prompt": "fixture object"}}, "outputs": candidates}])
    pack = build_debug_evidence([tmp_path])
    call = pack["evidence"][0]["calls"]["key_calls"][0]
    assert call["index"] == 17 and call["source_pointer"] == "/calls/0"
    result = call["outputs"]
    assert result["candidate_count"] == 200
    assert result["score_range"] == [0.0, 0.995]
    assert [row["original_candidate_index"] for row in result["top3"]] == [199, 198, 197]
    assert result["omitted_candidates"] == 197
    assert result["top3"][0]["candidate"]["mask"]["omitted_sequence_length"] == 64
    assert len(json.dumps(pack)) < 10000


def test_stale_after_observation_cannot_be_presented_as_current_state(tmp_path):
    state = {"robot0_cartesian_pos": [0.1, 0.2, 0.3], "object_pose": "SECRET_NOT_ALLOWED",
             "agentview": {"intrinsics": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}}
    directory = episode(tmp_path, "r001", calls=[motion()], feedback={
        "observations": {"before": state, "after": state},
        "observation_steps": {"before": {"recorded_at_step": 0, "rgb_observed_step": 0,
                                          "depth_observed_step": 0, "robot_state_observed_step": 0},
                              "after": {"recorded_at_step": 800, "rgb_observed_step": 439,
                                        "depth_observed_step": 0, "robot_state_observed_step": 0}}})
    (directory / "media").mkdir()
    (directory / "media/after.png").write_bytes(b"fixture after image")
    feedback = json.loads((directory / "public_feedback.json").read_text())
    feedback["images"] = {"after": "media/after.png"}
    write(directory / "public_feedback.json", feedback)
    pack = build_debug_evidence([tmp_path])
    row = pack["evidence"][0]
    observation = row["observations"]
    assert len(observation["states"]) == 1
    after = next(s for s in observation["snapshots"] if s["label"] == "after")
    assert after["observation_time"]["freshness"] == "stale"
    assert after["observation_time"]["age_in_sim_steps"]["rgb_observed_step"] == 361
    assert after["observation_time"]["age_in_sim_steps"]["robot_state_observed_step"] == 800
    assert row["frames"][0]["observation_time"] == after["observation_time"]
    assert "SECRET_NOT_ALLOWED" not in json.dumps(pack)


def test_budget_truncation_is_explicit_reproducible_and_sources_are_hashed(tmp_path):
    for revision in range(12):
        episode(tmp_path, f"r{revision:03d}", calls=[motion(i) for i in range(200)],
                error={"type": "ValueError", "message": "different " + chr(65 + revision)},
                feedback={"stdout": "BEGIN " + "x" * 100000 + " END", "stderr": "y" * 10000})
    before = {p: p.read_bytes() for p in tmp_path.glob("revisions/*/train/seed_*/*.json")}
    pack = build_debug_evidence([tmp_path], max_chars=10000)
    assert pack == build_debug_evidence([tmp_path], max_chars=10000)
    assert len(json.dumps(pack, ensure_ascii=False, sort_keys=True)) <= 10000
    assert pack["budget"]["serialized_chars"] == len(json.dumps(pack, ensure_ascii=False, sort_keys=True))
    assert pack["budget"]["truncated"] is True
    assert pack["coverage"]["omitted_episode_details"] > 0
    assert pack["coverage"]["source_file_count"] == 24
    assert pack["source_hashes"]
    assert all(value.startswith("sha256:") for value in pack["source_hashes"].values())
    assert all(path.read_bytes() == content for path, content in before.items())


def test_multiple_roots_preserve_old_failure_and_deduplicate_same_root(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    episode(old, "r001", calls=[motion()])
    episode(new, "r001", error="new static error")
    pack = build_debug_evidence([old, new, old])
    assert pack["coverage"]["episodes_seen"] == 2
    assert {row["campaign"] for row in pack["evidence"]} == {str(old), str(new)}


def test_history_drops_duplicate_source_marks_claims_unverified_and_filters_partitions():
    context = {"task": "fixture", "session_id": "session", "revisions": [{
        "revision_id": "r001", "source": "NEVER_COPY_PROGRAM", "hypothesis": {
            "program": "NEVER_COPY_PROGRAM", "observed_facts": ["model guessed a cause"],
            "hypothesis": "testable but not established",
            "static_validation": {"passed": False, "error": "name '_' forbidden"}}}],
        "episodes": [{"revision_id": "r001", "partition": "train", "success": False,
                      "execution_complete": True},
                     {"revision_id": "r001", "partition": "selection", "success": True,
                      "error": "PRIVATE_SELECTION"},
                     {"partition": "test", "error": "PRIVATE_TEST"}],
        "skills": []}
    before = copy.deepcopy(context)
    result = compact_history(context)
    text = json.dumps(result)
    assert context == before
    assert "NEVER_COPY_PROGRAM" not in text
    assert "PRIVATE_SELECTION" not in text and "PRIVATE_TEST" not in text
    assert result["training_results"] == [{"revision_id": "r001", "attempts": 1,
                                           "successes": 0, "execution_complete": 1}]
    claims = result["revisions"][0]["unverified_model_claims"]
    assert claims == {"independently_verified": False, "claims": ["model guessed a cause"]}
    assert result["revisions"][0]["static_validation"] == {"passed": False, "error": "name '_' forbidden"}
    assert result["coverage"]["model_claims_semantically_verified"] is False


def test_empty_packs_and_tiny_budgets():
    assert build_debug_evidence([])["evidence"] == []
    assert compact_history({})["training_results"] == []
    with pytest.raises(ValueError, match="4096"):
        build_debug_evidence([], max_chars=10)
    with pytest.raises(ValueError, match="4096"):
        compact_history({}, max_chars=10)


def test_history_is_bounded_even_for_many_long_model_claims():
    context = {"revisions": [{"revision_id": f"r{i}", "source": "x" * 100000,
                              "hypothesis": {"program": "x" * 100000,
                                             "observed_facts": ["speculative " * 200] * 30,
                                             "hypothesis": "guess " * 1000}} for i in range(20)],
               "episodes": [], "skills": []}
    result = compact_history(context, max_chars=6000)
    assert len(json.dumps(result, ensure_ascii=False, sort_keys=True)) <= 6000
    assert result["truncated"] is True
