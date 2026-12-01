"""Synthetic contract fixtures; none of these are claimed as physical results."""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from fede.annotations import (
    annotate_attempt,
    classify_result,
    digest,
    native_script_events,
    validate_annotation,
    validate_recovery,
    write_annotation,
)
from fede.export.continuous import (
    ActionSchema,
    ContinuousDataset,
    export_dataset,
    training_eligibility,
)


def fixture(*, success=False, recovery=False, root="root", attempt_id="attempt"):
    actions, observations = [], []
    for tick in range(3):
        observations.append({"sample_id": f"s{tick}", "physics_tick": tick,
            "robot_observable": {"joint_positions": [tick / 100], "joint_velocities": [0.1],
                "explanation": "world fact and future success must not become online inputs"},
            "world_fact": {"predicates": {"held": tick > 1}, "object_pose": [9, 8, 7]}})
    for tick in range(2):
        actions.append({"physics_tick_start": tick, "physics_tick_end": tick + 1,
            "pre_sample_id": f"s{tick}", "post_sample_id": f"s{tick + 1}",
            "requested": {"joint_efforts": [10.0 + tick]}, "applied": {"joint_efforts": [9.0 + tick]}})
    return {"synthetic": True, "attempt_id": attempt_id, "physical_episode_id": root,
        "action_schema": {"control_mode": "articulation_joint_efforts", "units": "N*m",
            "coordinate_frame": "joint", "joint_order": ["elbow"], "applied_field": "joint_efforts", "physics_hz": 1000},
        "actions": actions, "observations": observations, "events": [],
        "result": {"status": "valid", "task_verdict": {"success": success, "episode_complete": True},
            "task_success": success, "termination_reason": "actions_complete"},
        "physics_valid": True, "sensor_alignment_valid": True, "artifact_completeness": True,
        "recovery_count": int(recovery), "recovery_mode": "live_continue" if recovery else "none"}


@pytest.mark.parametrize(("success", "recovery", "expected"), [
    (True, False, "first_success"), (True, True, "episode_recovery_success"),
    (False, False, "complete_fail"), (False, True, "correction_still_fail")])
def test_result_native_terminal_buckets(success, recovery, expected):
    result = classify_result(fixture(success=success, recovery=recovery))
    assert result["outcome"] == expected and result["terminated"] is True
    assert result["truncated"] is False


def test_timeout_unknown_and_zero_actions_do_not_manufacture_physical_failure():
    record = fixture()
    record["result"].update(failure_class="budget_exhausted")
    result = classify_result(record)
    assert result["outcome"] == "truncated" and result["task_success"] is None
    record["actions"] = []
    record["result"].update(error="SyntaxError", failure_class="code_error")
    assert classify_result(record)["outcome"] == "zero_action_error"


def test_transient_predicate_is_not_terminal_success_and_success_survives_finalize_error():
    record = fixture(success=True)
    record["result"]["task_verdict"]["episode_complete"] = False
    assert classify_result(record)["task_success"] is None
    record["result"]["task_verdict"]["episode_complete"] = True
    record["result"].update(finalization_error="video encoding error", failure_class="timeout")
    result = classify_result(record)
    assert result["task_success"] is True and result["finalization_error"]
    assert result["terminated"] is True and result["truncated"] is False
    record["result"]["task_success"] = False
    with pytest.raises(ValueError, match="contradicts"):
        classify_result(record)


def test_annotation_coverage_evidence_and_immutable_revisions(tmp_path):
    record = fixture()
    record["events"] = [{"event_id": "slip", "start_tick": 0, "end_tick": 1,
        "level": "failure", "kind": "contact_absent", "stage": "grasp",
        "payload": {"claim_type": "hypothesis", "observed_effect": "orientation may be wrong",
                    "failure_onset_tick": 0, "detected_at_tick": 1}}]
    annotation = annotate_attempt(record, label_generated_at="2026-10-25T00:00:00Z")
    assert len(annotation["segments"]) == 2
    assert annotation["segments"][0]["claim_type"] == "hypothesis"
    assert annotation["causal_explanation"]["claim_type"] == "unknown"
    path = write_annotation(annotation, tmp_path / "annotations")
    assert write_annotation(annotation, tmp_path / "annotations") == path
    previous = path.read_bytes()
    revised = annotate_attempt(record, label_generated_at="2026-10-25T00:01:00Z",
                               parent_revision=annotation["annotation_revision"])
    assert write_annotation(revised, tmp_path / "annotations") != path
    assert path.read_bytes() == previous
    bad = copy.deepcopy(annotation)
    bad["segments"].pop()
    bad["annotation_revision"] = digest({k: v for k, v in bad.items() if k != "annotation_revision"})
    with pytest.raises(ValueError, match="every action"):
        validate_annotation(bad, record)
    record["actions"][0]["applied"]["joint_efforts"] = [3]
    with pytest.raises(ValueError, match="bind"):
        validate_annotation(annotation, record)


def test_annotation_rejects_observation_misalignment_and_false_evidence():
    record = fixture()
    record["observations"][1]["physics_tick"] = 8
    with pytest.raises(ValueError, match="misaligned"):
        annotate_attempt(record)
    record = fixture()
    annotation = annotate_attempt(record)
    annotation["segments"][0]["evidence_refs"] = ["events/missing"]
    annotation["annotation_revision"] = digest({k: v for k, v in annotation.items() if k != "annotation_revision"})
    with pytest.raises(ValueError, match="unavailable evidence"):
        validate_annotation(annotation, record)


def test_recovery_modes_cumulative_ticks_and_checkpoint_bindings():
    parent = {"attempt_id": "p", "physical_episode_id": "root", "end_tick": 12, "cumulative_ticks": 12}
    child = {"attempt_id": "c", "parent_attempt_id": "p", "physical_episode_id": "root",
             "start_tick": 12, "fresh_observation_tick": 12, "cumulative_ticks": 13,
             "reset_performed": False, "recovery_mode": "live_continue"}
    validate_recovery(child, parent)
    with pytest.raises(ValueError, match="cumulative"):
        validate_recovery({**child, "cumulative_ticks": 0}, parent)
    with pytest.raises(ValueError, match="fresh observation"):
        validate_recovery({**child, "fresh_observation_tick": 0}, parent)
    with pytest.raises(ValueError, match="new physical root"):
        validate_recovery({**child, "recovery_mode": "fresh_reset_repair"}, parent)
    reset = {**child, "recovery_mode": "fresh_reset_repair", "physical_episode_id": "new-root"}
    validate_recovery(reset, parent)
    record = fixture(success=True, recovery=True)
    record.update(recovery_mode="fresh_reset_repair", parent_attempt_id="p")
    assert classify_result(record)["outcome"] == "first_success"
    bindings = {name: "sha256:fixed" for name in ("scene_hash", "model_hash", "runtime_hash", "controller_hash", "rng_hash", "controller_state_hash", "resume_entry_hash")}
    branch = {**child, **bindings, "recovery_mode": "checkpoint_branch", "start_tick": 5,
              "fresh_observation_tick": 5, "checkpoint": {**bindings, "tick": 5, "sim_time": .005}}
    validate_recovery(branch, parent)
    with pytest.raises(ValueError, match="continuous full path"):
        validate_recovery({**branch, "continuous_path": True}, parent)
    with pytest.raises(ValueError, match="binding mismatch"):
        validate_recovery({**branch, "runtime_hash": "changed"}, parent)


def test_export_loader_applied_efforts_not_future_qpos_and_failure_masks(tmp_path):
    record = fixture()
    output = export_dataset([record], tmp_path / "dataset")
    loaded = ContinuousDataset(output)
    assert len(loaded) == 2
    assert loaded[0]["action_applied"] == [9.0]
    assert loaded[0]["observation_state"] == [0.0]
    assert loaded[0]["dt_seconds"] == .001
    assert loaded[0]["action_schema"]["units"] == "N*m"
    assert loaded[0]["imitation_mask"] == 0
    assert loaded[1]["terminated"] is True and loaded[1]["bootstrap_mask"] == 0
    assert loaded[0]["inputs"] == {"joint_positions": [0.0], "joint_velocities": [0.1]}
    assert "object_pose" not in json.dumps(loaded[0]["inputs"])
    assert "world fact" not in json.dumps(loaded[0]["inputs"])
    assert loaded[0]["labels"]["native_result"]["task_success"] is False
    with pytest.raises(FileExistsError):
        export_dataset([record], output)


def test_recovery_success_keeps_failure_prefix_negative_and_truncation_bootstraps(tmp_path):
    record = fixture(success=True, recovery=True)
    loaded = ContinuousDataset(export_dataset([record], tmp_path / "recovered"))
    assert [r["imitation_mask"] for r in loaded] == [0, 0]
    truncated = fixture()
    truncated["result"]["failure_class"] = "budget_exhausted"
    loaded = ContinuousDataset(export_dataset([truncated], tmp_path / "truncated"))
    assert loaded[-1]["terminated"] is False and loaded[-1]["truncated"] is True
    assert loaded[-1]["bootstrap_mask"] == 1


def test_invalid_data_retained_in_inventory_and_not_action_training(tmp_path):
    record = fixture()
    record["physics_valid"] = False
    output = export_dataset([record], tmp_path / "dataset")
    dataset = ContinuousDataset(output)
    assert len(dataset) == 0
    entry = dataset.card["inventory"][0]
    assert entry["outcome"] == "complete_fail" and entry["exported_rows"] == 0
    assert "physics_valid_unverified" in entry["exclusion_reasons"]
    assert not any(entry["training_eligibility_by_view"].values())
    checkpoint = fixture(recovery=True)
    checkpoint["recovery_mode"] = "checkpoint_branch"
    eligibility = training_eligibility(checkpoint, annotation=annotate_attempt(checkpoint))
    assert "checkpoint_continuity_unverified" in eligibility["exclusion_reasons"]


def test_shards_follow_action_schema_and_connected_lineages_share_split(tmp_path):
    a, b, c = fixture(root="r1", attempt_id="a"), fixture(root="r2", attempt_id="b"), fixture(root="r3", attempt_id="c")
    a["lineage_group"] = b["lineage_group"] = "siblings"
    b["scene_asset_family"] = c["scene_asset_family"] = "near-duplicate"
    c["action_schema"]["joint_order"] = ["other-elbow"]
    output = export_dataset([a, b, c], tmp_path / "dataset")
    inventory = ContinuousDataset(output).card["inventory"]
    assert len({r["group"] for r in inventory}) == 1
    assert len({r["split"] for r in inventory}) == 1
    assert inventory[0]["action_schema_hash"] != inventory[2]["action_schema_hash"]


def test_action_schema_and_command_changes_are_not_inferred_from_state(tmp_path):
    record = fixture()
    record["action_schema"]["units"] = "rad"
    with pytest.raises(ValueError, match="inconsistent"):
        ActionSchema.from_dict(record["action_schema"])
    record = fixture()
    del record["actions"][0]["applied"]["joint_efforts"]
    with pytest.raises(ValueError, match="applied action"):
        export_dataset([record], tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_media_uses_only_available_past_frames_and_loader_reads_image(tmp_path):
    from PIL import Image

    record = fixture()
    source = tmp_path / "source"
    source.mkdir()
    Image.fromarray(np.full((4, 4, 3), 32, dtype=np.uint8)).save(source / "past.png")
    Image.fromarray(np.full((4, 4, 3), 99, dtype=np.uint8)).save(source / "future.png")
    record.update(source_root=str(source), media_delivery=[
        {"capture_tick": 0, "available_at_tick": 0, "ego_image": {"ref": "past.png"}, "delivered_to_control": True},
        {"capture_tick": 0, "available_at_tick": 2, "ego_image": {"ref": "future.png"}}])
    output = export_dataset([record], tmp_path / "dataset", require_images=True, max_frame_age_ticks=1)
    loaded = ContinuousDataset(output)
    assert np.asarray(loaded.image(0))[0, 0, 0] == 32
    assert np.asarray(loaded.image(1))[0, 0, 0] == 32
    assert loaded[1]["inputs"]["ego_image"]["frame_age_ticks"] == 1
    media = next((output / "media").iterdir())
    media.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="artifact hash"):
        ContinuousDataset(output)


def test_legacy_lerobot_termination_and_effort_rejection(tmp_path):
    from fede.export.lerobot import _termination, _validated

    assert _termination({"outcome": "complete_fail"})["termination_semantics_source"] == "legacy_outcome_inference"
    assert _termination({"terminated": False, "truncated": True})["terminated"] is False
    with pytest.raises(ValueError, match="booleans"):
        _termination({"terminated": False})
    with pytest.raises(ValueError, match="native effort"):
        _validated({"status": "valid", "program_privilege": "P2", "replay": {"status": "valid", "digest_match": True, "verdict_match": True},
                    "action_schema": fixture()["action_schema"]}, 250, 1)


def test_native_controller_journal_stages_keep_intention_separate_from_effect():
    record = fixture()
    journal = [
        {"action_boundary": 0, "entry": {"kind": "intent_start", "intent_id": "i1", "name": "pick", "target": "parcel", "goal": {"lift": .1}, "expected_effect": ["parcel lifted"]}},
        {"action_boundary": 1, "entry": {"kind": "skill_event", "type": "skill_stage", "skill": "pick", "stage": "closing gripper"}},
        {"action_boundary": 2, "entry": {"kind": "intent_end", "intent_id": "i1", "status": "failed"}},
    ]
    record["events"] = native_script_events(record["actions"], journal)
    annotation = annotate_attempt(record)
    assert [s["task_stage"] for s in annotation["segments"]] == ["pick", "pick/closing gripper"]
    assert annotation["segments"][0]["intended_action"]["expected_effect"] == ["parcel lifted"]
    assert annotation["segments"][0]["observed_effect"] == "unknown"
    # Detection at the final boundary remains a key event even though no
    # subsequent action exists. Do not fabricate an earlier failure onset.
    assert annotation["key_events"][0]["payload"]["detected_at_tick"] == 2
    assert annotation["key_events"][0]["payload"]["failure_onset_tick"] is None
    assert record["events"][0]["payload"]["source_journal_ref"].endswith("/0")
    with pytest.raises(ValueError, match="outside"):
        native_script_events(record["actions"], [{"action_boundary": 3, "entry": {}}])


def test_native_recovery_counter_enters_final_failure_and_masks_bad_prefix(tmp_path):
    record = fixture()
    record["result"]["task_verdict"]["recovery_attempts"] = 1
    assert classify_result(record)["outcome"] == "correction_still_fail"
    record = fixture(success=True)
    record["events"] = [{"event_id": "failure", "level": "failure", "start_tick": 0, "end_tick": 1,
                          "kind": "contact_absent", "payload": {}}]
    loaded = ContinuousDataset(export_dataset([record], tmp_path / "with-failure-prefix"))
    assert [r["imitation_mask"] for r in loaded] == [0, 0]
