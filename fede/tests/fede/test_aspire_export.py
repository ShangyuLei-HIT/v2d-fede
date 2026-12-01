from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from fede.annotations import digest
from fede.export.aspire import AspireDataset, export_aspire


def sha(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))


def seal(attempt):
    stream = attempt / "native_stream"
    manifest = json.loads((stream / "stream_manifest.json").read_text())
    manifest["contract_hash"] = digest(json.loads((stream / "contract.json").read_text()))
    manifest["files"] = {str(path.relative_to(stream)): sha(path) for path in stream.rglob("*")
                         if path.is_file() and path.name != "stream_manifest.json"}
    write(stream / "stream_manifest.json", manifest)
    result = json.loads((attempt / "result.json").read_text())
    result["native_stream"] = {"manifest_ref": "native_stream/stream_manifest.json",
                              "manifest_sha256": sha(stream / "stream_manifest.json")}
    write(attempt / "result.json", result)
    artifact = {"schema": "fede.aspire.artifacts.v1", "files": [{"path": str(path.relative_to(attempt)),
        "sha256": sha(path)[7:], "size_bytes": path.stat().st_size} for path in attempt.rglob("*")
        if path.is_file() and path.name != "artifact_manifest.json"]}
    write(attempt / "artifact_manifest.json", artifact)


@pytest.fixture
def attempt(tmp_path):
    from PIL import Image
    attempt = tmp_path / "attempt"
    stream = attempt / "native_stream"
    (stream / "media").mkdir(parents=True)
    image = stream / "media/frame_000.png"
    Image.new("RGB", (3, 2), (10, 20, 30)).save(image)
    contract = {"schema": "fede.aspire.action_contract.v1", "secret_world_goal": "teacher-only-fixture",
        "action_components": [{"index": i, "name": f"component_{i}",
            "unit": "normalized" if i % 8 == 7 else "rad",
            "control_mode": "normalized_gripper_command" if i % 8 == 7 else "absolute_joint_position"} for i in range(16)],
        "proprio_components": [{"name": f"joint_{i}", "qpos_index": i, "qvel_index": i,
            "position_unit": "m" if i % 9 >= 7 else "rad", "velocity_unit": "m/s" if i % 9 >= 7 else "rad/s"} for i in range(18)],
        "controller": {"input_type": "absolute", "config_sha256": "sha256:" + "1" * 64,
            "env_step_source_sha256": "sha256:" + "2" * 64, "motor_substep_stream_recorded": False,
            "parts": [{"robot_index": i, "part_name": "right", "input_type": "absolute",
                "controller_class": "JointPositionController", "controller_source_sha256": "sha256:" + "3" * 64,
                "gripper_class": "PandaGripper", "gripper_source_sha256": "sha256:" + "4" * 64,
                "action_split_indexes": {"right": [0, 7], "right_gripper": [7, 8]}} for i in range(2)]},
        "clock": {"environment_control_hz": 20., "model_physics_hz": 500., "control_timestep_s": .05,
                  "model_timestep_s": .002, "expected_substeps": 25},
        "action_spec": {"low": [-3.] * 16, "high": [3.] * 16},
        "sensor_policy": {"rgb_sources": ["native_env_step_agentview"], "rgb_camera": "agentview",
            "rgb_channel_role": "robot_observable", "semantic_overlays": False, "rgb_record_stride_env_steps": 10}}
    write(stream / "contract.json", contract)
    samples = [{"sample_id": f"sample-{i}", "env_tick": i, "sim_time": i * .05,
        "proprio_position": [i * .01 + j * .001 for j in range(18)],
        "proprio_velocity": [j * .002 for j in range(18)],
        "teacher_state": {"qpos": [i * .01 + j * .001 for j in range(25)], "qvel": [j * .002 for j in range(24)]},
        "native_predicates": {"teacher_world_hammer_position": [1., 2., 3.], "native_success": i == 3}}
        for i in range(4)]
    write_lines(stream / "samples.jsonl", samples)
    actions = [{"action_index": i, "pre_sample_id": f"sample-{i}", "post_sample_id": f"sample-{i+1}",
        "start_env_tick": i, "end_env_tick": i+1, "start_sim_time": i * .05, "end_sim_time": (i+1) * .05,
        "physics_substeps": 25, "requested_env_action": [.1] * 16, "accepted_env_action": [.1] * 16,
        "program_span": {"call_index": i, "tool": "goto_pose"}, "proprio_generated_program_consumed": i == 0,
        "observation_rgb": {"ref": "media/frame_000.png", "sha256": sha(image), "capture_env_tick": 0,
            "available_env_tick": 0, "source": "native_env_step_agentview", "camera": "agentview",
            "generated_program_consumed": i == 0, "teacher_caption": "future goal must not enter observation"},
        "valid": True} for i in range(3)]
    write_lines(stream / "actions.jsonl", actions)
    write_lines(stream / "events.jsonl", [{"type": "tool_end", "call_index": 1, "tool": "goto_pose", "ok": False,
                                           "start_env_tick": 1, "end_env_tick": 2}])
    write(stream / "stream_manifest.json", {"schema": "fede.aspire.native_stream.v1", "files": {},
        "native_action_count": 3, "sample_count": 4, "task_success": True, "execution_complete": True,
        "terminated": True, "truncated": False, "termination_reason": "native_task_complete",
        "uncertain_tail": [], "execution_valid": True, "physics_valid": True,
        "physics_validation_scope": "native_MuJoCo_finite_state_and_bad_qpos_qvel_qacc_warning_checks"})
    write(attempt / "result.json", {"physical_episode_id": "physical-a", "native_success": True,
        "execution_complete": True, "terminated": True, "truncated": False, "termination_reason": "native_task_complete"})
    seal(attempt)
    return attempt


def test_real_parquet_mixed_units_causal_images_masks_and_training_batch(attempt, tmp_path):
    manifest = export_aspire([attempt], tmp_path / "online", require_images=True)
    assert manifest["format"] == "Apache Parquet"
    dataset = AspireDataset(tmp_path / "online")
    assert len(dataset) == 3
    batch = dataset.batch([0, 1, 2])
    assert batch["action"].shape == (3, 16) and batch["proprio_position"].shape == (3, 18)
    assert batch["imitation_mask"].tolist() == [True, False, True]
    assert batch["terminated"].tolist() == [False, False, True]
    assert batch["bootstrap"].tolist() == [True, True, False]
    assert not batch["truncated"].any()
    np.testing.assert_array_equal(dataset[0]["action"], np.full(16, .1))
    assert dataset[0]["action"][0] != dataset[0]["next_observation"]["proprio_position"][0]
    assert dataset.load_rgb(0).shape == (2, 3, 3)
    observation = dataset[0]["observation"]
    assert set(observation) == {"proprio_position", "proprio_velocity", "rgb"}
    assert "teacher" not in dataset[0]
    assert "teacher_world_hammer_position" in dataset[0]["labels"]["native_predicates_before"]
    assert "secret_world_goal" not in manifest["shards"][0]["contract"]
    assert "teacher_caption" not in str(observation)
    assert export_aspire([attempt], tmp_path / "online", require_images=True) == manifest
    dataset[0]["observation"]["proprio_position"][0] = 999.
    assert dataset[0]["observation"]["proprio_position"][0] != 999.


@pytest.mark.parametrize("failure", ["future", "overlay", "action_proxy", "joint_mapping", "clock"])
def test_semantic_mismatch_rejected_even_if_files_are_resealed(attempt, tmp_path, failure):
    stream = attempt / "native_stream"
    actions = [json.loads(line) for line in (stream / "actions.jsonl").read_text().splitlines()]
    contract = json.loads((stream / "contract.json").read_text())
    if failure == "future":
        actions[0]["observation_rgb"].update(capture_env_tick=1, available_env_tick=1)
    elif failure == "overlay":
        contract["sensor_policy"]["semantic_overlays"] = True
    elif failure == "action_proxy":
        actions[0]["accepted_env_action"][0] = .01
    elif failure == "joint_mapping":
        contract["proprio_components"][0]["qpos_index"] = 24
    else:
        contract["clock"]["model_physics_hz"] = 250.
    write_lines(stream / "actions.jsonl", actions)
    write(stream / "contract.json", contract)
    seal(attempt)
    with pytest.raises(ValueError):
        export_aspire([attempt], tmp_path / "rejected")


def test_source_tamper_and_dataset_tamper_are_detected(attempt, tmp_path):
    output = tmp_path / "export"
    manifest = export_aspire([attempt], output)
    image = output / next(name for name in manifest["files"] if name.startswith("media/"))
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        AspireDataset(output)
    (attempt / "native_stream/actions.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="changed"):
        export_aspire([attempt], tmp_path / "source_changed")


def test_offline_teacher_and_legacy_are_explicit_distinct_views(attempt, tmp_path):
    export_aspire([attempt], tmp_path / "teacher", view="offline_teacher")
    assert len(AspireDataset(tmp_path / "teacher")[0]["teacher"]["pre"]["qpos"]) == 25
    legacy = tmp_path / "legacy"
    legacy_path = legacy / "host/trajectory.jsonl"
    legacy_path.parent.mkdir(parents=True)
    write_lines(legacy_path, [{"step": 1, "action": [.5] * 16, "qpos": [0.] * 25, "qvel": [0.] * 24}])
    with pytest.raises(ValueError, match="legacy"):
        export_aspire([legacy], tmp_path / "bad_legacy")
    old = export_aspire([legacy], tmp_path / "legacy_teacher", view="offline_teacher")
    assert old["shards"][0]["units"] == "unknown" and old["shards"][0]["legacy"]
    dataset = AspireDataset(tmp_path / "legacy_teacher")
    assert "action" not in dataset[0] and not dataset[0]["labels"]["imitation_mask"]
    with pytest.raises(ValueError, match="legacy"):
        dataset.batch([0])


def test_uncertain_tail_requires_explicit_prefix_and_never_positive_bc(attempt, tmp_path):
    path = attempt / "native_stream/stream_manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(execution_valid=False, uncertain_tail=[{"reason": "interrupted_inflight_step"}])
    write(path, manifest)
    seal(attempt)
    with pytest.raises(ValueError, match="prefix"):
        export_aspire([attempt], tmp_path / "rejected")
    export_aspire([attempt], tmp_path / "prefix", allow_valid_prefix=True)
    dataset = AspireDataset(tmp_path / "prefix")
    assert dataset[2]["labels"]["truncated"] is True
    assert dataset[2]["labels"]["task_success"] is None
    assert not dataset.batch([0, 1, 2])["imitation_mask"].any()


def test_explicit_missing_action_frame_does_not_reuse_old_sample_rgb(attempt, tmp_path):
    stream = attempt / "native_stream"
    actions = [json.loads(line) for line in (stream / "actions.jsonl").read_text().splitlines()]
    samples = [json.loads(line) for line in (stream / "samples.jsonl").read_text().splitlines()]
    samples[0]["rgb"] = {**actions[0]["observation_rgb"], "capture_env_tick": 50, "available_env_tick": 50}
    actions[0]["observation_rgb"] = None
    actions[0]["rgb_unavailable_reason"] = "latest_native_frame_stale"
    write_lines(stream / "actions.jsonl", actions)
    write_lines(stream / "samples.jsonl", samples)
    seal(attempt)
    export_aspire([attempt], tmp_path / "proprio_only")
    row = AspireDataset(tmp_path / "proprio_only")[0]
    assert row["observation"]["rgb"] is None
    assert row["provenance"]["rgb_unavailable_reason"] == "latest_native_frame_stale"
    with pytest.raises(ValueError, match="missing"):
        export_aspire([attempt], tmp_path / "needs_image", require_images=True)


def test_declared_actuator_challenge_masks_even_unchanged_affected_commands(attempt, tmp_path):
    stream = attempt / "native_stream"
    actions = [json.loads(line) for line in (stream / "actions.jsonl").read_text().splitlines()]
    command = actions[0]["requested_env_action"]
    actions[0]["fault_injection"] = {"affected": True, "changed": False,
        "generator_requested_env_action": command, "delivered_env_action": command,
        "affected_action_indexes": [7], "mode": "donor_first_grasp_dropout",
        "execution_role": "challenge_collection", "source_sha256": "sha256:" + "a" * 64,
        "native_mapping_source_sha256": "sha256:" + "b" * 64}
    write_lines(stream / "actions.jsonl", actions)
    result = json.loads((attempt / "result.json").read_text())
    result["execution_role"] = "challenge_collection"
    write(attempt / "result.json", result)
    seal(attempt)
    export_aspire([attempt], tmp_path / "challenge")
    row = AspireDataset(tmp_path / "challenge")[0]
    assert row["labels"]["imitation_mask"] is False
    assert row["labels"]["fault_injection"]["changed"] is False
    assert "fault_injection" not in row["observation"]
    result["execution_role"] = "production_collection"
    write(attempt / "result.json", result)
    seal(attempt)
    with pytest.raises(ValueError, match="challenge"):
        export_aspire([attempt], tmp_path / "undeclared")


def test_unified_cli_routes_sealed_aspire_contract_to_parquet(attempt, tmp_path, capsys):
    from tools.fede import run_cap_continuous
    output = tmp_path / "cli_export"
    assert run_cap_continuous.main(["export", "--attempt", str(attempt), "--view", "online_runtime",
                                    "--output", str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["schema"] == "fede.aspire.parquet_dataset.v1"
    assert len(AspireDataset(output)) == 3
