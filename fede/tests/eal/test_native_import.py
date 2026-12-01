from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fede.eal.native_import import import_native_episode
from fede.eal.validate import check_action_alignment, validate_manifest


def test_native_import_preserves_legacy_gaps_and_seals_bundle(tmp_path: Path):
    source = tmp_path / "legacy_episode"
    source.mkdir()
    (source / "episode.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "scene": "small_v2",
                "stage_sha256": "abc123",
                "task": "physical_sorting_single_v2",
                "target": "parcel_003",
                "trajectory_hz": 50,
                "knowledge": {"observation_channels": ["base_pose", "joint_states"]},
            }
        ),
        encoding="utf-8",
    )
    np.savez(
        source / "trajectory.npz",
        time=np.array([0.0, 0.02]),
        base_pose=np.zeros((2, 7)),
        joint_positions=np.zeros((2, 2)),
        command_base_velocity=np.zeros((2, 3)),
        command_arm_targets=np.zeros((2, 1)),
        command_hand_targets=np.zeros((2, 2, 1)),
    )
    (source / "physics.jsonl").write_text(
        "\n".join(json.dumps({"time": t, "epoch": 1, "physics_valid": True}) for t in (0.0, 0.02)) + "\n",
        encoding="utf-8",
    )
    (source / "events.jsonl").write_text(json.dumps({"kind": "episode_started", "time": 0.0}) + "\n", encoding="utf-8")
    output = tmp_path / "imported"
    receipt = import_native_episode(source, output)
    assert receipt["status"] == "native_validation_pending"
    assert receipt["coverage_gaps"]["requested_action"]["available"] is False
    assert validate_manifest(output)["status"] == "valid"
    attempt = next(output.rglob("attempt.json"))
    action_path = attempt.parent / "action_edges.jsonl"
    observations = [json.loads(line) for line in (attempt.parent / "observations.jsonl").read_text().splitlines()]
    actions = [json.loads(line) for line in action_path.read_text().splitlines()]
    events = [json.loads(line) for line in (attempt.parent / "events.jsonl").read_text().splitlines()]
    assert len(observations) == len(actions) + 1
    assert check_action_alignment(actions, observations=observations, events=events)["status"] == "valid"
