from __future__ import annotations

import json

import numpy as np
import pytest

from fede.export import export_attempt, xpolicylab_dataloader_smoke


def test_robotwin_export_matches_xpolicylab_loader_contract(tmp_path):
    pytest.importorskip("h5py")
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    (attempt / "attempt.json").write_text(
        json.dumps(
            {
                "schema": "fede.trajectory.attempt.v1",
                "status": "valid",
                "attempt_id": "at-export",
                "task": "stack_blocks_two",
                "instruction": "stack the blocks",
                "seed": 1,
                "model": "deepseek-v4.1-flash",
                "program_privilege": "P2",
                "joint_legal": True,
                "replay": {"status": "valid", "digest_match": True, "verdict_match": True},
            }
        )
    )
    rows = 4
    np.savez(
        attempt / "stream.npz",
        tick=np.arange(rows),
        qpos=np.arange(rows * 16, dtype=np.float64).reshape(rows, 16),
        qvel=np.zeros((rows, 16)),
        drive_pos=np.arange(rows * 16, dtype=np.float64).reshape(rows, 16) + 0.1,
        drive_vel=np.zeros((rows, 16)),
        qf=np.zeros((rows, 16)),
        gripper_val=np.zeros((rows, 2)),
        block_idx=np.zeros(rows, dtype=np.int64),
        api_call_id=np.asarray(["a", "b", "c", "d"]),
        joint_names=np.asarray(
            '["fl_joint1", "fl_joint2", "fl_joint3", "fl_joint4", "fl_joint5", "fl_joint6", '
            '"fl_joint7", "fl_joint8", "fr_joint1", "fr_joint2", "fr_joint3", "fr_joint4", '
            '"fr_joint5", "fr_joint6", "fr_joint7", "fr_joint8"]'
        ),
    )

    output = export_attempt(attempt, tmp_path / "episode.h5", frequency=15)
    report = xpolicylab_dataloader_smoke(output)

    assert report["schema"] == "xpolicylab.xspark.v1.0"
    assert report["rows"] == rows - 1
    assert report["frequency"] == 15
    assert report["instruction_count"] == 1
    assert "arm_joint_states" in report["state_keys"]
    assert "left_arm_joint_states" in report["state_keys"]
    assert "right_arm_joint_states" in report["action_keys"]
    assert "gripper_val" in report["action_keys"]
    import h5py
    with h5py.File(output) as handle:
        np.testing.assert_array_equal(handle["action/arm_joint_states"],
                                      np.arange(rows * 16).reshape(rows, 16)[1:])


def test_robotwin_export_rejects_invalid_or_short_stream(tmp_path):
    pytest.importorskip("h5py")
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    (attempt / "attempt.json").write_text(json.dumps({"status": "invalid"}))
    np.savez(
        attempt / "stream.npz",
        qpos=np.zeros((1, 2)),
        drive_pos=np.zeros((1, 2)),
    )
    with pytest.raises(ValueError, match="not valid"):
        export_attempt(attempt, tmp_path / "invalid.h5")
    with pytest.raises(ValueError, match="at least two"):
        export_attempt(attempt, tmp_path / "short.h5", allow_invalid=True)


def test_export_rejects_missing_replay_provenance(tmp_path):
    pytest.importorskip("h5py")
    (tmp_path / "attempt.json").write_text(json.dumps({"status": "valid"}))
    with pytest.raises(ValueError, match="clean replay"):
        export_attempt(tmp_path, tmp_path / "unverified.h5")


def test_pass_b_frames_sample_policy_rows_and_keep_native_actions(tmp_path):
    h5py = pytest.importorskip("h5py")
    from io import BytesIO

    from PIL import Image

    attempt = tmp_path / "attempt"
    attempt.mkdir()
    (attempt / "attempt.json").write_text(json.dumps({"status": "valid", "program_privilege": "P2",
        "joint_legal": True, "replay": {"status": "valid", "digest_match": True, "verdict_match": True}}))
    state = np.arange(32, dtype=float).reshape(16, 2)
    np.savez(attempt / "stream.npz", tick=np.arange(1, 17), qpos=state,
             drive_pos=state + .2, drive_vel=state * 0, qf=state * 0,
             gripper_val=np.ones((16, 2)))
    pixels = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    pixels[..., 0] = 250
    observations = tmp_path / "observations.npz"
    np.savez(observations, frame_tick=[1, 6, 11], head_camera__rgb=pixels,
             head_camera__depth=np.ones((3, 8, 8)),
             head_camera__intrinsic=np.repeat(np.eye(3)[None], 3, axis=0),
             head_camera__camera_from_world_cv=np.zeros((3, 3, 4)))
    target = export_attempt(attempt, tmp_path / "episode.h5", observation_ref=observations)
    with h5py.File(target) as handle:
        np.testing.assert_array_equal(handle["state/arm_joint_states"], state[[0, 5]])
        np.testing.assert_array_equal(handle["action/arm_joint_states"], state[[5, 10]])
        assert handle["additional_info/frequency"][()] == 50
        assert len(handle["fede/native_action/tick"]) == 16
        assert handle["vision/cam_head/intrinsic"].shape == (2, 3, 3)
        assert handle["vision/cam_head/camera_from_world_cv"].shape == (2, 3, 4)
        raw = handle["vision/cam_head/colors"][0]
        image = Image.open(BytesIO(raw))
        assert image.info["comment"] == b"XPL-RGB1"
        assert np.asarray(image)[0, 0, 0] > 240
