"""Tests for the trajectory bundle reader/validator.

Run with: ``python -m pytest``
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from v2d_ego import ResultBundle, rigid_errors, to_records, validate, write_csv
from v2d_ego.__main__ import main
from v2d_ego.trajectory import _matrix_to_quaternion

FRAMES = 7


def _rotation_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _transform(angle: float = 0.0, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = _rotation_y(angle)
    matrix[:3, 3] = np.asarray(translation, dtype=float)
    return matrix


def make_bundle(frames: int = FRAMES, broken_rigid: bool = False) -> ResultBundle:
    """Build a small synthetic bundle with the pipeline's real key names."""
    camera = np.stack([_transform(0.01 * i, (0.0, 0.0, i * 0.1)) for i in range(frames)])
    if broken_rigid:
        camera = camera.copy()
        camera[0, :3, :3] *= 1.5  # not orthonormal any more
    object_world = np.stack([_transform(0.05 * i, (0.0, 0.0, 0.5)) for i in range(frames)])
    left = np.stack([_transform(0.02 * i, (0.2, 0.0, 0.3)) for i in range(frames)])
    right = np.stack([_transform(-0.02 * i, (-0.2, 0.0, 0.3)) for i in range(frames)])

    return ResultBundle.from_arrays(
        camera_to_world_transform=camera.astype(np.float32),
        camera_is_valid=np.ones(frames, dtype=bool),
        camera_intrinsics=np.array([500.0, 500.0, 320.0, 240.0], dtype=np.float32),
        object_to_world_transform=object_world.astype(np.float32),
        object_is_valid=np.ones(frames, dtype=bool),
        object_scale=np.float32(1.0),
        object_to_camera_transform=np.stack([np.eye(4) for _ in range(frames)]).astype(np.float32),
        hand_left_wrist_to_world_transform=left.astype(np.float32),
        hand_left_is_valid=np.ones(frames, dtype=bool),
        hand_left_finger_pose=np.zeros((frames, 15, 3), dtype=np.float32),
        hand_left_betas=np.zeros(10, dtype=np.float32),
        hand_right_wrist_to_world_transform=right.astype(np.float32),
        hand_right_is_valid=np.ones(frames, dtype=bool),
        hand_right_finger_pose=np.zeros((frames, 15, 3), dtype=np.float32),
        hand_right_betas=np.zeros(10, dtype=np.float32),
        gravity_alignment_transform=np.eye(4, dtype=np.float32),
    )


# -- rigid-motion math -----------------------------------------------------
def test_identity_is_rigid():
    errors = rigid_errors(np.eye(4)[None, ...])
    assert errors["passed"]
    assert errors["rotation_error"] == pytest.approx(0.0)
    assert errors["det_error"] == pytest.approx(0.0)


def test_scaled_rotation_is_rejected():
    matrix = np.eye(4)
    matrix[0, 0] = 2.0
    errors = rigid_errors(matrix[None, ...])
    assert not errors["passed"]
    assert errors["rotation_error"] > 1e-3


def test_bad_bottom_row_is_rejected():
    matrix = np.eye(4)
    matrix[3, 0] = 0.5
    assert not rigid_errors(matrix[None, ...])["passed"]


def test_wrong_shape_raises():
    with pytest.raises(ValueError):
        rigid_errors(np.eye(3))


# -- bundle validation -----------------------------------------------------
def test_valid_bundle_passes():
    report = validate(make_bundle())
    assert report["passed"], report["failures"]
    assert report["frames"] == FRAMES
    assert report["valid_ratio"]["camera_is_valid"] == pytest.approx(1.0)


def test_non_rigid_frame_fails_with_message():
    report = validate(make_bundle(broken_rigid=True))
    assert not report["passed"]
    assert any("camera_to_world_transform" in failure for failure in report["failures"])


def test_frame_count_mismatch_is_caught():
    bundle = make_bundle()
    bundle.arrays["hand_left_finger_pose"] = np.zeros((FRAMES - 1, 15, 3), np.float32)
    report = validate(bundle)
    assert not report["passed"]
    assert any("hand_left_finger_pose" in failure for failure in report["failures"])


def test_all_invalid_frames_is_caught():
    bundle = make_bundle()
    bundle.arrays["object_is_valid"] = np.zeros(FRAMES, dtype=bool)
    report = validate(bundle)
    assert not report["passed"]
    assert any("object_is_valid" in failure for failure in report["failures"])


def test_missing_transform_is_caught():
    bundle = make_bundle()
    del bundle.arrays["camera_to_world_transform"]
    del bundle.arrays["object_to_world_transform"]
    report = validate(bundle)
    assert not report["passed"]
    assert report["frames"] is None


# -- export ----------------------------------------------------------------
def test_quaternion_of_identity():
    quaternion = _matrix_to_quaternion(np.eye(3))
    assert quaternion == pytest.approx([1.0, 0.0, 0.0, 0.0])


def test_quaternion_roundtrip_matches_rotation():
    rotation = _rotation_y(0.7)
    w, x, y, z = _matrix_to_quaternion(rotation)
    recovered = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    assert recovered == pytest.approx(rotation, abs=1e-6)


def test_records_cover_every_entity():
    records = to_records(make_bundle())
    assert len(records) == 4 * FRAMES
    assert {record["entity"] for record in records} == {
        "camera",
        "object",
        "left_wrist",
        "right_wrist",
    }


def test_only_valid_filters_frames():
    bundle = make_bundle()
    mask = np.ones(FRAMES, dtype=bool)
    mask[3:] = False
    bundle.arrays["camera_is_valid"] = mask
    records = to_records(bundle, only_valid=True)
    camera_rows = [row for row in records if row["entity"] == "camera"]
    assert len(camera_rows) == 3


def test_write_csv_roundtrip(tmp_path):
    out = tmp_path / "trajectories.csv"
    rows = write_csv(make_bundle(), str(out))
    assert rows == 4 * FRAMES
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0].startswith("entity,frame,tx,ty,tz,qw,qx,qy,qz,valid")
    assert len(lines) == rows + 1


# -- CLI -------------------------------------------------------------------
def test_cli_validate_ok(tmp_path, capsys):
    path = tmp_path / "result.npz"
    bundle = make_bundle()
    np.savez(path, **bundle.arrays)
    assert main(["validate", str(path)]) == 0
    assert "PASS" in capsys.readouterr().out


def test_cli_validate_fails(tmp_path, capsys):
    path = tmp_path / "broken.npz"
    bundle = make_bundle(broken_rigid=True)
    np.savez(path, **bundle.arrays)
    assert main(["validate", str(path)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_cli_validate_json(tmp_path, capsys):
    path = tmp_path / "result.npz"
    np.savez(path, **make_bundle().arrays)
    assert main(["validate", str(path), "--json"]) == 0
    import json

    report = json.loads(capsys.readouterr().out)
    assert report["passed"] is True
    assert report["frames"] == FRAMES


def test_cli_export(tmp_path, capsys):
    npz_path = tmp_path / "result.npz"
    np.savez(npz_path, **make_bundle().arrays)
    csv_path = tmp_path / "out.csv"
    assert main(["export", str(npz_path), str(csv_path)]) == 0
    assert csv_path.exists()
    assert f"wrote {4 * FRAMES} rows" in capsys.readouterr().out
