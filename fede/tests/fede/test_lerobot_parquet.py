from __future__ import annotations

import json

import numpy as np
import pytest

from fede.export.lerobot import export_lerobot
from fede_runtime.stream import NativeActionStream


def attempt(tmp_path, *, success=False):
    path = tmp_path / "stream.npz"
    stream = NativeActionStream(["joint"], ["robot"])
    for tick in range(1, 5):
        stream.append(
            tick=tick,
            drive_pos=[tick / 10],
            drive_vel=[0],
            qf=[0],
            qpos=[tick / 20],
            qvel=[0],
            gripper_val=[0, 0],
        )
    stream.write(path)
    return {
        "attempt_id": "a",
        "status": "valid",
        "stream_ref": str(path),
        "program_privilege": "P2",
        "task": "stack",
        "joint_limits": [[-1, 1]],
        "outcome": "first_success" if success else "complete_fail",
        "verdict": {"hb_strict": "success" if success else "fail"},
        "replay": {"status": "valid", "digest_match": True, "verdict_match": True},
    }


def test_parquet_roundtrip_preserves_failure_and_action_shift(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    record = attempt(tmp_path)
    output = export_lerobot([record], tmp_path / "dataset")
    table = pq.read_table(output / "data/chunk-000/episode_000000.parquet")
    assert len(table) == 3
    np.testing.assert_allclose(table["observation.state"].to_pylist(), [[0.05], [0.1], [0.15]])
    np.testing.assert_allclose(table["action"].to_pylist(), [[0.2], [0.3], [0.4]])
    assert table["next.reward"].to_pylist() == [0, 0, 0]
    assert table["next.done"].to_pylist() == [False, False, True]
    assert json.loads((output / "meta/episodes.jsonl").read_text())["outcome"] == "complete_fail"
    assert json.loads((output / "meta/info.json").read_text())["codebase_version"] == "v2.1"


def test_export_rejects_missing_replay_joint_gates_and_overwrite(tmp_path):
    pytest.importorskip("pyarrow")
    record = attempt(tmp_path)
    bad = {**record, "replay": {"status": "valid"}}
    with pytest.raises(ValueError, match="clean replay"):
        export_lerobot([bad], tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    bad = {**record, "joint_limits": [[-0.1, 0.1]]}
    with pytest.raises(ValueError, match="joint limit"):
        export_lerobot([bad], tmp_path / "bad")
    export_lerobot([record], tmp_path / "good")
    with pytest.raises(FileExistsError):
        export_lerobot([record], tmp_path / "good")


def test_image_tick_alignment_is_required(tmp_path):
    pytest.importorskip("pyarrow")
    record = attempt(tmp_path)
    record["images"] = {"head": [np.zeros((4, 4, 3), dtype=np.uint8)] * 3}
    record["image_ticks"] = [2, 3, 4]
    with pytest.raises(ValueError, match="one-to-one"):
        export_lerobot([record], tmp_path / "bad")
    record["image_ticks"] = [1, 2, 3]
    output = export_lerobot([record], tmp_path / "good")
    info = json.loads((output / "meta/info.json").read_text())
    assert info["features"]["observation.images.head"]["dtype"] == "image"


def test_tolerated_replay_retains_raw_mismatch_receipt(tmp_path):
    pytest.importorskip("pyarrow")
    record = attempt(tmp_path)
    record["replay"].update(
        digest_match=False, state_match=True, state_comparison={"max_abs_error": 1e-8, "atol": 1e-6}
    )
    output = export_lerobot([record], tmp_path / "dataset")
    receipt = json.loads((output / "meta/episodes.jsonl").read_text())["replay_receipt"]
    assert receipt["digest_match"] is False
    assert receipt["state_match"] is True


def test_pass_b_images_use_native_ticks_and_huggingface_image_loader(tmp_path):
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("pyarrow")
    record = attempt(tmp_path)
    observations = tmp_path / "observations.npz"
    pixels = np.full((2, 4, 4, 3), 123, dtype=np.uint8)
    np.savez_compressed(observations, frame_tick=np.array([1, 3]), head__rgb=pixels)
    record["observation_ref"] = str(observations)
    output = export_lerobot([record], tmp_path / "dataset")
    assert json.loads((output / "meta/info.json").read_text())["fps"] == 125.0
    parquet = output / "data/chunk-000/episode_000000.parquet"
    loaded = datasets.load_dataset(
        "parquet", data_files=str(parquet), split="train", cache_dir=str(tmp_path / "hf-cache")
    )
    assert isinstance(loaded.features["observation.images.head"], datasets.Image)
    np.testing.assert_array_equal(np.asarray(loaded[0]["observation.images.head"]), pixels[0])
    np.testing.assert_allclose(loaded[1]["observation.state"], [0.15])
    stats = json.loads((output / "meta/episodes_stats.jsonl").read_text())["stats"]
    np.testing.assert_allclose(
        stats["observation.images.head"]["mean"], np.ones((3, 1, 1)) * 123 / 255
    )
