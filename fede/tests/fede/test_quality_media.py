"""Synthetic protocol/media fixtures; these tests are not native task evidence."""

from __future__ import annotations

import asyncio
import copy
import json
import shutil
import subprocess
from contextlib import asynccontextmanager

import numpy as np
import pytest

from fede.export.quality_media import export_cell_media


class FixtureExecutor:
    """Explicit non-physics fixture; render only writes deterministic test pixels."""

    def __init__(self, root, *, match=True, stride=15, timestep=None):
        self.backend = {"root": str(root)}
        self.config = {"execution": {"frame_every_ticks": stride}}
        config = root / "env_cfg/task_config/demo_clean.yml"
        config.parent.mkdir(parents=True)
        config.write_text("{}\n" if timestep is None else f"timestep: {timestep}\n")
        self.requests = []
        self.starts = []
        self.match = match
        self.closes = 0
        self.success = False

    def episode_spec(self, cell):
        return {**cell, "task_config": "demo_clean", "sustain_checks": 50}

    @asynccontextmanager
    async def session(self, output):
        yield self

    async def start_episode(self, spec):
        self.starts.append(copy.deepcopy(spec))
        return {"fixture": "synthetic; not native physics"}

    async def close_episode(self):
        self.closes += 1

    async def render(self, request):
        self.requests.append(copy.deepcopy(request))
        ticks = request["observation_ticks"]
        arrays = {"frame_tick": np.asarray(ticks)}
        for camera in ("head_camera", "front_camera", "left_camera", "right_camera"):
            rgb = np.zeros((len(ticks), 16, 20, 3), dtype=np.uint8)
            rgb[..., 0] = np.asarray(ticks)[:, None, None]
            arrays.update({camera + "__rgb": rgb,
                           camera + "__depth": np.ones((len(ticks), 16, 20), dtype=np.float32),
                           camera + "__segmentation": np.zeros((len(ticks), 16, 20), dtype=np.uint32),
                           camera + "__intrinsic": np.repeat(np.eye(3)[None], len(ticks), axis=0),
                           camera + "__world_from_camera_gl": np.repeat(np.eye(4)[None], len(ticks), axis=0),
                           camera + "__camera_from_world_cv": np.zeros((len(ticks), 3, 4))})
        np.savez_compressed(request["observation_output"], **arrays)
        verdict = "success" if self.success else "fail"
        return {"status": "valid", "digest_match": self.match, "state_match": self.match,
                "verdict": {"hb_strict": verdict, "rt_native": verdict},
                "observation_ref": request["observation_output"], "fixture": True}


def make_attempt(root, name="failed", *, ticks=33, success=False, status="valid"):
    source = root / name
    source.mkdir()
    stream = source / "full_stream.npz"
    qpos = np.arange(ticks * 2, dtype=float).reshape(ticks, 2) / 100
    np.savez_compressed(stream, tick=np.arange(1, ticks + 1), qpos=qpos,
                        drive_pos=qpos + .01, qvel=qpos * 0, drive_vel=qpos * 0,
                        qf=qpos * 0, gripper_val=np.zeros((ticks, 2)))
    verdict = "success" if success else "fail"
    attempt = {"attempt_id": name, "status": status, "execution_status": status,
               "attempt_dir": str(source), "stream_ref": str(stream), "executed": True,
               "task": "fixture_task", "seed": 0, "success": success, "ticks": ticks,
               "state_digest": "sha256:synthetic-fixture", "state_values": [0.0],
               "program_privilege": "P2", "joint_legal": True,
               "verdict": {"hb_strict": verdict, "rt_native": verdict},
               "replay": {"status": "valid", "digest_match": True, "verdict_match": True},
               "outcome": "first_success" if success else "complete_fail"}
    (source / "attempt.json").write_text(json.dumps(attempt))
    return attempt


def run_media(executor, row, output):
    return asyncio.run(export_cell_media(executor, {"task": "fixture_task", "seed": 0}, row, output))


def test_one_pass_negative_episode_four_cameras_exact_tail_and_immutable_source(tmp_path):
    h5py = pytest.importorskip("h5py")
    executor = FixtureExecutor(tmp_path / "root")
    attempt = make_attempt(tmp_path)
    row = {"attempts": [attempt], "success": False}
    before = copy.deepcopy(row)
    source_bytes = (tmp_path / "failed/attempt.json").read_bytes()
    result = run_media(executor, row, tmp_path / "quality")
    assert result["status"] == "complete", result
    assert result["task_success"] is False
    assert row == before
    assert (tmp_path / "failed/attempt.json").read_bytes() == source_bytes
    assert len(executor.requests) == 1 and executor.closes == 1
    assert executor.starts[0]["replay_only"] is True
    request = executor.requests[0]
    assert request["observation_ticks"] == [1, 16, 31, 33]
    assert "video_output" not in request and "output" not in request
    assert request["sustain_checks"] == 50
    assert result["timeline"]["presentation_seconds"] == pytest.approx([0, .06, .12, .128])
    assert result["timeline"]["frame_duration_seconds"] == pytest.approx([.06, .06, .008, .004])
    assert result["timeline"]["duration_seconds"] == pytest.approx(.132)
    assert result["timeline"]["nominal_fps"] == pytest.approx(250 / 15)
    assert len(result["cameras"]) == 4
    assert result["hdf5_frame_ticks"] == [1, 16, 31]
    assert result["hdf5_excluded_frame_ticks"] == [33]
    with h5py.File(result["hdf5"]) as handle:
        assert handle["fede"].attrs["outcome"] == "complete_fail"
        assert len(handle["vision"]) == 4
        np.testing.assert_allclose(handle["state/arm_joint_states"], [[0, .01], [.3, .31]])
        np.testing.assert_allclose(handle["action/arm_joint_states"], [[.3, .31], [.6, .61]])
        assert handle["additional_info/frequency"][()] == pytest.approx(250 / 15)
    # Check the encoded container rather than only the declared timeline.
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        completed = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_frames", "-show_entries", "frame=pts_time,pkt_duration_time", "-of", "json",
            result["video"]], capture_output=True, text=True, check=True)
        frames = json.loads(completed.stdout)["frames"]
        assert [float(frame["pts_time"]) for frame in frames] == pytest.approx([0, .06, .12, .128])
        assert float(frames[-1]["pkt_duration_time"]) == pytest.approx(.004)


def test_select_first_success_and_recovery_full_stream_without_mutation(tmp_path):
    executor = FixtureExecutor(tmp_path / "root")
    executor.success = True
    failed = make_attempt(tmp_path, "failed", ticks=2)
    first = make_attempt(tmp_path, "recovery", ticks=2, success=True)
    first.update(attempt_kind="recovery", segments=[{"attempt_id": "parent", "tick0": 0, "tick1": 1},
                                                   {"attempt_id": "recovery", "tick0": 1, "tick1": 2}])
    later = make_attempt(tmp_path, "later", ticks=2, success=True)
    result = run_media(executor, {"attempts": [failed, first, later]}, tmp_path / "quality")
    assert result["status"] == "complete", result
    assert result["attempt_id"] == "recovery"
    assert executor.requests[0]["stream_ref"] == first["stream_ref"]
    metadata = json.loads((tmp_path / "quality/export_source/attempt.json").read_text())
    assert metadata["segments"] == first["segments"]


@pytest.mark.parametrize("status,executed", [("physics_invalid", True), ("valid", False), ("infra_error", True)])
def test_no_valid_physical_attempt_skips_without_worker(tmp_path, status, executed):
    executor = FixtureExecutor(tmp_path / "root")
    attempt = make_attempt(tmp_path, status=status)
    attempt["executed"] = executed
    result = run_media(executor, {"attempts": [attempt]}, tmp_path / "quality")
    assert result["status"] == "skipped"
    assert "no valid executed" in result["reason"]
    assert executor.requests == [] and executor.starts == []


def test_fresh_mismatch_preserves_failure_receipt_and_emits_no_dataset(tmp_path):
    executor = FixtureExecutor(tmp_path / "root", match=False)
    attempt = make_attempt(tmp_path)
    row = {"attempts": [attempt], "status": "valid"}
    before = copy.deepcopy(row)
    result = run_media(executor, row, tmp_path / "quality")
    assert result["status"] == "error"
    assert "verification" in result["reason"]
    assert result["hdf5"] is None and result["video"] is None
    assert not (tmp_path / "quality/episode.h5").exists()
    assert row == before and executor.closes == 1
    assert (tmp_path / "quality/replay.json").is_file()


def test_single_tick_preserves_video_and_reason_without_fake_transition(tmp_path):
    executor = FixtureExecutor(tmp_path / "root")
    result = run_media(executor, {"attempts": [make_attempt(tmp_path, ticks=1)]}, tmp_path / "quality")
    assert result["status"] == "partial", result
    assert result["video"] and result["hdf5"] is None
    assert result["timeline"]["duration_seconds"] == pytest.approx(.004)


def test_configured_timestep_and_short_episode_are_not_assumed_15_hz(tmp_path):
    executor = FixtureExecutor(tmp_path / "root", timestep=.002)
    result = run_media(executor, {"attempts": [make_attempt(tmp_path, ticks=2)]}, tmp_path / "quality")
    assert result["status"] == "complete", result
    assert result["timeline"]["duration_seconds"] == pytest.approx(.004)
    assert result["hdf5_loader"]["frequency"] == 500


def test_nonempty_output_is_not_overwritten(tmp_path):
    executor = FixtureExecutor(tmp_path / "root")
    output = tmp_path / "quality"
    output.mkdir()
    (output / "receipt.json").write_text("earlier evidence")
    with pytest.raises(FileExistsError):
        run_media(executor, {"attempts": []}, output)
    assert (output / "receipt.json").read_text() == "earlier evidence"
