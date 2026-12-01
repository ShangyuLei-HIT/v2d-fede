"""Exercise complete bundle serialization without launching an expensive Kit job."""
from types import SimpleNamespace

import pytest

from fede.eal.adapters.fake import FakeAdapter
from fede.eal.validate import ValidationError, validate_manifest
from tools.run_tote_exchange_eal import save_episode


def test_tote_bundle_seals_unqualified_determinism_and_excludes_diagnostics(tmp_path):
    adapter = FakeAdapter(seed=5)
    adapter.start_episode({"episode_id": "serialization_test"})
    result = adapter.run_attempt({"attempt_id": "attempt_000"})
    result["judgement"] = {"task_success": False, "conditions": {}, "evidence_errors": []}
    result["native_execution"] = {"executed": False, "scope": "unit_test_stub"}
    backend = SimpleNamespace(episode={"episode_id": "serialization_test"}, spec={},
        simulator_version="6.0.1-rc.7+test.build",
        manifest={"variant": "base"}, stage_hash="0" * 64, frames=[],
        terminal=SimpleNamespace(evidence=[], receipts=[], registration_snapshot=list))
    output = tmp_path / "bundle"
    receipt = save_episode(output, backend, result, {"id": "unit_test", "usd_sha256": "0" * 64}, diagnostic=True)
    assert receipt["integrity"]["status"] == "valid"
    assert validate_manifest(output)["status"] == "valid"
    import json
    manifest = json.loads(next(output.rglob("attempt.json")).read_text())
    assert manifest["valid_for_metrics"] is False
    assert manifest["validity_reason"] == "control_diagnostic_not_task_evaluation"
    run = json.loads((output / "run_manifest.json").read_text())
    assert run["engine"]["version"] == "6.0.1-rc.7+test.build"
    assert run["engine"]["integration_version"] == "native_tote_v1"


def test_runtime_version_uses_active_distribution_version_file(tmp_path, monkeypatch):
    from tools.run_tote_exchange_eal import runtime_version
    (tmp_path / "VERSION").write_text("6.0.1-rc.7+release.42383.32955d8d.gl\n")
    monkeypatch.setenv("ISAAC_PATH", str(tmp_path))
    assert runtime_version() == "6.0.1-rc.7+release.42383.32955d8d.gl"


def test_actual_depth_pixels_and_delivery_calibration_are_sealed_with_the_rgb_frame(tmp_path):
    import json

    import numpy as np

    from fede.eal.tote_rgbd import head_camera_calibration

    adapter = FakeAdapter(seed=5)
    adapter.start_episode({"episode_id": "rgbd_serialization_test"})
    result = adapter.run_attempt({"attempt_id": "attempt_000"})
    result["judgement"] = {"task_success": False, "conditions": {}, "evidence_errors": []}
    result["native_execution"] = {"executed": False, "scope": "unit_test_stub"}
    actor = result["observations"][0]["robot_observable"]
    actor["ego_image"] = {"ref": "media/ego/frame.png"}
    actor["ego_depth"] = {"ref": "media/depth/frame.npy", "depth_model": "distance_to_image_plane"}
    actor["camera_calibration"] = head_camera_calibration(np.eye(4), width=3, height=2,
        focal_length=18., horizontal_aperture=20., vertical_aperture=12.)
    depth = np.array([[.5, np.inf, .7], [1.1, 0., .9]], dtype=np.float32)
    backend = SimpleNamespace(episode={"episode_id": "rgbd_serialization_test"}, spec={},
        manifest={"variant": "base"}, stage_hash="0" * 64,
        frames=[("media/ego/frame.png", np.zeros((2, 3, 3), dtype=np.uint8))],
        depth_frames=[("media/depth/frame.npy", depth)],
        terminal=SimpleNamespace(evidence=[], receipts=[], registration_snapshot=list))
    output = tmp_path / "bundle"
    receipt = save_episode(output, backend, result, {"id": "unit_test", "usd_sha256": "0" * 64}, diagnostic=True)
    assert receipt["integrity"]["status"] == "valid"
    saved = next(output.rglob("frame.npy"))
    np.testing.assert_array_equal(np.load(saved, allow_pickle=False), depth)
    delivery = json.loads(next(output.rglob("ego_periodic.jsonl")).read_text().splitlines()[0])
    assert delivery["depth"] == actor["ego_depth"]
    assert delivery["calibration"] == actor["camera_calibration"]
    saved.write_bytes(b"altered")
    with pytest.raises(ValidationError, match="hash mismatch"):
        validate_manifest(output)
