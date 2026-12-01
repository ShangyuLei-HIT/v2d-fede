"""Capture metadata and worker environment must describe the same readbacks."""
import json

import pytest

from fede.eal.native_visual_capture import ENVIRONMENT_VARIABLE
from fede.eal.scenes import native


@pytest.mark.parametrize("period", [None, .04])
def test_visual_capture_is_explicitly_frozen_and_ambient_env_cannot_enable_it(tmp_path, monkeypatch, period):
    monkeypatch.setenv(ENVIRONMENT_VARIABLE, ".08")
    monkeypatch.setattr(native, "load_scene", lambda path: {"task": {"id": "logistics_sorting"}})
    monkeypatch.setattr(native, "source_versions", lambda *args: {})
    captured = {}

    def failed_worker(command, *, output, env, **kwargs):
        captured.update(env)
        return 7, False

    monkeypatch.setattr(native, "supervise_process", failed_worker)
    native.run_native_attempt(tmp_path / "scene.json", tmp_path / "output",
        native_visual_capture={"period_s": period} if period is not None else None)
    request = json.loads((tmp_path / "output/native_request.json").read_text())
    if period is None:
        assert request["native_visual_capture"]["period_s"] is None
        assert ENVIRONMENT_VARIABLE not in captured
    else:
        profile = request["native_visual_capture"]
        assert profile["period_s"] == period
        assert profile["source_sha256"].startswith("sha256:")
        assert float(captured[ENVIRONMENT_VARIABLE]) == period


@pytest.mark.parametrize("value", [{}, {"period_s": .04, "arbitrary": True}, ".04"])
def test_malformed_capture_profile_fails_before_worker_launch(tmp_path, value):
    with pytest.raises(ValueError, match="frozen period_s"):
        native.run_native_attempt(tmp_path / "scene.json", tmp_path / "output", native_visual_capture=value)
    assert not (tmp_path / "output").exists()
