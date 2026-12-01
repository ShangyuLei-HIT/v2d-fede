"""Image API conversions must preserve SAM3.1's measured pixel geometry."""

import contextlib
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tools.fede.aspire_sam31_service import Sam31Backend


def test_normalized_xywh_is_converted_to_pixel_xyxy():
    backend = Sam31Backend.__new__(Sam31Backend)
    backend._run_prompt = lambda *a, **k: {
        "out_binary_masks": np.ones((1, 10, 20), dtype=bool),
        "out_boxes_xywh": np.array([[0.1, 0.2, 0.5, 0.4]]),
        "out_probs": np.array([0.9]),
    }
    result = backend.segment(Image.new("RGB", (200, 100)), "hammer")
    assert np.allclose(result[0]["box"], [20, 20, 120, 60])
    assert result[0]["mask"].shape == (100, 200)
    assert result[0]["score"] == 0.9


def test_empty_detection_remains_empty():
    backend = Sam31Backend.__new__(Sam31Backend)
    backend._run_prompt = lambda *a, **k: {"out_binary_masks": []}
    assert backend.segment(Image.new("RGB", (200, 100)), "hammer") == []


@pytest.mark.parametrize("prompt", [{"text": "hammer"}, {"point": [20, 10]}])
def test_single_image_uses_native_image_mode_and_closes(tmp_path, monkeypatch, prompt):
    requests = []
    state = {"cached_frame_outputs": {}}

    def handle(request):
        requests.append(request)
        if request["type"] == "start_session":
            path = Path(request["resource_path"])
            assert path.is_file() and path.suffix == ".png"
            return {"session_id": "test"}
        return {"outputs": {"out_binary_masks": []}}

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        autocast=lambda **kwargs: contextlib.nullcontext(), bfloat16="bf16"))
    backend = Sam31Backend.__new__(Sam31Backend)
    backend.tempfile, backend.frame_root = tempfile, tmp_path
    backend.predictor = SimpleNamespace(
        handle_request=handle, _get_session=lambda session: {"state": state})
    backend._run_prompt(Image.new("RGB", (200, 100)), **prompt)
    assert requests[-1] == {"type": "close_session", "session_id": "test"}
    if "point" in prompt:
        assert requests[1]["points"] == [[.1, .1]]
        assert state["cached_frame_outputs"] == {0: {}}
    else:
        assert requests[1]["text"] == "hammer"
        assert state["cached_frame_outputs"] == {}


def test_first_point_prompt_preserves_computed_mask(tmp_path, monkeypatch):
    state = {"cached_frame_outputs": {}}
    mask = np.ones((1, 10, 20), dtype=bool)

    def handle(request):
        if request["type"] == "start_session":
            return {"session_id": "test"}
        if request["type"] == "add_prompt":
            # The pinned upstream merge discards even a valid refined mask
            # when the frame is absent from cached_frame_outputs.
            if 0 not in state["cached_frame_outputs"]:
                return {"outputs": {"out_binary_masks": []}}
            return {"outputs": {"out_binary_masks": mask, "out_probs": [1.0]}}
        return {}

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        autocast=lambda **kwargs: contextlib.nullcontext(), bfloat16="bf16"))
    backend = Sam31Backend.__new__(Sam31Backend)
    backend.tempfile, backend.frame_root = tempfile, tmp_path
    backend.predictor = SimpleNamespace(
        handle_request=handle, _get_session=lambda session: {"state": state})
    results = backend.segment_point(Image.new("RGB", (20, 10)), [10, 5])
    assert len(results) == 1
    np.testing.assert_array_equal(results[0][0], mask[0])


def test_point_prompt_keeps_existing_frame_masks(tmp_path, monkeypatch):
    existing = {7: np.ones((1, 10, 20), dtype=bool)}
    state = {"cached_frame_outputs": {0: existing}}

    def handle(request):
        if request["type"] == "start_session":
            return {"session_id": "test"}
        return {"outputs": {"out_binary_masks": []}}

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        autocast=lambda **kwargs: contextlib.nullcontext(), bfloat16="bf16"))
    backend = Sam31Backend.__new__(Sam31Backend)
    backend.tempfile, backend.frame_root = tempfile, tmp_path
    backend.predictor = SimpleNamespace(
        handle_request=handle, _get_session=lambda session: {"state": state})
    backend._run_prompt(Image.new("RGB", (20, 10)), point=[10, 5])
    assert state["cached_frame_outputs"][0] is existing


def test_prompt_failure_still_closes_session(tmp_path, monkeypatch):
    requests = []

    def handle(request):
        requests.append(request)
        if request["type"] == "start_session":
            return {"session_id": "test"}
        if request["type"] == "add_prompt":
            raise RuntimeError("predictor failed")
        return {}

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        autocast=lambda **kwargs: contextlib.nullcontext(), bfloat16="bf16"))
    backend = Sam31Backend.__new__(Sam31Backend)
    backend.tempfile, backend.frame_root = tempfile, tmp_path
    backend.predictor = SimpleNamespace(handle_request=handle)
    with pytest.raises(RuntimeError, match="predictor failed"):
        backend._run_prompt(Image.new("RGB", (200, 100)), text="hammer")
    assert requests[-1]["type"] == "close_session"
