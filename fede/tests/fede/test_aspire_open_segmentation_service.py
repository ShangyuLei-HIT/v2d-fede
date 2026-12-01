"""HTTP compatibility and immutable official-weight checks for the open backend."""

import base64
import io
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from tools.fede.aspire_open_segmentation_service import (
    DETECTOR_REPOSITORY,
    DETECTOR_REVISION,
    SAM2_COMMIT,
    SEGMENTER_REPOSITORY,
    SEGMENTER_REVISION,
    create_app,
    encode_point_results,
    encode_text_results,
    model_identity,
    sha256,
    verify_manifest,
)


def test_text_and_point_bytes_preserve_score_mask_correspondence():
    low, high = np.eye(3, dtype=bool), np.ones((3, 3), dtype=bool)
    result = encode_text_results([low, high], [[0, 0, 2, 2], [0, 0, 3, 3]],
                                 [0.1, 0.9], "hammer handle")
    assert [entry["score"] for entry in result["results"]] == [0.9, 0.1]
    for entry, expected in zip(result["results"], [high, low], strict=True):
        actual = np.frombuffer(base64.b64decode(entry["mask_base64"]), dtype=np.uint8)
        assert np.array_equal(actual.reshape(entry["shape"]), expected)
        assert entry["label"] == "hammer handle"
    point = encode_point_results([low, high], [0.1, 0.9])
    masks = np.frombuffer(base64.b64decode(point["masks_base64"]), dtype=point["masks_dtype"])
    assert np.array_equal(masks.reshape(point["masks_shape"]), [high, low])
    assert point["scores"] == [0.9, 0.1]
    assert encode_text_results([], [], [], "absent") == {"results": []}
    assert encode_point_results([], []) == {
        "scores": [], "masks_base64": "", "masks_shape": [0, 0, 0], "masks_dtype": "float32"}


@pytest.fixture
def image_base64():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6), "red").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    backend = SimpleNamespace(segment=lambda image, text: {"results": []},
                              segment_point=lambda image, coords: encode_point_results(
                                  np.ones((3, image.height, image.width)), [0.3, 0.9, 0.5]))
    identity = {"backend": "groundingdino-sam2.1", "fully_loaded": True}
    with TestClient(create_app(backend, identity)) as session:
        yield session, backend, identity


def test_http_contract_and_empty_detection_are_successful_responses(client, image_base64):
    session, _, identity = client
    assert session.get("/metadata").json() == identity
    response = session.post("/segment", json={"image_base64": image_base64, "text_prompt": "hammer"})
    assert response.status_code == 200 and response.json() == {"results": []}
    response = session.post("/segment_point", json={"image_base64": image_base64, "point_coords": [2, 3]})
    assert response.status_code == 200
    result = response.json()
    assert result["scores"] == [0.9, 0.5, 0.3]
    assert result["masks_shape"] == [3, 6, 8]
    assert set(result) == {"scores", "masks_base64", "masks_shape", "masks_dtype"}


def test_http_client_input_and_model_failures_remain_distinct(client, image_base64):
    session, backend, identity = client
    assert session.post("/segment", json={"image_base64": "bad", "text_prompt": "x"}).status_code == 400
    assert session.post("/segment", json={"image_base64": image_base64}).status_code == 422
    assert session.post("/segment_point", json={
        "image_base64": image_base64, "point_coords": [99, 3]}).status_code == 422
    identity["fully_loaded"] = False
    request = {"image_base64": image_base64, "text_prompt": "hammer"}
    assert session.post("/segment", json=request).status_code == 503
    identity["fully_loaded"] = True

    def fail(*args):
        raise RuntimeError("synthetic inference failure")

    backend.segment = fail
    assert session.post("/segment", json=request).status_code == 500


def test_shared_predictor_requests_are_serialized(client, image_base64):
    import time

    session, backend, _ = client
    active, maximum = 0, 0

    def predict(*args):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        time.sleep(0.02)
        active -= 1
        return {"results": []}

    backend.segment = predict
    with ThreadPoolExecutor(max_workers=3) as workers:
        responses = list(workers.map(lambda _: session.post(
            "/segment", json={"image_base64": image_base64, "text_prompt": "hammer"}), range(3)))
    assert all(response.status_code == 200 for response in responses)
    assert maximum == 1


def test_manifest_checks_pins_and_all_loaded_files(tmp_path, monkeypatch):
    config, checkpoint = tmp_path / "config.json", tmp_path / "sam2.pt"
    config.write_text("{}")
    checkpoint.write_bytes(b"checkpoint")

    def entry(path):
        return {"path": str(path), "sha256": sha256(path), "size_bytes": path.stat().st_size}

    manifest = {
        "detector": {"repository": DETECTOR_REPOSITORY, "revision": DETECTOR_REVISION,
                     "license": "Apache-2.0", "directory": str(tmp_path), "files": [entry(config)]},
        "segmenter": {"repository": SEGMENTER_REPOSITORY, "revision": SEGMENTER_REVISION,
                      "license": "Apache-2.0", "files": [entry(checkpoint)],
                      "source_root": str(tmp_path), "source_commit": SAM2_COMMIT,
                      "checkpoint_path": str(checkpoint)},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr("tools.fede.aspire_open_segmentation_service.subprocess.check_output",
                        lambda args, **kwargs: SAM2_COMMIT if "rev-parse" in args else "")
    assert verify_manifest(path) == manifest
    identity = model_identity(manifest, sha256(path), {"box_threshold": 0.25})
    assert identity["checkpoint_sha256"] == sha256(path) and not identity["fully_loaded"]
    checkpoint.write_bytes(b"different")
    with pytest.raises(ValueError, match="integrity"):
        verify_manifest(path)
    manifest["segmenter"]["revision"] = "unreviewed"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        verify_manifest(path)
