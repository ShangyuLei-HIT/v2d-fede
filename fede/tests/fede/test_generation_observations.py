from __future__ import annotations

import base64
import hashlib
import io
import json

import numpy as np
import pytest
from PIL import Image

from fede.generation.observations import frame_refs, image_blocks


def _observation(path):
    rgb = np.zeros((7, 1000, 800, 4), dtype=np.uint8)
    rgb[..., 0] = np.arange(7, dtype=np.uint8)[:, None, None] * 20
    rgb[..., 3] = 128
    # Object arrays cannot be loaded with allow_pickle=False. Their presence
    # proves that image extraction does not materialize private/depth arrays.
    np.savez(path, head_camera__rgb=rgb, frame_tick=np.arange(7) * 12,
             head_camera__depth=np.array([{"secret": "grader_hidden_state"}], dtype=object),
             actor_world_pose=np.array([{"secret": "privileged_actor_pose"}], dtype=object))
    return path


@pytest.mark.parametrize("provider", ["openai-compatible", "anthropic"])
def test_f1_messages_contain_only_bounded_rgb_pngs(tmp_path, provider):
    path = _observation(tmp_path / "observation.npz")
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    refs = frame_refs(path)
    assert [r["frame_index"] for r in refs] == [0, 3, 6]
    assert [r["tick"] for r in refs] == [0, 36, 72]
    blocks = image_blocks(refs * 3, provider, max_frames=2)
    assert len(blocks) == 2
    payload = json.dumps(blocks)
    assert all(value not in payload for value in
               (str(path), "grader_hidden_state", "actor_world_pose", "depth", "tick"))
    for block, red in zip(blocks, (0, 60), strict=True):
        if provider == "anthropic":
            assert block["type"] == "image"
            assert block["source"]["type"] == "base64"
            assert block["source"]["media_type"] == "image/png"
            encoded = block["source"]["data"]
        else:
            assert block["type"] == "image_url"
            assert block["image_url"]["detail"] == "low"
            mime, encoded = block["image_url"]["url"].split(",", 1)
            assert mime == "data:image/png;base64"
        image = Image.open(io.BytesIO(base64.b64decode(encoded)))
        assert image.format == "PNG" and image.mode == "RGB"
        assert max(image.size) == 768
        assert image.getpixel((0, 0)) == (red, 0, 0)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_f1_rejects_missing_or_non_rgb_evidence_and_unsupported_provider(tmp_path):
    path = _observation(tmp_path / "observation.npz")
    refs = frame_refs(path)
    with pytest.raises(ValueError, match="image-capable"):
        image_blocks(refs, "text-only")
    with pytest.raises(ValueError, match="absent"):
        frame_refs(path, camera="missing_camera")
    with pytest.raises(ValueError, match="explicit observation_ref"):
        image_blocks([{}], "openai-compatible")
    bad = tmp_path / "bad.npz"
    np.savez(bad, head_camera__rgb=np.ones((1, 2, 2, 3), dtype=np.float32), frame_tick=[0])
    with pytest.raises(ValueError, match="uint8 RGB"):
        image_blocks(frame_refs(bad), "anthropic")
    assert image_blocks([], "openai-compatible") == []
