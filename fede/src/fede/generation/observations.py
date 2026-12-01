"""Bounded P0 RGB attachments for recovery; no depth or world state is sent."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image


def image_blocks(refs, provider, *, max_frames=3):
    refs = list(refs or [])[:max_frames]
    if not refs:
        return []
    provider = str(provider).replace("_", "-")
    if provider not in {"openai-compatible", "anthropic"}:
        raise ValueError("F1 images require an image-capable HTTP provider")
    blocks = []
    for ref in refs:
        if not isinstance(ref, dict) or not ref.get("observation_ref"):
            raise ValueError("F1 requires explicit observation_ref and frame index")
        with np.load(Path(ref["observation_ref"]), allow_pickle=False) as data:
            key = str(ref.get("camera", "head_camera")) + "__rgb"
            rgb = data[key][int(ref["frame_index"])]
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] not in (3, 4):
                raise ValueError("F1 frame is not uint8 RGB")
            frame = Image.fromarray(rgb[:, :, :3])
        frame.thumbnail((768, 768))
        buffer = io.BytesIO()
        frame.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        if provider == "anthropic":
            blocks.append({"type": "image", "source": {"type": "base64",
                           "media_type": "image/png", "data": encoded}})
        else:
            blocks.append({"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + encoded, "detail": "low"}})
    return blocks


def frame_refs(observation_ref, *, camera="head_camera", max_frames=3):
    with np.load(observation_ref, allow_pickle=False) as data:
        if camera + "__rgb" not in data:
            raise ValueError("requested F1 camera is absent")
        ticks = data["frame_tick"]
        indices = np.linspace(0, len(ticks) - 1, min(len(ticks), max_frames), dtype=int)
        return [{"observation_ref": str(observation_ref), "camera": camera,
                 "frame_index": int(index), "tick": int(ticks[index])} for index in indices]
