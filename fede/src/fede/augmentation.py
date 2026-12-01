"""Deterministic Pass-B RGB augmentation isolated from simulation RNG/state."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def augment_frame(frame: np.ndarray, *, seed: int, episode_id: str, level: float = 0.05,
                  frame_index: int = 0, camera: str = "") -> tuple[np.ndarray, dict[str, Any]]:
    """Apply brightness/noise to uint8 RGB; preserve any alpha channel exactly."""
    source = np.asarray(frame)
    if source.dtype != np.uint8 or source.ndim != 3 or source.shape[-1] not in (3, 4):
        raise ValueError("frame must be uint8 HxWx3 or HxWx4")
    if not np.isfinite(level) or not 0 <= level <= 1:
        raise ValueError("level must be between 0 and 1")
    if not episode_id or frame_index < 0:
        raise ValueError("episode_id and a nonnegative frame_index are required")
    identity = {"schema": "fede.pass_b_augmentation.v1", "seed": int(seed),
                "episode_id": str(episode_id), "camera": str(camera), "frame_index": int(frame_index)}
    key = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(key).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    scale = float(rng.uniform(1 - level, 1 + level))
    offset = float(rng.uniform(-255 * level, 255 * level))
    rgb = source[:, :, :3].astype(np.float32)
    noise = rng.normal(0.0, 255 * level * 0.15, size=rgb.shape)
    result = source.copy()
    result[:, :, :3] = np.clip(rgb * scale + offset + noise, 0, 255).astype(np.uint8)
    return result, {**identity, "level": float(level), "scale": scale, "offset": offset,
                    "rng_key_sha256": "sha256:" + digest.hex()}


def augment_observations(source_npz: str | Path, output_npz: str | Path, *, seed: int,
                         episode_id: str, level: float = 0.05) -> dict[str, Any]:
    """Write a separate observation artifact; all non-RGB arrays stay identical.

    This is image-space brightness/noise, not scene texture/light replacement.
    It runs after replay and cannot consume the physics/planner random streams.
    """
    source, target = Path(source_npz), Path(output_npz)
    if source.resolve() == target.resolve() or target.exists():
        raise FileExistsError("augmentation output must be a new artifact: " + str(target))
    source_hash = _hash(source)
    with np.load(source, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    ticks = arrays.get("frame_tick")
    if ticks is None or ticks.ndim != 1 or ticks.dtype.kind not in "iu" or (np.diff(ticks) < 0).any():
        raise ValueError("observations require monotonically increasing integer frame_tick")
    keys = sorted(key for key in arrays if key.endswith("__rgb"))
    if not keys:
        raise ValueError("observations contain no RGB frames")
    receipts = []
    for key in keys:
        frames = arrays[key]
        if frames.ndim != 4 or len(frames) != len(ticks):
            raise ValueError("RGB frames must align with frame_tick")
        for index, frame in enumerate(frames):
            frames[index], receipt = augment_frame(frame, seed=seed, episode_id=episode_id,
                level=level, frame_index=index, camera=key.removesuffix("__rgb"))
            receipts.append({**receipt, "tick": int(ticks[index])})
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    return {"schema": "fede.pass_b_augmentation_bundle.v1", "source": str(source),
            "output": str(target), "source_sha256": source_hash, "output_sha256": _hash(target),
            "method": "image_space_brightness_noise", "physics_changed": False,
            "frame_count": len(ticks), "rgb_keys": keys, "frames": receipts}


__all__ = ["augment_frame", "augment_observations"]
