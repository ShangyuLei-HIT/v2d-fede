"""Independent, recorded random streams for procedural scene candidates.

The v2 seed material includes the scene seed.  This module never reads clocks,
process IDs or Python's salted ``hash``.  Entropy is obtained only when a caller
explicitly requests a new root seed; it must persist that seed before sampling.
"""

from __future__ import annotations

import hashlib
import random as _random
import secrets
from typing import Any

from fede.eal.schema import canonical_bytes

SEED_POLICY_VERSION = "seed_policy_v2"
RNG_ALGORITHM = "python.random.MT19937"
RNG_VERSION = "3"
STREAM_NAMES = (
    "layout", "fixture_geometry", "inventory", "distractors", "appearance",
    "lighting", "robot_initial", "dynamics", "sensor",
)


def validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ValueError("episode seed must be an unsigned 64-bit integer")
    return seed


def new_episode_seed() -> int:
    """Return system entropy; the request lifecycle persists it immediately."""
    return secrets.randbits(64)


def derive_stream_seed(
    *, task: str, embodiment: str, split: str, episode_seed: int,
    repetition: int = 0, candidate_index: int = 0, stream_name: str,
    namespace: str = "fede.eal.procedural_scene",
) -> int:
    validate_seed(episode_seed)
    for name, value in (("repetition", repetition), ("candidate_index", candidate_index)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    for name, value in (("task", task), ("embodiment", embodiment), ("split", split),
                        ("namespace", namespace)):
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a nonempty string")
    if stream_name not in STREAM_NAMES:
        raise ValueError(f"unknown scene random stream: {stream_name!r}")
    material = {
        "seed_policy_version": SEED_POLICY_VERSION, "namespace": namespace,
        "task": task, "embodiment": embodiment, "split": split,
        "episode_seed": episode_seed, "repetition": repetition,
        "candidate_index": candidate_index, "stream_name": stream_name,
    }
    return int.from_bytes(hashlib.sha256(canonical_bytes(material)).digest()[:8], "big")


def seed32(seed: int) -> int:
    """Explicit SHA-256 mapping for APIs which require uint32, never truncation."""
    validate_seed(seed)
    value = {"mapping": "fede.eal.uint64_to_uint32.sha256.v1", "seed": seed}
    return int.from_bytes(hashlib.sha256(canonical_bytes(value)).digest()[:4], "big")


def named_streams(**identity: Any) -> dict[str, dict[str, Any]]:
    """Return the complete sampling receipt, including disabled reserved streams."""
    return {
        name: {"seed": derive_stream_seed(**identity, stream_name=name),
               "algorithm": RNG_ALGORITHM, "version": RNG_VERSION,
               "enabled": name not in {"dynamics", "sensor"}}
        for name in STREAM_NAMES
    }


class NamedStreams:
    """One independent RNG per stream; sampling order cannot couple streams."""

    def __init__(self, **identity: Any):
        self.receipt = named_streams(**identity)
        self._rngs = {name: _random.Random(row["seed"]) for name, row in self.receipt.items()}

    def rng(self, name: str) -> _random.Random:
        if name not in self._rngs:
            raise ValueError(f"unknown scene random stream: {name!r}")
        return self._rngs[name]
