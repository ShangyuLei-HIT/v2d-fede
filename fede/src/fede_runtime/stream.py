"""Native action stream storage and replay digests."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .ids import sha256_bytes

FIELDS = (
    "tick",
    "seg",
    "drive_pos",
    "drive_vel",
    "qf",
    "qpos",
    "qvel",
    "gripper_val",
    "api_call_id",
    "block_idx",
)


def _as_array(value: Any, *, dtype: Any | None = None) -> np.ndarray:
    return np.asarray(value if value is not None else [], dtype=dtype)


class NativeActionStream:
    """In-memory stream builder with one row per physics tick."""

    def __init__(self, joint_names: Iterable[str] = (), articulation_names: Iterable[str] = ()):
        self.joint_names = tuple(joint_names)
        self.articulation_names = tuple(articulation_names)
        self._rows: list[dict[str, Any]] = []

    def append(
        self,
        *,
        tick: int,
        drive_pos: Any,
        drive_vel: Any,
        qf: Any,
        qpos: Any,
        qvel: Any,
        gripper_val: Any = None,
        seg: int = 0,
        api_call_id: str = "",
        block_idx: int = -1,
    ) -> None:
        self._rows.append(
            {
                "tick": int(tick),
                "seg": int(seg),
                "drive_pos": np.asarray(drive_pos, dtype=np.float64).copy(),
                "drive_vel": np.asarray(drive_vel, dtype=np.float64).copy(),
                "qf": np.asarray(qf, dtype=np.float64).copy(),
                "qpos": np.asarray(qpos, dtype=np.float64).copy(),
                "qvel": np.asarray(qvel, dtype=np.float64).copy(),
                "gripper_val": np.asarray(
                    gripper_val if gripper_val is not None else [], dtype=np.float64
                ).copy(),
                "api_call_id": str(api_call_id),
                "block_idx": int(block_idx),
            }
        )

    def __len__(self) -> int:
        return len(self._rows)

    def to_arrays(self) -> dict[str, np.ndarray | str]:
        if not self._rows:
            return {
                "tick": np.empty(0, dtype=np.int64),
                "seg": np.empty(0, dtype=np.uint8),
                "drive_pos": np.empty((0, 0), dtype=np.float64),
                "drive_vel": np.empty((0, 0), dtype=np.float64),
                "qf": np.empty((0, 0), dtype=np.float64),
                "qpos": np.empty((0, 0), dtype=np.float64),
                "qvel": np.empty((0, 0), dtype=np.float64),
                "gripper_val": np.empty((0, 0), dtype=np.float64),
                "api_call_id": np.empty(0, dtype="U1"),
                "block_idx": np.empty(0, dtype=np.int64),
                "joint_names": json.dumps(self.joint_names),
                "articulation_names": json.dumps(self.articulation_names),
            }
        result: dict[str, np.ndarray | str] = {}
        for field in FIELDS:
            values = [row[field] for row in self._rows]
            if field == "tick":
                result[field] = np.asarray(values, dtype=np.int64)
            elif field == "seg":
                result[field] = np.asarray(values, dtype=np.uint8)
            elif field == "api_call_id":
                result[field] = np.asarray(values, dtype="U128")
            elif field == "block_idx":
                result[field] = np.asarray(values, dtype=np.int64)
            else:
                result[field] = np.asarray(values, dtype=np.float64)
        result["joint_names"] = json.dumps(self.joint_names, ensure_ascii=False)
        result["articulation_names"] = json.dumps(self.articulation_names, ensure_ascii=False)
        return result

    def digest(self) -> str:
        return stream_digest(self.to_arrays())

    def write(self, path: str | Path) -> str:
        return write_stream(path, self.to_arrays())


def stream_digest(stream: Mapping[str, Any]) -> str:
    """Return a stable digest over all stream fields (keys are sorted)."""

    pieces: list[bytes] = []
    for key in sorted(stream):
        value = stream[key]
        if key in ("joint_names", "articulation_names") and not isinstance(value, str):
            # read_stream exposes metadata as tuples while write_stream gets
            # JSON strings; normalize both representations before hashing.
            value = json.dumps(tuple(value), ensure_ascii=False)
        if isinstance(value, str):
            raw = value.encode("utf-8")
            shape = b"str"
            dtype = b"str"
        else:
            array = np.asarray(value)
            raw = np.ascontiguousarray(array).tobytes()
            shape = repr(array.shape).encode("ascii")
            dtype = str(array.dtype).encode("ascii")
        pieces.extend([key.encode("utf-8"), b"\0", dtype, b"\0", shape, b"\0", raw, b"\0"])
    return sha256_bytes(b"".join(pieces))


def write_stream(path: str | Path, stream: Mapping[str, Any] | NativeActionStream) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays = stream.to_arrays() if isinstance(stream, NativeActionStream) else dict(stream)
    # Metadata is stored as Unicode scalar arrays, avoiding object arrays and
    # keeping allow_pickle=False safe on every NumPy version.
    payload: dict[str, Any] = {}
    for key, value in arrays.items():
        payload[key] = np.asarray(value)
    np.savez_compressed(target, **payload)
    return stream_digest(arrays)


def read_stream(path: str | Path) -> dict[str, Any]:
    """Read a stream without allowing object deserialization."""

    result: dict[str, Any] = {}
    with np.load(Path(path), allow_pickle=False) as archive:
        for key in archive.files:
            value = archive[key]
            if key in ("joint_names", "articulation_names"):
                raw = value.item() if value.ndim == 0 else str(value[0])
                try:
                    result[key] = tuple(json.loads(raw))
                except (TypeError, ValueError, json.JSONDecodeError):
                    result[key] = raw
            else:
                result[key] = value.copy()
    return result


def replay_prefix(stream: Mapping[str, Any], until_tick: int) -> dict[str, Any]:
    """Return a copy containing rows with ``tick < until_tick``."""

    ticks = np.asarray(stream.get("tick", []))
    mask = ticks < int(until_tick)
    result: dict[str, Any] = {}
    for key, value in stream.items():
        if isinstance(value, str) or key in ("joint_names", "articulation_names"):
            result[key] = value
        else:
            result[key] = np.asarray(value)[mask]
    return result


# Explicit names used by worker adapters.
save_stream = write_stream
load_stream = read_stream
