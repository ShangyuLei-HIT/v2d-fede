"""Read, validate and export V2D-Ego trajectory bundles.

A bundle is a single ``result.npz`` file. Every transform maps a local frame to
the world frame (or the camera frame, for the ``*_to_camera_transform`` copies)
and is stored as a row-major 4x4 homogeneous matrix with a last row of
``[0, 0, 0, 1]``.

The keys below are the ones the pipeline writes today; unknown keys are kept in
``ResultBundle.arrays`` and optional keys may be absent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

#: Transforms that must be proper rigid motions (rotation + translation).
RIGID_KEYS = (
    "camera_to_world_transform",
    "object_to_world_transform",
    "object_to_camera_transform",
    "hand_left_wrist_to_world_transform",
    "hand_left_wrist_to_camera_transform",
    "hand_right_wrist_to_world_transform",
    "hand_right_wrist_to_camera_transform",
    "gravity_alignment_transform",
)

#: Per-frame validity masks.
VALID_KEYS = (
    "camera_is_valid",
    "object_is_valid",
    "hand_left_is_valid",
    "hand_right_is_valid",
)

#: Entities exported to the long-format CSV, in output order.
CSV_ENTITIES = ("camera", "object", "left_wrist", "right_wrist")

_CSV_TRANSFORM_KEYS = {
    "camera": "camera_to_world_transform",
    "object": "object_to_world_transform",
    "left_wrist": "hand_left_wrist_to_world_transform",
    "right_wrist": "hand_right_wrist_to_world_transform",
}


@dataclass
class ResultBundle:
    """A loaded ``result.npz``.

    Attributes
    ----------
    arrays:
        Every array in the archive, keyed by name.
    source:
        Path the bundle was loaded from, for error messages.
    """

    arrays: Dict[str, np.ndarray]
    source: Optional[str] = None

    # -- construction ----------------------------------------------------
    @classmethod
    def load(cls, path: str) -> "ResultBundle":
        with np.load(path, allow_pickle=False) as npz:
            arrays = {key: npz[key] for key in npz.files}
        return cls(arrays=arrays, source=str(path))

    @classmethod
    def from_arrays(cls, **kwargs: np.ndarray) -> "ResultBundle":
        return cls(arrays=dict(kwargs))

    # -- access ----------------------------------------------------------
    def get(self, key: str) -> Optional[np.ndarray]:
        return self.arrays.get(key)

    def require(self, key: str) -> np.ndarray:
        try:
            return self.arrays[key]
        except KeyError:
            raise KeyError(
                f"bundle is missing {key!r}"
                + (f" (source: {self.source})" if self.source else "")
            ) from None

    @property
    def frames(self) -> Optional[int]:
        """Number of frames, taken from the camera transform when present."""
        for key in ("camera_to_world_transform", "object_to_world_transform"):
            value = self.arrays.get(key)
            if value is not None and value.ndim == 3:
                return int(value.shape[0])
        return None

    def transforms(self) -> Iterator[tuple]:
        """Yield ``(entity, key, matrices)`` for every entity transform."""
        for entity in CSV_ENTITIES:
            key = _CSV_TRANSFORM_KEYS[entity]
            matrices = self.arrays.get(key)
            if matrices is not None:
                yield entity, key, matrices

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"ResultBundle(frames={self.frames}, keys={len(self.arrays)})"


# -- checks ---------------------------------------------------------------
def rigid_errors(matrices: np.ndarray, atol: float = 1e-4) -> Dict[str, float]:
    """Return the worst rigid-motion violation of a stack of 4x4 matrices.

    The checks are:

    ``rotation_error``
        ``max |R Rᵀ - I|`` over the rotation block.
    ``det_error``
        ``max |det(R) - 1|``.
    ``bottom_row_error``
        ``max |M[3] - [0, 0, 0, 1]|``.
    """
    stacked = np.asarray(matrices, dtype=np.float64)
    if stacked.ndim != 3 or stacked.shape[-2:] != (4, 4):
        raise ValueError(f"expected (N, 4, 4) matrices, got {stacked.shape}")

    rotation = stacked[:, :3, :3]
    identity = np.eye(3)
    rotation_error = float(np.max(np.abs(rotation @ np.transpose(rotation, (0, 2, 1)) - identity)))
    det_error = float(np.max(np.abs(np.linalg.det(rotation) - 1.0)))
    bottom = np.broadcast_to(np.array([0.0, 0.0, 0.0, 1.0]), stacked[:, 3, :].shape)
    bottom_row_error = float(np.max(np.abs(stacked[:, 3, :] - bottom)))

    return {
        "rotation_error": rotation_error,
        "det_error": det_error,
        "bottom_row_error": bottom_row_error,
        "passed": bool(
            rotation_error <= atol and det_error <= atol and bottom_row_error <= atol
        ),
    }


def validate(bundle: ResultBundle, atol: float = 1e-4) -> Dict[str, Any]:
    """Check the invariants a bundle is supposed to satisfy.

    Returns a JSON-serialisable report. ``report["passed"]`` is true only when
    no failure was recorded.
    """
    failures: List[str] = []
    report: Dict[str, Any] = {"source": bundle.source, "failures": failures}

    frames = bundle.frames
    report["frames"] = frames
    if frames is None:
        failures.append("no camera_to_world_transform or object_to_world_transform")
        report["passed"] = False
        return report
    if frames == 0:
        failures.append("bundle has zero frames")

    # frame counts must agree across every per-frame array
    for key, value in bundle.arrays.items():
        if value.ndim < 1 or not key.endswith(
            ("_transform", "_is_valid", "_pose", "_scale", "_in_camera")
        ):
            continue
        if value.ndim == 2 and value.shape == (4, 4):
            # a single global transform (e.g. gravity alignment), not per-frame
            continue
        if value.shape[0] not in (frames, 1):
            failures.append(f"{key} has {value.shape[0]} frames, expected {frames}")

    # rigid motion of every transform stack
    rigid: Dict[str, Dict[str, float]] = {}
    for key in RIGID_KEYS:
        matrices = bundle.arrays.get(key)
        if matrices is None or matrices.ndim != 3:
            continue
        errors = rigid_errors(matrices, atol=atol)
        rigid[key] = errors
        if not errors["passed"]:
            failures.append(
                f"{key} is not a rigid transform "
                f"(rotation={errors['rotation_error']:.3e}, "
                f"det={errors['det_error']:.3e}, "
                f"bottom_row={errors['bottom_row_error']:.3e})"
            )
    report["rigid"] = rigid

    # validity masks
    valid: Dict[str, float] = {}
    for key in VALID_KEYS:
        mask = bundle.arrays.get(key)
        if mask is None:
            continue
        if mask.shape[0] != frames:
            failures.append(f"{key} has {mask.shape[0]} entries, expected {frames}")
            continue
        ratio = float(np.count_nonzero(mask)) / frames
        valid[key] = ratio
        if ratio <= 0.0:
            failures.append(f"{key} marks every frame invalid")
    report["valid_ratio"] = valid

    report["passed"] = not failures
    return report


# -- export ---------------------------------------------------------------
def to_records(bundle: ResultBundle, only_valid: bool = False) -> List[Dict[str, Any]]:
    """Flatten the bundle into long-format records.

    One record per (entity, frame). Quaternions are ``w, x, y, z``.
    """
    records: List[Dict[str, Any]] = []
    frames = bundle.frames
    if frames is None:
        return records

    for entity, _key, matrices in bundle.transforms():
        array = np.asarray(matrices, dtype=np.float64)
        mask = bundle.arrays.get(f"{entity}_is_valid") if entity in ("camera", "object") else None
        if entity == "left_wrist":
            mask = bundle.arrays.get("hand_left_is_valid")
        elif entity == "right_wrist":
            mask = bundle.arrays.get("hand_right_is_valid")

        for frame in range(min(frames, array.shape[0])):
            if only_valid and mask is not None and not bool(mask[frame]):
                continue
            translation = array[frame, :3, 3]
            quaternion = _matrix_to_quaternion(array[frame, :3, :3])
            records.append(
                {
                    "entity": entity,
                    "frame": frame,
                    "tx": float(translation[0]),
                    "ty": float(translation[1]),
                    "tz": float(translation[2]),
                    "qw": float(quaternion[0]),
                    "qx": float(quaternion[1]),
                    "qy": float(quaternion[2]),
                    "qz": float(quaternion[3]),
                    "valid": bool(mask[frame]) if mask is not None else True,
                }
            )
    return records


def _matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a ``(w, x, y, z)`` quaternion."""
    r = np.asarray(rotation, dtype=np.float64)
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    if trace > 0.0:
        scale = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (r[2, 1] - r[1, 2]) / scale
        y = (r[0, 2] - r[2, 0]) / scale
        z = (r[1, 0] - r[0, 1]) / scale
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        scale = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / scale
        x = 0.25 * scale
        y = (r[0, 1] + r[1, 0]) / scale
        z = (r[0, 2] + r[2, 0]) / scale
    elif r[1, 1] > r[2, 2]:
        scale = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / scale
        x = (r[0, 1] + r[1, 0]) / scale
        y = 0.25 * scale
        z = (r[1, 2] + r[2, 1]) / scale
    else:
        scale = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / scale
        x = (r[0, 2] + r[2, 0]) / scale
        y = (r[1, 2] + r[2, 1]) / scale
        z = 0.25 * scale

    quaternion = np.array([w, x, y, z], dtype=np.float64)
    norm = np.linalg.norm(quaternion)
    return quaternion / norm if norm > 0.0 else quaternion


def write_csv(bundle: ResultBundle, path: str, only_valid: bool = False) -> int:
    """Write the long-format CSV and return the number of rows written."""
    import csv

    records = to_records(bundle, only_valid=only_valid)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["entity", "frame", "tx", "ty", "tz", "qw", "qx", "qy", "qz", "valid"],
        )
        writer.writeheader()
        writer.writerows(records)
    return len(records)
