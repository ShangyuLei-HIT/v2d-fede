"""RoboTwin/XPolicyLab-compatible export for one FEDE attempt.

The native action stream remains the source of truth. This module deliberately
does not import RoboTwin or HomeBody, so the orchestrator can use it after a
worker exits. FEDE-only audit fields live under the ``fede`` group.
"""

from __future__ import annotations

import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _as_2d(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 1:
        array = array[:, None]
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 1-D or 2-D array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _string_dtype():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("h5py is required for HDF5 export") from exc
    return h5py.string_dtype(encoding="utf-8")


def _load_stream(source: Path) -> dict[str, np.ndarray]:
    path = source / "stream.npz"
    metadata = source / "attempt.json"
    if metadata.is_file():
        reference = json.loads(metadata.read_text()).get("stream_ref")
        if reference:
            path = Path(reference)
    if not path.is_file():
        raise ValueError(f"stream is missing: {path}")
    with np.load(path, allow_pickle=False) as loaded:
        return {name: np.asarray(loaded[name]) for name in loaded.files}


def _joint_index(stream: Mapping[str, Any]) -> dict[str, int]:
    """Decode the native joint-name metadata into stable column indexes."""

    raw = stream.get("joint_names")
    if raw is None:
        return {}
    value = np.asarray(raw)
    if value.ndim == 0:
        raw_text = str(value.item())
    else:
        raw_text = str(value.reshape(-1)[0])
    try:
        names = json.loads(raw_text)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        return {}
    return {name: index for index, name in enumerate(names)}


def _write_canonical_joint_fields(state, action, stream: Mapping[str, Any], qpos: np.ndarray, drive_pos: np.ndarray) -> None:
    """Write RoboTwin's left/right arm and gripper keys when names permit it."""

    indexes = _joint_index(stream)
    groups = {
        "left_arm_joint_states": tuple(f"fl_joint{i}" for i in range(1, 7)),
        "right_arm_joint_states": tuple(f"fr_joint{i}" for i in range(1, 7)),
    }
    for target, names in groups.items():
        if not all(name in indexes and indexes[name] < qpos.shape[1] for name in names):
            continue
        columns = [indexes[name] for name in names]
        state.create_dataset(target, data=qpos[:-1, columns])
        action.create_dataset(target, data=qpos[1:, columns])
    gripper = np.asarray(stream.get("gripper_val", []))
    if gripper.shape == (len(qpos), 2):
        for index, side in enumerate(("left", "right")):
            state.create_dataset(f"{side}_ee_joint_states", data=gripper[:-1, index:index + 1])
            action.create_dataset(f"{side}_ee_joint_states", data=gripper[1:, index:index + 1])


def _write_vision(group, observations):
    from PIL import Image

    names = {"head_camera": "cam_head", "left_camera": "cam_left_wrist",
             "right_camera": "cam_right_wrist", "front_camera": "cam_third_view"}
    for key, frames in observations.items():
        if not key.endswith("__rgb"):
            continue
        camera = key[:-5]
        target = group.create_group(names.get(camera, camera))
        encoded = []
        for pixels in frames[:-1]:
            buffer = io.BytesIO()
            Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(buffer, format="JPEG", quality=95)
            raw = buffer.getvalue()
            marker = b"XPL-RGB1"
            encoded.append(raw[:2] + b"\xff\xfe" + (len(marker) + 2).to_bytes(2, "big") + marker + raw[2:])
        max_length = max(map(len, encoded))
        target.create_dataset("colors", data=np.asarray(encoded, dtype=f"S{max_length}"))
        target.create_dataset("shape", data=np.asarray(frames.shape[1:], dtype=np.int32))
        for suffix, name in (("depth", "depths"), ("segmentation", "segmentation")):
            if camera + "__" + suffix in observations:
                target.create_dataset(name, data=observations[camera + "__" + suffix][:-1])
        for suffix in ("intrinsic", "extrinsic", "world_from_camera_gl", "camera_from_world_cv"):
            if camera + "__" + suffix in observations:
                values = np.asarray(observations[camera + "__" + suffix])
                if values.ndim == 3:
                    if len(values) != len(frames):
                        raise ValueError("camera matrices do not align with observation frames")
                    values = values[:-1]
                target.create_dataset(suffix, data=values)


def export_attempt(
    attempt_dir: str | Path,
    output: str | Path,
    *,
    allow_invalid: bool = False,
    frequency: float = 250,
    instructions: list[str] | tuple[str, ...] | None = None,
    observation_ref: str | Path | None = None,
) -> Path:
    """Export one attempt directory to XPolicyLab v1 HDF5.

    State rows are ``[0:T-1]`` and action rows are ``[1:T]``, matching
    RoboTwin's converter. A stream must contain at least two finite rows of
    matching ``qpos`` and ``drive_pos`` data.
    """

    source = Path(attempt_dir).resolve()
    metadata_path = source / "attempt.json"
    if not metadata_path.is_file():
        raise ValueError(f"attempt metadata is missing: {metadata_path}")
    try:
        attempt = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid attempt metadata: {metadata_path}") from exc
    if not isinstance(attempt, Mapping):
        raise TypeError("attempt metadata must be an object")
    derived = source.parent / "outcomes.json"
    if derived.is_file():
        attempt = {**attempt, **json.loads(derived.read_text()).get(str(attempt.get("attempt_id")), {})}
    status = str(attempt.get("status", "valid"))
    if not allow_invalid and status != "valid":
        raise ValueError(f"attempt is not valid: {status}")
    if not allow_invalid:
        replay = attempt.get("replay") or {}
        if (replay.get("status") != "valid" or not (replay.get("digest_match") is True
                or replay.get("state_match") is True)
                or replay.get("verdict_match") is not True):
            raise ValueError("export requires clean replay digest and verdict matches")
        if attempt.get("program_privilege") not in {"P2", "perceived", "P0+P1"}:
            raise ValueError("export requires program_privilege")

    stream = _load_stream(source)
    qpos = _as_2d(stream.get("qpos", []), "qpos")
    drive_pos = _as_2d(stream.get("drive_pos", []), "drive_pos")
    if len(qpos) < 2:
        raise ValueError("at least two stream rows are required")
    if qpos.shape != drive_pos.shape:
        raise ValueError("qpos and drive_pos must have matching shapes")
    ticks = np.asarray(stream.get("tick", []))
    if len(ticks) != len(qpos) or not np.all(np.diff(ticks) == 1):
        raise ValueError("stream ticks must be contiguous and strictly increasing")
    if not allow_invalid:
        limits = attempt.get("joint_limits")
        if limits is not None:
            limits = np.asarray(limits, dtype=float)
            if limits.shape != (qpos.shape[1], 2):
                raise ValueError("joint_limits shape differs from stream")
            if any(((v < limits[:, 0] - 1e-6) | (v > limits[:, 1] + 1e-6)).any()
                   for v in (qpos, drive_pos)):
                raise ValueError("joint limit excess")
        elif attempt.get("joint_legal") is not True:
            raise ValueError("export requires joint limits or a joint_legal receipt")

    native_stream = stream
    observations = {}
    observation_ref = observation_ref or attempt.get("observation_ref")
    if observation_ref:
        with np.load(observation_ref, allow_pickle=False) as data:
            observations = {key: np.asarray(data[key]) for key in data.files}
        frame_ticks = observations.get("frame_tick", np.array([]))
        indexes = np.searchsorted(ticks, frame_ticks)
        if (len(indexes) < 2 or np.any(indexes >= len(ticks))
                or not np.all(np.diff(frame_ticks) > 0)
                or not np.array_equal(ticks[indexes], frame_ticks)):
            raise ValueError("camera frames do not align with stream rows")
        if not np.all(np.diff(frame_ticks) == np.diff(frame_ticks)[0]):
            raise ValueError("camera frames must have a fixed tick cadence")
        frequency = 250 / float(np.diff(frame_ticks)[0])
        for key, value in observations.items():
            if key.endswith(("__rgb", "__depth", "__segmentation")) and len(value) != len(indexes):
                raise ValueError("camera channels have unequal frame counts")
        stream = {key: (value[indexes] if np.asarray(value).ndim and len(value) == len(ticks)
                        else value) for key, value in stream.items()}
        qpos, drive_pos = qpos[indexes], drive_pos[indexes]

    target = Path(output)
    if target.exists():
        raise FileExistsError(f"export already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    instruction_values = [str(item) for item in (instructions or ()) if str(item)]
    if not instruction_values:
        instruction_values = [str(attempt.get("instruction") or attempt.get("task", ""))]

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("h5py is required for HDF5 export") from exc

    with h5py.File(target, "w") as handle:
        string_dtype = _string_dtype()
        handle.attrs["source_format"] = "RoboTwin"
        handle.attrs["source_path"] = "fede_native_stream"
        handle.create_dataset("data_format_version", data="v1.0", dtype=string_dtype)
        handle.create_dataset("instructions", data=_json(instruction_values), dtype=string_dtype)
        handle.create_group("additional_info").create_dataset(
            "frequency", data=np.asarray(frequency, dtype=np.float64)
        )

        state = handle.create_group("state")
        action = handle.create_group("action")
        # XPolicyLab accepts the generic key for a full articulated state
        # vector. Raw native fields are also preserved for FEDE diagnostics.
        state.create_dataset("arm_joint_states", data=qpos[:-1])
        action.create_dataset("arm_joint_states", data=qpos[1:])
        _write_canonical_joint_fields(state, action, stream, qpos, drive_pos)
        for name in ("qpos", "qvel", "drive_pos", "drive_vel", "qf", "gripper_val"):
            if name not in stream:
                continue
            values = _as_2d(stream[name], name)
            if len(values) != len(qpos):
                raise ValueError(f"{name} has {len(values)} rows; expected {len(qpos)}")
            state.create_dataset(name, data=values[:-1])
            action.create_dataset(name, data=values[1:])

        vision = handle.create_group("vision")
        if observations:
            _write_vision(vision, observations)
        fede = handle.create_group("fede")
        native = fede.create_group("native_action")
        for name in ("tick", "drive_pos", "drive_vel", "qf", "gripper_val"):
            if name in native_stream:
                native.create_dataset(name, data=native_stream[name])
        for name in ("tick", "seg", "block_idx", "api_call_id"):
            if name not in stream:
                continue
            values = np.asarray(stream[name])
            if values.ndim == 0 or len(values) == 0:
                continue
            if values.dtype.kind in {"U", "S", "O"}:
                fede.create_dataset(
                    name,
                    data=np.asarray(values.astype(str), dtype=object),
                    dtype=string_dtype,
                )
            else:
                fede.create_dataset(name, data=values)
        fede.attrs["attempt_id"] = str(attempt.get("attempt_id", ""))
        fede.attrs["status"] = status
        fede.attrs["outcome"] = str(attempt.get("outcome", ""))
        fede.attrs["task"] = str(attempt.get("task", ""))
        fede.attrs["seed"] = int(attempt.get("seed", 0))
        fede.attrs["model"] = str(attempt.get("model_id", attempt.get("model", "")))
        fede.attrs["attempt_path"] = str(source)
        for name in ("program_privilege", "prompt_privilege", "verdict_source"):
            fede.attrs[name] = str(attempt.get(name, "unavailable"))
        for name in ("segments", "failure", "replay", "episode_spec", "provenance"):
            fede.create_dataset(name, data=_json(attempt.get(name)), dtype=string_dtype)
        joint_names = stream.get("joint_names")
        if joint_names is not None:
            fede.attrs["joint_names"] = str(np.asarray(joint_names).reshape(-1)[0])
        handle.flush()
    return target


def load_xpolicylab_hdf5(path: str | Path) -> dict[str, Any]:
    """Load structural HDF5 data without decoding image payloads."""

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("h5py is required to load HDF5") from exc

    def visit(node: Any) -> Any:
        if isinstance(node, h5py.Group):
            return {name: visit(node[name]) for name in node}
        value = node[()]
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        if isinstance(value, str):
            try:
                return json.loads(value)
            except json.JSONDecodeError:
                return value
        return value

    with h5py.File(path, "r") as handle:
        return visit(handle)


def xpolicylab_dataloader_smoke(path: str | Path) -> dict[str, Any]:
    """Check the minimum state/action contract expected by XPolicyLab."""

    data = load_xpolicylab_hdf5(path)
    if data.get("data_format_version") != "v1.0":
        raise ValueError("unsupported XPolicyLab data format")
    if not isinstance(data.get("instructions"), list):
        raise TypeError("instructions must decode to a list")
    frequency = float(np.asarray(data.get("additional_info", {}).get("frequency", 0)).reshape(-1)[0])
    state = data.get("state", {})
    action = data.get("action", {})
    if "arm_joint_states" not in state or "arm_joint_states" not in action:
        raise ValueError("state/action arm_joint_states are required")
    state_rows = int(np.asarray(state["arm_joint_states"]).shape[0])
    action_rows = int(np.asarray(action["arm_joint_states"]).shape[0])
    if state_rows < 1 or state_rows != action_rows:
        raise ValueError("state/action rows must be equal and non-empty")
    return {
        "schema": "xpolicylab.xspark.v1.0",
        "rows": state_rows,
        "frequency": frequency,
        "instruction_count": len(data["instructions"]),
        "state_keys": sorted(state),
        "action_keys": sorted(action),
    }


__all__ = ["export_attempt", "load_xpolicylab_hdf5", "xpolicylab_dataloader_smoke"]
