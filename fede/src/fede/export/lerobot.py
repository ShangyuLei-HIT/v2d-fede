"""LeRobot v2.1 Parquet datasets from complete, replay-verified FEDE paths.

This exporter deliberately does not label a JSONL placeholder as LeRobot data.
Image features, when provided, use Hugging Face's embedded PNG image schema.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np


def _observations(attempt, stride):
    """Join native Pass-B images by recorded pre-step row ticks."""
    reference = attempt.get("observation_ref") or (attempt.get("replay") or {}).get(
        "observation_ref"
    )
    if not reference or attempt.get("images"):
        return attempt, int(stride or 1)
    from fede_runtime.stream import read_stream

    with np.load(reference, allow_pickle=False) as data:
        ticks = np.asarray(data["frame_tick"], dtype=np.int64)
        if ticks.ndim != 1 or not len(ticks) or (np.diff(ticks) <= 0).any():
            raise ValueError("Pass-B frame ticks must increase strictly")
        interval = int(stride or (ticks[1] - ticks[0] if len(ticks) > 1 else 1))
        if len(ticks) > 1 and not np.all(np.diff(ticks) == interval):
            raise ValueError("LeRobot requires uniformly sampled Pass-B frames")
        state_ticks = np.asarray(read_stream(attempt["stream_ref"])["tick"])
        expected = state_ticks[:-1:interval]
        indices = [i for i, tick in enumerate(ticks) if tick in set(expected)]
        selected = ticks[indices]
        if not np.array_equal(selected, expected):
            raise ValueError("Pass-B images do not cover exported state/action rows")
        images = {
            key.removesuffix("__rgb"): np.asarray(data[key])[indices]
            for key in data.files
            if key.endswith("__rgb")
        }
        if not images:
            raise ValueError("Pass-B observations contain no RGB cameras")
    return {**attempt, "images": images, "image_ticks": selected}, interval


def _validated(attempt, fps, stride):
    from fede_runtime.stream import read_stream

    if attempt.get("status") != "valid":
        raise ValueError("LeRobot export requires status=valid")
    replay = attempt.get("replay") or attempt.get("replay_receipt") or {}
    if (
        replay.get("status") != "valid"
        or not (replay.get("digest_match") is True or replay.get("state_match") is True)
        or replay.get("verdict_match") is not True
    ):
        raise ValueError("LeRobot export requires clean replay state and verdict matches")
    if attempt.get("program_privilege") not in {"P2", "perceived", "P0+P1"}:
        raise ValueError("program_privilege is required")
    if attempt.get("program_privilege") == "perceived" and attempt.get("p2_access_count", 0):
        raise ValueError("perceived attempt contains privileged accesses")
    action_schema = attempt.get("action_schema")
    if isinstance(action_schema, Mapping) and action_schema.get("control_mode") != "joint_position":
        raise ValueError("legacy drive_pos exporter requires joint_position; use fede.export.continuous for native effort commands")
    stream = read_stream(attempt["stream_ref"])
    state = np.asarray(stream["qpos"], dtype=np.float32)
    action = np.asarray(stream["drive_pos"], dtype=np.float32)
    ticks = np.asarray(stream["tick"], dtype=np.int64)
    if state.ndim != 2 or action.shape != state.shape or len(state) < 2:
        raise ValueError("stream requires aligned state/action matrices with at least two rows")
    if len(ticks) != len(state) or not np.array_equal(np.diff(ticks), np.ones(len(ticks) - 1)):
        raise ValueError("stream tick indexes must be contiguous and strictly increasing")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("non-finite joints cannot be exported")
    if isinstance(action_schema, Mapping) and stride > 1:
        for start in range(1, len(action), stride):
            if not np.all(action[start:start + stride] == action[start]):
                raise ValueError("subsampling would discard applied command changes; export every native action edge")
    limits = attempt.get("joint_limits")
    if limits is not None:
        limits = np.asarray(limits, dtype=float)
        if limits.shape != (state.shape[1], 2):
            raise ValueError("joint_limits must be Jx2")
        if (
            (state < limits[:, 0] - 1e-6)
            | (state > limits[:, 1] + 1e-6)
            | (action < limits[:, 0] - 1e-6)
            | (action > limits[:, 1] + 1e-6)
        ).any():
            raise ValueError("joint limit excess")
    elif attempt.get("joint_legal") is not True:
        raise ValueError("joint_limits or an explicit frozen joint_legal receipt is required")
    indexes = np.arange(0, len(state) - 1, stride)
    columns = {
        "observation.state": state[:-1][indexes],
        "action": action[1:][indexes],
        "fede.tick": ticks[:-1][indexes],
    }
    images = attempt.get("images") or {}
    for camera, frames in images.items():
        if len(frames) != len(indexes):
            raise ValueError(f"{camera} image count differs from exported observations")
        image_ticks = np.asarray(attempt.get("image_ticks", []), dtype=np.int64)
        if not np.array_equal(image_ticks, columns["fede.tick"]):
            raise ValueError("image_ticks must align one-to-one with exported stream rows")
        shape = None
        for frame in frames:
            pixels = np.asarray(frame)
            if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
                raise ValueError("image frames must be uint8 HxWx3 RGB")
            if shape is not None and shape != pixels.shape:
                raise ValueError("camera image resolution must remain constant")
            shape = pixels.shape
        columns["observation.images." + camera] = list(frames)
    return columns


def _termination(attempt):
    """Read new semantics while preserving explicitly identified legacy records."""
    if "terminated" in attempt or "truncated" in attempt:
        if type(attempt.get("terminated")) is not bool or type(attempt.get("truncated")) is not bool:
            raise ValueError("terminated and truncated must both be explicit booleans")
        return {"terminated": attempt["terminated"], "truncated": attempt["truncated"],
                "termination_reason": str(attempt.get("termination_reason") or "unknown"),
                "termination_semantics_source": "explicit_native_receipt"}
    # v1 streams predate separate timeout labels. Do not fabricate a timeout
    # reason; the migration records this limitation instead of rewriting them.
    return {"terminated": attempt.get("outcome") in {"first_success", "episode_recovery_success", "complete_fail", "correction_still_fail"},
            "truncated": False, "termination_reason": "legacy_unspecified",
            "termination_semantics_source": "legacy_outcome_inference"}


def _stats(values):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array[:, None]
    return {
        "min": array.min(axis=0).tolist(),
        "max": array.max(axis=0).tolist(),
        "mean": array.mean(axis=0).tolist(),
        "std": array.std(axis=0).tolist(),
        "count": [len(array)],
    }


def export_lerobot(
    attempts: Iterable[Mapping[str, Any]],
    output: str | Path,
    *,
    physics_hz: float = 250.0,
    stride: int | None = None,
    robot_type: str = "robotwin",
) -> Path:
    """Export every supplied valid path, including unsuccessful attempts.

    No parent/child path reconstruction happens here: callers pass a complete
    native stream (``recover_attempt`` supplies it). Gates reject bad inputs
    before creating the output directory. Existing exports are never replaced.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install fede[export] (pyarrow) for LeRobot Parquet export") from exc
    rows = [dict(row) for row in attempts]
    if not rows:
        raise ValueError("at least one attempt is required")
    if (
        (stride is not None and (not isinstance(stride, int) or stride < 1))
        or physics_hz <= 0
        or not np.isfinite(physics_hz)
    ):
        raise ValueError("positive physics_hz and integer stride are required")
    resolved = [_observations(row, stride) for row in rows]
    rows = [row for row, _ in resolved]
    strides = {interval for _, interval in resolved}
    if len(strides) != 1:
        raise ValueError("all episodes must use the same camera sampling frequency")
    interval = strides.pop()
    fps = float(physics_hz) / interval
    prepared = [_validated(row, fps, interval) for row in rows]
    terminations = [_termination(row) for row in rows]
    feature_keys = set(prepared[0])
    dimension = prepared[0]["observation.state"].shape[1]
    if any(
        set(columns) != feature_keys or columns["observation.state"].shape[1] != dimension
        for columns in prepared
    ):
        raise ValueError("a LeRobot dataset requires identical feature and joint schemas")
    target = Path(output).resolve()
    if target.exists():
        raise FileExistsError(f"export output already exists: {target}")
    target.mkdir(parents=True)
    meta = target / "meta"
    meta.mkdir()
    features = {
        "observation.state": {"dtype": "float32", "shape": [dimension], "names": None},
        "action": {"dtype": "float32", "shape": [dimension], "names": None},
    }
    for key in ("timestamp", "frame_index", "episode_index", "index", "task_index", "fede.tick"):
        features[key] = {
            "dtype": "float32" if key == "timestamp" else "int64",
            "shape": [1],
            "names": None,
        }
    features["next.done"] = {"dtype": "bool", "shape": [1], "names": None}
    features["next.terminated"] = {"dtype": "bool", "shape": [1], "names": None}
    features["next.truncated"] = {"dtype": "bool", "shape": [1], "names": None}
    features["fede.imitation_mask"] = {"dtype": "float32", "shape": [1], "names": None}
    features["fede.bootstrap_mask"] = {"dtype": "float32", "shape": [1], "names": None}
    features["next.reward"] = {"dtype": "float32", "shape": [1], "names": None}
    tasks, episodes, statistics, offset = {}, [], [], 0
    for episode_index, (attempt, columns) in enumerate(zip(rows, prepared)):
        termination = terminations[episode_index]
        instruction = str(attempt.get("instruction") or attempt.get("task") or "")
        task_index = tasks.setdefault(instruction, len(tasks))
        count = len(columns["fede.tick"])
        arrays = {}
        for key, values in columns.items():
            if key.startswith("observation.images."):
                from PIL import Image

                encoded = []
                shape = None
                for value in values:
                    pixels = np.asarray(value)
                    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint8:
                        raise ValueError("image frames must be uint8 HxWx3 RGB")
                    shape = list(pixels.shape)
                    buffer = io.BytesIO()
                    Image.fromarray(pixels).save(buffer, format="PNG")
                    encoded.append({"bytes": buffer.getvalue(), "path": None})
                features[key] = {
                    "dtype": "image",
                    "shape": shape,
                    "names": ["height", "width", "channels"],
                }
                arrays[key] = pa.array(
                    encoded, type=pa.struct([("bytes", pa.binary()), ("path", pa.string())])
                )
            elif key == "fede.tick":
                arrays[key] = pa.array(values, type=pa.int64())
            else:
                arrays[key] = pa.array(values.tolist(), type=pa.list_(pa.float32(), dimension))
        arrays.update(
            {
                "timestamp": pa.array(np.arange(count) / fps, type=pa.float32()),
                "frame_index": pa.array(np.arange(count), type=pa.int64()),
                "episode_index": pa.array([episode_index] * count, type=pa.int64()),
                "index": pa.array(np.arange(offset, offset + count), type=pa.int64()),
                "task_index": pa.array([task_index] * count, type=pa.int64()),
                "next.done": pa.array([False] * (count - 1) + [True], type=pa.bool_()),
                "next.terminated": pa.array([False] * (count - 1) + [termination["terminated"]], type=pa.bool_()),
                "next.truncated": pa.array([False] * (count - 1) + [termination["truncated"]], type=pa.bool_()),
                "fede.bootstrap_mask": pa.array([1.0] * (count - 1) + [0.0 if termination["terminated"] else 1.0], type=pa.float32()),
                "fede.imitation_mask": pa.array([
                    float(attempt.get("outcome") == "first_success" or any(
                        s.get("start_tick", -1) <= int(tick) < s.get("end_tick", -1)
                        and s.get("imitation_eligible") is True
                        for s in attempt.get("segments", []))) for tick in columns["fede.tick"]], type=pa.float32()),
                "next.reward": pa.array(
                    [0.0] * (count - 1)
                    + [float(attempt.get("verdict", {}).get("hb_strict") == "success")],
                    type=pa.float32(),
                ),
            }
        )
        chunk = episode_index // 1000
        data_dir = target / "data" / f"chunk-{chunk:03d}"
        data_dir.mkdir(parents=True, exist_ok=True)
        # HF Datasets needs explicit Image metadata to decode embedded PNG
        # structs as PIL images. Without it LeRobot sees an ordinary dict.
        hf_features = {}
        for key in arrays:
            feature = features[key]
            if feature["dtype"] == "image":
                hf_features[key] = {"_type": "Image"}
            elif key in {"observation.state", "action"}:
                hf_features[key] = {
                    "_type": "Sequence",
                    "length": dimension,
                    "feature": {"_type": "Value", "dtype": "float32"},
                }
            else:
                hf_features[key] = {"_type": "Value", "dtype": feature["dtype"]}
        table = pa.table(arrays).replace_schema_metadata(
            {b"huggingface": json.dumps({"info": {"features": hf_features}}).encode()}
        )
        pq.write_table(table, data_dir / f"episode_{episode_index:06d}.parquet")
        episodes.append(
            {
                "episode_index": episode_index,
                "tasks": [instruction],
                "length": count,
                "source_attempt_id": attempt.get("attempt_id"),
                "outcome": attempt.get("outcome"),
                **termination,
                "action_semantics": attempt.get("action_schema") or {
                    "control_mode": "joint_position", "source_field": "drive_pos",
                    "row_alignment": "pre_state[t], applied_drive_pos[t+1]",
                    "schema_source": "legacy_native_stream_contract",
                    "sampling": "every_native_edge" if interval == 1 else "legacy_point_sampled_commands"},
                "fede_segments": attempt.get("segments", []),
                "program_privilege": attempt["program_privilege"],
                "replay_receipt": attempt.get("replay") or attempt.get("replay_receipt"),
            }
        )
        stats = {key: _stats(columns[key]) for key in ("observation.state", "action")}
        for key, values in columns.items():
            if key.startswith("observation.images."):
                pixels = np.asarray(values, dtype=np.float64) / 255.0
                stats[key] = {
                    name: getattr(pixels, name)(axis=(0, 1, 2))[:, None, None].tolist()
                    for name in ("min", "max", "mean", "std")
                }
                stats[key]["count"] = [len(pixels)]
        statistics.append(
            {
                "episode_index": episode_index,
                "stats": stats,
            }
        )
        offset += count
    info = {
        "codebase_version": "v2.1",
        "robot_type": robot_type,
        "total_episodes": len(rows),
        "total_frames": offset,
        "total_tasks": len(tasks),
        "total_videos": 0,
        "total_chunks": (len(rows) - 1) // 1000 + 1,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{len(rows)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": None,
        "features": features,
    }
    (meta / "info.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    for name, entries in (
        ("episodes", episodes),
        ("episodes_stats", statistics),
        ("tasks", [{"task_index": index, "task": task} for task, index in tasks.items()]),
    ):
        (meta / (name + ".jsonl")).write_text(
            "".join(json.dumps(entry, sort_keys=True) + "\n" for entry in entries)
        )
    return target
