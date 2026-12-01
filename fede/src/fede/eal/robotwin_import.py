"""Loss-aware import of a RoboTwin native action stream.

RoboTwin's worker stream captures the drive command and the robot state just
before each SAPIEN step.  It does not currently carry the post-step state,
world facts, or an event timeline.  This importer therefore creates a sealed
canonical bundle while keeping those gaps explicit; it never upgrades a raw
stream replay into a complete EAL replay.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from .recorder import RunRecorder
from .schema import (
    AttemptManifest,
    AttemptStatus,
    EpisodeManifest,
    EpisodeStatus,
    RunManifest,
    RunStatus,
    sha256,
)


class RoboTwinImportError(ValueError):
    """The worker stream is missing required, non-inventable evidence."""


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RoboTwinImportError(f"invalid JSON: {path}") from exc
    return value if isinstance(value, dict) else {}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RoboTwinImportError(f"invalid JSONL row {path}:{line_no}") from exc
        if not isinstance(value, dict):
            raise RoboTwinImportError(f"JSONL row is not an object: {path}:{line_no}")
        rows.append(value)
    return rows


def _finite_list(value: Any) -> Any:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_finite_list(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    number = float(value)
    if not math.isfinite(number):
        raise RoboTwinImportError("stream contains a non-finite value")
    return number


def import_robotwin_stream(source: str | os.PathLike[str], output: str | os.PathLike[str], *, command: tuple[str, ...] = ()) -> dict[str, Any]:
    """Import ``expert_stream/stream.npz`` or its containing smoke directory."""

    source_path = Path(source).resolve()
    stream_dir = source_path / "expert_stream" if (source_path / "expert_stream").is_dir() else source_path
    stream_path = stream_dir / "stream.npz"
    if not stream_path.is_file():
        raise RoboTwinImportError(f"stream.npz is missing: {stream_path}")
    output_path = Path(output)
    if output_path.exists():
        raise FileExistsError(output_path)
    try:
        import numpy as np

        archive = np.load(stream_path, allow_pickle=False)
    except Exception as exc:
        raise RoboTwinImportError(f"cannot load {stream_path}: {type(exc).__name__}: {exc}") from exc
    try:
        required = {"tick", "drive_pos", "drive_vel", "qf", "qpos", "qvel"}
        missing = required - set(archive.files)
        if missing:
            raise RoboTwinImportError(f"stream is missing {sorted(missing)}")
        count = len(archive["tick"])
        arrays = {name: archive[name] for name in required}
        if count == 0:
            raise RoboTwinImportError("native stream has no physics ticks")
        if any(len(value) != count for value in arrays.values()):
            raise RoboTwinImportError("native stream fields have different lengths")
        rows = [
            {name: _finite_list(value[index]) for name, value in arrays.items()}
            for index in range(count)
        ]
    finally:
        archive.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    source_files: dict[str, Any] = {}
    for path in sorted(source_path.rglob("*")):
        if path.is_file() and not path.is_symlink():
            source_files[str(path.relative_to(source_path))] = {"bytes": path.stat().st_size, "sha256": _file_hash(path)}
    source_digest = sha256({"root": str(source_path), "files": source_files})
    start = _json(source_path / "start.json")
    replay = _json(source_path / "replay.json")
    receipt = _json(source_path / "native_receipt.json")
    native_observations = _jsonl(stream_dir / "observations.jsonl")
    native_actions = _jsonl(stream_dir / "action_edges.jsonl")
    # The instrumented worker writes one pre and one post row per tick.  A
    # canonical T+1 observation stream keeps the first pre row and the latest
    # post row for each sample ID while the complete alternating source file
    # remains in source_snapshot for audit.
    observation_by_id: dict[str, dict[str, Any]] = {}
    for row in native_observations:
        sample_id = row.get("sample_id")
        if sample_id is None:
            continue
        existing = observation_by_id.get(str(sample_id))
        if existing is None or bool(row.get("availability", {}).get("post_step")):
            observation_by_id[str(sample_id)] = row
    canonical_observations = list(observation_by_id.values())
    post_ticks = {
        int(row.get("local_tick", -1))
        for row in native_observations
        if bool(row.get("availability", {}).get("post_step"))
    }
    sidecars_complete = (
        len(native_actions) == count
        and len(canonical_observations) == count + 1
        and all(row.get("schema") == "fede.eal.action.v1" for row in native_actions)
        and all(row.get("schema") == "fede.eal.observation.v1" for row in native_observations)
        and all(row.get("action_status") == "applied" for row in native_actions)
        and all(tick in post_ticks for tick in range(1, count + 1))
    )
    run_id = output_path.name
    episode_id = f"ep_{source_digest.split(':', 1)[-1][:20]}"
    attempt_id = f"{episode_id}_a000"
    stage_sha = receipt.get("stage_sha256") or "sha256:unknown"
    if not str(stage_sha).startswith("sha256:"):
        stage_sha = "sha256:" + str(stage_sha)
    task = str(receipt.get("task") or "robotwin_native")
    config = {"source_digest": source_digest, "task": task, "stage_sha256": stage_sha}
    run = RunRecorder(
        output_path.parent,
        run_id,
        manifest=RunManifest(
            run_id=run_id,
            status=RunStatus.NATIVE_VALIDATION_PENDING,
            engine={"name": "robotwin2", "version": str(receipt.get("engine", "native_worker"))},
            task_ids=(task,),
            scene_ids=("robotwin_worker_scene",),
            embodiments=("robotwin",),
            config_sha256=sha256(config),
            stage_sha256=stage_sha,
            determinism_tier="T1_state_tolerance",
            command=command,
            worker={"gpu": receipt.get("gpu"), "python": receipt.get("python")},
            provenance={"source_digest": source_digest, "source_fidelity": "native_controller_edges" if sidecars_complete else "native_stream_pre_step", "native_validation": "native_validation_pending"},
        ),
    )
    episode = run.episode(
        episode_id,
        manifest=EpisodeManifest(
            episode_id=episode_id,
            run_id=run_id,
            episode_key=sha256({"source_digest": source_digest, "task": task}),
            task={"id": task, "source_sha256": _file_hash(source_path / "expert.json") if (source_path / "expert.json").is_file() else None},
            scene={"id": "robotwin_worker_scene", "stage_sha256": stage_sha, "validation_status": "native_validation_pending"},
            embodiment={"id": "robotwin"},
            initial_state_hash=sha256({"setup_digest": (start.get("start") or {}).get("setup_digest")}),
            observation_contract={"source_fidelity": "native_controller_edges" if sidecars_complete else "pre_step_only", "policy_channels": ["joint_positions", "joint_velocities"]},
            status=EpisodeStatus.NATIVE_VALIDATION_PENDING,
        ),
    )
    attempt = episode.attempt(
        attempt_id,
        manifest=AttemptManifest(
            attempt_id=attempt_id,
            episode_id=episode_id,
            status=AttemptStatus.VALID,
            valid_for_metrics=False,
            validity_reason="native_canonical_replay_pending" if sidecars_complete else "native_stream_has_no_post_step_observation_or_world_fact",
            evaluation_result={"native_stream_replay": replay.get("replay", replay), "canonical_eal": "pending"},
            cost={"native_actions": count},
        ),
    )
    for name in ("stream.npz", "facts.jsonl", "events.jsonl", "api_calls.jsonl", "privileged_access.jsonl", "observations.jsonl", "action_edges.jsonl"):
        path = stream_dir / name
        if path.is_file():
            attempt.write_bytes(f"source_snapshot/{name}", path.read_bytes())
    attempt.write_json("import_manifest.json", {
        "schema": "fede.eal.native_stream_import.v1",
        "source_root": str(source_path),
        "source_files": source_files,
        "source_digest": source_digest,
        "source_fidelity": "native_controller_edges" if sidecars_complete else "native_stream_pre_step",
        "coverage_gaps": {
            "post_step_observation": {"available": sidecars_complete, "reason": None if sidecars_complete else "worker_stream_captures_before_scene_step"},
            "world_fact": {"available": sidecars_complete, "reason": None if sidecars_complete else "facts.jsonl_empty_or_not_recorded"},
            "event_timeline": {"available": False, "reason": "events.jsonl_empty_or_not_recorded"},
            "checkpoint": {"available": False, "reason": "worker_receipt_has_no_checkpoint_contract"},
        },
        "native_validation": "native_validation_pending",
    }, validate=False)
    # Preserve native controller-boundary sidecars verbatim when available.
    # Otherwise keep a T+1 shape for downstream tools, explicitly marking the
    # unavailable post boundary rather than copying pre-step state silently.
    if sidecars_complete:
        for row in canonical_observations:
            attempt.append_jsonl("observations.jsonl", row)
        for row in native_actions:
            attempt.append_action(row)
    for index in range(count + 1 if not sidecars_complete else 0):
        row = rows[min(index, count - 1)]
        attempt.append_jsonl("observations.jsonl", {
            "schema": "fede.eal.observation.v1",
            "sample_id": f"obs_{attempt_id}_{index:08d}",
            "attempt_id": attempt_id,
            "branch_epoch": 0,
            "local_tick": index,
            "physics_tick": index,
            "sim_time": float(index),
            "world_fact": {"available": False, "source_fidelity": "unavailable"},
            "robot_observable": {"qpos": row["qpos"], "qvel": row["qvel"], "pre_step": index < count, "post_step": False},
            "availability": {"world_fact": False, "robot_observable": True, "post_step": False},
            "source_fidelity": "native_stream_pre_step",
        })
        if index == count:
            continue
        attempt.append_action({
            "schema": "fede.eal.action.v1",
            "attempt_id": attempt_id,
            "branch_epoch": 0,
            "action_index": index,
            "native_action_index": index,
            "local_tick": index,
            "physics_tick": index,
            "physics_tick_start": index,
            "physics_tick_end": index + 1,
            "control_tick": index,
            "pre_sample_id": f"obs_{attempt_id}_{index:08d}",
            "post_sample_id": f"obs_{attempt_id}_{index + 1:08d}",
            "hold_ticks": 1,
            "action_hold_ticks": 1,
            "observation_sample_id": f"obs_{attempt_id}_{index:08d}",
            "observation_ref": {"ref": f"observations.jsonl#obs_{attempt_id}_{index:08d}"},
            "world_fact_ref": {"ref": f"observations.jsonl#obs_{attempt_id}_{index:08d}/world_fact"},
            "robot_observable_ref": {"ref": f"observations.jsonl#obs_{attempt_id}_{index:08d}/robot_observable"},
            "requested": {"available": False, "reason": "worker stream has no requested action channel"},
            "clipped": {"available": False, "reason": "worker stream has no clipped action channel"},
            "applied": {"drive_pos": row["drive_pos"], "drive_vel": row["drive_vel"], "qf": row["qf"]},
            "source": "robotwin_native_stream",
            "action_timing": "pre_physics_step",
            "action_status": "apply_error",
            "error_ref": "import_manifest.json#coverage_gaps.post_step_observation",
            "event_ids": [],
            "valid": False,
        })
    attempt.seal()
    episode.seal()
    marker = run.seal()
    return {
        "schema": "fede.eal.native-stream-import.receipt.v1",
        "status": "native_validation_pending",
        "failure_class": "native_canonical_replay_pending" if sidecars_complete else "native_post_step_observation_unavailable",
        "native_validation": "native_validation_pending",
        "output_path": str(output_path),
        "run_id": run_id,
        "episode_id": episode_id,
        "attempt_id": attempt_id,
        "stage_sha": stage_sha,
        "source_digest": source_digest,
        "native_replay": replay.get("replay", replay),
        "marker": marker,
        "gates": {
            "integrity": "pass",
            "privacy": "valid" if sidecars_complete else "pending_canonical_post_step",
            "causality": "valid" if sidecars_complete else "pending_canonical_post_step",
            "action_alignment": "valid" if sidecars_complete else "pending_post_step_observations",
        },
        "native_sidecars": {
            "available": sidecars_complete,
            "action_edges": len(native_actions),
            "observations": len(canonical_observations),
            "source_observations": len(native_observations),
            "event_rows": len(_jsonl(stream_dir / "events.jsonl")),
        },
    }


__all__ = ["RoboTwinImportError", "import_robotwin_stream"]
