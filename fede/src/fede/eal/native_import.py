"""Loss-aware importer for existing Isaac logistics recording directories.

The importer deliberately never reconstructs unavailable controller state.  It
turns an existing ``episode.json``/``trajectory.npz``/``physics.jsonl`` /
``events.jsonl`` recording into a new immutable EAL bundle and marks the
missing pre-step requested/clipped action channels as coverage gaps.  This is
an evidence-preserving import, not a native replay claim.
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
    EventRecord,
    RunManifest,
    RunStatus,
    sha256,
)


class NativeImportError(ValueError):
    """The source recording cannot be imported without inventing evidence."""


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _event_id(attempt_id: str, kind: str, entities: tuple[str, ...], start_tick: int, end_tick: int, branch_epoch: int) -> str:
    digest = sha256({
        "attempt_id": attempt_id,
        "detector_version": "legacy_import_v1",
        "kind": kind,
        "entities": sorted(entities),
        "start_tick": int(start_tick),
        "end_tick": int(end_tick),
        "branch_epoch": int(branch_epoch),
    })
    return "ev_" + digest.split(":", 1)[-1][:24]


def _source_manifest(source: Path) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for name in ("episode.json", "trajectory.npz", "physics.jsonl", "events.jsonl"):
        path = source / name
        if path.is_file() and not path.is_symlink():
            rows[name] = {"bytes": path.stat().st_size, "sha256": _digest_file(path)}
    return rows


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise NativeImportError(f"{path}: invalid JSON at line {line_no}") from exc
            if not isinstance(value, dict):
                raise NativeImportError(f"{path}: line {line_no} is not an object")
            rows.append(value)
    return rows


def _array(value: Any) -> Any:
    """Convert an NPZ scalar/array row to finite JSON-compatible values."""

    if value is None:
        return None
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_array(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise NativeImportError(f"unsupported trajectory value: {type(value).__name__}") from exc
    if not math.isfinite(result):
        raise NativeImportError("trajectory contains non-finite value")
    return result


def _load_trajectory(source: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    path = source / "trajectory.npz"
    if not path.is_file():
        return [], {"available": False, "reason": "trajectory.npz_missing", "rows": 0}
    try:
        import numpy as np

        data = np.load(path, allow_pickle=False)
    except Exception as exc:
        raise NativeImportError(f"cannot load {path}: {type(exc).__name__}: {exc}") from exc
    try:
        keys = list(data.files)
        if "time" not in keys:
            raise NativeImportError("trajectory.npz lacks time column")
        count = len(data["time"])
        rows: list[dict[str, Any]] = []
        for index in range(count):
            rows.append({key: _array(data[key][index]) for key in keys})
    finally:
        data.close()
    return rows, {"available": True, "rows": count, "columns": keys, "source_fidelity": "sampled"}


def _event_rows(events: list[dict[str, Any]], *, attempt_id: str, times: list[float]) -> tuple[list[dict[str, Any]], dict[int, list[str]]]:
    result: list[dict[str, Any]] = []
    by_tick: dict[int, list[str]] = {}
    for row in events:
        kind = str(row.get("kind", row.get("type", "legacy_event")))
        time = float(row.get("time", row.get("sim_time", 0.0)))
        tick = min(range(len(times)), key=lambda index: abs(times[index] - time)) if times else int(row.get("tick", 0))
        entities = tuple(str(item) for item in (row.get("entities") or ([row["entity"]] if row.get("entity") else [])))
        event_id_value = _event_id(attempt_id, kind, entities, tick, tick + 1, int(row.get("branch_epoch", 0)))
        event = EventRecord(
            event_id=event_id_value,
            attempt_id=attempt_id,
            kind=kind,
            level=str(row.get("level", "info")),
            raw_level=row.get("level"),
            source_schema="fede.v03.event",
            normalization_version="eal_native_import_v1",
            branch_epoch=int(row.get("branch_epoch", 0)),
            start_tick=tick,
            end_tick=tick + 1,
            stage=str(row.get("stage", "program")),
            entities=entities,
            measurement={"source_time_s": {"value": time, "available": True, "units": "s"}},
            detector_version="legacy_import_v1",
            source="offline",
            observability=str(row.get("observability", "privileged")),
            confidence=float(row.get("confidence", 1.0)),
            evidence_refs=("source_snapshot/events.jsonl",),
            api_call_id=row.get("api_call_id"),
            payload={"legacy": row},
        ).to_dict()
        if event_id_value in {item["event_id"] for item in result}:
            continue
        result.append(event)
        by_tick.setdefault(tick, []).append(event_id_value)
    return result, by_tick


def import_native_episode(source: str | os.PathLike[str], output: str | os.PathLike[str], *, gpu: int | str = 0, kit_index: int = 0, command: tuple[str, ...] = ()) -> dict[str, Any]:
    """Import one existing Isaac logistics episode into a fresh EAL bundle."""

    source_path = Path(source).resolve()
    if not source_path.is_dir():
        raise NativeImportError(f"source directory does not exist: {source_path}")
    metadata_path = source_path / "episode.json"
    if not metadata_path.is_file():
        raise NativeImportError("source episode.json is required")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise NativeImportError("episode.json must be an object")
    output_path = Path(output)
    if output_path.exists():
        raise FileExistsError(output_path)
    source_files = _source_manifest(source_path)
    source_digest = sha256({"root": str(source_path), "files": source_files})
    trajectory, trajectory_coverage = _load_trajectory(source_path)
    physics_rows = _read_jsonl(source_path / "physics.jsonl")
    if not trajectory and not physics_rows:
        raise NativeImportError("trajectory.npz or physics.jsonl is required")
    times = [float(row.get("time", index)) for index, row in enumerate(trajectory)]
    if not times:
        times = [float(row.get("time", index)) for index, row in enumerate(physics_rows)]
    events, events_by_tick = _event_rows(_read_jsonl(source_path / "events.jsonl"), attempt_id="pending", times=times)

    run_id = output_path.name
    episode_id = f"ep_{source_digest.split(':', 1)[-1][:20]}"
    attempt_id = f"{episode_id}_a000"
    # Event IDs depend on the final attempt ID; regenerate once it is known.
    events, events_by_tick = _event_rows(_read_jsonl(source_path / "events.jsonl"), attempt_id=attempt_id, times=times)
    stage_sha = str(metadata.get("stage_sha256") or "sha256:unknown")
    if not stage_sha.startswith("sha256:"):
        stage_sha = "sha256:" + stage_sha
    gaps = {
        "requested_action": {"available": False, "reason": "source_trajectory_has_no_pre_step_requested_action"},
        "clipped_action": {"available": False, "reason": "source_trajectory_has_no_controller_clipped_action"},
        "controller_apply_boundary": {"available": False, "reason": "legacy_trajectory_sampling_boundary"},
        "checkpoint": {"available": False, "reason": "source_recording_has_no_checkpoint_contract"},
        "ego_media": {"available": any((source_path / name).exists() for name in ("ego_rgb", "ego_rgb.mp4", "rgb.mp4")), "reason": "not_imported"},
    }
    run_manifest = RunManifest(
        run_id=run_id,
        status=RunStatus.NATIVE_VALIDATION_PENDING,
        engine={"name": "isaac_logistics", "version": str(metadata.get("backend", "legacy_recording"))},
        task_ids=(str(metadata.get("task", "unknown")),),
        scene_ids=(str(metadata.get("scene", "unknown")),),
        embodiments=(str(metadata.get("embodiment", "unknown")),),
        config_sha256=sha256({"source_digest": source_digest, "stage_sha256": stage_sha}),
        stage_sha256=stage_sha,
        determinism_tier="T2_task_event_equivalent",
        command=command,
        worker={"gpu": gpu, "kit_index": kit_index, "source_python": metadata.get("python")},
        provenance={"source_fidelity": "sampled_legacy", "native_validation": "native_validation_pending", "source_digest": source_digest},
    )
    run = RunRecorder(output_path.parent, run_id, manifest=run_manifest)
    episode = run.episode(
        episode_id,
        manifest=EpisodeManifest(
            episode_id=episode_id,
            run_id=run_id,
            episode_key=sha256({"source_digest": source_digest, "stage_sha256": stage_sha, "target": metadata.get("target")}),
            task={"id": metadata.get("task", "unknown"), "source_sha256": source_files.get("episode.json", {}).get("sha256")},
            scene={"id": metadata.get("scene", "unknown"), "stage_sha256": stage_sha, "validation_status": "native_validation_pending", "validation_evidence_ref": "import_manifest.json"},
            embodiment={"id": metadata.get("embodiment", "unknown")},
            initial_state_hash=sha256({"source": source_digest, "first_physics": physics_rows[0] if physics_rows else None}),
            grader={"profile": metadata.get("judgement_profile", "unknown"), "sha256": metadata.get("judgement_profile_sha256")},
            observation_contract={"policy_channels": metadata.get("knowledge", {}).get("observation_channels", []), "source_fidelity": "sampled"},
            status=EpisodeStatus.NATIVE_VALIDATION_PENDING,
            outcome=None,
        ),
    )
    attempt = episode.attempt(
        attempt_id,
        manifest=AttemptManifest(
            attempt_id=attempt_id,
            episode_id=episode_id,
            attempt_kind="initial",
            status=AttemptStatus.VALID,
            valid_for_metrics=False,
            validity_reason="native_controller_pre_step_action_unavailable",
            action_schema="fede.eal.action.v1",
            evaluation_result={"status": "native_validation_pending", "source_fidelity": "sampled_legacy"},
            cost={"native_actions": len(times), "source_physics_rows": len(physics_rows)},
        ),
    )
    for name in ("episode.json", "trajectory.npz", "physics.jsonl", "events.jsonl"):
        source_file = source_path / name
        if source_file.is_file():
            target = f"source_snapshot/{name}"
            attempt.write_bytes(target, source_file.read_bytes())
    attempt.write_json("import_manifest.json", {
        "schema": "fede.eal.native_import.v1",
        "source_root": str(source_path),
        "source_files": source_files,
        "source_digest": source_digest,
        "source_fidelity": "sampled_legacy",
        "coverage_gaps": gaps,
        "trajectory": trajectory_coverage,
        "physics_rows": len(physics_rows),
        "event_rows": len(events),
        "native_validation": "native_validation_pending",
    }, validate=False)
    for row in events:
        attempt.append_event(row)
    # Physics rows are authoritative for world facts; trajectory commands are
    # the sampled action stream.  A missing side is represented explicitly.
    count = max(len(trajectory), len(physics_rows))
    # EAL uses a T+1 state convention.  Legacy recordings have one sampled
    # state per command, so duplicate the final sample as an explicit post
    # boundary and mark the cadence as sampled rather than inventing a new
    # physics state.
    for index in range(count + 1):
        source_index = min(index, max(count - 1, 0))
        traj = trajectory[source_index] if source_index < len(trajectory) else {}
        phys = physics_rows[source_index] if source_index < len(physics_rows) else {}
        sim_time = float(traj.get("time", phys.get("time", index)))
        sample_id = f"obs_{attempt_id}_{index:08d}"
        world = {
            "source_fidelity": "sampled",
            "physics": phys,
            "available": bool(phys),
            "physics_row_index": source_index if phys else None,
        }
        robot = {
            "source_fidelity": "sampled",
            "base_pose": traj.get("base_pose"),
            "joint_positions": traj.get("joint_positions"),
            "joint_velocities": traj.get("joint_velocities"),
            "measured_efforts": traj.get("measured_efforts"),
            "available": bool(traj),
        }
        attempt.append_jsonl("observations.jsonl", {
            "schema": "fede.eal.observation.v1",
            "sample_id": sample_id,
            "attempt_id": attempt_id,
            "branch_epoch": int(phys.get("epoch", 0)),
            "local_tick": index,
            "physics_tick": index,
            "sim_time": sim_time,
            "world_fact": world,
            "robot_observable": robot,
            "availability": {"world_fact": bool(phys), "robot_observable": bool(traj), "ego_rgb": False, "depth": False, "semantic": False},
            "source_fidelity": "sampled",
        })
        if index >= count:
            continue
        action = {
            "schema": "fede.eal.action.v1",
            "branch_epoch": int(phys.get("epoch", 0)),
            "attempt_id": attempt_id,
            "action_index": index,
            "native_action_index": index,
            "local_tick": index,
            "physics_tick": index,
            "physics_tick_start": index,
            "physics_tick_end": index + 1,
            "control_tick": index,
            "pre_sample_id": f"obs_{attempt_id}_{index:08d}",
            "post_sample_id": f"obs_{attempt_id}_{index + 1:08d}",
            "action_hold_ticks": 1,
            "hold_ticks": 1,
            "observation_sample_id": sample_id,
            "observation_ref": {"ref": f"observations.jsonl#{sample_id}"},
            "world_fact_ref": {"ref": f"observations.jsonl#{sample_id}/world_fact"},
            "robot_observable_ref": {"ref": f"observations.jsonl#{sample_id}/robot_observable"},
            "requested": {"available": False, "reason": gaps["requested_action"]["reason"]},
            "clipped": {"available": False, "reason": gaps["clipped_action"]["reason"]},
            "applied": {"base_velocity": traj.get("command_base_velocity"), "arm_targets": traj.get("command_arm_targets"), "hand_targets": traj.get("command_hand_targets"), "source": traj.get("command_source")},
            "source": "legacy_import",
            "action_timing": "unknown_legacy_sample_boundary",
            "event_ids": events_by_tick.get(index, []),
            "action_status": "applied" if traj else "skipped",
            "valid": bool(traj),
        }
        attempt.append_action(action)
    attempt.seal()
    episode.seal()
    marker = run.seal()
    return {
        "status": "native_validation_pending",
        "failure_class": "native_controller_pre_step_unavailable",
        "output_path": str(output_path),
        "run_id": run_id,
        "episode_id": episode_id,
        "attempt_id": attempt_id,
        "stage_sha": stage_sha,
        "source_digest": source_digest,
        "coverage_gaps": gaps,
        "marker": marker,
    }


__all__ = ["NativeImportError", "import_native_episode"]
