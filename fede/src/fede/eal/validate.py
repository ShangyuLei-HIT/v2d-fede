"""Offline integrity, privacy and causal validation for EaL bundles."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from .schema import is_safe_ref, validate_document


class ValidationError(ValueError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def validate_jsonl(path: str | os.PathLike[str]) -> dict[str, Any]:
    target = Path(path)
    rows = 0
    event_ids: set[str] = set()
    with target.open("rb") as handle:
        for line_no, raw in enumerate(handle, 1):
            if not raw.endswith(b"\n"):
                raise ValidationError(f"{target}: row {line_no} has no LF terminator")
            try:
                value = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValidationError(f"{target}: invalid JSONL row {line_no}") from exc
            if not isinstance(value, dict):
                raise ValidationError(f"{target}: row {line_no} is not an object")
            _finite(value, f"{target}:{line_no}")
            event_id = value.get("event_id")
            if event_id is not None:
                if event_id in event_ids:
                    raise ValidationError(f"duplicate event_id: {event_id}")
                event_ids.add(str(event_id))
            rows += 1
    return {"path": str(target), "rows": rows, "event_ids": len(event_ids), "sha256": _sha256(target)}


def _finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValidationError(f"non-finite value at {path}")
    if isinstance(value, Mapping):
        for key, child in value.items():
            _finite(child, f"{path}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            _finite(child, f"{path}[{index}]")


def validate_manifest(bundle: str | os.PathLike[str]) -> dict[str, Any]:
    root = Path(bundle).resolve()
    marker = root / "FINALIZED"
    if not marker.exists():
        raise ValidationError("bundle is not finalized")
    try:
        finalized = json.loads(marker.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError("invalid FINALIZED marker") from exc
    manifest_path = root / "file_manifest.json"
    if not manifest_path.is_file():
        raise ValidationError("file_manifest.json is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError("invalid file_manifest.json") from exc
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValidationError("file_manifest.json has no file manifest")
    checked: dict[str, str] = {}
    for rel, expected in files.items():
        if not is_safe_ref(rel):
            raise ValidationError(f"unsafe manifest path: {rel}")
        path = root / PurePosixPath(rel)
        if not path.is_file() or path.is_symlink():
            raise ValidationError(f"manifest file missing or symlink: {rel}")
        actual = _sha256(path)
        expected_hash = expected.get("sha256") if isinstance(expected, Mapping) else expected
        if actual != expected_hash:
            raise ValidationError(f"manifest hash mismatch: {rel}")
        if isinstance(expected, Mapping) and int(expected.get("bytes", path.stat().st_size)) != path.stat().st_size:
            raise ValidationError(f"manifest byte count mismatch: {rel}")
        checked[rel] = {"path": rel, "bytes": path.stat().st_size, "sha256": actual}
    rows = [checked[key] for key in sorted(checked)]
    manifest_bytes = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    actual_digest = "sha256:" + hashlib.sha256(manifest_bytes).hexdigest()
    expected_digest = finalized.get("manifest_sha256") or manifest.get("bundle_sha256")
    if expected_digest != actual_digest:
        raise ValidationError("manifest digest mismatch")
    # Scene contracts are nested in the existing v1 episode envelope. Historical
    # envelopes without these fields keep their original reader path.
    for rel in checked:
        if Path(rel).name != "episode.json":
            continue
        episode_path = root / rel
        episode = json.loads(episode_path.read_text())
        scene = episode.get("scene", {})
        if "scene_content_hash" not in scene:
            continue
        from .scenes.contracts import validate_scene_manifest, verify_manifest_files
        for name in ("scene_manifest_ref", "dependency_index_ref"):
            if not is_safe_ref(scene.get(name, "")):
                raise ValidationError("procedural scene is missing a safe " + name)
        contract_path = episode_path.parent / scene["scene_manifest_ref"]
        index_path = episode_path.parent / scene["dependency_index_ref"]
        if not contract_path.is_file() or not index_path.is_file():
            raise ValidationError("procedural scene contract/dependency index missing")
        contract = validate_scene_manifest(json.loads(contract_path.read_text()))
        index = json.loads(index_path.read_text())
        for key in ("scene_content_hash", "scene_spec_hash", "initialization_spec_hash"):
            if contract[key] != scene.get(key):
                raise ValidationError("procedural episode binding differs: " + key)
        if (index.get("schema") != "fede.eal.scene_dependencies.v1"
                or index.get("scene_content_hash") != contract["scene_content_hash"]
                or index.get("files") != contract["files"] or not index.get("storage_commitment")):
            raise ValidationError("procedural dependency index differs from scene closure")
        verify_manifest_files(contract, index["root"])
    return {"status": "valid", "files": len(checked), "manifest_sha256": actual_digest}


def validate_contracts(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    count = 0
    for row in rows:
        validate_document(row)
        count += 1
    return {"status": "valid", "rows": count}


def check_action_alignment(
    rows: Iterable[Mapping[str, Any]],
    *,
    observations: Iterable[Mapping[str, Any]] | None = None,
    events: Iterable[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate native action edges and their pre/post evidence.

    The old gate only checked that a ``ref`` string was present.  That allowed
    a dangling observation reference (or an event from another branch) to be
    reported as a valid physics edge.  Callers that have the JSONL rows pass
    them through ``observations``/``events``; the lightweight reference checks
    remain available for streaming writers before those files are flushed.
    """

    from .native_history_stream import is_disk_sequence, bounded_alignment
    if is_disk_sequence(rows) or is_disk_sequence(observations):
        return bounded_alignment(rows,observations=observations,events=events or [])
    rows = list(rows)
    seen: set[int] = set()
    previous_tick = -1
    observation_map = {
        str(row.get("sample_id")): row
        for row in (observations or ())
        if row.get("sample_id") is not None
    }
    event_ids = {
        str(row.get("event_id"))
        for row in (events or ())
        if row.get("event_id") is not None
    }
    previous_index = -1
    previous_epoch: int | None = None
    for row_number, row in enumerate(rows, 1):
        index = int(row.get("native_action_index", -1))
        if index < 0:
            raise ValidationError(f"action row {row_number} has no native_action_index")
        if index in seen:
            raise ValidationError(f"duplicate native action index: {index}")
        if index <= previous_index:
            raise ValidationError("native action index is not monotonic")
        seen.add(index)
        start = int(row.get("physics_tick_start", 0))
        end = int(row.get("physics_tick_end", start))
        hold = int(row.get("hold_ticks", row.get("action_hold_ticks", end - start)))
        if end < start or end - start != hold or hold < 1 or start < previous_tick:
            raise ValidationError("non-monotonic action ticks")
        epoch = int(row.get("branch_epoch", 0))
        if previous_epoch is not None and epoch < previous_epoch:
            raise ValidationError("branch_epoch moved backwards")
        if row.get("action_status") == "applied":
            for ref in (row.get("observation_ref"), row.get("world_fact_ref"), row.get("robot_observable_ref")):
                if not isinstance(ref, Mapping) or not ref.get("ref"):
                    raise ValidationError("applied action is missing evidence reference")
            for name in ("requested", "clipped", "applied"):
                if not isinstance(row.get(name), Mapping):
                    raise ValidationError(f"applied action is missing {name} command")
            pre_id, post_id = row.get("pre_sample_id"), row.get("post_sample_id")
            if not pre_id or not post_id:
                raise ValidationError("applied action is missing pre/post sample IDs")
            if observation_map:
                if str(pre_id) not in observation_map or str(post_id) not in observation_map:
                    raise ValidationError(f"action row {row_number} has dangling observation ref")
                pre, post = observation_map[str(pre_id)], observation_map[str(post_id)]
                if int(pre.get("branch_epoch", epoch)) != epoch or int(post.get("branch_epoch", epoch)) != epoch:
                    raise ValidationError("action observation crosses branch epoch")
                pre_tick = int(pre.get("physics_tick", pre.get("local_tick", start)))
                post_tick = int(post.get("physics_tick", post.get("local_tick", end)))
                if pre_tick != start or post_tick != end:
                    raise ValidationError("action pre/post physics ticks do not match edge")
            attached_events = tuple(row.get("event_ids", ()) or ())
            if attached_events and events is not None and (not event_ids or any(str(event_id) not in event_ids for event_id in attached_events)):
                raise ValidationError(f"action row {row_number} has dangling event ref")
        previous_index = index
        previous_tick = end
        previous_epoch = epoch
    return {"status": "valid", "actions": len(rows)}


def privacy_gate(rows: Iterable[Mapping[str, Any]], *, include_privileged: bool = False) -> dict[str, Any]:
    leaks: list[Any] = []

    def _contains(value: Any, names: set[str]) -> bool:
        if isinstance(value, Mapping):
            return any(str(key) in names or _contains(child, names) for key, child in value.items())
        if isinstance(value, (list, tuple)):
            return any(_contains(child, names) for child in value)
        return False

    for row in rows:
        channel = row.get("channel")
        policy_channel = channel in {"robot_observable", "policy", "robot_observable_export"}
        if policy_channel and _contains(row, {"world_fact", "contact_matrix", "grader_result", "private_grader", "privileged_hint"}):
            leaks.append(row.get("sample_id", "unknown"))
        if not include_privileged and (_contains(row, {"privileged_inputs_used", "world_fact", "contact_matrix", "private_grader"}) and policy_channel):
            leaks.append(row.get("sample_id", "unknown"))
    if leaks:
        raise ValidationError(f"privileged data leaked into policy view: {leaks}")
    return {"status": "valid", "unauthorized_reads": 0}


def causal_gate(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Reject an observation that references a future tick."""

    violations = []
    for row in rows:
        tick = int(row.get("physics_tick", row.get("tick", 0)))
        cutoff = row.get("causal_cutoff_tick")
        if cutoff is not None and int(cutoff) > tick:
            violations.append(row.get("sample_id", "unknown"))
        source_max = row.get("source_max_tick")
        if source_max is not None and int(source_max) > tick:
            violations.append(row.get("sample_id", "unknown"))
        for ref in row.get("causal_refs", ()) or ():
            if isinstance(ref, Mapping) and int(ref.get("physics_tick", tick)) > tick:
                violations.append(row.get("sample_id", "unknown"))
    if violations:
        raise ValidationError(f"future observation reference: {violations}")
    return {"status": "valid", "violations": 0}


__all__ = ["ValidationError", "causal_gate", "check_action_alignment", "privacy_gate", "validate_contracts", "validate_jsonl", "validate_manifest"]

