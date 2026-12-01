"""Native applied-action Parquet shards and a strict training-consumer loader.

Unlike a next-state proxy, each row retains the requested and applied command,
its actual interval, and the exact pre/post sample identities. Online inputs
are built using a small numeric/media allowlist; posthoc/native facts are labels.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from fede.annotations import (
    action_interval,
    annotate_attempt,
    classify_result,
    digest,
    native_script_events,
    validate_annotation,
)

DATASET_SCHEMA = "fede.continuous.dataset.v1"
VIEWS = {"success_imitation", "recovery", "failure_value", "offline_teacher"}


@dataclass(frozen=True)
class ActionSchema:
    control_mode: str
    units: str
    coordinate_frame: str
    joint_order: tuple[str, ...]
    applied_field: str
    physics_hz: float
    sampling_policy: str = "every_native_action_edge"
    action_timing: str = "pre_physics_step"

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ActionSchema:
        result = cls(**{**value, "joint_order": tuple(value.get("joint_order", ()))})
        expected = {"articulation_joint_efforts": ("joint_efforts", "N*m"),
                    "joint_position": ("joint_positions", "rad"),
                    "joint_velocity": ("joint_velocities", "rad/s")}
        if result.control_mode not in expected or (result.applied_field, result.units) != expected[result.control_mode]:
            raise ValueError("control_mode/applied_field/units are inconsistent")
        if result.coordinate_frame != "joint" or not result.joint_order or any(
                not isinstance(j, str) or not j for j in result.joint_order):
            raise ValueError("explicit joint coordinate frame and joint_order required")
        if len(set(result.joint_order)) != len(result.joint_order):
            raise ValueError("duplicate joints in action schema")
        if type(result.physics_hz) not in (int, float) or not math.isfinite(result.physics_hz) or result.physics_hz <= 0:
            raise ValueError("positive physics_hz required")
        if result.sampling_policy != "every_native_action_edge" or result.action_timing != "pre_physics_step":
            raise ValueError("export does not discard command changes or shift control timing")
        return result

    def to_dict(self):
        value = asdict(self)
        value["joint_order"] = list(self.joint_order)
        return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_eal_attempt(path: str | Path, *, action_schema: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Read and verify a sealed EAL attempt. Unknown action semantics fail closed.

    Old bundles without an explicit joint-order contract require a supplied
    schema verified against their pinned runtime; indexes are never invented.
    """
    from fede.eal.recorder import read_finalized

    source = Path(path).resolve()
    receipt = read_finalized(source)
    metadata = json.loads((source / "attempt.json").read_text())
    result = json.loads((source / "execution_result.json").read_text())
    actions = _jsonl(source / "action_edges.jsonl")
    observations = _jsonl(source / "observations.jsonl")
    if (source / "action_schema.json").exists():
        recorded_schema = json.loads((source / "action_schema.json").read_text())
        if action_schema is not None and ActionSchema.from_dict(action_schema) != ActionSchema.from_dict(recorded_schema):
            raise ValueError("supplied action schema cannot override the frozen native action schema")
        action_schema = recorded_schema
    if action_schema is None:
        action_schema = result.get("native_action_schema")
    if action_schema is None:
        raise ValueError("action_schema required: old EAL bundle does not freeze native joint order")
    schema = ActionSchema.from_dict(action_schema).to_dict()
    timestep = result.get("native_episode_context", {}).get("physics_timestep_s")
    if timestep is not None and not math.isclose(schema["physics_hz"] * timestep, 1., rel_tol=1e-8):
        raise ValueError("action schema frequency differs from the native physics timestep")
    alignment = json.loads((source / "alignment.json").read_text()) if (source / "alignment.json").exists() else {}
    # Native EAL events use attempt-local ticks; the training/annotation
    # contract uses global physics ticks. Keep the original interval alongside.
    origin = observations[0]["physics_tick"] - observations[0]["local_tick"] if observations else 0
    events = [{**event, "source_start_tick": event["start_tick"], "source_end_tick": event["end_tick"],
               "start_tick": event["start_tick"] + origin, "end_tick": event["end_tick"] + origin,
               "source_tick_domain": "attempt_local_tick"} for event in result.get("events", [])]
    events.extend(native_script_events(actions, result.get("evaluator_input_journal", {}).get("inputs", [])))
    context = result.get("native_episode_context", {})
    recovery_count = result.get("task_verdict", {}).get("recovery_attempts", 0)
    recovery_count = recovery_count if type(recovery_count) is int and recovery_count > 0 else 0
    scene = context.get("scene_manifest", {})
    # Historical EAL episode_id can be derived only from the scene hash and
    # repeat across resets. Keep it, but derive an import root identity from
    # the immutable source bundle location instead of merging physical roots.
    binding = result.get("execution_binding", {})
    root = binding.get("physical_episode_id") or result.get("physical_episode_id") or metadata.get("physical_episode_id")
    if root is None:
        root = "native:" + digest({"source_bundle": str(source), "episode_id": metadata["episode_id"]}).split(":", 1)[1]
    return {**metadata, **binding, "execution_binding": binding, "physical_episode_id": root, "result": result,
        "physical_root_identity_source": "explicit" if binding or result.get("physical_episode_id") or metadata.get("physical_episode_id") else "legacy_distinct_bundle_import",
        "scene_asset_family": scene.get("metadata", {}).get("asset_family") or scene.get("scene_content_hash"),
        "task_id": context.get("task_id", scene.get("task", {}).get("id")),
        "actions": actions, "observations": observations, "events": events,
        "media_delivery": _jsonl(source / "ego_delivery.jsonl"), "action_schema": schema,
        "source_root": str(source), "source_receipt_hash": receipt["manifest_sha256"],
        "physics_valid": bool(observations) and all(o.get("world_fact", {}).get("physics", {}).get("physics_valid") is True for o in observations),
        "sensor_alignment_valid": alignment.get("status") == "valid", "artifact_completeness": True,
        "recovery_count": recovery_count,
        "recovery_mode": "checkpoint_branch" if metadata.get("checkpoint_id") else "live_continue" if recovery_count else "none"}


def _vector(value, dimension: int, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != dimension or any(
            type(x) not in (int, float) or not math.isfinite(x) for x in value):
        raise ValueError(name + " must be a finite vector in the frozen joint order")
    return [float(x) for x in value]


def _online_input(observation, dimension):
    """No free text, program comments, retrieval, world facts or future labels."""
    robot = observation.get("robot_observable", {})
    result = {}
    for name in ("joint_positions", "joint_velocities"):
        if name in robot:
            result[name] = _vector(robot[name], dimension, name)
    if "joint_positions" not in result:
        raise ValueError("online export requires recorded robot-observable joint_positions")
    return result


def _groups(records, *, unseen_task=False):
    """Connected components prevent sibling/root/near-duplicate leakage."""
    parent = list(range(len(records)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    for i, row in enumerate(records):
        root = row.get("physical_episode_id", row.get("episode_id"))
        if not root:
            raise ValueError("physical_episode_id required for split grouping")
        keys = [("root", root)]
        for name in ("lineage_group", "checkpoint_lineage", "near_duplicate_group", "scene_asset_family"):
            if row.get(name):
                keys.append((name, row[name]))
        if unseen_task:
            for name in ("task_id", "program_lineage"):
                if not row.get(name):
                    raise ValueError("unseen-task split requires task_id and program_lineage")
                keys.append((name, row[name]))
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            seen[key] = i
    members = {}
    for i, row in enumerate(records):
        members.setdefault(find(i), []).append(str(row.get("physical_episode_id", row.get("episode_id"))))
    return [digest(sorted(set(members[find(i)]))) for i in range(len(records))]


def training_eligibility(record, *, annotation=None):
    result = classify_result(record)
    reasons = []
    for field in ("physics_valid", "sensor_alignment_valid", "artifact_completeness"):
        if record.get(field) is not True:
            reasons.append(field + "_unverified")
    if not result["execution_valid"] or not result["native_action_count"]:
        reasons.append("no_valid_physical_actions")
    if record.get("recovery_mode") == "checkpoint_branch" and record.get("replay_verified") is not True:
        reasons.append("checkpoint_continuity_unverified")
    if annotation is None:
        reasons.append("annotation_missing")
    else:
        validate_annotation(annotation, record)
    valid = not reasons
    return {"training_eligibility_by_view": {
        "success_imitation": valid and result["task_success"] is True,
        "recovery": valid and record.get("recovery_mode") in {"live_continue", "checkpoint_branch"},
        "failure_value": valid and (result["task_success"] is not None or result["truncated"]),
        "offline_teacher": valid}, "exclusion_reasons": reasons}


def _file_hash(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return "sha256:" + value.hexdigest()


def _media(record, observation, action_tick, target, *, max_frame_age_ticks):
    # Capture and availability are distinct. Legacy EAL delivery records expose
    # a synchronous physics_tick; that assumption is recorded in the output.
    candidates = [r for r in record.get("media_delivery", []) if
        r.get("capture_tick", r.get("physics_tick", math.inf)) <= action_tick and
        r.get("available_at_tick", r.get("physics_tick", math.inf)) <= action_tick]
    if not candidates:
        return None
    delivery = max(candidates, key=lambda r: r.get("capture_tick", r.get("physics_tick")))
    capture = delivery.get("capture_tick", delivery.get("physics_tick"))
    available = delivery.get("available_at_tick", delivery.get("physics_tick"))
    if action_tick - capture > max_frame_age_ticks:
        return None
    ref = (delivery.get("ego_image") or {}).get("ref")
    if not ref:
        return None
    root = Path(record["source_root"]).resolve()
    source = (root / ref).resolve()
    if not source.is_relative_to(root) or not source.is_file():
        raise ValueError("media reference escapes source bundle or is missing")
    file_hash = _file_hash(source)
    relative = "media/" + file_hash.split(":", 1)[1] + source.suffix
    destination = target / relative
    destination.parent.mkdir(exist_ok=True)
    if not destination.exists():
        shutil.copyfile(source, destination)
    return {"ref": relative, "sha256": file_hash, "capture_tick": capture,
        "available_at_tick": available, "frame_age_ticks": action_tick - capture,
        "delivered_to_control": delivery.get("delivered_to_control") is True,
        "timing_source": "explicit" if "available_at_tick" in delivery else "legacy_synchronous_native_delivery"}


def export_dataset(records: Iterable[Mapping[str, Any]], output: str | Path, *,
                   view: str = "failure_value", max_frame_age_ticks: int = 250,
                   require_images: bool = False, unseen_task: bool = False) -> Path:
    """Export eligible action edges; retain exclusions in a dataset card.

    No action subsampling is performed. Distinct action schemas have distinct
    shards, and connected physical/scene lineages always share a split.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if view not in VIEWS or type(max_frame_age_ticks) is not int or max_frame_age_ticks < 0:
        raise ValueError("invalid view or frame age policy")
    source_records = list(records)
    if not source_records:
        raise ValueError("at least one source attempt required")
    target = Path(output).resolve()
    if target.exists():
        raise FileExistsError(target)
    # Validate raw/annotation/action contracts before creating an output.
    prepared = []
    for record in source_records:
        annotation = record.get("annotation") or annotate_attempt(record)
        eligibility = training_eligibility(record, annotation=annotation)
        schema = ActionSchema.from_dict(record["action_schema"])
        for action in record.get("actions", []):
            _vector(action.get("applied", {}).get(schema.applied_field), len(schema.joint_order), "applied action")
            _vector(action.get("requested", {}).get(schema.applied_field), len(schema.joint_order), "requested action")
        prepared.append((annotation, eligibility, schema))
    groups = _groups(source_records, unseen_task=unseen_task)
    target.mkdir(parents=True)
    (target / "shards").mkdir()
    inventory, files, total_rows = [], {}, 0
    for index, (record, (annotation, eligibility, schema), group) in enumerate(zip(source_records, prepared, groups)):
        status = classify_result(record)
        row = {"attempt_id": record["attempt_id"], "physical_episode_id": record.get("physical_episode_id", record.get("episode_id")),
            "source_receipt_hash": record.get("source_receipt_hash"), "group": group,
            "split": ("train" if int(group[-8:], 16) % 10 < 8 else "validation" if int(group[-8:], 16) % 10 == 8 else "test"),
            "annotation_revision": annotation["annotation_revision"], **status, **eligibility}
        if not eligibility["training_eligibility_by_view"][view]:
            row["exported_rows"] = 0
            inventory.append(row)
            continue
        observations = {o["sample_id"]: o for o in record["observations"]}
        has_failure_evidence = any(e.get("level") in {"failure", "error", "critical"} for e in record.get("events", []))
        batch = []
        for n, (action, segment) in enumerate(zip(record["actions"], annotation["segments"])):
            start, end = action_interval(action)
            pre, post = observations[action["pre_sample_id"]], observations[action["post_sample_id"]]
            if "sim_time" in pre and "sim_time" in post and not math.isclose(
                    post["sim_time"] - pre["sim_time"], (end - start) / schema.physics_hz,
                    rel_tol=1e-5, abs_tol=1e-8):
                raise ValueError("native observation time differs from action schema duration")
            online = _online_input(pre, len(schema.joint_order))
            image = _media(record, pre, start, target, max_frame_age_ticks=max_frame_age_ticks)
            if require_images and image is None:
                raise ValueError("required past RGB frame missing or stale")
            if image:
                online["ego_image"] = image
            inputs = online if view != "offline_teacher" else {"robot_observable": online, "world_fact": pre.get("world_fact", {})}
            local_positive = segment.get("imitation_eligible") is True
            # A recovery's failing prefix is never blanket positive BC.
            mask = float((status["outcome"] == "first_success" and not has_failure_evidence
                          and segment.get("failure_type") is None) or local_positive)
            final = n == len(record["actions"]) - 1
            label = {"segment": segment, "native_result": status, "post_sample_id": post["sample_id"],
                     "teacher_fact_source": "native_world_fact", "view": view}
            batch.append({"attempt_id": record["attempt_id"], "physical_episode_id": row["physical_episode_id"],
                "start_tick": start, "end_tick": end, "hold_ticks": end - start,
                "dt_seconds": (end - start) / schema.physics_hz, "pre_sample_id": pre["sample_id"], "post_sample_id": post["sample_id"],
                "action_requested": _vector(action["requested"][schema.applied_field], len(schema.joint_order), "requested"),
                "action_applied": _vector(action["applied"][schema.applied_field], len(schema.joint_order), "applied"),
                "observation_state": online["joint_positions"],
                "input_json": json.dumps(inputs, sort_keys=True, allow_nan=False),
                "label_json": json.dumps(label, sort_keys=True, allow_nan=False),
                "imitation_mask": mask, "terminated": bool(final and status["terminated"]),
                "truncated": bool(final and status["truncated"]),
                "termination_reason": status["termination_reason"] if final else None,
                "bootstrap_mask": 0.0 if final and status["terminated"] else 1.0})
        schema_hash = digest(schema.to_dict())
        relative = f"shards/{schema_hash.split(':')[1][:16]}/attempt-{index:06d}.parquet"
        destination = target / relative
        destination.parent.mkdir(exist_ok=True)
        table = pa.Table.from_pylist(batch)
        pq.write_table(table, destination)
        files[relative] = _file_hash(destination)
        row.update(shard=relative, action_schema=schema.to_dict(), action_schema_hash=schema_hash, exported_rows=len(batch))
        inventory.append(row)
        total_rows += len(batch)
    for media in sorted((target / "media").glob("*")) if (target / "media").exists() else []:
        files[str(media.relative_to(target))] = _file_hash(media)
    card = {"schema": DATASET_SCHEMA, "view": view, "source_attempts": len(source_records),
        "exported_rows": total_rows, "inventory": inventory, "files": files,
        "online_input_allowlist": ["joint_positions", "joint_velocities", "ego_image"],
        "world_fact_location": "teacher labels, plus inputs only for explicit offline_teacher view",
        "max_frame_age_ticks": max_frame_age_ticks, "missing_frame_policy": "reject" if require_images else "explicit_absence",
        "action_sampling": "every_native_action_edge", "split_policy": "connected_physical_and_scene_lineage",
        "generalization_claim": "unseen_task_and_program" if unseen_task else "new_initial_states_only",
        "success_and_failure_separated_from_quality": True}
    card["dataset_hash"] = digest(card)
    (target / "dataset_card.json").write_text(json.dumps(card, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return target


class ContinuousDataset:
    """A small real Parquet consumer; validates integrity and action/time semantics."""

    def __init__(self, path: str | Path, *, split: str | None = None):
        import pyarrow.parquet as pq

        self.root = Path(path).resolve()
        self.card = json.loads((self.root / "dataset_card.json").read_text())
        if self.card.get("schema") != DATASET_SCHEMA or self.card.get("dataset_hash") != digest({k: v for k, v in self.card.items() if k != "dataset_hash"}):
            raise ValueError("dataset card hash/schema mismatch")
        for relative, expected in self.card["files"].items():
            source = (self.root / relative).resolve()
            if not source.is_relative_to(self.root) or _file_hash(source) != expected:
                raise ValueError("dataset artifact hash mismatch")
        self.rows = []
        for attempt in self.card["inventory"]:
            if not attempt.get("shard") or split is not None and attempt["split"] != split:
                continue
            schema = ActionSchema.from_dict(attempt["action_schema"])
            for row in pq.read_table(self.root / attempt["shard"]).to_pylist():
                _vector(row["action_applied"], len(schema.joint_order), "applied")
                _vector(row["action_requested"], len(schema.joint_order), "requested")
                if (row["end_tick"] - row["start_tick"] != row["hold_ticks"]
                        or not math.isclose(row["dt_seconds"], row["hold_ticks"] / schema.physics_hz)):
                    raise ValueError("loader action duration mismatch")
                row["inputs"] = json.loads(row.pop("input_json"))
                row["labels"] = json.loads(row.pop("label_json"))
                row["action_schema"] = schema.to_dict()
                self.rows.append(row)
        if split is None and len(self.rows) != self.card["exported_rows"]:
            raise ValueError("dataset row inventory mismatch")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def image(self, index):
        from PIL import Image

        inputs = self.rows[index]["inputs"]
        image = inputs.get("ego_image", inputs.get("robot_observable", {}).get("ego_image"))
        if not image:
            return None
        path = (self.root / image["ref"]).resolve()
        if not path.is_relative_to(self.root) or self.card["files"].get(image["ref"]) != image.get("sha256"):
            raise ValueError("image reference lacks a dataset artifact binding")
        with Image.open(path) as pixels:
            return pixels.copy()
