"""Canonical EaL v1 contracts and a dependency-free schema registry.

The stage-one protocol deliberately keeps the wire format boring: UTF-8
canonical JSON, closed enum values, and explicit ``fede.eal.*.v1`` names.  A
small validator lives here so checking a bundle does not require the optional
``jsonschema`` package (and consequently cannot silently use a different
validator in a worker environment).

The older ``fede.*.v1`` documents are accepted by compatibility readers only;
this module never emits them.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import MISSING, dataclass, fields
from enum import Enum
from pathlib import PurePosixPath
from typing import Any, ClassVar

NAMESPACE = "fede.eal"
SCHEMA_VERSION = "v1"
MIGRATION_VERSION = "eal_migration_v1"


class SchemaError(ValueError):
    """Raised for an unknown schema or malformed canonical document."""


class _Enum(str, Enum):
    @classmethod
    def parse(cls, value: str | Enum):
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except (TypeError, ValueError) as exc:
            raise SchemaError(f"invalid {cls.__name__}: {value!r}") from exc


class RunStatus(_Enum):
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    ABORTED = "aborted"
    BLOCKED = "blocked"
    NATIVE_VALIDATION_PENDING = "native_validation_pending"
    UNAVAILABLE = "unavailable"


class EpisodeStatus(_Enum):
    RUNNING = "running"
    COMPLETE = "complete"
    INVALID = "invalid"
    INFRA_ERROR = "infra_error"
    NATIVE_VALIDATION_PENDING = "native_validation_pending"


class AttemptStatus(_Enum):
    RUNNING = "running"
    VALID = "valid"
    INVALID_SETUP = "invalid_setup"
    INVALID_VACUOUS = "invalid_vacuous"
    PHYSICS_INVALID = "physics_invalid"
    INFRA_ERROR = "infra_error"
    ABORTED = "aborted"


class CapabilityStatus(_Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    PARTIAL = "partial"
    BLOCKED_BY_RESOURCE = "blocked_by_resource"
    BLOCKED_BY_NATIVE_DEPENDENCY = "blocked_by_native_dependency"


class Outcome(_Enum):
    FIRST_SUCCESS = "first_success"
    EPISODE_RECOVERY_SUCCESS = "episode_recovery_success"
    CORRECTION_STILL_FAIL = "correction_still_fail"
    COMPLETE_FAIL = "complete_fail"


class AttemptKind(_Enum):
    INITIAL = "initial"
    RECOVERY = "recovery"
    CROSS_EPISODE_EVAL = "cross_episode_eval"


class ReplayMode(_Enum):
    OPEN_LOOP = "open_loop"
    CHECKPOINT_SUFFIX = "checkpoint_suffix"
    EXACT_STATE = "exact_state"


class ReplayStatus(_Enum):
    PASS = "pass"
    FAIL = "fail"
    NOT_VERIFIED = "not_verified"
    INFRA_ERROR = "infra_error"


class ActionStatus(_Enum):
    APPLIED = "applied"
    HELD = "held"
    SKIPPED = "skipped"
    APPLY_ERROR = "apply_error"
    PHYSICS_ERROR = "physics_error"
    POST_OBSERVE_ERROR = "post_observe_error"
    ABORTED = "aborted"
    NONE = "none"
    RESTORED = "restored"


class DeterminismTier(_Enum):
    T0_BITWISE = "T0_bitwise"
    T1_STATE_TOLERANCE = "T1_state_tolerance"
    T2_TASK_EVENT_EQUIVALENT = "T2_task_event_equivalent"
    T3_RENDER_ONLY = "T3_render_only"


def _normalise(value: Any) -> Any:
    """Return JSON-safe data, rejecting non-finite values and path escapes."""

    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "to_dict"):
        return _normalise(value.to_dict())
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SchemaError("non-finite numbers are not valid canonical JSON")
        # JSON has one zero.  This also makes hash values independent of the
        # sign bit produced by numpy/scipy calculations.
        return 0.0 if value == 0.0 else value
    if isinstance(value, Mapping):
        return {str(key): _normalise(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_normalise(item) for item in value]
    if isinstance(value, set):
        raise SchemaError("sets are not canonical JSON values")
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    # numpy scalars/arrays are intentionally not implicit here.  Callers must
    # make dtype and shape explicit in NPZ sidecars before sealing.
    raise SchemaError(f"unsupported canonical JSON value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    return json.dumps(
        _normalise(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def canonical_bytes(value: Any) -> bytes:
    return canonical_json(value).encode("utf-8")


def sha256(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_bytes(value)).hexdigest()


def _field_value(obj: Any) -> dict[str, Any]:
    return {f.name: _normalise(getattr(obj, f.name)) for f in fields(obj)}


@dataclass(frozen=True)
class EALContract:
    schema: ClassVar[str] = ""

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, **_field_value(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]):
        if not isinstance(data, Mapping):
            raise SchemaError(f"{cls.__name__} requires an object")
        raw = dict(data)
        if raw.pop("schema", cls.schema) != cls.schema:
            raise SchemaError(f"expected {cls.schema}, got {data.get('schema')!r}")
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - allowed)
        if unknown:
            raise SchemaError(f"unknown {cls.schema} fields: {', '.join(unknown)}")
        values: dict[str, Any] = {}
        enum_fields = {
            "status": (RunStatus, EpisodeStatus, AttemptStatus, ReplayStatus),
            "outcome": (Outcome,),
            "attempt_kind": (AttemptKind,),
            "mode": (ReplayMode,),
            "determinism_tier": (DeterminismTier,),
            "action_status": (ActionStatus,),
        }
        for f in fields(cls):
            if f.name in raw:
                value = raw[f.name]
                if f.name in enum_fields and value is not None:
                    matches = []
                    for enum_type in enum_fields[f.name]:
                        try:
                            matches.append(enum_type.parse(value))
                        except SchemaError:
                            continue
                    if not matches:
                        raise SchemaError(f"invalid {f.name}: {value!r}")
                    value = matches[0]
                values[f.name] = value
            elif f.default is not MISSING:
                values[f.name] = f.default
            elif f.default_factory is not MISSING:  # type: ignore[comparison-overlap]
                values[f.name] = f.default_factory()  # type: ignore[misc]
            else:
                raise SchemaError(f"missing {cls.schema} field: {f.name}")
        # Closed enums are parsed at the boundary.  Keeping enum values as
        # enums internally means an accidental ``"valid-ish"`` value cannot
        # enter a sealed bundle through a dataclass constructor/from_dict.
        enum_types = {
            "status": {
                RunManifest: RunStatus,
                EpisodeManifest: EpisodeStatus,
                AttemptManifest: AttemptStatus,
                ReplayReport: ReplayStatus,
            }.get(cls),
            "outcome": Outcome,
            "attempt_kind": AttemptKind,
            "mode": ReplayMode,
            "determinism_tier": DeterminismTier,
        }
        for name, enum_type in enum_types.items():
            if enum_type is not None and values.get(name) is not None:
                values[name] = enum_type.parse(values[name])
        return cls(**values)


@dataclass(frozen=True)
class RunManifest(EALContract):
    schema: ClassVar[str] = "fede.eal.run.v1"
    run_id: str = ""
    status: RunStatus | str = RunStatus.RUNNING
    parent_run_id: str | None = None
    git_sha: str | None = None
    code_hash: str | None = None
    engine: dict[str, Any] = None  # type: ignore[assignment]
    task_ids: tuple[str, ...] = ()
    scene_ids: tuple[str, ...] = ()
    embodiments: tuple[str, ...] = ()
    seed_policy: dict[str, Any] = None  # type: ignore[assignment]
    config_sha256: str | None = None
    grader: dict[str, Any] = None  # type: ignore[assignment]
    worker: dict[str, Any] = None  # type: ignore[assignment]
    started_at: str | None = None
    ended_at: str | None = None
    episodes: tuple[str, ...] = ()
    simulator: dict[str, Any] = None  # type: ignore[assignment]
    environment_lock: str | None = None
    stage_sha256: str | None = None
    asset_manifest: dict[str, Any] = None  # type: ignore[assignment]
    determinism_tier: str | None = None
    command: tuple[str, ...] = ()
    provenance: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        # Keep the wire representation as objects, never JSON null for maps.
        for name in ("engine", "seed_policy", "grader", "worker", "simulator", "asset_manifest", "provenance"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, {})


@dataclass(frozen=True)
class EpisodeManifest(EALContract):
    schema: ClassVar[str] = "fede.eal.episode.v1"
    episode_id: str = ""
    run_id: str = ""
    episode_key: str = ""
    task: dict[str, Any] = None  # type: ignore[assignment]
    scene: dict[str, Any] = None  # type: ignore[assignment]
    embodiment: dict[str, Any] = None  # type: ignore[assignment]
    initial_state_hash: str = ""
    rng_state_refs: dict[str, Any] = None  # type: ignore[assignment]
    grader: dict[str, Any] = None  # type: ignore[assignment]
    success_policy: dict[str, Any] = None  # type: ignore[assignment]
    observation_contract: dict[str, Any] = None  # type: ignore[assignment]
    root_attempt_ids: tuple[str, ...] = ()
    outcome: Outcome | str | None = None
    status: EpisodeStatus | str = EpisodeStatus.RUNNING

    def __post_init__(self) -> None:
        for name in ("task", "scene", "embodiment", "rng_state_refs", "grader", "success_policy", "observation_contract"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, {})


@dataclass(frozen=True)
class AttemptManifest(EALContract):
    schema: ClassVar[str] = "fede.eal.attempt.v1"
    attempt_id: str = ""
    episode_id: str = ""
    parent_attempt_id: str | None = None
    checkpoint_id: str | None = None
    attempt_kind: AttemptKind | str = AttemptKind.INITIAL
    branch_index: int = 0
    depth: int = 0
    scene_seed: int | None = None
    embodiment: str | None = None
    generator_version: str | None = None
    skill_version: str | None = None
    model_id: str | None = None
    prompt_hash: str | None = None
    raw_code_ref: str | None = None
    code_sha256: str | None = None
    action_schema: str = "fede.eal.action.v1"
    start_boundary: dict[str, Any] = None  # type: ignore[assignment]
    end_boundary: dict[str, Any] = None  # type: ignore[assignment]
    outcome: Outcome | str | None = None
    evaluation_result: dict[str, Any] | None = None
    status: AttemptStatus | str = AttemptStatus.RUNNING
    valid_for_metrics: bool = False
    validity_reason: str | None = None
    failure: dict[str, Any] | None = None
    stream_ref: str | None = None
    stream_sha256: str | None = None
    state_digest: str | None = None
    replay_report_ref: str | None = None
    privileged_inputs_used: tuple[str, ...] = ()
    cost: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        for name in ("start_boundary", "end_boundary", "cost"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, {})


@dataclass(frozen=True)
class CheckpointManifest(EALContract):
    schema: ClassVar[str] = "fede.eal.checkpoint.v1"
    checkpoint_id: str = ""
    source_attempt_id: str = ""
    episode_id: str = ""
    tick_domain: str = "local"
    branch_epoch: int = 0
    physics_tick: int = 0
    control_tick: int = 0
    local_tick: int = 0
    capture_boundary: str = "post_action"
    physics_state_digest: str = ""
    execution_context_digest: str = ""
    observation_digest: str = ""
    episode_spec_hash: str = ""
    rng_state_refs: dict[str, Any] = None  # type: ignore[assignment]
    replay_plan: tuple[dict[str, Any], ...] = ()
    restore_mode: str = "replay_prefix"
    robot_summary: dict[str, Any] = None  # type: ignore[assignment]
    frames: dict[str, Any] = None  # type: ignore[assignment]
    rule: str = "checkpoint_v1"
    nondeterminism_policy: str = "fail_if_untracked"

    def __post_init__(self) -> None:
        for name in ("rng_state_refs", "robot_summary", "frames"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, {})


@dataclass(frozen=True)
class ReplayReport(EALContract):
    schema: ClassVar[str] = "fede.eal.replay.v1"
    source_attempt_id: str = ""
    source_stream_sha256: str = ""
    source_action_digest: str = ""
    source_blob_sha256: str | None = None
    mode: ReplayMode | str = ReplayMode.OPEN_LOOP
    determinism_tier: DeterminismTier | str | None = DeterminismTier.T0_BITWISE
    source_backend: str | None = None
    replay_backend: str | None = None
    capability: str = "physics_replay"
    simulator_build: str | None = None
    restore_mode: str | None = None
    tick_domain: str = "action_edge"
    native_actions_source: int = 0
    native_actions_replayed: int = 0
    physics_substeps_source: int = 0
    physics_substeps_replayed: int = 0
    state_digest_raw_match: bool = False
    state_digest_quantized_match: bool = False
    comparison_fields: tuple[str, ...] = ()
    max_abs_drift: dict[str, Any] = None  # type: ignore[assignment]
    drift_trace: tuple[dict[str, Any], ...] = ()
    tolerance_profile_sha256: str = ""
    event_match_counts: dict[str, Any] = None  # type: ignore[assignment]
    source_outcome: str | None = None
    replay_outcome: str | None = None
    physics_digest_match: bool = False
    grader_match: bool = False
    failure_reason: str | None = None
    tolerances: dict[str, Any] = None  # type: ignore[assignment]
    state_digest_source: str | None = None
    state_digest_replay: str | None = None
    event_digest_source: str | None = None
    event_digest_replay: str | None = None
    digest_match: bool | None = None
    event_match: bool | None = None
    task_verdict_source: str | None = None
    task_verdict_replay: str | None = None
    status: ReplayStatus | str = ReplayStatus.PASS
    failure_class: str | None = None
    report_sha256: str | None = None

    def __post_init__(self) -> None:
        for name in ("max_abs_drift", "event_match_counts", "tolerances"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, {})


@dataclass(frozen=True)
class ActionRecord(EALContract):
    schema: ClassVar[str] = "fede.eal.action.v1"
    branch_epoch: int = 0
    attempt_id: str = ""
    action_index: int = 0
    local_tick: int = 0
    physics_tick: int = 0
    physics_tick_start: int = 0
    physics_tick_end: int = 0
    control_tick: int = 0
    native_action_index: int = 0
    pre_sample_id: str | None = None
    post_sample_id: str | None = None
    action_hold_ticks: int = 1
    hold_ticks: int = 1
    observation_sample_id: str | None = None
    observation_ref: dict[str, Any] = None  # type: ignore[assignment]
    world_fact_ref: dict[str, Any] = None  # type: ignore[assignment]
    robot_observable_ref: dict[str, Any] = None  # type: ignore[assignment]
    action: dict[str, Any] = None  # type: ignore[assignment]
    requested: dict[str, Any] = None  # type: ignore[assignment]
    clipped: dict[str, Any] = None  # type: ignore[assignment]
    applied: dict[str, Any] = None  # type: ignore[assignment]
    source: str = "control"
    action_timing: str = "pre_physics_step"
    event_ids: tuple[str, ...] = ()
    checkpoint_ref: str | None = None
    action_status: str = "applied"
    error_ref: str | None = None
    valid: bool = True

    def __post_init__(self) -> None:
        for name in (
            "observation_ref",
            "world_fact_ref",
            "robot_observable_ref",
            "action",
            "requested",
            "clipped",
            "applied",
        ):
            if getattr(self, name) is None:
                object.__setattr__(self, name, {})


@dataclass(frozen=True)
class StepRecord(EALContract):
    schema: ClassVar[str] = "fede.eal.step.v1"
    row_type: str = "state_sample"
    sample_id: str = ""
    branch_epoch: int = 0
    physics_tick: int = 0
    sim_time_s: float = 0.0
    payload_ref: str | None = None
    available: bool = True
    source_fidelity: str = "full"


@dataclass(frozen=True)
class ObservationRecord(EALContract):
    schema: ClassVar[str] = "fede.eal.observation.v1"
    sample_id: str = ""
    attempt_id: str = ""
    branch_epoch: int = 0
    local_tick: int = 0
    physics_tick: int = 0
    sim_time: float = 0.0
    world_fact: dict[str, Any] = None  # type: ignore[assignment]
    robot_observable: dict[str, Any] = None  # type: ignore[assignment]
    availability: dict[str, Any] = None  # type: ignore[assignment]
    source_fidelity: str = "full"

    def __post_init__(self) -> None:
        for name in ("world_fact", "robot_observable", "availability"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, {})


@dataclass(frozen=True)
class EventRecord(EALContract):
    schema: ClassVar[str] = "fede.eal.event.v1"
    event_id: str = ""
    attempt_id: str = ""
    kind: str = ""
    level: str = "info"
    raw_level: str | None = None
    source_schema: str = "fede.eal.event.v1"
    normalization_version: str = "eal_event_norm_v1"
    branch_epoch: int = 0
    start_tick: int = 0
    end_tick: int = 1
    stage: str = "program"
    entities: tuple[str, ...] = ()
    measurement: dict[str, Any] = None  # type: ignore[assignment]
    threshold: dict[str, Any] = None  # type: ignore[assignment]
    detector_version: str = ""
    source: str = "online"
    event_revision: int = 0
    observability: str = "observable"
    confidence: float = 1.0
    evidence_refs: tuple[str, ...] = ()
    api_call_id: str | None = None
    payload: dict[str, Any] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        for name in ("measurement", "threshold", "payload"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, {})


@dataclass(frozen=True)
class BarcodeReadRecord(EALContract):
    """Complete geometric scanner evidence, including failed reads."""

    schema: ClassVar[str] = "fede.eal.barcode_read.v1"
    evidence_id: str
    transaction_id: str
    entity_id: str
    sim_time: float
    observation_ref: str
    accepted: bool
    reasons: tuple[str, ...]
    scanner_model: str
    image_decoding_verified: bool
    measurement: dict[str, Any]


_CONTRACTS: dict[str, type[EALContract]] = {
    cls.schema: cls
    for cls in (RunManifest, EpisodeManifest, AttemptManifest, CheckpointManifest, ReplayReport, ActionRecord, StepRecord, ObservationRecord, EventRecord, BarcodeReadRecord)
}

def _object_schema(*required: str, properties: Mapping[str, Any] | None = None, const_schema: str | None = None) -> dict[str, Any]:
    schema_property: dict[str, Any] = {"type": "string"}
    if const_schema:
        schema_property = {"const": const_schema}
    return {
        "type": "object",
        "required": ["schema", *required],
        "additionalProperties": False,
        "properties": {"schema": schema_property, **dict(properties or {})},
    }


_STRING = {"type": "string"}
_INTEGER = {"type": "integer"}
def _contract_schema(cls: type[EALContract], *required: str) -> dict[str, Any]:
    # Dataclass fields are the closed wire contract.  Nested maps/arrays are
    # intentionally open because their shape is backend/task specific; their
    # top-level names remain strict and unknown names are always rejected.
    properties = {field.name: {} for field in fields(cls)}
    return _object_schema(*required, properties=properties, const_schema=cls.schema)


def _barcode_read_schema() -> dict[str, Any]:
    number = {"type": "number"}
    identifier = {"type": "string", "minLength": 1}

    def vector(length: int) -> dict[str, Any]:
        return {"type": "array", "minItems": length, "maxItems": length, "items": number}

    def closed(properties: dict[str, Any], required: tuple[str, ...] | None = None) -> dict[str, Any]:
        return {"type": "object", "additionalProperties": False, "properties": properties,
                "required": list(properties) if required is None else list(required)}

    camera = closed({
        "position": vector(3), "quaternion_xyzw": vector(4),
        "width": {"type": "number", "exclusiveMinimum": 0},
        "height": {"type": "number", "exclusiveMinimum": 0},
        "fx": {"type": "number", "exclusiveMinimum": 0},
        "fy": {"type": "number", "exclusiveMinimum": 0}, "cx": number, "cy": number,
        "min_range_m": {"type": "number", "exclusiveMinimum": 0},
        "max_range_m": {"type": "number", "exclusiveMinimum": 0},
    }, ("position", "quaternion_xyzw", "width", "height", "fx", "fy", "cx", "cy"))
    label = closed({
        "entity_id": identifier, "surface_prim_path": identifier, "normal_world": vector(3),
        "corners_world": {"type": "array", "minItems": 4, "maxItems": 4, "items": vector(3)},
        "barcode_value": identifier,
    }, ("entity_id", "surface_prim_path", "normal_world", "corners_world"))
    hit = closed({"prim_path": {"type": "string"}, "distance_m": {"type": "number", "minimum": 0}})
    measurement = closed({
        "camera": camera, "label": label,
        "first_hits": {"type": "array", "minItems": 5, "maxItems": 5, "items": hit},
        "pixels": {"type": "array", "maxItems": 4, "items": vector(2)},
        "range_m": {"type": "number", "minimum": 0}, "facing_cosine": number,
    })
    properties = {
        "evidence_id": identifier, "transaction_id": identifier, "entity_id": identifier,
        "sim_time": {"type": "number", "minimum": 0}, "observation_ref": identifier,
        "accepted": {"type": "boolean"},
        "reasons": {"type": "array", "items": {"type": "string", "enum": [
            "identity_mismatch", "outside_range", "label_facing_away", "behind_camera",
            "outside_camera", "insufficient_pixel_size", "occluded", "ray_distance_mismatch"]}},
        "scanner_model": {"type": "string", "const": "native_geometry_and_first_hit_rays"},
        "image_decoding_verified": {"type": "boolean", "const": False}, "measurement": measurement,
    }
    return _object_schema(*properties, properties=properties, const_schema=BarcodeReadRecord.schema)


_SCHEMA_PROPERTIES: dict[str, dict[str, Any]] = {
    RunManifest.schema: _contract_schema(RunManifest, "run_id"),
    EpisodeManifest.schema: _contract_schema(EpisodeManifest, "episode_id", "run_id"),
    AttemptManifest.schema: _contract_schema(AttemptManifest, "attempt_id", "episode_id"),
    CheckpointManifest.schema: _contract_schema(CheckpointManifest, "checkpoint_id", "source_attempt_id", "episode_id"),
    ReplayReport.schema: _contract_schema(ReplayReport, "source_attempt_id"),
    ActionRecord.schema: _contract_schema(ActionRecord, "native_action_index"),
    StepRecord.schema: _contract_schema(StepRecord, "sample_id"),
    ObservationRecord.schema: _contract_schema(ObservationRecord, "sample_id", "attempt_id"),
    EventRecord.schema: _contract_schema(EventRecord, "event_id", "attempt_id", "kind"),
    BarcodeReadRecord.schema: _barcode_read_schema(),
}
for _backend_field in ("source_backend", "replay_backend"):
    _SCHEMA_PROPERTIES[ReplayReport.schema]["properties"][_backend_field] = {"type": ["string", "null"]}

SCHEMA_REGISTRY: Mapping[str, Mapping[str, Any]] = _SCHEMA_PROPERTIES
# A public alias used by readers and conformance tests.
SCHEMAS = SCHEMA_REGISTRY


def schema_for(name: str) -> Mapping[str, Any]:
    try:
        return SCHEMA_REGISTRY[name]
    except KeyError as exc:
        raise SchemaError(f"unknown canonical schema: {name}") from exc


def get_schema(name: str) -> Mapping[str, Any]:
    """Compatibility spelling for schema registry consumers."""

    return schema_for(name)


def schema_hash(name_or_schema: str | Mapping[str, Any]) -> str:
    document = schema_for(name_or_schema) if isinstance(name_or_schema, str) else name_or_schema
    return sha256(document)


SCHEMA_HASHES: Mapping[str, str] = {
    name: schema_hash(document) for name, document in SCHEMA_REGISTRY.items()
}


def migration_version(schema: str) -> str | None:
    if schema in SCHEMA_REGISTRY:
        return MIGRATION_VERSION
    if schema.startswith("fede.") and not schema.startswith("fede.eal."):
        return "legacy_reader_v1"
    return None


def _validate_shape(value: Any, rule: Mapping[str, Any], path: str = "$") -> None:
    kind = rule.get("type")
    if isinstance(kind, list):
        if not any(_type_ok(value, item) for item in kind):
            raise SchemaError(f"{path}: expected one of {kind}, got {type(value).__name__}")
    elif kind and not _type_ok(value, kind):
        raise SchemaError(f"{path}: expected {kind}, got {type(value).__name__}")
    if "const" in rule and value != rule["const"]:
        raise SchemaError(f"{path}: expected {rule['const']!r}")
    if "enum" in rule and value not in rule["enum"]:
        raise SchemaError(f"{path}: value {value!r} is not allowed")
    if isinstance(value, Mapping):
        required = set(rule.get("required", ()))
        missing = sorted(required - set(value))
        if missing:
            raise SchemaError(f"{path}: missing fields {', '.join(missing)}")
        properties = rule.get("properties", {})
        if rule.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(properties))
            if unknown:
                raise SchemaError(f"{path}: unknown fields {', '.join(unknown)}")
        for key, child in properties.items():
            if key in value:
                _validate_shape(value[key], child, f"{path}.{key}")
    elif isinstance(value, list):
        if len(value) < rule.get("minItems", 0) or len(value) > rule.get("maxItems", math.inf):
            raise SchemaError(f"{path}: invalid array length")
        if "items" in rule:
            for index, item in enumerate(value):
                _validate_shape(item, rule["items"], f"{path}[{index}]")
    elif isinstance(value, str) and len(value) < rule.get("minLength", 0):
        raise SchemaError(f"{path}: string is too short")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise SchemaError(f"{path}: non-finite number")
        if "minimum" in rule and value < rule["minimum"]:
            raise SchemaError(f"{path}: below minimum")
        if "exclusiveMinimum" in rule and value <= rule["exclusiveMinimum"]:
            raise SchemaError(f"{path}: must exceed minimum")


def _type_ok(value: Any, kind: str) -> bool:
    return {
        "object": isinstance(value, Mapping),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "null": value is None,
    }.get(kind, True)


def validate_document(document: Mapping[str, Any], *, schema: str | None = None) -> dict[str, Any]:
    if not isinstance(document, Mapping):
        raise SchemaError("canonical document must be an object")
    normalized = _normalise(document)
    name = schema or normalized.get("schema")
    if not isinstance(name, str) or name not in SCHEMA_REGISTRY:
        raise SchemaError(f"unknown canonical schema: {name!r}")
    if normalized.get("schema") != name:
        raise SchemaError(f"schema field does not match {name}")
    _validate_shape(normalized, SCHEMA_REGISTRY[name])
    if name == BarcodeReadRecord.schema:
        if normalized["accepted"] != (not normalized["reasons"]):
            raise SchemaError("barcode acceptance must agree with rejection reasons")
        if not is_safe_ref(normalized["observation_ref"]):
            raise SchemaError("barcode observation_ref must be bundle-relative")
    # Closed enum values are checked independently of the lightweight JSON
    # shape registry so a malformed document cannot pass merely because its
    # field has the right primitive type.
    enum_sets = {
        "status": {
            *(item.value for item in RunStatus),
            *(item.value for item in EpisodeStatus),
            *(item.value for item in AttemptStatus),
            *(item.value for item in ReplayStatus),
        },
        "outcome": {item.value for item in Outcome},
        "attempt_kind": {item.value for item in AttemptKind},
        "mode": {item.value for item in ReplayMode},
        "determinism_tier": {item.value for item in DeterminismTier},
        "action_status": {item.value for item in ActionStatus},
    }
    for field_name, values in enum_sets.items():
        if field_name in normalized and normalized[field_name] is not None and normalized[field_name] not in values:
            raise SchemaError(f"invalid {field_name}: {normalized[field_name]!r}")
    return normalized


def validate(document: Mapping[str, Any], *, schema: str | None = None) -> dict[str, Any]:
    return validate_document(document, schema=schema)


def contract_for(document: Mapping[str, Any]) -> EALContract:
    normalized = validate_document(document)
    cls = _CONTRACTS[normalized["schema"]]
    return cls.from_dict(normalized)


def is_safe_ref(value: str) -> bool:
    """Check a bundle-relative ref without touching the filesystem."""

    if not isinstance(value, str) or not value or "\\" in value or ":" in value.split("/", 1)[0] or value.startswith(("/", "\\")):
        return False
    path = PurePosixPath(value)
    return ".." not in path.parts and not path.is_absolute()


# Short names are convenient for adapter code while the explicit ``Manifest``
# names remain the canonical public API.
Run = RunManifest
Episode = EpisodeManifest
Attempt = AttemptManifest
Checkpoint = CheckpointManifest


__all__ = [
    "MIGRATION_VERSION",
    "NAMESPACE",
    "SCHEMAS",
    "SCHEMA_HASHES",
    "SCHEMA_REGISTRY",
    "SCHEMA_VERSION",
    "ActionRecord",
    "ActionStatus",
    "Attempt",
    "AttemptKind",
    "AttemptManifest",
    "AttemptStatus",
    "BarcodeReadRecord",
    "CapabilityStatus",
    "Checkpoint",
    "CheckpointManifest",
    "DeterminismTier",
    "EALContract",
    "Episode",
    "EpisodeManifest",
    "EpisodeStatus",
    "EventRecord",
    "ObservationRecord",
    "Outcome",
    "ReplayMode",
    "ReplayReport",
    "ReplayStatus",
    "Run",
    "RunManifest",
    "RunStatus",
    "SchemaError",
    "StepRecord",
    "canonical_bytes",
    "canonical_json",
    "contract_for",
    "get_schema",
    "is_safe_ref",
    "migration_version",
    "schema_for",
    "schema_hash",
    "sha256",
    "validate",
    "validate_document",
]
