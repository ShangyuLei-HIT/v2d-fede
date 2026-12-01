"""Serializable CAP data contracts.

The enums in this module are intentionally closed.  New labels require a protocol
version rather than silently changing metrics for existing campaigns.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from typing import Any, ClassVar, TypeVar


class _ValueEnum(str, Enum):
    @classmethod
    def parse(cls, value: str | Enum) -> _ValueEnum:
        if isinstance(value, cls):
            return value
        try:
            return cls(value)
        except ValueError as exc:
            raise ValueError(f"invalid {cls.__name__}: {value!r}") from exc


class Outcome(_ValueEnum):
    FIRST_SUCCESS = "first_success"
    EPISODE_RECOVERY_SUCCESS = "episode_recovery_success"
    CORRECTION_STILL_FAIL = "correction_still_fail"
    COMPLETE_FAIL = "complete_fail"


class Verdict(_ValueEnum):
    SUCCESS = "success"
    FAIL = "fail"


class Status(_ValueEnum):
    VALID = "valid"
    INVALID_SETUP = "invalid_setup"
    INVALID_VACUOUS = "invalid_vacuous"
    PHYSICS_INVALID = "physics_invalid"
    INFRA_ERROR = "infra_error"


class AttemptKind(_ValueEnum):
    INITIAL = "initial"
    RECOVERY = "recovery"
    CROSS_EPISODE_EVAL = "cross_episode_eval"


class CandidateRole(_ValueEnum):
    INITIAL = "initial"
    RECOVERY = "recovery"


class FailureType(_ValueEnum):
    CODE_CONTRACT = "code_contract"
    RUNTIME_EXCEPTION = "runtime_exception"
    API_ARGUMENT = "api_argument"
    PLAN_FAILURE = "plan_failure"
    JOINT_LIMIT_EXCESS = "joint_limit_excess"
    GRASP_MISS = "grasp_miss"
    GRASP_SLIP = "grasp_slip"
    OBJECT_DROP = "object_drop"
    UNINTENDED_CONTACT = "unintended_contact"
    OBJECT_OFF_TABLE = "object_off_table"
    OBJECT_TOPPLED = "object_toppled"
    TIMEOUT = "timeout"
    NATIVE_ACTION_BUDGET = "native_action_budget"
    PREMATURE_FINISH = "premature_finish"
    PHYSICS_INVALID = "physics_invalid"
    UNKNOWN = "unknown"


class Stage(_ValueEnum):
    REACH = "reach"
    PREGRASP = "pregrasp"
    GRASP = "grasp"
    TRANSPORT = "transport"
    PLACE = "place"
    MANIPULATION = "manipulation"
    NAVIGATION = "navigation"
    PROGRAM = "program"
    VERIFICATION = "verification"


class Observability(_ValueEnum):
    OBSERVABLE = "observable"
    OBSERVABLE_EQUIVALENT = "observable_equivalent"
    PRIVILEGED = "privileged"
    NONE = "none"


class CheckpointKind(_ValueEnum):
    FAILURE_SETTLED = "failure_settled"
    PRE_FAILURE_BLOCK = "pre_failure_block"


def _enum(value: Any, cls: type[_ValueEnum]) -> Any:
    return cls.parse(value).value if isinstance(value, (str, cls)) else value


def _convert(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {key: _convert(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_convert(item) for item in value]
    return value


T = TypeVar("T", bound="Contract")


class Contract:
    schema: ClassVar[str]

    def to_dict(self) -> dict[str, Any]:
        result = _convert(asdict(self))
        result = {"schema": self.schema, **result}
        return result

    def to_json_dict(self) -> dict[str, Any]:
        return self.to_dict()


def contract_from_dict(cls: type[T], data: dict[str, Any]) -> T:
    """Construct a contract while validating closed enum fields."""

    values = dict(data)
    values.pop("schema", None)
    enum_fields = {
        "status": Status,
        "attempt_kind": AttemptKind,
        "role": CandidateRole,
        "rt_native": Verdict,
        "hb_strict": Verdict,
        "type": FailureType,
        "stage": Stage,
        "observability": Observability,
        "kind": CheckpointKind,
    }
    for name, enum_cls in enum_fields.items():
        if name in values:
            values[name] = enum_cls.parse(values[name])
    if cls is Failure:
        values["evidence_refs"] = tuple(values.get("evidence_refs", ()))
    elif cls is Attempt:
        values["feedback_tiers"] = tuple(values.get("feedback_tiers", ("F0", "F1", "F2")))
        verdict = values.get("verdict", {})
        failure = values.get("failure")
        values["verdict"] = contract_from_dict(VerdictRecord, verdict) if isinstance(verdict, dict) else verdict
        values["failure"] = contract_from_dict(Failure, failure) if isinstance(failure, dict) else failure
    elif cls is Checkpoint:
        values["replay_plan"] = tuple(values.get("replay_plan", ()))
    allowed = {item.name for item in fields(cls)}
    return cls(**{key: value for key, value in values.items() if key in allowed})


@dataclass(frozen=True)
class Failure(Contract):
    schema: ClassVar[str] = "cap.failure.v1"
    type: FailureType = FailureType.UNKNOWN
    stage: Stage = Stage.PROGRAM
    first_detected_tick: int = 0
    api_call_id: str | None = None
    block_id: str | None = None
    recoverable: bool = False
    observability: Observability = Observability.NONE
    evidence_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerdictRecord(Contract):
    schema: ClassVar[str] = "cap.verdict.v1"
    rt_native: Verdict = Verdict.FAIL
    hb_strict: Verdict = Verdict.FAIL
    first_success_tick: int | None = None
    grader_version: str = "rtg-1"
    grader_sha256: str = ""
    provisional: bool = True


@dataclass(frozen=True)
class Episode(Contract):
    schema: ClassVar[str] = "cap.episode.v1"
    episode_id: str = ""
    campaign_id: str = ""
    split: str = "train"
    task: str = ""
    seed: int = 0
    embodiment: str = ""
    task_config: str = "demo_clean"
    episode_spec_hash: str = ""
    generator_version: str = ""
    sample_idx: int = 0
    status: Status = Status.VALID
    expert_calibration: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Candidate(Contract):
    schema: ClassVar[str] = "cap.candidate.v1"
    candidate_id: str = ""
    episode_id: str = ""
    role: CandidateRole = CandidateRole.INITIAL
    parent_attempt_id: str | None = None
    checkpoint_id: str | None = None
    prompt_hash: str = ""
    model_id: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    sample_idx: int = 0
    raw_response_ref: str | None = None
    program_ref: str | None = None
    code_hash: str = ""
    gate: dict[str, Any] = field(default_factory=dict)
    gate_repair_of: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    latency_s: float = 0.0
    cache_hit: bool = False


@dataclass(frozen=True)
class Attempt(Contract):
    schema: ClassVar[str] = "cap.attempt.v1"
    attempt_id: str = ""
    episode_id: str = ""
    candidate_id: str | None = None
    attempt_kind: AttemptKind = AttemptKind.INITIAL
    parent_attempt_id: str | None = None
    checkpoint_id: str | None = None
    depth: int = 0
    executed: bool = True
    generator_version: str = ""
    skill_version: str | None = None
    code_hash: str = ""
    prompt_hash: str = ""
    model_id: str = ""
    program_privilege: str = "P2"
    prompt_privilege: str = "P0+P1"
    feedback_tiers: tuple[str, ...] = ("F0", "F1", "F2")
    injected_failure: dict[str, Any] | None = None
    start_tick: int = 0
    end_tick: int = 0
    stream_ref: str | None = None
    stream_sha256: str | None = None
    verdict: VerdictRecord = field(default_factory=VerdictRecord)
    failure: Failure | None = None
    status: Status = Status.VALID
    cost: dict[str, float] = field(default_factory=dict)
    provenance_ref: str | None = None


@dataclass(frozen=True)
class Checkpoint(Contract):
    schema: ClassVar[str] = "cap.checkpoint.v1"
    checkpoint_id: str = ""
    source_attempt_id: str = ""
    episode_id: str = ""
    kind: CheckpointKind = CheckpointKind.FAILURE_SETTLED
    tick: int = 0
    state_digest: str = ""
    replay_plan: tuple[dict[str, Any], ...] = ()
    robot_summary: dict[str, Any] = field(default_factory=dict)
    frames: dict[str, str] = field(default_factory=dict)
    restore_mode: str = "replay"
    rule: str = "rec-1"


for _contract_class in (Failure, VerdictRecord, Episode, Candidate, Attempt, Checkpoint):
    _contract_class.from_dict = classmethod(contract_from_dict)


def derive_attempt_outcome(attempt: Attempt) -> Outcome | None:
    """Apply §5.3 attempt-level derivation; invalid attempts are excluded."""

    if attempt.status is not Status.VALID:
        return None
    if attempt.attempt_kind is AttemptKind.INITIAL:
        return Outcome.FIRST_SUCCESS if attempt.verdict.hb_strict is Verdict.SUCCESS else Outcome.COMPLETE_FAIL
    if attempt.attempt_kind is AttemptKind.RECOVERY:
        return (
            Outcome.EPISODE_RECOVERY_SUCCESS
            if attempt.verdict.hb_strict is Verdict.SUCCESS
            else Outcome.CORRECTION_STILL_FAIL
        )
    return None


def derive_episode_result(attempts: list[Attempt]) -> Outcome | None:
    valid = [a for a in attempts if a.status is Status.VALID]
    if not valid:
        return None
    roots = [a for a in valid if a.attempt_kind is AttemptKind.INITIAL]
    if any(a.verdict.hb_strict is Verdict.SUCCESS for a in roots):
        return Outcome.FIRST_SUCCESS
    if any(a.verdict.hb_strict is Verdict.SUCCESS for a in valid if a.attempt_kind is AttemptKind.RECOVERY):
        return Outcome.EPISODE_RECOVERY_SUCCESS
    return Outcome.COMPLETE_FAIL

