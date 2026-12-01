"""Failure taxonomy and deterministic stage/recovery defaults."""

from __future__ import annotations

from .contracts import FailureType, Observability, Stage

RECOVERABLE: frozenset[FailureType] = frozenset(
    {
        FailureType.PLAN_FAILURE,
        FailureType.GRASP_MISS,
        FailureType.GRASP_SLIP,
        FailureType.OBJECT_DROP,
        FailureType.UNINTENDED_CONTACT,
        FailureType.PREMATURE_FINISH,
        FailureType.RUNTIME_EXCEPTION,
        FailureType.TIMEOUT,
    }
)

OBSERVABILITY: dict[FailureType, Observability] = {
    FailureType.PLAN_FAILURE: Observability.OBSERVABLE,
    FailureType.GRASP_MISS: Observability.OBSERVABLE_EQUIVALENT,
    FailureType.GRASP_SLIP: Observability.OBSERVABLE_EQUIVALENT,
    FailureType.OBJECT_DROP: Observability.OBSERVABLE,
    FailureType.UNINTENDED_CONTACT: Observability.OBSERVABLE,
    FailureType.PHYSICS_INVALID: Observability.NONE,
    FailureType.JOINT_LIMIT_EXCESS: Observability.OBSERVABLE,
}


def is_recoverable(failure_type: FailureType | str, *, state_normal: bool = True) -> bool:
    kind = FailureType.parse(failure_type)
    if kind is FailureType.OBJECT_DROP and not state_normal:
        return False
    return kind in RECOVERABLE and state_normal


def default_observability(failure_type: FailureType | str) -> Observability:
    return OBSERVABILITY.get(FailureType.parse(failure_type), Observability.OBSERVABLE)


def stage_for_api(api: str | None, *, failed: FailureType | str | None = None) -> Stage:
    if api:
        lower = api.lower()
        if "grasp" in lower:
            return Stage.GRASP
        if "place" in lower:
            return Stage.PLACE
        if "move" in lower or "transport" in lower:
            return Stage.TRANSPORT
        if "manip" in lower or "articulation" in lower:
            return Stage.MANIPULATION
        if "reach" in lower:
            return Stage.REACH
    if failed is not None and FailureType.parse(failed) is FailureType.PREMATURE_FINISH:
        return Stage.VERIFICATION
    return Stage.PROGRAM

