"""Stable failure taxonomy and recovery defaults."""

from __future__ import annotations

from .contracts import FailureType, Observability, Stage

RECOVERABLE = frozenset(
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
OBSERVABILITY = {
    FailureType.PLAN_FAILURE: Observability.OBSERVABLE,
    FailureType.GRASP_MISS: Observability.OBSERVABLE_EQUIVALENT,
    FailureType.GRASP_SLIP: Observability.OBSERVABLE_EQUIVALENT,
    FailureType.OBJECT_DROP: Observability.OBSERVABLE,
    FailureType.UNINTENDED_CONTACT: Observability.OBSERVABLE,
    FailureType.PHYSICS_INVALID: Observability.NONE,
    FailureType.JOINT_LIMIT_EXCESS: Observability.OBSERVABLE,
}


def is_recoverable(kind, *, state_normal=True):
    kind = FailureType.parse(kind)
    return bool(state_normal and kind in RECOVERABLE)


def default_observability(kind):
    return OBSERVABILITY.get(FailureType.parse(kind), Observability.OBSERVABLE)


def stage_for_api(api, *, failed=None):
    if api:
        value = str(api).lower()
        if "grasp" in value:
            return Stage.GRASP
        if "place" in value:
            return Stage.PLACE
        if "move" in value:
            return Stage.TRANSPORT
        if "manip" in value:
            return Stage.MANIPULATION
        if "reach" in value:
            return Stage.REACH
    if failed is not None and FailureType.parse(failed) is FailureType.PREMATURE_FINISH:
        return Stage.VERIFICATION
    return Stage.PROGRAM
