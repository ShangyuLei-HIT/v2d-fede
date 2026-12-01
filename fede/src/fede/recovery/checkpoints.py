"""Checkpoint and deterministic prefix replay planning."""

from __future__ import annotations

from typing import Any

from fede_runtime.contracts import Attempt, Checkpoint, CheckpointKind
from fede_runtime.ids import new_id


def prefix_replay_plan(attempt: Attempt, tick: int) -> tuple[dict[str, Any], ...]:
    if tick < attempt.start_tick or tick > attempt.end_tick:
        raise ValueError("checkpoint tick is outside source attempt")
    existing = []
    if attempt.stream_ref:
        existing.append(
            {
                "attempt_id": attempt.attempt_id,
                "seg": "exec",
                "from_tick": attempt.start_tick,
                "to_tick": tick,
            }
        )
    return tuple(existing)


def build_checkpoint(
    attempt: Attempt,
    *,
    tick: int,
    state_digest: str,
    kind: CheckpointKind | str = CheckpointKind.FAILURE_SETTLED,
    **kwargs: Any,
) -> Checkpoint:
    kind = CheckpointKind.parse(kind)
    return Checkpoint(
        checkpoint_id=new_id("cp_"),
        source_attempt_id=attempt.attempt_id,
        episode_id=attempt.episode_id,
        kind=kind,
        tick=int(tick),
        state_digest=state_digest,
        replay_plan=prefix_replay_plan(attempt, tick),
        **kwargs,
    )


def child_replay_plan(parent: Attempt, checkpoint: Checkpoint) -> tuple[dict[str, Any], ...]:
    if (
        checkpoint.source_attempt_id != parent.attempt_id
        or checkpoint.episode_id != parent.episode_id
    ):
        raise ValueError("checkpoint does not belong to parent")
    return checkpoint.replay_plan
