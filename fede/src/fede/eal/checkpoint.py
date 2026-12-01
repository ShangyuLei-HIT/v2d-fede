"""Checkpoint construction shared by real and fake EaL backends."""

from __future__ import annotations

from typing import Any

from fede_runtime.contracts import Checkpoint, CheckpointKind
from fede_runtime.ids import new_id


def make_checkpoint(
    *,
    source_attempt_id: str,
    episode_id: str,
    tick: int,
    state_digest: str,
    kind: CheckpointKind | str = CheckpointKind.FAILURE_SETTLED,
    replay_plan: tuple[dict[str, Any], ...] = (),
    **kwargs: Any,
) -> Checkpoint:
    return Checkpoint(
        checkpoint_id=new_id("cp_"),
        source_attempt_id=source_attempt_id,
        episode_id=episode_id,
        tick=int(tick),
        state_digest=state_digest,
        kind=CheckpointKind.parse(kind),
        replay_plan=tuple(replay_plan),
        **kwargs,
    )
