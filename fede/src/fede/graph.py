"""Attempt graph invariants and episode outcome derivation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from fede_runtime.contracts import (
    Attempt,
    AttemptKind,
    Checkpoint,
    Outcome,
    derive_attempt_outcome,
    derive_episode_result,
)


class GraphError(ValueError):
    """An attempt graph would violate the immutable episode contract."""


@dataclass
class AttemptGraph:
    """In-memory graph used by the orchestrator and tested independently."""

    attempts: dict[str, Attempt] = field(default_factory=dict)
    checkpoints: dict[str, Checkpoint] = field(default_factory=dict)
    episodes: dict[str, list[str]] = field(default_factory=dict)

    def add_attempt(self, attempt: Attempt) -> None:
        if not isinstance(attempt, Attempt):
            attempt = Attempt.from_dict(dict(attempt))
        if not attempt.attempt_id or not attempt.episode_id:
            raise GraphError("attempt_id and episode_id are required")
        if attempt.attempt_id in self.attempts:
            if self.attempts[attempt.attempt_id] != attempt:
                raise GraphError(f"attempt already exists: {attempt.attempt_id}")
            return
        if attempt.parent_attempt_id:
            parent = self.attempts.get(attempt.parent_attempt_id)
            if parent is None:
                raise GraphError("parent attempt does not exist")
            if parent.episode_id != attempt.episode_id:
                raise GraphError("parent belongs to another episode")
            if attempt.attempt_kind is not AttemptKind.RECOVERY:
                raise GraphError("only recovery attempts may have a parent")
            if attempt.depth != parent.depth + 1:
                raise GraphError("attempt depth must be parent depth + 1")
        elif attempt.depth != 0:
            raise GraphError("root attempt depth must be zero")
        self.attempts[attempt.attempt_id] = attempt
        self.episodes.setdefault(attempt.episode_id, []).append(attempt.attempt_id)

    def add_checkpoint(self, checkpoint: Checkpoint) -> None:
        if not isinstance(checkpoint, Checkpoint):
            checkpoint = Checkpoint.from_dict(dict(checkpoint))
        source = self.attempts.get(checkpoint.source_attempt_id)
        if source is None:
            raise GraphError("checkpoint source attempt does not exist")
        if source.episode_id != checkpoint.episode_id:
            raise GraphError("checkpoint crosses episode boundary")
        if checkpoint.tick < 0 or checkpoint.tick > source.end_tick:
            raise GraphError("checkpoint tick is outside source attempt")
        if checkpoint.checkpoint_id in self.checkpoints:
            if self.checkpoints[checkpoint.checkpoint_id] != checkpoint:
                raise GraphError("checkpoint id is immutable")
            return
        self.checkpoints[checkpoint.checkpoint_id] = checkpoint

    def validate(self, *, max_depth: int | None = None) -> None:
        for attempt in self.attempts.values():
            if attempt.parent_attempt_id:
                parent = self.attempts.get(attempt.parent_attempt_id)
                if parent is None or parent.episode_id != attempt.episode_id:
                    raise GraphError("invalid parent edge")
            if max_depth is not None and attempt.depth > max_depth:
                raise GraphError("attempt exceeds max_depth")
            if attempt.checkpoint_id:
                checkpoint = self.checkpoints.get(attempt.checkpoint_id)
                if checkpoint is None:
                    raise GraphError("attempt references unknown checkpoint")
                if checkpoint.source_attempt_id != attempt.parent_attempt_id:
                    raise GraphError("checkpoint source must be the recovery parent")
                if checkpoint.episode_id != attempt.episode_id:
                    raise GraphError("checkpoint crosses episode boundary")
                parent = self.attempts.get(attempt.parent_attempt_id or "")
                if parent is None:
                    raise GraphError("recovery parent is missing")
                if checkpoint.tick > parent.end_tick:
                    raise GraphError("checkpoint is after the parent attempt")
                # A child may only start from the immutable prefix named by
                # its checkpoint.  This catches accidental sibling leakage
                # and fresh-reset attempts mislabeled as recovery.
                if checkpoint.replay_plan:
                    for segment in checkpoint.replay_plan:
                        if segment.get("attempt_id") != attempt.parent_attempt_id:
                            raise GraphError("replay plan contains another attempt")
                        start = int(segment.get("from_tick", 0))
                        end = int(segment.get("to_tick", start))
                        if start < 0 or end < start or end > checkpoint.tick:
                            raise GraphError("replay plan is not a checkpoint prefix")
        for checkpoint in self.checkpoints.values():
            self.add_checkpoint(checkpoint)

    def children(self, attempt_id: str) -> tuple[Attempt, ...]:
        return tuple(
            attempt for attempt in self.attempts.values() if attempt.parent_attempt_id == attempt_id
        )

    def roots(self, episode_id: str) -> tuple[Attempt, ...]:
        return tuple(
            attempt
            for attempt in self.attempts.values()
            if attempt.episode_id == episode_id and not attempt.parent_attempt_id
        )

    def outcome(self, episode_id: str) -> Outcome | None:
        attempts = [
            attempt for attempt in self.attempts.values() if attempt.episode_id == episode_id
        ]
        return derive_episode_result(attempts)

    def attempt_outcomes(self, episode_id: str) -> dict[str, Outcome]:
        return {
            attempt.attempt_id: outcome
            for attempt in self.attempts.values()
            if attempt.episode_id == episode_id
            for outcome in (derive_attempt_outcome(attempt),)
            if outcome is not None
        }

    def close_episode(self, episode_id: str, *, max_depth: int | None = None) -> dict[str, Any]:
        self.validate(max_depth=max_depth)
        result = self.outcome(episode_id)
        return {
            "episode_id": episode_id,
            "attempt_outcomes": {
                key: value.value for key, value in self.attempt_outcomes(episode_id).items()
            },
            "result": result.value if result else None,
        }

    @classmethod
    def from_records(
        cls, attempts: Iterable[Attempt], checkpoints: Iterable[Checkpoint] = ()
    ) -> AttemptGraph:
        graph = cls()
        for attempt in attempts:
            graph.add_attempt(attempt)
        for checkpoint in checkpoints:
            graph.add_checkpoint(checkpoint)
        graph.validate()
        return graph
