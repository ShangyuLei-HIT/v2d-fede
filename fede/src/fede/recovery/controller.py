"""Episode recovery controller independent of a particular LLM or simulator."""

from __future__ import annotations

from dataclasses import dataclass

from fede_runtime.contracts import Attempt, Status, Verdict

from .checkpoints import build_checkpoint


@dataclass(frozen=True)
class RecoveryDecision:
    should_recover: bool
    reason: str = ""


def should_recover(
    attempt: Attempt, *, depth: int, max_depth: int, attempts_used: int, max_attempts: int
) -> RecoveryDecision:
    if attempt.status is not Status.VALID:
        return RecoveryDecision(False, "invalid_status")
    if attempt.verdict.hb_strict is Verdict.SUCCESS:
        return RecoveryDecision(False, "already_success")
    if attempt.failure is None or not attempt.failure.recoverable:
        return RecoveryDecision(False, "not_recoverable")
    if depth >= max_depth:
        return RecoveryDecision(False, "max_depth")
    if attempts_used >= max_attempts:
        return RecoveryDecision(False, "max_attempts")
    return RecoveryDecision(True, "recoverable")


class RecoveryController:
    def __init__(self, *, max_depth=2, max_attempts=7):
        self.max_depth = max_depth
        self.max_attempts = max_attempts

    def checkpoint(self, attempt, *, tick, state_digest, kind="failure_settled", **kwargs):
        return build_checkpoint(attempt, tick=tick, state_digest=state_digest, kind=kind, **kwargs)

    def decide(self, attempt, *, attempts_used=0):
        return should_recover(
            attempt,
            depth=attempt.depth,
            max_depth=self.max_depth,
            attempts_used=attempts_used,
            max_attempts=self.max_attempts,
        )
