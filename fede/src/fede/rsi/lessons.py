"""Versioned lesson memory with privacy and scope checks."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Lesson:
    lesson_id: str
    version: int = 1
    scope: dict[str, tuple[str, ...]] = field(default_factory=dict)
    signature: str = ""
    instead: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    status: str = "hypothesis"
    created_round: str = ""
    retired_reason: str | None = None

    def __post_init__(self):
        if self.status not in {"hypothesis", "under_test", "verified", "retired"}:
            raise ValueError(self.status)

    def as_dict(self):
        return {
            "lesson_id": self.lesson_id,
            "version": self.version,
            "scope": {k: list(v) for k, v in self.scope.items()},
            "signature": self.signature,
            "instead": self.instead,
            "evidence": self.evidence,
            "status": self.status,
            "created_round": self.created_round,
            "retired_reason": self.retired_reason,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(**{**d, "scope": {k: tuple(v) for k, v in d.get("scope", {}).items()}})


def searchable(lessons: Iterable[Lesson], *, candidate: bool = False):
    allowed = {"verified", "under_test"} if candidate else {"verified"}
    return [x for x in lessons if x.status in allowed]


def transition(lesson: Lesson, status: str, *, reason: str | None = None) -> Lesson:
    allowed = {
        "hypothesis": {"under_test", "retired"},
        "under_test": {"verified", "retired"},
        "verified": {"retired"},
        "retired": set(),
    }
    if status not in allowed[lesson.status]:
        raise ValueError(f"invalid lesson transition {lesson.status}->{status}")
    if status == "verified":
        ci = lesson.evidence.get("dev_ablation", {}).get("ci95", [])
        if len(ci) != 2 or float(ci[0]) <= 0:
            raise ValueError("lesson verification requires positive paired dev CI")
    if status == "retired" and not reason:
        raise ValueError("retirement requires an evidence reason")
    return Lesson(
        **{**lesson.as_dict(), "scope": lesson.scope, "status": status, "retired_reason": reason}
    )
