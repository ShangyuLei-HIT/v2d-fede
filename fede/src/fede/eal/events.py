"""EaL event records and deterministic event stream helpers."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Event:
    type: str
    tick: int
    stage: str = "program"
    hard: bool = False
    observability: str = "observable"
    attempt_id: str | None = None
    api_call_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "tick": self.tick,
            "stage": self.stage,
            "hard": self.hard,
            "observability": self.observability,
            "attempt_id": self.attempt_id,
            "api_call_id": self.api_call_id,
            "payload": self.payload,
        }


class EventLog:
    def __init__(self) -> None:
        self._events: list[Event] = []

    def append(self, event: Event) -> None:
        self._events.append(event)

    def extend(self, events: Iterable[Event]) -> None:
        self._events.extend(events)

    def __iter__(self):
        return iter(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def to_list(self) -> list[dict[str, Any]]:
        return [e.as_dict() for e in self._events]

    def first_hard(self) -> Event | None:
        return next((e for e in self._events if e.hard), None)
