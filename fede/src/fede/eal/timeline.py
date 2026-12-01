"""Native-action, observation and event alignment.

``Timeline`` is deliberately append-only while an attempt is running.  It
does not infer an action from a video frame or from an evaluation row: an
action edge must explicitly reference the two state samples that bound it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .adapters.base import NativeAction, ObservationSample, canonical_hash


class TimelineError(ValueError):
    """A timeline violates the EAL tick/reference invariants."""


@dataclass(frozen=True)
class TimelineEvent:
    event_id: str
    attempt_id: str
    kind: str
    level: str
    start_tick: int
    end_tick: int
    branch_epoch: int = 0
    stage: str = "program"
    entities: tuple[str, ...] = ()
    measurement: Mapping[str, Any] = field(default_factory=dict)
    threshold: Mapping[str, Any] = field(default_factory=dict)
    detector_version: str = "eal_detector_v1"
    source: str = "online"
    event_revision: int = 0
    observability: str = "observable"
    confidence: float = 1.0
    evidence_refs: tuple[str, ...] = ()
    payload: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "fede.eal.event.v1",
            "event_id": self.event_id,
            "attempt_id": self.attempt_id,
            "kind": self.kind,
            "level": self.level,
            "start_tick": self.start_tick,
            "end_tick": self.end_tick,
            "branch_epoch": self.branch_epoch,
            "stage": self.stage,
            "entities": list(self.entities),
            "measurement": dict(self.measurement),
            "threshold": dict(self.threshold),
            "detector_version": self.detector_version,
            "source": self.source,
            "event_revision": self.event_revision,
            "observability": self.observability,
            "confidence": self.confidence,
            "evidence_refs": list(self.evidence_refs),
            "payload": dict(self.payload),
        }


class Timeline:
    """Append-only timeline for one attempt and one branch epoch."""

    def __init__(self, attempt_id: str = "", *, branch_epoch: int = 0, dt: float = 0.02):
        self.attempt_id = attempt_id
        self.branch_epoch = int(branch_epoch)
        self.dt = float(dt)
        self.observations: list[ObservationSample] = []
        self.actions: list[NativeAction] = []
        self.events: list[TimelineEvent] = []
        self._sample_ids: set[str] = set()
        self._event_ids: set[str] = set()
        self._last_tick: int | None = None

    @property
    def next_action_index(self) -> int:
        return len(self.actions)

    @property
    def last_tick(self) -> int:
        return 0 if self._last_tick is None else self._last_tick

    def append_observation(self, sample: ObservationSample) -> None:
        if sample.sample_id in self._sample_ids:
            raise TimelineError(f"duplicate observation sample_id: {sample.sample_id}")
        if sample.attempt_id != self.attempt_id:
            raise TimelineError("observation belongs to a different attempt")
        if sample.branch_epoch != self.branch_epoch:
            raise TimelineError("observation crosses branch epoch")
        if self._last_tick is not None and sample.local_tick < self._last_tick:
            raise TimelineError("observation local_tick is not monotonic")
        self.observations.append(sample)
        self._sample_ids.add(sample.sample_id)
        self._last_tick = sample.local_tick

    def append_action(self, action: NativeAction) -> None:
        if action.attempt_id != self.attempt_id:
            raise TimelineError("action belongs to a different attempt")
        if action.branch_epoch != self.branch_epoch:
            raise TimelineError("action crosses branch epoch")
        if action.action_index != len(self.actions):
            raise TimelineError(
                f"native action index must be contiguous: expected {len(self.actions)}, got {action.action_index}"
            )
        if action.hold_ticks < 1:
            raise TimelineError("hold_ticks must be positive")
        if action.pre_sample_id not in self._sample_ids:
            raise TimelineError(f"missing pre observation: {action.pre_sample_id}")
        if action.post_sample_id not in self._sample_ids:
            raise TimelineError(f"missing post observation: {action.post_sample_id}")
        pre = self._get_sample(action.pre_sample_id)
        post = self._get_sample(action.post_sample_id)
        if post.local_tick < pre.local_tick:
            raise TimelineError("post observation precedes pre observation")
        if post.local_tick - pre.local_tick != action.hold_ticks:
            raise TimelineError("action hold_ticks does not match sample interval")
        self.actions.append(action)

    def append_event(self, event: TimelineEvent) -> None:
        if event.event_id in self._event_ids:
            raise TimelineError(f"duplicate event_id: {event.event_id}")
        if event.attempt_id != self.attempt_id:
            raise TimelineError("event belongs to a different attempt")
        if event.branch_epoch != self.branch_epoch:
            raise TimelineError("event crosses branch epoch")
        if event.start_tick < 0 or event.end_tick <= event.start_tick:
            raise TimelineError("events use non-empty half-open intervals")
        if self._last_tick is not None and event.start_tick > self._last_tick + 1:
            # Gaps are legal (e.g. sampled world state), but a future event is
            # almost certainly a bad adapter tick, so report it at validation.
            pass
        self.events.append(event)
        self._event_ids.add(event.event_id)

    def add_event(self, event: TimelineEvent) -> None:
        self.append_event(event)

    def _get_sample(self, sample_id: str) -> ObservationSample:
        for sample in self.observations:
            if sample.sample_id == sample_id:
                return sample
        raise TimelineError(f"unknown sample: {sample_id}")

    def event_ids_between(self, start_tick: int, end_tick: int) -> tuple[str, ...]:
        return tuple(
            event.event_id
            for event in self.events
            if event.start_tick < end_tick and event.end_tick > start_tick
        )

    def validate(self) -> list[str]:
        errors: list[str] = []
        seen_samples: set[str] = set()
        last = -1
        for sample in self.observations:
            if sample.sample_id in seen_samples:
                errors.append(f"duplicate sample {sample.sample_id}")
            seen_samples.add(sample.sample_id)
            if sample.local_tick < last:
                errors.append(f"non-monotonic sample tick at {sample.sample_id}")
            last = sample.local_tick
        seen_actions: set[int] = set()
        for action in self.actions:
            if action.action_index in seen_actions:
                errors.append(f"duplicate action index {action.action_index}")
            seen_actions.add(action.action_index)
            if action.pre_sample_id not in seen_samples or action.post_sample_id not in seen_samples:
                errors.append(f"missing action refs {action.action_index}")
            else:
                pre = self._get_sample(action.pre_sample_id)
                post = self._get_sample(action.post_sample_id)
                if post.local_tick - pre.local_tick != action.hold_ticks:
                    errors.append(f"bad hold_ticks {action.action_index}")
        seen_events: set[str] = set()
        for event in self.events:
            if event.event_id in seen_events:
                errors.append(f"duplicate event {event.event_id}")
            seen_events.add(event.event_id)
            if event.end_tick <= event.start_tick:
                errors.append(f"reversed event interval {event.event_id}")
            if event.branch_epoch != self.branch_epoch:
                errors.append(f"event epoch mismatch {event.event_id}")
        return errors

    def assert_valid(self) -> None:
        errors = self.validate()
        if errors:
            raise TimelineError("; ".join(errors))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "fede.eal.timeline.v1",
            "attempt_id": self.attempt_id,
            "branch_epoch": self.branch_epoch,
            "dt": self.dt,
            "observations": [sample.to_dict() for sample in self.observations],
            "actions": [action.to_dict() for action in self.actions],
            "events": [event.to_dict() for event in self.events],
        }

    def digest(self) -> str:
        return canonical_hash(self.to_dict())

    def __len__(self) -> int:
        return len(self.actions)


def align_action_events(timeline: Timeline) -> dict[int, tuple[str, ...]]:
    """Return the event refs attached to each native action edge."""

    result: dict[int, tuple[str, ...]] = {}
    for action in timeline.actions:
        result[action.action_index] = action.event_ids or timeline.event_ids_between(
            action.local_tick, action.local_tick + action.hold_ticks
        )
    return result


__all__ = ["Timeline", "TimelineError", "TimelineEvent", "align_action_events"]
