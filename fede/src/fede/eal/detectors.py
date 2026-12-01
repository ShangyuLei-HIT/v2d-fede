"""Deterministic online/offline event detectors for EaL timelines."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .timeline import TimelineEvent

try:
    from fede_runtime.ids import sha256 as _canonical_sha256
except ImportError:  # pragma: no cover - only used in an incomplete checkout
    import hashlib
    import json

    def _canonical_sha256(value: Any) -> str:
        payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        return "sha256:" + hashlib.sha256(payload).hexdigest()


def canonical_hash(value: Any) -> str:
    return _canonical_sha256(value)

DETECTOR_VERSION = "eal_detector_v1"

# The names are shared by the fake backend and native adapters.  A detector
# may emit a subset, but adapters must not invent spelling variants.
FAULT_EVENT_KIND = {
    "grasp_miss": "grasp_miss",
    "grasp_slip": "grasp_slip",
    "object_drop": "drop",
    "wrong_object": "wrong_object",
    "translation_x": "translation",
    "translation_y": "translation",
    "translation_z": "translation",
    "translation": "translation",
    "rotation_x": "rotation",
    "rotation_y": "rotation",
    "rotation_z": "rotation",
    "rotation": "rotation",
    "wrong_sequence": "wrong_sequence",
    "unintended_contact": "unintended_contact",
    "timeout": "timeout",
    "physics_invalid": "physics_invalid",
}


def _finite(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, Mapping):
        return all(_finite(k) and _finite(v) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return all(_finite(item) for item in value)
    return True


def _vec(state: Mapping[str, Any], name: str, default: Sequence[float] = ()) -> tuple[float, ...]:
    value = state.get(name, default)
    try:
        return tuple(float(x) for x in value)
    except (TypeError, ValueError):
        return tuple(default)


def event_id(
    attempt_id: str,
    kind: str,
    entities: Iterable[str],
    start_tick: int,
    end_tick: int,
    branch_epoch: int = 0,
    detector_version: str = DETECTOR_VERSION,
) -> str:
    """Compute canonical event identity (stable across process replays)."""

    digest = canonical_hash(
        {
            "attempt_id": attempt_id,
            "detector_version": detector_version,
            "kind": kind,
            "entities": sorted(str(item) for item in entities),
            "start_tick": int(start_tick),
            "end_tick": int(end_tick),
            "branch_epoch": int(branch_epoch),
        }
    )
    return "ev_" + digest.split(":", 1)[-1][:24]


def make_event(
    *,
    attempt_id: str,
    kind: str,
    start_tick: int,
    end_tick: int | None = None,
    level: str = "info",
    stage: str = "program",
    entities: Iterable[str] = (),
    branch_epoch: int = 0,
    detector_version: str = DETECTOR_VERSION,
    payload: Mapping[str, Any] | None = None,
    measurement: Mapping[str, Any] | None = None,
    threshold: Mapping[str, Any] | None = None,
    observability: str = "observable",
    source: str = "online",
    evidence_refs: Iterable[str] = (),
) -> TimelineEvent:
    stop = int(start_tick) + 1 if end_tick is None else int(end_tick)
    entity_tuple = tuple(sorted(str(item) for item in entities))
    return TimelineEvent(
        event_id=event_id(
            attempt_id,
            kind,
            entity_tuple,
            int(start_tick),
            stop,
            branch_epoch,
            detector_version,
        ),
        attempt_id=attempt_id,
        kind=kind,
        level=level,
        start_tick=int(start_tick),
        end_tick=stop,
        branch_epoch=int(branch_epoch),
        stage=stage,
        entities=entity_tuple,
        measurement=dict(measurement or {}),
        threshold=dict(threshold or {}),
        detector_version=detector_version,
        source=source,
        observability=observability,
        evidence_refs=tuple(str(item) for item in evidence_refs),
        payload=dict(payload or {}),
    )


@dataclass(frozen=True)
class DetectorConfig:
    table_z: float = 0.0
    out_of_bounds: tuple[float, float, float] = (2.0, 2.0, 2.0)
    object_name: str = "object"
    target_name: str = "target"
    robot_name: str = "robot"
    detector_version: str = DETECTOR_VERSION
    timeout_ticks: int | None = None
    debounce_gap: int = 0


class EventDetector:
    """Stateless detector that compares adjacent world fact samples.

    It is intentionally usable offline: ``detect`` accepts plain dictionaries
    and emits the same event IDs as the online Fake adapter.
    """

    def __init__(self, config: DetectorConfig | None = None):
        self.config = config or DetectorConfig()

    def detect(
        self,
        pre: Mapping[str, Any] | None,
        post: Mapping[str, Any],
        *,
        attempt_id: str,
        tick: int,
        action: Mapping[str, Any] | None = None,
        fault: Mapping[str, Any] | None = None,
        branch_epoch: int = 0,
    ) -> tuple[TimelineEvent, ...]:
        before = pre or {}
        after = post or {}
        action = action or {}
        fault = fault or {}
        events: list[TimelineEvent] = []
        common = {
            "attempt_id": attempt_id,
            "start_tick": tick,
            "end_tick": tick + 1,
            "branch_epoch": branch_epoch,
            "detector_version": self.config.detector_version,
        }

        if not _finite(after):
            events.append(
                make_event(
                    **common,
                    kind="physics_invalid",
                    level="infrastructure",
                    stage="program",
                    entities=(self.config.robot_name,),
                    payload={"reason": "non_finite_state"},
                )
            )

        if bool(after.get("physics_invalid", False)) or bool(after.get("valid", True)) is False:
            events.append(
                make_event(
                    **common,
                    kind="physics_invalid",
                    level="infrastructure",
                    entities=(self.config.robot_name,),
                    payload={"reason": after.get("physics_invalid_reason", "backend_reported_invalid")},
                )
            )

        if bool(after.get("contact", False)) or bool(after.get("collision", False)):
            entities = after.get("contact_entities", (self.config.robot_name, self.config.object_name))
            events.append(
                make_event(
                    **common,
                    kind="collision" if after.get("collision", False) else "contact",
                    level="warn" if after.get("collision", False) else "info",
                    stage=str(after.get("stage", "manipulation")),
                    entities=entities,
                    measurement={"force_n": after.get("contact_force_n", None)},
                )
            )

        # Transitions are checked before the injected fault flags.  This lets
        # an offline detector recover equivalent events from world facts alone.
        was_held = before.get("held") in (True, self.config.object_name) or bool(before.get("held_object"))
        is_held = after.get("held") in (True, self.config.object_name) or bool(after.get("held_object"))
        closed = bool(action.get("gripper_closed", action.get("gripper", False)))
        if closed and not is_held and not was_held and (action.get("grasp", False) or action.get("stage") == "grasp"):
            events.append(
                make_event(
                    **common,
                    kind="grasp_miss",
                    level="recoverable_failure",
                    stage="grasp",
                    entities=(self.config.robot_name, self.config.object_name),
                )
            )
        if was_held and not is_held and not bool(after.get("placed", False)):
            events.append(
                make_event(
                    **common,
                    kind="grasp_slip" if _vec(after, "object_velocity") != (0.0, 0.0, 0.0) else "drop",
                    level="recoverable_failure",
                    stage="transport",
                    entities=(self.config.robot_name, self.config.object_name),
                )
            )

        object_pos = _vec(after, "object_pos", _vec(after, "position"))
        if len(object_pos) >= 3 and object_pos[2] < self.config.table_z:
            events.append(
                make_event(
                    **common,
                    kind="drop",
                    level="terminal",
                    stage="transport",
                    entities=(self.config.object_name,),
                    measurement={"z": object_pos[2], "table_z": self.config.table_z},
                )
            )
        bounds = self.config.out_of_bounds
        if len(object_pos) >= 3 and any(abs(value) > bound for value, bound in zip(object_pos, bounds)):
            events.append(
                make_event(
                    **common,
                    kind="out_of_bounds",
                    level="terminal",
                    entities=(self.config.object_name,),
                    measurement={"position": list(object_pos), "bounds": list(bounds)},
                )
            )

        if bool(after.get("robot_fallen", False)):
            events.append(
                make_event(
                    **common,
                    kind="robot_fall",
                    level="terminal",
                    entities=(self.config.robot_name,),
                )
            )
        if bool(after.get("task_success", False)) or bool(after.get("placed", False)):
            events.append(
                make_event(
                    **common,
                    kind="task_success",
                    level="info",
                    stage="verification",
                    entities=(self.config.object_name, self.config.target_name),
                )
            )
        if self.config.timeout_ticks is not None and tick >= self.config.timeout_ticks:
            events.append(
                make_event(
                    **common,
                    kind="timeout",
                    level="terminal",
                    entities=(self.config.robot_name,),
                    payload={"timeout_ticks": self.config.timeout_ticks},
                )
            )

        for name, value in fault.items():
            if not value or name not in FAULT_EVENT_KIND:
                continue
            kind = FAULT_EVENT_KIND[name]
            if any(event.kind == kind for event in events):
                continue
            level = "infrastructure" if kind == "physics_invalid" else "terminal"
            if kind in {"grasp_miss", "grasp_slip", "translation", "rotation", "unintended_contact"}:
                level = "recoverable_failure"
            events.append(
                make_event(
                    **common,
                    kind=kind,
                    level=level,
                    stage=str(action.get("stage", "program")),
                    entities=(self.config.robot_name, self.config.object_name),
                    payload={"fault": name, "value": value},
                )
            )

        # Stable ordering makes event lists byte-identical regardless of dict
        # insertion order in the backend.
        return tuple(sorted(events, key=lambda item: (item.start_tick, item.kind, item.event_id)))

    def detect_sequence(
        self,
        samples: Iterable[Mapping[str, Any]],
        *,
        attempt_id: str,
        actions: Iterable[Mapping[str, Any]] | None = None,
        faults: Iterable[Mapping[str, Any]] | None = None,
        branch_epoch: int = 0,
    ) -> tuple[TimelineEvent, ...]:
        """Run the same detector offline and merge short debounce gaps.

        ``debounce_gap`` is measured in native ticks.  Merging is deterministic
        and keeps the first event's evidence/level while extending its
        half-open interval; the event ID is recomputed for the merged span.
        """

        rows = list(samples)
        action_rows = list(actions or ())
        fault_rows = list(faults or ())
        events: list[TimelineEvent] = []
        for index, post in enumerate(rows):
            pre = rows[index - 1] if index else None
            events.extend(self.detect(
                pre,
                post,
                attempt_id=attempt_id,
                tick=index,
                action=action_rows[index] if index < len(action_rows) else None,
                fault=fault_rows[index] if index < len(fault_rows) else None,
                branch_epoch=branch_epoch,
            ))
        if self.config.debounce_gap <= 0 or not events:
            return tuple(events)
        merged: list[TimelineEvent] = []
        for event in sorted(events, key=lambda item: (item.kind, item.entities, item.start_tick, item.event_id)):
            if merged and (previous := merged[-1]).kind == event.kind and previous.entities == event.entities and event.start_tick <= previous.end_tick + self.config.debounce_gap:
                end = max(previous.end_tick, event.end_tick)
                merged[-1] = replace(previous, end_tick=end, event_id=event_id(
                    attempt_id,
                    previous.kind,
                    previous.entities,
                    previous.start_tick,
                    end,
                    previous.branch_epoch,
                    previous.detector_version,
                ))
            else:
                merged.append(event)
        return tuple(sorted(merged, key=lambda item: (item.start_tick, item.kind, item.event_id)))


def detect_events(*args: Any, **kwargs: Any) -> tuple[TimelineEvent, ...]:
    """Convenience wrapper for one-shot offline detection."""

    return EventDetector(kwargs.pop("config", None)).detect(*args, **kwargs)


__all__ = [
    "DETECTOR_VERSION",
    "FAULT_EVENT_KIND",
    "DetectorConfig",
    "EventDetector",
    "detect_events",
    "event_id",
    "make_event",
]
