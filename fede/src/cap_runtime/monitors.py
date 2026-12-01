"""Simulator-independent event monitors for fake and RoboTwin facts."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .contracts import Observability


@dataclass(frozen=True)
class MonitorConfig:
    version: str = "monitor-1"
    table_z: float = 0.0
    table_margin: float = 0.05
    table_xy: tuple[float, float, float, float] | None = None
    max_speed: float = 10.0
    slip_distance: float = 0.015
    drop_distance: float = 0.03


@dataclass(frozen=True)
class MonitorEvent:
    type: str
    tick: int
    hard: bool = False
    observability: str = Observability.OBSERVABLE.value
    payload: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "tick": self.tick,
            "hard": self.hard,
            "observability": self.observability,
            "payload": self.payload,
        }


def _get(fact: Any, name: str, default: Any = None) -> Any:
    if isinstance(fact, Mapping):
        return fact.get(name, default)
    return getattr(fact, name, default)


def _actors(fact: Any) -> Iterable[Any]:
    return _get(fact, "actors", ()) or ()


def _pose(actor: Any) -> tuple[float, ...]:
    value = _get(actor, "pose", ())
    return tuple(float(x) for x in value)


def _velocity(actor: Any) -> tuple[float, ...]:
    value = _get(actor, "velocity", ())
    return tuple(float(x) for x in value)


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


class EventMonitor:
    """Stateful detector; each ``observe`` call consumes one world fact."""

    def __init__(self, config: MonitorConfig | None = None) -> None:
        self.config = config or MonitorConfig()
        self.previous: dict[str, tuple[float, ...]] = {}
        self.held_previous: dict[str, str | None] = {}
        self.events: list[MonitorEvent] = []

    def observe(self, fact: Any, *, tick: int | None = None) -> tuple[MonitorEvent, ...]:
        tick = int(_get(fact, "tick", 0) if tick is None else tick)
        found: list[MonitorEvent] = []
        joint_vel = tuple(float(x) for x in (_get(fact, "joint_qvel", ()) or ()))
        values = [*joint_vel]
        held = _mapping(_get(fact, "held", {}))
        closed = _mapping(_get(fact, "gripper_closed", {}))
        for actor in _actors(fact):
            values.extend(_velocity(actor))
            pose = _pose(actor)
            name = str(_get(actor, "name", "actor"))
            if any(not math.isfinite(x) for x in (*pose, *_velocity(actor))):
                found.append(
                    MonitorEvent(
                        "physics_invalid", tick, True, Observability.NONE.value, {"actor": name}
                    )
                )
            if pose and pose[2] < self.config.table_z - self.config.table_margin:
                found.append(
                    MonitorEvent(
                        "object_off_table",
                        tick,
                        True,
                        Observability.OBSERVABLE.value,
                        {"actor": name},
                    )
                )
            if self.config.table_xy and len(pose) >= 2:
                x0, x1, y0, y1 = self.config.table_xy
                if not (x0 <= pose[0] <= x1 and y0 <= pose[1] <= y1):
                    found.append(
                        MonitorEvent(
                            "object_off_table",
                            tick,
                            True,
                            Observability.OBSERVABLE.value,
                            {"actor": name},
                        )
                    )
            old = self.previous.get(name)
            if old is not None and len(old) >= 3 and len(pose) >= 3:
                drift = math.sqrt(sum((pose[i] - old[i]) ** 2 for i in range(3)))
                if name in held and held.get(name) in (None, False, ""):
                    if drift > self.config.drop_distance:
                        found.append(
                            MonitorEvent(
                                "object_drop",
                                tick,
                                True,
                                Observability.OBSERVABLE.value,
                                {"actor": name, "drift": drift},
                            )
                        )
                elif drift > self.config.slip_distance:
                    found.append(
                        MonitorEvent(
                            "grasp_slip",
                            tick,
                            False,
                            Observability.OBSERVABLE_EQUIVALENT.value,
                            {"actor": name, "drift": drift},
                        )
                    )
            if closed.get(name) and not held.get(name):
                found.append(
                    MonitorEvent(
                        "grasp_miss",
                        tick,
                        True,
                        Observability.OBSERVABLE_EQUIVALENT.value,
                        {"actor": name},
                    )
                )
            self.previous[name] = pose
        if any(not math.isfinite(x) or abs(x) > self.config.max_speed for x in values):
            found.append(
                MonitorEvent(
                    "physics_invalid",
                    tick,
                    True,
                    Observability.NONE.value,
                    {"max_speed": self.config.max_speed},
                )
            )
        self.events.extend(found)
        return tuple(found)

    def ingest(self, fact: Any, *, tick: int | None = None):
        return self.observe(fact, tick=tick)

    def hard_event(self):
        return next((event for event in self.events if event.hard), None)

    def clear(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.previous.clear()
        self.held_previous.clear()
        self.events.clear()


def detect_events(facts: Iterable[Any], config: MonitorConfig | None = None) -> list[MonitorEvent]:
    monitor = EventMonitor(config)
    result: list[MonitorEvent] = []
    for fact in facts:
        result.extend(monitor.observe(fact))
    return result
