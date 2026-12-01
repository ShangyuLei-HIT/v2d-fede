"""Backend-neutral world facts collected by EaL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ActorFact:
    name: str
    category: str = ""
    pose: tuple[float, ...] = ()
    velocity: tuple[float, ...] = ()
    qpos: tuple[float, ...] = ()
    dynamic: bool = True


@dataclass(frozen=True)
class WorldFact:
    tick: int
    actors: tuple[ActorFact, ...] = ()
    joint_qpos: tuple[float, ...] = ()
    joint_qvel: tuple[float, ...] = ()
    gripper_opening: dict[str, float] = field(default_factory=dict)
    held: dict[str, str | None] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "actors": [
                {
                    "name": a.name,
                    "category": a.category,
                    "pose": list(a.pose),
                    "velocity": list(a.velocity),
                    "qpos": list(a.qpos),
                    "dynamic": a.dynamic,
                }
                for a in self.actors
            ],
            "joint_qpos": list(self.joint_qpos),
            "joint_qvel": list(self.joint_qvel),
            "gripper_opening": dict(self.gripper_opening),
            "held": dict(self.held),
            "extra": self.extra,
        }

    def digest(self) -> str:
        from fede_runtime.ids import state_digest

        chunks = []
        for actor in self.actors:
            chunks.extend((actor.pose, actor.velocity, actor.qpos))
        chunks.extend((self.joint_qpos, self.joint_qvel))
        return state_digest(*chunks, names=tuple(a.name for a in self.actors))


def fact_from_dict(data: dict[str, Any]) -> WorldFact:
    return WorldFact(
        tick=int(data.get("tick", 0)),
        actors=tuple(
            ActorFact(
                name=str(a.get("name", "")),
                category=str(a.get("category", "")),
                pose=tuple(float(x) for x in a.get("pose", ())),
                velocity=tuple(float(x) for x in a.get("velocity", ())),
                qpos=tuple(float(x) for x in a.get("qpos", ())),
                dynamic=bool(a.get("dynamic", True)),
            )
            for a in data.get("actors", ())
        ),
        joint_qpos=tuple(float(x) for x in data.get("joint_qpos", ())),
        joint_qvel=tuple(float(x) for x in data.get("joint_qvel", ())),
        gripper_opening={str(k): float(v) for k, v in data.get("gripper_opening", {}).items()},
        held={str(k): (None if v is None else str(v)) for k, v in data.get("held", {}).items()},
        extra=dict(data.get("extra", {})),
    )
