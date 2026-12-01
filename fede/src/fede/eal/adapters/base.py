"""Backend independent EaL adapter contracts.

The adapter contract is intentionally small.  A backend may keep its native
state in whatever form it needs, but every control edge crossing this boundary
has a pre observation, an applied native action and a post observation.  The
Fake adapter and native adapters therefore share the same replay and timeline
code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

try:  # Keep this module usable while the M0 contracts are being migrated.
    from fede_runtime.ids import canonical_bytes, sha256
except ImportError:  # pragma: no cover - only used in an incomplete checkout
    import hashlib
    import json

    def canonical_bytes(value: Any) -> bytes:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

    def sha256(value: Any) -> str:
        return "sha256:" + hashlib.sha256(canonical_bytes(value)).hexdigest()


def canonical_hash(value: Any) -> str:
    """Hash a JSON-compatible value using the EAL canonical encoding."""

    return sha256(value)


@dataclass(frozen=True)
class AdapterCapabilities:
    """Capabilities reported by ``hello``.

    ``determinism_tier`` is evidence, not a promise inferred from the class
    name.  Fake is the only backend allowed to report T0 in phase one.
    """

    backend: str
    protocol_version: str = "eal-adapter-v1"
    native_clone: bool = False
    replay_prefix: bool = True
    sensors: tuple[str, ...] = ()
    determinism_tier: str = "T2_task_event_equivalent"
    status: str = "available"
    missing: tuple[str, ...] = ()
    limits: Mapping[str, int | float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "protocol_version": self.protocol_version,
            "native_clone": self.native_clone,
            "replay_prefix": self.replay_prefix,
            "sensors": list(self.sensors),
            "determinism_tier": self.determinism_tier,
            "status": self.status,
            "missing": list(self.missing),
            "limits": dict(self.limits),
        }


@dataclass(frozen=True)
class ObservationSample:
    """State/observation sample at a simulator boundary."""

    sample_id: str
    attempt_id: str
    branch_epoch: int
    local_tick: int
    physics_tick: int
    sim_time: float
    world_fact: Mapping[str, Any]
    robot_observable: Mapping[str, Any]
    availability: Mapping[str, bool] = field(default_factory=dict)
    source_fidelity: str = "full"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "fede.eal.observation.v1",
            "sample_id": self.sample_id,
            "attempt_id": self.attempt_id,
            "branch_epoch": self.branch_epoch,
            "local_tick": self.local_tick,
            "physics_tick": self.physics_tick,
            "sim_time": self.sim_time,
            "world_fact": dict(self.world_fact),
            "robot_observable": dict(self.robot_observable),
            "availability": dict(self.availability),
            "source_fidelity": self.source_fidelity,
        }


@dataclass(frozen=True)
class NativeAction:
    """Action submitted to a simulator immediately before physics steps."""

    action_index: int
    attempt_id: str
    branch_epoch: int
    local_tick: int
    physics_tick: int
    pre_sample_id: str
    post_sample_id: str
    requested: Mapping[str, Any]
    clipped: Mapping[str, Any]
    applied: Mapping[str, Any]
    hold_ticks: int = 1
    source: str = "control"
    action_timing: str = "pre_physics_step"
    action_status: str = "applied"
    event_ids: tuple[str, ...] = ()
    error_ref: str | None = None

    @property
    def native_action_index(self) -> int:
        return self.action_index

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "fede.eal.action.v1",
            "action_index": self.action_index,
            "native_action_index": self.action_index,
            "attempt_id": self.attempt_id,
            "branch_epoch": self.branch_epoch,
            "local_tick": self.local_tick,
            "physics_tick": self.physics_tick,
            "physics_tick_start": self.physics_tick,
            "physics_tick_end": self.physics_tick + self.hold_ticks,
            "control_tick": self.action_index,
            "pre_sample_id": self.pre_sample_id,
            "post_sample_id": self.post_sample_id,
            "observation_sample_id": self.pre_sample_id,
            "observation_ref": {"ref": f"observations.jsonl#{self.pre_sample_id}"},
            "world_fact_ref": {"ref": f"observations.jsonl#{self.pre_sample_id}/world_fact"},
            "robot_observable_ref": {"ref": f"observations.jsonl#{self.pre_sample_id}/robot_observable"},
            "requested": dict(self.requested),
            "clipped": dict(self.clipped),
            "applied": dict(self.applied),
            "hold_ticks": self.hold_ticks,
            "action_hold_ticks": self.hold_ticks,
            "action": dict(self.applied),
            "source": self.source,
            "action_timing": self.action_timing,
            "action_status": self.action_status,
            "event_ids": list(self.event_ids),
            "error_ref": self.error_ref,
        }


@dataclass(frozen=True)
class CheckpointRecord:
    """Immutable failure state evidence and replay reconstruction plan."""

    checkpoint_id: str
    source_attempt_id: str
    episode_id: str
    branch_epoch: int
    local_tick: int
    physics_tick: int
    physics_state_digest: str
    execution_context_digest: str
    observation_digest: str
    replay_plan: tuple[Mapping[str, Any], ...]
    state: Mapping[str, Any]
    restore_mode: str = "replay_prefix"
    rule: str = "checkpoint_v1"

    @property
    def state_digest(self) -> str:
        return self.physics_state_digest

    @property
    def tick(self) -> int:
        return self.local_tick

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "fede.eal.checkpoint.v1",
            "checkpoint_id": self.checkpoint_id,
            "source_attempt_id": self.source_attempt_id,
            "episode_id": self.episode_id,
            "branch_epoch": self.branch_epoch,
            "local_tick": self.local_tick,
            "physics_tick": self.physics_tick,
            "physics_state_digest": self.physics_state_digest,
            "execution_context_digest": self.execution_context_digest,
            "observation_digest": self.observation_digest,
            "state_digest": self.physics_state_digest,
            "replay_plan": [dict(item) for item in self.replay_plan],
            "state": dict(self.state),
            "restore_mode": self.restore_mode,
            "rule": self.rule,
        }


class AdapterError(RuntimeError):
    """A backend could not produce a valid EaL attempt."""


class AdapterUnavailable(AdapterError):
    """A backend dependency is not available; this is not a task failure."""


class EaLAdapter(ABC):
    """Synchronous simulator adapter protocol used by phase-one tooling."""

    @abstractmethod
    def hello(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def start_episode(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def run_attempt(self, request: Mapping[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def replay(self, request: Mapping[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def close_episode(self) -> dict[str, Any]:
        return {}

    def shutdown(self) -> None:
        return None


def action_digest(actions: Sequence[NativeAction | Mapping[str, Any]]) -> str:
    """Stable digest of an action stream, excluding wall-clock metadata."""

    from ..native_history_stream import is_disk_sequence
    streamed = is_disk_sequence(actions)
    if streamed:
        import hashlib
        import json
        digest = hashlib.sha256(b"[")
    rows = []
    for item in actions:
        row = item.to_dict() if isinstance(item, NativeAction) else dict(item)
        # Attempt-local references and event IDs are provenance, not action
        # semantics.  Excluding them makes a cold replay in a new attempt
        # comparable while still detecting any requested/clipped/applied edit.
        row = {
            key: value
            for key, value in row.items()
            if key
            not in {
                "attempt_id",
                "pre_sample_id",
                "post_sample_id",
                "observation_sample_id",
                "observation_ref",
                "world_fact_ref",
                "robot_observable_ref",
                "event_ids",
                "error_ref",
            }
        }
        if streamed:
            if rows:
                digest.update(b",")
            digest.update(json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(",", ":"),allow_nan=False).encode())
            rows = [None]  # Constant memory; track whether a separator is required.
        else:
            rows.append(row)
    if streamed:
        digest.update(b"]")
        return "sha256:"+digest.hexdigest()
    return canonical_hash(rows)


__all__ = [
    "AdapterCapabilities",
    "AdapterError",
    "AdapterUnavailable",
    "CheckpointRecord",
    "EaLAdapter",
    "NativeAction",
    "ObservationSample",
    "action_digest",
    "canonical_hash",
]
