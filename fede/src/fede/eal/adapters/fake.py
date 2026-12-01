"""Deterministic, dependency-free EaL adapter used by every CI gate.

The fake world is intentionally tiny, but it exercises the same evidence
boundaries as native adapters: requested/clipped/applied actions, pre/post
observations, immutable events and replay-prefix checkpoints.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..detectors import EventDetector
from ..timeline import Timeline, TimelineEvent
from .base import (
    AdapterCapabilities,
    AdapterError,
    CheckpointRecord,
    EaLAdapter,
    NativeAction,
    ObservationSample,
    action_digest,
    canonical_hash,
)

FAULTS = frozenset(
    {
        "grasp_miss",
        "grasp_slip",
        "object_drop",
        "wrong_object",
        "translation_x",
        "translation_y",
        "translation_z",
        "translation",
        "rotation_x",
        "rotation_y",
        "rotation_z",
        "rotation",
        "wrong_sequence",
        "unintended_contact",
        "timeout",
        "physics_invalid",
    }
)


@dataclass
class _State:
    tick: int = 0
    object_pos: list[float] | None = None
    object_velocity: list[float] | None = None
    robot_pos: list[float] | None = None
    held: bool = False
    placed: bool = False
    valid: bool = True

    def __post_init__(self) -> None:
        self.object_pos = list(self.object_pos or [0.0, 0.0, 0.2])
        self.object_velocity = list(self.object_velocity or [0.0, 0.0, 0.0])
        self.robot_pos = list(self.robot_pos or [0.0, 0.0, 0.0])

    def as_dict(self) -> dict[str, Any]:
        return {
            "tick": self.tick,
            "object_pos": list(self.object_pos or ()),
            "object_velocity": list(self.object_velocity or ()),
            "robot_pos": list(self.robot_pos or ()),
            "held": self.held,
            "placed": self.placed,
            "valid": self.valid,
            "task_success": self.placed,
        }


class FakeAdapter(EaLAdapter):
    """A fixed-dt 20 Hz world with byte-identical replay."""

    dt = 0.05

    def __init__(self, *, seed: int = 0, max_ticks: int = 32):
        self.seed = int(seed)
        self.max_ticks = int(max_ticks)
        self.spec: dict[str, Any] = {}
        self.attempt_id = ""
        self.episode_id = ""
        self.state = _State()
        self._checkpoint: CheckpointRecord | None = None

    def hello(self) -> dict[str, Any]:
        return AdapterCapabilities(
            backend="fake",
            native_clone=True,
            replay_prefix=True,
            sensors=("proprio", "ego_rgb", "depth", "semantic"),
            determinism_tier="T0_bitwise",
            status="available",
            limits={"max_ticks": self.max_ticks},
        ).to_dict()

    def start_episode(self, spec: Mapping[str, Any]) -> dict[str, Any]:
        self.spec = dict(spec)
        self.seed = int(self.spec.get("seed", self.seed))
        self.episode_id = str(self.spec.get("episode_id", self.spec.get("episode_key", "ep_fake")))
        self.state = _State()
        self._checkpoint = None
        return {
            "status": "available",
            "episode_id": self.episode_id,
            "initial_state_hash": canonical_hash(self.state.as_dict()),
            "stage_sha256": self.spec.get("stage_sha256", "sha256:fake-stage-v1"),
        }

    def _observation(self, timeline: Timeline, *, attempt_id: str) -> ObservationSample:
        state = self.state.as_dict()
        sample_id = f"obs_{attempt_id}_{self.state.tick:06d}"
        sample = ObservationSample(
            sample_id=sample_id,
            attempt_id=attempt_id,
            branch_epoch=timeline.branch_epoch,
            local_tick=self.state.tick,
            physics_tick=self.state.tick,
            sim_time=self.state.tick * self.dt,
            world_fact=copy.deepcopy(state),
            robot_observable={
                "proprio": {"robot_pos": list(self.state.robot_pos or ())},
                "eef": list(self.state.robot_pos or ()),
                "gripper": {"closed": bool(self.state.held)},
            },
            availability={"world_fact": True, "robot_observable": True, "ego_rgb": False, "depth": False, "semantic": False},
        )
        timeline.append_observation(sample)
        return sample

    def _apply(self, requested: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        req = dict(requested)
        raw_velocity = req.get("velocity", req.get("robot_velocity", [0.0, 0.0, 0.0]))
        velocity = [float(value) for value in list(raw_velocity)[:3]]
        velocity += [0.0] * (3 - len(velocity))
        clipped = [max(-0.25, min(0.25, value)) for value in velocity]
        applied = {"velocity": clipped, "gripper_closed": bool(req.get("gripper_closed", False))}
        requested_out = {
            "velocity": velocity,
            "gripper_closed": bool(req.get("gripper_closed", False)),
        }
        if req.get("stage") is not None:
            requested_out["stage"] = str(req["stage"])
        if req.get("grasp") is not None:
            requested_out["grasp"] = bool(req["grasp"])
        return requested_out, {"velocity": clipped}, applied

    def _step(self, applied: Mapping[str, Any], fault: Mapping[str, Any]) -> None:
        velocity = list(applied.get("velocity", [0.0, 0.0, 0.0]))
        self.state.robot_pos = [a + b for a, b in zip(self.state.robot_pos or [0.0] * 3, velocity)]
        self.state.object_velocity = list(velocity if self.state.held else [0.0, 0.0, 0.0])
        if self.state.held:
            self.state.object_pos = list(self.state.robot_pos)
            self.state.object_pos[2] += 0.2
        if applied.get("gripper_closed") and not fault.get("grasp_miss") and self.state.tick >= 1:
            self.state.held = True
        if not applied.get("gripper_closed") and self.state.held and self.state.robot_pos[0] >= 0.8:
            self.state.held = False
            self.state.placed = True
        self.state.tick += 1
        if fault.get("object_drop") or fault.get("grasp_slip"):
            self.state.held = False
            self.state.object_pos = [self.state.robot_pos[0], self.state.robot_pos[1], -0.1]
        if fault.get("translation_x"):
            self.state.object_pos[0] += float(fault.get("translation_x") if isinstance(fault.get("translation_x"), (int, float)) else 0.1)
        if fault.get("translation_y"):
            self.state.object_pos[1] += float(fault.get("translation_y") if isinstance(fault.get("translation_y"), (int, float)) else 0.1)
        if fault.get("translation_z"):
            self.state.object_pos[2] += float(fault.get("translation_z") if isinstance(fault.get("translation_z"), (int, float)) else 0.1)
        if fault.get("physics_invalid"):
            self.state.valid = False

    def run_attempt(self, request: Mapping[str, Any]) -> dict[str, Any]:
        request = dict(request)
        self.attempt_id = str(request.get("attempt_id", "attempt_fake"))
        fault_value = request.get("failure", request.get("injected_failure"))
        if isinstance(fault_value, str):
            fault = {fault_value: True}
        else:
            fault = dict(fault_value or {})
        unknown = set(fault) - FAULTS - {"at_tick", "mode"}
        if unknown:
            raise ValueError(f"unknown fake fault(s): {sorted(unknown)}")
        fault_at = int(request.get("failure_at", fault.get("at_tick", 3))) if fault else None
        actions_input = request.get("actions")
        if actions_input is None:
            actions_input = [
                {"velocity": [0.0, 0.0, 0.0], "gripper_closed": True, "stage": "grasp"},
                *([{"velocity": [0.25, 0.0, 0.0], "gripper_closed": True, "stage": "transport"}] * 4),
                {"velocity": [0.0, 0.0, 0.0], "gripper_closed": False, "stage": "place"},
            ]
        # A recovery suffix may explicitly start at the supplied checkpoint.
        if request.get("checkpoint") and isinstance(request["checkpoint"], Mapping):
            self.restore_checkpoint(request["checkpoint"])
        timeline = Timeline(self.attempt_id, branch_epoch=int(request.get("branch_epoch", 0)), dt=self.dt)
        pre = self._observation(timeline, attempt_id=self.attempt_id)
        checkpoint: CheckpointRecord | None = None
        all_events: list[TimelineEvent] = []
        for action_number, requested_input in enumerate(actions_input):
            if self.state.tick >= self.max_ticks:
                fault.setdefault("timeout", True)
            active_fault = fault if fault and (fault_at is None or self.state.tick >= fault_at) else {}
            requested, clipped, applied = self._apply(requested_input)
            before = self.state.as_dict()
            self._step(applied, active_fault)
            post = self._observation(timeline, attempt_id=self.attempt_id)
            events = EventDetector().detect(
                before,
                self.state.as_dict(),
                attempt_id=self.attempt_id,
                tick=post.local_tick - 1,
                action=requested_input,
                fault=active_fault,
                branch_epoch=timeline.branch_epoch,
            )
            for event in events:
                if event.event_id not in {item.event_id for item in all_events}:
                    all_events.append(event)
                    timeline.append_event(event)
            native = NativeAction(
                action_index=action_number,
                attempt_id=self.attempt_id,
                branch_epoch=timeline.branch_epoch,
                local_tick=pre.local_tick,
                physics_tick=pre.physics_tick,
                pre_sample_id=pre.sample_id,
                post_sample_id=post.sample_id,
                requested=requested,
                clipped=clipped,
                applied=applied,
                hold_ticks=1,
                event_ids=tuple(event.event_id for event in events),
            )
            timeline.append_action(native)
            pre = post
            if events and checkpoint is None and any(event.level in {"recoverable_failure", "terminal", "infrastructure"} for event in events):
                checkpoint = self._make_checkpoint(timeline, all_events)
                self._checkpoint = checkpoint
            if self.state.placed or not self.state.valid or any(event.kind in {"drop", "timeout", "physics_invalid", "out_of_bounds"} for event in events):
                break
        timeline.assert_valid()
        state_digest = canonical_hash(self.state.as_dict())
        has_physics_invalid = not self.state.valid or any(event.kind == "physics_invalid" for event in all_events)
        status = "physics_invalid" if has_physics_invalid else "valid"
        if any(event.kind == "timeout" for event in all_events):
            status = "valid"
        success = bool(self.state.placed and not has_physics_invalid)
        if success:
            outcome = "episode_recovery_success" if request.get("attempt_kind") == "recovery" else "first_success"
        elif request.get("attempt_kind") == "recovery":
            outcome = "correction_still_fail" if status == "valid" else None
        else:
            outcome = "complete_fail" if status == "valid" else None
        result = {
            "schema": "fede.eal.attempt_result.v1",
            "attempt_id": self.attempt_id,
            "episode_id": self.episode_id,
            "attempt_kind": request.get("attempt_kind", "initial"),
            "status": status,
            "outcome": outcome,
            "actions": [action.to_dict() for action in timeline.actions],
            "observations": [sample.to_dict() for sample in timeline.observations],
            "events": [event.to_dict() for event in timeline.events],
            "state": self.state.as_dict(),
            "state_digest": state_digest,
            "action_digest": action_digest(timeline.actions),
            "event_digest": canonical_hash([event.to_dict() for event in timeline.events]),
            "checkpoint": checkpoint.to_dict() if checkpoint else None,
            "injected_failure": {"config": fault, "sha256": canonical_hash(fault)} if fault else None,
            "determinism_tier": "T0_bitwise",
            "capability": self.hello(),
        }
        return result

    def _make_checkpoint(self, timeline: Timeline, events: list[TimelineEvent]) -> CheckpointRecord:
        return CheckpointRecord(
            checkpoint_id=f"cp_{self.attempt_id}_{self.state.tick:06d}",
            source_attempt_id=self.attempt_id,
            episode_id=self.episode_id,
            branch_epoch=timeline.branch_epoch,
            local_tick=self.state.tick,
            physics_tick=self.state.tick,
            physics_state_digest=canonical_hash(self.state.as_dict()),
            execution_context_digest=canonical_hash({"seed": self.seed, "spec": self.spec}),
            observation_digest=canonical_hash(timeline.observations[-1].to_dict()),
            replay_plan=tuple(action.to_dict() for action in timeline.actions),
            state=copy.deepcopy(self.state.as_dict()),
        )

    def clone_checkpoint(self, checkpoint_id: str | None = None) -> CheckpointRecord:
        if self._checkpoint is None or (checkpoint_id and self._checkpoint.checkpoint_id != checkpoint_id):
            raise AdapterError("checkpoint is unavailable")
        return copy.deepcopy(self._checkpoint)

    def restore_checkpoint(self, checkpoint: Mapping[str, Any] | CheckpointRecord) -> dict[str, Any]:
        value = checkpoint.to_dict() if hasattr(checkpoint, "to_dict") else dict(checkpoint)
        expected = str(value.get("physics_state_digest", value.get("state_digest", "")))
        state = value.get("state")
        if not isinstance(state, Mapping):
            raise AdapterError("checkpoint has no state evidence")
        restored = _State(
            tick=int(state.get("tick", value.get("local_tick", 0))),
            object_pos=list(state.get("object_pos", [0.0, 0.0, 0.2])),
            object_velocity=list(state.get("object_velocity", [0.0, 0.0, 0.0])),
            robot_pos=list(state.get("robot_pos", [0.0, 0.0, 0.0])),
            held=bool(state.get("held", False)),
            placed=bool(state.get("placed", False)),
            valid=bool(state.get("valid", True)),
        )
        actual = canonical_hash(restored.as_dict())
        if expected and actual != expected:
            raise AdapterError(f"checkpoint digest mismatch: expected {expected}, got {actual}")
        self.state = restored
        return {"status": "restored", "restore_mode": "replay_prefix", "state_digest": actual, "source_checkpoint_id": value.get("checkpoint_id")}

    def replay(self, request: Mapping[str, Any]) -> dict[str, Any]:
        request = dict(request)
        if request.get("checkpoint"):
            self.restore_checkpoint(request["checkpoint"])
        else:
            # Open-loop replay always starts from the recorded initial state,
            # in a fresh deterministic context.
            self.state = _State()
        actions = []
        for row in request.get("actions", ()):
            if isinstance(row, Mapping) and isinstance(row.get("requested"), Mapping):
                actions.append(dict(row["requested"]))
            else:
                actions.append(dict(row) if isinstance(row, Mapping) else row)
        return self.run_attempt({**request, "actions": actions, "attempt_id": request.get("attempt_id", "replay"), "failure": None})

    def close_episode(self) -> dict[str, Any]:
        return {"status": "closed", "episode_id": self.episode_id}


FakeWorldAdapter = FakeAdapter

__all__ = ["FAULTS", "FakeAdapter", "FakeWorldAdapter"]

