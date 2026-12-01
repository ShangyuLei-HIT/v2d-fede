"""Explicit challenge-only faults in delivered native gripper commands.

The state machine cannot edit simulator state, native predicates or policy code.
No mode is inferred from a task outcome. Disabled requests preserve all inputs.
"""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np

MODES = {"donor_first_grasp_dropout", "receiver_stuck_open", "donor_all_grasps_dropout"}


def validate_fault_request(request):
    value = request.get("challenge_actuator_fault")
    if value is None:
        return None
    if (not isinstance(value, dict) or set(value) != {"mode"}
            or value.get("mode") not in MODES):
        raise ValueError("challenge_actuator_fault requires one explicit supported mode")
    if request.get("execution_role") != "challenge_collection":
        raise ValueError("actuator faults are permitted only for challenge_collection")
    if request.get("record_native_stream") is not True:
        raise ValueError("challenge actuator faults require the native request/delivery stream")
    if request.get("resume_from"):
        raise ValueError("challenge fault state machines require a new physical reset root")
    return dict(value)


class ChallengeActuatorFault:
    def __init__(self, request, env):
        self.config = validate_fault_request(request)
        if self.config is None:
            raise ValueError("disabled faults do not instantiate an intervention")
        self.mode = self.config["mode"]
        self.active, self.activated_tick, self.cleared_tick = False, None, None
        self.close_count, self.affected_steps, self.changed_steps = 0, 0, 0
        self.events = []
        self.index = 15 if self.mode == "receiver_stuck_open" else 7
        low, high = (np.asarray(x) for x in env.robosuite_env.action_spec)
        if low.shape != (16,) or high.shape != (16,) or low[self.index] != -1. or high[self.index] != 1.:
            raise ValueError("challenge requires the actual normalized Panda gripper -1/+1 input range")
        self.source_sha256 = "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.native_mapping_source_sha256 = "sha256:" + hashlib.sha256(Path(inspect.getfile(type(env))).read_bytes()).hexdigest()

    def tool_start(self, tool, tick):
        close_tool = "close_gripper_arm1" if self.index == 15 else "close_gripper_arm0"
        if tool == close_tool:
            self.close_count += 1
            if self.activated_tick is None:
                self.active, self.activated_tick = True, tick
                self.events.append({"kind": "fault_activated", "tool": tool, "env_tick": tick})
        elif (tool == "open_gripper_arm0" and self.mode == "donor_first_grasp_dropout"
                and self.active):
            self.active, self.cleared_tick = False, tick
            self.events.append({"kind": "fault_cleared_for_retry", "tool": tool, "env_tick": tick})

    def apply(self, generator_requested, tick):
        requested = np.asarray(generator_requested, dtype=float)
        if requested.shape != (16,) or not np.isfinite(requested).all():
            raise ValueError("fault adapter requires a finite actual 16-component env input")
        delivered = requested.copy()
        if not self.active:
            return delivered, None
        delivered[self.index] = -1.  # Native fraction=1 (open) maps to 1 - 2*fraction.
        changed = not np.array_equal(requested, delivered)
        self.affected_steps += 1
        self.changed_steps += int(changed)
        return delivered, {"schema": "fede.aspire.challenge_actuator_fault.v1", "mode": self.mode,
            "execution_role": "challenge_collection", "source_sha256": self.source_sha256,
            "native_mapping_source_sha256": self.native_mapping_source_sha256,
            "env_tick": tick, "activation_env_tick": self.activated_tick,
            "affected": True, "changed": changed, "affected_action_indexes": [self.index],
            "generator_requested_env_action": requested.tolist(), "delivered_env_action": delivered.tolist(),
            "action_semantics": "requested_env_action is the actual native env.step input after this intervention",
            "imitation_mask": False}

    def receipt(self):
        return {"schema": "fede.aspire.challenge_actuator_fault.v1", "mode": self.mode,
            "execution_role": "challenge_collection", "source_sha256": self.source_sha256,
            "native_mapping_source_sha256": self.native_mapping_source_sha256,
            "activation_env_tick": self.activated_tick, "cleared_env_tick": self.cleared_tick,
            "close_tool_calls": self.close_count, "affected_native_steps": self.affected_steps,
            "changed_native_steps": self.changed_steps, "events": self.events,
            "expected_task_outcome": "not prescribed; determined by frozen native evaluator",
            "simulator_state_mutated": False, "native_grader_modified": False}
