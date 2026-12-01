"""Synthetic fault state machines; physical outcomes are qualified separately."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tools.fede.aspire_actuator_fault import ChallengeActuatorFault, validate_fault_request


class FixtureEnv:
    def __init__(self):
        self.robosuite_env = SimpleNamespace(action_spec=(np.full(16, -1.), np.full(16, 1.)))


def request(mode):
    return {"challenge_actuator_fault": {"mode": mode}, "execution_role": "challenge_collection",
            "record_native_stream": True}


def test_faults_are_explicit_challenge_only_fresh_roots_with_raw_recording():
    assert validate_fault_request({}) is None
    for change in ({"execution_role": "production_collection"}, {"execution_role": "round_evaluation"},
                   {"record_native_stream": False}, {"resume_from": "old-checkpoint.npz"}):
        with pytest.raises(ValueError):
            validate_fault_request({**request("donor_first_grasp_dropout"), **change})
    with pytest.raises(ValueError):
        validate_fault_request(request("invented_success"))


def test_first_donor_dropout_clears_only_on_the_next_open_and_allows_retry():
    fault = ChallengeActuatorFault(request("donor_first_grasp_dropout"), FixtureEnv())
    command = np.linspace(-.8, .8, 16)
    original = command.copy()
    fault.tool_start("open_gripper_arm0", 0)
    assert fault.apply(command, 0)[1] is None
    fault.tool_start("close_gripper_arm0", 30)
    delivered, evidence = fault.apply(command, 30)
    assert delivered[7] == -1. and np.array_equal(delivered[np.arange(16) != 7], command[np.arange(16) != 7])
    assert np.array_equal(command, original)
    assert evidence["generator_requested_env_action"] == command.tolist()
    assert evidence["delivered_env_action"] == delivered.tolist() and evidence["imitation_mask"] is False
    fault.tool_start("move_to_joints_arm0", 60)
    assert fault.apply(command, 60)[1]["affected"] is True
    fault.tool_start("open_gripper_arm1", 80)
    assert fault.active is True
    fault.tool_start("open_gripper_arm0", 90)
    assert fault.apply(command, 90)[1] is None
    fault.tool_start("close_gripper_arm0", 120)
    assert fault.apply(command, 120)[1] is None
    assert fault.receipt()["cleared_env_tick"] == 90
    assert fault.receipt()["close_tool_calls"] == 2


@pytest.mark.parametrize("mode,index,trigger", [
    ("receiver_stuck_open", 15, "close_gripper_arm1"),
    ("donor_all_grasps_dropout", 7, "close_gripper_arm0")])
def test_persistent_failures_modify_only_the_selected_native_gripper(mode, index, trigger):
    fault = ChallengeActuatorFault(request(mode), FixtureEnv())
    command = np.ones(16)
    assert fault.apply(command, 0)[1] is None
    fault.tool_start(trigger, 12)
    fault.tool_start("open_gripper_arm0", 30)
    fault.tool_start("open_gripper_arm1", 60)
    delivered, evidence = fault.apply(command, 90)
    assert delivered[index] == -1. and np.count_nonzero(delivered != command) == 1
    assert evidence["env_tick"] == 90 and evidence["activation_env_tick"] == 12
    assert fault.receipt()["affected_native_steps"] == 1 and fault.receipt()["changed_native_steps"] == 1
