from __future__ import annotations

import pytest

from fede.eal.cap_executor import (
    EALCAPExecutor,
    EALCAPWorker,
    sorting_gripper_lower,
    tote_gripper_lower,
)
from fede.eal.ik_lowering import sorting_ik_lowering, tote_ik_lowering

PROGRAM = '''PROGRAM = {"schema": "fede.program.v1"}
def block_01_wait(self):
    self.delay(2)
    self.mark("smoke")
'''


def test_sorting_cap_program_lowers_waits_to_native_commands():
    result = EALCAPExecutor("logistics_sorting").execute(PROGRAM)
    assert result["program_ok"] is True
    assert result["native_execution"] is False
    assert len(result["native_actions"]) == 2
    assert all("seconds" in action for action in result["native_actions"])


def test_tote_cap_program_lowers_waits_to_hold_ticks():
    result = EALCAPExecutor("tote_exchange").execute(PROGRAM)
    assert result["program_ok"] is True
    assert result["native_actions"] == [{"hold_ticks": 1}, {"hold_ticks": 1}]


def test_geometry_call_requires_task_specific_lowering():
    source = '''PROGRAM = {"schema": "fede.program.v1"}
def block_01_move(self):
    self.move(self.move_by_displacement("left", z=0.05))
'''
    result = EALCAPExecutor("logistics_sorting").execute(source)
    assert result["program_ok"] is False
    assert "needs a task-specific IK/native lowering" in result["error"]


def test_task_rejects_unknown_name():
    with pytest.raises(ValueError):
        EALCAPExecutor("unknown")


def test_worker_keeps_native_pending_when_adapter_is_not_attached():
    class PendingAdapter:
        def __init__(self):
            self.closed = False

        def start_episode(self, spec):
            return {"status": "native_validation_pending", "failure_class": "no_isaac"}

        def close_episode(self):
            self.closed = True

    adapter = PendingAdapter()
    result = EALCAPWorker("tote_exchange", adapter).run(
        PROGRAM, {"task": "tote_exchange", "episode_id": "ep_smoke"})
    assert result["program_ok"] is True
    assert result["adapter_result"]["status"] == "native_validation_pending"
    assert adapter.closed


def test_default_offline_program_can_read_both_channels_without_mutating_inputs():
    context = {"world_fact": {"parcel": {"position": [1., 2., 3.]}},
               "robot_observable": {"joint_positions": [0.25]}}
    executor = EALCAPExecutor("logistics_sorting", context=context)
    source = '''PROGRAM = {"schema": "fede.program.v1"}
def block_01_read(self):
    self.mem["position"] = self.world_fact["parcel"]["position"]
    self.mem["joints"] = self.robot_observable["joint_positions"]
    self.delay(1)
'''
    result = executor.execute(source)
    assert result["program_ok"], result["error"]
    assert executor.facade.mem["position"] == [1., 2., 3.]
    assert executor.facade.mem["joints"] == [0.25]
    executor.facade.mem["position"][0] = 999.
    assert context["world_fact"]["parcel"]["position"][0] == 1.
    assert result["condition_id"] == "fede_offline_data_engine"


@pytest.mark.parametrize("profile", ["online_runtime", "aspire_reference"])
@pytest.mark.parametrize("field", ["anchors", "context"])
def test_restricted_program_cannot_receive_nested_truth_through_anchors_or_context(profile, field):
    with pytest.raises(ValueError, match="privileged channel"):
        EALCAPExecutor("logistics_sorting", agent_profile=profile,
                       **{field: {"nested": {"world_fact": {"secret": 123}}}})


def test_gripper_lower_callbacks_emit_task_native_shapes():
    sorting = sorting_gripper_lower({
        "hand_joints": {"left": ["l0"], "right": ["r0"]},
        "hand_closed": {"left": [0.2], "right": [0.3]},
    })
    assert sorting("close_gripper", ("left", 0.0), {}) == [
        {"seconds": 0.02, "hand_targets": {"left": [0.2]}}
    ]
    tote = tote_gripper_lower({
        "joint_groups": {"left_gripper": ["l0", "l1"]},
        "joints": {"l0": {"control_limits": [0.0, 0.1]},
                   "l1": {"control_limits": [0.0, 0.1]}},
    })
    command = tote("open_gripper", ("left", 1.0), {})[0]
    assert command["hold_ticks"] == 1
    assert command["joint_positions"] == {"l0": 0.0, "l1": 0.0}


def test_sorting_ik_lowering_emits_bounded_arm_target_from_public_fk():
    from pathlib import Path

    import numpy as np

    from logistics_benchmark.runtime.helpers.kinematics import Arm

    urdf = Path("assets/real2sim/logistics_sorting_benchmark/assets/robot/g1_29dof_with_hand.urdf")
    arm = Arm(urdf, "left")
    seed = np.zeros(7)
    target, _ = arm.forward(seed)
    lower = sorting_ik_lowering(urdf=urdf, joint_seeds={"left": seed})
    command = lower("move_to_pose", ("left", target.tolist()), {})[0]
    assert len(command["arm_targets"]["left"]) == 7
    assert np.isfinite(command["arm_targets"]["left"]).all()


def test_tote_ik_lowering_emits_profile_joint_targets_from_public_fk():
    import json
    from pathlib import Path

    from fede.eal.tiago_kinematics import TiagoKinematics

    profile = json.loads(Path("assets/robots/pal_tiago_dual/profile.json").read_text())
    source = Path("assets/robots/pal_tiago_dual/source/tiago_dual.xml")
    kin = TiagoKinematics(source, profile)
    joints = {name: 0.0 for name in profile["joints"]}
    target = kin.frames(joints)["left_grasp"]
    lower = tote_ik_lowering(source=source, profile=profile, joint_seed=joints)
    command = lower("move_to_pose", ("left", target.tolist()), {})[0]
    assert command["hold_ticks"] == 1
    assert "arm_left_1_joint" in command["joint_positions"]
