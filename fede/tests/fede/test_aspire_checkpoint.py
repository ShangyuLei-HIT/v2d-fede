"""Synthetic restore fixtures; a native replay receipt is still required."""
from __future__ import annotations

import importlib.util
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "tools/fede/aspire_checkpoint.py"
SPEC = importlib.util.spec_from_file_location("fede_staged_checkpoint", MODULE_PATH)
checkpoint = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checkpoint)


def env():
    data = SimpleNamespace(**{name: np.array([.25]) for name in checkpoint.FIELDS if name != "time"})
    data.time, data.ncon, data.contact = .3, 0, []
    model = SimpleNamespace(**{name: np.zeros((1, 3)) for name in
        ("body_pos", "body_quat", "geom_pos", "geom_size", "cam_pos", "cam_quat")})
    model.get_xml = lambda: "<mujoco><worldbody/></mujoco>"
    part = SimpleNamespace(goal_qpos=np.array([.6]), interpolator=SimpleNamespace(goal=np.array([.8]), step=4))
    robot = SimpleNamespace(composite_controller=SimpleNamespace(part_controllers={"right": part}),
                            gripper={"right": SimpleNamespace(current_action=np.array([.1]))})
    native = SimpleNamespace(sim=SimpleNamespace(data=data, model=model, forward=lambda: None),
        robots=[robot], timestep=30, cur_time=.3, done=False)
    value = SimpleNamespace(robosuite_env=native, _sim_step_count=30, _step_count=2,
        _gripper_fraction_0=.2, _gripper_fraction_1=.4, _rng=np.random.default_rng(7))

    def observe():
        native.sim.forward()
        data.qacc_warmstart[:] = 100
        data.ctrl[:] = 200
        random.random()
        np.random.random()
        return {"agentview": {"images": {"rgb": np.array([data.qpos[0]])}}, "joint_positions": data.qpos.copy()}

    value.get_observation = observe
    return value


def identity(value):
    return checkpoint.identity(value, task="two_arm_handover", seed=101,
        versions={"mujoco": "fixture"}, controller_source="fixture-controller", worker_source="fixture-worker")


def test_restores_rng_controller_budget_and_fresh_observations(tmp_path):
    value = env()
    binding = identity(value)
    path = tmp_path / "checkpoint.npz"
    meta = checkpoint.save_checkpoint(path, value, binding, program_hash="sha256:parent")
    expected_random = random.random()
    expected_numpy = np.random.random()
    expected_generator = value._rng.random()
    value.robosuite_env.sim.data.qpos[:] = 9
    value._sim_step_count = 0
    value.robosuite_env.robots[0].composite_controller.part_controllers["right"].goal_qpos[:] = 99
    value.robosuite_env.robots[0].composite_controller.part_controllers["right"].interpolator.step = 88
    checkpoint.restore_checkpoint(path, value, binding, parent_program_hash="sha256:parent")
    assert value._sim_step_count == 30 and value._step_count == 2
    assert value._gripper_fraction_0 == .2
    part = value.robosuite_env.robots[0].composite_controller.part_controllers["right"]
    assert part.goal_qpos[0] == .6 and part.interpolator.step == 4
    assert random.random() == expected_random and np.random.random() == expected_numpy
    assert value._rng.random() == expected_generator
    observation, receipt = checkpoint.fresh_observation(value)
    assert observation["agentview"]["images"]["rgb"][0] == .25
    assert receipt["rgb_observed_step"] == receipt["depth_observed_step"] == 30
    assert receipt["sim_time"] == .3 and receipt["state_and_contacts_match"] is True
    assert value.robosuite_env.sim.data.ctrl[0] == .25
    assert value.robosuite_env.sim.data.qacc_warmstart[0] == .25
    assert meta["continuous_training_status"] == "requires_native_restore_and_replay_validation"


@pytest.mark.parametrize("field", ["scene_hash", "model_hash", "runtime_hash", "controller_hash", "harness_hash", "resume_entry_hash"])
def test_identity_mismatch_rejected_before_state_change(tmp_path, field):
    value = env()
    binding = identity(value)
    path = tmp_path / "checkpoint.npz"
    checkpoint.save_checkpoint(path, value, binding, program_hash="parent")
    value.robosuite_env.sim.data.qpos[:] = 9
    with pytest.raises(ValueError, match="identity mismatch"):
        checkpoint.restore_checkpoint(path, value, {**binding, field: "different"}, parent_program_hash="parent")
    assert value.robosuite_env.sim.data.qpos[0] == 9


def test_parent_program_and_legacy_checkpoint_cannot_bypass_identity(tmp_path):
    value, path = env(), tmp_path / "checkpoint.npz"
    binding = identity(value)
    checkpoint.save_checkpoint(path, value, binding, program_hash="parent")
    with pytest.raises(ValueError, match="parent source"):
        checkpoint.restore_checkpoint(path, value, binding, parent_program_hash="wrong")
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, qpos=np.zeros(1), qvel=np.zeros(1))
    with pytest.raises(ValueError, match="debug-only"):
        checkpoint.restore_checkpoint(legacy, value, binding, parent_program_hash="parent")


def test_restored_observation_cannot_advance_physics(tmp_path):
    value = env()
    value.get_observation = lambda: setattr(value, "_sim_step_count", 31)
    with pytest.raises(ValueError, match="advanced restored state"):
        checkpoint.fresh_observation(value)


def test_checkpoint_is_immutable_and_uses_no_pickle(tmp_path):
    value, path = env(), tmp_path / "checkpoint.npz"
    checkpoint.save_checkpoint(path, value, identity(value), program_hash="parent")
    with np.load(path, allow_pickle=False) as archive:
        assert archive["fede_metadata"].dtype == np.uint8
    with pytest.raises(FileExistsError):
        checkpoint.save_checkpoint(path, value, identity(value), program_hash="parent")


def test_panda_gripper_action_expansion_binds_actual_finger_joint_count(tmp_path):
    value, path = env(), tmp_path / "checkpoint.npz"
    gripper = value.robosuite_env.robots[0].gripper["right"]
    gripper.joints = ["left-finger", "right-finger"]
    gripper.current_action = np.array([-1., 1.])
    binding = identity(value)
    checkpoint.save_checkpoint(path, value, binding, program_hash="parent")
    gripper.current_action = np.zeros(1)
    checkpoint.restore_checkpoint(path, value, binding, parent_program_hash="parent")
    np.testing.assert_array_equal(gripper.current_action, [-1., 1.])
    gripper.joints = ["wrong-model-one-finger"]
    gripper.current_action = np.zeros(1)
    with pytest.raises(ValueError, match="layout mismatch"):
        checkpoint.restore_checkpoint(path, value, binding, parent_program_hash="parent")


def test_controller_dynamic_torque_cache_can_grow_from_reset_scalar(tmp_path):
    value, path = env(), tmp_path / "checkpoint.npz"
    part = value.robosuite_env.robots[0].composite_controller.part_controllers["right"]
    part.joint_dim = 1
    part.torques = np.array([12.5])
    binding = identity(value)
    checkpoint.save_checkpoint(path, value, binding, program_hash="parent")
    part.torques = 0
    checkpoint.restore_checkpoint(path, value, binding, parent_program_hash="parent")
    np.testing.assert_array_equal(part.torques, [12.5])


def test_controller_lazily_created_declared_velocity_cache_restores(tmp_path):
    class LazyController(SimpleNamespace):
        def run_controller(self):
            self.vels = np.array([.2])

    value, path = env(), tmp_path / "checkpoint.npz"
    composite = value.robosuite_env.robots[0].composite_controller
    part = LazyController(**vars(composite.part_controllers["right"]))
    composite.part_controllers["right"] = part
    part.run_controller()
    binding = identity(value)
    checkpoint.save_checkpoint(path, value, binding, program_hash="parent")
    del part.vels
    checkpoint.restore_checkpoint(path, value, binding, parent_program_hash="parent")
    np.testing.assert_array_equal(part.vels, [.2])
