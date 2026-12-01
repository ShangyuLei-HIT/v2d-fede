"""Exercise the actual initialization wrapper on an independent SDK lifecycle double."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "assets/real2sim/logistics_sorting_benchmark/src"))
from logistics_benchmark.runtime.backends.isaac_sdk_initial_state import source_initialized_articulation


class SDKArticulation:
    def __init__(self, **kwargs):
        self.dof_names = ["knee", "hip"]
        self.defaults = np.zeros(2)
        self.calls = []

    def initialize(self, physics_sim_view=None):
        self.calls.append("parent_initialize")

    def set_joints_default_state(self, *, positions, velocities, efforts):
        self.calls.append("Core_default_declaration")
        self.defaults, self.velocities, self.efforts = positions, velocities, efforts

    def post_reset(self):
        self.calls.append("parent_post_reset")
        self.positions = self.defaults.astype(np.float32)

    def get_joint_positions(self):
        return self.positions

    def get_joint_velocities(self):
        return self.velocities.astype(np.float32)

    def set_joint_positions(self, *args, **kwargs):
        raise AssertionError("Wrapper must not add a runtime state setter")


def test_source_defaults_follow_real_native_order_and_preserve_parent_reset():
    robot = source_initialized_articulation(SDKArticulation,
        {"initial_joint_positions": {"hip": -.1, "knee": .3}}, prim_path="/Robot")
    robot.initialize()
    robot.post_reset()
    assert robot.calls == ["parent_initialize", "Core_default_declaration", "Core_default_declaration", "parent_post_reset"]
    np.testing.assert_allclose(robot.positions, [.3, -.1])
    np.testing.assert_array_equal(robot.velocities, [0., 0.])
    np.testing.assert_array_equal(robot.efforts, [0., 0.])
    receipt = robot.source_initial_joint_defaults_receipt
    assert receipt["native_dof_order"] == ["knee", "hip"]
    assert receipt["position_native_dtype"] == "float32"
    assert receipt["parent_post_reset_preserved"] and not receipt["runtime_state_setters_added"]


def test_wrong_native_joint_set_rejects_instead_of_falling_back_to_zero():
    robot = source_initialized_articulation(SDKArticulation, {"initial_joint_positions": {"hip": -.1}})
    with pytest.raises(ValueError, match="actual native DOF"):
        robot.initialize()
    assert "parent_post_reset" not in robot.calls


def test_empty_initializer_preserves_original_robot_class():
    robot = source_initialized_articulation(SDKArticulation, {})
    assert type(robot) is SDKArticulation
