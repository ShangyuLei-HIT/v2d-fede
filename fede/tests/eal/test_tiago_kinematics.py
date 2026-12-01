"""Independent source-model FK and analytic IK derivative checks, on CPU."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fede.eal.tiago_kinematics import TiagoKinematics, rigid_grasp_targets

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml"


def test_rigid_grasp_motion_keeps_measured_width_and_relative_orientation():
    frames = {}
    correction = Rotation.from_euler("xyz", [0.2, -0.1, 0.4]).as_matrix()
    targets = {}
    for side, sign in (("left", -1), ("right", 1)):
        frame = np.eye(4)
        frame[:3, 3] = [sign * 0.325, 0.7, 1.3 + sign * 0.003]
        frame[:3, :3] = Rotation.from_euler("xyz", [sign * 0.04, 0.1, sign * 0.6]).as_matrix()
        frames[side + "_grasp"] = frame
        targets[side] = {
            "position": [sign * 0.30815 + 0.2, 0.9, 1.435],
            "rotation": correction @ frame[:3, :3],
        }
    adjusted, motion = rigid_grasp_targets(targets, frames)
    before = np.linalg.inv(frames["left_grasp"]) @ frames["right_grasp"]
    for fraction in (0.0, 0.25, 0.5, 1.0):
        rotation = Rotation.from_rotvec(fraction * motion["rotation_vector"]).as_matrix()
        mean = motion["start_mean"] + fraction * (motion["goal_mean"] - motion["start_mean"])
        new_frames = {}
        for side in targets:
            start = frames[side + "_grasp"]
            frame = np.eye(4)
            frame[:3, 3] = mean + rotation @ (start[:3, 3] - motion["start_mean"])
            frame[:3, :3] = rotation @ start[:3, :3]
            new_frames[side] = frame
            if fraction == 1:
                np.testing.assert_allclose(frame[:3, 3], adjusted[side]["position"], atol=1e-12)
        after = np.linalg.inv(new_frames["left"]) @ new_frames["right"]
        np.testing.assert_allclose(after, before, atol=1e-12)
    np.testing.assert_allclose(motion["goal_mean"], [0.2, 0.9, 1.435], atol=1e-12)


def test_ik_local_trust_region_bounds_joint_branch_changes(model):
    seed = joints_for(model, 0.45)
    goal = model.frames(joints_for(model, 0.68))
    targets = {
        side: {"position": goal[side + "_grasp"][:3, 3], "rotation": goal[side + "_grasp"][:3, :3]}
        for side in ("left", "right")
    }
    answer, _ = model.solve(
        targets, seed, torso=seed["torso_lift_joint"], joint_trust_region_rad=0.02
    )
    for name, value in answer.items():
        if name.startswith("arm_"):
            assert abs(value - seed[name]) <= 0.020000001
    with pytest.raises(ValueError, match="trust region"):
        model.solve(targets, seed, joint_trust_region_rad=0.0)


def test_ik_soft_joint_reserve_tightens_planning_without_changing_source_model(model):
    import copy

    original = copy.deepcopy(model.profile)
    seed = joints_for(model)
    name = "arm_left_2_joint"
    lower, upper = model.profile["joints"][name]["control_limits"]
    seed[name] = lower + .03
    frames = model.frames(seed)
    target = {"left": {"position": frames["left_grasp"][:3, 3],
        "rotation": frames["left_grasp"][:3, :3]}}
    answer, _ = model.solve(target, seed, torso=seed["torso_lift_joint"],
        joint_limit_reserve={name: [.15, 0.]})
    assert lower + .15 <= answer[name] <= upper
    assert model.profile == original
    np.testing.assert_array_equal(model.frames(seed)["left_grasp"], frames["left_grasp"])
    for bad in ([-.01, 0.], [.21, 0.], [.1], [float("nan"), 0.]):
        with pytest.raises(ValueError, match="reserve"):
            model.solve(target, seed, joint_limit_reserve={name: bad})
    with pytest.raises(ValueError, match="inactive"):
        model.solve(target, seed, joint_limit_reserve={"arm_right_2_joint": [.1, 0.]})


@pytest.fixture
def model():
    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    return TiagoKinematics(SOURCE, profile)


def joints_for(model, fraction=0.45):
    return {
        name: low + fraction * (high - low)
        for name, joint in model.profile["joints"].items()
        for low, high in [joint["control_limits"]]
    }


def test_fixed_measured_torso_is_a_readback_not_an_out_of_bounds_command(model):
    seed = joints_for(model)
    seed["torso_lift_joint"] = model.profile["joints"]["torso_lift_joint"]["control_limits"][0] - .001
    original = dict(seed)
    frame = model.frames(seed)["left_grasp"]
    targets = {"left": {"position": frame[:3, 3], "rotation": frame[:3, :3]}}
    with pytest.raises(ValueError, match="control limits"):
        model.solve(targets, seed, torso=seed["torso_lift_joint"])
    answer, quality = model.solve(targets, seed, torso=seed["torso_lift_joint"], torso_fixed_from_measurement=True)
    assert quality["converged"] and "torso_lift_joint" not in answer
    assert seed == original
    with pytest.raises(ValueError, match="actual input readback"):
        model.solve(targets, seed, torso=.1, torso_fixed_from_measurement=True)


def test_fk_agrees_with_independent_mujoco_source_at_rotated_base_and_joint_configurations(model):
    mujoco = pytest.importorskip("mujoco")
    native = mujoco.MjModel.from_xml_path(str(SOURCE))
    data = mujoco.MjData(native)
    base = np.eye(4)
    base[:3, :3] = Rotation.from_euler("xyz", [0.04, -0.03, 0.73]).as_matrix()
    base[:3, 3] = [1.2, -0.6, 0.01]
    for fraction in (0.23, 0.51, 0.77):
        joints = joints_for(model, fraction)
        data.qpos[:3] = base[:3, 3]
        xyzw = Rotation.from_matrix(base[:3, :3]).as_quat()
        data.qpos[3:7] = [xyzw[3], *xyzw[:3]]
        for name, value in joints.items():
            joint = mujoco.mj_name2id(native, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qpos[native.jnt_qposadr[joint]] = value
        mujoco.mj_forward(native, data)
        frames = model.frames(joints, base)
        for side in ("left", "right"):
            link = f"arm_{side}_7_link"
            body = mujoco.mj_name2id(native, mujoco.mjtObj.mjOBJ_BODY, link)
            np.testing.assert_allclose(frames[link][:3, 3], data.xpos[body], atol=1e-10)
            np.testing.assert_allclose(
                frames[link][:3, :3], data.xmat[body].reshape(3, 3), atol=1e-10
            )
            expected = (
                data.xpos[body]
                + data.xmat[body].reshape(3, 3)
                @ model.profile["end_effectors"][side]["grasp_offset_m"]
            )
            np.testing.assert_allclose(frames[side + "_grasp"][:3, 3], expected, atol=1e-10)


@pytest.mark.parametrize("side", ["left", "right"])
def test_geometric_jacobian_matches_position_and_world_angular_finite_differences(model, side):
    joints = joints_for(model)
    names = [
        "torso_lift_joint",
        *model.profile["joint_groups"][side + "_arm"],
        *model.profile["joint_groups"]["right_arm" if side == "left" else "left_arm"],
    ]
    base = np.eye(4)
    base[:3, :3] = Rotation.from_euler("z", 0.63).as_matrix()
    actual = model.jacobian(side, joints, names, base=base)
    expected = np.zeros_like(actual)
    epsilon = 1e-6
    for index, name in enumerate(names):
        plus = model.frames({**joints, name: joints[name] + epsilon}, base)[side + "_grasp"]
        minus = model.frames({**joints, name: joints[name] - epsilon}, base)[side + "_grasp"]
        expected[:3, index] = (plus[:3, 3] - minus[:3, 3]) / (2 * epsilon)
        expected[3:, index] = Rotation.from_matrix(plus[:3, :3] @ minus[:3, :3].T).as_rotvec() / (
            2 * epsilon
        )
    np.testing.assert_allclose(actual, expected, atol=4e-9)
    np.testing.assert_allclose(actual[:, -7:], 0.0, atol=0.0)


def test_full_ik_residual_jacobian_matches_numerical_derivative_away_from_zero_rotation(
    model, monkeypatch
):
    joints = joints_for(model)
    frames = model.frames(joints)
    targets = {
        side: {
            "position": frames[side + "_grasp"][:3, 3] + [0.01, -0.02, 0.03],
            "rotation": Rotation.from_rotvec([0.6, -0.4, 0.3]).as_matrix()
            @ frames[side + "_grasp"][:3, :3],
        }
        for side in ("left", "right")
    }

    def check(fun, initial, *, jac, **kwargs):
        epsilon = 1e-6
        numerical = np.column_stack(
            [
                (
                    np.asarray(fun(initial + np.eye(len(initial))[i] * epsilon))
                    - np.asarray(fun(initial - np.eye(len(initial))[i] * epsilon))
                )
                / (2 * epsilon)
                for i in range(len(initial))
            ]
        )
        np.testing.assert_allclose(jac(initial), numerical, atol=4e-9)
        return SimpleNamespace(x=initial, cost=0.0, success=True, nfev=1, njev=1)

    monkeypatch.setattr("fede.eal.tiago_kinematics.least_squares", check)
    model.solve(targets, joints)


def test_source_grasp_offsets_and_finger_axes_support_vertical_handle_closure(model):
    joints = joints_for(model)
    frames = model.frames(joints)
    desired = {
        "left": np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "right": np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
    }
    for side in ("left", "right"):
        wrist = frames[f"arm_{side}_7_link"]
        offset = model.profile["end_effectors"][side]["grasp_offset_m"]
        np.testing.assert_allclose(
            frames[side + "_grasp"][:3, 3] - wrist[:3, 3], wrist[:3, :3] @ offset
        )
        for finger in ("left", "right"):
            node = model.nodes[f"gripper_{side}_{finger}_finger_link"]
            _, fixed, dofs = node
            _, kind, axis, _ = dofs[0]
            assert kind == "slide"
            world_axis = desired[side] @ fixed[:3, :3] @ axis
            np.testing.assert_allclose(np.abs(world_axis), [0.0, 0.0, 1.0], atol=1e-12)


def test_dual_arm_solver_reaches_source_generated_target_with_source_limits(model):
    goal_joints = joints_for(model, 0.47)
    frames = model.frames(goal_joints)
    targets = {
        side: {
            "position": frames[side + "_grasp"][:3, 3],
            "rotation": frames[side + "_grasp"][:3, :3],
        }
        for side in ("left", "right")
    }
    initial = {
        name: value + (0.03 if name.startswith("arm_") else 0.0)
        for name, value in goal_joints.items()
    }
    answer, quality = model.solve(targets, initial)
    assert max(quality["position_errors_m"].values()) < 1e-4
    assert max(quality["rotation_errors_rad"].values()) < 1e-3
    for name, value in answer.items():
        low, high = model.profile["joints"][name]["control_limits"]
        assert low <= value <= high
    with pytest.raises(ValueError, match="torso"):
        model.solve(targets, initial, torso=5.0)
