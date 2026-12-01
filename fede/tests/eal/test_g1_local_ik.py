import numpy as np
import pytest

from fede.eal.g1_kinematics import G1Kinematics
from fede.eal.scenes.embodiments import native_profile


def test_local_planning_box_cannot_switch_to_a_distant_arm_branch():
    model = G1Kinematics()
    joints = native_profile("g1_dex3")["native_robot_manifest"]["initial_joint_positions"]
    base = np.eye(4)
    base[2, 3] = .82
    start = model.frames(joints, base)["left_palm"]
    target = {"left": {"position": start[:3, 3] + [.18, .05, .10]}}
    solution, quality = model.solve(target, joints, base=base,
        joint_trust_radius=.05, max_nfev=80)
    assert max(abs(value - joints[name]) for name, value in solution.items()) <= .05000001
    assert not quality["converged"]
    assert quality["position_errors_m"]["left"] > .01


def test_local_planning_preserves_small_reachable_motion_and_source_limits():
    model = G1Kinematics()
    profile = native_profile("g1_dex3")
    joints = dict(profile["native_robot_manifest"]["initial_joint_positions"])
    base = np.eye(4)
    base[2, 3] = .82
    goal = {**joints, "left_elbow_joint": joints["left_elbow_joint"] + .025}
    frame = model.frames(goal, base)["left_palm"]
    solution, quality = model.solve({"left": {"position": frame[:3, 3],
        "rotation": frame[:3, :3]}}, joints, base=base, joint_trust_radius=.08)
    assert quality["converged"]
    assert quality["position_errors_m"]["left"] < .001
    assert quality["rotation_errors_rad"]["left"] < .01
    for name, value in solution.items():
        assert abs(value - joints[name]) <= .08000001
        low, high = profile["joints"][name]["limits"]
        assert low <= value <= high


@pytest.mark.parametrize("value", [0., -1., float("nan"), float("inf"), True])
def test_invalid_planning_box_is_rejected(value):
    model = G1Kinematics()
    joints = native_profile("g1_dex3")["native_robot_manifest"]["initial_joint_positions"]
    frame = model.frames(joints, np.eye(4))["left_palm"]
    with pytest.raises(ValueError, match="planning trust radius"):
        model.solve({"left": {"position": frame[:3, 3]}}, joints,
            base=np.eye(4), joint_trust_radius=value)
