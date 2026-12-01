"""Differential-wheel plant checks for the engineering ingress controller."""
import math
import numpy as np

from fede.eal.tiago_narrow_sorting_probe import TiagoNarrowSortingGraspProbe


def test_narrow_ingress_converges_from_original_side_without_state_actions():
    probe = TiagoNarrowSortingGraspProbe(control_hz=60)
    names = list(probe.profile["joints"])
    measured = dict.fromkeys(names, 0.)
    xy, yaw = np.array([.33, -1.65]), math.pi
    parcel = {"position": [-.483, -1.586, 1.08], "quaternion_wxyz": [1., 0., 0., 0.]}
    transitions = set()
    for index in range(1400):
        transitions.add(probe.phase)
        qpos = [*xy, 0., math.cos(yaw / 2), 0., 0., math.sin(yaw / 2), *[measured[n] for n in names]]
        delivered = {"world_fact": {"physics": {"time": index * .1, "qpos": qpos,
            "physics_valid": True, "robot_upright": True, "objects": {"parcel_target": parcel}}},
            "robot_observable": {"joint_names": names, "joint_positions": [measured[n] for n in names]}}
        if probe.phase == "raise_torso":
            break
        action = probe(delivered)
        assert action is not None
        assert set(action) <= {"seconds", "base_velocity", "joint_positions", "hand_targets"}
        forward, lateral, turn = action["base_velocity"]
        assert lateral == 0.
        assert abs(forward) <= .10000001 and abs(turn) <= .25000001
        for side, values in action["hand_targets"].items():
            for name, value in zip(probe.profile["joint_groups"][side + "_gripper"], values):
                low, high = probe.profile["joints"][name]["control_limits"]
                assert low <= value <= high
        # Independent unicycle integration; the policy only receives the next
        # measured pose and cannot assign or correct this plant's state.
        half_yaw = yaw + turn * action["seconds"] / 2
        xy += forward * action["seconds"] * np.array([math.cos(half_yaw), math.sin(half_yaw)])
        yaw += turn * action["seconds"]
        for name, target in action["joint_positions"].items():
            low, high = probe.profile["joints"][name]["control_limits"]
            assert low <= target <= high
            measured[name] = target
    else:
        raise AssertionError("Native-command ingress failed to reach its measured dock")
    assert {"compact", "navigate", "align_dock"} <= transitions
    assert np.linalg.norm(xy - probe.navigation_dock[:2, 3]) < .015
    target_yaw = math.atan2(probe.navigation_dock[1, 0], probe.navigation_dock[0, 0])
    assert abs(math.atan2(math.sin(yaw - target_yaw), math.cos(yaw - target_yaw))) < .015
    assert not probe.report["native_grasp_verified"]
    assert probe.closing_axis_index == 0


def test_native_physics_failure_stops_ingress_without_declaring_a_grasp():
    probe = TiagoNarrowSortingGraspProbe(control_hz=60)
    result = probe({"world_fact": {"physics": {"time": 0., "physics_valid": False,
        "robot_upright": False}}, "robot_observable": {}})
    assert result is None
    assert probe.report["reason"] == "native_robot_physics_invalid"
    assert not probe.report["native_grasp_verified"]
