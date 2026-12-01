"""CPU API/control contracts only. These fixtures are not native physics evidence."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fede.eal.interactive_trial import compile_trial_program


PROGRAMS = Path(__file__).resolve().parents[2] / "tools/fede/functional_alignment_programs"


def program(version):
    path = PROGRAMS / f"tiago_sorting_v{version}.py"
    return compile_trial_program(path.read_text(), str(path), execution_mode="native_api_program").__globals__


class EncoderFeedbackFixture:
    """Analytic API fixture with PD lag and a fixed encoder/reference bias.

    It deliberately does not model contact physics or certify a real grasp.
    Its purpose is to expose a moving reference that follows encoder drift.
    """

    def __init__(self, *, bias=.012, stuck=False, fail_force_after=None, lose_custody_after=None):
        self.names = [f"j{i}" for i in range(7)]
        self.q = np.array([.03, 0., .75, .7, 0., 0., 0.])
        self.reference = self.q.copy()
        self.bias = np.array([bias, 0., 0., 0., 0., 0., 0.])
        self.stuck = stuck
        self.fail_force_after = fail_force_after
        self.lose_custody_after = lose_custody_after
        self.commands = []
        self.solves = []
        self.time = 0.
        self.normal_commands = 0
        self.angular_velocity = np.zeros(3)
        self.maximum_seen_x = self.q[0]

    def get_task_context(self):
        return {"target_id": "parcel_target"}

    def knowledge(self, key):
        assert key == "robot_profile"
        return {"joint_groups": {"right_arm": self.names, "right_gripper": ["f1", "f2"]},
                "joints": {name: {"control_limits": [-3., 3.]} for name in self.names + ["f1", "f2"]}}

    def get_robot_state(self):
        quaternion = Rotation.from_rotvec(self.q[3:6]).as_quat()[[3, 0, 1, 2]].tolist()
        return {"timestamp_s": self.time, "joint_positions": dict(zip(self.names, self.q)),
                "arms": {"right": {"joint_names": self.names, "joint_positions": self.q.tolist(),
                                   "end_effector_pose": {"position": self.q[:3].tolist(),
                                                         "quaternion_wxyz": quaternion}}}}

    def parcel(self):
        rotation = Rotation.from_rotvec(self.q[3:6])
        center = self.q[:3] + rotation.apply([0., 0., -.05])
        force = 1620.8 if (self.fail_force_after is not None
                           and self.normal_commands >= self.fail_force_after) else 5.
        held = not (self.lose_custody_after is not None
                    and self.normal_commands >= self.lose_custody_after)
        supported = center[2] <= .582 and rotation.magnitude() <= .04
        return {"position": center.tolist(), "quaternion_wxyz": rotation.as_quat()[[3, 0, 1, 2]].tolist(),
                "linear_velocity": [0., 0., 0.], "angular_velocity": self.angular_velocity.tolist(),
                "contacts_valid": True,
                "hand_link_force_evidence": {"valid": True, "source": "PhysX_contact_force_matrix"},
                "hand_link_force_n": {"gripper_right_left_finger_link": force,
                                      "gripper_right_right_finger_link": force},
                "hand_force_n": {"right": 2*force if held else 0.},
                "hand_contacts": ["right"] if held else [],
                "support_contacts": ["feed_trough"] if supported else []}

    def observe(self):
        return {"world_fact": {"physics": {"objects": {"parcel_target": self.parcel()},
                                           "physics_valid": True, "robot_upright": True},
                               "controller": {"last_submitted_targets": {
                                   "joint_positions": dict(zip(self.names, self.reference))}}}}

    def solve_ik(self, goals, *, seed_joints, max_nfev, joint_limit_reserve):
        assert joint_limit_reserve == {name: [.08, .08] for name in self.names}
        assert max_nfev == 150
        assert set(seed_joints) == set(self.names)
        self.solves.append({"at_command": self.normal_commands, "goals": deepcopy(goals)})
        target = goals["right"]
        desired = np.concatenate([target["position"], Rotation.from_matrix(target["rotation"]).as_rotvec(), [0.]])
        return {"joint_positions": dict(zip(self.names, desired)),
                "quality": {"converged": True, "position_errors_m": {"right": 0.},
                            "rotation_errors_rad": {"right": 0.}}}

    def command(self, command):
        self.commands.append(deepcopy(command))
        self.reference = np.asarray(command["arm_targets"]["right"])
        seconds = command["seconds"]
        if seconds == .04:
            self.normal_commands += 1
        previous = self.q.copy()
        if not self.stuck:
            self.q += (1.-2.**(-seconds/.04))*(self.reference-self.q+self.bias)
        self.angular_velocity = (self.q[3:6]-previous[3:6])/seconds
        self.maximum_seen_x = max(self.maximum_seen_x, self.q[0])
        self.time += seconds


def original_object():
    return {"position": [0., 0., .58], "quaternion_wxyz": [1., 0., 0., 0.],
            "corners": [[-.03, -.04, .5], [.03, .04, .66]]}


def test_fixed_waypoint_holds_through_pd_lag_instead_of_following_measured_drift():
    old_api = EncoderFeedbackFixture()
    old_memory = {}
    program(6)["measured_return_to_support"](old_api, old_memory, original_object(), original_object())
    assert old_api.maximum_seen_x > .08

    api = EncoderFeedbackFixture()
    memory = {}
    program(7)["measured_return_to_support"](api, memory, original_object(), original_object())
    log = memory["measured_return"]
    assert log["phase"] == "support_observed"
    assert abs(api.parcel()["position"][0]) <= .004
    assert api.maximum_seen_x < .05
    assert api.normal_commands < 900
    # A static encoder bias requires repeated commands against one fixed IK
    # endpoint. v6 solved a new moving endpoint every command instead.
    assert log["segments"][0]["commands"] > 5
    assert api.solves[1]["at_command"] > 5
    assert len(api.solves) < api.normal_commands/2
    assert "stable_place_observed" not in memory
    assert api.commands[-1]["seconds"] == .004


def test_reference_offset_is_applied_once_in_the_recorded_failure_coordinates():
    measured = np.array([1.073003888130188, .6019286513328552, 1.334981918334961,
                         1.5476571321487427, -1.6635559797286987, -1.0525966882705688, 1.1270332336425781])
    reference = np.array([1.0731620788574219, .5901036858558655, 1.3230940103530884,
                          1.5528417825698853, -1.6803799867630005, -1.0436553955078125, 1.126855492591858])
    desired = np.array([1.0773892694845955, .6010490477414747, 1.3334160642086976,
                        1.5402871717994016, -1.6642396460866498, -1.0490488301367522, 1.1284740024403896])
    recorded = np.array([1.077652709364335, .5892029717782918, 1.3214905757277948,
                         1.5452949431721599, -1.6810800611135424, -1.0400223887787843, 1.128330839840817])
    motor, _ = program(7)["fixed_target_motor_reference"](desired, measured, reference-measured, reference)
    np.testing.assert_allclose(motor, recorded, atol=1e-14, rtol=0.)


@pytest.mark.parametrize("fault", ["force", "custody"])
def test_each_40ms_boundary_checks_native_safety_before_further_integration(fault):
    api = EncoderFeedbackFixture(**({"fail_force_after": 2} if fault == "force" else {"lose_custody_after": 2}))
    memory = {}
    with pytest.raises(ValueError, match="contact exceeds" if fault == "force" else "custody lost"):
        program(7)["measured_return_to_support"](api, memory, original_object(), original_object())
    assert api.normal_commands == 2
    assert api.commands[-1]["seconds"] == .004
    assert "hand_targets" not in api.commands[-1]  # unsupported cargo is not deliberately released
    assert memory["return_abort"]["no_further_descent"] is True
    assert "stable_place_observed" not in memory


def test_original_angular_guard_and_bounded_nonconvergence_remain_failures():
    api = EncoderFeedbackFixture(stuck=True)
    api.angular_velocity = np.array([.50001, 0., 0.])
    with pytest.raises(ValueError, match="rotation exceeds"):
        program(7)["measured_return_to_support"](api, {}, original_object(), original_object())
    assert api.normal_commands == 0
    api = EncoderFeedbackFixture(stuck=True)
    memory = {}
    with pytest.raises(ValueError, match="bounded"):
        program(7)["measured_return_to_support"](api, memory, original_object(), original_object())
    assert api.normal_commands <= 80
    assert memory["measured_return"]["max_commands"] == 900


def test_object_reference_steps_and_phase_orientation_do_not_follow_readback():
    api = EncoderFeedbackFixture()
    memory = {}
    program(7)["measured_return_to_support"](api, memory, original_object(), original_object())
    segments = memory["measured_return"]["segments"]
    previous = None
    clearance_rotations = []
    for row in segments:
        frame = np.asarray(row["object_reference"])
        if previous is not None:
            assert np.linalg.norm(frame[:3, 3]-previous[:3, 3]) <= .002+1e-12
            assert Rotation.from_matrix(frame[:3, :3] @ previous[:3, :3].T).magnitude() <= .02+1e-12
        previous = frame
        if row["phase"] == "clearance":
            clearance_rotations.append(frame[:3, :3])
    assert len(clearance_rotations) > 2
    for rotation in clearance_rotations[1:]:
        np.testing.assert_allclose(rotation, clearance_rotations[0], atol=1e-12)


def test_original_stable_release_conditions_are_unchanged():
    old = (PROGRAMS / "tiago_sorting_v6.py").read_text()
    new = (PROGRAMS / "tiago_sorting_v7.py").read_text()
    def stable_block(source):
        start = source.index("    memory['contact_release']")
        end = source.index("\ndef policy(", start)
        return source[start:end]
    assert stable_block(new) == stable_block(old)


def test_fixed_segment_uses_real_tiago_ik_dispatch_with_measured_torso_and_reserve():
    from types import SimpleNamespace
    from fede.eal.offline_cap import SortingDataEngineAPI

    api = EncoderFeedbackFixture()

    class ReachedSourceIK(Exception):
        pass

    class SourceModel:
        def solve(self, targets, initial, *, base, max_nfev, **options):
            assert options["torso"] == .33
            assert options["torso_fixed_from_measurement"] is True
            assert options["joint_limit_reserve"] == {name: [.08, .08] for name in api.names}
            np.testing.assert_array_equal(base, np.eye(4))
            assert max_nfev == 150
            assert initial["torso_lift_joint"] == .33
            assert set(targets) == {"right"}
            raise ReachedSourceIK

    native = SimpleNamespace(
        articulation=SimpleNamespace(dof_names=["torso_lift_joint", *api.names],
                                     get_joint_positions=lambda: np.r_[.33, api.q]),
        pelvis=SimpleNamespace(get_world_pose=lambda: (np.zeros(3), np.array([1., 0., 0., 0.]))))
    skills = SimpleNamespace(_model=lambda: SourceModel(), _names=lambda arm: api.names,
                             _validate_joints=lambda arm, values: np.asarray(values))
    owner = SimpleNamespace(_knowledge={"robot_profile": {"id": "pal_tiago_dual"}}, _skills=skills,
                            _backend=SimpleNamespace(native=native), _record=lambda *args, **kwargs: None)
    api.solve_ik = lambda *args, **kwargs: SortingDataEngineAPI.solve_ik(owner, *args, **kwargs)
    with pytest.raises(ReachedSourceIK):
        program(7)["measured_return_to_support"](api, {}, original_object(), original_object())
    assert api.normal_commands == 0
