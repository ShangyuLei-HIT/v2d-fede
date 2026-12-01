"""CPU safety regressions for native development programs, not physical evidence."""
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fede.eal.interactive_trial import compile_trial_program


PROGRAM = Path(__file__).resolve().parents[2] / "tools/fede/functional_alignment_programs/tiago_sorting_v6.py"
PROGRAMS = PROGRAM.parent


@pytest.fixture
def namespace():
    policy = compile_trial_program(PROGRAM.read_text(), str(PROGRAM), execution_mode="native_api_program")
    return policy.__globals__


def contact(force=5., rotation_speed=.1):
    return {"contacts_valid": True,
            "hand_link_force_evidence": {"valid": True, "source": "PhysX_contact_force_matrix"},
            "hand_link_force_n": {"gripper_right_left_finger_link": force,
                                   "gripper_right_right_finger_link": force},
            "angular_velocity": [0., 0., rotation_speed]}


def test_guard_rejects_v19_support_crushing_before_feedback(namespace):
    parcel = contact(708.95, 2.17)
    assert namespace["return_contact_guard"](parcel) is not None
    assert namespace["return_contact_guard"](contact()) is None


def test_invalid_force_sensor_and_uncontrolled_rotation_stop(namespace):
    parcel = contact()
    parcel["hand_link_force_evidence"]["valid"] = False
    assert namespace["return_contact_guard"](parcel) is not None
    assert namespace["return_contact_guard"](contact(rotation_speed=.6)) is not None


def test_return_corrects_measured_slip_without_reusing_old_tcp(namespace):
    parcel = {"position": [.1, .2, .7],
              "quaternion_wxyz": [*Rotation.from_euler("x", .7).as_quat()[[3, 0, 1, 2]]]}
    tcp = {"position": [.1, .2, .75], "quaternion_wxyz": [1., 0., 0., 0.]}
    old_relation = np.linalg.inv(namespace["pose_frame"](tcp)) @ namespace["pose_frame"](parcel)
    desired_center = np.array([.1, .2, .6056])
    goal = namespace["object_goal_tcp"](parcel, tcp, desired_center, np.eye(3))
    predicted = goal @ old_relation
    np.testing.assert_allclose(predicted[:3, :3], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(predicted[:3, 3], desired_center, atol=1e-12)
    assert not np.allclose(goal[:3, :3], np.eye(3))


def test_overload_relief_removes_downward_reference_and_never_claims_success(namespace):
    class API:
        def __init__(self):
            self.commands = []

        def get_robot_state(self):
            return {"timestamp_s": 95.242, "arms": {"right": {"joint_positions": [1.]*7}}}

        def get_task_context(self):
            return {"target_id": "parcel_target"}

        def knowledge(self, key):
            return {"joint_groups": {"right_gripper": ["f1", "f2"]},
                    "joints": {name: {"control_limits": [0., .045]} for name in ["f1", "f2"]}}

        def command(self, command):
            self.commands.append(command)

    api = API()
    memory = {}
    parcel = {**contact(900.), "support_contacts": ["feed_trough"]}
    observation = {"world_fact": {"physics": {"objects": {"parcel_target": parcel}}}}
    with pytest.raises(ValueError, match="measured return stopped"):
        namespace["stop_return"](api, memory, observation, "force")
    assert len(api.commands) == 1
    assert api.commands[0]["arm_targets"]["right"] == [1.]*7
    assert api.commands[0]["hand_targets"]["right"] == [.045, .045]
    assert memory["return_abort"]["no_further_descent"] is True
    assert "stable_place_observed" not in memory


@pytest.mark.parametrize("name", ["tiago_sorting_v6.py", "g1_sorting_v1.py", "tote_v7.py", "tote_v8.py"])
def test_program_uses_published_restricted_native_api(name):
    path = PROGRAMS / name
    assert callable(compile_trial_program(path.read_text(), str(path), execution_mode="native_api_program"))


def test_g1_rigid_return_preserves_both_grips_and_detects_one_hand_slip():
    source = PROGRAMS / "g1_sorting_v1.py"
    ns = compile_trial_program(source.read_text(), str(source), execution_mode="native_api_program").__globals__
    object_pose = {"position": [1., 0., .7], "quaternion_wxyz": [1., 0., 0., 0.]}
    left = np.eye(4)
    left[1, 3] = .1
    right = np.eye(4)
    right[1, 3] = -.1
    frozen = {"left": left, "right": right}
    rotation = Rotation.from_euler("x", .2)
    quaternion = rotation.as_quat()[[3, 0, 1, 2]]
    object_pose["quaternion_wxyz"] = quaternion
    world_object = ns["pose_frame"](object_pose)
    tcp_poses = {}
    for arm, relative in frozen.items():
        world_tcp = world_object @ relative
        tcp_poses[arm] = {"position": world_tcp[:3, 3], "quaternion_wxyz": quaternion}
    errors = ns["relative_grip_errors"](object_pose, tcp_poses, frozen)
    assert all(row["translation_m"] < 1e-12 and row["rotation_rad"] < 1e-7 for row in errors.values())
    tcp_poses["right"]["position"] = tcp_poses["right"]["position"] + [0., .05, 0.]
    errors = ns["relative_grip_errors"](object_pose, tcp_poses, frozen)
    assert ns["return_guard"](contact(), errors) == "measured object-to-hand relation changed beyond carry guard"


def test_g1_static_place_never_treats_normal_belt_motion_as_static():
    source = PROGRAMS / "g1_sorting_v1.py"
    ns = compile_trial_program(source.read_text(), str(source), execution_mode="native_api_program").__globals__
    resting = {"position": [0., 0., .6], "quaternion_wxyz": [1., 0., 0., 0.],
               "support_contacts": ["feed_trough"], "hand_contacts": [],
               "linear_velocity": [0., 0., 0.], "angular_velocity": [0., 0., 0.]}
    assert ns["check_stable_placement"](resting, resting, resting) is True
    on_belt = {**resting, "support_contacts": ["belt_platform"], "linear_velocity": [0., .18, 0.]}
    assert ns["check_stable_placement"](on_belt, on_belt, resting) is False


@pytest.mark.parametrize("angular_speed", [.01, .3])
def test_tote_native_completion_is_separate_from_combination_and_uses_measured_stability(angular_speed):
    import copy
    source = PROGRAMS / "tote_v7.py"
    ns = compile_trial_program(source.read_text(), str(source), execution_mode="native_api_program").__globals__
    initial = {"position": [0., 0., .6], "quaternion_xyzw": [0., 0., 0., 1.],
               "held_by": [], "support_id": "shelf", "linear_velocity": [0., 0., 0.],
               "angular_velocity": [0., 0., angular_speed]}
    lifted = {**initial, "position": [0., 0., .7], "held_by": ["left", "right"], "support_id": None}
    placed = {**initial, "position": [1., 0., .6], "support_id": "destination"}
    def observation(tote):
        return {"world_fact": {"tote_exchange": {"bins": {"old": tote}, "products": {}}}}

    class API:
        def __init__(self):
            self.states = iter([initial, lifted, lifted, placed, placed, placed])

        def observe(self):
            return copy.deepcopy(observation(next(self.states)))

        def knowledge(self, key):
            return {"bound": True}

        def get_robot_state(self):
            return {"timestamp_s": 0., "arms": {arm: {"end_effector_pose": {"position": [0., 0., 1.]}}
                                                 for arm in ["left", "right"]}}

        def close_gripper(self, **kwargs):
            return {"ok": True}

        def plan_synchronized_motion(self, goals, **kwargs):
            return {"ok": True, "collision_aware": True, "trajectory": {"planning_context": {"scene_hash": "fixture",
                    "attachments": [{"object_id": "old", "carrier": "left", "arms": ["left", "right"], "spheres": [1]}]}}}

        def execute_trajectory(self, trajectory):
            return {"ok": True}

        def command(self, command):
            pass

        def controller_step(self, *args):
            return {"hold_ticks": 6}

        def controller_status(self):
            return {"phase": "carry"}

        def mark(self, marker):
            pass

    memory = {}
    public = {"goal": {"old_bin_id": "old", "destination_id": "destination"}}
    if angular_speed > .1:
        with pytest.raises(ValueError, match="stable placement combination incomplete"):
            ns["native_tote_combination"](API(), memory, public)
        assert memory["combination_stable_placement"] is False
    else:
        ns["native_tote_combination"](API(), memory, public)
        assert memory["combination_stable_placement"] is True
    assert memory["combination_task_success_claimed"] is False


def test_tote_geometry_requires_all_native_expected_goods_and_a_two_hand_tote():
    path = PROGRAMS / "tote_v8.py"
    ns = compile_trial_program(path.read_text(), str(path), execution_mode="native_api_program").__globals__
    summary = {"attachments": [
        {"object_id": "old", "arms": ["left", "right"], "sphere_count": 6},
        {"object_id": "a", "arms": ["left", "right"], "contained_by": "old", "sphere_count": 2}]}
    evidence = ns["carried_geometry_evidence"](summary, "old", ["a", "b"])
    assert evidence["complete"] is False and evidence["missing_geometry_ids"] == ["b"]
    summary["attachments"].append({"object_id": "b", "contained_by": "old", "sphere_count": 3})
    assert ns["carried_geometry_evidence"](summary, "old", ["a", "b"])["complete"] is True
    summary["attachments"][0]["arms"] = ["left"]
    assert ns["carried_geometry_evidence"](summary, "old", ["a", "b"])["complete"] is False


def test_tote_measured_grip_relation_detects_slip():
    path = PROGRAMS / "tote_v8.py"
    ns = compile_trial_program(path.read_text(), str(path), execution_mode="native_api_program").__globals__
    original = {"left": np.eye(4).tolist(), "right": np.eye(4).tolist()}
    after = {"left": np.eye(4).tolist(), "right": np.eye(4).tolist()}
    after["right"][0][3] = .025
    errors = ns["grip_relation_errors"](original, after)
    assert errors["right"]["translation_m"] == pytest.approx(.025)


def test_g1_return_calls_the_supported_source_ik_contract():
    """Exercise the actual API dispatch, which rejects TIAGO-only reserve on G1."""
    from types import SimpleNamespace
    import copy
    from fede.eal.offline_cap import SortingDataEngineAPI

    path = PROGRAMS / "g1_sorting_v1.py"
    ns = compile_trial_program(path.read_text(), str(path), execution_mode="native_api_program").__globals__
    parcel = {**contact(), "position": [0., 0., .7], "quaternion_wxyz": [1., 0., 0., 0.],
              "hand_contacts": ["left", "right"], "support_contacts": [], "hand_force_n": {"left": 5., "right": 5.}}
    state = {"timestamp_s": 0., "joint_positions": {f"{arm}_{i}": 0. for arm in ["left", "right"] for i in range(7)},
             "arms": {arm: {"joint_names": [f"{arm}_{i}" for i in range(7)], "joint_positions": [0.]*7,
                             "end_effector_pose": {"position": [0., -.1 if arm == "right" else .1, .7],
                                                   "quaternion_wxyz": [1., 0., 0., 0.]}}
                      for arm in ["left", "right"]}}
    profile = {"id": "g1_dex3", "joints": {name: {"limits": [-3., 3.]} for name in state["joint_positions"]}}

    class ReachedSupportedIK(Exception):
        pass

    class API:
        def get_task_context(self):
            return {"target_id": "target"}

        def get_robot_state(self):
            return copy.deepcopy(state)

        def observe(self):
            return {"world_fact": {"physics": {"objects": {"target": copy.deepcopy(parcel)}},
                                   "controller": {"arm_target": [0.]*14}}}

        def knowledge(self, key):
            return profile

        def solve_ik(self, *args, **kwargs):
            class SourceModel:
                def solve(self, *args, **kwargs):
                    raise ReachedSupportedIK
            native = SimpleNamespace(
                articulation=SimpleNamespace(dof_names=list(state["joint_positions"]),
                    get_joint_positions=lambda: np.zeros(14)),
                pelvis=SimpleNamespace(get_world_pose=lambda: (np.zeros(3), np.array([1., 0., 0., 0.]))))
            skills = SimpleNamespace(_model=lambda: SourceModel(),
                _names=lambda arm: state["arms"][arm]["joint_names"],
                _validate_joints=lambda arm, values: np.asarray(values))
            owner = SimpleNamespace(_knowledge={"robot_profile": profile}, _skills=skills,
                _backend=SimpleNamespace(native=native), _record=lambda *args, **kwargs: None)
            # TIAGO-only kwargs fail before SourceModel.solve is reached.
            return SortingDataEngineAPI.solve_ik(owner, *args, **kwargs)

    initial = {**parcel, "position": [0., 0., .6]}
    with pytest.raises(ReachedSupportedIK):
        ns["measured_bimanual_return"](API(), {}, initial)
