"""Industrial deployment identity and native motor invariants."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from fede.eal.scenes.contracts import validate_scene_spec
from fede.eal.scenes.embodiments import deploy_scene_spec, native_profile
from fede.eal.scenes.generator import sample_scene


@pytest.mark.parametrize("task,robot", [("logistics_sorting", "pal_tiago_dual"), ("tote_exchange", "g1_dex3")])
def test_deployment_preserves_paired_physical_world_and_inventory(task, robot):
    original = sample_scene(task=task, seed=20261025, profile="randomized", split="test")
    deployed = deploy_scene_spec(original, robot)
    validate_scene_spec(deployed)
    assert deployed["entities"] == original["entities"]
    assert deployed["inventory"] == original["inventory"]
    assert deployed["task_binding"]["station_transforms"] == original["task_binding"]["station_transforms"]
    assert deployed["embodiment"]["id"] == robot
    assert original["embodiment"]["id"] != robot
    assert deployed["task_binding"]["robot_assembly"]["qualification_status"] == "native_witness_required"
    if robot == "g1_dex3":
        assert deployed["initialization"]["physics_hz"] == 1000
        assert deployed["initialization"]["settle_ticks"] == 10000
        assert deployed["initialization"]["settle_ticks"] == deployed["initialization"]["settle_seconds"] * 1000
    else:
        native = deployed["task_binding"]["native_manifest"]["robot"]
        assert native["actuated_joint_count"] == 25
        assert native["articulation_root_prim"].endswith("/Geometry/base_link")
        assert "source_urdf_sha256" not in native
        assert "mass_properties" not in native  # measured from the actual USD during compilation
        assert set(native["joint_limits"]) == set(native_profile(robot)["joints"])


def test_g1_contact_mapping_includes_native_dex3_colliders():
    from fede.eal.backends.isaac_tote import gripper_contacts, validate_command
    profile = native_profile("g1_dex3")
    contact = profile["end_effectors"]["left"]["contact_paths"][0]
    assert gripper_contacts([contact], profile) == ["left_gripper"]
    assert validate_command({"base_velocity": [10., 10., 10.], "hold_ticks": 1}, profile)["base_velocity"] == profile["base"]["velocity_limits"]
    with pytest.raises(ValueError, match="Unsupported position actuator"):
        validate_command({"joint_positions": {"left_knee_joint": 0.}}, profile)
    from fede.eal.scenes.contracts import file_sha256
    root = Path(__file__).resolve().parents[2]
    assert file_sha256(root / profile["kinematics"]["physical_source"]) == profile["kinematics"]["physical_source_sha256"]


@pytest.mark.parametrize("full_shelf", [False, True])
def test_g1_grasp_shelf_role_comes_from_job_when_public_tote_metadata_is_projected(full_shelf):
    from copy import deepcopy
    from fede.eal.g1_tote_grasp_probe import G1ToteGraspProbe
    # This is the actual public shape: loaded/shelf_slot_id are absent.
    totes = [{"id": identity, "position_xyz": [0., 1., 1.],
              "rotation_xyzw": [0., 0., 0., 1.], "half_extents_xyz": [.3, .2, .21]}
             for identity in ("shelf_original", "reserve_spare")]
    goal = {"old_bin_id": "shelf_original", "spare_bin_ids": ["reserve_spare"]}
    if full_shelf:
        goal["targets"] = [deepcopy(goal)]
    public = {"goal": goal, "workcell": {"nominal_totes": totes}}
    shelf = G1ToteGraspProbe(public)
    assert shelf.at_shelf and shelf.dock_standoff == .52
    assert shelf.floor_only and shelf.elevation is None
    assert shelf.balance_retreat_reserve_m == 0.
    assert shelf.report["floor_planning_recipe"]["platform_required"] is False
    picking_spare = deepcopy(public)
    picking_spare["goal"]["old_bin_id"] = "reserve_spare"
    spare = G1ToteGraspProbe(picking_spare)
    assert not spare.at_shelf and spare.dock_standoff == .45


def test_g1_contact_clearance_requires_actual_contact_channel_and_clear_hands():
    from fede.eal.g1_tote_grasp_probe import G1ToteGraspProbe
    clear = G1ToteGraspProbe.free_of_nonfoot_external_contacts
    assert not clear({})
    assert clear({"contact_pairs": [["/World/Robot/left_ankle_roll_link/Geom", "/World/Ground/Collider"]]})
    assert not clear({"contact_pairs": [["/World/Robot/left_hand_palm_link/palm_col", "/World/Task/Shelf/Shape"]]})
    assert not clear({"contact_pairs": [["/World/Robot/right_hand_index_1_link/index_col", "/World/Task/Totes/loaded_tote/Wall"]]})


def test_g1_docked_position_still_rotates_to_the_measured_heading_before_settling():
    import math
    from scipy.spatial.transform import Rotation
    from fede.eal.g1_tote_grasp_probe import G1ToteGraspProbe
    public = {"goal": {"old_bin_id": "old", "spare_bin_ids": []},
              "workcell": {"nominal_totes": [{"id": "old", "position_xyz": [0., 1., 1.],
                  "rotation_xyzw": [0., 0., 0., 1.], "half_extents_xyz": [.3, .2, .21]}]}}
    probe = G1ToteGraspProbe(public)
    probe.phase, probe.phase_time, probe.nav_settle_since = "navigate", 0., 1.
    actor = {"sim_time": 5., "joint_names": [], "joint_positions": [],
             "odometry": {"position_xyz": [0., .48, .74],
                          "quaternion_xyzw": Rotation.from_euler("z", math.pi / 2 + .153).as_quat(),
                          "linear_velocity": [0., 0., 0.]}}
    command = probe(actor, public)
    assert command["base_velocity"][:2] == [0., 0.]
    assert -probe.motion.turn_speed <= command["base_velocity"][2] <= -probe.motion.min_turn_speed
    assert probe.phase == "navigate" and probe.nav_settle_since is None


def test_tiago_manipulation_dock_hold_uses_bounded_real_wheel_velocity_for_base_drift():
    from copy import deepcopy
    from fede.eal.tiago_sorting_grasp_probe import TiagoSortingGraspProbe
    probe = TiagoSortingGraspProbe()
    names = list(probe.profile["joints"])
    delivered = {"robot_observable": {"joint_names": names, "joint_positions": [0.] * len(names)},
        "world_fact": {"physics": {"time": 0., "physics_valid": True, "robot_upright": True,
            "qpos": [0., 0., 0., 0., 0., 0., 1.],
            "objects": {"parcel_target": {"position": [0., 0., 1.]}}}}}
    probe(delivered)
    drifting = deepcopy(delivered)
    drifting["world_fact"]["physics"].update(time=.1, qpos=[.05, 0., 0., 0., 0., 0., 1.])
    command = probe(drifting)
    # With body yaw pi, positive native forward wheel speed returns world X
    # toward the initial dock. There is no unsupported lateral target.
    assert 0. < command["base_velocity"][0] <= .06
    assert command["base_velocity"][1] == 0.
    assert abs(command["base_velocity"][2]) <= .15


@pytest.mark.parametrize("waist", [(0., 0., 0.), (.2, .16, -.13), (-.3, -.12, .2)])
def test_g1_native_torso_and_palms_match_independent_compiled_physical_mjcf(waist):
    import mujoco
    from scipy.spatial.transform import Rotation
    from fede.eal.g1_kinematics import G1Kinematics
    from fede.eal.scenes.embodiments import BENCHMARK
    model = mujoco.MjModel.from_xml_path(str(BENCHMARK / "assets/robot/g1_grasp/g1_closd_grasp_deploy.xml"))
    data = mujoco.MjData(model)
    joints = dict(native_profile("g1_dex3")["native_robot_manifest"]["initial_joint_positions"])
    joints.update(zip(("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"), waist))
    base = np.eye(4)
    base[:3, :3] = Rotation.from_euler("xyz", [.03, -.04, 1.2]).as_matrix()
    base[:3, 3] = [1., -2., .8]
    quaternion = Rotation.from_matrix(base[:3, :3]).as_quat()
    data.qpos[:7] = [*base[:3, 3], quaternion[3], *quaternion[:3]]
    for name, value in joints.items():
        data.qpos[model.jnt_qposadr[model.joint(name).id]] = value
    # This independent model oracle evaluates kinematics; it never advances
    # simulation or writes any executing Isaac scene's robot state.
    mujoco.mj_forward(model, data)
    predicted = G1Kinematics().frames(joints, base)
    for frame_name, body_name in (("torso", "torso_link"),
                                  ("left_palm", "left_hand_palm_link"),
                                  ("right_palm", "right_hand_palm_link")):
        actual = data.body(body_name)
        assert np.linalg.norm(predicted[frame_name][:3, 3] - actual.xpos) < 5e-6
        assert Rotation.from_matrix(predicted[frame_name][:3, :3] @ actual.xmat.reshape(3, 3).T).magnitude() < 5e-6


def test_tiago_wheel_ground_support_preserves_raw_body_and_raised_contact_rules():
    root = Path(__file__).resolve().parents[2] / "assets/real2sim/logistics_sorting_benchmark"
    sys.path.insert(0, str(root / "src"))
    from logistics_benchmark.runtime.backends.isaac import is_allowed_foot_support
    floor = {"entity": "floor"}
    raised = {"entity": "feed_trough", "walkable_ground": False}
    coplanar = {"entity": "conveyor", "walkable_ground": True}
    for joint in native_profile("pal_tiago_dual")["joint_groups"]["wheels"]:
        link = joint.removesuffix("_joint") + "_link"
        assert is_allowed_foot_support(link, floor, embodiment="pal_tiago_dual")
        assert is_allowed_foot_support(link, coplanar, embodiment="pal_tiago_dual")
        assert not is_allowed_foot_support(link, raised, embodiment="pal_tiago_dual")
        assert not is_allowed_foot_support(link, floor)
    assert not is_allowed_foot_support("arm_left_4_link", floor, embodiment="pal_tiago_dual")
    assert is_allowed_foot_support("left_ankle_roll_link", floor)
    assert not is_allowed_foot_support("left_ankle_roll_link", raised)


def test_tiago_actual_finger_and_palm_contact_roles_preserve_link_names():
    from logistics_benchmark.runtime.backends.isaac import contact_hand_side, contact_link_group
    for side in ("left", "right"):
        for finger in ("left", "right"):
            name = f"gripper_{side}_{finger}_finger_link"
            assert contact_hand_side(name, "pal_tiago_dual") == side
            assert contact_link_group(name, "pal_tiago_dual") == "finger"
            assert contact_hand_side(f"{side}_hand_{name}", "pal_tiago_dual") == side
            assert contact_link_group(f"{side}_hand_{name}", "pal_tiago_dual") == "finger"
            other = "right" if side == "left" else "left"
            assert contact_hand_side(f"{other}_hand_{name}", "pal_tiago_dual") is None
        assert contact_hand_side(f"arm_{side}_7_link", "pal_tiago_dual") == side
        assert contact_hand_side(f"arm_{side}_4_link", "pal_tiago_dual") is None
        assert contact_link_group(f"arm_{side}_4_link", "pal_tiago_dual") == "arm"
        assert contact_link_group(f"arm_{side}_6_link", "pal_tiago_dual") == "palm_wrist"
    assert contact_hand_side("left_hand_index_1_link") == "left"
    assert contact_link_group("left_hand_index_1_link") == "finger"
    assert contact_link_group("wheel_front_left_link", "pal_tiago_dual") == "torso"


def test_tiago_native_drives_cover_source_actuators_and_keep_source_gains():
    root = Path(__file__).resolve().parents[2] / "assets/real2sim/logistics_sorting_benchmark"
    sys.path.insert(0, str(root / "src"))
    from logistics_benchmark.runtime.backends.isaac_tiago_controller import IsaacTiagoController
    profile = native_profile("pal_tiago_dual")

    class Articulation:
        dof_names = list(profile["joints"])
        num_dof = len(dof_names)

        def get_joint_positions(self, indices=None):
            values = np.zeros(self.num_dof)
            return values if indices is None else values[indices]

        def set_gains(self, **kwargs):
            raise AssertionError("The controller must retain the source implicit drive gains")

    controller = IsaacTiagoController(Articulation(), None, root, None, profile=profile)
    with pytest.raises(ValueError, match="zero lateral"):
        controller.velocity(.1, .1, 0.)
    controller.velocity(0., 0., .5)
    targets = controller.compute_targets()
    assert not (set(targets["joint_positions"]) & set(targets["joint_velocities"]))
    assert set(targets["joint_positions"]) | set(targets["joint_velocities"]) == set(Articulation.dof_names)
    for name, value in {**targets["joint_positions"], **targets["joint_velocities"]}.items():
        low, high = profile["joints"][name]["limits" if name in targets["joint_positions"] else "control_limits"]
        assert low <= value <= high
    assert targets["joint_positions"]["torso_lift_joint"] == 0.
    assert targets["joint_velocities"]["wheel_front_left_joint"] < 0 < targets["joint_velocities"]["wheel_front_right_joint"]
    assert len(controller.hand_q["left"]) == 2


def test_tiago_float32_encoder_targets_clip_to_exact_source_bounds_before_native_cast():
    from logistics_benchmark.runtime.backends.isaac_tiago_controller import IsaacTiagoController
    from fede.eal.sorting_actuators import DRIVES, validate_drive_begin
    profile = native_profile("pal_tiago_dual")

    class Articulation:
        dof_names = list(profile["joints"])
        num_dof = len(dof_names)

        def get_joint_positions(self, indices=None):
            result = np.zeros(self.num_dof, dtype=np.float32)
            return result if indices is None else result[indices]

    controller = IsaacTiagoController(Articulation(), None, None, None, profile=profile)
    controller.arm_target[:] = -100.
    targets = controller.compute_targets()
    assert controller.fixed_target.dtype == np.float32
    for name in profile["joint_groups"]["right_arm"]:
        assert targets["joint_positions"][name] == profile["joints"][name]["limits"][0]
    assert validate_drive_begin({"control_mode": DRIVES, "dof_names": Articulation.dof_names,
        "hold_ticks": 1, "control_boundary": True, "requested": targets, "clipped": targets}) == DRIVES


def test_tiago_torso_ready_transition_waits_for_next_measured_parcel_pose():
    from fede.eal.tiago_sorting_grasp_probe import TiagoSortingGraspProbe
    probe = TiagoSortingGraspProbe()
    names = list(probe.profile["joints"])
    positions = [0. if name != "torso_lift_joint" else .325 for name in names]
    state = {"time": 2., "physics_valid": True, "robot_upright": True,
             "objects": {"parcel_target": {"position": [0., 0., 1.]}},
             "qpos": [0., 0., 0., 1., 0., 0., 0., *positions]}
    probe.phase_time = 0.
    probe.kinematics.solve = lambda *a, **kw: pytest.fail("Torso transition must defer arm IK until its pose is sampled")
    command = probe({"world_fact": {"physics": state},
                     "robot_observable": {"joint_names": names, "joint_positions": positions}})
    assert probe.phase == "pregrasp" and probe.pose is None
    assert set(command["joint_positions"]) == {"torso_lift_joint"}


def test_g1_ik_uses_measured_body_pose_and_respects_actuator_limits():
    from fede.eal.g1_kinematics import G1Kinematics
    model = G1Kinematics()
    profile = native_profile("g1_dex3")
    joints = profile["native_robot_manifest"]["initial_joint_positions"]
    base = np.eye(4)
    base[:3, 3] = [1., 2., .7852]
    frames = model.frames(joints, base)
    target = frames["left_palm"][:3, 3] + [0., 0., .015]
    solved, receipt = model.solve({"left": {"position": target}}, joints, base=base)
    assert receipt["converged"]
    actual = model.frames({**joints, **solved}, base)["left_palm"][:3, 3]
    assert np.linalg.norm(actual - target) < .01
    for name, value in solved.items():
        low, high = profile["joints"][name]["limits"]
        assert low <= value <= high


def test_g1_tote_optics_preserve_physical_mount_position_and_look_forward():
    from fede.eal.g1_camera import g1_tote_camera_mount
    source = np.eye(4)
    source[:3, 3] = [.0576235, .01753, .42987]
    actual = g1_tote_camera_mount(source)
    assert np.array_equal(actual[1:3, 3], source[1:3, 3])
    assert actual[0, 3] >= .07776272296905518 + .025
    assert np.allclose(actual[:3, :3].T @ actual[:3, :3], np.eye(3))
    ray = -actual[:3, 2]
    assert ray[0] > .98 and -.18 < ray[2] < -.17


def test_g1_dual_arm_ik_tracks_rotations_from_a_tilted_measured_torso():
    from scipy.spatial.transform import Rotation
    from fede.eal.g1_kinematics import G1Kinematics
    model = G1Kinematics()
    joints = dict(native_profile("g1_dex3")["native_robot_manifest"]["initial_joint_positions"])
    base = np.eye(4)
    base[:3, :3] = Rotation.from_euler("xyz", [.04, -.08, 1.2]).as_matrix()
    base[:3, 3] = [.3, -.2, .9]
    goal = dict(joints)
    for side in ("left", "right"):
        goal[side + "_elbow_joint"] += .05
        goal[side + "_wrist_yaw_joint"] += .04
    frames = model.frames(goal, base)
    targets = {side: {"position": frames[side + "_palm"][:3, 3],
                      "rotation": frames[side + "_palm"][:3, :3]}
               for side in ("left", "right")}
    _, receipt = model.solve(targets, joints, base=base)
    assert receipt["converged"]
    assert max(receipt["position_errors_m"].values()) < .001
    assert max(receipt["rotation_errors_rad"].values()) < .01


def test_unvalidated_tiago_reference_never_dispatches_g1_cell():
    import importlib.util
    path = Path(__file__).resolve().parents[2] / 'tools/run_eal_sorting_native.py'
    spec = importlib.util.spec_from_file_location('sorting_reference_body_dispatch_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    request = {'mode': 'qualification', 'reference': True}
    failure = module.reference_capability_failure(request, {'embodiment': {'id': 'pal_tiago_dual'}})
    assert failure['failure_class'] == 'reference_controller_unavailable'
    assert failure['native_initializations'] == 0 and not failure['task_success']
    assert module.reference_capability_failure(request, {'embodiment': {'id': 'g1_dex3'}}) is None
    assert module.reference_capability_failure({'mode': 'initialization', 'reference': True},
        {'embodiment': {'id': 'pal_tiago_dual'}}) is None
