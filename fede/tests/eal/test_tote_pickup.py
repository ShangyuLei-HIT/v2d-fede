"""Actor-only dynamic recovery planning; no native grasp outcome is inferred."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from fede.eal.tiago_exchange_policy import TiagoPhasePolicy
from fede.eal.tote_pickup import build_ground_recovery_phases, select_graspable_candidate

ROOT = Path(__file__).resolve().parents[2]


def inputs():
    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    names = list(profile["joints"])
    actor = {"joint_names": names, "joint_positions": [0.] * len(names), "sim_time": 1.,
        "odometry": {"position_xyz": [0., 0., 0.], "quaternion_xyzw": [0., 0., 0., 1.]},
        "ego_depth": {"ref": "media/depth/001.npy"}}
    detection = {"candidate_id": "pixels_only", "center_xyz": [.50, 0., .03],
        "extents_xyz": [.17, .052, .06], "yaw_rad": 0., "yaw_anisotropy": .92,
        "point_count": 200, "pixel_count": 200, "source_depth_ref": "media/depth/001.npy"}
    settings = {"release_grasp_xyz": [2., 1., 1.55], "release_base_xy": [1.5, 1.], "release_yaw_rad": 0.}
    return profile, actor, detection, settings


def test_selector_uses_observed_width_and_public_search_area_and_ignores_privileged_data():
    _, actor, detection, settings = inputs()
    large = {**detection, "extents_xyz": [.20, .14, .12]}
    actor["world_fact"] = object()
    assert select_graspable_candidate({"detections": [large, detection]}, actor, settings) is detection
    assert select_graspable_candidate({"detections": [large]}, actor, settings) is None
    assert select_graspable_candidate({"detections": [detection]}, actor,
        {**settings, "search_center_xyz": [4., 2., 0.], "search_radius_m": .5}) is None


def test_generated_recovery_is_right_hand_only_and_uses_measured_floor_and_public_destination():
    profile, actor, detection, settings = inputs()
    original = copy.deepcopy((actor, detection, settings))
    phases = build_ground_recovery_phases(detection, actor, profile, settings)
    assert (actor, detection, settings) == original
    floor = next(p for p in phases if p["name"] == "parcel_right_floor_grasp")
    np.testing.assert_allclose(floor["targets"]["right"]["position"], [.5, 0., .08])
    release = next(p for p in phases if p["name"] == "parcel_right_above_tote_release")
    assert release["targets"]["right"]["position"] == settings["release_grasp_xyz"]
    close = next(p for p in phases if p["name"] == "parcel_right_contact_close")
    assert close["require_convergence"] is False
    far = next(p for p in phases if p["name"] == "parcel_return_to_public_destination_far")
    np.testing.assert_allclose(far["xy"], [1.05, 1.])
    assert far["carry_radius_m"] == .72 and "yaw" not in far
    assert phases[phases.index(far) + 1]["op"] == "rotate"
    dock = next(p for p in phases if p["name"] == "parcel_return_to_public_destination")
    assert dock["carry_radius_m"] == .42 and "yaw" not in dock and dock["linear_dock"] is True
    raise_clear = next(p for p in phases if p["name"] == "parcel_right_raise_clear_before_dock")
    assert phases.index(far) < phases.index(raise_clear) < phases.index(dock) < phases.index(release)
    assert raise_clear["frame"] == "base" and "seed_joints" in raise_clear
    assert raise_clear["targets"]["right"]["position"][2] == settings["release_grasp_xyz"][2]
    approach = next(p for p in phases if p["name"] == "parcel_measured_floor_approach")
    assert approach["carry_radius_m"] == .62 and "yaw" not in approach
    assert approach["position_tolerance_m"] == .08
    assert phases[phases.index(approach) + 1]["op"] == "rotate"
    for phase in phases:
        if phase["op"] == "bimanual_ik":
            assert set(phase["targets"]) == {"right"}
        assert not any(n.startswith("arm_left_") for n in phase.get("targets", {}))
    # The existing phase validation accepts the complete generated program.
    TiagoPhasePolicy(profile, {}, phases)


def test_optin_floor_parking_rotates_at_pixel_far_then_gates_before_arm_extension():
    profile, actor, detection, settings = inputs()
    detection.update(center_xyz=[-.64245, -1.00665, .006], extents_xyz=[.167, .051, .012],
        yaw_rad=np.deg2rad(88.742))
    phases = build_ground_recovery_phases(detection, actor, profile,
        {**settings, "floor_precision_park": True, "floor_grasp_min_height_m": .076})
    approach, rotate, park, gate, above = phases[1:6]
    direction = np.array([np.cos(detection["yaw_rad"]), np.sin(detection["yaw_rad"])])
    expected = np.asarray(detection["center_xyz"][:2]) - .48 * direction
    np.testing.assert_allclose(approach["xy"], expected - .12 * direction)
    np.testing.assert_allclose(park["xy"], expected)
    assert [phase["op"] for phase in (approach, rotate, park, gate, above)] == [
        "navigate", "rotate", "precision_park", "base_pose_gate", "bimanual_ik"]
    assert park["carry_radius_m"] == .62 and park["parking_stroke_m"] == .15
    assert gate["position_bounds_xy_m"] == [.007, .007]
    assert above["position_tolerance_m"] == .008 and above["rotation_tolerance_rad"] == .08
    assert above["ik_joint_limit_reserve"] == {
        "arm_right_1_joint": [0., .02], "arm_right_3_joint": [0., .02]}
    assert "ik_joint_limit_reserve" not in next(phase for phase in phases
        if phase["name"] == "parcel_right_raise_clear_before_dock")
    TiagoPhasePolicy(profile, {}, phases)


def test_floor_station_gate_stops_after_global_arrival_and_turn_drift():
    from scipy.spatial.transform import Rotation

    profile, actor, detection, settings = inputs()
    detection["yaw_rad"] = np.deg2rad(88.742)
    phases = build_ground_recovery_phases(detection, actor, profile, {**settings, "floor_precision_park": True})
    gate = next(phase for phase in phases if phase["op"] == "base_pose_gate")
    direction = np.array([np.cos(gate["yaw"]), np.sin(gate["yaw"])])
    normal = np.array([-direction[1], direction[0]])
    # A legal coarse global arrival plus measured turn drift must not authorize
    # a right-arm extension outside the calibrated pixel-relative station.
    misplaced = np.asarray(gate["xy"]) - .069 * direction + .034 * normal
    actor["odometry"]["position_xyz"] = [*misplaced, 0.]
    actor["odometry"]["quaternion_xyzw"] = Rotation.from_euler("z", gate["yaw"] - .0246).as_quat().tolist()
    policy = TiagoPhasePolicy(profile, {}, [gate])
    command = policy(actor, {})
    assert policy.status == "failed"
    assert policy.failure_reason == "public_base_pose_gate_outside_validated_domain"
    assert all(value == 0. for value in command["joint_velocities"].values())
    assert not any("arm_right" in name for name in command.get("joint_positions", {}))


def test_thin_parcel_tipoff_is_explicit_and_preserves_wrist_position_and_proper_rotation():
    profile, actor, detection, settings = inputs()
    detection["extents_xyz"][2] = .03
    phases = build_ground_recovery_phases(detection, actor, profile,
        {**settings, "release_tipoff_angle_deg": 20.})
    release = next(p for p in phases if p["name"] == "parcel_right_release")
    tip = next(p for p in phases if p["name"] == "parcel_right_release_tipoff")
    restore = next(p for p in phases if p["name"] == "parcel_right_restore_after_tipoff")
    assert phases.index(release) < phases.index(tip) < phases.index(restore)
    r = np.asarray(tip["targets"]["right"]["rotation"])
    initial = np.asarray(restore["targets"]["right"]["rotation"])
    offset = np.asarray(profile["end_effectors"]["right"]["grasp_offset_m"])
    np.testing.assert_allclose(np.asarray(tip["targets"]["right"]["position"]) - r @ offset,
        np.asarray(settings["release_grasp_xyz"]) - initial @ offset)
    np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.)
    detection["extents_xyz"][2] = .06
    with pytest.raises(ValueError, match="thin parcel"):
        build_ground_recovery_phases(detection, actor, profile, {**settings, "release_tipoff_angle_deg": 20.})


def test_unsafe_pickup_standoff_and_low_release_are_rejected():
    profile, actor, detection, settings = inputs()
    with pytest.raises(ValueError, match="stand-off"):
        build_ground_recovery_phases(detection, actor, profile, {**settings, "approach_distance_m": .4})
    with pytest.raises(ValueError, match="release"):
        build_ground_recovery_phases(detection, actor, profile, {**settings, "release_grasp_xyz": [2, 1, 1.2]})


def test_thin_floor_grasp_is_explicit_and_retains_source_geometry_lower_bound():
    profile, actor, detection, settings = inputs()
    detection['extents_xyz'][2] = .012
    phases = build_ground_recovery_phases(detection, actor, profile,
        {**settings, 'floor_grasp_min_height_m': .073})
    grasp = next(p for p in phases if p['name'] == 'parcel_right_floor_grasp')
    assert grasp['targets']['right']['position'][2] == .073
    for unsafe in (.072, .101, float('nan')):
        with pytest.raises(ValueError, match='source-mesh'):
            build_ground_recovery_phases(detection, actor, profile,
                {**settings, 'floor_grasp_min_height_m': unsafe})


def test_public_lower_tote_rim_and_upper_shelf_bound_the_release_without_cargo_truth():
    profile, actor, detection, settings = inputs()
    settings.update(release_grasp_xyz=[2., 1., 1.34], release_rim_z_m=1.228, release_ceiling_z_m=1.42)
    phases = build_ground_recovery_phases(detection, actor, profile, settings)
    assert next(p for p in phases if p["name"] == "parcel_right_above_tote_release")["targets"]["right"]["position"][2] == 1.34
    with pytest.raises(ValueError, match="ceiling"):
        build_ground_recovery_phases(detection, actor, profile, {**settings, "release_grasp_xyz": [2., 1., 1.40]})


@pytest.mark.parametrize("height,release_forward,release_z,tipoff,floor_min", [
    (.06, .5, 1.55, 0., .08), (.03, .54, 1.50, 10., .08),
    (.012, .54, 1.50, 10., .073), (.012, .54, 1.50, 10., .076)])
def test_source_recovery_waypoints_are_reachable_and_sampled_joint_segments_avoid_self_collision(height, release_forward, release_z, tipoff, floor_min):
    """Independent CPU collision model guards the calibrated redundant branch."""
    mujoco = pytest.importorskip("mujoco")
    from scipy.spatial.transform import Rotation, Slerp

    from fede.eal.tiago_kinematics import TiagoKinematics

    profile, actor, detection, _ = inputs()
    detection["center_xyz"] = [.48, 0., .03]
    detection["extents_xyz"][2] = height
    phases = build_ground_recovery_phases(detection, actor, profile,
        {"release_grasp_xyz": [release_forward, 0., release_z], "release_base_xy": [0., 0.],
            "release_yaw_rad": 0., "release_tipoff_angle_deg": tipoff,
            'floor_grasp_min_height_m': floor_min})
    source = ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml"
    kin = TiagoKinematics(source, profile)
    native, previous = mujoco.MjModel.from_xml_path(str(source)), None
    data = mujoco.MjData(native)
    fold = dict(zip(profile["joint_groups"]["left_arm"], [.2, -.8, 1.4, 2.2, 0., 0., 0.]))
    joints = dict(zip(profile["joint_groups"]["right_arm"], [.2, -.8, 1.4, 2.2, 0., 0., 0.]))
    joints["torso_lift_joint"] = profile["joints"]["torso_lift_joint"]["control_limits"][0]
    for phase in phases:
        if phase["op"] != "bimanual_ik":
            continue
        previous = joints
        if phase.get("cartesian_path"):
            start = kin.frames(joints)["right_grasp"]
            target = phase["targets"]["right"]
            turn = Slerp([0., 1.], Rotation.from_matrix([start[:3, :3], target["rotation"]]))
            samples = []
            for fraction in np.linspace(0., 1., 9):
                waypoint = {"right": {"position": ((1 - fraction) * start[:3, 3]
                    + fraction * np.asarray(target["position"])).tolist(), "rotation": turn(fraction).as_matrix().tolist()}}
                joints, quality = kin.solve(waypoint, joints,
                    torso=previous["torso_lift_joint"] * (1 - fraction) + phase["torso"] * fraction, max_nfev=250)
                assert quality["position_errors_m"]["right"] < .001, (phase["name"], fraction, quality)
                assert quality["rotation_errors_rad"]["right"] < .02, (phase["name"], fraction, quality)
                samples.append(joints)
        else:
            joints, quality = kin.solve(phase["targets"], {**joints, **phase.get("seed_joints", {})},
                torso=phase["torso"], max_nfev=250)
            assert quality["position_errors_m"]["right"] < .001
            assert quality["rotation_errors_rad"]["right"] < .02
            samples = [{name: previous[name] + fraction * (target - previous[name])
                for name, target in joints.items()} for fraction in np.linspace(0., 1., 9)]
        for index, sampled in enumerate(samples):
            for name, target in sampled.items():
                joint = mujoco.mj_name2id(native, mujoco.mjtObj.mjOBJ_JOINT, name)
                data.qpos[native.jnt_qposadr[joint]] = target
            for name, value in fold.items():
                joint = mujoco.mj_name2id(native, mujoco.mjtObj.mjOBJ_JOINT, name)
                data.qpos[native.jnt_qposadr[joint]] = value
            for name in profile["joint_groups"]["right_gripper"]:
                joint = mujoco.mj_name2id(native, mujoco.mjtObj.mjOBJ_JOINT, name)
                data.qpos[native.jnt_qposadr[joint]] = .031
            mujoco.mj_forward(native, data)
            for contact in data.contact:
                bodies = [mujoco.mj_id2name(native, mujoco.mjtObj.mjOBJ_BODY,
                    int(native.geom_bodyid[geom])) for geom in (contact.geom1, contact.geom2)]
                if any("right" in body for body in bodies):
                    assert contact.dist >= -1e-5, (phase["name"], index, bodies, contact.dist)


def test_phase_requires_distinct_rgbd_evidence_before_expanding_and_traces_no_success(monkeypatch, tmp_path):
    profile, actor, detection, settings = inputs()
    monkeypatch.setattr("fede.eal.tote_perception.detect_ground_parcels", lambda *_a, **_k:
        {"status": "ok", "detections": [detection]})
    trace = tmp_path / "pickup.jsonl"
    policy = TiagoPhasePolicy(profile, {}, [{"op": "recover_ground_parcel", "timeout_s": 3.,
        "recovery": settings}], trace)
    for step in range(6):
        actor["sim_time"] = 1. + .05 * step
        policy(actor, {})
    assert len(policy.phases) == 1  # Re-reading the same frame is not new evidence.
    actor["ego_depth"]["ref"] = "media/depth/002.npy"
    for step in range(5):
        actor["sim_time"] += .05
        policy(actor, {})
    assert len(policy.phases) > 1 and policy.phase_index == 1
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    evidence = next(row for row in rows if row["event"] == "parcel_recovery_planned")
    assert evidence["cargo_truth_access"] is False and evidence["physical_pickup_success_verified"] is False


@pytest.mark.parametrize("available,expected", [(True, "complete"), (False, "failed")])
def test_empty_view_is_optional_but_unavailable_sensor_is_not_a_no_drop_claim(monkeypatch, available, expected):
    profile, actor, _, settings = inputs()
    monkeypatch.setattr("fede.eal.tote_perception.detect_ground_parcels", lambda *_a, **_k:
        {"status": "ok" if available else "sensor_unavailable", "detections": []})
    policy = TiagoPhasePolicy(profile, {}, [{"op": "recover_ground_parcel", "timeout_s": .4,
        "duration_s": .1, "recovery": settings}])
    for _ in range(12):
        actor["sim_time"] += .05
        policy(actor, {})
    assert policy.status == expected
