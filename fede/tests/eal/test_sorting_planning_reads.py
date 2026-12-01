"""Native-source planning checks; these do not certify a physical grasp."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.g1_kinematics import G1Kinematics
from fede.eal.offline_cap import CapabilityProxy, SortingDataEngineAPI


def navigation_api(tmp_path, *, start=(.4, .4)):
    occupied = np.zeros((21, 21), dtype=bool)
    occupied[[0, -1], :] = True
    occupied[:, [0, -1, 10]] = True
    navigation = SimpleNamespace(occupied=occupied, resolution=.1,
                                T_map_px=np.diag([.1, .1, 1.]))
    native = SimpleNamespace(time=2., navigation=navigation,
        pelvis=SimpleNamespace(get_world_pose=lambda: (np.array([*start, .8]), [1., 0., 0., 0.])),
        settings=SimpleNamespace(motion=SimpleNamespace(robot_radius=.02, route_clearance_margin=.01,
                                                        stance_reach=.46)))
    api = SortingDataEngineAPI(SimpleNamespace(native=native), SimpleNamespace(), {}, tmp_path)
    return api, native


def test_native_map_is_available_detached_and_recorded(tmp_path):
    api, native = navigation_api(tmp_path)
    before = native.navigation.occupied.copy()
    value = CapabilityProxy(api).knowledge("navigation")
    assert value["T_map_px"] == native.navigation.T_map_px.tolist()
    assert value["robot_radius_m"] == .02 and value["stance_tolerance_m"] == .15
    value["occupied"][10][10] = False
    np.testing.assert_array_equal(native.navigation.occupied, before)
    record = api.access[-1]
    saved = json.loads((tmp_path / record["ref"]).read_text())
    assert saved["occupied"][10][10] is True
    assert saved["physics_advanced"] is saved["native_state_written"] is False
    assert native.time == 2.


def test_stance_preflight_reports_unreachable_component_without_relaxing_guard(tmp_path):
    api, native = navigation_api(tmp_path)
    before = native.navigation.occupied.copy()
    legal = CapabilityProxy(api).plan_navigation([.6, .5])
    assert legal["within_stance_tolerance"] and legal["route_exists"]
    rejected = CapabilityProxy(api).plan_navigation([1.5, .4])
    assert rejected["snap_distance_m"] > .15
    assert rejected["within_stance_tolerance"] is False
    assert rejected["nearest_reachable_goal_xy"][0] < 1.
    # A route to the distant nearest cell does not approve the requested stance.
    assert rejected["route_exists"] and rejected["stance_tolerance_m"] == .15
    assert rejected["native_state_written"] is rejected["physics_advanced"] is False
    assert native.time == 2.
    np.testing.assert_array_equal(native.navigation.occupied, before)
    for goal in ([1., 2., 3.], [float("nan"), 0.]):
        with pytest.raises(ValueError, match="two finite"):
            api.plan_navigation(goal)


def test_nonfree_native_start_is_not_silently_teleported_to_a_free_cell(tmp_path):
    api, native = navigation_api(tmp_path, start=(1., .4))
    plan = api.plan_navigation([.4, .4])
    assert plan["measured_base_xy"] == [1., .4]
    assert plan["start_cell_free"] is False
    assert plan["route_exists"] is False and plan["route_waypoints_xy"] is None
    assert native.time == 2.


def test_pick_preflight_compares_measured_box_sides_and_preserves_physics(tmp_path):
    api, native = navigation_api(tmp_path)
    box = (np.array([.7, .7, .7]), np.eye(3), np.array([.1, .07, .08]))
    api._cell = SimpleNamespace(objects={"parcel": {}}, box=lambda identity: deepcopy(box))
    plans = CapabilityProxy(api).plan_pick_stances("parcel", standoffs=[.2])
    assert {row["approach_axis"] for row in plans["candidates"]} == {"x", "-x", "y", "-y"}
    assert plans["legal_candidate_count"] >= 1
    assert plans["candidates"][0]["navigation_legal"] is True
    assert plans["native_reachability_verified"] is False
    assert plans["native_state_written"] is plans["physics_advanced"] is False
    assert native.time == 2.
    assert plans["candidates"][0]["standoff_m"] == .2
    for distances in ([], [float("nan")], [.2] * 9):
        with pytest.raises(ValueError, match="one to eight"):
            api.plan_pick_stances("parcel", standoffs=distances)


def test_alternate_grasp_axis_preserves_default_and_derives_real_jaw_geometry():
    from logistics_benchmark.scripted import ScriptError, grasp_frame
    angle = -.13
    axes = np.array([[np.cos(angle), -np.sin(angle), 0.],
                     [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    box = (np.array([.1, .2, .7]), axes, np.array([.11, .07, .08]))
    cell = SimpleNamespace(box=lambda identity: deepcopy(box))
    canonical = grasp_frame(cell, "parcel")
    expected = -axes[:, 0]
    np.testing.assert_allclose(canonical[1], expected)
    assert canonical[3:5] == (.07, .11)
    for axis, column, sign in (("x", 0, 1), ("-x", 0, -1), ("y", 1, 1), ("-y", 1, -1)):
        frame = grasp_frame(cell, "parcel", approach_axis=axis)
        np.testing.assert_allclose(frame[1], axes[:, column] * sign)
        assert frame[3] == box[2][1 - column] and frame[4] == box[2][column]
    with pytest.raises(ScriptError, match="measured box"):
        grasp_frame(cell, "parcel", approach_axis="free_heading")
    with pytest.raises(ScriptError, match="Core rules stay unchanged"):
        grasp_frame(cell, "parcel_018", approach_axis="y")


def test_g1_ik_uses_native_pelvis_waist_and_encoders_without_applying_state(tmp_path):
    model = G1Kinematics()
    names = list(dict.fromkeys([name for arm in model.arms.values() for name in arm.names]
        + [name for _, moving in model.native_torso_chain for name, _, _ in moving]))
    joints = dict.fromkeys(names, 0.)
    joints["waist_yaw_joint"] = .12
    base = np.eye(4)
    base[:3, 3] = [2., 3., .8]
    frame = model.frames(joints, base)["left_palm"]
    target = {"left": {"position": frame[:3, 3].tolist(), "rotation": frame[:3, :3].tolist()}}
    positions = np.array([joints[name] for name in names])
    original = positions.copy(), deepcopy(target)
    native = SimpleNamespace(time=7.,
        articulation=SimpleNamespace(dof_names=names, get_joint_positions=lambda: positions.copy(),
            apply_action=lambda *a, **kw: pytest.fail("IK must never apply an action")),
        pelvis=SimpleNamespace(get_world_pose=lambda: (base[:3, 3].copy(), [1., 0., 0., 0.])))
    api = SortingDataEngineAPI(SimpleNamespace(native=native), SimpleNamespace(),
                              {"robot_profile": {"id": "g1_dex3"}}, tmp_path)
    answer = api.solve_ik(target, max_nfev=10)
    assert answer["quality"]["position_errors_m"]["left"] < 1e-6
    assert answer["quality"]["converged"] is True
    assert set(answer["joint_positions"]) == set(model.arms["left"].names)
    assert answer["arm_targets"] == {"left": [answer["joint_positions"][name]
                                               for name in model.arms["left"].names]}
    assert answer["physics_advanced"] is answer["native_state_written"] is False
    assert native.time == 7. and target == original[1]
    np.testing.assert_array_equal(positions, original[0])
