"""Ground-only control protocol tests; synthetic sensors are not native proof."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.g1_exchange_policy import G1ExchangeController
from fede.eal.g1_tote_grasp_probe import G1ToteGraspProbe


def floor_public():
    return {"goal": {"old_bin_id": "old", "spare_bin_ids": ["spare"],
        "slot_id": "slot", "reserve_id": "reserve", "destination_id": "destination",
        "terminal_id": "terminal"}, "workcell": {"nominal_totes": [
        {"id": name, "position_xyz": [0., 1., 1.], "rotation_xyzw": [0., 0., 0., 1.],
         "half_extents_xyz": [.3, .2, .21]} for name in ("old", "spare")],
        "regions": {"slot": {"center_xyz": [0., 1., 1.], "rotation_xyzw": [0., 0., 0., 1.]},
                    "destination": {"center_xyz": [2., 0., .8], "rotation_xyzw": [0., 0., 0., 1.]}}}}


def floor_actor():
    return {"sim_time": 1., "joint_names": ["joint"], "joint_positions": [0.],
        "odometry": {"position_xyz": [0., .48, .7852021824],
            "quaternion_xyzw": [0., 0., 0., 1.], "pose_window_ready": True,
            "pose_window_velocity_xyz": [0., 0., 0.], "angular_velocity": [0., 0., 0.]}}


def control_fixture():
    controller = G1ExchangeController(floor_public())
    controller.grasp = SimpleNamespace(hold_ticks=100, hand_positions=lambda _: {})
    return controller


def test_floor_probe_preflight_uses_actual_pelvis_and_never_searches_lift_heights():
    probe = G1ToteGraspProbe(floor_public())
    actor = floor_actor()
    calls = []
    def solve(targets, seed, *, base, **options):
        calls.append(np.asarray(base).copy())
        return {}, {"converged": True, "position_errors_m": {"left": 0., "right": 0.},
                    "rotation_errors_rad": {"left": 0., "right": 0.}}
    probe.kinematics = SimpleNamespace(solve=solve)
    base = G1ExchangeController._base(actor)
    before = base.copy()
    assert probe.select_elevation(actor, {}, base) == 0.
    assert len(calls) == 4 and all(np.array_equal(value, before) for value in calls)
    assert np.array_equal(base, before) and "elevation_stations" not in actor
    assert probe.prehover_clearance_m == .08 and probe.approach_retract_m == 0.
    assert probe.lift_clearance_m == .08
    assert "actual_floor_stance" in probe.report["elevation_ik_preflight"]["scope"]
    assert probe.select_elevation(actor, {}, base, minimum_height=.05) is None


def test_floor_probe_does_not_assume_an_undeclared_station_is_ground():
    probe = G1ToteGraspProbe(floor_public()); actor = floor_actor()
    actor["elevation_stations"] = {"shelf_lift": {"position_m": .3}}
    with pytest.raises(ValueError, match="undeclared"):
        probe.select_elevation(actor, {}, G1ExchangeController._base(actor))


def test_floor_stop_requires_real_supported_feet_and_does_not_invent_home_sensors():
    controller = control_fixture(); actor = floor_actor()
    feet = {side: "/World/Robot/" + side + "_ankle_roll_link/sole" for side in ("left", "right")}
    floor = "/World/Environment/Floor/Shape"
    envelope = SimpleNamespace(foot_paths=set(feet.values()), support_paths={floor}, bind=lambda *args: None)
    controller._envelope = lambda delivered: envelope
    controller.latest_delivered = {}
    world = {"physics_valid": True, "robot_fallen": False,
             "contact_pairs": [[foot, floor] for foot in feet.values()]}
    before = copy.deepcopy((actor, world))
    command, reached = controller._station(actor, world, 0., loaded=False)
    assert reached and command["base_velocity"] == [0., 0., 0.]
    assert "elevation_target_m" not in command and (actor, world) == before
    world["contact_pairs"].pop()
    assert controller._station(actor, world, 0., loaded=False)[1] is False
    world["contact_pairs"].append([feet["right"], "/World/Task/Totes/old/Shape"])
    assert controller._station(actor, world, 0., loaded=False)[1] is False
    with pytest.raises(ValueError, match="no_elevation_actuator"):
        controller._station(actor, world, .2, loaded=False)


def test_floor_placement_search_keeps_real_base_height():
    controller = control_fixture(); actor = floor_actor(); heights = []
    def solve(targets, seed, *, base, **options):
        heights.append(float(base[2, 3]))
        return {"joint": 0.}, {"converged": True,
            "position_errors_m": {"left": 0.}, "rotation_errors_rad": {"left": 0.}}
    controller.grasp.kinematics = SimpleNamespace(solve=solve)
    controller._placement_targets = lambda *args, **kwargs: {}
    assert controller._select_placement_height(actor, controller.public["workcell"]["regions"]["slot"], [0., .48]) == 0.
    assert heights == [actor["odometry"]["position_xyz"][2]] * 4


def test_ground_scan_navigation_needs_no_station_observations_or_commands():
    controller = control_fixture(); controller.phase = "scan_prepare"
    controller.scan_route = {"order": "rack_pair_then_old", "requires_elevation_station": False,
        "rack_station": {"xy": [0., .4], "yaw_rad": 0., "elevation_m": 0.}}
    controller._navigate = lambda *args, **kwargs: (controller._idle(), True)
    command = controller({"robot_observable": floor_actor(),
        "world_fact": {"physics_valid": True, "robot_fallen": False}}, controller.public)
    assert controller.phase == "scan_read_new" and "elevation_target_m" not in command


def test_confirmation_finishes_ground_job_without_fabricated_machine_home():
    controller = control_fixture(); controller.phase = "confirm"
    controller.receipt_id = "synthetic-scan-receipt"
    controller.scan_ledger = SimpleNamespace(before_scan=lambda now: True)
    controller._terminal = lambda *args: (controller._idle(), {"accepted": True})
    result = controller({"robot_observable": floor_actor(),
        "world_fact": {"physics_valid": True, "robot_fallen": False}}, controller.public)
    assert result is not None and "elevation_target_m" not in result
    assert controller.index == 1
    assert controller.report["status"] == "controller_complete_pending_native_verdict"
    assert "task_success" not in controller.report
