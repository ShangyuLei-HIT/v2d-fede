"""Encoder-driven machine sequencing without changing world grasp targets."""
import copy
import json
from pathlib import Path

import pytest

from fede.eal.tiago_lift_program import with_elevation_phases
from fede.eal.tiago_exchange_policy import TiagoPhasePolicy
from fede.eal.tiago_exchange_policy import odometry_velocity


def test_upper_recipe_lifts_twice_and_returns_home_preserving_world_targets():
    public = {"goal": {"old_bin_id": "upper"}, "workcell": {
        "nominal_totes": [{"id": "upper", "position_xyz": [0, 1, 1.8]}],
        "elevation_stations": {"shelf_lift": {"upper_m": .65, "lower_m": 0., "max_speed_m_s": .04}}}}
    phases = [
        {"name": "loaded_clear_high", "op": "bimanual_ik", "frame": "world", "targets": {"left": {"position": [0, 1, 2.]}}},
        {"name": "loaded_compact_carry", "op": "bimanual_ik", "frame": "base", "targets": {"left": {"position": [.3, .2, 2.]}}},
        {"name": "loaded_compact_hold", "op": "hold"},
        {"name": "return_slot_dock", "op": "navigate"},
        {"name": "replace_empty_extend", "op": "bimanual_ik", "frame": "world", "targets": {"left": {"position": [0, 1, 2.]}}},
        {"name": "fold_after_replacement", "op": "joint_interpolate"}]
    original = copy.deepcopy(phases)
    result = with_elevation_phases(phases, public)
    assert [p["target_m"] for p in result if p["op"] == "elevation"] == [.65, 0., .65, 0.]
    assert next(p for p in result if p["name"] == "loaded_clear_high") == original[0]
    assert next(p for p in result if p["name"] == "replace_empty_extend") == original[4]
    assert next(p for p in result if p["name"] == "loaded_compact_carry")["targets"]["left"]["position"][2] == pytest.approx(1.35)
    assert phases == original


def test_elevation_phase_waits_for_real_encoder_and_stops_on_missing_sensor():
    root = Path(__file__).resolve().parents[2]
    profile = json.loads((root / "assets/robots/pal_tiago_dual/profile.json").read_text())
    names = list(profile["joints"])
    actor = {"joint_names": names, "joint_positions": [0.] * len(names),
             "sim_time": 0., "odometry": {"position_xyz": [0., 0., .04]},
             "elevation_stations": {"shelf_lift": {"position_m": 0., "velocity_m_s": 0., "valid": True}}}
    policy = TiagoPhasePolicy(profile, {}, [{"op": "elevation", "target_m": .65, "timeout_s": 40.}])
    command = policy(actor, {})
    assert "elevation_target_m" not in command  # braking window first
    for i in range(1, 5):
        actor["sim_time"] = i * .05
        command = policy(actor, {})
    assert command["elevation_target_m"] == .65 and not any(command["joint_velocities"].values())
    assert policy.status == "running"
    del actor["elevation_stations"]
    policy(actor, {})
    assert policy.status == "failed" and policy.failure_reason == "native_elevation_encoder_unavailable"


def test_controller_uses_ready_native_motion_encoder_and_retains_legacy_sensor_fallback():
    actor = {"odometry": {"linear_velocity": [0., .54, -.14],
                           "pose_window_velocity_xyz": [0., .002, 0.], "pose_window_ready": True}}
    assert odometry_velocity(actor).tolist() == [0., .002, 0.]
    actor["odometry"]["pose_window_ready"] = False
    assert odometry_velocity(actor).tolist() == [0., .54, -.14]


def test_acknowledged_lift_holds_robot_with_bounded_wheel_actions_without_reissuing_motor():
    root = Path(__file__).resolve().parents[2]
    profile = json.loads((root / "assets/robots/pal_tiago_dual/profile.json").read_text())
    names = list(profile["joints"])
    actor = {"joint_names": names, "joint_positions": [0.] * len(names), "sim_time": 0.,
             "odometry": {"position_xyz": [0., 0., .04],
                          "quaternion_xyzw": [0., 0., 2 ** -.5, 2 ** -.5]},
             "elevation_stations": {"shelf_lift": {"position_m": 0., "velocity_m_s": 0.,
                                                         "target_m": 0., "valid": True}}}
    policy = TiagoPhasePolicy(profile, {}, [{"op": "elevation", "target_m": .65,
        "timeout_s": 40., "wheel_slew_per_action_rad_s": .01}])
    for i in range(5):
        actor["sim_time"] = i * .05
        command = policy(actor, {})
    assert command["elevation_target_m"] == .65
    actor["sim_time"] = .25
    actor["elevation_stations"]["shelf_lift"].update(target_m=.65, position_m=.001)
    actor["odometry"]["position_xyz"][1] = -.01
    command = policy(actor, {})
    assert "elevation_target_m" not in command
    assert set(command["joint_velocities"].values()) == {.01}
    assert policy.control_step == 6


def test_policy_clock_can_keep_twenty_hz_control_under_finer_native_physics():
    root = Path(__file__).resolve().parents[2]
    profile = json.loads((root / "assets/robots/pal_tiago_dual/profile.json").read_text())
    policy = TiagoPhasePolicy(profile, {"physics_hz": 1000, "hold_ticks": 50},
                              [{"op": "hold", "duration_s": 1., "timeout_s": 2.}])
    assert policy.dt == .05
    with pytest.raises(ValueError, match="bounded action time base"):
        TiagoPhasePolicy(profile, {"physics_hz": 1000, "hold_ticks": 101}, [])


def test_public_factory_uses_native_clock_for_actual_command_hold(monkeypatch):
    from fede.eal import tiago_exchange_program as program

    root = Path(__file__).resolve().parents[2]
    profile = json.loads((root / "assets/robots/pal_tiago_dual/profile.json").read_text())
    names = list(profile["joints"])
    actor = {"joint_names": names, "joint_positions": [0.] * len(names), "sim_time": 5.}
    monkeypatch.setattr(program, "build_phases", lambda *args: [
        {"op": "hold", "duration_s": 1., "timeout_s": 2.}])
    program.reset_policy_cache()
    try:
        command = program.policy(actor, {"goal": {}, "workcell": {"physics_hz": 1000}})
        assert command["hold_ticks"] == 50
    finally:
        program.reset_policy_cache()


def test_guided_upper_spare_raises_at_far_before_forward_docking_and_includes_native_machine_time():
    import math
    public = {"goal": {"old_bin_id": "upper"}, "workcell": {
        "nominal_totes": [{"id": "upper", "position_xyz": [0, 1, 1.8], "code": "TOTE-SHELF-08"},
                          {"id": "lower", "position_xyz": [0, 1, 1.0], "code": "TOTE-SHELF-01"}],
        "elevation_stations": {"shelf_lift": {"upper_m": 1., "lower_m": 0., "max_speed_m_s": .04,
            "center_xyz": [-1., -.35, .02], "dimensions_xyz": [4., 1.8, .04], "yaw_rad": .2,
            "wheel_guides": {"enabled": True, "open_x_abs_m": 1.94, "max_target_rate_m_s": .03}}}}}
    phases = [
        {"name": "face_selected_shelf_before_scanning", "op": "rotate", "yaw": 0.},
        {"name": "short_front_docking", "op": "navigate"},
        {"name": "loaded_clear_high", "op": "bimanual_ik", "frame": "world", "duration_s": 3.,
         "timeout_s": 18., "position_tolerance_m": .009, "rotation_tolerance_rad": .05,
         "targets": {"left": {"position": [0, 1, 2.]}}},
        {"name": "loaded_compact_carry", "op": "bimanual_ik", "frame": "base", "duration_s": 8.,
         "timeout_s": 20., "targets": {"left": {"position": [.4, .3, 2.]}}},
        {"name": "loaded_compact_hold", "op": "hold"},
        {"name": "return_slot_far", "op": "navigate"},
        {"name": "face_source_at_safe_far_station", "op": "rotate", "yaw": 0.},
        {"name": "return_slot_dock", "op": "navigate"},
        {"name": "replace_empty_extend", "op": "bimanual_ik", "frame": "world", "duration_s": 3.,
         "timeout_s": 18., "targets": {"left": {"position": [0, 1, 2.]}}},
        {"name": "fold_after_replacement", "op": "joint_interpolate"}]
    original = copy.deepcopy(phases)
    result = with_elevation_phases(phases, public)
    names = [p["name"] for p in result]
    assert names.index("short_front_docking") < names.index("raise_for_original_upper_tote") < names.index("loaded_clear_high")
    assert names.index("raise_for_original_upper_tote") < names.index("upper_original_guided_work_dock") < names.index("loaded_clear_high")
    work_dock = next(p for p in result if p["name"] == "upper_original_guided_work_dock")
    assert work_dock["xy"] == pytest.approx([.82*math.sin(.2), 1.-.82*math.cos(.2)])
    ground_dock = next(p for p in result if p["name"] == "short_front_docking")
    assert ground_dock["xy"] == pytest.approx([math.sin(.2), 1.-math.cos(.2)])
    assert ground_dock["guided_ground_dock_preflight"]["valid"]
    assert ground_dock["position_tolerance_m"] == .003
    assert work_dock["linear_dock"] and work_dock["hold_entry_heading"]
    assert work_dock["closed_guides_straight"] is True
    assert work_dock["carry_radius_m"] == .42 and work_dock["max_linear_distance_m"] == .25
    assert work_dock["max_entry_heading_projection_m"] == .03
    assert work_dock["max_forward_wheel_rad_s"] == .5 and work_dock["wheel_slew_per_action_rad_s"] == .03
    assert "ignore_obstacle_ids" not in work_dock
    assert names.index("return_slot_far") < names.index("raise_with_spare_at_safe_far_station") < names.index("raise_spare_clear_of_upper_shelf") < names.index("return_slot_dock")
    assert next(p for p in result if p["name"] == "raise_spare_clear_of_upper_shelf")["targets"]["left"]["position"][2] == pytest.approx(1.3)
    assert [p["target_m"] for p in result if p["op"] == "elevation"] == [.8, 0., .8, 0.]
    assert all(p["timeout_s"] >= 3.88/.03+1/.04 for p in result if p["op"] == "elevation")
    grasp = next(p for p in result if p["name"] == "loaded_clear_high")
    assert grasp["targets"] == original[2]["targets"]
    assert grasp["duration_s"] == 12. and grasp["resolve_every_steps"] == 1
    assert grasp["ik_joint_trust_region_rad"] == .03
    assert grasp["position_tolerance_m"] == .009 and grasp["rotation_tolerance_rad"] == .05
    assert next(p for p in result if p["name"] == "loaded_compact_carry")["targets"]["left"]["position"][2] == pytest.approx(1.2)
    assert next(p for p in result if p["name"] == "face_source_at_safe_far_station")["yaw"] == pytest.approx(.2+math.pi/2)
    assert phases == original


def test_new_machine_home_waits_for_real_guide_open_even_when_lift_already_at_zero():
    root = Path(__file__).resolve().parents[2]
    profile = json.loads((root / "assets/robots/pal_tiago_dual/profile.json").read_text())
    names = list(profile["joints"])
    actor = {"joint_names": names, "joint_positions": [0.] * len(names), "sim_time": 0.,
             "odometry": {"position_xyz": [0., 0., .04]},
             "elevation_stations": {"shelf_lift": {"position_m": 0., "velocity_m_s": 0., "target_m": 0.,
                "valid": True, "machine_home": False, "guide_mode": "opening", "guides_open": False}}}
    policy = TiagoPhasePolicy(profile, {}, [{"op": "elevation", "target_m": 0., "timeout_s": 30.}])
    for i in range(20):
        actor["sim_time"] = i*.05
        command = policy(actor, {})
        assert not any(command["joint_velocities"].values())
    assert policy.status == "running"
    actor["elevation_stations"]["shelf_lift"].update(machine_home=True, guide_mode="open", guides_open=True)
    for i in range(20, 30):
        actor["sim_time"] = i*.05
        policy(actor, {})
    assert policy.status == "complete"


@pytest.mark.parametrize('seed',[11093987241386104574, 6174051986588995988,
    11504225675699165057, 15221887650045188579, 10741219472472101630, 18050593391039235746])
def test_guided_ground_and_work_docks_fit_all_four_original_upper_bays(seed):
    from fede.eal.scenes.tote import sample_scene
    from fede.eal.scenes.tote_lift import prepare_elevation_spec
    from fede.eal.tiago_lift_program import guided_upper_dock_geometry
    import math

    s=prepare_elevation_spec(sample_scene(seed=seed,profile='randomized',split='test'))
    n=s['task_binding']['native_manifest'];config=n['elevation_stations']['shelf_lift']
    upper=[b for b in n['bins'] if b.get('shelf_slot_id') and b['position_xyz'][2]>1.5]
    assert len(upper)==4
    for old in upper:
        docking=guided_upper_dock_geometry(config,old)
        assert math.dist(docking['ground_xy'],docking['work_xy'])==pytest.approx(.18)
        for key in ['ground','work']:
            status=docking[key+'_dock_check']
            assert status['footprint_inside'] and status['inside_guide_corridor'] and status['heading_inside']
            assert 0.<=status['local_xy_m'][1]<=.41


def test_invalid_actual_open_guide_dock_fails_before_waiting_or_requesting_lift():
    import math
    from fede.eal.tiago_lift_program import guided_upper_dock_geometry

    root=Path(__file__).resolve().parents[2]
    profile=json.loads((root/'assets/robots/pal_tiago_dual/profile.json').read_text());names=list(profile['joints'])
    config={'center_xyz':[-.9549891951404031,.37331784307758475,.02],
        'dimensions_xyz':[4.,1.8,.04],'yaw_rad':-.0322376387231152,'dock_margin_m':.45,'wheel_guides':{}}
    old={'position_xyz':[.28209906816482544,1.5040315389633179,1.8453890754605164],
        'rotation_xyzw':[0.,0.,-.016118121381856094,.9998700946438591]}
    contract=guided_upper_dock_geometry(config,old)['contract']
    yaw=config['yaw_rad']+math.pi/2
    actor={'joint_names':names,'joint_positions':[0.]*len(names),'sim_time':0.,
        'odometry':{'position_xyz':[.2792866826057434,.7978719472885132,.03847531974315643],
            'quaternion_xyzw':[0.,0.,math.sin(yaw/2),math.cos(yaw/2)]},
        'elevation_stations':{'shelf_lift':{'position_m':0.,'velocity_m_s':0.,'target_m':0.,
            'valid':True,'guide_mode':'open','operation_ready':False}}}
    phase={'op':'elevation','target_m':.8,'timeout_s':184.34,'station_dock_precondition':contract}
    policy=TiagoPhasePolicy(profile,{},[phase]);command=policy(actor,{})
    assert policy.status=='failed' and policy.failure_reason=='elevation_public_dock_precondition_outside'
    assert 'elevation_target_m' not in command and not any(command['joint_velocities'].values())
    assert policy.control_step<3
