from __future__ import annotations

from types import SimpleNamespace

import pytest

from fede.eal.elevation_station import NativeElevationStation, NativePoseVelocity, inside_deck, validate_elevation_command


CONFIG = {"center_xyz": [-1., .54, .02], "dimensions_xyz": [4., 1.8, .04], "yaw_rad": 0.,
          "deck_prim_path": "/World/Lift/deck", "dock_margin_m": .45, "upper_m": .65,
          "max_speed_m_s": .04}


def station(height=0.):
    lift = object.__new__(NativeElevationStation)
    lift.config, lift.target, lift.applied = CONFIG, height, height
    lift.max_elevated_speed = .15
    lift.clock = None
    lift.state = lambda: {"position_m": height, "valid": True}
    return lift


@pytest.mark.parametrize("value", [True, float("inf"), float("nan"), -.01, .66, "0.4"])
def test_lift_rejects_nonphysical_or_out_of_travel_command(value):
    with pytest.raises(ValueError):
        validate_elevation_command(value, CONFIG)


def test_lift_raises_only_on_measured_docked_stopped_support():
    lift = station()
    args = {"robot_position": [-1., .54, .8], "robot_velocity": [0., 0., 0.],
            "support_contacts": ["/World/Lift/deck"], "held_totes": []}
    lift.request(.65, **args)
    assert lift.target == .65
    for change in ({"support_contacts": []}, {"robot_position": [-1., 1.43, .8]},
                   {"robot_velocity": [.1, 0., 0.]}):
        lift = station()
        with pytest.raises(ValueError):
            lift.request(.65, **{**args, **change})


def test_carried_old_tote_can_descend_only_after_clear_of_shelf():
    lift = station(.65)
    args = {"robot_position": [-1., .54, 1.45], "robot_velocity": [0., 0., 0.],
            "support_contacts": ["/World/Lift/deck"],
            "held_totes": [{"position": [-1., .8, 2.], "held_by": ["left", "right"], "support_id": None}]}
    lift.request(0., **args)
    assert lift.target == 0.
    for change in ({"support_id": "shelf"}, {"held_by": ["left"]}, {"position": [-1., 1.7, 2.]}):
        lift = station(.65)
        lift.target = .65
        with pytest.raises(ValueError, match="securely held"):
            lift.request(0., **{**args, "held_totes": [{**args["held_totes"][0], **change}]})


def test_repeated_motor_reference_does_not_restart_lift_but_keeps_motion_interlock():
    lift = station(.4)
    lift.target = .65
    lift.request(.65, robot_position=[-1., .54, 1.2], robot_velocity=[.08, 0., 0.],
                 support_contacts=["/World/Lift/deck"], held_totes=[])
    lift.check_motion([-1., .54, 1.2], [.08, 0., 0.])
    with pytest.raises(ValueError, match="elevated docking speed"):
        lift.check_motion([-1., .54, 1.2], [.2, 0., 0.])


def test_drive_target_is_rate_limited_without_a_pose_setter():
    lift = station()
    targets = []
    lift.drive = SimpleNamespace(GetTargetPositionAttr=lambda: SimpleNamespace(Set=targets.append))
    lift.target = .65
    lift.step(.1)
    lift.step(.1)
    assert targets == pytest.approx([.004, .008])
    assert lift.applied < lift.target


def test_rotated_deck_uses_local_physical_footprint():
    import math
    config = {**CONFIG, "yaw_rad": math.pi / 2}
    assert inside_deck([-1., 1.8, .8], config)
    assert not inside_deck([0., .54, .8], config)


def test_native_encoder_detects_real_motion_and_uses_simulated_time():
    encoder = NativePoseVelocity(.2)
    for i in range(31):
        reading = encoder.update(i / 120, [0., .04 * i / 120, .02])
    assert reading["ready"]
    assert reading["velocity_xyz"] == pytest.approx([0., .04, 0.])
    for i in range(31, 65):
        reading = encoder.update(i / 120, [0., .01, .02])
    assert reading["velocity_xyz"] == pytest.approx([0., 0., 0.])
    with pytest.raises(ValueError, match="backwards"):
        encoder.update(.1, [0., .01, .02])


def test_native_encoder_cannot_claim_stationary_without_physics_history():
    encoder = NativePoseVelocity(.2)
    assert encoder.update(1., [0., 0., .02])["ready"] is False
    with pytest.raises(ValueError, match="without a physical tick"):
        encoder.update(1., [0., 0., .03])
