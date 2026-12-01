"""CPU controller boundary, footprint routing, timeouts, and causal terminal tests."""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest

from fede.eal.tiago_exchange_policy import TiagoPhasePolicy, astar_path, obstacle_contains

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def profile():
    return json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())


def actor_for(profile, xy=(0.0, 0.0), yaw=0.0):
    names = list(profile["joints"])
    joints = [
        float(np.clip(0.0, *(profile["joints"][name].get("control_limits") or [-5.0, 5.0])))
        for name in names
    ]
    return {
        "joint_names": names,
        "joint_positions": joints,
        "terminal_results": [],
        "odometry": {
            "position_xyz": [*xy, 0.0],
            "quaternion_xyzw": [0, 0, np.sin(yaw / 2), np.cos(yaw / 2)],
            "sensor_model": "ideal_native_base_odometry",
            "linear_velocity": [0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
        },
    }


def test_fractional_rigid_lift_matches_executed_robot_only_component(profile, tmp_path):
    import copy

    fixture = json.loads((ROOT / "tests/eal/fixtures/tiago_slot01_robot_partial_lift.json").read_text())
    actor = fixture["actor"]
    original_actor = copy.deepcopy(actor)
    phase = {**fixture["public_full_phase"], "rigid_target_fraction": .45}
    trace = tmp_path / "fraction.jsonl"
    policy = TiagoPhasePolicy(profile, {}, [phase], trace)
    joints = dict(zip(actor["joint_names"], actor["joint_positions"]))
    base = policy._base(actor)
    frames = policy.kinematics.frames(joints, base)
    policy._enter(actor, joints, base, {})
    expected = fixture["native_partial_phase"]
    # These exact targets/torso were executed in the original native bounded
    # first lift. They depend on encoders and the public full goal, not cargo.
    assert policy.state["targets"] == expected["targets"]
    assert policy.state["fractional_torso_target"] == expected["torso"]
    targets = policy.state["targets"]
    initial_span = frames["left_grasp"][:3, :3].T @ (
        frames["right_grasp"][:3, 3] - frames["left_grasp"][:3, 3]
    )
    final_span = np.asarray(targets["left"]["rotation"]).T @ (
        np.asarray(targets["right"]["position"]) - targets["left"]["position"]
    )
    assert np.allclose(final_span, initial_span, atol=1e-14)
    initial_relative_rotation = frames["left_grasp"][:3, :3].T @ frames["right_grasp"][:3, :3]
    assert np.allclose(np.asarray(targets["left"]["rotation"]).T @ targets["right"]["rotation"],
                       initial_relative_rotation, atol=1e-14)
    events = [json.loads(s) for s in trace.read_text().splitlines()]
    evidence = next(r for r in events if r["event"] == "fractional_proprioceptive_rigid_target")
    assert evidence["fraction"] == .45
    assert evidence["actual_start_grasps"]["left"] == frames["left_grasp"].tolist()
    assert evidence["public_full_targets"] == phase["targets"]
    assert evidence["effective_targets"] == expected["targets"]
    assert evidence["effective_torso_m"] == expected["torso"]
    assert evidence["cargo_truth_access"] is False
    assert actor == original_actor


def test_explicit_full_rigid_fraction_preserves_exact_legacy_commands(profile):
    import copy

    fixture = json.loads((ROOT / "tests/eal/fixtures/tiago_slot01_robot_partial_lift.json").read_text())
    legacy = copy.deepcopy(fixture["public_full_phase"])
    explicit = {**copy.deepcopy(legacy), "rigid_target_fraction": 1.0}
    actor = fixture["actor"]
    old = TiagoPhasePolicy(profile, {}, [legacy])
    new = TiagoPhasePolicy(profile, {}, [explicit])
    for _ in range(3):
        assert old(actor, {}) == new(actor, {})
        assert old.state["targets"] == new.state["targets"]
    assert "fractional_torso_target" not in new.state


@pytest.mark.parametrize("fraction", [0., -.01, 1.01, float("inf"), float("nan"), True, "0.45"])
def test_rigid_target_fraction_rejects_invalid_bounds(profile, fraction):
    phase = {"op": "bimanual_ik", "timeout_s": 5., "targets": {},
        "preserve_relative_grasps": True, "cartesian_path": True,
        "rigid_target_fraction": fraction}
    with pytest.raises(ValueError, match="rigid target fraction"):
        TiagoPhasePolicy(profile, {}, [phase])


@pytest.mark.parametrize("setting", [{"op": "hold"}, {"cartesian_path": False},
                                    {"preserve_relative_grasps": False}, {"torso": .40}])
def test_rigid_target_fraction_requires_rigid_path_and_source_torso(profile, setting):
    phase = {"op": "bimanual_ik", "timeout_s": 5., "targets": {},
        "preserve_relative_grasps": True, "cartesian_path": True,
        "rigid_target_fraction": .45, **setting}
    with pytest.raises(ValueError):
        TiagoPhasePolicy(profile, {}, [phase])


@pytest.mark.parametrize("slew", [.01, .05])
@pytest.mark.parametrize("forward_bias", [-.15, .15])
def test_gentle_rotation_slew_includes_first_motor_target_and_keeps_emergency_stop(
    profile, slew, forward_bias
):
    import copy

    original_profile = copy.deepcopy(profile)
    actor = actor_for(profile)
    actor["odometry"]["linear_velocity"] = [forward_bias, 0., 0.]
    original_actor = copy.deepcopy(actor)
    phase = {"op": "rotate", "yaw": np.pi / 2, "timeout_s": 150.,
        "turn_differential_rad_s": 4., "translation_compensation_gain": 1.5,
        "wheel_slew_per_action_rad_s": slew, "max_translation_m": .30}
    policy = TiagoPhasePolicy(profile, {}, [phase])
    previous = dict.fromkeys(profile["joint_groups"]["wheels"], 0.)
    for _ in range(100):
        command = policy(actor, {})
        for name, target in command["joint_velocities"].items():
            assert abs(target - previous[name]) <= slew + 1e-12
            assert abs(target) <= 5.
        previous = command["joint_velocities"]
    # The .30m safety limit is independent of target acceleration. A hazard
    # must brake immediately rather than slowly ramp an unsafe turn down.
    actor["odometry"]["position_xyz"][0] = .301
    stopped = policy(actor, {})
    assert all(value == 0. for value in stopped["joint_velocities"].values())
    assert policy.failure_reason == "rotation_translation_limit_exceeded"
    assert profile == original_profile
    actor["odometry"]["position_xyz"][0] = 0.
    assert actor == original_actor


@pytest.mark.parametrize("channel", ["wheel", "linear", "angular"])
def test_base_settle_requires_continuous_measured_motion_below_every_limit(profile, channel):
    actor = actor_for(profile)
    actor["joint_velocities"] = [0.] * len(actor["joint_names"])
    phase = {"op": "settle_base", "settle_duration_s": .2, "timeout_s": 2.}
    policy = TiagoPhasePolicy(profile, {}, [phase])
    for _ in range(3):
        command = policy(actor, {})
        assert all(v == 0. for v in command["joint_velocities"].values())
    if channel == "wheel":
        index = actor["joint_names"].index(profile["joint_groups"]["wheels"][0])
        actor["joint_velocities"][index] = .51
    elif channel == "linear":
        actor["odometry"]["linear_velocity"][1] = .021
    else:
        actor["odometry"]["angular_velocity"][2] = .031
    policy(actor, {})
    assert policy.state["settling_since"] is None
    actor["joint_velocities"] = [0.] * len(actor["joint_names"])
    actor["odometry"]["linear_velocity"] = [0., 0., 0.]
    actor["odometry"]["angular_velocity"] = [0., 0., 0.]
    for _ in range(4):
        policy(actor, {})
        assert policy.status == "running"
    stopped = policy(actor, {})
    assert policy.phase_index == 1
    assert all(v == 0. for v in stopped["joint_velocities"].values())


def test_base_settle_timeout_and_missing_velocity_fail_with_real_wheel_stop(profile):
    actor = actor_for(profile)
    actor["joint_velocities"] = [1.] * len(actor["joint_names"])
    policy = TiagoPhasePolicy(profile, {}, [{"op": "settle_base", "timeout_s": .25}])
    for _ in range(7):
        command = policy(actor, {})
        if command is not None:
            assert all(v == 0. for v in command["joint_velocities"].values())
    assert policy.status == "failed" and policy.failure_reason.startswith("phase_timeout:")
    del actor["joint_velocities"]
    missing = TiagoPhasePolicy(profile, {}, [{"op": "settle_base", "timeout_s": 1.}])
    stop = missing(actor, {})
    assert missing.status == "failed"
    assert all(v == 0. for v in stop["joint_velocities"].values())
    for field, value in [("wheel_speed_tolerance_rad_s", 2.),
        ("linear_speed_tolerance_m_s", .1), ("angular_speed_tolerance_rad_s", float("nan")),
        ("settle_duration_s", 0.)]:
        with pytest.raises(ValueError):
            TiagoPhasePolicy(profile, {}, [{"op": "settle_base", "timeout_s": 1., field: value}])


@pytest.mark.parametrize("error, accepted", [
    ((.009, -.004, .009), True), ((.0101, 0., 0.), False),
    ((0., -.0051, 0.), False), ((0., 0., .0101), False),
])
def test_public_base_pose_gate_checks_actual_actor_before_unsafe_recipe(
    profile, tmp_path, error, accepted
):
    import copy

    target, yaw = [-2.695, 1.595], 1.9607141907257488
    actor = actor_for(profile, xy=np.asarray(target) + error[:2], yaw=yaw + error[2])
    original = copy.deepcopy(actor)
    trace = tmp_path / "gate.jsonl"
    phases = [{"op": "base_pose_gate", "xy": target, "yaw": yaw,
        "position_bounds_xy_m": [.01, .005], "yaw_tolerance_rad": .01, "timeout_s": 1.},
        {"op": "joint_interpolate", "targets": {"head_2_joint": .4},
            "duration_s": 2., "timeout_s": 6.}]
    policy = TiagoPhasePolicy(profile, {}, phases, trace)
    command = policy(actor, {"world_fact": {"must_not_select_recipe": True}})
    assert actor == original
    assert all(value == 0. for value in command["joint_velocities"].values())
    # Passing the pose gate issues its own wheel stop before entering the arm
    # recipe; failing never advances to that recipe or fabricates clearance.
    assert policy.phase_index == int(accepted)
    event = next(json.loads(line) for line in trace.read_text().splitlines()
        if json.loads(line)["event"] == "public_base_pose_gate")
    assert event["accepted"] is accepted
    assert event["pose_source"] == "actor_odometry_only"
    assert event["cargo_truth_access"] is False
    assert event["physical_clearance_verified"] is False
    if not accepted:
        assert policy.status == "failed"
        assert "outside_validated_domain" in policy.failure_reason
        assert policy(actor, {}) is None


def test_public_base_pose_gate_wraps_yaw_and_rejects_invalid_bounds(profile):
    actor = actor_for(profile, xy=(0., 0.), yaw=-np.pi + .001)
    phase = {"op": "base_pose_gate", "xy": [0., 0.], "yaw": np.pi - .001,
        "position_bounds_xy_m": [.01, .005], "yaw_tolerance_rad": .01, "timeout_s": 1.}
    policy = TiagoPhasePolicy(profile, {}, [phase])
    policy(actor, {})
    assert policy.phase_index == 1
    for bounds in ([0., .005], [.01, -.005], [.11, .005], [.01], [float("nan"), .005]):
        with pytest.raises(ValueError):
            TiagoPhasePolicy(profile, {}, [{**phase, "position_bounds_xy_m": bounds}])


@pytest.mark.parametrize("bias, slip", [(-.02, -.04), (-.02, .04), (.04, -.04), (.04, .04)])
@pytest.mark.parametrize("stroke", [.10, .125, .30])
def test_precision_parking_converges_with_bias_inertia_and_source_velocity_bounds(profile, bias, slip, stroke):
    """Synthetic rolling/slip model; native parking remains a separate gate."""
    controller = TiagoPhasePolicy(profile, {}, [{"op": "precision_park",
        "xy": [0., 0.], "yaw": .8, "position_bounds_xy_m": [.004, .003],
        "yaw_tolerance_rad": .006, "carry_radius_m": .62, "timeout_s": 150.,
        "max_parking_cycles": 4, "parking_stroke_m": stroke,
        "wheel_slew_per_action_rad_s": None}])
    xy, yaw, velocity, omega = np.array([-.07, .04]), 1.3, 0., 0.
    for index in range(3003):
        actor = actor_for(profile, xy=xy, yaw=yaw)
        actor["sim_time"] = index * controller.dt
        actor["odometry"]["linear_velocity"] = [
            velocity * np.cos(yaw) - slip * omega * np.sin(yaw),
            velocity * np.sin(yaw) + slip * omega * np.cos(yaw), 0.]
        actor["odometry"]["angular_velocity"] = [0., 0., omega]
        command = controller(actor, {"world_fact": "never a controller input"})
        if command is None:
            break
        left = command["joint_velocities"]["wheel_front_left_joint"]
        right = command["joint_velocities"]["wheel_front_right_joint"]
        assert max(abs(left), abs(right)) <= 5.
        common, turn = (left + right) / 2, (right - left) / 2
        velocity += (.0762 * common + (bias if abs(turn) > .1 else 0.) - velocity) * (
            1 - np.exp(-controller.dt / .3))
        omega += (.03 * turn - omega) * (1 - np.exp(-controller.dt / .2))
        yaw += omega * controller.dt
        xy += np.array([np.cos(yaw), np.sin(yaw)]) * velocity * controller.dt
        xy += np.array([-np.sin(yaw), np.cos(yaw)]) * slip * omega * controller.dt
    assert controller.status == "complete", controller.failure_reason
    assert np.all(np.abs(xy) < [.004, .003])
    assert abs(yaw - .8) < .006


@pytest.mark.parametrize("stroke", [.10, .125])
def test_short_precision_parking_reverses_at_selected_stroke_and_retains_pose_gate(profile, stroke):
    phase = {"op": "precision_park", "xy": [0., 0.], "yaw": 0.,
        "position_bounds_xy_m": [.004, .003], "yaw_tolerance_rad": .006,
        "parking_stroke_m": stroke, "timeout_s": 20.,
        "wheel_slew_per_action_rad_s": None}
    controller = TiagoPhasePolicy(profile, {}, [phase])
    command = controller(actor_for(profile, xy=(-.02, 0.)), {})
    assert controller.state["mode"] == "reverse"
    assert command["joint_velocities"]["wheel_front_left_joint"] < 0.
    command = controller(actor_for(profile, xy=(-stroke, 0.)), {})
    assert controller.state["mode"] == "forward"
    assert controller.state["cycles"] == 1
    assert command["joint_velocities"]["wheel_front_left_joint"] > 0.
    # Reaching the target position with an invalid heading must still correct;
    # a shorter stroke does not relax the independent final pose contract.
    controller(actor_for(profile, yaw=.02), {})
    assert controller.status != "complete"
    assert controller.state["settling_since"] is None
    for bad in [.099, .401, float("nan"), True]:
        with pytest.raises(ValueError, match="parking stroke"):
            TiagoPhasePolicy(profile, {}, [{**phase, "parking_stroke_m": bad}])


def test_precision_parking_fails_closed_on_actual_fixture_and_finite_timeout(profile):
    phase = {"op": "precision_park", "xy": [0., 0.], "yaw": 0.,
        "position_bounds_xy_m": [.004, .003], "timeout_s": 1.}
    layout = {"obstacles": [{"id": "solid", "center_xyz": [1., 0., 1.],
        "dimensions_xyz": [.1, .1, 2.]}]}
    controller = TiagoPhasePolicy(profile, layout, [phase])
    controller(actor_for(profile), {})
    command = controller(actor_for(profile, xy=(1., 0.)), {})
    assert controller.status == "failed"
    assert "actual_footprint_intersects_fixture" in controller.failure_reason
    assert all(value == 0. for value in command["joint_velocities"].values())
    stuck = TiagoPhasePolicy(profile, {}, [phase])
    for _ in range(25):
        command = stuck(actor_for(profile, xy=(.02, .02), yaw=.3), {})
        if stuck.status == "failed":
            break
    assert stuck.failure_reason == "phase_timeout:precision_park"
    assert all(value == 0. for value in command["joint_velocities"].values())


def test_tilt_planner_receives_only_actor_and_inserts_bounded_phases(profile, monkeypatch, tmp_path):
    import copy

    import fede.eal.tote_spill as spill

    actor = actor_for(profile)
    original = copy.deepcopy(actor)
    calls = []

    def build(observation, source_profile, **settings):
        calls.append((observation, source_profile, settings))
        return [{"op": "hold", "name": "actual_fk_child", "duration_s": .1,
            "timeout_s": 1.0}], {"cargo_truth_access": False}

    monkeypatch.setattr(spill, "build_tilt_phases", build)
    trace = tmp_path / "tilt.jsonl"
    policy = TiagoPhasePolicy(profile, {}, [{"op": "tilt_tote", "timeout_s": 2}], trace)
    command = policy(actor, {"world_fact": "must_not_reach_planner"})
    assert actor == original and calls[0][0] is actor and calls[0][1] == profile
    assert calls[0][2]["angle_degrees"] == 35. and calls[0][2]["duration_s"] == 12.
    assert policy.phases[1]["name"] == "actual_fk_child"
    assert all(value == 0. for value in command["joint_velocities"].values())
    event = next(json.loads(line) for line in trace.read_text().splitlines()
        if json.loads(line)["event"] == "actor_fk_tilt_planned")
    assert event["cargo_truth_access"] is False and event["native_spill_verified"] is False


def test_public_corridor_turn_compensates_measured_lateral_slip_with_wheels_only(profile, tmp_path):
    import copy

    phase = {"op": "rotate", "yaw": .3, "timeout_s": 10.,
        "translation_reference_xy": [0., 0.], "translation_normal_xy": [0., 1.],
        "translation_position_gain": 2., "max_translation_correction_m_s": .04}
    actor = actor_for(profile, xy=(0., .01), yaw=.7)
    actor["odometry"]["linear_velocity"] = [-.003 * np.sin(.7), .003 * np.cos(.7), 0.]
    original = copy.deepcopy(actor)
    controller = TiagoPhasePolicy(profile, {"trace_every_steps": 1}, [phase], tmp_path / "corridor.jsonl")
    command = controller(actor, {})
    assert actor == original
    wheels = command["joint_velocities"]
    assert (wheels["wheel_front_left_joint"] + wheels["wheel_front_right_joint"]) / 2 < 0.
    assert set(command) == {"hold_ticks", "joint_positions", "joint_velocities"}
    assert all(abs(value) <= 5. for value in wheels.values())
    events = [json.loads(line) for line in (tmp_path / "corridor.jsonl").read_text().splitlines()]
    event = next(e for e in events if e["event"] == "phase_progress")
    assert event["corridor_normal_error_m"] == pytest.approx(.01)
    assert event["desired_body_forward_velocity_m_s"] < 0.


def test_invalid_public_corridor_correction_stops_source_wheels(profile):
    phase = {"op": "rotate", "yaw": .5, "timeout_s": 2.,
        "translation_reference_xy": [0., 0.], "translation_normal_xy": [0., 0.]}
    controller = TiagoPhasePolicy(profile, {}, [phase])
    command = controller(actor_for(profile), {})
    assert controller.status == "failed" and "nonzero" in controller.failure_reason
    assert all(value == 0. for value in command["joint_velocities"].values())


@pytest.mark.parametrize("angle,duration", [(36., 12.), (35., 1.), (float("nan"), 12.)])
def test_tilt_rejects_unbounded_motion_before_planning(profile, monkeypatch, angle, duration):
    import fede.eal.tote_spill as spill

    monkeypatch.setattr(spill, "build_tilt_phases", lambda *args, **kwargs: pytest.fail("invalid plan"))
    policy = TiagoPhasePolicy(profile, {}, [{"op": "tilt_tote", "angle_degrees": angle,
        "duration_s": duration, "timeout_s": 2.}])
    command = policy(actor_for(profile), {})
    assert policy.status == "failed" and all(v == 0. for v in command["joint_velocities"].values())


def test_astar_routes_loaded_footprint_around_rotated_public_obstacle():
    nav = {
        "bounds_xy": [[-4, -3], [4, 3]],
        "obstacles": [
            {
                "id": "rack",
                "center_xyz": [0, 0, 1],
                "dimensions_xyz": [1, 1.6, 2],
                "yaw_degrees": 25,
            }
        ],
    }
    route = astar_path([-3, 0], [3, 0], nav, radius=0.65)
    assert len(route) > 2
    for a, b in pairwise(route):
        for p in np.linspace(a, b, 101):
            assert not obstacle_contains(p, nav["obstacles"][0], 0.65)


def test_astar_rejects_carry_footprint_that_cannot_pass_corridor():
    nav = {
        "bounds_xy": [[-3, -3], [3, 3]],
        "obstacles": [
            {"id": "upper", "center_xyz": [0, 1.8, 1], "dimensions_xyz": [1, 2.4, 2]},
            {"id": "lower", "center_xyz": [0, -1.8, 1], "dimensions_xyz": [1, 2.4, 2]},
        ],
    }
    assert astar_path([-2, 0], [2, 0], nav, radius=0.35)
    with pytest.raises(ValueError, match="no collision-free"):
        astar_path([-2, 0], [2, 0], nav, radius=0.65)


def test_navigation_skid_steer_source_limits_and_stop_on_convergence(profile):
    policy = TiagoPhasePolicy(
        profile,
        {"bounds_xy": [[-4, -4], [4, 4]]},
        [{"op": "navigate", "xy": [0, 1], "yaw": 0.0, "timeout_s": 30}],
    )
    actor = actor_for(profile)
    command = policy(actor, {})
    velocities = command["joint_velocities"]
    assert all(-5 <= v <= 5 for v in velocities.values())
    assert velocities["wheel_front_left_joint"] == velocities["wheel_rear_left_joint"] <= -3.7
    assert velocities["wheel_front_right_joint"] == velocities["wheel_rear_right_joint"] >= 3.7
    actor = actor_for(profile, xy=(0, 1))
    stopped = policy(actor, {})
    assert all(v == 0 for v in stopped["joint_velocities"].values())
    assert policy.status == "complete" and policy(actor, {}) is None


def test_navigation_converges_with_empirical_slow_skid_turning(profile):
    policy = TiagoPhasePolicy(
        profile,
        {"bounds_xy": [[-4, -4], [4, 4]]},
        [{"op": "navigate", "xy": [1, 1], "yaw": -0.4, "timeout_s": 100}],
    )
    xy = np.zeros(2)
    yaw = -1.0
    for _ in range(2002):
        command = policy(actor_for(profile, xy=xy, yaw=yaw), {})
        if command is None:
            break
        wheels = command["joint_velocities"]
        left, right = wheels["wheel_front_left_joint"], wheels["wheel_front_right_joint"]
        speed = (left + right) / 2 * profile["base"]["wheel_radius_m"]
        # Calibrated native turning is far slower than ideal differential drive.
        differential = (right - left) / 2
        angular = differential * 0.03 if abs(differential) >= 3.7 else 0.0
        yaw += angular * policy.dt
        xy += np.array([np.cos(yaw), np.sin(yaw)]) * speed * policy.dt
    assert policy.status == "complete", policy.failure_reason
    assert np.linalg.norm(xy - [1, 1]) < 0.035
    assert abs(yaw + 0.4) < 0.03


def test_reverse_docking_preserves_facing_and_only_drives_wheels_backwards(profile):
    policy = TiagoPhasePolicy(
        profile,
        {"bounds_xy": [[-4, -4], [4, 4]]},
        [{"op": "navigate", "xy": [-0.2, 0.0], "yaw": 0.0, "reverse": True, "timeout_s": 10.0}],
    )
    command = policy(actor_for(profile), {})
    values = list(command["joint_velocities"].values())
    assert max(values) < 0 and len(set(values)) == 1


def test_timeout_records_failure_and_last_native_action_stops_wheels(profile, tmp_path):
    trace = tmp_path / "trace.jsonl"
    policy = TiagoPhasePolicy(
        profile,
        {"bounds_xy": [[-4, -4], [4, 4]]},
        [{"op": "navigate", "xy": [2, 0], "timeout_s": 0.1}],
        trace,
    )
    actor = actor_for(profile)
    assert any(policy(actor, {})["joint_velocities"].values())
    policy(actor, {})
    final = policy(actor, {})
    assert policy.status == "failed" and all(v == 0 for v in final["joint_velocities"].values())
    assert policy(actor, {}) is None
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert events[-1]["event"] == "policy_failed" and events[-1]["control_step"] == 2
    assert events[-1]["actor_time_s"] == pytest.approx(0.1)


def test_confirm_only_uses_actor_returned_accepted_matching_scan(profile):
    phase = {
        "op": "confirm",
        "timeout_s": 2,
        "transaction_id": "txn",
        "new_bin_id": "spare",
        "scan_receipt_id": "fabricated",
    }
    actor = actor_for(profile)
    rejected = TiagoPhasePolicy(profile, {}, [phase])
    assert "terminal" not in rejected(actor, {}) and rejected.status == "failed"
    actor["terminal_results"] = [
        {
            "type": "scan",
            "accepted": True,
            "transaction_id": "txn",
            "new_bin_id": "spare",
            "receipt_id": "actual_scan",
        }
    ]
    phase.pop("scan_receipt_id")
    policy = TiagoPhasePolicy(profile, {}, [phase])
    command = policy(actor, {})
    assert command["terminal"]["scan_receipt_id"] == "actual_scan"
    actor["terminal_results"].append(
        {
            "type": "confirm",
            "accepted": True,
            "transaction_id": "txn",
            "new_bin_id": "spare",
            "receipt_id": "actual_confirm",
        }
    )
    assert "terminal" not in policy(actor, {}) and policy.status == "complete"


def test_joint_integral_compensates_lag_and_is_bounded_in_source_units(profile):
    phase = {
        "op": "joint_interpolate",
        "targets": {"arm_left_2_joint": 0.5, "torso_lift_joint": 0.2},
        "duration_s": 0,
        "timeout_s": 30,
        "integral_gain": 5.0,
    }
    actor = actor_for(profile)
    policy = TiagoPhasePolicy(profile, {}, [phase])
    for _ in range(30):
        command = policy(actor, {})
    assert policy.integral["arm_left_2_joint"] == pytest.approx(0.15)
    assert policy.integral["torso_lift_joint"] == pytest.approx(0.012)
    assert command["joint_positions"]["arm_left_2_joint"] == pytest.approx(0.65)
    assert command["joint_positions"]["torso_lift_joint"] == pytest.approx(0.212)
    assert policy.status == "running"


def test_ik_uses_source_fk_and_actor_joints_without_body_truth(profile):
    from fede.eal.tiago_kinematics import TiagoKinematics

    model = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    actor = actor_for(profile)
    joints = dict(zip(actor["joint_names"], actor["joint_positions"]))
    frames = model.frames(joints)
    targets = {
        side: {
            "position": frames[side + "_grasp"][:3, 3].tolist(),
            "rotation": frames[side + "_grasp"][:3, :3].tolist(),
        }
        for side in ("left", "right")
    }
    actor["world_fact"] = object()  # Deliberately unusable privileged payload.
    policy = TiagoPhasePolicy(
        profile, {}, [{"op": "bimanual_ik", "targets": targets, "duration_s": 0, "timeout_s": 2}]
    )
    final = policy(actor, {})
    assert policy.status == "complete" and all(v == 0 for v in final["joint_velocities"].values())


def test_cartesian_carry_preserves_two_grasp_offsets_during_extension(profile):
    """Joint interpolation can arc the two handle contacts apart; FK must track
    a shared straight translation throughout the commanded carry segment.
    """
    from fede.eal.tiago_kinematics import TiagoKinematics

    model = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    actor = actor_for(profile)
    joints = dict(zip(actor["joint_names"], actor["joint_positions"]))
    joints["torso_lift_joint"] = 0.3465
    for side in ("left", "right"):
        joints.update(
            zip(profile["joint_groups"][side + "_arm"], [0.07, -0.8, 0.88, 1.4, 0.99, -0.5, 1.47])
        )
    frames = model.frames(joints)
    shift = np.array([0.10, 0.0, 0.0])
    targets = {
        side: {
            "position": (frames[side + "_grasp"][:3, 3] + shift).tolist(),
            "rotation": frames[side + "_grasp"][:3, :3].tolist(),
        }
        for side in ("left", "right")
    }
    phase = {
        "op": "bimanual_ik",
        "timeout_s": 8.0,
        "duration_s": 4.0,
        "targets": targets,
        "torso": 0.3465,
        "cartesian_path": True,
        "retain_ik_branch": True,
        "resolve_every_steps": 2,
        "integral_compensation": False,
        "position_tolerance_m": 0.001,
        "rotation_tolerance_rad": 0.002,
    }
    controller = TiagoPhasePolicy(profile, {}, [phase])
    initial_difference = frames["left_grasp"][:3, 3] - frames["right_grasp"][:3, 3]
    max_distortion = 0.0
    for step in range(162):
        actor["joint_positions"] = [joints[n] for n in actor["joint_names"]]
        command = controller(actor, {})
        if command is None:
            break
        if step == 0:
            assert max(abs(v - joints[n]) for n, v in command["joint_positions"].items()) < 0.001
        joints.update(command["joint_positions"])
        now = model.frames(joints)
        difference = now["left_grasp"][:3, 3] - now["right_grasp"][:3, 3]
        max_distortion = max(max_distortion, np.linalg.norm(difference - initial_difference))
    assert controller.status == "complete", controller.failure_reason
    assert max_distortion < 0.001
    assert (
        max(np.linalg.norm(now[s + "_grasp"][:3, 3] - targets[s]["position"]) for s in targets)
        < 0.001
    )


@pytest.mark.parametrize("include_yaw", [False, True])
def test_position_only_navigation_does_not_start_final_rotation(profile, include_yaw):
    phase = {"op": "navigate", "xy": [0.0, 1.0], "timeout_s": 3.0}
    if include_yaw:
        phase.update(yaw=1.5, require_final_yaw=False)
    policy = TiagoPhasePolicy(profile, {"bounds_xy": [[-4, -4], [4, 4]]}, [phase])
    stop = policy(actor_for(profile, xy=(0.0, 1.0), yaw=-1.0), {})
    assert policy.status == "complete"
    assert all(value == 0.0 for value in stop["joint_velocities"].values())


def test_phase_boundary_and_failure_stop_bypass_wheel_slew(profile):
    phases = [
        {"op": "navigate", "xy": [1.0, 0.0], "timeout_s": 10.0},
        {"op": "hold", "duration_s": 0.5, "timeout_s": 1.0},
    ]
    policy = TiagoPhasePolicy(profile, {"wheel_slew_per_action_rad_s": 0.1}, phases)
    for _ in range(10):
        moving = policy(actor_for(profile), {})
    assert max(moving["joint_velocities"].values()) > 0.9
    boundary = policy(actor_for(profile, xy=(1.0, 0.0)), {})
    assert policy.phase_index == 1
    assert all(value == 0.0 for value in boundary["joint_velocities"].values())
    assert all(
        value == 0.0
        for value in policy(actor_for(profile, xy=(1.0, 0.0)), {})["joint_velocities"].values()
    )


def test_rotate_compensates_measured_forward_bias_with_inertia_and_source_bounds(profile, tmp_path):
    trace = tmp_path / "rotate.jsonl"
    policy = TiagoPhasePolicy(
        profile,
        {},
        [
            {
                "op": "rotate",
                "yaw": 0.8,
                "timeout_s": 30.0,
                "max_translation_m": 0.30,
                "turn_differential_rad_s": 4.0,
                "translation_compensation_gain": 1.5,
            }
        ],
        trace,
    )
    xy, yaw, velocity, omega = np.zeros(2), 0.0, 0.0, 0.0
    all_speeds, max_trim = [], 0.0
    for index in range(602):
        actor = actor_for(profile, xy=xy, yaw=yaw)
        actor["sim_time"] = index * policy.dt
        actor["odometry"]["linear_velocity"] = [
            velocity * np.cos(yaw) + 0.04 * omega * np.sin(yaw),
            velocity * np.sin(yaw) - 0.04 * omega * np.cos(yaw),
            0.0,
        ]
        actor["odometry"]["angular_velocity"] = [0.0, 0.0, omega]
        actor["world_fact"] = object()
        command = policy(actor, {})
        if command is None:
            break
        left = command["joint_velocities"]["wheel_front_left_joint"]
        right = command["joint_velocities"]["wheel_front_right_joint"]
        all_speeds.extend(command["joint_velocities"].values())
        common, differential = (left + right) / 2, (right - left) / 2
        bias = 0.04 if abs(differential) > 0.1 else 0.0
        velocity += (0.0762 * common + bias - velocity) * (1.0 - np.exp(-policy.dt / 0.3))
        omega += (0.03 * differential - omega) * (1.0 - np.exp(-policy.dt / 0.2))
        yaw += omega * policy.dt
        xy += np.array([np.cos(yaw), np.sin(yaw)]) * velocity * policy.dt
        xy += np.array([-np.sin(yaw), np.cos(yaw)]) * (-0.04 * omega) * policy.dt
        max_trim = max(max_trim, abs(policy.turn_trim))
    assert policy.status == "complete", policy.failure_reason
    assert max(abs(value) for value in all_speeds) <= 5.0
    assert 0.0 < max_trim <= 1.0
    assert np.linalg.norm(xy) < 0.10
    assert abs(yaw - 0.8) < 0.03
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    complete = next(r for r in rows if r["event"] == "phase_complete")
    assert complete["translation_drift_m"] > 0.01
    assert policy.turn_trim == 0.0


def test_rotate_fails_when_actual_translation_exceeds_explicit_limit(profile):
    policy = TiagoPhasePolicy(
        profile,
        {"wheel_slew_per_action_rad_s": 0.2},
        [{"op": "rotate", "yaw": 1.0, "timeout_s": 10.0, "max_translation_m": 0.30}],
    )
    policy(actor_for(profile), {})
    stop = policy(actor_for(profile, xy=(0.31, 0.0)), {})
    assert (
        policy.status == "failed" and policy.failure_reason == "rotation_translation_limit_exceeded"
    )
    assert all(value == 0.0 for value in stop["joint_velocities"].values())
    assert policy(actor_for(profile), {}) is None


def test_rotation_checks_actual_public_footprint_before_reaching_drift_limit(profile):
    navigation = {"bounds_xy": [[-3, -3], [3, 3]], "obstacles": [
        {"id": "pallet", "center_xyz": [1.1, 0., .1], "dimensions_xyz": [.6, 1., .2]},
    ]}
    policy = TiagoPhasePolicy(profile, {"navigation": navigation}, [
        {"op": "rotate", "yaw": 1., "timeout_s": 30., "max_translation_m": .30,
            "footprint_radius_m": .62},
    ])
    policy(actor_for(profile), {})
    assert policy.status == "running"
    stop = policy(actor_for(profile, xy=(.18, 0.)), {})
    assert policy.status == "failed"
    assert policy.failure_reason == "rotation_actual_footprint_intersects_public_layout"
    assert all(value == 0. for value in stop["joint_velocities"].values())


@pytest.mark.parametrize('operation', ['rotate', 'navigate'])
@pytest.mark.parametrize('requested', [4., 5.])
@pytest.mark.parametrize('bias', [-.08, 0., .08])
def test_turn_authority_reserves_only_actual_trim_and_keeps_source_wheel_bounds(profile, operation, requested, bias):
    phase = {'op': operation, 'timeout_s': 30., 'translation_compensation_gain': 1.5}
    if operation == 'rotate':
        phase.update(yaw=1.5, turn_differential_rad_s=requested)
    else:
        phase.update(xy=[0., 2.], max_turn_differential_rad_s=requested)
    policy = TiagoPhasePolicy(profile, {}, [phase])
    actor = actor_for(profile)
    actor['odometry']['linear_velocity'] = [bias, 0., 0.]
    for index in range(8):
        actor['sim_time'] = index * policy.dt
        command = policy(actor, {})
        wheels = command['joint_velocities']
        left, right = wheels['wheel_front_left_joint'], wheels['wheel_front_right_joint']
        expected = min(requested, 5.-abs(policy.turn_trim))
        assert (right-left)/2 == pytest.approx(expected)
        assert (right+left)/2 == pytest.approx(policy.turn_trim)
        assert all(-5. <= value <= 5. for value in wheels.values())
        if requested == 4.:
            # The previous fixed 1rad/s reserve yielded these same source
            # targets for every legacy request of 4 while |trim| <= 1.
            assert left == pytest.approx(policy.turn_trim-4.)
            assert right == pytest.approx(policy.turn_trim+4.)
    if requested == 5. and bias == 0.:
        assert left == -5. and right == 5.


def test_navigation_turn_compensates_bias_and_clears_trim_for_forward_motion(profile):
    displacements = {}
    for gain in (0.0, 1.5):
        controller = TiagoPhasePolicy(
            profile,
            {},
            [
                {
                    "op": "navigate",
                    "xy": [0.0, 2.0],
                    "timeout_s": 30.0,
                    "translation_compensation_gain": gain,
                    "max_turn_differential_rad_s": 4.0,
                }
            ],
        )
        xy, yaw, velocity = np.zeros(2), 0.0, 0.0
        speeds = []
        for _ in range(80):
            actor = actor_for(profile, xy=xy, yaw=yaw)
            actor["odometry"]["linear_velocity"] = [
                velocity * np.cos(yaw),
                velocity * np.sin(yaw),
                0.0,
            ]
            command = controller(actor, {})
            left = command["joint_velocities"]["wheel_front_left_joint"]
            right = command["joint_velocities"]["wheel_front_right_joint"]
            speeds.extend(command["joint_velocities"].values())
            common, differential = (left + right) / 2, (right - left) / 2
            velocity += (0.0762 * common + 0.04 - velocity) * (1.0 - np.exp(-controller.dt / 0.3))
            yaw += 0.03 * differential * controller.dt
            xy += np.array([np.cos(yaw), np.sin(yaw)]) * velocity * controller.dt
        assert max(abs(value) for value in speeds) <= 5.0
        displacements[gain] = np.linalg.norm(xy)
        if gain:
            assert 0.0 < abs(controller.turn_trim) <= 1.0
            forward = controller(actor_for(profile, xy=(0.0, 0.0), yaw=np.pi / 2), {})
            assert sum(forward["joint_velocities"].values()) > 0.0
            assert controller.turn_trim == 0.0
    assert displacements[1.5] < 0.06
    assert displacements[0.0] > 0.14


def test_linear_dock_stops_along_line_with_explicit_bounded_lateral_error(profile, tmp_path):
    trace = tmp_path / "linear.jsonl"
    controller = TiagoPhasePolicy(
        profile,
        {},
        [{"op": "navigate", "xy": [0, 0.45], "linear_dock": True, "timeout_s": 30}],
        trace,
    )
    controller(actor_for(profile, yaw=np.pi / 2), {})
    command = controller(actor_for(profile, xy=(0.04, 0.43), yaw=np.pi / 2), {})
    assert controller.status == "complete"
    assert all(v == 0.0 for v in command["joint_velocities"].values())
    complete = next(
        r
        for r in (json.loads(s) for s in trace.read_text().splitlines())
        if r["event"] == "phase_complete"
    )
    assert complete["actual_endpoint_distance_m"] > 0.025
    assert abs(complete["cross_track_error_m"]) == pytest.approx(0.04)
    assert complete["convergence_rule"] == "along_track_stop_with_bounded_cross_track_error"


def test_linear_dock_has_no_pure_pursuit_orbit_with_inertia_and_turn_bias(profile):
    controller = TiagoPhasePolicy(
        profile,
        {},
        [
            {
                "op": "navigate",
                "xy": [0.05, 0.45],
                "linear_dock": True,
                "max_forward_wheel_rad_s": 0.65,
                "yaw_tolerance_rad": 0.08,
                "timeout_s": 40,
            }
        ],
    )
    xy, yaw, velocity, omega = np.zeros(2), np.pi / 2, 0.0, 0.0
    for _ in range(802):
        actor = actor_for(profile, xy=xy, yaw=yaw)
        actor["odometry"]["linear_velocity"] = [
            velocity * np.cos(yaw),
            velocity * np.sin(yaw),
            0.0,
        ]
        command = controller(actor, {})
        if command is None:
            break
        left = command["joint_velocities"]["wheel_front_left_joint"]
        right = command["joint_velocities"]["wheel_front_right_joint"]
        assert max(abs(left), abs(right)) <= 5.0
        common, differential = (left + right) / 2, (right - left) / 2
        bias = 0.04 if abs(differential) > 0.1 else 0.0
        velocity += (0.0762 * common + bias - velocity) * (1.0 - np.exp(-controller.dt / 0.3))
        omega += (0.03 * differential - omega) * (1.0 - np.exp(-controller.dt / 0.2))
        yaw += omega * controller.dt
        xy += np.array([np.cos(yaw), np.sin(yaw)]) * velocity * controller.dt
    assert controller.status == "complete", controller.failure_reason
    assert np.linalg.norm(xy - [0.05, 0.45]) < 0.06
    assert abs(yaw - np.pi / 2) < 0.4


def test_linear_dock_fails_on_cross_track_excursion_and_does_not_route_around_fixture(profile):
    phase = {"op": "navigate", "xy": [0, 0.45], "linear_dock": True, "timeout_s": 30}
    controller = TiagoPhasePolicy(profile, {}, [phase])
    controller(actor_for(profile, yaw=np.pi / 2), {})
    command = controller(actor_for(profile, xy=(0.051, 0.2), yaw=np.pi / 2), {})
    assert controller.failure_reason == "linear_dock_cross_track_limit_exceeded"
    assert all(v == 0.0 for v in command["joint_velocities"].values())


def test_closed_guides_use_equal_wheels_and_retain_actual_line_and_cross_guard(profile):
    phase = {"op": "navigate", "xy": [0., .2], "linear_dock": True,
        "hold_entry_heading": True, "closed_guides_straight": True,
        "carry_radius_m": .42, "max_linear_distance_m": .25,
        "max_entry_heading_projection_m": .03, "max_cross_track_error_m": .015,
        "max_forward_wheel_rad_s": .5, "wheel_slew_per_action_rad_s": .03,
        "yaw_tolerance_rad": .01, "timeout_s": 45.}
    controller = TiagoPhasePolicy(profile, {}, [phase])
    actor = actor_for(profile, yaw=np.pi/2)
    actor["elevation_stations"] = {"shelf_lift": {"guide_mode": "closed", "guides_ready": True}}
    first = controller(actor, {})
    assert set(first["joint_velocities"].values()) == {.03}
    origin = controller.state["line_origin"].copy()
    actor["odometry"]["position_xyz"][:2] = [-.01, .04]
    second = controller(actor, {})
    assert set(second["joint_velocities"].values()) == {.06}
    assert np.array_equal(controller.state["line_origin"], origin)
    actor["odometry"]["position_xyz"][:2] = [-.0151, .05]
    stopped = controller(actor, {})
    assert controller.failure_reason == "linear_dock_cross_track_limit_exceeded"
    assert set(stopped["joint_velocities"].values()) == {0.}


@pytest.mark.parametrize("machine", [{}, {"guide_mode": "open", "guides_ready": False},
    {"guide_mode": "closed", "guides_ready": False}])
def test_closed_guides_straight_requires_actual_machine_contact_ready(profile, machine):
    phase = {"op": "navigate", "xy": [0., .2], "linear_dock": True,
        "hold_entry_heading": True, "closed_guides_straight": True, "timeout_s": 45.}
    actor = actor_for(profile, yaw=np.pi/2)
    actor["elevation_stations"] = {"shelf_lift": machine}
    policy = TiagoPhasePolicy(profile, {}, [phase])
    command = policy(actor, {})
    assert policy.failure_reason == "native_closed_guides_required_for_straight_motion"
    assert set(command["joint_velocities"].values()) == {0.}


@pytest.mark.parametrize("changed", [{"op": "hold"}, {"linear_dock": False},
    {"hold_entry_heading": False}, {"closed_guides_straight": 1}])
def test_closed_guides_mode_is_limited_to_actual_entry_linear_motion(profile, changed):
    phase = {"op": "navigate", "xy": [0., .2], "linear_dock": True,
        "hold_entry_heading": True, "closed_guides_straight": True, "timeout_s": 45., **changed}
    with pytest.raises(ValueError, match="closed guide straight motion"):
        TiagoPhasePolicy(profile, {}, [phase])


@pytest.mark.parametrize("yaw_error,start_x,projection_limit", [
    (.07, 0., .05), (.10090455, -.01185, .10),
])
def test_short_reverse_retains_entry_bearing_and_departs_without_forward_turn_bias(
    profile, yaw_error, start_x, projection_limit,
):
    phase = {
        "op": "navigate", "xy": [0, -0.45], "linear_dock": True,
        "reverse": True, "hold_entry_heading": True,
        "max_forward_wheel_rad_s": 1.0, "grid_resolution_m": .01, "timeout_s": 30,
        "max_entry_heading_projection_m": projection_limit,
    }
    controller = TiagoPhasePolicy(
        profile,
        {"obstacles": [{"id": "table", "center_xyz": [0, .54, 1],
                        "dimensions_xyz": [4, .20, 2]}]},
        [phase],
    )
    xy, yaw, velocity = np.array([start_x, 0.]), np.pi / 2 - yaw_error, 0.0
    maximum_advance = 0.0
    for _ in range(602):
        actor = actor_for(profile, xy=xy, yaw=yaw)
        actor["odometry"]["linear_velocity"] = [velocity * np.cos(yaw), velocity * np.sin(yaw), 0.]
        command = controller(actor, {})
        if command is None:
            break
        left = command["joint_velocities"]["wheel_front_left_joint"]
        right = command["joint_velocities"]["wheel_front_right_joint"]
        # The turn-induced positive rolling bias from the native regression is
        # absent because departure never requests an initial yaw correction.
        assert left == right and left <= 0
        bias = .04 if abs(right - left) > .1 else 0.
        velocity += (.0762 * left + bias - velocity) * (1 - np.exp(-controller.dt / .3))
        xy += np.array([np.cos(yaw), np.sin(yaw)]) * velocity * controller.dt
        maximum_advance = max(maximum_advance, xy[1])
    assert controller.status == "complete", controller.failure_reason
    assert maximum_advance == 0
    assert np.linalg.norm(xy - [0, -.45]) < projection_limit


def test_entry_heading_departure_rejects_an_unbounded_projected_endpoint(profile):
    controller = TiagoPhasePolicy(profile, {}, [{
        "op": "navigate", "xy": [0, -.45], "linear_dock": True,
        "reverse": True, "hold_entry_heading": True, "timeout_s": 30,
    }])
    command = controller(actor_for(profile, yaw=np.pi / 2 - .4), {})
    assert controller.status == "failed" and "bounded departure corridor" in controller.failure_reason
    assert all(v == 0 for v in command["joint_velocities"].values())


def test_early_dock_stop_uses_actual_entry_heading_and_retains_collision_check(profile, tmp_path):
    actor = actor_for(profile, xy=(.01, 0.), yaw=np.pi / 2 - .01)
    phase = {"op": "navigate", "xy": [0., .5], "linear_dock": True,
        "hold_entry_heading": True, "stop_before_target_m": .012, "timeout_s": 30.}
    trace = tmp_path / "early.jsonl"
    policy = TiagoPhasePolicy(profile, {}, [phase], trace)
    policy(actor, {})
    direction = np.array([np.cos(np.pi / 2 - .01), np.sin(np.pi / 2 - .01)])
    requested = np.array(phase["xy"]) - .012 * direction
    projected = np.array([.01, 0.]) + ((requested - [.01, 0.]) @ direction) * direction
    assert np.allclose(policy.state["requested_target"], requested, atol=1e-15)
    rows = [json.loads(row) for row in trace.read_text().splitlines()]
    stop = next(row for row in rows if row["event"] == "departure_stop_plane_planned")
    assert np.allclose(stop["projected_target_xy"], projected, atol=1e-15)
    assert next(row for row in rows if row["event"] == "actor_entry_heading_early_stop")["cargo_truth_access"] is False
    blocked = TiagoPhasePolicy(profile, {"obstacles": [
        {"id": "rack", "center_xyz": [0., .3, 1.], "dimensions_xyz": [.1, .1, 1.]}]}, [phase])
    command = blocked(actor, {})
    assert blocked.status == "failed"
    assert all(value == 0. for value in command["joint_velocities"].values())


def test_linear_dock_collision_exception_is_limited_to_named_support_fixture(profile):
    actor = actor_for(profile, xy=(.01, 0.), yaw=np.pi / 2 - .01)
    phase = {"op": "navigate", "xy": [0., .5], "linear_dock": True,
        "hold_entry_heading": True, "ignore_obstacle_ids": ["support"], "timeout_s": 30.}
    layout = {"obstacles": [
        {"id": "support", "center_xyz": [0., .3, 1.], "dimensions_xyz": [.1, .1, 1.]},
    ]}
    allowed = TiagoPhasePolicy(profile, layout, [phase])
    allowed(actor, {})
    assert allowed.status != "failed"

    blocked = TiagoPhasePolicy(profile, layout, [{**phase, "ignore_obstacle_ids": []}])
    command = blocked(actor, {})
    assert blocked.status == "failed"
    assert all(value == 0. for value in command["joint_velocities"].values())


def test_zero_early_stop_preserves_exact_existing_dock_commands(profile):
    phase = {"op": "navigate", "xy": [0., .5], "linear_dock": True,
        "hold_entry_heading": True, "timeout_s": 30.}
    old, explicit = TiagoPhasePolicy(profile, {}, [phase]), TiagoPhasePolicy(
        profile, {}, [{**phase, "stop_before_target_m": 0.}])
    for _ in range(3):
        assert old(actor_for(profile, yaw=np.pi / 2), {}) == explicit(actor_for(profile, yaw=np.pi / 2), {})
        assert old.state["requested_target"] == explicit.state["requested_target"]


@pytest.mark.parametrize("offset", [-.001, .051, float("nan"), float("inf"), True, ".012"])
def test_early_stop_rejects_nonfinite_or_unbounded_offsets(profile, offset):
    with pytest.raises(ValueError, match="early stop"):
        TiagoPhasePolicy(profile, {}, [{"op": "navigate", "xy": [0., .5],
            "linear_dock": True, "hold_entry_heading": True,
            "stop_before_target_m": offset, "timeout_s": 30.}])


def test_fine_navigation_search_is_sparse_and_never_ignores_a_blocker():
    layout = {"bounds_xy": [[-5, -5], [5, 5]], "obstacles": []}
    assert astar_path([0, 0], [0, 0.5], layout, radius=0.42, resolution=0.01) == [
        [0.0, 0.0],
        [0.0, 0.5],
    ]
    layout["obstacles"] = [
        {"id": "wall", "center_xyz": [0, 0.25, 0], "dimensions_xyz": [0.1, 0.1, 1]}
    ]
    route = astar_path([0, 0], [0, 0.5], layout, radius=0.05, resolution=0.01)
    assert len(route) > 2
    for a, b in pairwise(route):
        for point in np.linspace(a, b, 101):
            assert not obstacle_contains(point, layout["obstacles"][0], .05)


def test_large_hall_detour_preserves_all_public_obstacles():
    layout = {"bounds_xy": [[-18, -17], [18, 17]], "obstacles": [
        {"id": "rack", "center_xyz": [0, 0, 1], "dimensions_xyz": [1, 1.6, 2],
         "yaw_degrees": 25}]}
    route = astar_path([-2, 0], [2, 0], layout, radius=.65, resolution=.03)
    assert len(route) > 2
    for a, b in pairwise(route):
        for point in np.linspace(a, b, 101):
            assert not obstacle_contains(point, layout["obstacles"][0], .65)


@pytest.mark.parametrize("offset, expected", [(0.02, "complete"), (0.04, "failed")])
def test_contact_approach_requires_a_bounded_actual_fk_envelope(
    profile, offset, expected, tmp_path
):
    from fede.eal.tiago_kinematics import TiagoKinematics

    actor = actor_for(profile)
    kin = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    frames = kin.frames(dict(zip(actor["joint_names"], actor["joint_positions"])))
    targets = {
        side: {
            "position": (frames[side + "_grasp"][:3, 3] + [0, 0, offset]).tolist(),
            "rotation": frames[side + "_grasp"][:3, :3].tolist(),
        }
        for side in ("left", "right")
    }
    trace = tmp_path / "contact.jsonl"
    controller = TiagoPhasePolicy(
        profile,
        {},
        [
            {
                "op": "bimanual_ik",
                "targets": targets,
                "duration_s": 0,
                "timeout_s": 5,
                "contact_limited_approach": True,
                "require_convergence": False,
                "contact_position_envelope_m": 0.035,
                "contact_rotation_envelope_rad": 0.12,
            }
        ],
        trace,
    )
    command = controller(actor, {})
    assert controller.status == expected
    assert all(v == 0 for v in command["joint_velocities"].values())
    if expected == "complete":
        rows = [json.loads(x) for x in trace.read_text().splitlines()]
        complete = next(r for r in rows if r["event"] == "phase_complete")
        assert complete["converged"] is False
        assert complete["support_or_release_verified_by_controller"] is False
    else:
        assert controller.failure_reason == "contact_approach_outside_actor_pose_envelope"


def test_linear_dock_rejects_a_detour_even_with_available_grid_route(profile):
    phase = {"op": "navigate", "xy": [0, 0.45], "linear_dock": True, "timeout_s": 30}
    blocked = TiagoPhasePolicy(
        profile,
        {
            "obstacles": [
                {"id": "wall", "center_xyz": [0, 0.225, 0], "dimensions_xyz": [0.1, 0.1, 1]}
            ]
        },
        [{**phase, "carry_radius_m": 0.05, "grid_resolution_m": 0.03}],
    )
    command = blocked(actor_for(profile, yaw=np.pi / 2), {})
    assert blocked.status == "failed" and "clear direct route" in blocked.failure_reason
    assert all(v == 0.0 for v in command["joint_velocities"].values())


def test_actor_heading_departure_keeps_legacy_guard_and_uses_no_cargo(profile, tmp_path):
    import copy

    actor = actor_for(profile, xy=(-.013, 0.), yaw=np.deg2rad(71.))
    before = copy.deepcopy(actor)
    actor["world_fact"] = object()
    phase = {"op": "navigate", "xy": [0., -.34], "timeout_s": 30.,
        "linear_dock": True, "reverse": True, "hold_entry_heading": True,
        "max_entry_heading_projection_m": .10, "max_linear_distance_m": 1.,
        "carry_radius_m": .42, "grid_resolution_m": .01,
        "max_forward_wheel_rad_s": .8}
    legacy = TiagoPhasePolicy(profile, {}, [phase])
    legacy(actor, {})
    assert legacy.status == "failed" and "bounded departure corridor" in legacy.failure_reason
    trace = tmp_path / "heading_departure.jsonl"
    policy = TiagoPhasePolicy(profile, {},
        [{**phase, "entry_heading_departure_distance_m": .40}], trace)
    command = policy(actor, {})
    assert policy.status == "running"
    direction = -np.array([np.cos(np.deg2rad(71.)), np.sin(np.deg2rad(71.))])
    expected = np.array([-.013, 0.]) + .40 * direction
    assert np.allclose(policy.state["target"], expected, atol=1e-15)
    assert all(-.8 <= v < 0 for v in command["joint_velocities"].values())
    assert actor["joint_positions"] == before["joint_positions"]
    assert actor["odometry"] == before["odometry"]
    rows = [json.loads(s) for s in trace.read_text().splitlines()]
    proof = next(r for r in rows if r["event"] == "actor_entry_heading_departure")
    assert proof["public_endpoint_anchor_xy"] == phase["xy"]
    assert proof["departure_distance_m"] == .40 and proof["cargo_truth_access"] is False
    assert proof["endpoint_fold_radius_m"] == .625
    assert policy.phases[0]["max_entry_heading_projection_m"] == .10


@pytest.mark.parametrize("distance", [.0, .099, .601, float("inf"), float("nan"), True, ".4"])
def test_actor_heading_departure_rejects_unbounded_distance(profile, distance):
    phase = {"op": "navigate", "xy": [0., -.4], "timeout_s": 30.,
        "linear_dock": True, "reverse": True, "hold_entry_heading": True,
        "entry_heading_departure_distance_m": distance}
    with pytest.raises(ValueError, match="bounded actual-heading departure"):
        TiagoPhasePolicy(profile, {}, [phase])


def test_actor_heading_departure_checks_unloaded_endpoint_before_motion(profile):
    phase = {"op": "navigate", "xy": [0., -.4], "timeout_s": 30.,
        "linear_dock": True, "reverse": True, "hold_entry_heading": True,
        "entry_heading_departure_distance_m": .40, "grid_resolution_m": .01}
    policy = TiagoPhasePolicy(profile, {"obstacles": [
        {"id": "fold_obstacle", "center_xyz": [.55, -.4, 1.],
            "dimensions_xyz": [.1, .1, 2.]}]}, [phase])
    command = policy(actor_for(profile, yaw=np.pi / 2), {})
    assert policy.status == "failed" and "cannot safely fold arms" in policy.failure_reason
    assert all(v == 0.0 for v in command["joint_velocities"].values())


@pytest.mark.parametrize("changed", [{"reverse": False}, {"hold_entry_heading": False},
    {"linear_dock": False}, {"op": "hold"}, {"max_linear_distance_m": .3}])
def test_actor_heading_departure_retains_reverse_line_contract(profile, changed):
    phase = {"op": "navigate", "xy": [0., -.4], "timeout_s": 30.,
        "linear_dock": True, "reverse": True, "hold_entry_heading": True,
        "entry_heading_departure_distance_m": .40, **changed}
    with pytest.raises(ValueError, match="actual-heading departure"):
        TiagoPhasePolicy(profile, {}, [phase])


def test_fold_guard_rejects_actual_departure_error_before_first_fold_command(profile, tmp_path):
    # Continuous-odometry independent counterexample: all original .425m
    # base/cross/along guards passed, but this actual stop intersects the arm
    # envelope although the planned [0,-.4] endpoint was clear.
    obstacle = {"id": "side_fixture", "center_xyz": [.637, -.4, 1.],
        "dimensions_xyz": [.02, .02, 2.]}
    actor = actor_for(profile, xy=(.009075396257646282, -.39028841896363614),
        yaw=1.6057029118347832)
    assert not obstacle_contains([0., -.4], obstacle, .625)
    assert not obstacle_contains(actor["odometry"]["position_xyz"][:2], obstacle, .425)
    trace = tmp_path / "actual_fold.jsonl"
    phase = {"op": "joint_interpolate", "targets": {"head_2_joint": .2},
        "duration_s": 1., "timeout_s": 4., "fold_footprint_radius_m": .62}
    controller = TiagoPhasePolicy(profile, {"obstacles": [obstacle]}, [phase], trace)
    command = controller(actor, {})
    assert controller.status == "failed"
    assert controller.failure_reason == "fold_actual_footprint_intersects_public_layout"
    assert command["joint_positions"] == {}  # no folding target was emitted
    assert all(v == 0. for v in command["joint_velocities"].values())
    evidence = next(json.loads(x) for x in trace.read_text().splitlines()
        if json.loads(x)["event"] == "fold_actual_footprint_rejected")
    assert evidence["radius_with_guard_m"] == .625
    assert evidence["cargo_truth_access"] is False


def test_fold_guard_continues_checking_actual_base_during_joint_motion(profile):
    phase = {"op": "joint_interpolate", "targets": {"head_2_joint": .2},
        "duration_s": 1., "timeout_s": 4., "fold_footprint_radius_m": .62}
    obstacle = {"id": "side_fixture", "center_xyz": [.637, -.4, 1.],
        "dimensions_xyz": [.02, .02, 2.]}
    policy = TiagoPhasePolicy(profile, {"obstacles": [obstacle]}, [phase])
    policy(actor_for(profile, xy=(0., -.4)), {})
    assert policy.status == "running"
    command = policy(actor_for(profile, xy=(.009075396, -.390288419)), {})
    assert policy.status == "failed" and "fold_actual_footprint" in policy.failure_reason
    assert all(v == 0. for v in command["joint_velocities"].values())


@pytest.mark.parametrize("radius", [.61, .751, None, True, float("nan"), float("inf"), ".62"])
def test_fold_guard_rejects_invalid_unloaded_envelope(profile, radius):
    with pytest.raises(ValueError, match="fold footprint"):
        TiagoPhasePolicy(profile, {}, [{"op": "joint_interpolate", "targets": {},
            "timeout_s": 4., "fold_footprint_radius_m": radius}])


def test_aim_head_recomputes_actual_base_fk_and_preserves_actor(profile):
    import copy

    from scipy.spatial.transform import Rotation

    from fede.eal.tiago_camera import tiago_head_camera_mount
    from fede.eal.tiago_kinematics import TiagoKinematics

    model = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    actor = actor_for(profile, xy=(0.3, -0.4), yaw=0.2)
    joints = dict(zip(actor["joint_names"], actor["joint_positions"]))
    joints["torso_lift_joint"] = 0.2
    wanted = {**joints, "head_1_joint": 0.35, "head_2_joint": -0.6}
    base = np.eye(4)
    base[:3, :3] = Rotation.from_euler("z", 0.2).as_matrix()
    base[:3, 3] = [0.3, -0.4, 0.0]
    mount = tiago_head_camera_mount() @ np.diag([1.0, -1.0, -1.0, 1.0])
    camera = model.frames(wanted, base)["head_2_link"] @ mount
    target = camera[:3, 3] + 1.2 * camera[:3, 2]
    policy = TiagoPhasePolicy(
        profile,
        {},
        [
            {
                "op": "aim_head",
                "target_xyz": target.tolist(),
                "duration_s": 1.2,
                "timeout_s": 8.0,
                "integral_gain": 1.0,
            }
        ],
    )
    for index in range(162):
        yaw = 0.2 if index < 10 else 0.35
        actor = actor_for(profile, xy=(0.3, -0.4), yaw=yaw)
        actor["joint_positions"] = [joints[name] for name in actor["joint_names"]]
        before = copy.deepcopy(actor)
        actor["world_fact"] = object()
        command = policy(actor, {})
        assert actor["joint_positions"] == before["joint_positions"]
        assert actor["odometry"] == before["odometry"]
        if command is None:
            break
        assert all(value == 0.0 for value in command["joint_velocities"].values())
        for name, value in command["joint_positions"].items():
            joints[name] += 0.25 * (value - joints[name])
    assert policy.status == "complete", policy.failure_reason
    base[:3, :3] = Rotation.from_euler("z", 0.35).as_matrix()
    optical = model.frames(joints, base)["head_2_link"] @ mount
    ray = optical[:3, :3].T @ (target - optical[:3, 3])
    assert np.arctan2(np.linalg.norm(ray[:2]), ray[2]) < 0.04
