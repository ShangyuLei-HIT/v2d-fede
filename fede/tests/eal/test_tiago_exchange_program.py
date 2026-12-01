"""Public program drafting does not qualify native manipulation or read cargo."""

import copy
import json
from pathlib import Path

import pytest

from fede.eal.tiago_exchange_policy import TiagoPhasePolicy, astar_path, normalize_navigation
from fede.eal.tiago_exchange_program import build_phases

ROOT = Path(__file__).resolve().parents[2]


def test_program_uses_public_scan_identifiers_and_separate_docking_footprint():
    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    public = {
        "scene_id": "base",
        "episode_seed": 7,
        "goal": {"old_bin_id": "selected", "slot_id": "selected_slot"},
        "workcell": {
            "nominal_totes": [
                {
                    "id": "selected",
                    "position_xyz": [0, 2, 1],
                    "half_extents_xyz": [0.3, 0.2, 0.214],
                    "rotation_xyzw": [0, 0, 0, 1],
                }
            ],
            "regions": {"selected_slot": {"center_xyz": [0, 2, 1]}},
            "navigation": {
                "bounds_xy": [[-5, -5], [5, 5]],
                "spawn_xyz": [-2, -2, 0],
                "obstacles": [],
            },
        },
    }
    original = copy.deepcopy(public)
    phases = build_phases(public, profile)
    assert public == original
    scans = [p for p in phases if p["op"] == "read_label"]
    assert {"selected", "selected_slot"}.issubset({p["entity_id"] for p in scans})
    assert len({p["transaction_id"] for p in scans[:2]}) == 1
    navigation = [p for p in phases if p["op"] == "navigate"]
    assert navigation[0]["carry_radius_m"] == 0.75 and navigation[1]["carry_radius_m"] == 0.42
    assert not any(p.get("ignore_obstacle_ids") for p in navigation)
    assert all(p["timeout_s"] > 0 for p in phases)


def test_navigation_bounds_and_yaw_aliases_keep_rotated_obstacle():
    navigation = {
        "bounds_xy": [-4, -3, 4, 3],
        "obstacles": [
            {"id": "rack", "center_xyz": [0, 0, 1], "dimensions_xyz": [1, 2, 2], "yaw_deg": 35}
        ],
    }
    normalized = normalize_navigation(navigation)
    assert normalized["bounds_xy"] == [[-4, -3], [4, 3]]
    assert normalized["obstacles"][0]["yaw_degrees"] == 35
    assert len(astar_path([-3, 0], [3, 0], navigation, radius=0.5)) > 2


def test_recipe_placeholder_fails_before_commands_and_stops_wheels():
    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    controller = TiagoPhasePolicy(
        profile,
        {},
        [
            {
                "op": "hold",
                "name": "unready_grasp",
                "requires_recipe": True,
                "duration_s": 0.0,
                "timeout_s": 1.0,
            }
        ],
    )
    names = list(profile["joints"])
    actor = {"joint_names": names, "joint_positions": [0.0] * len(names), "sim_time": 5.0}
    command = controller(actor, {})
    assert controller.status == "failed" and "unready_grasp" in controller.failure_reason
    assert all(v == 0.0 for v in command["joint_velocities"].values())
    assert controller(actor, {}) is None


def test_factory_requires_explicit_public_map_and_leaves_actor_unchanged():
    from fede.eal.tiago_exchange_program import policy, reset_policy_cache

    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    names = list(profile["joints"])
    actor = {"joint_names": names, "joint_positions": [0.0] * len(names), "sim_time": 5.0}
    original = copy.deepcopy(actor)
    reset_policy_cache()
    command = policy(actor, {"task_id": "tote_exchange", "goal": {"old_bin_id": "loaded_tote"}})
    assert actor == original and all(v == 0.0 for v in command["joint_velocities"].values())
    assert (
        policy(actor, {"task_id": "tote_exchange", "goal": {"old_bin_id": "loaded_tote"}}) is None
    )
    reset_policy_cache()


def test_handle_recipe_releases_aperture_grip_after_support_before_withdrawing():
    from fede.eal.tiago_exchange_program import _pickup, _place

    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    center = [0, 2, 1.0170382385626435]
    pickup = _pickup(center, profile, name="loaded")
    names = [p["name"] for p in pickup]
    assert (
        names.index("loaded_insert_handles")
        < names.index("loaded_expand_inside_handle_apertures")
        < names.index("loaded_lift_contact")
    )
    expansion = next(p for p in pickup if "expand_inside" in p["name"])
    assert expansion["require_convergence"] is False
    assert expansion["integral_compensation"] is False
    placement = _place(center, profile, name="dispatch", high_z=1.435)
    names = [p["name"] for p in placement]
    assert (
        names.index("dispatch_settle_support")
        < names.index("dispatch_close_forks_before_withdrawal")
        < names.index("dispatch_withdraw_forks")
    )
    release = next(p for p in placement if "close_forks" in p["name"])
    assert set(release["targets"].values()) == {0.003}


def test_released_tote_is_cleared_by_reversing_before_joint_space_folding():
    """Native full02 folding beside the table pushed an already released tote."""
    from fede.eal.tiago_exchange_program import build_contact_phases

    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    public = {
        "scene_id": "base",
        "episode_seed": 7,
        "goal": {
            "old_bin_id": "old", "slot_id": "slot",
            "destination_id": "destination", "spare_bin_ids": ["spare"],
        },
        "workcell": {
            "nominal_totes": [{"id": "spare", "position_xyz": [-2, -2, 1.185]}],
            "regions": {"destination": {"center_xyz": [2, 0, 1.211]}},
        },
    }
    approach = {"nominal_tote": {"position_xyz": [0, 2, 1.017]}, "far_xy": [0, .9]}
    phases = build_contact_phases(public, profile, approach)
    names = [phase["name"] for phase in phases]
    assert (
        names.index("dispatch_loaded_clear_front")
        < names.index("dispatch_reverse_departure")
        < names.index("fold_empty_hands_after_dispatch")
    )
    assert (
        names.index("replace_empty_clear_front")
        < names.index("leave_completed_slot")
        < names.index("fold_after_replacement")
        < names.index("preorient_before_fresh_reads")
    )
    station_names = ["spare_far", "brake_before_spare_station_turn",
        "measure_spare_station_wheel_stop", "face_spare_at_safe_far_station",
        "precise_public_spare_far_station", "actual_public_spare_far_station_gate", "spare_dock"]
    assert [names.index(name) for name in station_names] == sorted(names.index(name) for name in station_names)
    assert names.index("return_slot_far") < names.index("face_source_at_safe_far_station") < names.index("return_slot_dock")
    rotations = {p["name"]: p for p in phases if p["op"] == "rotate"}
    assert rotations["face_spare_at_safe_far_station"]["footprint_radius_m"] == .62
    assert rotations["face_spare_at_safe_far_station"]["wheel_slew_per_action_rad_s"] == .05
    assert rotations["face_spare_at_safe_far_station"]["max_translation_m"] == .30
    by_name = {p["name"]: p for p in phases}
    assert by_name["measure_spare_station_wheel_stop"]["op"] == "settle_base"
    assert (by_name["precise_public_spare_far_station"]["xy"]
        == by_name["actual_public_spare_far_station_gate"]["xy"] == by_name["spare_far"]["xy"])
    assert by_name["precise_public_spare_far_station"]["parking_stroke_m"] == .15
    assert by_name["spare_dock"]["carry_radius_m"] == .42
    assert rotations["face_source_at_safe_far_station"]["footprint_radius_m"] == .75


def test_shared_station_completes_base_travel_before_the_first_fresh_identity(monkeypatch):
    """All three accepted identities retain the unchanged terminal TTL."""
    import fede.eal.tiago_exchange_program as program

    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    public = {
        "scene_id": "base", "episode_seed": 7,
        "goal": {"old_bin_id": "old", "slot_id": "slot",
            "destination_id": "destination", "spare_bin_ids": ["spare"]},
        "workcell": {
            "nominal_totes": [{"id": "spare", "position_xyz": [-2, -2, 1.185]}],
            "regions": {"destination": {"center_xyz": [2, 0, 1.211]}},
        },
    }
    approach = {"nominal_tote": {"position_xyz": [0, 2, 1.017]}, "far_xy": [0, .9]}
    monkeypatch.setattr(program, "_shared_scan_station", lambda *args: {
        "base_xy": [.7, -.3], "base_yaw_rad": 1.4, "torso": .2,
    })
    phases = program.build_contact_phases(public, profile, approach)
    first = next(i for i, phase in enumerate(phases) if phase["name"] == "read_fresh_replacement")
    fresh = phases[first:]
    assert not any(phase["op"] in {"navigate", "rotate", "joint_interpolate"} for phase in fresh)
    assert [phase["entity_id"] for phase in fresh if phase["op"] == "read_label"] == [
        "spare", "slot", "old",
    ]
    assert [phase["op"] for phase in fresh][-3:] == ["scan_exchange", "confirm", "hold"]
    assert all(phase["timeout_s"] > 0 for phase in fresh)


def test_loaded_return_turn_space_is_added_only_where_all_public_fixtures_allow_it():
    import numpy as np

    from fede.eal.tiago_exchange_program import _return_far_distance

    source = np.array([0., 2., 1.017])
    layout = {"navigation": {"bounds_xy": [[-5., -5.], [5., 5.]], "obstacles": []}}
    assert _return_far_distance(layout, source, 1.) == 1.25
    layout["navigation"]["obstacles"] = [
        {"id": "foreground_rack", "center_xyz": [0., -.5, 1.], "dimensions_xyz": [4., 1., 2.]},
    ]
    assert _return_far_distance(layout, source, 1.) == 1.


def test_spill_requires_real_rgbd_recovery_after_support_before_spare(monkeypatch):
    import fede.eal.tiago_exchange_program as program

    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    public = {"scene_id": "spill_recovery", "episode_seed": 7,
        "goal": {"old_bin_id": "old", "slot_id": "slot", "destination_id": "destination",
            "spare_bin_ids": ["spare"]},
        "workcell": {"nominal_totes": [{"id": "spare", "position_xyz": [-3., -2., 1.185]}],
            "regions": {"destination": {"center_xyz": [2.6, -.76, 1.211]}}}}
    original = copy.deepcopy(public)
    approach = {"nominal_tote": {"position_xyz": [-2.2, 2., 1.017]}, "far_xy": [-2.2, .9]}
    monkeypatch.setattr(program, "_shared_scan_station", lambda *args: None)
    phases = program.build_contact_phases(public, profile, approach)
    assert public == original
    names = [phase["name"] for phase in phases]
    assert (names.index("loaded_compact_carry") < names.index("plan_slow_tilt_from_actual_joint_fk")
        < names.index("restore_right_lower_fork_before_loaded_transport")
        < names.index("dispatch_loaded_lower_support")
        < names.index("fold_empty_hands_after_dispatch")
        < names.index("recover_actual_rgbd_ground_parcel")
        < names.index("parcel_release_reverse_departure")
        < names.index("fold_after_ground_parcel_return") < names.index("spare_far"))
    assert (names.index("loaded_reverse_extract_stop")
        < names.index("head_up_before_loaded_compact") < names.index("loaded_compact_carry"))
    recovery = next(p for p in phases if p["op"] == "recover_ground_parcel")
    assert recovery["required"] is True
    settings = recovery["recovery"]
    assert settings["min_candidate_height_m"] == .008 and settings["floor_grasp_min_height_m"] == .076
    assert settings["floor_precision_park"] is True
    assert settings["release_tipoff_angle_deg"] == 10.
    assert not any(key in settings for key in ("entity_id", "product_id", "runtime_position"))
    public["scene_id"] = "lookalike_distractor"
    ordinary = program.build_contact_phases(public, profile, approach)
    assert not any(p["op"] in {"tilt_tote", "recover_ground_parcel"} for p in ordinary)


def test_narrow_carry_corridor_retains_loaded_radius_and_all_real_fixtures():
    import numpy as np

    from fede.eal.tiago_exchange_program import _carry_corridor_line, _narrow_carry_corridor

    navigation = json.loads((ROOT / "runs/eal_completion_20261022/scenes/dense_inventory_v9/narrow_aisle/navigation.json").read_text())
    original = copy.deepcopy(navigation)
    public = {"scene_id": "narrow_aisle", "workcell": {"navigation": navigation}}
    corridor = _narrow_carry_corridor(public, [-1.9, 2.3, 1.017])
    assert navigation == original
    assert 1.28 < corridor["lane_y"] < 1.30
    for point in np.linspace(corridor["far_xy"], corridor["staging_xy"], 201):
        from fede.eal.tiago_exchange_policy import obstacle_contains
        assert not any(obstacle_contains(point, obstacle, .765) for obstacle in navigation["obstacles"])
    phase = _carry_corridor_line("carry", corridor["far_xy"], corridor)
    assert phase["carry_radius_m"] == .75 and phase["grid_resolution_m"] == .03
    assert phase["translation_normal_xy"] == [0., 1.] and not phase.get("ignore_obstacle_ids")


def test_narrow_fresh_scan_route_reads_old_first_and_retains_source_arrival_yaw():
    import numpy as np

    from fede.eal.tiago_exchange_program import _narrow_old_first_scan_phases

    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    navigation = json.loads((ROOT / "runs/eal_completion_20261022/scenes/dense_inventory_v9/narrow_aisle/navigation.json").read_text())
    public = {"scene_id": "narrow_aisle", "goal": {"old_bin_id": "old", "slot_id": "slot"},
        "workcell": {"navigation": navigation}}
    original = copy.deepcopy(public)
    phases = _narrow_old_first_scan_phases(public, profile, np.array([-1.9, 2.3, 1.017]),
        np.array([3.6, -2.1597406387329103, 1.211]), "spare", "txn")
    assert public == original
    assert [phase["entity_id"] for phase in phases if phase["op"] == "read_label"] == ["old", "spare", "slot"]
    assert phases[0]["xy"] == [2.8, -4.28195790473291]
    assert phases[1]["translation_compensation_gain"] == 1.5
    first = next(i for i, phase in enumerate(phases) if phase["op"] == "read_label")
    assert not any(phase["op"] in {"rotate", "joint_interpolate"} for phase in phases[first:])
    travel = next(phase for phase in phases[first:] if phase["op"] == "navigate")
    assert np.allclose(travel["xy"], [-.2, .875]) and "yaw" not in travel
    assert travel["yaw_tolerance_rad"] == travel["forward_alignment_rad"] == .12
    assert travel["max_turn_differential_rad_s"] == 5. and travel["min_turn_differential_rad_s"] == 4.7
    assert travel["wheel_slew_per_action_rad_s"] == .5
    assert travel["waypoints"] == [[.3, -2.8], [0., .5]]
    assert all(phase["timeout_s"] > 0 for phase in phases)


def test_narrow_long_loaded_routes_have_explicit_finite_budgets():
    import fede.eal.tiago_exchange_program as program

    folder = ROOT / "runs/eal_completion_20261022/scenes/dense_inventory_v9/narrow_aisle"
    manifest = json.loads((folder / "manifest.json").read_text())
    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    public = {"scene_id": "narrow_aisle", "episode_seed": 20261022,
        "goal": manifest["task_spec"]["goal"], "workcell": {
            "nominal_totes": manifest["bins"], "regions": manifest["regions"],
            "navigation": json.loads((folder / "navigation.json").read_text())}}
    approach = program.choose_public_approach(public, profile)
    phases = program.build_contact_phases(public, profile, approach)
    named = {phase["name"]: phase for phase in phases}
    for name in ("dispatch_far", "return_slot_safe_corridor_staging"):
        assert named[name]["timeout_s"] == 300.
        assert named[name]["carry_radius_m"] == .75
    assert named["loaded_exit_full_carry_corridor"]["max_cross_track_error_m"] == .025
    assert named["head_up_before_loaded_compact"]["targets"]["head_2_joint"] == .40
    assert named["head_up_before_spare_compact"]["targets"]["head_2_joint"] == .40
    departure = named["leave_completed_slot"]
    assert departure["entry_heading_departure_distance_m"] == .40
    assert departure["carry_radius_m"] == .42 and departure["grid_resolution_m"] == .01
    assert departure["max_entry_heading_projection_m"] == .1
    assert departure["max_cross_track_error_m"] == .05 and departure["max_overshoot_m"] == .06
    assert named["fold_after_replacement"]["fold_footprint_radius_m"] == .62


@pytest.mark.parametrize("scene", ["base", "lookalike_occlusion", "narrow_aisle", "spill_recovery"])
def test_all_carry_jobs_raise_head_while_tote_is_still_extended(scene, monkeypatch):
    """A zero-pitch source head protrudes into the compact tote rear wall."""
    import fede.eal.tiago_exchange_program as program

    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    public = {"scene_id": scene, "episode_seed": 7,
        "goal": {"old_bin_id": "old", "slot_id": "slot", "destination_id": "destination",
            "spare_bin_ids": ["spare"]},
        "workcell": {"nominal_totes": [{"id": "spare", "position_xyz": [-3., -2., 1.185]}],
            "regions": {"destination": {"center_xyz": [2.6, -.76, 1.211]}}}}
    approach = {"nominal_tote": {"position_xyz": [-2.2, 2., 1.017]}, "far_xy": [-2.2, .9]}
    monkeypatch.setattr(program, "_shared_scan_station", lambda *args: None)
    monkeypatch.setattr(program, "_narrow_carry_corridor", lambda *args: None)
    monkeypatch.setattr(program, "_narrow_old_first_scan_phases", lambda *args: None)
    phases = program.build_contact_phases(public, profile, approach)
    names = [phase["name"] for phase in phases]
    for head, extraction, compact in (
        ("head_up_before_loaded_compact", "loaded_reverse_extract_stop", "loaded_compact_carry"),
        ("head_up_before_spare_compact", "spare_reverse_unstack_stop", "spare_compact_carry"),
    ):
        assert names.index(extraction) < names.index(head) < names.index(compact)
        phase = phases[names.index(head)]
        assert phase["targets"] == {"head_1_joint": 0., "head_2_joint": .40}
        low, high = profile["joints"]["head_2_joint"]["control_limits"]
        assert low < phase["targets"]["head_2_joint"] < high
    if scene == "spill_recovery":
        assert phases[names.index("head_up_before_loaded_tilt")]["targets"]["head_2_joint"] == .40


def test_spill_old_first_scan_uses_public_stations_and_actual_source_arrival_yaw():
    import numpy as np

    from fede.eal.tiago_exchange_program import _spill_old_first_scan_phases

    navigation = json.loads((ROOT / "runs/eal_completion_20261022/scenes/dense_inventory_v9/spill_recovery/navigation.json").read_text())
    public = {"scene_id": "spill_recovery", "goal": {"old_bin_id": "old", "slot_id": "slot"},
        "workcell": {"navigation": navigation}}
    original = copy.deepcopy(public)
    phases = _spill_old_first_scan_phases(public, np.array([-2.2, 2., 1.017]),
        np.array([2.6, -.7597406387329102, 1.211]), "spare", "txn")
    assert public == original
    assert np.allclose(phases[0]["xy"], [2.2, -3.0819579047329104])
    assert phases[1]["yaw"] == pytest.approx(2.2325748214901258)
    assert phases[1]["translation_compensation_gain"] == .3
    first = next(i for i, phase in enumerate(phases) if phase["op"] == "read_label")
    remaining = phases[first:]
    assert [phase["entity_id"] for phase in remaining if phase["op"] == "read_label"] == ["old", "spare", "slot"]
    assert not any(phase["op"] in {"rotate", "joint_interpolate"} for phase in remaining)
    travel = next(phase for phase in remaining if phase["op"] == "navigate")
    assert np.allclose(travel["xy"], [-.8, .297782734]) and "yaw" not in travel
    assert travel["reverse"] is False and travel["wheel_slew_per_action_rad_s"] == .5
    assert travel["carry_radius_m"] == .62 and not travel.get("ignore_obstacle_ids")


def test_left_end_route_replaces_early_failure_using_public_geometry_only():
    import numpy as np

    from fede.eal.tasks.tote_scene_selection import select_tote_episode
    from fede.eal.tiago_exchange_program import choose_public_approach

    folder = ROOT / "runs/eal_completion_20261022/scenes/dense_inventory_v9/lookalike_occlusion"
    manifest = select_tote_episode(json.loads((folder / "manifest.json").read_text()), 1)
    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    # Strip goods and loaded flags: target choice is public geometry/goal only.
    public = {"scene_id": "lookalike_occlusion", "goal": manifest["task_spec"]["goal"],
        "workcell": {"nominal_totes": [{k: b[k] for k in
            ("id", "position_xyz", "rotation_xyzw", "half_extents_xyz")} for b in manifest["bins"]],
            "navigation": json.loads((folder / "navigation.json").read_text())}}
    original = copy.deepcopy(public)
    approach = choose_public_approach(public, profile)
    assert public == original
    assert approach["reference_recipe"] == "look_left_end_inverse_v1"
    assert np.allclose(approach["dock_xy"], [-2.695, 1.595])
    assert np.allclose(approach["far_xy"], [-2.395, .865])
    assert approach["yaw"] == pytest.approx(np.arctan2(.73, -.30))
    assert approach["unloaded_approach_radius_m"] == .62
    assert len(approach["docking_route"]) == 2


def test_left_end_source_targets_bind_original_native_insert_and_two_lifts():
    import numpy as np

    from fede.eal.tiago_exchange_program import _left_end_pickup

    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    center = np.array([-2.75, 2.25, 1.0170382385626435])
    phases = _left_end_pickup(center, profile, {"far_xy": [-2.395, .865]})
    native = json.loads((ROOT / "runs/eal_completion_20261022/look_slot01_loaded_withdraw_component_sdk601_01/source/public_guard_actual_05/03_precontact_until_closed_insertion_command.json").read_text())["phases"]
    # Stable public source recipe parameters are the same as the actually
    # executed insertion. The fractional lift is separately bound by the
    # robot-only controller regression, not a cargo-state fixture.
    for generated, executed in zip(phases[:4], native):
        assert {k: v for k, v in generated.items() if k != "name"} == {
            k: v for k, v in executed.items() if k != "name"}
    lifts = [phase for phase in phases if phase["op"] == "bimanual_ik" and phase.get("preserve_relative_grasps")]
    assert len(lifts) == 2
    assert lifts[0]["rigid_target_fraction"] == .45 and "rigid_target_fraction" not in lifts[1]
    assert lifts[0]["targets"] == lifts[1]["targets"]
    assert all(phase["preserve_integral"] is False for phase in lifts)
    assert phases[-2]["xy"] == [-2.395, .865] and phases[-2]["reverse"]


def test_left_end_empty_factory_keeps_carry_envelope_and_strict_fine_gate():
    import numpy as np

    from fede.eal.tiago_exchange_program import _left_end_empty_return

    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    approach = {"far_xy": [-2.395, .865], "dock_xy": [-2.695, 1.595], "yaw": np.arctan2(.73, -.30)}
    phases = _left_end_empty_return(np.array([-2.75, 2.25, 1.0170382385626435]), profile, approach)
    named = {phase["name"]: phase for phase in phases}
    stage = [-2.4634202401803362, 1.0314892511054845]
    assert np.allclose(phases[0]["xy"], stage)
    parking = named["precise_left_end_carried_stage"]
    assert parking["carry_radius_m"] == .75 and parking["parking_stroke_m"] == .15
    coarse = named["left_end_empty_coarse_high_motion"]
    fine = named["left_end_empty_strict_high_correction"]
    assert coarse["require_convergence"] is False and coarse["integral_gain"] == 0.
    assert fine.get("require_convergence", True) and fine["integral_gain"] == 1.
    assert fine["position_tolerance_m"] == .012 and fine["rotation_tolerance_rad"] == .05
    assert fine["targets"] == coarse["targets"]
    names = list(named)
    assert names.index("left_end_empty_strict_high_correction") < names.index("left_end_empty_high_fixed_q_dock")
    dock = named["left_end_empty_high_fixed_q_dock"]
    assert dock["stop_before_target_m"] == .012 and dock["hold_entry_heading"]
    assert dock["carry_radius_m"] == .42 and dock["max_linear_distance_m"] == 1.
    assert phases[-1]["duration_s"] == 8.
    assert not any(phase.get("ignore_obstacle_ids") for phase in phases)
