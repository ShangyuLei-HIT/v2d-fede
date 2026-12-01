"""Frame covariance and fail-closed bounds for the privileged native fixture."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fede.eal import tiago_exchange_program as recipe
from fede.eal import tiago_procedural_reference as procedural

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def profile():
    return json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())


@pytest.fixture
def tote():
    return {"id": "selected_tote", "position_xyz": [1., 2., 1.1],
            "rotation_xyzw": [0., 0., 0., 1.], "half_extents_xyz": [.3, .2, .214],
            "grasp_sites": [
                {"position_local_xyz": [-.3000240898132324, 0., .14403823856264353],
                 "approach_xyz": [1., 0., 0.]},
                {"position_local_xyz": [.3000240898132324, 0., .14403823856264353],
                 "approach_xyz": [-1., 0., 0.]},
            ], "label_local_pose": {"position": [0., -.202, .02], "normal_local": [0., -1., 0.]}}


def test_forks_and_palms_rotate_with_workstation_frame():
    center, rotation = [3., -2., 1.2], Rotation.from_euler("z", .7)
    original = recipe._fork_points(center)
    transformed = recipe._fork_points(center, orientation=rotation.as_quat())
    for side in original:
        assert transformed[side] == pytest.approx(np.asarray(center) + rotation.apply(np.asarray(original[side])-center))
    before = recipe._ik_phase("grasp", original)
    after = recipe._ik_phase("grasp", transformed, orientation=rotation.as_quat())
    for side in original:
        assert np.asarray(after["targets"][side]["rotation"]) == pytest.approx(
            rotation.as_matrix() @ np.asarray(before["targets"][side]["rotation"]))
    assert after["rotation_tolerance_rad"] == before["rotation_tolerance_rad"]


def test_dock_and_retreat_follow_local_front_not_world_minus_y():
    center, orientation = [4., 7., 1.], Rotation.from_euler("z", math.pi/2).as_quat()
    far, dock = recipe._dock("station", center, .7, orientation=orientation)
    assert far["xy"] == pytest.approx([5.15, 7.])
    assert dock["xy"] == pytest.approx([4.7, 7.])
    retreat = recipe._retreat("leave", center, orientation=orientation)[0]
    assert retreat["xy"] == pytest.approx(far["xy"])
    assert retreat["reverse"] and retreat["carry_radius_m"] == .42


def test_dispatch_does_not_hide_true_world_clearance_failure_with_shorter_strokes():
    fixture = json.loads((ROOT / "tests/eal/fixtures/tiago_dispatch_parking_narrow_strip.json").read_text())
    frozen = copy.deepcopy(fixture)
    with pytest.raises(ValueError, match="all finite dispatch parking strokes blocked"):
        procedural.dispatch_station_approach(fixture["navigation"], fixture["station"], from_xy=None)
    assert fixture == frozen


def test_dispatch_uses_shorter_parking_workspace_without_shrinking_footprints():
    navigation = {"bounds_xy": [[-3., -2.02], [3., 3.]], "robot_radius_m": .42, "obstacles": []}
    station = {"center_xyz": [0., 0., .8], "rotation_xyzw": [0., 0., 0., 1.]}
    plan = procedural.dispatch_station_approach(navigation, station, from_xy=None)
    assert plan["parking_stroke_m"] == .10
    assert plan["carry_radius_m"] == .75 and plan["base_radius_m"] == .42
    assert plan["far_stop_reserve_m"] == .08
    assert len(plan["parking_stroke_route"]) == len(plan["docking_route"]) == 2
    assert [r["parking_stroke_m"] for r in plan["parking_stroke_search"]["rejected_candidates"]] == [.15, .125]
    assert plan["far_distance_m"] == pytest.approx(1.15)


def test_dispatch_retains_original_parking_stroke_when_first_candidate_fits():
    nav = {"bounds_xy": [[-3., -3.], [3., 3.]], "robot_radius_m": .42, "obstacles": []}
    station = {"center_xyz": [0., 0., .8], "rotation_xyzw": [0., 0., 0., 1.]}
    plan = procedural.dispatch_station_approach(nav, station, from_xy=None)
    assert plan["parking_stroke_m"] == .15
    assert plan["parking_stroke_search"]["rejected_candidates"] == []


def test_contact_recipe_is_covariant_and_uses_measured_aperture(tote, profile):
    original = procedural.contact_phases(tote, profile, name="pick")
    changed = copy.deepcopy(tote)
    rotation = Rotation.from_euler("z", .6)
    changed["rotation_xyzw"] = rotation.as_quat().tolist()
    changed["position_xyz"] = [4., -1., 1.5]
    for site in changed["grasp_sites"]:
        site["position_local_xyz"][2] += .025
    transformed = procedural.contact_phases(changed, profile, name="pick")
    for before, after in zip(original, transformed):
        assert before["op"] == after["op"]
        if before["op"] != "bimanual_ik":
            assert before == after
            continue
        for side in ("left", "right"):
            local = np.asarray(before["targets"][side]["position"])-tote["position_xyz"]
            local[2] += .025
            expected = changed["position_xyz"] + rotation.apply(local)
            assert after["targets"][side]["position"] == pytest.approx(expected)
            assert np.asarray(after["targets"][side]["rotation"]) == pytest.approx(
                rotation.as_matrix() @ np.asarray(before["targets"][side]["rotation"]))
        for key in ("position_tolerance_m", "rotation_tolerance_rad", "timeout_s"):
            assert before[key] == after[key]


def test_label_pose_and_outward_normal_use_actual_local_frame(tote):
    rotation = Rotation.from_euler("z", math.pi/2)
    target = {"position_xyz": [7., 3., 1.4], "rotation_xyzw": rotation.as_quat().tolist()}
    label = procedural.label_geometry(tote, placement=target)
    assert label["position"] == pytest.approx([7.202, 3., 1.42])
    assert label["normal"] == pytest.approx([1., 0., 0.])
    tote.pop("label_local_pose")
    with pytest.raises(ValueError, match="feasibility_unknown.*label_local_pose"):
        procedural.label_geometry(tote, placement=target)


def test_clearance_height_tracks_low_support_instead_of_old_world_height(tote, profile):
    tote["position_xyz"][2] = .6
    low = procedural.contact_phases(tote, profile, name="pick")
    tote["position_xyz"][2] = .8
    high = procedural.contact_phases(tote, profile, name="pick")
    low_clear = next(phase for phase in low if phase["name"] == "pick_clear_high")
    high_clear = next(phase for phase in high if phase["name"] == "pick_clear_high")
    assert high_clear["targets"]["left"]["position"][2] - low_clear["targets"]["left"]["position"][2] == pytest.approx(.2)
    assert low_clear["targets"]["left"]["position"][2] < 1.3


def test_unsupported_geometry_has_no_legacy_fallback(tote, profile):
    tilted = {**tote, "rotation_xyzw": Rotation.from_euler("x", .02).as_quat().tolist()}
    with pytest.raises(ValueError, match="tilted"):
        procedural.contact_phases(tilted, profile, name="pick")
    tote["grasp_sites"][0]["position_local_xyz"][1] = .05
    with pytest.raises(ValueError, match="asymmetric"):
        procedural.contact_phases(tote, profile, name="pick")


def test_procedural_entry_bypasses_historical_variant_special_cases(tote, profile, monkeypatch):
    source = copy.deepcopy(tote)
    source["position_xyz"] = [0., 2., 1.1]
    source["rotation_xyzw"] = Rotation.from_euler("z", .15).as_quat().tolist()
    spare = copy.deepcopy(source)
    spare.update(id="spare", position_xyz=[-2., -1., 1.1],
                 rotation_xyzw=Rotation.from_euler("z", -.2).as_quat().tolist())
    destination = {"center_xyz": [2., 1., 1.15], "half_extents_xyz": [.055, .045, .025],
                   "rotation_xyzw": Rotation.from_euler("z", .35).as_quat().tolist(),
                   "support_prim_path": "/World/Fixtures/DispatchTable"}
    public = {"scene_id": "spill_recovery", "episode_seed": 3,
              "goal": {"old_bin_id": source["id"], "slot_id": "slot", "destination_id": "dispatch",
                       "spare_bin_ids": ["spare"]},
              "workcell": {"procedural": True, "nominal_totes": [source, spare],
                           "regions": {"slot": {"center_xyz": source["position_xyz"]}, "dispatch": destination},
                           "navigation": {"bounds_xy": [[-8., -8.], [8., 8.]],
                                          "spawn_xyz": [0., -3., 0.], "obstacles": []}}}
    frozen = copy.deepcopy(public)
    monkeypatch.setattr(procedural, "_scan_phases", lambda *a, **k: [
        {"name": "aim_fresh_old_tote", "op": "aim_head", "point_xyz": [2., 1., 1.15]},
        {"name": "measured_scan_fixture", "op": "hold"}])
    monkeypatch.setattr(recipe, "_spill_motion_phases", lambda: pytest.fail("procedural must not select a legacy spill"))
    phases = recipe.build_phases(public, profile)
    assert public == frozen
    assert phases[-1]["name"] == "measured_scan_fixture"
    assert not any("spill" in phase["name"] or "left_end" in phase["name"] for phase in phases)
    departure = next(phase for phase in phases if phase["name"] == "dispatch_reverse_departure")
    expected = np.asarray(destination["center_xyz"])[:2] + Rotation.from_quat(destination["rotation_xyzw"]).apply([0., -1.15, 0.])[:2]
    assert departure["xy"] == pytest.approx(expected)
    assert next(phase for phase in phases if phase["name"] == "face_spare_at_safe_far_station")["yaw"] == pytest.approx(math.pi/2-.2)
    named = {phase["name"]: phase for phase in phases}
    assert named["precise_loaded_dispatch_far_station"]["carry_radius_m"] == .75
    loaded_turn = named["loaded_face_dispatch_before_high_reach"]
    assert loaded_turn["translation_reference_xy"] == named["precise_loaded_dispatch_far_station"]["xy"]
    assert loaded_turn["translation_normal_xy"] == pytest.approx(
        [-math.sin(loaded_turn["yaw"]), math.cos(loaded_turn["yaw"])])
    spare_turn = named["face_spare_at_safe_far_station"]
    assert spare_turn["translation_reference_xy"] == named["spare_far"]["xy"]
    assert spare_turn["translation_normal_xy"] == pytest.approx(
        [-math.sin(spare_turn["yaw"]), math.cos(spare_turn["yaw"])])
    assert named["actual_loaded_preextend_far_gate"]["yaw_tolerance_rad"] == .006
    assert named["actual_loaded_dispatch_dock_gate"]["position_bounds_xy_m"] == [.007, .007]
    assert named["dispatch_dock"]["hold_entry_heading"]
    search = named["dispatch_loaded_extend"]["placement_search"]
    assert search["region"] == destination
    assert named["dispatch_loaded_lower_support"]["placement_binding"] == search["binding_id"]
    assert named["aim_fresh_old_tote"]["placement_binding"] == search["binding_id"]
    assert named["dispatch_reverse_departure"]["ignore_obstacle_ids"] == ["DispatchTable"]
    assert named["dispatch_loaded_withdraw_forks"]["placement_binding"] == search["binding_id"]
    # Geometry/IK adaptation keeps the source contact and acceptance envelopes.
    assert named["dispatch_loaded_lower_support"]["contact_position_envelope_m"] == .035
    assert named["dispatch_loaded_extend"]["rotation_tolerance_rad"] == .05
    spare_lift = named["empty_spare_lift_contact"]
    assert spare_lift["contact_limited_approach"] is True
    assert spare_lift["require_convergence"] is False
    assert spare_lift["contact_position_envelope_m"] == .05
    assert spare_lift["contact_rotation_envelope_rad"] == .20


def test_station_search_uses_measured_collider_and_checks_loaded_parking_stroke():
    station = {"center_xyz": [0., 0., 1.], "rotation_xyzw": [0., 0., 0., 1.]}
    navigation = {"bounds_xy": [[-4., -4.], [4., 4.]], "obstacles": [
        {"id": "actual_deck", "center_xyz": [0., 0., 1.], "dimensions_xyz": [1., .6, .1]}]}
    original = copy.deepcopy(navigation)
    approach = procedural.station_approach(navigation, station, minimum_dock=.6, parking_stroke_m=.15)
    assert approach["dock_distance_m"] > .6
    assert approach["dock_distance_m"] == pytest.approx(.74)
    assert len(approach["parking_stroke_route"]) == 2
    assert math.dist(*approach["parking_stroke_route"]) == pytest.approx(.15)
    assert math.dist(*approach["docking_route"]) <= 1.
    assert navigation == original
    reserved = procedural.station_approach(navigation, station, minimum_dock=.6,
                                          dock_stop_reserve_m=.035)
    toward_fixture = np.asarray(reserved["dock_xy"]) + [0., .035]
    assert recipe._point_free(toward_fixture, navigation, .42)
    assert reserved["dock_distance_m"] >= approach["dock_distance_m"] + .035 - 1e-9
    # A far point alone fits, but the loaded reverse stroke leaves this map.
    narrow = {"bounds_xy": [[-4., -2.], [4., 4.]], "obstacles": []}
    assert procedural.station_approach(narrow, station, minimum_dock=.7)["far_distance_m"] == 1.15
    with pytest.raises(ValueError, match="no short straight station approach"):
        procedural.station_approach(narrow, station, minimum_dock=.7, parking_stroke_m=.15)



@pytest.mark.parametrize("reverse", [False, True])
def test_measured_scan_pair_preorients_before_receipts_and_retains_same_posture(tote, profile, monkeypatch, reverse):
    source, spare = copy.deepcopy(tote), copy.deepcopy(tote)
    spare["id"] = "replacement_tote"
    source["rotation_xyzw"] = Rotation.from_euler("z", .4).as_quat().tolist()
    slot = {"center_xyz": [1., 2., .8], "rotation_xyzw": source["rotation_xyzw"],
            "label_local_pose": {"position": [.03, -.25, -.04], "normal_local": [0., -1., 0.]}}
    placed = {"position_xyz": [3., 1.5, 1.2], "rotation_xyzw": Rotation.from_euler("z", -.2).as_quat().tolist()}
    public = {"episode_seed": 12, "goal": {"slot_id": "slot"}, "workcell": {
        "regions": {"slot": slot}, "navigation": {"bounds_xy": [[-8, -8], [8, 8]], "obstacles": []}}}
    original = copy.deepcopy((public, profile, source, spare, placed))
    captured = {}
    plan = {"source_station_xy": [0., 0.], "destination_station_xy": [3., 0.],
            "first_yaw_rad": 2.9, "last_yaw_rad": 2.8, "reverse": reverse,
            "estimated_seconds": 14.5, "time_estimate_scope": "ranking heuristic; not measured runtime"}
    monkeypatch.setattr(procedural, "search_scan_station", lambda *a, **k: None)

    def pair(*args, labels, planning_limit_seconds):
        assert planning_limit_seconds == 45.
        captured["targets"], captured["labels"] = copy.deepcopy(args[-1]), copy.deepcopy(labels)
        return copy.deepcopy(plan)

    monkeypatch.setattr(procedural, "search_two_station_route", pair)
    phases = procedural._scan_phases(public, profile, source, spare, placed, source, from_xy=[0., -1.])
    assert (public, profile, source, spare, placed) == original
    names = [phase["name"] for phase in phases]
    assert names.index("lower_hands_scan_station_0") < names.index("orient_measured_scan_station_0")
    assert names.index("orient_measured_scan_station_0") < names.index("read_fresh_replacement")
    assert names.index("read_fresh_slot") < names.index("reach_measured_scan_station_1")
    assert names.index("orient_measured_scan_station_1") < names.index("read_fresh_old_tote")
    named = {phase["name"]: phase for phase in phases}
    assert named["reach_measured_scan_station_1"]["reverse"] is reverse
    assert named["orient_measured_scan_station_0"]["yaw"] == plan["first_yaw_rad"]
    assert named["orient_measured_scan_station_1"]["yaw"] == plan["last_yaw_rad"]
    assert all(phase["footprint_radius_m"] == .62 for phase in phases if phase["op"] == "rotate")
    from fede.eal.tiago_exchange_policy import TiagoPhasePolicy
    policy = TiagoPhasePolicy(profile, public["workcell"], phases)
    assert policy.phases == phases
    assert policy.phases[0]["scan_route_estimate"]["ttl_verified"] is False
    posture = [phase for phase in phases if phase["op"] == "joint_interpolate"]
    assert len(posture) == 1 and posture[0]["targets"] == captured["targets"]
    assert captured["labels"]["slot"] == procedural.label_geometry(slot)
    assert captured["labels"]["old_tote"] == procedural.label_geometry(source, placement=placed)
    reads = [phase for phase in phases if phase["op"] == "read_label"]
    assert [phase["entity_id"] for phase in reads] == [spare["id"], "slot", source["id"]]
    assert all(phase["timeout_s"] == 3. for phase in reads)
    assert [phase["op"] for phase in phases[-3:]] == ["scan_exchange", "confirm", "hold"]
    estimate = named["reach_measured_scan_station_0"]["scan_route_estimate"]
    assert estimate["ttl_verified"] is False and estimate["planning_limit_seconds"] == 45.


def test_measured_scan_route_budget_fails_without_extending_native_ttl(tote, profile, monkeypatch):
    slot = {"center_xyz": [1., 2., .8], "rotation_xyzw": [0., 0., 0., 1.],
            "label_local_pose": tote["label_local_pose"]}
    public = {"episode_seed": 12, "goal": {"slot_id": "slot"}, "workcell": {
        "regions": {"slot": slot}, "navigation": {"bounds_xy": [[-8, -8], [8, 8]], "obstacles": []}}}
    monkeypatch.setattr(procedural, "search_scan_station", lambda *a, **k: None)
    monkeypatch.setattr(procedural, "search_two_station_route", lambda *a, **k: {"estimated_seconds": 45.01})
    with pytest.raises(ValueError, match="feasibility_unknown.*planning budget"):
        procedural._scan_phases(public, profile, tote, tote, tote, tote, from_xy=[0., -1.])


def test_single_job_projects_an_allowed_top_spare_without_mutating_native_goal(monkeypatch):
    import fede.eal.tiago_exchange_program as recipe
    public={'goal':{'slot_id':'slot','old_bin_id':'old','destination_id':'destination',
        'reserve_id':'spare_stack','spare_bin_ids':['bottom','top','separate']},
        'workcell':{'nominal_totes':[{'id':'bottom','position_xyz':[0,0,.46]},
            {'id':'top','position_xyz':[0,0,.89]},{'id':'separate','position_xyz':[1,0,.46]}]}}
    original=copy.deepcopy(public)
    def capture(job,profile):
        assert job['goal']['spare_bin_ids']==['top']
        raise ValueError('captured projected planning job')
    monkeypatch.setattr(recipe,'choose_public_approach',capture)
    with pytest.raises(ValueError,match='captured projected'):
        procedural.build_phases(public,{})
    assert public==original
