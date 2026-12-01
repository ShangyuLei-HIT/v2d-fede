"""Scan-route geometry cannot manufacture native identities or freshness."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fede.eal.tiago_kinematics import TiagoKinematics
from fede.eal.tiago_scan_posture import low_hands_scan_targets
from fede.eal.tiago_scan_route import search_two_station_route

ROOT = Path(__file__).resolve().parents[2]


def test_two_station_plan_preserves_inputs_and_leaves_read_qualification_native():
    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    kin = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    navigation = {"bounds_xy": [[-6, -5], [6, 5]], "obstacles": []}
    joints = low_hands_scan_targets(profile)
    original = copy.deepcopy((profile, navigation, joints))
    plan = search_two_station_route(profile, kin, navigation, [-.35, 2.25, 1.017038],
        [2.5, 1.520259, 1.21109], joints)
    assert plan is not None
    assert (profile, navigation, joints) == original
    assert not plan["native_verified"] and not plan["ttl_verified"]
    for measurement in plan["measurements"].values():
        assert measurement["nominal_pass"]
        assert measurement["range_m"] <= 1.97
        assert measurement["facing_cosine"] >= .54
        assert measurement["head_limit_margin_rad"] >= .04
    assert plan["route"][0] == plan["source_station_xy"]
    assert plan["route"][-1] == plan["destination_station_xy"]



def test_measured_asymmetric_rotated_labels_use_their_normals_without_mutation():
    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    kin = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    targets = low_hands_scan_targets(profile)
    navigation = {"bounds_xy": [[-8, -8], [8, 8]], "obstacles": []}
    # Different heights, lateral offsets and independently yawed fixture faces.
    labels = {
        "replacement": {"position": [-2.20708, 1.45721, 1.07151], "normal": [0.04292637, -0.99907824, 0.]},
        "slot": {"position": [-2.20546, 1.41947, .78247], "normal": [0.04292637, -0.99907824, 0.]},
        "old_tote": {"position": [2.33498, .91483, 1.24810], "normal": [.05454238, -.99851146, 0.]},
    }
    rotation = Rotation.from_euler("z", 1.05)
    for label in labels.values():
        label["position"] = (rotation.apply(label["position"]) + [.4, -.7, 0.]).tolist()
        label["normal"] = rotation.apply(label["normal"]).tolist()
    original = copy.deepcopy((profile, navigation, targets, labels))
    plan = search_two_station_route(profile, kin, navigation, [0., 0., 1.], [4., 0., 1.],
                                    targets, labels=labels)
    assert plan is not None
    assert (profile, navigation, targets, labels) == original
    assert plan["estimated_seconds"] < 45.
    assert not plan["native_verified"] and not plan["ttl_verified"]
    for name, measured in plan["measurements"].items():
        toward_camera = np.asarray(measured["eye_xyz"]) - labels[name]["position"]
        expected = np.dot(toward_camera, labels[name]["normal"]) / np.linalg.norm(toward_camera)
        assert measured["facing_cosine"] == pytest.approx(expected)
        assert measured["nominal_pass"] and measured["facing_cosine"] >= .54
        assert .15 <= measured["range_m"] <= 1.97
        assert measured["head_limit_margin_rad"] >= .04
    assert plan["route_length_m"] == pytest.approx(sum(
        np.linalg.norm(np.asarray(b) - a) for a, b in zip(plan["route"], plan["route"][1:])))


@pytest.mark.parametrize("invalid", ["missing", "extra", "nan_position", "short_position", "zero_normal", "nonunit_normal", "vertical_normal"])
def test_measured_label_contract_rejects_malformed_geometry_before_planning(invalid):
    labels = {name: {"position": [0., 0., 1.], "normal": [0., -1., 0.]}
              for name in ("replacement", "slot", "old_tote")}
    if invalid == "missing":
        labels.pop("slot")
    elif invalid == "extra":
        labels["hidden"] = copy.deepcopy(labels["slot"])
    elif invalid == "nan_position":
        labels["slot"]["position"][0] = float("nan")
    elif invalid == "short_position":
        labels["slot"]["position"] = [0., 0.]
    else:
        labels["slot"]["normal"] = {"zero_normal": [0., 0., 0.],
            "nonunit_normal": [0., -2., 0.], "vertical_normal": [0., 0., 1.]}[invalid]
    with pytest.raises(ValueError, match="labels"):
        search_two_station_route({}, None, {}, [0., 0., 1.], [2., 0., 1.], {}, labels=labels)


def test_station_candidates_rotate_with_outward_normal_and_preserve_input_array():
    from fede.eal.tiago_scan_route import _stations

    nav = {"bounds_xy": [[-10, -10], [10, 10]], "obstacles": []}
    point, normal = np.array([1., 2., 1.]), np.array([0., -1., 0.])
    original = normal.copy()
    first = _stations(point, nav, normal)
    rotation = Rotation.from_euler("z", .8)
    second = _stations(rotation.apply(point), nav, rotation.apply(normal))
    expected = rotation.apply(np.c_[first, np.zeros(len(first))])[:, :2]
    assert np.asarray(second) == pytest.approx(expected)
    assert normal == pytest.approx(original)


def test_route_search_continues_past_first_fine_candidate_exceeding_planning_budget(monkeypatch):
    """Exercise search selection only; these stub measurements are not evidence."""
    import fede.eal.tiago_scan_route as module

    monkeypatch.setattr(module, "_stations", lambda point, *args: [np.asarray(point[:2])])
    monkeypatch.setattr(module, "astar_path", lambda first, last, *args, **kwargs: [first, last])
    estimates = iter([1., 2., 57.68, 42.96])  # Two coarse candidates, then their fine routes.
    def geometry(route, *args):
        return {"estimated_seconds": next(estimates), "source_station_xy": list(route[0]),
                "destination_station_xy": list(route[-1]), "first_yaw_rad": 0., "last_yaw_rad": 0.,
                "reverse": False}
    monkeypatch.setattr(module, "_route_geometry", geometry)
    measured = []
    def measure(*args):
        measured.append(True)
        return {"nominal_pass": True}
    monkeypatch.setattr(module, "_measure", measure)
    result = module._search_ranked_two_station_route({}, None, {"bounds_xy": [[-8, -8], [8, 8]], "obstacles": []},
        [0., 0., 1.], [3., 0., 1.], {}, planning_limit_seconds=45.)
    assert result["estimated_seconds"] == 42.96
    assert len(measured) == 3  # No head solve for the rejected 57.68 second route.
    assert not result["native_verified"] and not result["ttl_verified"]


def test_bounded_search_chooses_only_head_fk_valid_body_yaws_without_expanding_source_limits(monkeypatch):
    """Selection-only stub FK, explicitly not a physical/native witness."""
    import fede.eal.tiago_scan_route as module
    captured=[]
    monkeypatch.setattr(module,"_stations",lambda point,*args:[np.asarray(point[:2])])
    monkeypatch.setattr(module,"astar_path",lambda a,b,*args,**kwargs:[a,b])
    def measure(profile,kin,targets,xy,yaw,point,normal):
        captured.append(yaw)
        return {"nominal_pass":abs(yaw)<=1.15,"range_m":1.,"head_limit_margin_rad":.1}
    monkeypatch.setattr(module,"_measure",measure)
    profile={"joints":{"head_1_joint":{"control_limits":[-1.217,1.217]}}}
    plan=module.search_two_station_route(profile,None,{"bounds_xy":[[-8,-8],[8,8]],"obstacles":[]},
        [0.,0.,1.],[2.,0.,1.],{},planning_limit_seconds=45.)
    assert plan and plan['estimated_seconds']<=45.
    assert not plan['native_verified'] and not plan['ttl_verified']
    assert plan['heading_selection']=='finite_source_FK_feasible_body_head_pairs'
    assert all(-1.15-1e-10<=yaw<=1.15+1e-10 for yaw in captured)
