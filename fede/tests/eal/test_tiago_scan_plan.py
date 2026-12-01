"""Public station search cannot replace native barcode rays."""
import copy
import json
from pathlib import Path

from fede.eal.tiago_exchange_program import _fold_targets, _head_aim
from fede.eal.tiago_kinematics import TiagoKinematics
from fede.eal.tiago_scan_plan import search_shared_station

ROOT = Path(__file__).resolve().parents[2]


def inputs():
    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    kin = TiagoKinematics(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml", profile)
    return profile, kin, {"bounds_xy": [[-6, -5], [6, 5]], "obstacles": []}, _fold_targets(profile)


def test_station_uses_full_fold_circle_exact_head_fk_and_stricter_planning_margins():
    profile, kin, navigation, fold = inputs()
    before = copy.deepcopy((profile, navigation, fold))
    chosen = search_shared_station(profile, kin, navigation, [-.6, 1.65, 1.017038],
        [2.35, 1.140259, 1.21109], fold, _head_aim)
    assert chosen is not None
    assert chosen["footprint_radius_with_half_grid_m"] == .635
    assert chosen["native_first_hit_verified"] is False
    for measurement in chosen["measurements"].values():
        assert measurement["range_m"] <= 1.97
        assert measurement["facing_cosine"] >= .54
        assert measurement["aim_error_rad"] < .01
        assert measurement["head_limit_margin_rad"] >= .03
    assert (profile, navigation, fold) == before


def test_span_and_public_obstacles_can_rule_out_a_shared_station_without_fake_reads():
    profile, kin, navigation, fold = inputs()
    assert search_shared_station(profile, kin, navigation, [-2.2, 2., 1.017],
        [2.6, -.76, 1.211], fold, _head_aim) is None
    navigation["obstacles"] = [{"id": "screen", "center_xyz": [1., -.3, 1.],
        "dimensions_xyz": [4., 4., 2.]}]
    assert search_shared_station(profile, kin, navigation, [-.6, 1.65, 1.017038],
        [2.35, 1.140259, 1.21109], fold, _head_aim) is None
