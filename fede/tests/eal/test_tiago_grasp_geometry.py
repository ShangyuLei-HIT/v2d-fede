"""Exact convex collision tests; no simulated grasp outcome is inferred."""
import json
from pathlib import Path

import numpy as np

from fede.eal.tiago_grasp_geometry import SourceHandGeometry, check_hand, convex_box_gap, tote_boxes

ROOT = Path(__file__).resolve().parents[2]


def cube(half=1.):
    return np.array([[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)])


def test_sat_detects_intersection_even_when_no_mesh_vertex_is_inside_the_box():
    points = cube()
    assert convex_box_gap(points, np.full(3, -.1), np.full(3, .1)) < 0
    assert convex_box_gap(points, [2., -.1, -.1], [3., .1, .1]) > .99


def test_box_part_identity_matches_authored_geometry_and_does_not_confuse_top_with_bottom():
    boxes = tote_boxes([.3000240898, .2002172661, .21403823856])
    assert boxes[3]["name"] == "end_top_-1" and boxes[8]["name"] == "end_top_1"
    assert boxes[2]["name"] == "end_lower_-1" and boxes[7]["name"] == "end_lower_1"
    assert abs(boxes[3]["min"][2] - .18353823856) < 1e-10
    assert abs(boxes[2]["max"][2] - .12253823856) < 1e-10


def test_closed_vertical_fork_fits_where_a_horizontal_closing_fork_hits_the_aperture_edges():
    geometry = SourceHandGeometry(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml")
    boxes = tote_boxes([.3000240898, .2002172661, .21403823856])
    wrist = np.array([-.2910240898 - .2, 0., .15303823856])
    horizontal_closing = np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]])
    vertical_closing = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
    assert check_hand(geometry.points("left", .003, wrist, horizontal_closing), boxes)
    assert not check_hand(geometry.points("left", .003, wrist, vertical_closing), boxes)


def test_real_narrow_parcel_fits_open_convex_fingers_and_both_fingers_close_on_it_above_floor():
    geometry = SourceHandGeometry(ROOT / "assets/robots/pal_tiago_dual/source/tiago_dual.xml")
    profile = json.loads((ROOT / "assets/robots/pal_tiago_dual/profile.json").read_text())
    parcel = [{"name": "authored_narrow_parcel", "index": 0,
        "min": np.array([-.08, -.02, 0.]), "max": np.array([.08, .02, .06])}]
    for side, rotation in (("left", np.eye(3)), ("right", np.diag([1., -1., -1.]))):
        opened = profile["joints"][profile["joint_groups"][side + "_gripper"][0]]["control_limits"][1]
        points = geometry.points(side, opened, np.array([0., 0., .3057]), rotation)
        assert not check_hand(points, parcel)
        assert min(p[:, 2].min() for p in points.values()) > .010
        closed = check_hand(geometry.points(side, 0., np.array([0., 0., .3057]), rotation), parcel)
        assert {c["hand_part"] for c in closed} == {
            f"gripper_{side}_left_finger_link", f"gripper_{side}_right_finger_link"}
