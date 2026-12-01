"""Perspective framing regressions; no simulator or renderer is launched."""
import importlib.util
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools/render_eal_scene_review.py"
spec = importlib.util.spec_from_file_location("render_scene_review_test", TOOL)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def project(box, view):
    """Independent pinhole projection to normalized sensor coordinates."""
    points = np.array(list(product(*zip(*box, strict=True))))
    eye, target = np.array(view["eye"]), np.array(view["target"])
    forward = target-eye
    forward /= np.linalg.norm(forward)
    vertical = np.array([0., 0., 1.])
    if abs(forward @ vertical) > .99:
        vertical = np.array([0., 1., 0.])
    horizontal = np.cross(forward, vertical)
    horizontal /= np.linalg.norm(horizontal)
    vertical = np.cross(horizontal, forward)
    camera = (points-eye) @ np.column_stack([horizontal, vertical, forward])
    sensor = camera[:, :2] * view["focal_length_mm"] / camera[:, 2, None]
    ndc = sensor / (np.array([view["horizontal_aperture"], view["vertical_aperture"]]) / 2)
    return ndc, camera[:, 2]


def assert_fits(box, view):
    ndc, depth = project(box, view)
    assert depth.min() > .05
    assert depth.max() < 500.
    assert np.abs(ndc).max() <= .88+1e-7


def test_actual_v9_tall_cart_crops_before_fix_and_fits_afterward():
    box = [[2.6226703994, 3.3656066629, 0.], [3.1624686150, 4.0046724316, 1.0138498461]]
    old = {"eye": [2.0810002020, 2.6511985704, 1.0984102845],
           "target": [2.8925695072, 3.6851395472, .5069249231],
           "focal_length_mm": 30., "horizontal_aperture": 36., "vertical_aperture": 20.25}
    assert np.abs(project(box, old)[0][:, 1]).max() > 1.  # Matches cropped handle/caster in actual PNG.
    fixed = review.fit_camera_view(box, [-.62, -.79, .45])
    assert_fits(box, fixed)


@pytest.mark.parametrize("resolution", [(1920, 1080), (1080, 1920), (1024, 1024)])
@pytest.mark.parametrize("box,direction", [
    ([[-.2, -.3, 0.], [.2, .3, 3.4]], [1., -1., .4]),
    ([[-4., -2., 0.], [4., 2., .2]], [0., 0., 1.]),
    ([[-2., -3., -1.], [2., 3., 2.]], [1., .4, .25]),
])
def test_all_corners_fit_tall_wide_deep_boxes_at_real_aspect(resolution, box, direction):
    view = review.fit_camera_view(box, direction, resolution=resolution)
    assert_fits(box, view)
    assert view["horizontal_aperture"] / view["vertical_aperture"] == pytest.approx(resolution[0]/resolution[1])


def manifest():
    return {"entities": [
        {"entity_id": "TargetRack", "task_role": "shelf", "prim_path": "/World/Fixtures/TargetRack",
         "bounds": [[-2.8, 1.46, 0.], [.73, 2.91, 3.04]]},
        {"entity_id": "DispatchTable", "task_role": "fixture", "prim_path": "/World/Fixtures/DispatchTable",
         "bounds": [[1.34, .84, 0.], [3.27, 2.16, 1.02]]},
        {"entity_id": "clutter_001_cart", "task_role": "distractor", "prim_path": "/World/Clutter/cart",
         "bounds": [[2.62, 3.37, 0.], [3.17, 4.01, 1.02]]},
    ]}


def test_reverse_overview_stays_inside_wall_interior_and_includes_robot():
    data = manifest()
    context = {"room_xy": [[-5.675, -4.85], [5.675, 4.625]],
               "robot_bounds": {"/World/Robot": [[-1.2, -4.3, 0.], [1.2, -3.4, 1.5]]}}
    before = deepcopy((data, context))
    views = review.camera_views(data, context=context)
    assert (data, context) == before
    for view in views:
        assert np.all(np.asarray(view["eye"][:2]) >= context["room_xy"][0])
        assert np.all(np.asarray(view["eye"][:2]) <= context["room_xy"][1])
        assert_fits(view["framing"]["subject_bounds"], view)
        assert view["framing"]["occlusion_verified"] is False
    reverse = next(v for v in views if v["name"] == "overview_reverse")
    assert reverse["framing"]["subject_bounds"][0][1] <= -4.3
    assert reverse["eye"][1] <= 4.625  # Actual v9 reverse eye Y=6.55856 was behind the wall.


def test_tall_box_room_clamp_refits_height_instead_of_invalidating_projection():
    box = [[-.7, -.7, 0.], [.7, .7, 4.]]
    view = review.fit_camera_view(box, [1., -1., .2], room_xy=[[-1., -1.], [1., 1.]])
    assert_fits(box, view)
    assert view["eye"][2] > 4.


def test_dedicated_robot_inspection_keeps_both_feet_and_head_in_frame():
    robot = [[-.4, -2., 0.], [.2, -1.4, 1.35]]
    views = review.camera_views(manifest(), context={"robot_bounds": {"/World/Robot": robot}})
    view = next(v for v in views if v["name"] == "robot_full_body_00")
    assert view["framing"]["subject_bounds"] == robot
    assert_fits(robot, view)
    assert [r["prim_path"] for r in view["occlusion_proposal"]["targets"]] == ["/World/Robot"]
    assert view["framing"]["occlusion_verified"] is False
    assert {"overview_front", "overview_diagonal", "overview_reverse"} <= {v["name"] for v in views}


@pytest.mark.parametrize("kwargs", [
    {"bounds": [[0., 0., 0.], [-1., 1., 1.]]},
    {"bounds": [[0., 0., 0.], [1., np.nan, 1.]]},
    {"outward": [0., 0., 0.]}, {"focal_length": 0.}, {"resolution": (100, 0)},
    {"horizontal_aperture": np.inf}, {"margin": .7},
    {"room_xy": [[2., 2.], [3., 3.]]},
])
def test_invalid_geometry_optics_or_room_is_rejected(kwargs):
    params = {"bounds": [[-.5, -.5, 0.], [.5, .5, 1.]], "outward": [1., -1., .5], **kwargs}
    with pytest.raises(ValueError):
        review.fit_camera_view(**params)


def boundary_shell():
    return {"/World/Environment/BackWall": [[-6., 4.775, 0.], [6., 4.925, 4.5]],
            "/World/Environment/SideWalln5": [[-5.975, -5., 0.], [-5.825, 5., 4.5]],
            "/World/Environment/SideWall5": [[5.825, -5., 0.], [5.975, 5., 4.5]]}


def test_explicit_boundary_shell_yields_measured_interior():
    room, model = review.room_interior([[-6., -5., -.1], [6., 5., 0.]], boundary_shell())
    assert np.allclose(room, [[-5.675, -4.85], [5.675, 4.625]])
    assert model == "measured_axis_aligned_EAL_three_boundary_walls"


def test_open_sorting_floor_and_fixture_walls_do_not_become_room_constraints():
    floor = [[-5., -5., -.1], [5., 5., 0.]]
    walls = {"/World/Fixtures/feed_splayed_wall": [[-1., -1., 0.], [1., 1., .6]],
             "/World/Environment/WallArt": [[0., 0., 0.], [.1, 3., 2.]]}
    room, model = review.room_interior(floor, walls)
    assert room is None
    assert model.startswith("open_stage")
    views = review.camera_views(manifest(), context={"room_xy": room, "floor_bounds": floor})
    assert all(v["framing"]["room_constraint"] == "unavailable" for v in views)
    for view in views:
        assert_fits(view["framing"]["subject_bounds"], view)


def test_interior_partition_cannot_masquerade_as_boundary_wall():
    walls = boundary_shell()
    walls["/World/Environment/BackWall"] = [[-6., .1, 0.], [6., .25, 4.5]]
    room, model = review.room_interior([[-6., -5., -.1], [6., 5., 0.]], walls)
    assert room is None
    assert model == "unverified_boundary_wall_geometry"


def test_partial_shell_remains_unverified_instead_of_cropping_valid_floor_space():
    walls = boundary_shell()
    walls.pop("/World/Environment/SideWall5")
    room, _ = review.room_interior([[-6., -5., -.1], [6., 5., 0.]], walls)
    assert room is None


def test_sorting_scanner_camera_empty_usd_bound_is_not_renderable_geometry():
    data = manifest()
    data["entities"].append({"entity_id": "scanner", "task_role": "scanner", "collision": [],
                             "bounds": [[3.402823466e38]*3, [-3.402823466e38]*3]})
    rows, excluded = review.review_entity_rows(data)
    assert len(rows) == 3
    assert excluded == [{"entity_id": "scanner", "reason": "non_renderable_camera_empty_USD_bound"}]
    assert len(review.camera_views(data)) == 6


def test_empty_asset_bound_is_an_error_even_without_collision_records():
    data = manifest()
    data["entities"][0]["bounds"] = [[3.402823466e38]*3, [-3.402823466e38]*3]
    with pytest.raises(ValueError):
        review.camera_views(data)


def occlusion_target():
    return {"entity_id": "belt", "prim_path": "/World/Fixtures/belt",
            "bounds": [[-.5, -.5, .7], [.5, .5, .8]]}


def test_foreground_rack_changes_proposal_without_relaxing_frustum_or_room():
    target = occlusion_target()
    rack = {"prim_path": "/World/Clutter/rack", "bounds": [[-1., -1.8, 0.], [1., -1.2, 2.2]]}
    original = review.fit_camera_view(target["bounds"], [0., -1., .4], room_xy=[[-4., -4.], [4., 4.]])
    blocked = review.aabb_occlusion_proposal(original["eye"], [target], [rack])
    assert blocked["worst_target_blocked_fraction"] > .5
    proposed = review.propose_camera_view(target["bounds"], [0., -1., .4], [target], [rack],
                                         room_xy=[[-4., -4.], [4., 4.]])
    assert_fits(target["bounds"], proposed)
    assert proposed["occlusion_proposal"]["worst_target_blocked_fraction"] < blocked["worst_target_blocked_fraction"]
    assert proposed["occlusion_proposal"]["native_mesh_raycast_performed"] is False
    assert proposed["framing"]["occlusion_verified"] is False
    assert np.all(np.abs(proposed["eye"][:2]) <= 4.)


def test_thin_occluder_blocks_but_geometry_behind_target_does_not():
    target = occlusion_target()
    eye = np.array([0., -4., 1.])
    thin = {"prim_path": "/World/Panel", "bounds": [[-2., -2., 0.], [2., -2., 3.]]}
    behind = {"prim_path": "/World/Behind", "bounds": [[-2., 2., 0.], [2., 2.1, 3.]]}
    assert review.aabb_occlusion_proposal(eye, [target], [thin])["worst_target_blocked_fraction"] == 1.
    assert review.aabb_occlusion_proposal(eye, [target], [behind])["worst_target_blocked_fraction"] == 0.


def test_target_mesh_subtree_is_excluded_but_another_target_can_occlude():
    target = occlusion_target()
    own_mesh = {"prim_path": target["prim_path"] + "/Mesh", "bounds": target["bounds"]}
    other = {"entity_id": "feed", "prim_path": "/World/Fixtures/feed",
             "bounds": [[-2., -2., 0.], [2., -1., 2.]]}
    eye = [0., -4., 1.]
    assert review.aabb_occlusion_proposal(eye, [target], [own_mesh])["worst_target_blocked_fraction"] == 0.
    assert review.aabb_occlusion_proposal(eye, [target], [own_mesh, other])["worst_target_blocked_fraction"] == 1.


def test_zero_thickness_surface_still_gets_meaningful_face_samples():
    samples = review.visible_face_samples([[-1., -1., .8], [1., 1., .8]], [0., 0., 4.])
    assert len(samples) == 9
    assert np.all(samples[:, 2] == .8)


def test_industrial_hall_bounds_are_not_limited_to_original_task_floor():
    walls = {"/World/IndustrialHall/WallLeft": [[-17.2, -17.2, 0.], [-17., 17.2, 9.]],
             "/World/IndustrialHall/WallRight": [[17., -17.2, 0.], [17.2, 17.2, 9.]],
             "/World/IndustrialHall/WallFront": [[-17., -17.2, 0.], [17., -17., 9.]],
             "/World/IndustrialHall/WallBack": [[-17., 17., 0.], [17., 17.2, 9.]]}
    assert np.allclose(review.industrial_hall_interior(walls), [[-16.85, -16.85], [16.85, 16.85]])
    walls.pop("/World/IndustrialHall/WallFront")
    assert review.industrial_hall_interior(walls) is None


@pytest.mark.parametrize("hit,classification", [
    (None, "unknown_no_mesh_hit"),
    ({"valid": False}, "unknown_no_mesh_hit"),
    ({"valid": True, "prim_path": "/World/Fixtures/belt/Mesh", "distance_m": 3.5}, "target_mesh_first_hit"),
    ({"valid": True, "prim_path": "/World/Rack", "distance_m": 2.}, "potential_blocker_first_hit"),
    ({"valid": True, "prim_path": "/World/Wall", "distance_m": 12.}, "unknown_hit_beyond_target"),
])
def test_native_ray_requires_actual_target_hit_and_uses_full_camera_distance(hit, classification):
    assert review.classify_native_ray(occlusion_target(), [0., -.5, .75], [0., -4., .75], hit) == classification
