"""Oriented procedural task regions and unchanged legacy world-aligned regions."""
import copy
import math

import pytest
from test_tote_exchange import fixture, state

from fede.eal.tasks import evaluate_tote_exchange, validate_scene_binding
from fede.eal.tasks.tote_exchange import _placement, _region_contains


def rotate_point(point, yaw, translation):
    c, s = math.cos(yaw), math.sin(yaw)
    return [c * point[0] - s * point[1] + translation[0],
            s * point[0] + c * point[1] + translation[1], point[2]]


def transform(spec, samples, yaw, translation):
    spec, samples = copy.deepcopy(spec), copy.deepcopy(samples)
    quaternion = [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]
    for region in spec["regions"].values():
        region["center_xyz"] = rotate_point(region["center_xyz"], yaw, translation)
        region.update(rotation_xyzw=quaternion[:], yaw_rad=yaw)
    for sample in samples:
        for category in ("bins", "products"):
            for body in state(sample)[category].values():
                body["position"] = rotate_point(body["position"], yaw, translation)
                body["quaternion_xyzw"] = quaternion[:]
    return spec, samples


def manifest(spec, samples):
    initial = state(samples[0])
    result = {"variant": "base", "task_spec": spec,
              **{key: copy.deepcopy(spec[key]) for key in ("regions", "bin_geometry", "product_geometry")}}
    for category in ("bins", "products"):
        result[category] = [{"id": name, "position_xyz": body["position"],
                             "rotation_xyzw": body["quaternion_xyzw"]}
                            for name, body in initial[category].items()]
    return result


@pytest.mark.parametrize("local,expected", [([.05, .01, 1.], True), ([.01, .05, 1.], False)])
def test_anisotropic_region_uses_actual_rotated_axes(local, expected):
    region = {"center_xyz": [0., 0., 1.], "half_extents_xyz": [.06, .02, .025],
              "rotation_xyzw": [0., 0., math.sqrt(.5), math.sqrt(.5)], "yaw_rad": math.pi / 2}
    assert _region_contains(rotate_point(local, math.pi / 2, [0., 0.]), region) is expected


def test_yaw_only_historical_regions_retain_world_aligned_bounds():
    spec, samples = fixture()
    region = {"center_xyz": [0., 0., 1.], "half_extents_xyz": [.06, .02, .025], "yaw_rad": math.pi / 2}
    body = copy.deepcopy(state(samples[0])["bins"]["loaded_tote"])
    body.update(position=[.05, .01, 1.], quaternion_xyzw=[0., 0., math.sqrt(.5), math.sqrt(.5)])
    assert _placement(body, region, "target_slot", spec["thresholds"], slot=True)
    body["position"] = [-.01, .05, 1.]
    assert not _placement(body, region, "target_slot", spec["thresholds"], slot=True)


@pytest.mark.parametrize("yaw", [math.pi / 2, -.41, 2.7])
@pytest.mark.parametrize("outside", [False, True])
def test_complete_grader_preserves_local_placement_after_rigid_scene_transform(yaw, outside):
    spec, samples = fixture()
    spec["regions"]["old_tote_destination"]["half_extents_xyz"] = [.08, .02, .02]
    for sample in samples[2:]:
        delta = .081 if outside else .07
        state(sample)["bins"]["loaded_tote"]["position"][0] += delta
        for product in state(sample)["products"].values():
            product["position"][0] += delta
    before = evaluate_tote_exchange(samples, spec)
    rotated_spec, rotated_samples = transform(spec, samples, yaw, [2.1, -3.2])
    after = evaluate_tote_exchange(rotated_samples, rotated_spec)
    assert before["task_success"] is (not outside)
    assert after["task_success"] == before["task_success"]
    assert after["conditions"] == before["conditions"]
    assert rotated_spec["thresholds"] == spec["thresholds"]


def test_authored_binding_uses_the_same_local_region_as_native_grader():
    spec, samples = fixture()
    spec["regions"]["target_slot"]["half_extents_xyz"] = [.06, .02, .02]
    for body in [state(samples[0])["bins"]["loaded_tote"], *state(samples[0])["products"].values()]:
        body["position"][0] += .05
        body["position"][1] += .01
    spec, samples = transform(spec, samples, math.pi / 2, [3., -2.])
    assert validate_scene_binding(manifest(spec, samples))["valid"]
    state(samples[0])["bins"]["loaded_tote"]["position"][0] -= .03
    assert not validate_scene_binding(manifest(spec, samples))["valid"]


@pytest.mark.parametrize("rotation,yaw", [([0., 0., 0., 0.], 0.), ([0., 0., 0., 1.], .2)])
def test_invalid_or_inconsistent_explicit_region_frame_fails_binding(rotation, yaw):
    spec, samples = fixture()
    spec["regions"]["old_tote_destination"].update(rotation_xyzw=rotation, yaw_rad=yaw)
    assert not validate_scene_binding(manifest(spec, samples))["valid"]
