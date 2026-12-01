"""Detached CPU information/provenance contracts; never physical grasp evidence."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


HERE = Path(__file__).resolve()
SOURCE = next(parent / "src/fede/eal/logistics_skills.py" for parent in HERE.parents
              if (parent / "src/fede/eal/logistics_skills.py").is_file())
ROOT = next((p for p in HERE.parents if (p/"pyproject.toml").is_file() and (p/"src/fede").is_dir()),
            Path("/workspace/fede"))
MAIN = ROOT / "src/fede/eal/logistics_skills.py"


def load_source(path, name):
    spec = importlib.util.spec_from_file_location("fede.eal." + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LogisticsSkills


@pytest.fixture
def classes():
    return (load_source(SOURCE, "world_geometry_grasp_shadow"),
            load_source(MAIN, "world_geometry_grasp_original"))


def box_corners():
    return [[x, y, z] for x in [-.0325, .0325]
            for y in [-.04, .04] for z in [.5, .7112]]


def detached(cls, *, profile="offline_data_engine"):
    names = [arm + str(i) for arm in ("left", "right") for i in range(7)]
    names += ["left_finger", "right_finger"]
    q = np.zeros(len(names))
    read_count = [0]
    body = {"corners": box_corners(), "position": [0., 0., .6056],
            "quaternion_wxyz": [1., 0., 0., 0.]}
    world = {"objects": {"target": deepcopy(body), "other": deepcopy(body)}}
    controller = SimpleNamespace(
        arm_names={arm: [arm + str(i) for i in range(7)] for arm in ("left", "right")},
        hand_q={"left": np.array([14]), "right": np.array([15])},
        closed={"left": np.array([0.]), "right": np.array([0.])})
    labels = np.array([[1, 1, 1, 1], [1, 1, 1, 1],
                       [2, 2, 2, 2], [2, 2, 2, 2]])
    depth = np.array([[.5, .51, .52, .53], [.54, .55, .56, .57],
                      [.58, .59, .60, .61], [.62, .63, .64, .65]])
    native = SimpleNamespace(
        time=12., articulation=SimpleNamespace(dof_names=names, get_joint_positions=lambda: q.copy()),
        controller=controller, label_ids={"target": 1, "other": 2},
        manifest={"objects": {identity: {"kind": "box", "label": identity + " parcel",
                                            "corners_local": (np.asarray(box_corners()) - [0., 0., .6056]).tolist()}
                              for identity in ("target", "other")}},
        pelvis=SimpleNamespace(get_world_pose=lambda: (np.zeros(3), np.array([1., 0., 0., 0.]))))

    def snapshot():
        return SimpleNamespace(time=native.time, labels=labels.copy(), depth=depth.copy(),
                               rgb=np.zeros((4, 4, 3), dtype=np.uint8),
                               intrinsics=np.array([[10., 0., 0.], [0., 10., 0.], [0., 0., 1.]]),
                               world_camera=np.eye(4))

    def evaluation_state():
        read_count[0] += 1
        return deepcopy(world)

    def forbidden_command(command):
        raise AssertionError("A grasp geometry query must not issue native commands")

    native.snapshot = snapshot
    native.evaluation_state = evaluation_state
    backend = SimpleNamespace(native=native)
    if profile is not None:
        backend.budget_guard = SimpleNamespace(agent_profile=profile)
    owner = SimpleNamespace(_backend=backend,
                            _knowledge={"robot_profile": {"id": "pal_tiago_dual"}},
                            command=forbidden_command)
    api = cls(owner)
    api._end_pose = lambda arm: np.eye(4)
    mask = api.segment_text("head", "target")["masks"][0]
    return SimpleNamespace(api=api, native=native, owner=owner, mask=mask,
                           world=world, read_count=read_count, q=q, labels=labels, depth=depth)


def world_query(fixture, **kwargs):
    return fixture.api.generate_grasps("head", fixture.mask, arm="right", max_candidates=32,
                                      geometry_source="world_fact_box_corners", object_id="target", **kwargs)


def test_default_and_explicit_sensor_source_match_original_main_exactly(classes):
    shadow_cls, original_cls = classes
    shadow, original = detached(shadow_cls), detached(original_cls)
    actual = shadow.api.generate_grasps("head", shadow.mask, arm="right", max_candidates=32)
    expected = original.api.generate_grasps("head", original.mask, arm="right", max_candidates=32)
    assert actual == expected
    assert shadow.api.generate_grasps("head", shadow.mask, arm="right", max_candidates=32,
                                     geometry_source="mask_pointcloud") == expected
    assert shadow.read_count == original.read_count == [0]


@pytest.mark.parametrize("profile", [None, "online_runtime", "aspire_reference", "ASPIRE", ""])
def test_forbidden_profiles_reject_before_world_state_read(classes, profile):
    fixture = detached(classes[0], profile=profile)
    with pytest.raises(ValueError):
        world_query(fixture)
    assert fixture.read_count == [0]


@pytest.mark.parametrize("fault", ["unknown_identity", "other_identity_mask", "partial_mask", "stale_mask",
                                  "wrong_type", "provider_backend", "unknown_source", "sensor_object_id"])
def test_identity_type_backend_and_source_contracts_reject(classes, fault):
    fixture = detached(classes[0])
    kwargs = {}
    if fault == "unknown_identity":
        fixture.native.manifest["objects"].pop("target")
    elif fault == "other_identity_mask":
        fixture.mask = fixture.api.segment_text("head", "other")["masks"][0]
    elif fault == "partial_mask":
        # Keep enough depth points to reach the independent identity gate.
        fixture.mask["runs"] = [[0, 4]]
    elif fault == "stale_mask":
        fixture.native.time += .004
    elif fault == "wrong_type":
        fixture.native.manifest["objects"]["target"]["kind"] = "cylinder"
    elif fault == "provider_backend":
        kwargs["backend"] = "contact-graspnet"
    with pytest.raises(ValueError):
        if fault == "unknown_source":
            fixture.api.generate_grasps("head", fixture.mask, geometry_source="invented")
        elif fault == "sensor_object_id":
            fixture.api.generate_grasps("head", fixture.mask, geometry_source="mask_pointcloud", object_id="target")
        else:
            world_query(fixture, **kwargs)
    assert fixture.read_count == [0]


@pytest.mark.parametrize("fault", ["missing_object", "missing_corners", "seven_corners", "nonfinite", "flat", "duplicate"])
def test_malformed_measured_world_geometry_is_rejected(classes, fault):
    fixture = detached(classes[0])
    target = fixture.world["objects"]["target"]
    if fault == "missing_object":
        fixture.world["objects"].pop("target")
    elif fault == "missing_corners":
        target.pop("corners")
    elif fault == "seven_corners":
        target["corners"] = target["corners"][:7]
    elif fault == "nonfinite":
        target["corners"][0][0] = float("nan")
    elif fault == "flat":
        for point in target["corners"]:
            point[2] = .5
    elif fault == "duplicate":
        target["corners"][-1] = target["corners"][0].copy()
    with pytest.raises((ValueError, KeyError)):
        world_query(fixture)
    assert fixture.read_count == [1]


def test_world_prior_keeps_sensor_lineage_and_does_not_mutate_state(classes):
    fixture = detached(classes[0])
    before_world, before_mask = deepcopy(fixture.world), deepcopy(fixture.mask)
    before_q, before_labels, before_depth = fixture.q.copy(), fixture.labels.copy(), fixture.depth.copy()
    sensor = fixture.api.mask_to_point_cloud(fixture.mask, "head", "world")
    sensor_hash = "sha256:" + hashlib.sha256(np.asarray(sensor["points"], dtype="<f8").tobytes()).hexdigest()
    result = world_query(fixture)
    assert result["ok"] is True and result["grasps"]
    assert result["cloud_timestamp_s"] == sensor["timestamp_s"]
    assert result["cloud_point_count"] == len(sensor["points"])
    assert result["cloud_sha256"] == sensor_hash
    assert result["source_mask_sha256"] == sensor["source_mask_sha256"]
    assert result["geometry_source"] == "world_fact_box_corners" and result["uses_world_fact"] is True
    assert result["generation_point_count"] == 8
    assert result["world_geometry"]["point_count"] == 8
    assert result["world_geometry"]["native_time_s"] == fixture.native.time
    assert result["world_geometry"]["information_channel"] == "world_fact"
    assert result["world_geometry"]["agent_profile"] == "offline_data_engine"
    assert result["world_geometry"]["object_id"] == "target"
    assert result["world_geometry"]["corners_world_m"] == before_world["objects"]["target"]["corners"]
    assert result["generation_geometry_sha256"] != result["cloud_sha256"]
    assert result["generation_geometry_sha256"] == result["world_geometry"]["points_sha256"]
    assert result["sensor_geometry_receipt"] == {
        "information_channel": "robot_observable", "source": sensor["source"],
        "timestamp_s": sensor["timestamp_s"], "point_count": len(sensor["points"]),
        "cloud_sha256": sensor_hash, "source_mask_sha256": sensor["source_mask_sha256"]}
    for candidate in result["grasps"]:
        assert candidate["geometry_source"] == "world_fact_box_corners"
        assert candidate["uses_world_fact"] is True
        assert candidate["source_object_id"] == "target"
        assert candidate["geometry_native_time_s"] == fixture.native.time
        assert candidate["generation_geometry_sha256"] == result["generation_geometry_sha256"]
        assert candidate["grasp_verified"] is candidate["collision_verified"] is False
        assert candidate["native_reachability_verified"] is False
    assert result["grasp_verified"] is result["collision_verified"] is False
    assert result["native_reachability_verified"] is False
    assert fixture.world == before_world and fixture.mask == before_mask
    assert fixture.native.time == 12. and fixture.read_count == [1]
    np.testing.assert_array_equal(fixture.q, before_q)
    np.testing.assert_array_equal(fixture.labels, before_labels)
    np.testing.assert_array_equal(fixture.depth, before_depth)


def test_formal_capabilities_disclose_explicit_prior_without_changing_prompt(classes, monkeypatch):
    import fede.eal.logistics_skills as installed_skills
    from fede.eal.offline_cap import CONTRACT as original_prompt

    monkeypatch.setattr(installed_skills, "LogisticsSkills", classes[0])
    path = SOURCE.with_name("offline_cap.py")
    spec = importlib.util.spec_from_file_location("fede.eal.world_geometry_metadata_shadow", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    api = module.SortingDataEngineAPI(SimpleNamespace(), SimpleNamespace(), {}, HERE.parent)
    metadata = api.capabilities()
    signature = metadata["tools"]["generate_grasps"]
    assert "geometry_source='mask_pointcloud'" in signature and "object_id=None" in signature
    contract = metadata["grasp_pose_contract"]["native_geometry_source"]
    assert contract["default"] == "mask_pointcloud"
    assert contract["explicit_offline_option"] == "world_fact_box_corners"
    assert contract["object_id_required_for"] == "world_fact_box_corners"
    assert "host_budget_guard.agent_profile=offline_data_engine" in contract["authorization"]
    assert "online_runtime" in contract["authorization"] and "aspire_reference" in contract["authorization"]
    assert "before world reads" in contract["authorization"]
    assert "native semantic identity" in contract["scope"] and "rigid-box corners" in contract["scope"]
    assert "original hash/time/count" in contract["provenance"]
    assert "world geometry separately" in contract["provenance"]
    assert "unverified" in contract["candidates"]
    assert metadata["grasp_pose_contract"]["grasp_verified"] is False
    assert metadata["grasp_pose_contract"]["collision_verified"] is False
    assert metadata["grasp_pose_contract"]["native_reachability_verified"] is False
    assert module.CONTRACT == original_prompt
