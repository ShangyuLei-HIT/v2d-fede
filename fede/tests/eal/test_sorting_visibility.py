"""Actual-pixel contract unit fixtures; these are not native visibility evidence."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.backends.isaac_sorting import IsaacSortingBackend, NativeSortingTrace
from fede.eal.native_media import validate_native_media
from fede.eal.recorder import BundleRecorder
from fede.eal.sorting_visibility import SCHEMA, parcel_pixel_measurements, write_visibility_evidence
from tools.run_tote_exchange_eal import write_native_media


def fixture():
    labels = np.zeros((6, 8), dtype=np.int32)
    labels[1:4, 2:6] = 1
    labels[0, 0] = -1  # Actual native robot-class convention.
    depth = np.ones((6, 8), dtype=np.float32)
    return SimpleNamespace(rgb=np.ones((6, 8, 3), dtype=np.uint8), labels=labels, depth=depth,
        intrinsics=np.array([[6., 0, 4.], [0, 6., 3.], [0, 0, 1.]]), world_camera=np.eye(4), time=10.)


def backend(frame):
    result = object.__new__(IsaacSortingBackend)
    result.native = SimpleNamespace(snapshot=lambda: frame, time=10.,
        settings=SimpleNamespace(physics=SimpleNamespace(timestep=.01)), _camera_local=np.eye(4),
        label_ids={"parcel": 1, "hidden_parcel": 2},
        manifest={"objects": {"parcel": {}, "hidden_parcel": {}}, "robot": {"camera_prim": "/World/Robot/torso_link/ego"}},
        evaluation_state=lambda: {"qpos": [0.] * 8, "qvel": [0.] * 7})
    result.frames, result.depth_frames, result.deliveries = [], [], []
    result.task_id, result.target = "physical_sorting_v2", None
    result.semantic_frames, result.evaluator_visibility = [], []
    return result


def test_same_native_snapshot_evidence_is_detached_and_never_sent_to_actor():
    frame = fixture()
    b, trace = backend(frame), NativeSortingTrace("attempt")
    actor = b._capture_media(trace, delivered=True)
    assert set(actor) == {"sample_id", "sim_time", "rgb", "depth", "camera_calibration", "joint_positions", "joint_velocities", "job_instruction"}
    assert actor['job_instruction']=={'task_id':'physical_sorting_v2','operation':'clear_supply_trough'}
    assert set(trace.media[1000]) == {"ego_image", "ego_depth", "camera_calibration", "job_instruction"}
    row = b.evaluator_visibility[0]
    assert row["physics_tick"] == b.deliveries[0]["physics_tick"] == 1000
    assert row["sim_time"] == b.deliveries[0]["sim_time"] == frame.time
    assert row["parcels"][0]["visible_pixels"] == row["parcels"][0]["valid_depth_pixels"] == 12
    assert row["parcels"][0]["native_click_pixel_support"]
    assert row["parcels"][0]["manipulation_readability"] == "not_certified"
    assert row["parcels"][1]["observation_state"] == "not_observed_reason_unresolved"
    assert row["parcels"][1]["exact_visible_surface_fraction"] is None
    b._capture_media(trace, delivered=False)
    assert len(b.semantic_frames) == len(b.evaluator_visibility) == 1
    frame.labels[:] = 2; frame.world_camera[0, 3] = 99
    b.native.label_ids["parcel"] = 99
    actor["rgb"][:] = 99; actor["depth"][:] = 99
    assert b.semantic_frames[0][1][1, 2] == 1
    assert row["world_camera_optical_matrix"][0][3] == 0
    assert row["label_ids"]["parcel"] == 1
    assert b.depth_frames[0][1][0, 0] == b.frames[0][1][0, 0, 0] == 1


def test_visible_pixels_are_not_bbox_area_or_valid_depth_counts():
    f = fixture(); f.labels[:] = 0; f.labels[0, 0] = f.labels[5, 7] = 1
    f.depth[0, 0] = np.nan
    row = parcel_pixel_measurements(f.labels, f.depth, {"parcel": 1}, ["parcel"])[0]
    assert row["visible_pixels"] == 2 and row["valid_depth_pixels"] == 1
    assert row["visible_pixel_bounds_uv_exclusive"] == [0, 0, 8, 6]
    assert row["valid_depth_fraction_of_visible_pixels"] == .5
    assert row["touches_image_border"] and not row["native_click_pixel_support"]


@pytest.mark.parametrize("fault", ["unmapped", "ambiguous", "missing_parcel", "float_labels", "wrong_shape", "wrong_time", "wrong_pose"])
def test_capture_refuses_missing_or_inconsistent_native_evidence(fault):
    f = fixture(); b = backend(f)
    if fault == "unmapped": f.labels[0, 0] = 99
    elif fault == "ambiguous": b.native.label_ids["hidden_parcel"] = 1
    elif fault == "missing_parcel": b.native.label_ids.pop("parcel")
    elif fault == "float_labels": f.labels = f.labels.astype(float)
    elif fault == "wrong_shape": f.labels = f.labels[:2]
    elif fault == "wrong_time": f.time = 9.
    else: f.world_camera[0, 0] = 2.
    with pytest.raises((ValueError, RuntimeError)):
        b._capture_media(NativeSortingTrace("attempt"), delivered=False)
    assert not b.frames and not b.evaluator_visibility


def seal(root, fault=None, *, offline=False):
    f = fixture(); b = backend(f); trace = NativeSortingTrace("attempt")
    b._capture_media(trace, delivered=False)
    row = {"sample_id": "attempt:b0:s000000000", "physics_tick": 1000, "local_tick": 0,
        "sim_time": 10., "robot_observable": deepcopy(trace.media[1000]),
        "availability": {"ego_image": True, "ego_depth": True}}
    result = {"observations": [row], "media_delivery": b.deliveries,
        "policy_observation_consumed": False, "policy_observation_sample_ids": [],
        "evaluator_ego_visibility_schema": SCHEMA, "evaluator_ego_visibility": b.evaluator_visibility}
    if offline:
        result["policy_observation_channels"] = ["world_fact", "robot_observable"]
    visibility = b.evaluator_visibility
    if fault == "count": visibility[0]["parcels"][0]["visible_pixels"] = 48
    elif fault == "tick": visibility[0]["physics_tick"] += 1
    elif fault == "pose": visibility[0]["world_camera_optical_matrix"][0][0] = 0.
    elif fault == "missing": visibility.clear()
    elif fault == "unsafe": visibility[0]["semantic_labels"]["ref"] = "../private.npy"
    elif fault == "pixels": b.semantic_frames[0][1][1, 2] = 0
    elif fault == "claim": visibility[0]["native_visibility_certification"] = "passed"
    rec = BundleRecorder(root, "bundle")
    rec.append_jsonl_batch("observations.jsonl", [row])
    rec.append_jsonl_batch("ego_delivery.jsonl", b.deliveries)
    write_visibility_evidence(rec, visibility)
    rec.write_json("execution_result.json", result, validate=False)
    write_native_media(rec, b.frames, [*b.depth_frames, *b.semantic_frames])
    rec.seal()
    return rec.final_path


def test_sealed_evaluator_pixels_are_recomputed_without_visibility_certification(tmp_path):
    path = seal(tmp_path)
    receipt = validate_native_media(path, task="logistics_sorting")
    report = receipt["evaluator_ego_visibility"]
    assert report["status"] == "passed" and report["capture_count"] == 1
    assert report["actor_ground_truth_delivery"] is False
    assert report["native_visibility_certification"] == "not_issued"


def test_offline_visibility_report_does_not_claim_robot_only_information(tmp_path):
    receipt = validate_native_media(seal(tmp_path, offline=True), task="logistics_sorting")
    assert receipt["evaluator_ego_visibility"]["actor_ground_truth_delivery"] is True


@pytest.mark.parametrize("fault", ["count", "tick", "pose", "missing", "unsafe", "pixels", "claim"])
def test_even_resealed_inconsistent_evaluator_evidence_is_rejected(tmp_path, fault):
    with pytest.raises(ValueError):
        validate_native_media(seal(tmp_path, fault), task="logistics_sorting")
