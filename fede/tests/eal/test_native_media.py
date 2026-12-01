"""Sealed CPU image fixtures test media contracts, not native task success."""
import copy
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fede.eal.native_media import compare_native_media, validate_native_media
from fede.eal.recorder import BundleRecorder
from fede.eal.tote_rgbd import head_camera_calibration


def seal_media(root, name, *, task="tote_exchange", policy=False, fault=None, result=None, focal_delta=0.,streaming=False):
    result = copy.deepcopy(result) if result is not None else {"observations": [
        {"sample_id": name + str(i), "physics_tick": 480+i*6, "local_tick": i*6,
         "sim_time": 4.+i*.05, "robot_observable": {}, "availability": {}} for i in range(3)]}
    recorder = BundleRecorder(root, name)
    if streaming:
        result['attempt_id']=name
        for row in result['observations']:
            row['branch_epoch']=0
            row['sample_id']=f"{name}:b0:s{row['local_tick']:09d}"
    camera = head_camera_calibration(np.eye(4), width=3, height=2, focal_length=18.,
                                     horizontal_aperture=20., vertical_aperture=10.)
    if task == "logistics_sorting":
        camera = {"intrinsics": [[2.7, 0., 1.5], [0., 3.6, 1.], [0., 0., 1.]],
                  "camera_local_to_torso": np.eye(4).tolist(), "depth_model": "distance_to_image_plane_m",
                  "width": 3, "height": 2}
        camera["intrinsics"][0][0] += focal_delta
    else:
        camera["intrinsics"]["fx"] += focal_delta
    deliveries, periodic = [], []
    depth = np.asarray([[1., np.inf, np.nan], [0., 2., 3.]], dtype=np.float32)
    consumed = []
    for index, row in enumerate(result["observations"]):
        if task == "logistics_sorting" and index == 1:
            row["availability"].update(ego_image=False, ego_depth=False)
            continue
        rgb_ref, depth_ref = f"media/{index}.png", f"media/{index}.npy"
        rgb = {"ref": rgb_ref}
        dep = {"ref": depth_ref}
        if task == "tote_exchange":
            rgb["physics_tick"] = row["physics_tick"]
            dep.update(physics_tick=row["physics_tick"], depth_model="distance_to_image_plane",
                       unit="metre", valid_fraction=.5)
        row["robot_observable"].update(ego_image=rgb, ego_depth=dep, camera_calibration=copy.deepcopy(camera))
        row["availability"].update({"ego_rgb" if task == "tote_exchange" else "ego_image": True, "ego_depth": True})
        buffer = io.BytesIO()
        width = 4 if fault == "dimensions" and index == 0 else 3
        Image.fromarray(np.full((2, width, 3), 42, np.uint8)).save(buffer, format="PNG")
        if not (fault == "missing_indexed_rgb" and index == 0):
            recorder.write_bytes(rgb_ref, b"not a PNG" if fault == "corrupt_rgb" and index == 0 else buffer.getvalue())
        buffer = io.BytesIO()
        np.save(buffer, depth, allow_pickle=False)
        recorder.write_bytes(depth_ref, b"not NPY" if fault == "corrupt_depth" and index == 0 else buffer.getvalue())
        delivery = {"sample_id": row["sample_id"], "physics_tick": row["physics_tick"], "sim_time": row["sim_time"]}
        if task == "tote_exchange":
            delivery.update(image=rgb, depth=dep, calibration=copy.deepcopy(camera), capture_source="native_robot_camera")
        else:
            delivery.update(ego_image=rgb, ego_depth=dep, camera_calibration=copy.deepcopy(camera))
        periodic.append(copy.deepcopy(delivery))
        used = policy and index == 0
        if used:
            consumed.append(row["sample_id"])
        delivery.update(delivered_to_control=used,
                        control_mode=("closed_loop_actor_observation" if task == "tote_exchange" else "actor_callback") if used
                        else "captured_not_delivered_to_policy" if policy and task == "tote_exchange" else "open_loop_actuator_commands")
        deliveries.append(delivery)
    result.update(policy_observation_consumed=policy, policy_observation_sample_ids=consumed)
    if fault == "consumption":
        result["policy_observation_sample_ids"] = ["missing_sample"]
    elif fault == "delivery_clock":
        deliveries[0]["physics_tick"] += 1
    elif fault == "calibration_missing":
        result["observations"][0]["robot_observable"].pop("camera_calibration")
    elif fault == "periodic_missing":
        periodic.pop()
    elif fault == "escaped_ref":
        result["observations"][0]["robot_observable"]["ego_image"]["ref"] = "../outside.png"
    elif fault == "capture_clock":
        result["observations"][0]["robot_observable"]["ego_image"]["physics_tick"] = 0
    if task == "logistics_sorting":
        result["media_delivery"] = deliveries
    for filename, rows in [("observations.jsonl", result["observations"]),
                           ("action_edges.jsonl", result.get("actions", [])), ("events.jsonl", result.get("events", [])),
                           ("ego_delivered.jsonl" if task == "tote_exchange" else "ego_delivery.jsonl", deliveries)]:
        recorder.write_bytes(filename, b"".join((json.dumps(row)+"\n").encode() for row in rows))
    if task == "tote_exchange":
        recorder.write_bytes("ego_periodic.jsonl", b"".join((json.dumps(row)+"\n").encode() for row in periodic))
    if streaming:
        from fede.eal.native_history_stream import STREAMS,SCHEMA,STREAMING,stream_descriptor
        for key in ('native_edges','evaluator_ego_visibility'):
            recorder.write_bytes(STREAMS[key],b'')
        summary={key:value for key,value in result.items() if key not in STREAMS}
        summary['sorting_history']={'schema':SCHEMA,'profile':STREAMING,'streams':{
            key:{**stream_descriptor(recorder.path/filename,len(result.get(key,[]))),'path':filename}
            for key,filename in STREAMS.items()}}
        recorder.write_json('execution_result.json',summary,validate=False)
    else:
        recorder.write_json("execution_result.json", {key: value for key, value in result.items()
                            if task == "logistics_sorting" or key not in {"observations", "actions", "events"}}, validate=False)
    recorder.seal()
    return recorder.final_path


@pytest.mark.parametrize('fault',[None,'corrupt_rgb','delivery_clock','consumption','calibration_missing'])
def test_streaming_sorting_media_checks_actual_sparse_pixels_and_deliveries(tmp_path,fault):
    path=seal_media(tmp_path,'streamed',task='logistics_sorting',policy=True,fault=fault,streaming=True)
    if fault:
        with pytest.raises((ValueError,OSError,TypeError)):
            validate_native_media(path,task='logistics_sorting')
    else:
        report=validate_native_media(path,task='logistics_sorting')
        assert report['status']=='passed' and report['capture_count']==2 and report['delivered_count']==1


@pytest.mark.parametrize("task", ["tote_exchange", "logistics_sorting"])
def test_decodes_sealed_rgbd_and_keeps_native_invalid_depth_encoding(tmp_path, task):
    path = seal_media(tmp_path, "source", task=task, policy=True)
    report = validate_native_media(path, task=task)
    assert report["status"] == "passed" and report["delivered_count"] == 1
    assert report["capture_count"] == (3 if task == "tote_exchange" else 2)
    assert report["pixel_equivalence"] == "not_claimed"


@pytest.mark.parametrize("fault", ["missing_indexed_rgb", "corrupt_rgb", "corrupt_depth", "dimensions",
                                  "consumption", "delivery_clock", "calibration_missing", "periodic_missing",
                                  "escaped_ref", "capture_clock"])
def test_sealed_bytes_alone_cannot_approve_incomplete_media(tmp_path, fault):
    path = seal_media(tmp_path, fault, fault=fault)
    with pytest.raises((ValueError, OSError, TypeError)):
        validate_native_media(path, task="tote_exchange")


@pytest.mark.parametrize("task", ["tote_exchange", "logistics_sorting"])
def test_replay_compares_capture_contract_not_replayed_policy_delivery(tmp_path, task):
    source = validate_native_media(seal_media(tmp_path, "source", task=task, policy=True), task=task)
    replay = validate_native_media(seal_media(tmp_path, "replay", task=task), task=task)
    assert source["delivered_count"] != replay["delivered_count"]
    assert compare_native_media(source, replay)["status"] == "pass"
    changed = validate_native_media(seal_media(tmp_path, "changed", task=task, focal_delta=.01), task=task)
    assert compare_native_media(source, changed)["status"] == "fail"
    replay["captures"][-1]["sim_time"] += .0001
    assert compare_native_media(source, replay)["status"] == "fail"
    assert compare_native_media(source, replay, prefix_physics_tick=480)["status"] == "pass"


def native_pair():
    spec = importlib.util.spec_from_file_location("media_replay_contract_fixture",
                                                Path(__file__).with_name("test_tote_native_replay.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source, replay = module.pair()
    for result in (source, replay):
        result["native_episode_context"].update(render_enabled=True, procedural_scene={
            "scene_spec_hash": "0"*64, "scene_content_hash": "1"*64, "initialization_spec_hash": "2"*64})
    replay["native_replay_receipt"]["initialization_context"] = copy.deepcopy(source["native_episode_context"])
    return source, replay


def test_new_tote_t1_waits_for_sealed_media_and_external_audit_preserves_bundles(tmp_path):
    from fede.eal.tote_replay import (
        build_native_tote_replay_report,
        load_tote_attempt,
        native_result_hash,
    )
    from tools.audit_tote_native_replay import main as audit

    source, replay = native_pair()
    assert build_native_tote_replay_report(source, replay)["determinism_tier"] is None
    source_path = seal_media(tmp_path, "source", result=source, policy=True)
    source = load_tote_attempt(source_path)
    replay["native_replay_receipt"]["source_sha256"] = native_result_hash(source)
    replay_path = seal_media(tmp_path, "replay", result=replay)
    replay = load_tote_attempt(replay_path)
    report = build_native_tote_replay_report(source, replay)
    assert report["status"] == "pass" and report["native_media_comparison"]["status"] == "pass"
    original = (replay_path / "FINALIZED").read_bytes()
    recorded = tmp_path / "external_comparison.json"
    recorded.write_text(json.dumps(report))
    assert audit(["--source", str(source_path), "--replay", str(replay_path), "--recorded-report", str(recorded),
                  "--output", str(tmp_path / "audit")]) == 0
    assert (replay_path / "FINALIZED").read_bytes() == original
    replay["observations"][0]["robot_observable"]["camera_calibration"]["intrinsics"]["fx"] += 1.
    assert build_native_tote_replay_report(source, replay)["status"] == "not_verified"


def test_new_tote_branch_checks_actual_prefix_calibration_before_suffix(tmp_path):
    from fede.eal.tote_replay import compare_native_prefix, load_tote_attempt

    source, _ = native_pair()
    source = load_tote_attempt(seal_media(tmp_path, "source", result=source))
    child = copy.deepcopy(source["observations"][:1])
    compare_native_prefix(source, child, None, {}, check_history=False)
    child[0]["robot_observable"]["camera_calibration"]["intrinsics"]["fx"] += 1.
    with pytest.raises(ValueError, match="RGB-D capture/calibration"):
        compare_native_prefix(source, child, None, {}, check_history=False)
