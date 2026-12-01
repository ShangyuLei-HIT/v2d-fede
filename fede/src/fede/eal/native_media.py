"""Sealed native RGB-D integrity and capture contracts; no pixel equivalence claim."""
from __future__ import annotations

import json
import math
from itertools import pairwise
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from .native_history_stream import history_hash, load_sorting_history, VerifiedJsonlSequence
from .recorder import read_finalized

SCHEMA = "fede.eal.native_media_validation.v1"


def canonical_hash(value):
    return history_hash(value,normalise=False)


def _rows(root, filename, files):
    if filename not in files:
        raise ValueError("Native media evidence is absent from the sealed index: " + filename)
    rows = []
    for raw in (root / filename).read_bytes().splitlines(keepends=True):
        if not raw.endswith(b"\n"):
            raise ValueError("Native media evidence has an uncertain JSONL tail")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise TypeError("Native media evidence row must be an object")
        rows.append(value)
    return rows


def _calibration(value, task):
    if not isinstance(value, dict):
        raise TypeError("Native capture is missing calibration")
    width, height = value.get("width"), value.get("height")
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("Native calibration dimensions must be positive integers")
    if task == "tote_exchange":
        if (value.get("schema") != "fede.eal.head_rgbd_calibration.v1"
                or value.get("depth_model") != "distance_to_image_plane"
                or value.get("depth_unit") != "metre"
                or value.get("optical_axes") != "+X_right,+Y_down,+Z_forward"):
            raise ValueError("Unsupported native tote RGB-D calibration contract")
        intrinsics = value.get("intrinsics", {})
        params = np.asarray([intrinsics.get(k) for k in ("fx", "fy", "cx", "cy")], dtype=float)
        transform = value.get("head_to_optical_matrix")
    else:
        matrix = np.asarray(value.get("intrinsics"), dtype=float)
        if matrix.shape != (3, 3) or not np.array_equal(matrix[2], [0., 0., 1.]):
            raise ValueError("Invalid native sorting intrinsic matrix")
        params = np.asarray([matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]])
        if not np.isfinite(matrix).all() or value.get("depth_model") != "distance_to_image_plane_m":
            raise ValueError("Unsupported native sorting RGB-D calibration contract")
        transform = value.get("camera_local_to_torso")
    transform = np.asarray(transform, dtype=float)
    if (params.shape != (4,) or not np.isfinite(params).all() or min(params[:2]) <= 0
            or transform.shape != (4, 4) or not np.isfinite(transform).all()
            or not np.array_equal(transform[3], [0., 0., 0., 1.])
            or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-6, rtol=0.)
            or not math.isclose(float(np.linalg.det(transform[:3, :3])), 1., abs_tol=1e-6)):
        raise ValueError("Invalid native intrinsic/extrinsic calibration")
    return width, height


def validate_native_media(attempt_path, *, task):
    """Require real, indexed, decodable captures and honest callback deliveries.

    Tote records one capture per observation. Sorting records sparse captures
    over its per-physics-step observations. Invalid depth pixels are preserved;
    this gate imposes no new sensor visibility or physics tolerance.
    """
    if task not in {"tote_exchange", "logistics_sorting"}:
        raise ValueError("Unknown native media task")
    root = Path(attempt_path)
    sealed = read_finalized(root)
    files = json.loads((root / "file_manifest.json").read_text())["files"]
    if "execution_result.json" not in files:
        raise ValueError("Native media execution result is not sealed")
    result = json.loads((root / "execution_result.json").read_text())
    streamed = task == "logistics_sorting" and bool(result.get("sorting_history"))
    if streamed:
        result = load_sorting_history(root,verified=False)
        observations = result["observations"]
    else:
        observations = _rows(root, "observations.jsonl", files)
    if not observations:
        raise ValueError("Native media has no canonical observations")
    if task == "logistics_sorting" and result.get("observations") != observations:
        raise ValueError("Sorting observations differ from the sealed canonical stream")
    samples = {}
    previous_tick, previous_time = -1, -math.inf
    origin_tick = observations[0]["physics_tick"]
    for index, row in enumerate(observations):
        identity = row.get("sample_id")
        if not isinstance(identity, str) or not identity or identity in samples:
            raise ValueError("Native media observation identity is invalid or duplicated")
        if (type(row.get("physics_tick")) is not int or type(row.get("local_tick")) is not int
                or type(row.get("sim_time")) not in (int, float) or not math.isfinite(row["sim_time"])):
            raise ValueError("Native media observation clock is invalid")
        if row["physics_tick"] <= previous_tick or row["sim_time"] <= previous_time:
            raise ValueError("Native media observation clocks are not strictly ordered")
        previous_tick, previous_time = row["physics_tick"], row["sim_time"]
        if streamed:
            if (row["local_tick"] != row["physics_tick"]-origin_tick
                    or identity != f"{result['attempt_id']}:b{row['branch_epoch']}:s{row['local_tick']:09d}"):
                raise ValueError("streaming native sample identity differs from its measured clock")
            actor = row.get("robot_observable",{})
            if not {"ego_image","ego_depth","camera_calibration"} & actor.keys():
                if any(row.get("availability",{}).get(k) is not False for k in ("ego_image","ego_depth")):
                    raise ValueError("Sparse sorting capture availability is inconsistent")
                continue
            row = {key:value for key,value in row.items() if key != "world_fact"}
        samples[identity] = (index, row)
    consumed = result.get("policy_observation_sample_ids")
    policy = result.get("policy_observation_consumed")
    if (type(policy) is not bool or not isinstance(consumed, list)
            or any(not isinstance(identity, str) or identity not in samples for identity in consumed)
            or (consumed and not policy)):
        raise ValueError("Native policy consumption IDs are missing or inconsistent")
    deliveries = result["media_delivery"] if streamed else _rows(root, "ego_delivered.jsonl" if task == "tote_exchange" else "ego_delivery.jsonl", files)
    periodic = _rows(root, "ego_periodic.jsonl", files) if task == "tote_exchange" else None
    if task == "logistics_sorting" and result.get("media_delivery") != deliveries:
        raise ValueError("Sorting delivery stream differs from its sealed execution result")
    captured, decoded, calibrations = {}, {}, {}

    def media_file(descriptor, kind, shape, tick):
        if not isinstance(descriptor, dict):
            raise TypeError("Native capture lacks " + kind + " descriptor")
        ref = descriptor.get("ref")
        if (not isinstance(ref, str) or not ref or "\\" in ref
                or PurePosixPath(ref).is_absolute() or any(p in {"..", "."} for p in ref.split("/"))
                or ref not in files or not ref.startswith("media/")):
            raise ValueError("Native media reference is unsafe or absent from sealed index: " + str(ref))
        if "physics_tick" in descriptor and descriptor["physics_tick"] != tick:
            raise ValueError("Native frame capture tick differs from its observation")
        if task == "tote_exchange" and descriptor.get("physics_tick") != tick:
            raise ValueError("Native tote frame is missing its capture clock")
        if ref not in decoded:
            path = root / ref
            if kind == "rgb":
                with Image.open(path) as image:
                    image.load()
                    if image.format != "PNG" or image.mode != "RGB":
                        raise ValueError("Native RGB must decode as RGB PNG")
                    actual = {"kind": kind, "shape": [image.height, image.width, 3], "dtype": "uint8", "format": "PNG"}
            else:
                depth = np.load(path, allow_pickle=False)
                if not isinstance(depth, np.ndarray) or depth.ndim != 2 or depth.dtype.kind != "f":
                    raise ValueError("Native depth must decode as a floating image-plane array")
                actual = {"kind": kind, "shape": list(depth.shape), "dtype": str(depth.dtype), "format": "NPY",
                          "valid_fraction": float(np.mean(np.isfinite(depth) & (depth > 0)))}
            decoded[ref] = actual
        actual = decoded[ref]
        if actual["kind"] != kind or actual["shape"] != shape:
            raise ValueError("Native media dimensions differ from calibration")
        if kind == "depth" and task == "tote_exchange":
            if descriptor.get("depth_model") != "distance_to_image_plane" or descriptor.get("unit") != "metre":
                raise ValueError("Native depth descriptor differs from calibration model/units")
            if not math.isclose(float(descriptor.get("valid_fraction", math.nan)), actual["valid_fraction"], abs_tol=1e-7):
                raise ValueError("Native depth validity fraction differs from recorded pixels")
        return {k: v for k, v in actual.items() if k not in {"kind", "valid_fraction"}}

    for identity, (index, row) in samples.items():
        actor = row.get("robot_observable", {})
        fields = {"ego_image", "ego_depth", "camera_calibration"}
        present = fields & set(actor)
        if not present and task == "logistics_sorting":
            if any(row.get("availability", {}).get(k) is not False for k in ("ego_image", "ego_depth")):
                raise ValueError("Sparse sorting capture availability is inconsistent")
            continue
        if present != fields:
            raise ValueError("Native RGB-D capture/calibration is incomplete")
        availability = row.get("availability", {})
        rgb_flag = "ego_rgb" if task == "tote_exchange" else "ego_image"
        if availability.get(rgb_flag) is not True or availability.get("ego_depth") is not True:
            raise ValueError("Native capture is missing positive sensor availability evidence")
        calibration = actor["camera_calibration"]
        width, height = _calibration(calibration, task)
        digest = canonical_hash(calibration)
        calibrations[digest] = calibration
        tick = row["physics_tick"]
        captured[identity] = {"sample_index": index, "local_tick": row["local_tick"], "physics_tick": tick,
                              "sim_time": row["sim_time"], "calibration_sha256": digest,
                              "rgb": media_file(actor["ego_image"], "rgb", [height, width, 3], tick),
                              "depth": media_file(actor["ego_depth"], "depth", [height, width], tick)}
    if not captured:
        raise ValueError("Native attempt has no complete RGB-D capture")
    delivered_ids, capture_ids = [], []

    def validate_delivery(row, *, delivery):
        identity = row.get("sample_id")
        if identity not in captured:
            raise ValueError("Native delivery refers to an absent capture")
        observation = samples[identity][1]
        actor = observation["robot_observable"]
        if any(row.get(k) != observation[k] for k in ("physics_tick", "sim_time")):
            raise ValueError("Native capture/delivery clock differs from its observation")
        aliases = {"image": "ego_image", "depth": "ego_depth", "calibration": "camera_calibration"}
        if task == "logistics_sorting":
            aliases = {name: name for name in aliases.values()}
        if any(row.get(name) != actor[key] for name, key in aliases.items()):
            raise ValueError("Native delivery frame/calibration differs from its capture")
        if task == "tote_exchange" and row.get("capture_source") != "native_robot_camera":
            raise ValueError("Native tote delivery lacks capture provenance")
        if delivery:
            if type(row.get("delivered_to_control")) is not bool:
                raise ValueError("Native delivery needs an explicit consumption boolean")
            actual = row["delivered_to_control"]
            if task == "tote_exchange":
                expected_mode = "closed_loop_actor_observation" if actual else (
                    "captured_not_delivered_to_policy" if policy else "open_loop_actuator_commands")
            else:
                expected_mode = "actor_callback" if actual else "open_loop_actuator_commands"
            if row.get("control_mode") != expected_mode:
                raise ValueError("Native media control mode contradicts consumption")
            if actual:
                delivered_ids.append(identity)
        return identity

    for row in deliveries:
        capture_ids.append(validate_delivery(row, delivery=True))
    if delivered_ids != consumed or set(capture_ids) != set(captured):
        raise ValueError("Native capture/delivery coverage or policy consumption sequence differs")
    if task == "tote_exchange":
        expected_ids = list(samples)
        if capture_ids != expected_ids or [validate_delivery(row, delivery=False) for row in periodic] != expected_ids:
            raise ValueError("Native tote periodic/delivery stream must cover every observation in order")
    elif any(a["physics_tick"] > b["physics_tick"] for a, b in pairwise(deliveries)):
        raise ValueError("Native sorting deliveries are out of capture order")
    evaluator_visibility = {"status": "not_applicable"}
    if task == "logistics_sorting":
        from .sorting_visibility import validate_visibility_rows
        filename = "evaluation/ego_visibility.jsonl"
        visibility_rows = result["evaluator_ego_visibility"] if streamed else _rows(root, filename, files) if filename in files else []
        evaluator_visibility = validate_visibility_rows(root, files, result, deliveries, visibility_rows)
    return {"schema": SCHEMA, "status": "passed", "task": task,
            "evaluator_ego_visibility": evaluator_visibility,
            "evaluator_ego_visibility_sha256": canonical_hash({"schema": result.get("evaluator_ego_visibility_schema"),
                "rows": result.get("evaluator_ego_visibility")}) if task == "logistics_sorting" else None,
            "sealed_bundle_sha256": sealed["manifest_sha256"],
            "observations_sha256": canonical_hash(observations),
            "policy_consumption_sha256": canonical_hash({"consumed": consumed, "policy": policy}),
            "media_delivery_sha256": canonical_hash(deliveries),
            "capture_contract": "one_RGBD_per_observation" if task == "tote_exchange" else "sparse_RGBD_at_recorded_physics_ticks",
            "captures": list(captured.values()), "calibrations": calibrations,
            "capture_count": len(captured), "delivered_count": len(delivered_ids), "decoded_files": len(decoded),
            "policy_consumption_verified": True, "pixel_equivalence": "not_claimed"}


def compare_native_media(source, replay, *, prefix_physics_tick=None):
    """Compare exact capture/schema/calibration clocks, separately from delivery."""
    errors = []
    for label, receipt in (("source", source), ("replay", replay)):
        if receipt.get("schema") != SCHEMA or receipt.get("status") != "passed":
            errors.append(label + ":media_integrity_not_verified")
    for key in ("task", "capture_contract"):
        if source.get(key) != replay.get(key):
            errors.append(key + ":differs")
    captures = []
    for receipt in (source, replay):
        rows = receipt.get("captures", [])
        captures.append([row for row in rows if prefix_physics_tick is None or row["physics_tick"] <= prefix_physics_tick])
    if captures[0] != captures[1]:
        errors.append("capture_schema_calibration_or_timing_differs")
    return {"schema": "fede.eal.native_media_comparison.v1", "status": "pass" if not errors else "fail",
            "capture_count_source": len(captures[0]), "capture_count_replay": len(captures[1]),
            "errors": errors, "pixel_equivalence": "not_compared",
            "delivery_semantics": "each execution verified against its own actual callback consumption"}
