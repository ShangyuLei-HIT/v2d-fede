"""Evaluator-only measurements from actual sorting ego semantic and depth pixels.

A visible-pixel count is not a visible-surface fraction or a grasp certificate.
Nothing in this module is part of the actor observation interface.
"""
from __future__ import annotations

import math
from pathlib import PurePosixPath

import numpy as np

SCHEMA = "fede.eal.sorting_ego_visibility.v1"
PIXEL_SUPPORT = {"minimum_valid_depth_pixels": 12,
    "basis": "logistics_benchmark.tools.check_manipulation.target_click",
    "scope": "existing click-support prerequisite only; no shape, occlusion-fraction or grasp certification"}


def _pose(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.array_equal(matrix[3], [0., 0., 0., 1.])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6, rtol=0.)
            or not math.isclose(float(np.linalg.det(matrix[:3, :3])), 1., abs_tol=1e-6)):
        raise ValueError("Ego evaluator camera pose is not a finite rigid optical transform")
    return matrix.tolist()


def parcel_pixel_measurements(labels, depth, label_ids, parcel_ids):
    labels, depth = np.asarray(labels), np.asarray(depth)
    if (labels.ndim != 2 or labels.dtype.kind not in "iu" or depth.shape != labels.shape
            or depth.dtype.kind != "f" or min(labels.shape) < 1):
        raise ValueError("Ego evaluator labels/depth require aligned integer/float images")
    if (not isinstance(label_ids, dict) or not label_ids
            or any(not isinstance(k, str) or not k or type(v) is not int or v <= 0 for k, v in label_ids.items())
            or len(set(label_ids.values())) != len(label_ids)):
        raise ValueError("Ego evaluator label-ID mapping is missing or ambiguous")
    if (not isinstance(parcel_ids, list) or not parcel_ids or len(set(parcel_ids)) != len(parcel_ids)
            or any(identity not in label_ids for identity in parcel_ids)):
        raise ValueError("Ego evaluator parcel identities are absent from the semantic mapping")
    unexpected = set(np.unique(labels).tolist()) - {-1, 0, *label_ids.values()}
    if unexpected:
        raise ValueError("Ego evaluator semantic pixels contain unmapped IDs")
    height, width = labels.shape
    valid = np.isfinite(depth) & (depth > 0)
    rows = []
    for identity in parcel_ids:
        mask = labels == label_ids[identity]
        v, u = np.nonzero(mask)
        count, measured = len(u), int(np.count_nonzero(mask & valid))
        span = depth[mask & valid]
        rows.append({"entity_id": identity, "semantic_label_id": label_ids[identity],
            "visible_pixels": count, "valid_depth_pixels": measured,
            "valid_depth_fraction_of_visible_pixels": measured/count if count else None,
            "visible_pixel_bounds_uv_exclusive": [int(u.min()), int(v.min()), int(u.max()+1), int(v.max()+1)] if count else None,
            "touches_image_border": bool(count and (u.min() == 0 or v.min() == 0 or u.max() == width-1 or v.max() == height-1)),
            "observed_depth_range_m": [float(span.min()), float(span.max())] if measured else None,
            "native_click_pixel_support": measured >= PIXEL_SUPPORT["minimum_valid_depth_pixels"],
            "observation_state": ("not_observed_reason_unresolved" if not count else
                "visible_insufficient_depth_pixels" if measured < PIXEL_SUPPORT["minimum_valid_depth_pixels"]
                else "visible_with_native_click_pixel_support"),
            "exact_visible_surface_fraction": None, "manipulation_readability": "not_certified"})
    return rows


def capture_visibility(frame, *, label_ids, parcel_ids, camera_prim, sample_id, physics_tick,
                       calibration, rgb_ref, depth_ref, semantic_ref):
    """Detach one evaluation record from the same native snapshot used for RGB-D."""
    labels = np.asarray(frame.labels)
    if list(labels.shape) != [calibration["height"], calibration["width"]]:
        raise ValueError("Ego evaluator labels differ from the RGB-D calibration dimensions")
    if not isinstance(camera_prim, str) or not camera_prim.startswith("/World/Robot/"):
        raise ValueError("Ego evaluator camera must be the actual robot-mounted camera")
    return {"schema": SCHEMA, "channel": "evaluation_only", "capture_source": "native_robot_camera_snapshot",
        "sample_id": sample_id, "physics_tick": physics_tick, "sim_time": float(frame.time),
        "ego_image": {"ref": rgb_ref}, "ego_depth": {"ref": depth_ref}, "semantic_labels": {"ref": semantic_ref},
        "camera_prim": camera_prim, "optical_axes": "+X_right,+Y_down,+Z_forward",
        "world_camera_optical_matrix": _pose(frame.world_camera),
        "camera_calibration": calibration, "label_ids": dict(label_ids), "parcel_ids": list(parcel_ids),
        "pixel_support_criterion": dict(PIXEL_SUPPORT),
        "parcels": parcel_pixel_measurements(labels, frame.depth, label_ids, parcel_ids),
        "native_visibility_certification": "not_issued", "hidden_parcel_reason": "no pixels alone cannot distinguish occlusion, frustum exclusion or missing semantic tags"}


def validate_visibility_rows(root, files, result, deliveries, rows):
    """Recompute every saved pixel statistic; old bundles explicitly remain unknown."""
    required = result.get("evaluator_ego_visibility_schema")
    if required is None:
        if rows or result.get("evaluator_ego_visibility"):
            raise ValueError("Ego visibility records lack a versioned capture contract")
        return {"status": "unknown", "reason": "legacy_bundle_has_no_evaluator_semantics", "capture_count": 0}
    if required != SCHEMA or rows != result.get("evaluator_ego_visibility"):
        raise ValueError("Ego evaluator visibility contract or sealed stream differs")
    # A tick is captured once even if the same cached frame was delivered twice.
    expected = {row["physics_tick"]: row for row in deliveries}
    if len(rows) != len(expected) or {row.get("physics_tick") for row in rows} != set(expected):
        raise ValueError("Ego evaluator visibility does not cover the actual RGB-D capture ticks")

    def referenced(descriptor, prefix):
        ref = descriptor.get("ref") if isinstance(descriptor, dict) else None
        if (not isinstance(ref, str) or PurePosixPath(ref).is_absolute() or "\\" in ref
                or any(part in {"..", ".", ""} for part in ref.split("/"))
                or not ref.startswith(prefix) or ref not in files):
            raise ValueError("Ego evaluator file reference is unsafe or not sealed")
        return root / ref

    for row in rows:
        delivery = expected[row["physics_tick"]]
        if (row.get("schema") != SCHEMA or row.get("channel") != "evaluation_only"
                or row.get("capture_source") != "native_robot_camera_snapshot"
                or row.get("optical_axes") != "+X_right,+Y_down,+Z_forward"
                or any(row.get(key) != delivery[key] for key in ("sample_id", "sim_time", "ego_image", "ego_depth", "camera_calibration"))
                or row.get("pixel_support_criterion") != PIXEL_SUPPORT
                or row.get("native_visibility_certification") != "not_issued"):
            raise ValueError("Ego evaluator evidence differs from the same-tick native RGB-D capture")
        _pose(row.get("world_camera_optical_matrix"))
        if not isinstance(row.get("camera_prim"), str) or not row["camera_prim"].startswith("/World/Robot/"):
            raise ValueError("Ego evaluator camera is not robot-mounted")
        labels = np.load(referenced(row.get("semantic_labels"), "evaluation/"), allow_pickle=False)
        depth = np.load(referenced(row.get("ego_depth"), "media/"), allow_pickle=False)
        calibration = row["camera_calibration"]
        if list(labels.shape) != [calibration["height"], calibration["width"]]:
            raise ValueError("Ego evaluator label image does not match native RGB-D shape")
        actual = parcel_pixel_measurements(labels, depth, row.get("label_ids"), row.get("parcel_ids"))
        if actual != row.get("parcels"):
            raise ValueError("Ego evaluator visibility measurements differ from sealed native pixels")
    return {"status": "passed", "capture_count": len(rows), "scope": "same-tick evaluator pixels and derived counts only",
            "native_visibility_certification": "not_issued",
            "actor_ground_truth_delivery": "world_fact" in result.get("policy_observation_channels", []),
            "actor_ground_truth_delivery_scope": "execution input channels; evaluator pixel stream remains separate"}


def write_visibility_evidence(recorder, rows):
    """Write an auxiliary evaluator stream, checked by this module after sealing."""
    from .native_history_stream import append_auxiliary_rows
    append_auxiliary_rows(recorder,"evaluation/ego_visibility.jsonl",rows)
