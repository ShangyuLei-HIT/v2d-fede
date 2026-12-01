"""FineGrasp candidate for the original local ASPIRE grasp proposal wire API.

This service supplies model proposals, never robot motion or task answers. Its
camera-frame conversion preserves the CGN wire reference; ASPIRE subsequently
applies its own +0.12 m local-Z wrapper transform. Neither is an object correction.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import io
import json
import logging
import os
import sys
import threading
import types
import uuid
from pathlib import Path

import numpy as np

MODEL_ID = "HorizonRobotics/FineGrasp"
MODEL_REVISION = "f09bb0ec25a883617e01552ae14b6f720b71572a"
SOURCE_REVISION = "48ac43987df9ac1ba40fef72dd7a2b4679c592b4"
CORE_REVISION = "1b6df5bd5659e2deaa679b8354b68f324af3da9c"
ME_REVISION = "02fc608bea4c0549b0a7b00ca1bf15dee4a0b228"
CHECKPOINT_SHA = "30c1f335567dcd726c11fb60249da65e26cc92c2f82928a4e4123ac235b38f79"
CONFIG_SHA = "a152d95fa0b255fb6edd414a8876f22847b2053d04c1995ced31bd65507adf9d"
ROOT = Path("/workspace/models/finegrasp")
CGN_BASELINE_DEPTH = 0.1034
LOCAL_CONTEXT_MARGIN_M = 0.10
MAX_ARRAY_BYTES = 32 * 1024 * 1024
LOGGER = logging.getLogger(__name__)


class NoGraspablePoints(Exception):
    """The verified batch-one model mask selected zero points, not a runtime fault."""


def require_graspable_points(output, threshold, torch):
    """Mirror pinned FineGrasp.forward:187-195 before its empty-list stack.

    Malformed or nonfinite predictions are failures; only a valid zero mask
    raises the dedicated empty-result signal. No threshold or score is changed.
    """
    if not isinstance(output, dict):
        raise TypeError("graspable output must be a mapping")
    objectness, graspness = output.get("objectness_score"), output.get("graspness_score")
    if (not torch.is_tensor(objectness) or not torch.is_tensor(graspness)
            or objectness.ndim != 3 or objectness.shape[0] != 1 or objectness.shape[1] != 2
            or objectness.shape[2] < 1 or graspness.shape != (1, objectness.shape[2])
            or not objectness.is_floating_point() or not graspness.is_floating_point()):
        raise ValueError("graspable output must have batch-one shapes (1,2,N) and (1,N)")
    if (not np.isfinite(threshold) or not torch.isfinite(objectness).all().item()
            or not torch.isfinite(graspness).all().item()):
        raise ValueError("graspable output or threshold is nonfinite")
    graspable = (torch.argmax(objectness, 1) == 1) & (graspness.squeeze(1) > threshold)
    if not graspable.any().item():
        raise NoGraspablePoints("unchanged model mask selected zero graspable points")


def diagnostic_directory(path):
    if path is None:
        return None
    root = (Path(__file__).resolve().parents[2] / "runs/test").resolve()
    destination = Path(path).resolve()
    if destination == root or not destination.is_relative_to(root):
        raise ValueError("diagnostic input capture requires a purpose directory under runs/test")
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_array(value):
    buffer = io.BytesIO()
    np.save(buffer, np.asarray(value), allow_pickle=False)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def decode_array(value, allow_bool=False):
    if not isinstance(value, str) or len(value) > MAX_ARRAY_BYTES * 4 // 3 + 4:
        raise ValueError("invalid or oversized numpy payload")
    try:
        raw = base64.b64decode(value, validate=True)
        result = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as exc:
        raise ValueError("expected a base64 encoded, non-pickled numpy array") from exc
    if not isinstance(result, np.ndarray) or result.dtype.kind not in ("fiub" if allow_bool else "fiu"):
        raise ValueError("numeric numpy arrays are required")
    if result.nbytes > MAX_ARRAY_BYTES or not np.isfinite(result).all():
        raise ValueError("array is oversized or contains nonfinite values")
    return result


def grasp_rows_to_cgn(rows):
    """Convert model [score,width,height,depth,R(9),seed(3),id] rows.

    FineGrasp R=[approach,closing,height], jaw midpoint=seed+depth*approach.
    CGN R=[closing,height,approach], origin=midpoint-0.1034*approach.
    Returned contact_pts retain observed seeds, not invented measured contacts.
    """
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[1] != 17 or not np.isfinite(rows).all():
        raise ValueError("FineGrasp rows must have finite shape (N,17)")
    rotation = rows[:, 4:13].reshape(-1, 3, 3)
    if (np.any(rows[:, 1:4] < 0)
            or not np.allclose(rotation.transpose(0, 2, 1) @ rotation, np.eye(3), atol=2e-4)
            or not np.allclose(np.linalg.det(rotation), 1, atol=2e-4)):
        raise ValueError("invalid decoded grasp geometry")
    result = np.repeat(np.eye(4)[None], len(rows), axis=0)
    result[:, :3, :3] = rotation[:, :, [1, 2, 0]]
    result[:, :3, 3] = rows[:, 13:16] + (rows[:, 3:4] - CGN_BASELINE_DEPTH) * rotation[:, :, 0]
    return result, rows[:, 0].copy(), rows[:, 13:16].copy()


def parse_request(body, point_clouds=False):
    if not isinstance(body, dict):
        raise TypeError("request must be an object")
    options = {}
    for name, default in (("local_regions", True), ("filter_grasps", True), ("skip_border_objects", False)):
        value = body.get(name, default)
        if type(value) is not bool:
            raise ValueError(name + " must be boolean")
        options[name] = value
    for name, default, maximum in (("forward_passes", 2, 4), ("max_retries", 10, 100)):
        value = body.get(name, default)
        if type(value) is not int or not (0 if name == "max_retries" else 1) <= value <= maximum:
            raise ValueError(name + " is outside the supported range")
        options[name] = value
    z_range = np.asarray(body.get("z_range", [0.2, 2.0]), dtype=float)
    if z_range.shape != (2,) or not np.isfinite(z_range).all() or not 0 <= z_range[0] < z_range[1]:
        raise ValueError("z_range must be an increasing nonnegative pair in metres")
    if point_clouds:
        full, segment = (decode_array(body.get(key)) for key in ("pc_full_base64", "pc_segment_base64"))
        if any(value.ndim != 2 or value.shape[1] != 3 for value in (full, segment)):
            raise ValueError("point clouds must have shape (N,3)")
    else:
        depth, intrinsic = (decode_array(body.get(key)) for key in ("depth_base64", "cam_K_base64"))
        mask = decode_array(body.get("segmap_base64"), allow_bool=True)
        if depth.ndim != 2 or mask.shape != depth.shape or intrinsic.shape != (3, 3):
            raise ValueError("depth/segmap must share HxW shape and cam_K must be 3x3")
        if intrinsic[0, 0] <= 0 or intrinsic[1, 1] <= 0 or not np.allclose(intrinsic[2], [0, 0, 1]):
            raise ValueError("invalid pinhole camera intrinsics")
        label = body.get("segmap_id")
        if type(label) is not int:
            raise ValueError("segmap_id must be an integer")
        selected = mask == label
        if options["skip_border_objects"] and selected.size and (selected[[0, -1]].any() or selected[:, [0, -1]].any()):
            selected[:] = False
        ys, xs = np.indices(depth.shape)
        full = np.stack(((xs - intrinsic[0, 2]) * depth / intrinsic[0, 0],
                         (ys - intrinsic[1, 2]) * depth / intrinsic[1, 1], depth), axis=-1)
        segment = full[selected]
        full = full.reshape(-1, 3)
    def valid(points):
        # The original point-cloud wire has no z_range parameter. Preserve its
        # input coordinates; depth requests retain the caller's explicit range.
        if not point_clouds or "z_range" in body:
            points = points[(points[:, 2] > z_range[0]) & (points[:, 2] < z_range[1])]
        if len(points) > 1000000:
            raise ValueError("point count exceeds one million")
        return np.asarray(points, dtype=np.float32)
    return valid(full), valid(segment), options


def select_input_cloud(full, segment, local_regions):
    """Select observed context without changing coordinates or inventing points.

    The fixed local box is an adapter policy, not an official FineGrasp default.
    Bounds use float64 arithmetic; returned rows retain input dtype and order.
    """
    full, segment = np.asarray(full), np.asarray(segment)
    if type(local_regions) is not bool:
        raise TypeError("local_regions must be boolean")
    if any(points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in "fiu"
           or not np.isfinite(points).all() for points in (full, segment)):
        raise ValueError("input clouds must have finite numeric shape (N,3)")
    if not local_regions:
        return full
    if not len(full) or not len(segment):
        return full[:0]
    lower = segment.astype(np.float64).min(axis=0) - LOCAL_CONTEXT_MARGIN_M
    upper = segment.astype(np.float64).max(axis=0) + LOCAL_CONTEXT_MARGIN_M
    return full[np.all((full >= lower) & (full <= upper), axis=1)]


class _Rows:
    """Array view for the Apache-licensed collision detector, without DexNet."""
    def __init__(self, rows):
        self.translations = rows[:, 13:16]
        self.rotation_matrices = rows[:, 4:13].reshape(-1, 3, 3)
        self.widths, self.heights, self.depths = rows[:, 1], rows[:, 2], rows[:, 3]


def _namespace(name, path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def _inference_only_knn(*args, **kwargs):
    raise RuntimeError("training-label KNN is intentionally unavailable in this inference-only service")


def verify_inventory(root):
    """Require the exact inference modules and ABI-specific extension files."""
    from importlib.machinery import EXTENSION_SUFFIXES

    inventory = json.loads((root / "runtime_source_manifest.json").read_text())
    if (inventory.get("complete") is not True or inventory.get("source_revision") != SOURCE_REVISION
            or inventory.get("core_revision") != CORE_REVISION or inventory.get("minkowski_revision") != ME_REVISION):
        raise RuntimeError("runtime source inventory is incomplete or has the wrong revision")
    records = inventory.get("files")
    if not isinstance(records, list) or not records:
        raise RuntimeError("runtime source inventory is empty")
    indexed = {}
    for row in records:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) in indexed:
            raise RuntimeError("invalid or duplicate runtime inventory path")
        if sha_file(root / relative) != row["sha256"]:
            raise RuntimeError("runtime source/binary inventory mismatch")
        indexed[str(relative)] = row["sha256"]
    lab = "sources/RoboOrchardLab-" + SOURCE_REVISION + "/robo_orchard_lab/"
    mandatory = {lab + name for name in (
        "models/finegrasp/finegrasp.py", "models/finegrasp/utils.py", "models/finegrasp/head/head.py",
        "models/finegrasp/backbone/minkunet.py", "models/torch_model.py", "models/mixin.py", "utils/build.py")}
    mandatory.update({"sources/RoboOrchardCore-" + CORE_REVISION + "/robo_orchard_core/utils/config.py",
                      "sources/MinkowskiEngine-" + ME_REVISION + "/MinkowskiEngine/__init__.py",
                      "runtime_site_cu118/pointnet2/pointnet2_utils.py",
                      "runtime_site_cu118/pointnet2/pytorch_utils.py",
                      "runtime_site_cu118/pointnet2/_ext" + EXTENSION_SUFFIXES[0],
                      "runtime_site_cu118/MinkowskiEngineBackend/_C" + EXTENSION_SUFFIXES[0]})
    if not mandatory.issubset(indexed):
        raise RuntimeError("runtime source inventory omits required inference modules or extensions")
    return indexed


class FineGraspRuntime:
    def __init__(self, root=ROOT, diagnostic_dir=None):
        from importlib.metadata import version

        import torch
        from safetensors.torch import load_file

        root = Path(root)
        self.diagnostic_dir = diagnostic_directory(diagnostic_dir)
        checkpoint = root / "finegrasp_pipeline/model.safetensors"
        config_path = root / "finegrasp_pipeline/model.config.json"
        if sha_file(checkpoint) != CHECKPOINT_SHA or sha_file(config_path) != CONFIG_SHA:
            raise RuntimeError("checkpoint or model config differs from the official pinned artifact")
        # Reviewed source/binary inventory is created only after a successful build.
        inventory_path = root / "runtime_source_manifest.json"
        indexed = verify_inventory(root)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        lab = root / "sources" / ("RoboOrchardLab-" + SOURCE_REVISION) / "robo_orchard_lab"
        core = root / "sources" / ("RoboOrchardCore-" + CORE_REVISION) / "robo_orchard_core"
        sys.path[:0] = [str(root / "runtime_site_cu118"), str(root / "runtime_site_cu118/pointnet2"),
                       str(root / "sources" / ("MinkowskiEngine-" + ME_REVISION))]
        # Skip package aggregators that eagerly import unrelated backbones or the
        # noncommercial GraspNet evaluation dependency. Network files are unedited.
        for name, path in (("robo_orchard_lab", lab), ("robo_orchard_lab.utils", lab / "utils"),
                           ("robo_orchard_lab.models", lab / "models"),
                           ("robo_orchard_lab.models.finegrasp", lab / "models/finegrasp"),
                           ("robo_orchard_core", core), ("robo_orchard_core.utils", core / "utils")):
            _namespace(name, path)
        backbone = _namespace("robo_orchard_lab.models.finegrasp.backbone", lab / "models/finegrasp/backbone")
        backbone.MinkUNet = importlib.import_module("robo_orchard_lab.models.finegrasp.backbone.minkunet").MinkUNet
        _namespace("robo_orchard_lab.ops", lab / "ops")
        _namespace("robo_orchard_lab.ops.knn", lab / "ops/knn")
        training_knn = types.ModuleType("robo_orchard_lab.ops.knn.knn_modules")
        training_knn.knn = _inference_only_knn
        sys.modules[training_knn.__name__] = training_knn
        module = importlib.import_module("robo_orchard_lab.models.finegrasp.finegrasp")
        self.utils = importlib.import_module("robo_orchard_lab.models.finegrasp.utils")
        config = {key: value for key, value in json.loads(config_path.read_text()).items()
                  if key not in ("__config_type__", "class_type")}
        self.model = module.FineGrasp(module.FineGraspConfig(**config))
        state = load_file(checkpoint, device="cpu")
        if any(not torch.isfinite(value).all() for value in state.values()):
            raise RuntimeError("checkpoint contains nonfinite tensors")
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(device="cuda", dtype=torch.float32)
        self._graspable_guard = self.model.graspable.register_forward_hook(
            lambda _module, _inputs, output: require_graspable_points(
                output, self.model.graspness_threshold, torch))
        for loaded in tuple(sys.modules.values()):
            filename = getattr(loaded, "__file__", None)
            if not filename:
                continue
            try:
                relative = str(Path(filename).resolve().relative_to(root.resolve()))
            except ValueError:
                continue
            if indexed.get(relative) != sha_file(filename):
                raise RuntimeError("an imported local module is absent from the verified source inventory")
        self.torch, self.lock = torch, threading.Lock()
        self.identity = {"backend": "finegrasp", "variant": "FineGrasp-GraspNet1B",
                         "model_repository": MODEL_ID, "model_revision": MODEL_REVISION,
                         "source_revision": SOURCE_REVISION, "checkpoint_sha256": CHECKPOINT_SHA,
                         "checkpoint_hash_kind": "file", "fully_loaded": True,
                         "adapter_sha256": sha_file(__file__), "runtime_source_manifest_sha256": sha_file(inventory_path),
                         "runtime_packages": {name: version(name) for name in ("torch", "numpy", "open3d", "safetensors", "fastapi")},
                         "inference": {"dtype": "float32", "sample_points": 20000, "sample_seed": 2025,
                                       "rgb_used": False, "training_knn": "disabled; raises if reached",
                                       "segmentation_seed_tolerance_m": 0.005, "collision_threshold": 0.01,
                                       "collision_voxel_m": 0.01, "nms": "none; descending model score",
                                       "max_model_gripper_width_m": 0.1,
                                       "point_cloud_z_crop": "none unless explicitly requested",
                                       "local_regions": "full-request points inside the observed segment AABB expanded by the fixed local_context margin",
                                       "local_regions_false": "all full-request points; unchanged",
                                       "local_context": {
                                           "margin_each_axis_m": LOCAL_CONTEXT_MARGIN_M,
                                           "bounds": "inclusive min/max of original observed segment, float64 bounds arithmetic",
                                           "source": "adapter fixed-margin policy; not an official FineGrasp default",
                                           "coordinate_translation_or_rescaling": False,
                                           "post_filter_segment": "original request segment, unchanged"},
                                       "empty_result_policy": "batch-one graspable forward hook; unchanged argmax-objectness and strict graspness threshold; exact zero mask returns empty rows for that pass; other faults remain503",
                                       "graspness_threshold": self.model.graspness_threshold,
                                       "diagnostic_input_capture": {
                                           "enabled": self.diagnostic_dir is not None,
                                           "directory": str(self.diagnostic_dir) if self.diagnostic_dir else None,
                                           "contents": "public full/segment camera point clouds and request options only; no host state"},
                                       "legacy_max_retries": "accepted; no synthetic camera-view retries"},
                         "output_contract": {"frame": "input OpenCV camera frame, metres",
                                             "pose": "R_C=R_F[:,[1,2,0]]; t_C=p+(depth-0.1034)*R_F[:,0]",
                                             "contact_pts": "observed model seeds; not measured physical contacts",
                                             "scores": "raw model scores; may be negative; not probabilities or calibrated confidence",
                                             "native_wrapper": "ASPIRE subsequently right-multiplies Trans(0,0,0.12)",
                                             "collision_proxy": "FineGrasp canonical gripper; not a Panda mesh or reachability check",
                                             "physical_success_guaranteed": False}}

    def metadata(self):
        return self.identity

    def _predict_pass(self, inputs):
        try:
            output = self.model(inputs)
        except NoGraspablePoints:
            return np.empty((0, 17), dtype=np.float32)
        return self.utils.pred_decode(output, 0.1, 1024)[0].cpu().numpy()

    def infer(self, full, segment, options):
        import open3d as o3d
        from scipy.spatial import cKDTree

        if self.diagnostic_dir is not None:
            stem = self.diagnostic_dir / ("public_input_" + uuid.uuid4().hex)
            np.savez_compressed(stem.with_suffix(".npz"), full=full, segment=segment)
            stem.with_suffix(".json").write_text(json.dumps({
                "schema": "fede.finegrasp.public-input.v1", "options": options,
                "arrays": stem.with_suffix(".npz").name,
                "array_sha256": sha_file(stem.with_suffix(".npz")),
                "scope": "public request-derived camera-frame point clouds only; no host simulator state",
            }, indent=2) + "\n")
        if not len(full) or not len(segment):
            return np.empty((0, 17))
        cloud = select_input_cloud(full, segment, options["local_regions"])
        if not len(cloud):
            return np.empty((0, 17))
        rows = []
        with self.lock, self.torch.inference_mode():
            rng = np.random.default_rng(2025)
            for _ in range(options["forward_passes"]):
                indices = (rng.choice(len(cloud), 20000, replace=False) if len(cloud) >= 20000
                           else np.r_[np.arange(len(cloud)), rng.choice(len(cloud), 20000 - len(cloud), replace=True)])
                points = cloud[indices]
                pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
                pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
                inputs = {"point_clouds": self.torch.from_numpy(points)[None].cuda(),
                          "cloud_normal": self.torch.from_numpy(np.asarray(pcd.normals).astype(np.float32))[None].cuda(),
                          "coordinates_for_voxel": self.torch.from_numpy(points / 0.005)[None].cuda()}
                rows.append(self._predict_pass(inputs))
            predicted = np.concatenate(rows)
            predicted = predicted[(predicted[:, 1] > 0) & (predicted[:, 1] < 0.1)]
            if options["filter_grasps"] and len(predicted):
                distances = cKDTree(segment).query(predicted[:, 13:16])[0]
                predicted = predicted[distances <= 0.005]
            if len(predicted):
                detector = self.utils.ModelFreeCollisionDetector(full, voxel_size=0.01)
                mask = np.concatenate([detector.detect(_Rows(batch), approach_dist=0.05, collision_thresh=0.01)
                                       for batch in np.array_split(predicted, max(1, (len(predicted) + 31) // 32))])
                predicted = predicted[~mask]
            self.torch.cuda.synchronize()
        return predicted[np.argsort(-predicted[:, 0], kind="stable")]


def create_app(runtime):
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="FineGrasp candidate ASPIRE adapter")

    @app.get("/metadata")
    def metadata():
        return runtime.metadata()

    def handle(body, point_clouds):
        try:
            full, segment, options = parse_request(body, point_clouds)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            rows = runtime.infer(full, segment, options)
            grasps, scores, seeds = grasp_rows_to_cgn(rows)
        except Exception as exc:
            LOGGER.exception("FineGrasp proposal generation failed")
            raise HTTPException(503, "FineGrasp inference failed; no grasp proposals returned") from exc
        return {"grasps_base64": encode_array(grasps), "scores_base64": encode_array(scores),
                "contact_pts_base64": encode_array(seeds), "model": MODEL_ID,
                "metadata": {"proposal_count": len(rows), "physical_task_success": None}}

    @app.post("/plan")
    def plan(body: dict):
        return handle(body, False)

    @app.post("/plan_point_clouds")
    def plan_point_clouds(body: dict):
        return handle(body, True)

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, default=ROOT)
    parser.add_argument("--port", type=int, default=8115)
    parser.add_argument("--diagnostic-dir", type=Path, default=None,
                        help="Optional public input point-cloud capture under runs/test; disabled by default")
    args = parser.parse_args()
    import uvicorn
    runtime = FineGraspRuntime(args.model_root, args.diagnostic_dir)  # Complete load is required before listening.
    uvicorn.run(create_app(runtime), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
