"""Explicit optional ASPIRE perception/grasp clients; never relabel a backend.

The original Panda/R1 IK and motion services are deliberately not applied to
G1/TIAGO: they encode different robot geometry. Native source IK remains the
configured robotics backend. These clients return proposals, never task grades.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from .logistics_skills import failure
from .timing import timing_measure

ROOT = Path(__file__).resolve().parents[3]


def upstream():
    root = ROOT / "renference/code/ASPIRE/src"
    if not (root / "cap_harness/contracts.py").is_file():
        raise RuntimeError("frozen ASPIRE provider sources are absent")
    if str(root) not in sys.path: sys.path.insert(0, str(root))
    import cap_harness.contracts as contracts
    if not Path(contracts.__file__).resolve().is_relative_to(root.resolve()):
        raise RuntimeError("ASPIRE provider contracts resolved outside frozen sources")
    return contracts


def portable_error(result, backend):
    error = result.error
    return failure(str(getattr(error.code, "value", error.code)), error.message,
                   backend=backend, details=dict(error.details or {}))


def segment(skills, frame, *, backend, text=None, points=None):
    if backend not in {"groundingdino_sam2_1", "sam3"}:
        return failure("unsupported_backend", "unknown segmentation backend", backend=backend)
    # An OpenAPI-compatible wire format is not evidence of model identity.
    import requests
    url = "http://127.0.0.1:8114"
    try:
        with timing_measure("provider.perception.network_wait", category="provider"):
            session = requests.Session(); session.trust_env = False
            response = session.get(url + "/openapi.json", timeout=(2, 5)); response.raise_for_status()
            title = response.json().get("info", {}).get("title", "")
        expected = "FEDE GroundingDINO + SAM2.1" if backend == "groundingdino_sam2_1" else "SAM3"
        if (title != expected if backend == "groundingdino_sam2_1" else "sam3" not in title.lower()):
            return failure("backend_identity_mismatch", "segmentation service identity differs from request",
                           requested=backend, observed_title=title)
        contracts = upstream()
        from cap_harness.providers.sam3.client import Sam3Provider
        provider = Sam3Provider(url, timeout_s=(2, 60), max_retries=0, session=session)
        q = np.roll(Rotation.from_matrix(np.asarray(frame.world_camera)[:3, :3]).as_quat(), 1)
        observation = contracts.CameraObservation(rgb=np.asarray(frame.rgb)[..., :3], depth_m=np.asarray(frame.depth),
            intrinsics=np.asarray(frame.intrinsics), frame="ego", timestamp_s=float(frame.time),
            camera_pose=contracts.Pose(position=np.asarray(frame.world_camera)[:3, 3], quaternion_wxyz=q, frame="world"))
        with timing_measure("provider.perception.network_wait", category="provider"):
            result = provider.segment_text(observation, text) if text is not None else provider.segment_points(observation, np.asarray(points))
        if not result.ok: return portable_error(result, backend)
        masks = [skills._mask(item.mask, frame) for item in result.segmentations]
        for mask in masks: mask["provenance"] = "actual_rgb_" + backend
        return {"ok": True, "masks": masks, "labels": [item.label for item in result.segmentations],
                "scores": [item.score for item in result.segmentations], "backend": backend,
                "observed_service_title": title, "uses_world_fact": False}
    except (requests.RequestException, RuntimeError, ValueError, ImportError) as error:
        return failure("provider_unavailable", str(error), backend=backend)
    finally:
        if "session" in locals(): session.close()


def grasps(cloud, *, backend, max_candidates):
    if backend != "contact-graspnet":
        return failure("unsupported_backend", "unknown grasp backend", backend=backend)
    try:
        contracts = upstream()
        from cap_harness.providers.graspnet.client import ContactGraspNetProvider
        import requests
        session = requests.Session(); session.trust_env = False
        provider = ContactGraspNetProvider(timeout_s=(2, 90), max_retries=0, service_max_retries=0, session=session)
        points = contracts.PointCloud(points=np.asarray(cloud["points"]), frame=cloud["frame"])
        with timing_measure("provider.grasp.network_wait", category="provider"):
            result = provider.generate_grasps(points, max_candidates=max_candidates)
        if not result.ok: return portable_error(result, backend)
        return {"ok": True, "backend": backend, "collision_verified": False,
            "grasps": [{"pose": {"position": item.pose.position.tolist(), "frame": item.pose.frame,
                "quaternion_wxyz": item.pose.quaternion_wxyz.tolist()}, "score": float(item.score),
                "width_m": float(item.width_m), "grasp_verified": False,
                "metadata": dict(item.metadata)} for item in result.grasps]}
    except (RuntimeError, ValueError, ImportError) as error:
        return failure("provider_unavailable", str(error), backend=backend)
    finally:
        if "session" in locals(): session.close()
