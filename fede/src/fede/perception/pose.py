"""Deterministic PCA OBB estimates from segmented camera point clouds."""

from __future__ import annotations

import numpy as np


class PerceptionUnavailable(RuntimeError):
    """The sensor does not contain enough information; oracle fallback is forbidden."""


def estimate_point_cloud_pose(points, *, min_points=12):
    world = np.asarray(points, dtype=np.float64)
    if world.ndim != 2 or world.shape[1] != 3:
        raise ValueError("points must be Nx3")
    world = world[np.isfinite(world).all(axis=1)]
    if len(world) < min_points:
        raise PerceptionUnavailable(f"only {len(world)} visible points; need {min_points}")
    center = world.mean(axis=0)
    _, vectors = np.linalg.eigh(np.cov(world - center, rowvar=False))
    rotation = vectors[:, ::-1].copy()
    for axis in range(3):
        pivot = int(np.argmax(np.abs(rotation[:, axis])))
        if rotation[pivot, axis] < 0:
            rotation[:, axis] *= -1
    if np.linalg.det(rotation) < 0:
        rotation[:, -1] *= -1
    local = (world - center) @ rotation
    lower, upper = local.min(axis=0), local.max(axis=0)
    center += rotation @ ((lower + upper) / 2)
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = rotation, center
    return result, {
        "points": len(world),
        "extent": (upper - lower).tolist(),
        "source": "camera_actor_segmentation_depth",
        "p2_accesses": 0,
    }
