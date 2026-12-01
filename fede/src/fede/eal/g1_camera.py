"""Fixed G1 tote ego optics on the installed torso camera's optical centre."""
from __future__ import annotations

import math

import numpy as np

# Measured from the captured native G1 torso_link/Geom_41 collider in its
# torso frame; the original optical X=.0576235 lies inside this convex hull.
G1_HEAD_COLLIDER_FRONT_X_M = .07776272296905518
G1_OPTICAL_CLEARANCE_M = .025
G1_TOTE_CAMERA_DOWN_DEGREES = 10.


def g1_tote_camera_mount(source_mount):
    """Face shelf labels from a source-height optical centre outside the head hull."""
    result = np.asarray(source_mount, dtype=float).copy()
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise ValueError("G1 source camera mount must be a finite homogeneous matrix")
    down = math.radians(G1_TOTE_CAMERA_DOWN_DEGREES)
    # G1 torso +X is forward, +Z is up; USD camera -Z is forward.
    result[:3, :3] = [[0., math.sin(down), -math.cos(down)],
                     [-1., 0., 0.], [0., math.cos(down), math.sin(down)]]
    result[0, 3] = max(result[0, 3], G1_HEAD_COLLIDER_FRONT_X_M + G1_OPTICAL_CLEARANCE_M)
    return result
