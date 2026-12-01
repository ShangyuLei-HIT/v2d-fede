"""Fixed added head-camera mount for the imported TIAGo++ source geometry.

The head link has +X forward, +Y up and +Z right at zero head joints. Its
enabled convex-hull collider ends at local X=0.108000003 m. The added optical
centre sits 27 mm beyond that front surface, rather than inside the head.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

HEAD_CAMERA_TRANSLATION_M = (0.135, 0.020, 0.0)
HEAD_CAMERA_DOWNWARD_SLOPE = 0.17
HEAD_COLLIDER_FRONT_X_M = 0.1080000028014183


def tiago_head_camera_mount():
    """Return head-link to USD camera (-Z forward, +Y up), column convention.

    This fixed extrinsic is independent of startup head sag and base heading.
    Its nominal view points forward and down by atan(0.17). RGB, native depth,
    barcode rays and disclosed actor FK must all use this same transform.
    """
    slope = HEAD_CAMERA_DOWNWARD_SLOPE
    norm = math.sqrt(1.0 + slope * slope)
    mount = np.eye(4)
    mount[:3, :3] = [
        [0.0, slope / norm, -1.0 / norm],
        [0.0, 1.0 / norm, slope / norm],
        [1.0, 0.0, 0.0],
    ]
    mount[:3, 3] = HEAD_CAMERA_TRANSLATION_M
    return mount


def solve_head_aim(kinematics, joints, base, target_xyz, *, head_to_optical=None, max_nfev=100):
    """Aim source head FK from actual proprioception at a public world point.

    Returns bounded head joint targets and numerical pointing quality. It reads
    no scene/body state. The caller must still verify the native camera view and
    label visibility; pointing at a point does not establish barcode acceptance.
    """
    base = np.asarray(base, dtype=float)
    target = np.asarray(target_xyz, dtype=float)
    mount = (
        tiago_head_camera_mount() @ np.diag([1.0, -1.0, -1.0, 1.0])
        if head_to_optical is None
        else np.asarray(head_to_optical, dtype=float)
    )
    for matrix in (base, mount):
        if (
            matrix.shape != (4, 4)
            or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(matrix[:3, :3]) < 0.99
        ):
            raise ValueError("Head aim requires finite proper base and optical transforms")
    if target.shape != (3,) or not np.isfinite(target).all():
        raise ValueError("Head aim requires a finite public world target")
    if isinstance(max_nfev, bool) or not isinstance(max_nfev, int) or not 1 <= max_nfev <= 10000:
        raise ValueError("Head aim solver budget must be a bounded positive integer")
    names = ["head_1_joint", "head_2_joint"]
    limits = np.asarray([kinematics.profile["joints"][name]["control_limits"] for name in names])

    def ray(q):
        optical = kinematics.frames({**joints, **dict(zip(names, q))}, base)["head_2_link"] @ mount
        vector = optical[:3, :3].T @ (target - optical[:3, 3])
        distance = float(np.linalg.norm(vector))
        if distance < 1e-6:
            raise ValueError("Head aim target coincides with the optical centre")
        return vector / distance, distance

    def residual(q):
        direction, _ = ray(q)
        return [direction[0], direction[1], min(direction[2] - 0.1, 0.0) * 3.0]

    seed = np.clip([joints[name] for name in names], limits[:, 0] + 1e-8, limits[:, 1] - 1e-8)
    solution = least_squares(residual, seed, bounds=(limits[:, 0], limits[:, 1]), max_nfev=max_nfev)
    direction, distance = ray(solution.x)
    angle = math.atan2(float(np.linalg.norm(direction[:2])), float(direction[2]))
    return dict(zip(names, map(float, solution.x))), {
        "converged": bool(solution.success),
        "pointing_error_rad": angle,
        "target_distance_m": distance,
        "target_in_front": bool(direction[2] > 0.0),
        "function_evaluations": int(solution.nfev),
        "pose_source": "actor_base_odometry_and_source_head_fk",
    }
