import math

import numpy as np

from fede.eal.tiago_camera import (
    HEAD_CAMERA_TRANSLATION_M,
    HEAD_COLLIDER_FRONT_X_M,
    tiago_head_camera_mount,
)


def test_optical_centre_is_outside_source_head_front():
    mount = tiago_head_camera_mount()
    assert np.allclose(mount[:3, 3], HEAD_CAMERA_TRANSLATION_M)
    assert mount[0, 3] - HEAD_COLLIDER_FRONT_X_M > 0.026
    assert np.allclose(mount[:3, :3].T @ mount[:3, :3], np.eye(3))
    assert math.isclose(np.linalg.det(mount[:3, :3]), 1.0)


def test_nominal_head_axes_produce_forward_downward_optical_view():
    # Source head +Y is up and +Z is right at zero head joints.
    head = np.eye(4)
    head[:3, :3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    optical = head @ tiago_head_camera_mount() @ np.diag([1.0, -1.0, -1.0, 1.0])
    assert np.allclose(optical[:3, 0], [0.0, -1.0, 0.0])
    assert np.allclose(optical[:3, 3], [0.135, 0.0, 0.020])
    assert math.isclose(math.atan2(-optical[2, 2], optical[0, 2]), math.atan(0.17))
    changed = tiago_head_camera_mount()
    changed[0, 3] = -100
    assert tiago_head_camera_mount()[0, 3] == 0.135
