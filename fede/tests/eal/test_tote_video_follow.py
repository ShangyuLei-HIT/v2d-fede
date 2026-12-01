"""The spectator follows native translation and leaves the optical basis proper."""
import numpy as np
from scipy.spatial.transform import Rotation

from fede.eal.tote_video import follow_camera_pose


def test_follow_camera_points_at_body_with_usd_minus_z_and_translates_exactly():
    first, quaternion = follow_camera_pose([0., 0., 0.])
    moved, moved_quaternion = follow_camera_pose([1.3, -.4, .02])
    np.testing.assert_allclose(moved - first, [1.3, -.4, .02])
    np.testing.assert_allclose(moved_quaternion, quaternion)
    rotation = Rotation.from_quat([*quaternion[1:], quaternion[0]]).as_matrix()
    target = np.array([0., 0., .95])
    ray = (target - first) / np.linalg.norm(target - first)
    np.testing.assert_allclose(-rotation[:, 2], ray, atol=1e-14)
    assert rotation[2, 1] > .9
