"""Generic grasp-to-Panda reference algebra; no robot, scene, or model execution."""
import math

import numpy as np
import pytest

from tools.fede.aspire_finegrasp_service import grasp_rows_to_cgn


def transform(angle=0., z=0.):
    result = np.eye(4)
    c, s = math.cos(angle), math.sin(angle)
    result[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    result[2, 3] = z
    return result


@pytest.mark.parametrize("angles", [(0., 0.), (.4, 1.1), (-1.2, math.pi)])
@pytest.mark.parametrize("depth", [.01, .04])
def test_service_public_wrapper_and_nominal_ik_preserve_jaw_baseline(angles, depth):
    yaw, tilt = angles
    x_rotation = np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)],
                          [0, math.sin(tilt), math.cos(tilt)]])
    rotation = transform(yaw)[:3, :3] @ x_rotation
    seed = np.array([.24, -.17, .61])
    row = np.array([.8, .06, .02, depth, *rotation.ravel(), *seed, 0.])
    poses, _, _ = grasp_rows_to_cgn(row[None])
    service = poses[0]
    proposal = service @ transform(z=.12)
    nominal_input = proposal @ transform(math.pi / 2) @ transform(z=-.013)
    nominal_hand = nominal_input @ transform(z=-.107)
    assert np.allclose(nominal_hand[:3, 3], service[:3, 3])
    assert np.allclose(nominal_hand[:3, :3], service[:3, :3] @ transform(math.pi / 2)[:3, :3])
    # URDF local +Y is the closing direction; after registration it matches
    # CGN local -X, preserving an unordered pair of jaws and full palm geometry.
    assert np.allclose(nominal_hand[:3, 1], -rotation[:, 1])
    assert np.allclose(nominal_hand[:3, 2], rotation[:, 0])
    tcp = (nominal_hand @ transform(z=.1034))[:3, 3]
    assert np.allclose(tcp, seed + depth * rotation[:, 0])
    # Reusing the proposal orientation directly would close at 90 degrees.
    assert abs(np.dot(proposal[:3, 1], rotation[:, 1])) < 1e-12


@pytest.mark.parametrize("base_yaw", [0., math.pi])
def test_complete_sim_palm_conversion_includes_model_and_mount_once(base_yaw):
    # These model constants are derived from the published XML/URDF, not a
    # scene/object calibration. The separate source/mesh audit records hashes.
    delta = -2 * math.atan2(.383, .924) + math.pi / 4
    model_difference = transform(delta, -.0005)
    mount_difference = transform(z=-.01)
    proposal = transform(base_yaw + .31)
    proposal[:3, 3] = [.37, -.24, .59]
    desired_palm = proposal @ transform(z=-.12) @ transform(math.pi / 2)
    actual_input = (np.linalg.inv(mount_difference) @ proposal
                    @ transform(math.pi / 2 - delta) @ transform(z=-.0125))
    achieved_palm = mount_difference @ actual_input @ transform(z=-.107) @ model_difference
    assert np.allclose(achieved_palm, desired_palm, atol=1e-14)
    # This is a different registration from nominal-only; combining both
    # formulas adds a second 90-degree rotation and cannot preserve the palm.
    doubled_input = actual_input @ transform(math.pi / 2) @ transform(z=-.013)
    doubled_palm = mount_difference @ doubled_input @ transform(z=-.107) @ model_difference
    assert not np.allclose(doubled_palm, desired_palm)
