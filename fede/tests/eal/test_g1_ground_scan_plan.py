"""Ground-only scan planning retains original optics and native read authority."""
import copy

import numpy as np
import pytest

from fede.eal.g1_camera import g1_tote_camera_mount
from fede.eal.g1_scan_plan import (
    CameraModel, FootMap, enumerate_stations, plan_exchange_reads,
    plan_fresh_read_routes,
)


def actor():
    mount = np.eye(4)
    mount[:3, 3] = [.10276272296905518, .01753, .42987]
    return {
        'sim_time': 20.,
        'joint_names': ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint'],
        'joint_positions': [0., 0., 0.],
        'odometry': {'position_xyz': [0., -1., .78], 'quaternion_xyzw': [0., 0., 0., 1.]},
        'camera_calibration': {
            'head_link_name': 'torso_link',
            'head_to_optical_matrix': (g1_tote_camera_mount(mount) @ np.diag([1., -1., -1., 1.])).tolist(),
            'width': 640, 'height': 480,
            'intrinsics': {'fx': 500., 'fy': 500., 'cx': 320., 'cy': 240.},
        },
    }


def record(identity, position):
    return {
        'id': identity, 'position_xyz': position, 'rotation_xyzw': [0., 0., 0., 1.],
        'label_local_pose': {
            'corners_local_xyz': [[-.1, -.2, -.05], [.1, -.2, -.05],
                                  [.1, -.2, .05], [-.1, -.2, .05]],
            'normal_local': [0., -1., 0.],
        },
    }


def public_and_goal():
    public = {'workcell': {
        'navigation': {'bounds_xy': [[-6., -6.], [6., 6.]], 'obstacles': [
            {'id': 'retained_far_fixture', 'center_xyz': [-4., 4., 1.],
             'dimensions_xyz': [.5, .5, 2.], 'yaw_rad': 0.}]},
        'nominal_totes': [record('new', [0., 1., 1.1]), record('old', [2., 1., 1.1])],
        'regions': {'slot': record('slot', [0., 1., 1.1]),
                    'dispatch': record('dispatch', [2., 1., 1.1])},
    }}
    goal = {'spare_bin_ids': ['new'], 'old_bin_id': 'old', 'slot_id': 'slot',
            'destination_id': 'dispatch'}
    return public, goal


def test_ground_entrypoint_uses_measured_pelvis_and_no_station_or_elevation_actions():
    native_actor = actor()
    public, goal = public_and_goal()
    before = copy.deepcopy((native_actor, public, goal))
    result = plan_exchange_reads(native_actor, public, goal, placement_complete_time=19.)
    assert result['status'] == 'nominal_candidates'
    assert result['support_mode'] == 'floor'
    assert result['native_floor_pelvis_height_m'] == .78
    assert result['elevation_station_observation_required'] is False
    assert result['obstacle_ids_preserved'] == ['retained_far_fixture']
    for route in result['routes']:
        assert route['requires_elevation_station'] is False
        assert route['native_elevation_transition_m'] == []
        assert route['motion_reference']['elevation_reference_m_s'] is None
        assert not any('raise' in s or 'lower' in s or 'home' in s for s in route['steps'])
        for station in (route['rack_station'], route['old_station']):
            assert station['elevation_m'] == 0.
            assert station['base_world_matrix'][2][3] == .78
            assert station['on_platform'] is False
            assert station['docking_margin_m'] is None
            assert station['native_verified'] is False
            assert all(m['native_read_accepted'] is False for m in station['measurements'])
    assert (native_actor, public, goal) == before


def test_floor_views_do_not_raise_robot_to_unreadable_upper_labels():
    native_actor = actor()
    model = CameraModel.from_actor(native_actor)
    high = {'corners_world': np.array([[-.1, 0., 3.95], [.1, 0., 3.95],
                                       [.1, 0., 4.05], [-.1, 0., 4.05]]),
            'normal_world': np.array([0., -1., 0.])}
    nav = FootMap({'bounds_xy': [[-6., -6.], [6., 6.]], 'obstacles': []})
    assert enumerate_stations(model, native_actor, [high], nav, floor_pelvis_z=.78) == []


def test_ground_camera_uses_actual_waist_and_body_tilt_in_native_source_frame():
    from scipy.spatial.transform import Rotation
    from fede.eal.g1_scan_plan import native_mjcf_body_frames
    from fede.eal.scenes.embodiments import BENCHMARK

    native_actor = actor()
    native_actor['joint_positions'] = [.013, -.027, .219]
    native_actor['odometry']['quaternion_xyzw'] = Rotation.from_euler('xyz', [.02, -.01, .7]).as_quat().tolist()
    model = CameraModel.from_actor(native_actor)
    joints = dict(zip(native_actor['joint_names'], native_actor['joint_positions']))
    frames, _ = native_mjcf_body_frames(joints, BENCHMARK / 'assets/robot/g1_grasp/g1_closd_grasp_deploy.xml')
    base = np.eye(4)
    base[:3, :3] = Rotation.from_quat(native_actor['odometry']['quaternion_xyzw']).as_matrix()
    base[:3, 3] = native_actor['odometry']['position_xyz']
    expected = base @ frames['torso_link'] @ model.local
    assert model.optical(native_actor) == pytest.approx(expected, abs=1e-12)
    nominal = copy.deepcopy(native_actor)
    nominal['joint_positions'] = [0., 0., 0.]
    assert np.linalg.norm(model.optical(native_actor) - model.optical(nominal)) > .1


def test_ground_route_rejects_elevated_candidate_without_inventing_lift_rate():
    nav = FootMap({'bounds_xy': [[-6., -6.], [6., 6.]], 'obstacles': []})
    with pytest.raises(ValueError, match='elevated_candidate_without_native_station'):
        plan_fresh_read_routes([{'elevation_m': .2}], [], nav)


@pytest.mark.parametrize('channel', ['actor', 'public'])
def test_one_sided_legacy_station_channel_remains_unknown(channel):
    native_actor = actor()
    public, goal = public_and_goal()
    if channel == 'actor':
        native_actor['elevation_stations'] = {'shelf_lift': {'position_m': .2}}
    else:
        public['workcell']['elevation_stations'] = {'shelf_lift': {'upper_m': .65}}
    result = plan_exchange_reads(native_actor, public, goal, placement_complete_time=19.)
    assert result['status'] == 'unknown'
    assert 'inconsistent_native_elevation_station_channels' in result['reason']
    assert result['native_first_hits_verified'] is False
