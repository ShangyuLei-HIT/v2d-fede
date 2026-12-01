"""Actual observation/settle methods with explicit CPU native-read doubles.

Synthetic pose/time values exercise observation protocol, not simulated motion.
The same real NativePoseVelocity is used; no readiness flag is fabricated.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.backends.isaac_tote import IsaacToteBackend
from fede.eal.elevation_station import NativePoseVelocity


def backend(robot='g1_dex3', *, station=False):
    b = IsaacToteBackend.__new__(IsaacToteBackend)
    b.profile = {'id': robot}
    if robot == 'g1_dex3':
        from fede.eal.scenes.catalog import sorting_runtime_contract
        b.balance_limits = sorting_runtime_contract()['runtime_settings']['effective']['physics']
    b.manifest = {'physics_hz': 1000, 'bins': [], 'products': [], 'regions': {}}
    b.spec = {'goal': {'reserve_id': 'reserve', 'spare_bin_ids': []}}
    b.dt = .001
    b.elevation_stations = ({'shelf_lift': SimpleNamespace(
        state=lambda: {'valid': True, 'position_m': 0.}, step=lambda dt: None)} if station else {})
    b.elevation_base_encoder = NativePoseVelocity()
    b.measured_position = np.array([0., 0., .78 if robot == 'g1_dex3' else 0.])
    b.base = SimpleNamespace(
        get_world_pose=lambda: (b.measured_position.copy(), np.array([1., 0., 0., 0.])),
        get_linear_velocity=lambda: np.array([9., 8., 7.]),
        get_angular_velocity=lambda: np.zeros(3))
    b.robot = SimpleNamespace(dof_names=['stub'], get_joint_positions=lambda: np.zeros(1),
                             get_joint_velocities=lambda: np.zeros(1))
    b.position_targets, b.velocity_targets = {'stub': 0.}, {}
    b.camera = None
    b.tool_results = []
    b.terminal = SimpleNamespace(receipts=[])
    # Engine time deliberately differs; canonical frozen tick clock wins.
    b.world = SimpleNamespace(current_time_step_index=10000, current_time=99.)
    b.contacts = set()
    b.render = False
    return b


def observation(b, tick=0):
    return b._observation('cpu_protocol', 0, tick)


def test_stationless_G1_observation_has_unready_window_until_true_time_span():
    b = backend()
    first = observation(b)
    odom = first['robot_observable']['odometry']
    assert odom['pose_window_ready'] is False
    assert odom['pose_window_seconds'] == 0.
    assert odom['linear_velocity'] == [9., 8., 7.]
    assert 'elevation_stations' not in first['robot_observable']
    assert 'elevation_stations' not in first['world_fact']
    b.world.current_time_step_index += 100
    b.world.current_time = 101.
    b.measured_position[0] = .02
    half = observation(b, 1)
    assert half['sim_time'] == pytest.approx(10.1)
    assert half['robot_observable']['odometry']['pose_window_ready'] is False
    b.world.current_time_step_index += 100
    b.measured_position[0] = .04
    ready = observation(b, 2)['robot_observable']['odometry']
    assert ready['pose_window_ready'] is True
    assert ready['pose_window_seconds'] == pytest.approx(.2)
    assert ready['pose_window_velocity_xyz'] == pytest.approx([.2, 0., 0.])
    assert b.elevation_base_encoder.history[-1][0] == pytest.approx(10.2)


def test_duplicate_observation_does_not_advance_window_or_hide_same_tick_pose_change():
    b = backend()
    first = observation(b)
    history = list(b.elevation_base_encoder.history)
    second = observation(b, 1)
    assert list(b.elevation_base_encoder.history) == history
    assert first['robot_observable']['odometry'] == second['robot_observable']['odometry']
    b.measured_position[0] += .000001
    with pytest.raises(ValueError, match='without a physical tick'):
        observation(b, 2)


def test_observation_rejects_backwards_native_tick_even_if_engine_time_increases():
    b = backend()
    observation(b)
    b.world.current_time_step_index -= 1
    b.world.current_time += 1.
    with pytest.raises(ValueError, match='clock moved backwards'):
        observation(b, 1)


def test_floor_G1_settle_uses_only_existing_steps_and_first_observation_has_real_history():
    b = backend()
    b.settle_steps = 250
    steps = []
    b._balance_step = lambda: None
    def step(*, render):
        assert render is False
        steps.append(b.world.current_time_step_index)
        b.world.current_time_step_index += 1
        b.measured_position[0] += .0001
    b.world.step = step
    b._settle_native_world()
    assert len(steps) == 250 and b.world.current_time_step_index == 10250
    before = list(b.elevation_base_encoder.history)
    sample = observation(b)
    odom = sample['robot_observable']['odometry']
    assert odom['pose_window_ready'] is True
    assert odom['pose_window_velocity_xyz'] == pytest.approx([.1, 0., 0.])
    assert list(b.elevation_base_encoder.history) == before
    assert 'elevation_stations' not in sample['world_fact']


def test_stationless_TIAGO_observation_is_unchanged():
    b = backend('pal_tiago_dual')
    # Real setup creates this encoder, but floor TIAGo must not consult it.
    b.elevation_base_encoder.update = lambda *args: pytest.fail('Unexpected floor TIAGo encoder change')
    assert 'pose_window_ready' not in observation(b)['robot_observable']['odometry']


def test_legacy_TIAGO_station_still_gets_same_native_pose_encoder():
    b = backend('pal_tiago_dual', station=True)
    sample = observation(b)
    assert sample['robot_observable']['odometry']['pose_window_ready'] is False
    assert sample['robot_observable']['elevation_stations']['shelf_lift']['position_m'] == 0.
    assert len(b.elevation_base_encoder.history) == 1
