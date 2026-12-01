"""CPU recording-boundary checks; these do not certify native physical work."""
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.backends.isaac_tote import IsaacToteBackend
from fede.eal.native_visual_capture import SparseNativeVisualCapture, tote_visual_pose_sample
from test_tote_policy_boundary import boundary_backend


class LinkReadback:
    def __init__(self):
        self.reads = 0
        self.height = 1.

    def get_link_transforms(self):
        self.reads += 1
        return np.asarray([[[0., 0., self.height, 0., 0., 0., 1.]]])


def visual_backend(robot, hz):
    backend = boundary_backend()
    backend.profile = {**backend.profile, 'id': robot}
    backend.manifest = {'physics_hz': hz}
    backend.dt = 1. / hz
    reader = LinkReadback()
    name = 'pelvis' if robot == 'g1_dex3' else 'base_link'
    backend.robot = SimpleNamespace(_articulation_view=SimpleNamespace(
        body_names=[name], _physics_view=reader))
    backend.base = SimpleNamespace(prim_path='/World/Robot/' + name)
    backend._eal_visual_robot_paths = {name: backend.base.prim_path}
    backend.bodies = {}
    backend.camera = None
    backend._eal_visual_capture = SparseNativeVisualCapture(.04)
    world = {'tote_exchange': {'bins': {}, 'products': {}}, 'inventory_products': {}}
    return backend, reader, world


@pytest.mark.parametrize('robot,hz', [('g1_dex3', 1000), ('pal_tiago_dual', 120)])
@pytest.mark.parametrize('branch_epoch', [0, 1])
def test_initialization_to_task_recording_rebuilds_sampling_clock_at_real_run_boundary(
        robot, hz, branch_epoch, monkeypatch):
    backend, reader, world = visual_backend(robot, hz)
    # The real initialization probe ran before a cold start reset the World
    # clock. Retain its sample so we can prove it is not reused or mutated.
    previous = backend._eal_visual_capture
    probe = tote_visual_pose_sample(backend, 5.5, world)
    assert probe['robot_link_transforms_xyzw'][0][2] == 1.
    backend.world.tick = int(2.5 * hz)
    reader.height = 2.
    monkeypatch.setenv('FEDE_NATIVE_VISUAL_POSE_PERIOD_S', '.5')
    observed = []

    class FirstObservationCaptured(Exception):
        pass

    def observation(attempt, epoch, tick):
        sample = tote_visual_pose_sample(backend, backend.world.tick / hz, world)
        observed.append((attempt, epoch, tick, sample))
        raise FirstObservationCaptured

    backend._observation = observation
    before_tick, before_targets = backend.world.tick, dict(backend.position_targets)
    with pytest.raises(FirstObservationCaptured):
        backend.run_attempt({'attempt_id': 'native_attempt', 'branch_epoch': branch_epoch,
                             'policy': lambda *_: None, 'max_actions': 1})
    attempt, epoch, tick, first = observed[0]
    assert (attempt, epoch, tick) == ('native_attempt', branch_epoch, 0)
    assert first['native_visual_pose_capture'] is True
    assert first['robot_link_transforms_xyzw'][0][2] == 2.
    assert reader.reads == 2
    assert backend._eal_visual_capture is not previous
    assert backend._eal_visual_capture.period_s == .04  # frozen, not ambient
    assert previous.last_time == 5.5
    assert probe['robot_link_transforms_xyzw'][0][2] == 1.
    assert backend.world.tick == before_tick and backend.position_targets == before_targets
    assert backend.applied == []
    # No implicit reset is allowed inside the task's recording epoch.
    with pytest.raises(ValueError, match='clock moved backwards'):
        tote_visual_pose_sample(backend, 2.4, world)


def test_cold_stage_boundary_discards_only_stage_derived_visual_reader_cache():
    backend, reader, _ = visual_backend('g1_dex3', 1000)
    previous = backend._eal_visual_capture
    backend.camera_local = np.eye(4)
    before = backend.camera_local.copy()
    backend._begin_visual_recording_epoch(cold_stage=True)
    assert not hasattr(backend, '_eal_visual_robot_paths')
    assert backend._eal_visual_capture is not previous
    assert backend._eal_visual_capture.period_s == previous.period_s
    assert reader.reads == 0 and np.array_equal(backend.camera_local, before)
    assert backend.world.tick == 0 and backend.applied == []


@pytest.mark.parametrize('present', [False, True])
def test_recording_boundary_preserves_absent_or_explicitly_disabled_capture(present, monkeypatch):
    backend = IsaacToteBackend.__new__(IsaacToteBackend)
    if present:
        backend._eal_visual_capture = None
    monkeypatch.setenv('FEDE_NATIVE_VISUAL_POSE_PERIOD_S', '.04')
    backend._begin_visual_recording_epoch()
    assert hasattr(backend, '_eal_visual_capture') is present
    if present:
        assert backend._eal_visual_capture is None
