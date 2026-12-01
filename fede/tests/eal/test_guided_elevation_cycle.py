"""Machine control/guard tests; no synthetic sample qualifies native physics."""
import copy
import math
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.elevation_station import NativeElevationStation, NativePoseVelocity
from fede.eal.tasks.tote_exchange import _elevation_home
from test_elevation_guides import mechanism, world_base


def machine(monkeypatch, *, y=.34):
    guides = mechanism()
    guides.station['wheel_guides']['dock_corridor_y_m'] = [0., .41]
    guides.config['dock_corridor_y_m'] = [0., .41]
    lift = object.__new__(NativeElevationStation)
    lift.config = {**copy.deepcopy(guides.station), 'native_actuator_evidence_required': True,
                   'upper_m': 1., 'max_speed_m_s': .04, 'dock_margin_m': .45}
    lift.guides, lift.guides_required = guides, True
    lift.target, lift.applied, lift.clock, lift.encoder = 0., 0., None, NativePoseVelocity()
    lift.max_elevated_speed = .15
    lift.actuation = None
    height = [0.]
    lift.deck = SimpleNamespace(
        get_world_pose=lambda: (np.asarray([*lift.config['center_xyz'][:2], .02 + height[0]]), [1., 0., 0., 0.]),
        get_linear_velocity=lambda: [0., 0., 0.])
    targets = []
    lift.drive = SimpleNamespace(GetTargetPositionAttr=lambda: SimpleNamespace(Set=targets.append))
    expected = {row['name']: [f'/World/Robot/wheel_{row["name"]}/Cylinder'] for row in guides.rows}
    lift.expected_wheel_colliders = expected
    heading = lift.config['yaw_rad'] + math.pi/2
    facts = {'position_xyz': world_base(0., y), 'quaternion_xyzw': [0., 0., math.sin(heading/2), math.cos(heading/2)],
             'velocity_xyz': [0., 0., 0.], 'velocity_ready': True,
             'support_contacts': [lift.config['deck_prim_path']], 'contact_pairs': []}
    lift.feedback = lambda: facts
    def step(dt):
        guides.references = {name: value + max(-.03*dt, min(.03*dt, guides.targets[name]-value))
                             for name, value in guides.references.items()}
    monkeypatch.setattr(guides, 'step', step)
    return lift, guides, facts, expected, height


def request(lift, facts, value):
    lift.request(value, robot_position=facts['position_xyz'], robot_velocity=facts['velocity_xyz'],
                 support_contacts=facts['support_contacts'], held_totes=[])


@pytest.mark.parametrize('y', [0., .34, .409])
def test_actual_four_wheel_contacts_gate_lift_for_far_and_near_docking(monkeypatch, y):
    lift, guides, facts, expected, _ = machine(monkeypatch, y=y)
    request(lift, facts, .8)
    lift.step(.01)
    assert lift.applied == 0. and lift.state()['machine_phase'] == 'docking'
    guides.mode = 'closed'  # A software status cannot replace the physical switch.
    lift.step(.01)
    assert lift.applied == 0.
    facts['contact_pairs'] = [(row['body_path'], expected[row['name']][0]) for row in guides.rows]
    lift.step(.01)
    assert lift.applied == pytest.approx(.0004)
    assert lift.state()['guides_ready'] is True


def test_side_guides_cannot_claim_ready_with_the_same_two_wheels_only(monkeypatch):
    lift, guides, facts, expected, _ = machine(monkeypatch)
    for side in ('negative', 'positive'):
        allowed = [path for name, paths in expected.items() if name.startswith(side) for path in paths]
        for name in expected:
            if name.startswith(side): expected[name] = allowed
    facts['contact_pairs'] = [(row['body_path'], expected[row['name']][0]) for row in guides.rows]
    assert lift.state()['guides_ready'] is False


def test_delayed_closing_requires_fresh_stopped_deck_contact_before_vertical_start(monkeypatch):
    lift, guides, facts, expected, _ = machine(monkeypatch)
    request(lift, facts, .8)
    facts['contact_pairs'] = [(row['body_path'], expected[row['name']][0]) for row in guides.rows]
    facts['velocity_xyz'] = [.04, 0., 0.]
    lift.step(.01)
    assert lift.applied == 0.
    facts['velocity_xyz'] = [0., 0., 0.]
    facts['support_contacts'] = []
    lift.step(.01)
    assert lift.applied == 0.
    facts['support_contacts'] = [lift.config['deck_prim_path']]
    lift.step(.01)
    assert lift.applied == pytest.approx(.0004)


@pytest.mark.parametrize('body', ['/World/Robot/gripper/palm', '/World/Cargo/crate'])
def test_machine_rejects_undeclared_guide_contacts(monkeypatch, body):
    lift, guides, facts, _, _ = machine(monkeypatch)
    facts['contact_pairs'] = [(guides.rows[0]['body_path'], body)]
    with pytest.raises(ValueError, match='undeclared body'):
        lift.check_motion(facts['position_xyz'], [0., 0., 0.])


def test_guides_cannot_release_while_elevated_and_home_needs_actual_stow(monkeypatch):
    lift, guides, facts, _, height = machine(monkeypatch)
    guides.request_close(facts['position_xyz'])
    guides.positions[:] = [.4, .4, -.4, -.4]
    height[0] = .3
    lift.step(.01)
    assert guides.mode == 'closing'
    height[0] = 0.
    lift.step(.01)
    assert guides.mode == 'opening' and lift.state()['machine_home'] is False
    guides.positions[:] = 0.
    guides.references = dict.fromkeys(guides.references, 0.)
    assert lift.state()['machine_home'] is True


def test_guided_final_condition_requires_actual_open_encoders():
    row = {'position_m': 0., 'velocity_m_s': 0., 'valid': True}
    world = {'elevation_stations': {'shelf_lift': row}}
    assert _elevation_home(world)  # Legacy contract remains unchanged.
    with pytest.raises(ValueError, match='encoders'):
        _elevation_home(world, require_guides_open=True)
    row.update(guides_open=False, machine_home=False)
    assert not _elevation_home(world, require_guides_open=True)
    row.update(guides_open=True, machine_home=True)
    assert _elevation_home(world, require_guides_open=True)
