"""Complete V20 consumer with CPU native-clock facades; no physical certification."""
import copy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from fede.eal.interactive_trial import compile_trial_program
from fede.eal.loaded_tote_tools import LoadedToteToolsController


ROOT = Path(__file__).resolve().parents[2]
PROGRAM = ROOT / 'tools/fede/functional_alignment_programs/tote_v20.py'


@pytest.fixture
def compiled():
    return compile_trial_program(PROGRAM.read_text(), str(PROGRAM),
        execution_mode='native_api_program').__globals__


class ClockAPI:
    def __init__(self, mode='settles'):
        self.tick, self.initial_tick, self.hz = 1200, 1200, 120
        self.commands = []
        self.mode = mode

    def get_robot_state(self):
        return {'timestamp_s': self.tick / self.hz}

    def get_controller_metadata(self):
        return {'duration': {'quantum_seconds': 1. / self.hz, 'maximum_seconds': .1}}

    def observe(self):
        elapsed = (self.tick - self.initial_tick) / self.hz
        speed = .0329 if self.mode == 'never' or self.mode == 'settles' and elapsed < .2 else .01
        if self.mode == 'one_bad_middle_sample' and math.isclose(elapsed, .25):
            speed = .0329
        held = ['left_gripper', 'right_gripper']
        lift = .07568
        if self.mode == 'hand_lost' or self.mode == 'hand_lost_later' and elapsed >= .25:
            held = ['left_gripper']
        if self.mode == 'height_lost' or self.mode == 'height_lost_later' and elapsed >= .25:
            lift = .069
        displacement = .01 * elapsed if self.mode == 'drifts' else 0.
        angle = .1 * elapsed if self.mode == 'rotates' else 0.
        tote = {'position': [displacement, 0., 1. + lift],
            'quaternion_xyzw': [0., 0., math.sin(angle / 2), math.cos(angle / 2)],
            'linear_velocity': [speed, 0., 0.], 'angular_velocity': [0., 0., .01],
            'held_by': held, 'support_id': None}
        return {'sample_id': 'CPU_' + str(self.tick), 'physics_tick': self.tick,
            'sim_time': self.tick / self.hz, 'world_fact': {
                'clock': {'physics_hz': self.hz, 'source': 'native_physics_tick_over_frozen_rate'},
                'physics_valid': True, 'robot_fallen': False,
                'tote_exchange': {'bins': {'loaded': tote}}}}

    def command(self, command):
        assert set(command) == {'hold_ticks'}
        assert 0 < command['hold_ticks'] <= 12
        self.commands.append(copy.deepcopy(command))
        self.tick += command['hold_ticks']


def memory():
    producer = LoadedToteToolsController(SimpleNamespace(report={}),
        'pal_tiago_dual', {}, {}, {}, {})
    return {'combination_source_pickup_handoff': producer.initial}


INITIAL = {'position': [0., 0., 1.], 'quaternion_xyzw': [0., 0., 0., 1.]}


def test_initially_unstable_then_physical_holds_reach_complete_consecutive_window(compiled):
    api, progress = ClockAPI(), memory()
    compiled['stable_short_pickup'](api, progress, 'loaded', INITIAL)
    evidence = progress['combination_pickup_settling']
    assert evidence['status'] == 'stable' and evidence['elapsed_physical_seconds'] == 1.
    assert len(evidence['windows']) == 2 and len(api.commands) == 20
    assert evidence['windows'][0]['status'] == 'not_stable'
    failed = evidence['windows'][0]['samples'][0]
    assert failed['linear_speed_m_s'] == .0329
    assert failed['failure_reasons'] == ['linear_velocity_above_002m_s']
    accepted = evidence['windows'][1]
    assert accepted['observed_physical_seconds'] >= .5
    assert len(accepted['samples']) == 11
    assert all(row['conditions_passed'] for row in accepted['samples'])
    ticks = [row['clock']['physics_tick'] for row in accepted['samples']]
    assert all(b - a == 6 for a, b in zip(ticks, ticks[1:]))
    stable = progress['combination_pickup_stability']
    assert len(stable['samples']) == 2
    assert stable['samples'] == [accepted['samples'][0]['tote'], accepted['samples'][-1]['tote']]
    assert all(c['complete'] for c in progress['combination_stability_windows'])
    assert [c['short_pickup_conditions_passed'] for c in progress['combination_stability_windows']] == [False, True]


@pytest.mark.parametrize('mode', ['never', 'drifts', 'rotates'])
def test_unstable_velocity_or_relative_pose_has_a_real_five_second_exit(compiled, mode):
    api, progress = ClockAPI(mode), memory()
    with pytest.raises(ValueError, match='5s native physical deadline'):
        compiled['stable_short_pickup'](api, progress, 'loaded', INITIAL)
    evidence = progress['combination_pickup_settling']
    assert evidence['status'] == 'deadline_exhausted'
    assert evidence['elapsed_physics_ticks'] == evidence['maximum_physics_ticks'] == 600
    assert evidence['elapsed_physical_seconds'] == 5.
    assert len(evidence['windows']) == 10 and len(api.commands) == 100
    assert all(w['status'] == 'not_stable' for w in evidence['windows'])
    assert all(any(row['failure_reasons'] for row in w['samples']) for w in evidence['windows'])
    assert 'combination_pickup_stability' not in progress


@pytest.mark.parametrize('mode', ['hand_lost', 'height_lost', 'hand_lost_later', 'height_lost_later'])
def test_bilateral_custody_or_height_loss_stops_without_waiting_for_recovery(compiled, mode):
    api, progress = ClockAPI(mode), memory()
    with pytest.raises(ValueError, match='settling unsafe'):
        compiled['stable_short_pickup'](api, progress, 'loaded', INITIAL)
    evidence = progress['combination_pickup_settling']
    assert evidence['status'] == 'unsafe_stop'
    assert evidence['elapsed_physical_seconds'] <= .25
    assert evidence['windows'][-1]['samples'][-1]['failure_reasons']
    assert 'combination_pickup_stability' not in progress
    if not mode.endswith('later'):
        assert not api.commands


def test_one_bad_middle_sample_cannot_be_hidden_by_two_good_endpoints(compiled):
    api, progress = ClockAPI('one_bad_middle_sample'), memory()
    compiled['stable_short_pickup'](api, progress, 'loaded', INITIAL)
    first, accepted = progress['combination_pickup_settling']['windows']
    assert first['samples'][0]['conditions_passed'] and first['samples'][-1]['conditions_passed']
    assert first['status'] == 'not_stable'
    assert accepted['status'] == 'stable'
    assert progress['combination_pickup_settling']['elapsed_physical_seconds'] == 1.


def test_v20_keeps_contract_v3_and_original_unobserved_wait_interface(compiled):
    api, progress = ClockAPI('already_stable'), memory()
    compiled['wait_native_stability_window'](api, progress, 'legacy-interface', .5)
    assert api.tick - api.initial_tick == 60 and len(api.commands) == 5
    compiled['stable_short_pickup'](api, progress, 'loaded', INITIAL)
    assert progress['combination_pickup_stability']['action_contract']['revision'] == 'tiago_loaded_tools_0105m_authority_v3'
    assert progress['combination_pickup_stability']['action_contract']['qualification_lift_torso_target_m'] == .3465


def test_clock_failure_records_exit_without_claiming_a_complete_window(compiled):
    class BadClock(ClockAPI):
        def command(self, command):
            super().command(command)
            self.tick -= command['hold_ticks']
    api, progress = BadClock('already_stable'), memory()
    with pytest.raises(ValueError, match='did not advance'):
        compiled['stable_short_pickup'](api, progress, 'loaded', INITIAL)
    evidence = progress['combination_pickup_settling']
    assert evidence['status'] == 'invalid_native_window'
    assert len(api.commands) == 10
    assert progress['combination_stability_windows'][0]['complete'] is False
    assert 'combination_pickup_stability' not in progress
