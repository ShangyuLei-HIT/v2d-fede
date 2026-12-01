"""Analytic control/API contracts; these are not native grasp evidence."""
from copy import deepcopy
from pathlib import Path
import ast
import runpy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fede.eal.interactive_trial import compile_trial_program

PROGRAMS = Path(__file__).resolve().parents[2] / 'tools/fede/functional_alignment_programs'
FIXTURE = runpy.run_path(str(Path(__file__).with_name('test_tiago_fixed_return_program.py')))


def program():
    path = PROGRAMS / 'g1_sorting_v3.py'
    return compile_trial_program(path.read_text(), str(path), execution_mode='native_api_program').__globals__


class G1EncoderFixture(FIXTURE['EncoderFeedbackFixture']):
    """The same independent lag/bias plant with the actual G1 facade shapes."""
    def get_task_context(self):
        # The unchanged long work order has no short-task target_id field.
        return {'operation': 'clear_supply_trough'}

    def knowledge(self, name):
        assert name == 'calibration'
        return {'arm_limits': {'right': [[-3.] * 7, [3.] * 7]}}

    def observe(self):
        observation = super().observe()
        observation['world_fact']['controller'] = {
            'arm_target': [9.] * 7 + self.reference.tolist()}
        return observation

    def solve_ik(self, goals, *, seed_joints, max_nfev):
        # G1 supports source IK without TIAGO's joint_limit_reserve parameter.
        assert set(seed_joints) == set(self.names) and max_nfev == 150
        self.solves.append({'at_command': self.normal_commands, 'goals': deepcopy(goals)})
        target = goals['right']
        desired = np.r_[target['position'], Rotation.from_matrix(target['rotation']).as_rotvec(), 0.]
        return {'joint_positions': dict(zip(self.names, desired)),
                'quality': {'converged': True, 'position_errors_m': {'right': 0.},
                            'rotation_errors_rad': {'right': 0.}}}

    def open_gripper(self, *, arm):
        self.opened = arm
        return {'ok': True}


def memory():
    return {'functional_target_id': 'parcel_target'}


def original():
    return FIXTURE['original_object']()


def test_g1_fixed_return_uses_calibration_and_right_arm_reference_with_encoder_bias():
    api, state = G1EncoderFixture(), memory()
    program()['measured_return_to_support'](api, state, original())
    assert state['measured_return']['phase'] == 'support_observed'
    assert api.maximum_seen_x < .05 and abs(api.parcel()['position'][0]) <= .004
    assert api.normal_commands < 900
    assert state['measured_return']['segments'][0]['commands'] > 5
    assert api.commands[-1]['seconds'] == .004
    assert 'stable_place_observed' not in state


@pytest.mark.parametrize('fault', ['force', 'custody'])
def test_g1_real_channel_guard_precedes_more_return_motion(fault):
    api = G1EncoderFixture(**({'fail_force_after': 2} if fault == 'force'
                             else {'lose_custody_after': 2}))
    state = memory()
    with pytest.raises(ValueError, match='contact exceeds' if fault == 'force' else 'custody lost'):
        program()['measured_return_to_support'](api, state, original())
    assert api.normal_commands == 2
    assert api.commands[-1]['seconds'] == .004
    assert not hasattr(api, 'opened')  # unsupported cargo is never deliberately released
    assert state['return_abort']['no_further_descent'] is True


def test_g1_nonconvergence_retains_bounded_stop_and_angular_guard():
    api = G1EncoderFixture(stuck=True)
    api.angular_velocity = np.array([.50001, 0., 0.])
    with pytest.raises(ValueError, match='rotation exceeds'):
        program()['measured_return_to_support'](api, memory(), original())
    assert api.normal_commands == 0
    api = G1EncoderFixture(stuck=True)
    with pytest.raises(ValueError, match='bounded'):
        program()['measured_return_to_support'](api, memory(), original())
    assert api.normal_commands <= 80


def test_g1_fixed_reference_advances_only_bounded_absolute_waypoints():
    api, state = G1EncoderFixture(), memory()
    program()['measured_return_to_support'](api, state, original())
    references = [np.asarray(row['object_reference']) for row in state['measured_return']['segments']]
    for before, after in zip(references, references[1:]):
        assert np.linalg.norm(after[:3, 3] - before[:3, 3]) <= .002 + 1e-12
        assert Rotation.from_matrix(after[:3, :3] @ before[:3, :3].T).magnitude() <= .02 + 1e-12


def test_g1_stable_release_requirements_remain_the_original_v2_conditions():
    def function(path):
        source = path.read_text()
        node = next(row for row in ast.parse(source).body
                    if isinstance(row, ast.FunctionDef) and row.name == 'check_stable_placement')
        return ast.get_source_segment(source, node)
    assert function(PROGRAMS / 'g1_sorting_v3.py') == function(PROGRAMS / 'g1_sorting_v2.py')
