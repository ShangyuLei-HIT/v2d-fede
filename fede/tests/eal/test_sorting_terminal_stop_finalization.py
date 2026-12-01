"""Real native hooks and trace on a CPU tensor plant; no PhysX certificate."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest

from test_sorting_controller_reconstruction import source_and_backend
from fede.eal.comparison import budget_for
from fede.eal.native_budget import ACTIVE_NATIVE_BUDGET_GUARD, NativeBudgetExceeded
from fede.eal.schema import sha256
from logistics_benchmark.runtime.primitives.actions import ActionLimits
from logistics_benchmark.scripted import ContactInterrupt, IKUnreachable, ScriptError


def setup(*, commands=100, ticks=100, bad_contact=False, fail_step=None):
    _, adapter, _ = source_and_backend()
    native = adapter.native
    native.settings.physics = SimpleNamespace(timestep=.001, control_hz=250, command_timeout=.2)
    native.settings.motion = SimpleNamespace(drive_speed=1., turn_speed=1.)
    native.limits = ActionLimits(native.settings, {'arm_limits': {}})
    native.controller.hold_arms = lambda: None
    native._evaluation_sink = None
    original = native.evaluation_state
    def measured():
        state = original()
        state['objects'] = {'parcel': {'contacts_valid': not bad_contact}}
        return state
    native.evaluation_state = measured
    native._next_scanner_time = 1.
    native.render = False
    adapter.initial_state = deepcopy(measured())
    adapter.deliveries, adapter.evaluator_visibility = [], []
    config = json.loads(Path('configs/eal/aspire_cap_comparison_v1.json').read_text())
    budget = budget_for(config, 'logistics_sorting', 1, 100)
    budget.update(native_commands=commands, physics_ticks=ticks, physics_hz=1000., sim_seconds=ticks / 1000.)
    adapter.episode['effective_budget'] = budget
    steps, sinks = [], []
    native_set_sink = native.set_native_edge_sink
    def sink(value):
        sinks.append(value)
        native_set_sink(value)
    native.set_native_edge_sink = sink
    def step(**kwargs):
        trace = native._native_edge_sink
        assert trace is sinks[0] and ACTIVE_NATIVE_BUDGET_GUARD.get() is trace.budget_guard
        steps.append(native.time)
        if len(steps) == fail_step:
            raise RuntimeError('CPU step readback failure')
        native.world.current_time += .001
    native.world.step = step
    return adapter, steps, sinks


def execute(adapter, *, fault=None, zero=False, metadata=None, after_stop=None):
    def actor(owner):
        if not zero:
            owner.native.advance(owner.native.epoch, .004)
        owner.native.stop(owner.native.epoch)
        if after_stop:
            after_stop(owner)
        if fault is not None:
            raise fault
    request = {'attempt_id': 'terminal_stop', 'agent_profile': 'offline_data_engine',
               'data_engine_executor': actor, 'data_engine_program_metadata': metadata or {}}
    return adapter.run_attempt(request)


@pytest.mark.parametrize('fault', [None, ScriptError('ARM_NOT_REACHED'),
                                  ContactInterrupt('guarded contact'), IKUnreachable('no IK path')])
def test_stop_is_committed_by_four_real_edges_under_original_guard(fault):
    adapter, steps, sinks = setup(commands=8, ticks=8)
    result = execute(adapter, fault=fault)
    receipt = result['terminal_stop_finalization']
    assert receipt['status'] == 'committed' and receipt['physics_ticks'] == 4
    assert receipt['actions_before'] == 4 and receipt['actions_after'] == 8
    assert receipt['new_stop_issued'] is False and receipt['task_program_retry'] is False
    assert receipt['original_error'] == (None if fault is None else f'{type(fault).__name__}: {fault}')
    assert len(steps) == len(result['actions']) == 8 and len(result['observations']) == 9
    assert len(sinks) == 2 and sinks[0] is not None and sinks[1] is None
    assert result['status'] == 'valid' and result['valid_for_metrics'] is True
    assert result['task_success'] is False and result['error'] == receipt['original_error']
    assert result['native_command_tail'] == [] and result['uncertain_tail'] == []
    assert result['state_digest'] == sha256(result['observations'][-1]['world_fact'])
    assert result['state_digest'] == sha256(result['final_boundary_state'])
    cleanup = result['native_edges'][4:]
    assert len(cleanup) == 4
    for index, edge in enumerate(cleanup):
        assert set(edge) == {'begin', 'applied', 'commit'}
        assert edge['commit']['physics_tick_end'] == edge['begin']['physics_tick'] + 1
        commands = edge['begin']['reconstruction']['commands']
        assert commands == ([receipt['accepted_stop']] if index == 0 else [])
    usage = result['native_budget_enforcement']
    assert usage['used']['native_commands'] == usage['used']['physics_ticks'] == 8
    assert usage['unsettled_physics_ticks'] == 0


@pytest.mark.parametrize('fault', [RuntimeError('unknown'), KeyboardInterrupt(), SystemExit(2),
                                   NativeBudgetExceeded('no allowance')])
def test_unknown_or_interrupted_positive_prefix_never_flushes(fault):
    adapter, steps, sinks = setup()
    if isinstance(fault, (KeyboardInterrupt, SystemExit)):
        with pytest.raises(type(fault)):
            execute(adapter, fault=fault)
    else:
        result = execute(adapter, fault=fault)
        assert result['terminal_stop_finalization']['status'] == 'refused'
    assert len(steps) == 4 and adapter.native.time == pytest.approx(.004)
    assert adapter.native._native_pending_commands[0]['method'] == 'stop'
    assert sinks[0].terminal_stop_finalization['status'] == 'refused'
    assert ACTIVE_NATIVE_BUDGET_GUARD.get() is None


@pytest.mark.parametrize('fault', ['infra', 'pending', 'uncertain', 'nonstop', 'arguments',
                                   'multi', 'provenance', 'clock', 'invalid_physics', 'contact',
                                   'unsettled_budget', 'inactive_guard'])
def test_unknown_tail_or_boundary_is_retained_without_an_extra_step(fault):
    adapter, steps, _ = setup(bad_contact=fault == 'contact')
    def corrupt(owner):
        trace = owner.native._native_edge_sink
        tail = owner.native._native_pending_commands
        if fault == 'pending': trace.pending = {'unknown': True}
        if fault == 'uncertain': trace.uncertain_tail.append({'unknown': True})
        if fault == 'nonstop': tail[0]['method'] = 'arm_target'
        if fault == 'arguments': tail[0]['arguments'] = [1]
        if fault == 'multi': tail.append(deepcopy(tail[0]))
        if fault == 'provenance': tail[0]['provenance'] = {}
        if fault == 'clock': owner.native.world.current_time += .001
        if fault == 'invalid_physics': owner.native._valid = False
        if fault == 'unsettled_budget': trace.budget_guard.pending_ticks = 1
        if fault == 'inactive_guard': trace.budget_guard = None
        owner.test_tail_before = deepcopy(tail)
    result = execute(adapter, fault=ScriptError('ordinary policy failure'), after_stop=corrupt,
                     metadata={'infrastructure_error': True} if fault == 'infra' else {})
    assert result['terminal_stop_finalization']['status'] == 'refused'
    assert len(steps) == 4 and result['native_command_tail'] == adapter.test_tail_before
    assert result['status'] == 'infra_error' and result['valid_for_metrics'] is False


@pytest.mark.parametrize('commands,ticks', [(7, 8), (8, 7)])
def test_less_than_one_quantum_budget_declines_before_native_consumes_stop(commands, ticks):
    adapter, steps, _ = setup(commands=commands, ticks=ticks)
    result = execute(adapter, fault=ScriptError('ordinary failure'))
    assert len(steps) == 4 and len(result['actions']) == 4
    receipt = result['terminal_stop_finalization']
    assert receipt['status'] == 'refused' and receipt['reason'] == 'frozen_budget_cannot_fit_control_quantum'
    assert receipt['original_error'] == 'ScriptError: ordinary failure'
    assert result['status'] == 'infra_error' and result['valid_for_metrics'] is False
    assert result['native_command_tail'] == [receipt['accepted_stop']]
    assert result['native_budget_enforcement']['used']['native_commands'] == 4
    assert result['native_budget_enforcement']['used']['physics_ticks'] == 4
    assert result['native_budget_enforcement']['unsettled_physics_ticks'] == 0


def test_zero_action_stop_rejection_never_manufactures_a_first_action():
    adapter, steps, _ = setup()
    result = execute(adapter, fault=ScriptError('rejected'), zero=True)
    assert result['actions'] == [] and steps == [] and adapter.native.time == 0.
    assert result['terminal_stop_finalization']['reason'] == 'zero_action_attempt'
    assert len(result['native_command_tail']) == 1


def test_zero_action_api_duration_rejection_retains_zero_actions():
    adapter, steps, _ = setup()
    def rejected(owner): owner.native.advance(owner.native.epoch, .001)
    result = adapter.run_attempt({'attempt_id': 'api_rejection', 'agent_profile': 'offline_data_engine',
        'data_engine_executor': rejected, 'data_engine_program_metadata': {'program_error': True}})
    assert steps == [] and result['actions'] == [] and adapter.native.time == 0.
    assert result['status'] == 'invalid_vacuous' and result['native_command_tail'] == []


def test_step_failure_keeps_failed_edge_and_original_program_error():
    adapter, steps, _ = setup(fail_step=6)
    result = execute(adapter, fault=ScriptError('ARM_NOT_REACHED'))
    receipt = result['terminal_stop_finalization']
    assert receipt['status'] == 'failed' and receipt['original_error'] == 'ScriptError: ARM_NOT_REACHED'
    assert len(steps) == 6 and len(result['actions']) == 5
    assert result['status'] == 'infra_error' and result['valid_for_metrics'] is False
    assert len(result['uncertain_tail']) == 1
    assert result['uncertain_tail'][0]['failure']['applied'] is True
    assert result['native_edges'][4]['begin']['reconstruction']['commands'] == [receipt['accepted_stop']]
    assert result['native_budget_enforcement']['used']['physics_ticks'] == 5
    assert result['native_budget_enforcement']['unsettled_physics_ticks'] == 1


def test_expired_wall_budget_refuses_before_stop_is_consumed():
    adapter, steps, _ = setup()
    def expire(owner):
        guard = owner.native._native_edge_sink.budget_guard
        guard.started -= guard.budget['policy_wall_seconds']
    result = execute(adapter, fault=ScriptError('ordinary failure'), after_stop=expire)
    assert len(steps) == 4 and len(result['native_command_tail']) == 1
    assert result['terminal_stop_finalization']['status'] == 'refused'
    assert result['status'] == 'infra_error' and result['valid_for_metrics'] is False


def test_final_contact_readback_failure_retains_all_four_real_commits():
    adapter, steps, _ = setup()
    measured = adapter.native.evaluation_state
    def readback():
        state = measured()
        if adapter.native.time > .004:
            state['objects']['parcel']['contacts_valid'] = False
        return state
    adapter.native.evaluation_state = readback
    result = execute(adapter, fault=ScriptError('ordinary failure'))
    assert len(steps) == len(result['actions']) == 8
    assert result['terminal_stop_finalization']['status'] == 'failed'
    assert result['status'] == 'infra_error' and result['valid_for_metrics'] is False
    assert result['observations'][-1]['world_fact']['physics']['objects']['parcel']['contacts_valid'] is False


@pytest.mark.parametrize('mode', ['reference', 'online_policy', 'legacy_actions'])
def test_other_execution_boundaries_retain_positive_prefix_and_stop_without_extra_ticks(mode):
    adapter, steps, _ = setup()
    native = adapter.native
    def original_reference(backend):
        backend.advance(backend.epoch, .004)
        backend.stop(backend.epoch)
    if mode == 'reference':
        request = {'reference_executor': original_reference, 'privileged_inputs_used': ['authored_controller'],
                   'agent_profile': 'online_runtime'}
    else:
        original_advance = native.advance
        def accepted_terminal_stop(epoch, seconds):
            original_advance(epoch, seconds)
            native.stop(epoch)
        native.advance = accepted_terminal_stop
        command = {'seconds': .004, 'base_velocity': [0., 0., 0.]}
        if mode == 'online_policy':
            native.render = True
            adapter._capture_media = lambda trace, delivered: {'sample_id': 'cpu', 'sim_time': native.time}
            commands = iter([command, None])
            request = {'policy': lambda obs: next(commands), 'agent_profile': 'online_runtime'}
        else:
            request = {'actions': [command]}
    result = adapter.run_attempt({'attempt_id': mode, **request})
    assert len(steps) == len(result['actions']) == 4 and native.time == pytest.approx(.004)
    assert len(result['native_command_tail']) == 1 and result['native_command_tail'][0]['method'] == 'stop'
    assert result['terminal_stop_finalization']['status'] == 'not_applicable'
    assert result['status'] == 'valid'  # Preserve the pre-existing SDK result; comparison still audits its tail.


def test_native_float_clock_offset_is_compared_with_last_actual_measurement():
    adapter, steps, _ = setup()
    adapter.native.world.current_time = .0000018
    result = execute(adapter, fault=ScriptError('ordinary failure'))
    assert len(steps) == 8 and result['terminal_stop_finalization']['status'] == 'committed'
    assert result['observations'][-1]['physics_tick'] == 8
    assert adapter.native.time == pytest.approx(.0080018)


def install_native_exit_retirement(adapter, monkeypatch, *, when=.004, empty_override=False,
                                   extra_manifest=False, corrupt_record=None, bad_robot_contact=False):
    """Exercise actual _retire_parcel/view-refresh checks on CPU SDK doubles.

    The exit predicate itself is not simulated or claimed as physical success.
    The existing native callback is invoked at a committed control boundary.
    """
    native = adapter.native
    if extra_manifest:
        native.manifest['objects']['other'] = {}
    pose = SimpleNamespace(get_world_pose=lambda: (np.array([0., 0., .8]), np.array([1., 0., 0., 0.])),
        get_linear_velocity=lambda: np.zeros(3), get_angular_velocity=lambda: np.zeros(3))
    native.pelvis = native.torso = pose
    native.articulation.get_joint_positions = lambda: np.zeros(1)
    native.articulation.get_joint_velocities = lambda: np.zeros(1)
    native._objects = {name: {'prim_path': '/World/' + name, 'corners_local': np.zeros((8, 3))}
                       for name in native.manifest['objects']}
    contacts = SimpleNamespace(get_contact_force_matrix=lambda dt: np.zeros((1, len(native._contact_categories), 3)))
    native._views = {name: (pose, contacts) for name in native.manifest['objects']}
    activations = []
    def activate(active):
        activations.append((active, native.time))
        return True
    native._require_prim = lambda path: SimpleNamespace(SetActive=activate)
    native.world.stage, native.world.render = object(), lambda: None
    native._contact_categories, native._view_refresh_evidence = [], []
    monkeypatch.setattr('logistics_benchmark.runtime.backends.isaac.refresh_native_physics_views',
                        lambda *args, **kwargs: {'basis': 'CPU_native_retirement_contract_only'})
    measured = native.evaluation_state
    def state():
        value = measured()
        value['objects'] = {} if empty_override else native._object_states()
        if bad_robot_contact and native._retired:
            value['robot_environment_contacts']['valid'] = False
        return value
    native.evaluation_state = state
    if corrupt_record is not None:
        boundary = native._native_boundary_state
        def corrupted():
            value = boundary()
            if native._retired:
                value['retired_entities'] = corrupt_record
            return value
        native._native_boundary_state = corrupted
    native._scanner_period, native._next_scanner_time = 1., when
    native._logistics = SimpleNamespace(observe=lambda state: native._retire_parcel('parcel'))
    return activations


@pytest.mark.parametrize('when', [.004, .008])
def test_complete_native_retirement_can_precede_or_finish_the_four_edge_flush(monkeypatch, when):
    adapter, steps, _ = setup(commands=8, ticks=8)
    activations = install_native_exit_retirement(adapter, monkeypatch, when=when)
    result = execute(adapter, fault=ScriptError('ordinary failure'))
    assert result['terminal_stop_finalization']['status'] == 'committed'
    assert len(steps) == len(result['actions']) == 8
    assert result['native_command_tail'] == [] and result['status'] == 'valid'
    assert result['task_success'] is False  # Retirement provenance never replaces the evaluator.
    assert result['observations'][-1]['world_fact']['physics']['objects'] == {}
    assert result['observations'][-1]['world_fact']['retired_entities'] == ['parcel']
    assert adapter.native._object_states() == {}  # The actual native filter excludes retired views.
    assert activations == [(False, pytest.approx(when))]
    assert adapter.native._view_refresh_evidence[-1]['time_delta_s'] == 0.
    assert adapter.native._view_refresh_evidence[-1]['max_surviving_state_delta'] == 0.
    if when == .008:
        assert result['observations'][4]['world_fact']['physics']['objects']
        assert result['observations'][4]['world_fact']['retired_entities'] == []


@pytest.mark.parametrize('fault', ['no_retirement', 'partial', 'duplicate', 'unknown_id',
                                   'nonstr', 'missing', 'bad_robot_contact', 'invalid_physics',
                                   'empty_manifest', 'extra_native_retired'])
def test_empty_inventory_without_complete_healthy_native_retirement_rejects(monkeypatch, fault):
    adapter, steps, _ = setup()
    records = {'duplicate': ['parcel', 'parcel'], 'unknown_id': ['other'],
               'nonstr': [{'bad': 'id'}], 'missing': None}
    # None is checked below as an explicitly absent recorded field.
    install_native_exit_retirement(adapter, monkeypatch, when=.02 if fault == 'no_retirement' else .004,
        empty_override=True, extra_manifest=fault == 'partial',
        corrupt_record=records.get(fault), bad_robot_contact=fault == 'bad_robot_contact')
    if fault == 'missing':
        original = adapter.native._native_boundary_state
        def missing():
            value = original()
            value.pop('retired_entities', None)
            return value
        adapter.native._native_boundary_state = missing
    def after_stop(owner):
        if fault == 'invalid_physics': owner.native._valid = False
        if fault == 'empty_manifest': owner.native.manifest['objects'] = {}
        if fault == 'extra_native_retired': owner.native._retired.add('unregistered')
    result = execute(adapter, fault=ScriptError('ordinary failure'), after_stop=after_stop)
    assert len(steps) == len(result['actions']) == 4
    assert result['terminal_stop_finalization']['status'] == 'refused'
    assert result['status'] == 'infra_error' and result['valid_for_metrics'] is False
    assert len(result['native_command_tail']) == 1


def test_all_retired_still_requires_one_complete_quantum_of_budget(monkeypatch):
    adapter, steps, _ = setup(commands=7, ticks=8)
    install_native_exit_retirement(adapter, monkeypatch)
    result = execute(adapter, fault=ScriptError('ordinary failure'))
    assert len(steps) == 4 and len(result['native_command_tail']) == 1
    assert result['terminal_stop_finalization']['reason'] == 'frozen_budget_cannot_fit_control_quantum'


def test_native_retirement_after_last_commit_is_not_a_recorded_empty_boundary(monkeypatch):
    adapter, steps, _ = setup()
    install_native_exit_retirement(adapter, monkeypatch, when=.02, empty_override=True)
    result = execute(adapter, fault=ScriptError('ordinary failure'),
                     after_stop=lambda owner: owner.native._retire_parcel('parcel'))
    assert len(steps) == 4 and result['terminal_stop_finalization']['status'] == 'refused'
    assert result['observations'][-1]['world_fact']['retired_entities'] == []
    assert adapter.native._retired == {'parcel'}


def test_fully_retired_initial_fixture_cannot_manufacture_a_first_action(monkeypatch):
    adapter, steps, _ = setup()
    install_native_exit_retirement(adapter, monkeypatch)
    adapter.native._retire_parcel('parcel')
    result = execute(adapter, fault=ScriptError('ordinary zero-action rejection'), zero=True)
    assert steps == [] and result['actions'] == [] and adapter.native.time == 0.
    assert result['terminal_stop_finalization']['reason'] == 'zero_action_attempt'


def test_retirement_during_flush_still_requires_valid_final_robot_contacts(monkeypatch):
    adapter, steps, _ = setup()
    install_native_exit_retirement(adapter, monkeypatch, when=.008, bad_robot_contact=True)
    result = execute(adapter, fault=ScriptError('ordinary failure'))
    assert len(steps) == len(result['actions']) == 8
    assert result['observations'][-1]['world_fact']['retired_entities'] == ['parcel']
    assert result['terminal_stop_finalization']['status'] == 'failed'
    assert result['status'] == 'infra_error' and result['valid_for_metrics'] is False
