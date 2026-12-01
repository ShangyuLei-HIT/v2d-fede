"""CPU wire-contract fixtures; these never certify actual TIAGo physics."""
from copy import deepcopy

import numpy as np
import pytest

from fede.eal.adapters.base import action_digest
from fede.eal.backends.isaac_sorting import IsaacSortingBackend, NativeSortingTrace
from fede.eal.schema import sha256
from fede.eal.sorting_actuators import DRIVES, EFFORT, LIMIT_BASIS, drive_profile, validate_drive_applied, validate_drive_result
from fede.eal.sorting_replay import compare_sorting_execution, compare_sorting_native_edge, controller_reconstruction_plan


def fixture(attempt='source'):
    profile = drive_profile()
    names = list(profile['joints'])
    requested = {'joint_positions': {}, 'joint_velocities': {}}
    clipped = deepcopy(requested)
    for name, spec in profile['joints'].items():
        field = 'joint_positions' if spec['control'] == 'position' else 'joint_velocities'
        lo, hi = spec['control_limits']
        requested[field][name] = (lo + hi) / 2 + (hi-lo) / 17 if field == 'joint_positions' else hi + 1
        clipped[field][name] = min(hi, max(lo, requested[field][name]))
    applied = {field: {name: float(np.float32(value)) for name, value in values.items()} for field, values in clipped.items()}
    readback = {'source': 'active_PhysX_articulation_drive_target_tensors',
        'position_native_dtype': 'float32', 'velocity_native_dtype': 'float32'}
    def state(tick):
        return {'physics': {'time': tick*.001, 'qpos': [0., 0., .1, 1., 0., 0., 0.] + [0.]*len(names),
            'qvel': [0.]*(6+len(names)), 'ctrl': deepcopy(applied), 'physics_valid': True,
            'objects': {}, 'logistics_cycle': {'events': []}},
            'controller': {'controller': 'tiago_implicit_drive_fixture',
                'history_evidence': {'status': 'measured', 'sha256': sha256(tick)}}}
    trace = NativeSortingTrace(attempt)
    for tick in range(4):
        reconstruction = {'schema': 'logistics.controller_inputs.v2', 'mode': 'control_cycle',
            'cycle_start_tick': tick//2*2, 'substeps': 2, 'substep_index': tick%2,
            'velocity_timeout_checked': True, 'commands': [],
            'provenance': {'active_intent_name': None, 'active_intent_id': None, 'script_recording': False}}
        begin = {'schema': 'logistics.native_edge.v1', 'phase': 'begin', 'physics_tick': tick,
            'control_mode': DRIVES, 'requested': deepcopy(requested), 'clipped': deepcopy(clipped),
            'dof_names': names.copy(), 'hold_ticks': 1, 'control_boundary': tick%2 == 1, 'source': 'cpu_fixture',
            'pre': state(tick), 'reconstruction': reconstruction}
        trace(begin)
        trace({'schema': 'logistics.native_edge.v1', 'phase': 'applied', 'physics_tick': tick,
            'control_mode': DRIVES, 'hold_ticks': 1, 'native_readback': deepcopy(readback), 'applied': deepcopy(applied)})
        trace({'schema': 'logistics.native_edge.v1', 'phase': 'commit', 'physics_tick': tick,
            'physics_tick_end': tick+1, 'post': state(tick+1)})
    context = {'embodiment': 'pal_tiago_dual', 'actuator_profile_sha256': sha256(profile), 'physics_timestep_s': .001}
    schema = {'control_mode': DRIVES, 'limit_basis': deepcopy(LIMIT_BASIS), 'actuator_profile_sha256': sha256(profile), 'joint_order': names,
        'physics_hz': 1000., 'applied_field': ['joint_positions','joint_velocities'],
        'sampling_policy': 'every_native_action_edge', 'action_timing': 'pre_physics_step',
        'units': {'joint_positions': {n:s['position_unit'] for n,s in profile['joints'].items() if s['control']=='position'},
                  'joint_velocities': {n:'rad/s' for n,s in profile['joints'].items() if s['control']=='velocity'}}}
    result = {'attempt_id':attempt, 'status':'valid','task_success':False,'outcome':'complete_fail',
        'native_execution':{'executed':True,'state_source':'PhysX tensors','control_source':DRIVES},
        'actions':deepcopy(trace.actions),'observations':deepcopy(trace.observations),'events':[],
        'native_edges':deepcopy(trace.raw_edges),'action_digest':action_digest(trace.actions),
        'initial_state':state(0),'final_boundary_state':state(4), 'uncertain_tail':[],
        'native_command_tail':[], 'native_final_provenance':{}, 'native_episode_context':context,
        'native_action_schema':schema,'task_verdict':{'success':False},
        'evaluator_input_journal':{'schema':'fede.eal.sorting_evaluator_inputs.v1','inputs':[],'termination_reason':'actions_complete'},
        'replay_validation':{'status':'pass','snapshot_assignment':False,'controller_history':'recomputed_by_actual_controller',
            'replayed_source_actions':4,'source_action_digest':action_digest(trace.actions),
            'post_cold_start_gate':{'scope':'actual_reconstructed_native_world','status':'passed'}}}
    return result


def test_tiago_native_target_maps_preserve_si_units_native_precision_and_controller_history():
    source, rebuilt = fixture(), fixture('replay')
    assert validate_drive_result(source) == DRIVES
    assert len(controller_reconstruction_plan(source['native_edges'])) == 2
    edge = source['native_edges'][0]
    assert edge['begin']['clipped']['joint_velocities']['wheel_front_left_joint'] == 5.
    assert edge['applied']['applied'] != edge['begin']['clipped']  # Real float32 target readback.
    assert compare_sorting_native_edge(edge, rebuilt['native_edges'][0])['status'] == 'pass'
    assert compare_sorting_execution(source, rebuilt)['status'] == 'pass'
    assert source['native_action_schema']['units']['joint_positions']['torso_lift_joint'] == 'm'
    assert 'AMO_history' not in rebuilt['replay_validation']


@pytest.mark.parametrize('damage',['missing_readback','unknown_dtype','forged_actual','missing_joint','wrong_mode','wrong_clip','wrong_profile','wrong_units','wrong_clock','fake_amo'])
def test_incomplete_or_relabelled_drive_evidence_never_passes(damage):
    source, rebuilt = fixture(), fixture('replay')
    edge = source['native_edges'][0]
    if damage=='missing_readback': edge['applied'].pop('native_readback')
    elif damage=='unknown_dtype': edge['applied']['native_readback']['position_native_dtype']='int32'
    elif damage=='forged_actual': edge['applied']['applied']['joint_velocities']['wheel_front_left_joint']=4.
    elif damage=='missing_joint': edge['begin']['requested']['joint_positions'].pop('torso_lift_joint')
    elif damage=='wrong_mode': source['native_execution']['control_source']=EFFORT
    elif damage=='wrong_clip': edge['begin']['clipped']['joint_velocities']['wheel_front_left_joint']=6.
    elif damage=='wrong_profile': source['native_episode_context']['actuator_profile_sha256']='forged'
    elif damage=='wrong_units': source['native_action_schema']['units']['joint_positions']['torso_lift_joint']='rad'
    elif damage=='wrong_clock': source['native_action_schema']['physics_hz']=120.
    elif damage=='fake_amo': rebuilt['replay_validation']['AMO_history']='recomputed_by_actual_controller'
    assert compare_sorting_execution(source,rebuilt)['status']=='fail'


def test_identical_forged_applied_targets_cannot_self_certify():
    source=fixture()['native_edges'][0]
    source['applied']['applied']['joint_velocities']['wheel_front_left_joint']=4.
    assert compare_sorting_native_edge(source,deepcopy(source))['status']=='fail'


def test_trace_rejects_incorrect_clip_before_observation_or_physics():
    begin=fixture()['native_edges'][0]['begin']
    begin['clipped']['joint_velocities']['wheel_front_left_joint']=6.
    trace=NativeSortingTrace('bad')
    with pytest.raises(ValueError,match='clipping'): trace(begin)
    assert trace.actions==[] and trace.observations==[] and trace.pending is None


def test_real_submitter_retains_begin_rejection_when_failed_phase_also_rejects(monkeypatch):
    native=implicit_simulator(monkeypatch)
    trace=NativeSortingTrace('bad_begin')
    native.set_native_edge_sink(trace)
    targets=native.controller.compute_targets()
    targets['joint_velocities']['wheel_front_left_joint']=6.
    with pytest.raises(ValueError,match='clipping') as caught:
        native._submit_native_drive_tick(targets,control_boundary=True)
    assert any('phase does not match its begin' in note for note in caught.value.__notes__)
    assert native.time==0. and trace.actions==[] and trace.pending is None
    assert trace.observations==[] and not trace.uncertain_tail


def test_tiago_implicit_source_cannot_be_forced_through_effort_branch():
    backend=IsaacSortingBackend.__new__(IsaacSortingBackend)
    with pytest.raises(RuntimeError,match='implicit-drive'):
        backend.branch({'source':fixture(),'attempt_id':'child','checkpoint_action_index':2,
            'actions':[{'joint_efforts':[0.]*25,'hold_ticks':1}]})


def implicit_simulator(monkeypatch):
    """Run real native controller/submit hooks with CPU target-tensor doubles."""
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from test_sorting_controller_reconstruction import simulator
    from logistics_benchmark.runtime.backends.isaac_tiago_controller import IsaacTiagoController
    native = simulator()
    profile = drive_profile()
    class Action:
        def __init__(self, **fields): self.__dict__.update(fields)
    monkeypatch.setitem(sys.modules, 'isaacsim.core.utils.types', SimpleNamespace(ArticulationAction=Action))
    class Articulation:
        dof_names = list(profile['joints'])
        num_dof = len(dof_names)
        def __init__(self):
            self.positions = np.zeros(self.num_dof)
            self.position_targets = np.zeros(self.num_dof, dtype=np.float32)
            self.velocity_targets = np.zeros(self.num_dof, dtype=np.float32)
            self._articulation_view = SimpleNamespace(_physics_view=SimpleNamespace(
                get_dof_position_targets=lambda: self.position_targets.copy(),
                get_dof_velocity_targets=lambda: self.velocity_targets.copy()))
        def get_joint_positions(self, indices=None):
            return self.positions.copy() if indices is None else self.positions[indices].copy()
        def apply_action(self, action):
            self.position_targets[:] = action.joint_positions
            self.velocity_targets[:] = action.joint_velocities
    native.articulation = Articulation()
    native.controller = IsaacTiagoController(native.articulation, None, Path('.'), native.settings.physics, profile=profile)
    native.world.step = lambda **kwargs: setattr(native.world, 'current_time', native.time + .01)
    native.evaluation_state = lambda: {'epoch':native.epoch,'time':native.time,
        'qpos':[0.,0.,.1,1.,0.,0.,0.]+native.articulation.positions.tolist(),
        'qvel':[0.]*(6+native.articulation.num_dof),'ctrl':deepcopy(native.controller.last_applied_targets),
        'physics_valid':True,'objects':{},'logistics_cycle':{'events':[]},
        'robot_environment_contacts':{'valid':True},**native.current_command()}
    return native


def test_real_tiago_controller_and_native_hook_produce_reconstructable_drive_edges(monkeypatch):
    native = implicit_simulator(monkeypatch)
    trace = NativeSortingTrace('native_cpu_source')
    native.set_native_edge_sink(trace)
    native.base_velocity(native.epoch,.3,0.,0.)
    native._tick(velocity_timeout_checked=True)
    native.set_native_edge_sink(None)
    assert len(trace.actions)==4
    assert all(set(row['applied'])=={'joint_positions','joint_velocities'} for row in trace.actions)
    rebuilt_native = implicit_simulator(monkeypatch)
    rebuilt = NativeSortingTrace('native_cpu_replay')
    rebuilt_native.set_native_edge_sink(rebuilt)
    for unit in controller_reconstruction_plan(trace.raw_edges):
        rebuilt_native.replay_native_control_cycle(unit['commands'],
            velocity_timeout_checked=unit['velocity_timeout_checked'],physics_ticks=unit['physics_ticks'],provenance=unit['provenance'])
    assert all(compare_sorting_native_edge(a,b)['status']=='pass' for a,b in zip(trace.raw_edges,rebuilt.raw_edges))
    assert len(rebuilt.actions)==4 and rebuilt_native.controller.tick_count==1


def test_source_wheel_inputs_reconstruct_and_expire_through_native_watchdog(monkeypatch):
    native = implicit_simulator(monkeypatch)
    native.manifest['robot']['embodiment'] = 'pal_tiago_dual'
    wheels = native.controller.profile['joint_groups']['wheels']
    targets = {name: -4. if 'left' in name else 4. for name in wheels}
    trace = NativeSortingTrace('wheel_cpu_source')
    native.set_native_edge_sink(trace)
    native.joint_velocity_targets(native.epoch, targets)
    assert native.time == 0. and native._velocity_expiry == .2
    native._tick(velocity_timeout_checked=True)
    assert all(row['applied']['joint_velocities'] == targets for row in trace.actions)
    rebuilt_native = implicit_simulator(monkeypatch)
    rebuilt_native.manifest['robot']['embodiment'] = 'pal_tiago_dual'
    rebuilt = NativeSortingTrace('wheel_cpu_rebuilt')
    rebuilt_native.set_native_edge_sink(rebuilt)
    for unit in controller_reconstruction_plan(trace.raw_edges):
        rebuilt_native.replay_native_control_cycle(unit['commands'],
            velocity_timeout_checked=unit['velocity_timeout_checked'], physics_ticks=unit['physics_ticks'],
            provenance=unit['provenance'])
    assert len(rebuilt.actions) == len(trace.actions)
    assert all(compare_sorting_native_edge(a,b)['status']=='pass' for a,b in zip(trace.raw_edges,rebuilt.raw_edges))
    native.set_native_edge_sink(None)
    native.world.current_time = native._velocity_expiry
    native.replay_native_control_cycle([], velocity_timeout_checked=True, physics_ticks=1,
        provenance=native.native_command_context())
    assert native.controller.wheel_velocity_targets is None
    assert set(native.controller.compute_targets()['joint_velocities'].values()) == {0.}
    native.joint_velocity_targets(native.epoch, targets)
    native.base_velocity(native.epoch, .1, 0., 0.)
    assert native.controller.wheel_velocity_targets is None
    assert all(value>0. for value in native.controller.compute_targets()['joint_velocities'].values())


@pytest.mark.parametrize('damage', ['missing', 'foreign', 'limit', 'nonfinite', 'boolean', 'robot'])
def test_invalid_wheel_inputs_change_no_native_reference_or_clock(monkeypatch, damage):
    from logistics_benchmark.runtime.primitives.actions import ActionRejected
    native = implicit_simulator(monkeypatch)
    native.manifest['robot']['embodiment'] = 'pal_tiago_dual'
    targets = dict.fromkeys(native.controller.profile['joint_groups']['wheels'], 1.)
    first = next(iter(targets))
    if damage == 'missing': targets.pop(first)
    elif damage == 'foreign': targets['arm_left_1_joint'] = 0.
    elif damage == 'limit': targets[first] = native.controller.profile['joints'][first]['control_limits'][1] + .01
    elif damage == 'nonfinite': targets[first] = float('nan')
    elif damage == 'boolean': targets[first] = True
    else: native.manifest['robot']['embodiment'] = 'g1_dex3'
    before = native.controller.native_state()
    with pytest.raises(ActionRejected): native.joint_velocity_targets(native.epoch, targets)
    assert native.controller.native_state() == before
    assert native.time == 0. and native._velocity_expiry == 0.


def test_sorting_command_routes_source_wheels_through_original_clock_and_drive_capture(monkeypatch):
    from logistics_benchmark.runtime.primitives.actions import ActionLimits
    native = implicit_simulator(monkeypatch)
    native.manifest['robot']['embodiment'] = 'pal_tiago_dual'
    native.limits = ActionLimits(native.settings, native.controller.calibration)
    native._evaluation_sink = None
    backend = IsaacSortingBackend.__new__(IsaacSortingBackend)
    backend.native = native
    wheels = {name: -4. if 'left' in name else 4. for name in native.controller.profile['joint_groups']['wheels']}
    before = native.controller.native_state()
    with pytest.raises(ValueError, match='cannot mix'):
        backend._command({'seconds':.04,'joint_velocities':wheels,'base_velocity':[0.,0.,0.]})
    assert native.controller.native_state() == before and native.time == 0.
    trace = NativeSortingTrace('command_wheel_cpu')
    native.set_native_edge_sink(trace)
    backend._command({'seconds':.04,'joint_velocities':wheels})
    assert native.time == pytest.approx(.04) and len(trace.actions) == 4
    assert all(row['applied']['joint_velocities']==wheels for row in trace.actions)


def test_failed_actual_drive_readback_preserves_uncertain_submission_without_fake_step(monkeypatch):
    native=implicit_simulator(monkeypatch)
    trace=NativeSortingTrace('bad_native_readback')
    native.set_native_edge_sink(trace)
    native.articulation._articulation_view._physics_view.get_dof_velocity_targets=lambda: np.full(25,np.nan)
    with pytest.raises(ValueError,match='nonfinite'):
        native._tick(velocity_timeout_checked=True)
    assert native.time==0. and trace.actions==[] and len(trace.uncertain_tail)==1
    assert trace.uncertain_tail[0]['failure']['applied'] is True


def test_implicit_reconstruction_identity_does_not_require_unused_g1_models(tmp_path):
    from dataclasses import dataclass
    from types import SimpleNamespace
    package = tmp_path/'src/logistics_benchmark'
    package.mkdir(parents=True)
    (package/'source.py').write_text('# CPU source identity fixture\n')
    @dataclass
    class Settings: seed: int = 0
    backend = IsaacSortingBackend.__new__(IsaacSortingBackend)
    backend.native = SimpleNamespace(root=tmp_path,controller=SimpleNamespace(control_mode=DRIVES),settings=Settings(),judgement_profile={})
    assert backend._reconstruction_identity().startswith('sha256:')
    backend.native.controller.control_mode=EFFORT
    with pytest.raises(FileNotFoundError): backend._reconstruction_identity()


def test_base_only_implicit_drive_keeps_source_home_torso_zero(monkeypatch):
    native=implicit_simulator(monkeypatch)
    trace=NativeSortingTrace('base_only')
    native.set_native_edge_sink(trace)
    native.base_velocity(native.epoch,.1,0.,0.)
    native._tick(velocity_timeout_checked=True)
    for action in trace.actions:
        assert action['requested']['joint_positions']['torso_lift_joint']==0.
        assert action['clipped']['joint_positions']['torso_lift_joint']==0.
        assert action['applied']['joint_positions']['torso_lift_joint']==0.
