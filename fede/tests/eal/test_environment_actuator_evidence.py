"""CPU native-boundary doubles, never successful-task or SDK qualification proof."""
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.adapters.base import canonical_hash
from fede.eal.environment_actuator_evidence import (
    EVIDENCE_SCHEMA, PROFILE_SCHEMA, SOURCE, STATE_SCHEMA, collect_profiles,
    make_evidence, validate_evidence, validate_profiles, validate_state,
)
from fede.eal.tote_replay import (
    _validated_native_commands, build_native_tote_replay_report,
    compare_native_step_journals, native_episode_context, native_result_hash,
    prepare_native_replay,
)
from test_tote_native_replay import PROFILE, journal_pair
from test_tote_policy_rejection import _budgeted_backend, _with_station


def profile():
    names = ['LiftJoint', 'GuideFL', 'GuideFR', 'GuideRL', 'GuideRR']
    return {'schema': PROFILE_SCHEMA, 'station_id': 'shelf_lift', 'joint_order': names,
        'joints': {name: {'kind': 'prismatic', 'limits_m': [0., 1.] if i == 0 else [-1., 1.],
            'max_target_rate_m_s': .04 if i == 0 else .03, 'max_force_n': 25000.,
            'source_joint_path': '/World/Lift/' + name} for i, name in enumerate(names)}}


def snapshot(p, reference=0., dtype='float32'):
    refs = {name: reference for name in p['joint_order']}
    return {'schema': STATE_SCHEMA, 'source': SOURCE, 'profile_sha256': canonical_hash(p),
        'native_dtype': dtype, 'joint_names': p['joint_order'].copy(),
        'requested_position_targets': refs,
        'position_targets': {name: float(np.asarray(value, dtype=dtype)) for name, value in refs.items()}}


def environment_pair(tmp_path, *, codec='jsonl'):
    from fede.eal.native_journal_codec import journal_lines, journal_filename
    from fede.eal.tote_native_journal import ToteNativeJournal
    from fede.eal.tote_replay import _file_digest
    import json
    source, replay = journal_pair(tmp_path / 'robot', codec=codec)
    p = profile()
    for result in (source, replay):
        context = result['native_episode_context']
        context.update(environment_actuator_evidence_required=True,
            environment_actuator_profiles=[copy.deepcopy(p)], environment_actuator_profiles_sha256=canonical_hash([p]))
        first = result['observations'][0]['physics_tick']
        result['environment_actuator_evidence'] = make_evidence([p], {'shelf_lift': snapshot(p)}, initial_physics_tick=first)
        rows = [json.loads(line) for line in journal_lines(Path(result['native_step_journal_path']))]
        path = tmp_path / result['attempt_id'] / journal_filename(codec)
        writer = ToteNativeJournal(path, codec=codec)
        for row in rows:
            if row['phase'] == 'step':
                row['environment_actuator_state'] = {'shelf_lift': snapshot(p, (row['physics_tick']-first)*.00001)}
            writer.write(row['phase'], row['action_index'], row['physics_tick'],
                **{k: v for k, v in row.items() if k not in {'schema', 'phase', 'action_index', 'physics_tick'}})
        writer.close()
        result['native_step_journal_path'] = str(path)
        result['native_step_journal'].update(path=path.name, sha256=_file_digest(path))
    replay['native_replay_receipt']['initialization_context'] = copy.deepcopy(source['native_episode_context'])
    replay['native_replay_receipt']['source_sha256'] = native_result_hash(source)
    return source, replay


def rewrite(result, callback):
    from test_tote_native_replay import rewrite_journal
    rewrite_journal(result, callback)


@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_native_cast_is_exact_and_initial_reference_anchors_the_first_tick(dtype):
    p = profile()
    before = {'shelf_lift': snapshot(p, .2, dtype)}
    state = {'shelf_lift': snapshot(p, .20001, dtype)}
    assert validate_state(state, [p], previous=before, dt=1/1000) is state
    state['shelf_lift']['position_targets']['GuideFL'] += 1e-12
    with pytest.raises(ValueError, match='native dtype cast'):
        validate_state(state, [p], previous=before, dt=1/1000)
    state = {'shelf_lift': snapshot(p, .201, dtype)}
    with pytest.raises(ValueError, match='slew rate'):
        validate_state(state, [p], previous=before, dt=1/1000)


@pytest.mark.parametrize('mutate', [
    lambda s: s['shelf_lift']['joint_names'].reverse(),
    lambda s: s['shelf_lift']['position_targets'].pop('GuideFL'),
    lambda s: s['shelf_lift'].update(profile_sha256='sha256:'+'0'*64),
    lambda s: s['shelf_lift'].update(source='USD drive attributes'),
    lambda s: s['shelf_lift'].update(native_dtype='float16'),
    lambda s: s.update(extra_station=s['shelf_lift']),
    lambda s: s['shelf_lift']['requested_position_targets'].update(LiftJoint=float('nan')),
    lambda s: s['shelf_lift']['requested_position_targets'].update(LiftJoint=1.1),
])
def test_complete_ordered_native_drive_state_fails_closed(mutate):
    p = profile(); state = {'shelf_lift': snapshot(p)}
    mutate(state)
    with pytest.raises(ValueError): validate_state(state, [p])


@pytest.mark.parametrize('mutate', [
    lambda p: p['joint_order'].append('LiftJoint'),
    lambda p: p['joints']['GuideFL'].update(source_joint_path='/World/Lift/../GuideFL'),
    lambda p: p['joints']['LiftJoint'].update(max_target_rate_m_s=0.),
    lambda p: p['joints']['LiftJoint'].update(max_force_n=float('inf')),
    lambda p: p['joints']['LiftJoint'].update(kind='revolute'),
    lambda p: p['joints']['LiftJoint'].update(limits_m=[1., 0.]),
])
def test_frozen_source_profile_is_complete_and_strict(mutate):
    p = profile(); mutate(p)
    with pytest.raises(ValueError): validate_profiles([p])


@pytest.mark.parametrize('codec', ['jsonl', 'zstd_command_frames_v1'])
def test_all_five_native_drives_replay_with_existing_robot_and_full_contact_proof(tmp_path, codec):
    source, replay = environment_pair(tmp_path, codec=codec)
    report = build_native_tote_replay_report(source, replay)
    assert report['status'] == 'pass', report
    assert report['native_step_comparison']['physics_steps_compared'] == 12
    assert len(list(_validated_native_commands(source))) == 2
    assert prepare_native_replay(source, PROFILE)[1] == 1
    assert source['task_success'] is False  # Replay agreement never manufactures success.


@pytest.mark.parametrize('change', ['missing', 'jump', 'dtype', 'profile', 'nan', 'order'])
def test_committed_environment_steps_reject_missing_or_invalid_native_proof(tmp_path, change):
    source, _ = environment_pair(tmp_path)
    def mutate(rows):
        step = next(row for row in rows if row['phase'] == 'step')
        state = step['environment_actuator_state']['shelf_lift']
        if change == 'missing': del step['environment_actuator_state']
        elif change == 'jump':
            state['requested_position_targets']['LiftJoint'] = .1
            state['position_targets']['LiftJoint'] = float(np.float32(.1))
        elif change == 'dtype': state['native_dtype'] = 'float64'
        elif change == 'profile': state['profile_sha256'] = 'sha256:'+'0'*64
        elif change == 'nan': state['position_targets']['GuideFL'] = float('nan')
        elif change == 'order': state['joint_names'].reverse()
    rewrite(source, mutate)
    with pytest.raises(ValueError): prepare_native_replay(source, PROFILE)


def test_transient_environment_motor_change_cannot_hide_between_equal_boundary_poses(tmp_path):
    source, replay = environment_pair(tmp_path)
    def mutate(rows):
        step = next(row for row in rows if row['phase'] == 'step')
        state = step['environment_actuator_state']['shelf_lift']
        state['requested_position_targets']['GuideFL'] = .00002  # Valid source slew, different actual submitted drive.
        state['position_targets']['GuideFL'] = float(np.float32(.00002))
    rewrite(replay, mutate)
    assert source['observations'][-1]['world_fact'] == replay['observations'][-1]['world_fact']
    report = build_native_tote_replay_report(source, replay)
    assert report['status'] == 'fail'
    assert report['native_step_comparison']['mismatches'][0]['field'] == 'environment_actuator_state'


@pytest.mark.parametrize('remove', ['descriptor', 'journal', 'initial_tick', 'context_profile'])
def test_new_authored_requirement_cannot_borrow_old_evidence_protocol(tmp_path, remove):
    source, _ = environment_pair(tmp_path)
    if remove == 'descriptor': del source['environment_actuator_evidence']
    elif remove == 'journal': del source['native_step_journal']
    elif remove == 'initial_tick': source['environment_actuator_evidence']['initial_physics_tick'] += 1
    elif remove == 'context_profile': source['native_episode_context']['environment_actuator_profiles'][0]['joints']['LiftJoint']['max_force_n'] += 1
    with pytest.raises(ValueError): prepare_native_replay(source, PROFILE)
    assert compare_native_step_journals(source, source)['status'] == 'not_verified'


def test_legacy_stations_are_not_silently_promoted_when_new_class_has_apis():
    station = SimpleNamespace(config={}, native_actuator_profile=lambda: pytest.fail('legacy protocol must stay unchanged'))
    assert collect_profiles({'shelf_lift': station}, {}) == ([], False)
    context = native_episode_context(SimpleNamespace(stage_hash='0'*64, manifest={'physics_hz': 120},
        profile=PROFILE, spec={}, settle_steps=0, render=False, simulator_version='cpu', elevation_stations={'shelf_lift': station}))
    assert not any(k.startswith('environment_actuator_') for k in context)
    assert validate_evidence({'native_episode_context': context}) is None
    with pytest.raises(ValueError, match='missing'):
        collect_profiles({}, {'shelf_lift': {'native_actuator_evidence_required': True}})


def _motor_backend(tmp_path, *, corrupt_at=None):
    backend = _budgeted_backend(1000)
    station = _with_station(backend, journal_root=tmp_path)
    station.config['native_actuator_evidence_required'] = True
    backend.manifest['elevation_stations'] = {'shelf_lift': station.config}
    p = profile(); station.ref = .2
    reads = []; steps = []
    def step(dt):
        steps.append((backend.world.tick, dt)); station.ref += .00001
    def read():
        reads.append((backend.world.tick, station.ref))
        result = snapshot(p, station.ref)
        if backend.world.tick == corrupt_at: result['position_targets']['GuideFL'] += .0001
        return result
    station.step = step
    station.native_actuator_profile = lambda: copy.deepcopy(p)
    station.native_actuator_readback = read
    old_step = backend.world.step
    def physical_step(**kwargs):
        assert reads[-1] == (backend.world.tick, station.ref)
        old_step(**kwargs)
    backend.world.step = physical_step
    return backend, station, reads, steps


def test_backend_captures_true_initial_anchor_and_each_pre_physics_native_readback(tmp_path):
    backend, station, reads, steps = _motor_backend(tmp_path)
    result = backend.run_attempt({'attempt_id': 'environment', 'actions': [{'hold_ticks': 3}]})
    assert backend.world.tick == 3 and len(result['actions']) == 1
    assert len(reads) == 4 and [tick for tick, _ in steps] == [0, 1, 2]
    assert result['environment_actuator_evidence']['schema'] == EVIDENCE_SCHEMA
    assert result['environment_actuator_evidence']['initial_state']['shelf_lift']['requested_position_targets']['LiftJoint'] == .2
    backend.scene_contract = None
    result['native_episode_context'] = native_episode_context(backend)
    command, = list(_validated_native_commands(result))
    assert [row['environment_actuator_state']['shelf_lift']['requested_position_targets']['LiftJoint'] for row in command['steps']] == [ref for _, ref in reads[1:]]


def test_native_tensor_mismatch_stops_before_next_physics_step_without_committing_fake_action(tmp_path):
    from fede.eal.adapters.base import AdapterError
    from fede.eal.tote_native_journal import committed_commands
    backend, station, reads, steps = _motor_backend(tmp_path, corrupt_at=1)
    with pytest.raises(AdapterError, match='pre-step readback'):
        backend.run_attempt({'attempt_id': 'bad_readback', 'actions': [{'hold_ticks': 3}]})
    backend.native_journal.close()
    assert backend.world.tick == 1 and backend.attempt_evidence['actions'] == []
    tail, = list(committed_commands(backend.native_journal.path))
    assert tail['committed'] is False and len(tail['pending']['steps']) == 1


def test_initial_motor_target_mismatch_cannot_hide_in_equal_initial_rigid_poses(tmp_path):
    source, replay = environment_pair(tmp_path)
    p = profile()
    replay['environment_actuator_evidence']['initial_state'] = {'shelf_lift': snapshot(p, .000001)}
    assert source['observations'][0]['world_fact'] == replay['observations'][0]['world_fact']
    report = compare_native_step_journals(source, replay)
    assert report['status'] == 'fail'
    assert report['mismatches'][0]['field'] == 'environment_actuator_evidence'


def test_environment_step_data_without_declared_profile_is_not_legacy_compatible(tmp_path):
    source, _ = environment_pair(tmp_path)
    del source['environment_actuator_evidence']
    for key in list(source['native_episode_context']):
        if key.startswith('environment_actuator_'): del source['native_episode_context'][key]
    with pytest.raises(ValueError, match='lack their source profile'):
        prepare_native_replay(source, PROFILE)


def test_required_native_environment_cannot_execute_without_a_durable_step_journal(tmp_path):
    from fede.eal.adapters.base import AdapterError
    backend, station, reads, steps = _motor_backend(tmp_path)
    backend.live_evidence = None
    with pytest.raises(AdapterError, match='durable per-tick journal'):
        backend.run_attempt({'attempt_id': 'no_journal', 'actions': [{'hold_ticks': 3}]})
    assert backend.world.tick == 0 and backend.applied == [] and steps == []


def test_source_profile_cannot_be_self_loosened_against_live_cold_backend(tmp_path):
    from fede.eal.adapters.base import AdapterError
    from fede.eal.backends.isaac_tote import IsaacToteBackend
    source, _ = environment_pair(tmp_path)
    backend = SimpleNamespace(episode={}, profile=PROFILE, stage_hash='0'*64,
        manifest={'physics_hz': 120}, spec={}, settle_steps=480, render=False,
        simulator_version='cpu_contract_fixture')
    p = profile()
    backend.elevation_stations = {'shelf_lift': SimpleNamespace(config={'native_actuator_evidence_required': True},
        native_actuator_profile=lambda: p, native_actuator_readback=lambda: snapshot(p))}
    source['native_episode_context'] = native_episode_context(backend)
    altered = copy.deepcopy(p)
    altered['joints']['LiftJoint']['max_force_n'] *= 2
    ctx = source['native_episode_context']
    ctx['environment_actuator_profiles'] = [altered]
    ctx['environment_actuator_profiles_sha256'] = canonical_hash([altered])
    evidence = source['environment_actuator_evidence']
    evidence['profiles'] = [altered]
    evidence['profiles_sha256'] = canonical_hash([altered])
    evidence['initial_state']['shelf_lift']['profile_sha256'] = canonical_hash(altered)
    def mutate(rows):
        for row in rows:
            if row['phase'] == 'step':
                row['environment_actuator_state']['shelf_lift']['profile_sha256'] = canonical_hash(altered)
    rewrite(source, mutate)
    assert prepare_native_replay(source, PROFILE)[1] == 1  # Internally well-formed forged declaration alone cannot prove source USD.
    with pytest.raises(AdapterError, match='initialization differs'):
        IsaacToteBackend.replay(backend, {'source': source})


@pytest.mark.parametrize('codec', ['jsonl', 'zstd_command_frames_v1'])
def test_independent_sealed_loader_validates_all_environment_drives(tmp_path, codec):
    from fede.eal.tote_replay import load_tote_attempt
    from tools.run_tote_exchange_eal import save_episode
    source, _ = environment_pair(tmp_path / 'source', codec=codec)
    source['judgement'].update(conditions={}, evidence_errors=[])
    backend = SimpleNamespace(episode={'episode_id': 'environment_archive'}, spec={},
        manifest={'variant': 'base'}, stage_hash='0'*64, frames=[], simulator_version='cpu_fixture',
        terminal=SimpleNamespace(evidence=[], receipts=[], registration_snapshot=list))
    bundle = tmp_path / 'bundle'
    save_episode(bundle, backend, source, {**PROFILE, 'id': 'cpu_fixture'}, diagnostic=True)
    attempt = next(bundle.rglob('attempt.json')).parent
    loaded = load_tote_attempt(attempt)
    assert loaded['environment_actuator_evidence'] == source['environment_actuator_evidence']
    assert len(list(_validated_native_commands(loaded))) == 2


def test_sealed_but_semantically_missing_environment_tick_is_rejected_on_independent_load(tmp_path):
    from fede.eal.tote_replay import load_tote_attempt
    from tools.run_tote_exchange_eal import save_episode
    source, _ = environment_pair(tmp_path / 'source')
    source['judgement'].update(conditions={}, evidence_errors=[])
    def mutate(rows):
        del next(row for row in rows if row['phase'] == 'step')['environment_actuator_state']
    rewrite(source, mutate)
    backend = SimpleNamespace(episode={'episode_id': 'bad_environment_archive'}, spec={},
        manifest={'variant': 'base'}, stage_hash='0'*64, frames=[], simulator_version='cpu_fixture',
        terminal=SimpleNamespace(evidence=[], receipts=[], registration_snapshot=list))
    bundle = tmp_path / 'bundle'
    save_episode(bundle, backend, source, {**PROFILE, 'id': 'cpu_fixture'}, diagnostic=True)
    attempt = next(bundle.rglob('attempt.json')).parent
    with pytest.raises(ValueError, match='every declared station'): load_tote_attempt(attempt)


@pytest.mark.parametrize('flag', ['true', 1, None])
def test_environment_requirement_cannot_be_implicitly_coerced(flag):
    with pytest.raises(ValueError, match='explicit boolean'):
        collect_profiles({}, {'shelf_lift': {'native_actuator_evidence_required': flag}})


def test_native_initial_readback_mismatch_is_infrastructure_before_any_physical_work(tmp_path):
    from fede.eal.adapters.base import AdapterError
    backend, station, reads, steps = _motor_backend(tmp_path, corrupt_at=0)
    with pytest.raises(AdapterError, match='initialization evidence failed'):
        backend.run_attempt({'attempt_id': 'bad_initial', 'actions': [{'hold_ticks': 3}]})
    assert backend.world.tick == 0 and backend.applied == [] and steps == []


def test_zero_action_policy_failure_keeps_real_initial_anchor_without_inventing_environment_steps(tmp_path):
    backend, station, reads, steps = _motor_backend(tmp_path)
    result = backend.run_attempt({'attempt_id': 'generation_failed', 'policy': lambda *args: {'set_object_pose': {}}})
    assert result['generation_failure']['kind'] == 'invalid_policy_action'
    assert result['status'] == 'invalid_vacuous' and result['native_execution']['executed'] is False
    assert result['actions'] == [] and steps == [] and len(reads) == 1 and backend.world.tick == 0
    backend.scene_contract = None
    result['native_episode_context'] = native_episode_context(backend)
    assert validate_evidence(result)['initial_physics_tick'] == 0
    assert list(_validated_native_commands(result)) == []


def test_clock_comparison_tolerance_cannot_expand_frozen_reference_slew_budget(tmp_path):
    source, _ = environment_pair(tmp_path)
    def mutate(rows):
        step = next(row for row in rows if row['phase'] == 'step')
        step['dt'] += .9e-8  # Within native timestamp comparison tolerance.
        value = .04/120 + 2e-12  # Exceeds the actual frozen tick's slew plus float64 subtraction slack.
        state = step['environment_actuator_state']['shelf_lift']
        state['requested_position_targets']['LiftJoint'] = value
        state['position_targets']['LiftJoint'] = float(np.float32(value))
    rewrite(source, mutate)
    with pytest.raises(ValueError, match='frozen slew rate'):
        prepare_native_replay(source, PROFILE)
