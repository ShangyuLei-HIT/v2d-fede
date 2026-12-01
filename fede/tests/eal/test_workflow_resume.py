"""Resume contract tests use explicitly labelled synthetic receipt fixtures."""
from __future__ import annotations

import fcntl
import json
from pathlib import Path

import pytest

from fede.eal.schema import sha256
from fede.eal.workflow_resume import _ref, prepare_resume
from tools.fede.focused_parcel_rsi import round_score


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


@pytest.fixture
def campaign(tmp_path):
    source, destination = tmp_path / 'old', tmp_path / 'new'
    source.mkdir()
    (source / '.native_full_workflow.lock').touch()
    episodes = []
    for robot in ('g1_dex3', 'pal_tiago_dual'):
        for agent in ('cap', 'aspire'):
            episodes.append({'episode_id': robot + '__' + agent, 'scene_id': 'logistics_sorting_s01',
                'task': 'logistics_sorting', 'robot': robot, 'agent': agent, 'repetition': 1,
                'pair_id': robot, 'launch_order': ['cap', 'aspire']})
    plan = {'scenes': [{'scene_id': 'logistics_sorting_s01', 'task': 'logistics_sorting',
                      'work_order': {'target_count': 1, 'targets': [{'entity_id': 'parcel_020', 'target_id': 'parcel_020'}]}}],
            'episodes': episodes}
    plan['plan_hash'] = sha256(plan)
    put(source / 'source_plan.json', plan)
    directory = source / 'full_workflow/H0000'
    put(directory / 'round_manifest.json', {'phase': 'development', 'round_index': 0, 'episodes': episodes})
    results, scored = [], []
    for i, episode in enumerate(episodes):
        root = directory / episode['episode_id']
        success, physical = i < 2, f'fixture-native-{i}'
        native = {'unit_test_fixture': True, 'physical_episode_id': physical, 'status': 'valid',
                  'native_execution_verification_status': 'passed',
                  'offline_task_outcome': {'status': 'valid', 'task_success': success},
                  'levels': {'V3': {'measurements': {'actions': 12}}}}
        comparison = {'unit_test_fixture': True, 'physical_episode_id': physical, 'plan_hash': plan['plan_hash'],
                      'task_success': success, 'valid_for_metrics': True, 'status': 'valid'}
        put(root / 'native/result.json', native)
        put(root / 'comparison.json', comparison)
        results.append({'task_id': episode['episode_id'], 'agent': episode['agent'], 'robot': episode['robot'],
            'purpose': 'evaluation', 'task_success': success, 'valid_for_metrics': True, 'physical_episode_id': physical,
            'selected_program': json.dumps({'instructions': [f'fixture plan {i}']}),
            'native_result_ref': _ref(root / 'native/result.json'), 'comparison_result_ref': _ref(root / 'comparison.json')})
        scored.append({'episode_id': episode['episode_id'], 'agent': episode['agent'],
                       'task_success': success, 'valid_for_metrics': True})
    score = round_score(scored)
    put(directory / 'primary_seal.json', {'round_index': 0, 'score': score, 'results': results})
    put(directory / 'summary.json', {'status': 'complete', 'round_index': 0, 'score': score,
                                    'primary_seal': _ref(directory / 'primary_seal.json')})
    put(source / 'status.json', {'status': 'round_complete', 'round_index': 0, 'score': score,
                               'summary': str(directory / 'summary.json')})
    for agent in ('cap', 'aspire'):
        put(source / 'libraries' / agent / 'library_manifest.json', {'released': []})
        (source / 'skill_archives' / agent / 'skills').mkdir(parents=True)
    return source, destination, plan, directory


def test_resume_preserves_programs_score_and_verified_library_bytes(campaign):
    source, destination, plan, directory = campaign
    before = {str(path.relative_to(source)): path.read_bytes() for path in source.rglob('*') if path.is_file()}
    resumed = prepare_resume(source, destination, plan)
    assert resumed['next_round_index'] == 1 and resumed['source_round_id'] == 'H0000'
    assert resumed['last_score']['success_rate'] == .5 and len(resumed['previous_programs']) == 4
    assert resumed['old_intents_replayed'] is False
    assert (destination / 'libraries/cap/library_manifest.json').read_bytes() == (source / 'libraries/cap/library_manifest.json').read_bytes()
    assert before == {str(path.relative_to(source)): path.read_bytes() for path in source.rglob('*') if path.is_file()}
    with pytest.raises(FileExistsError):
        prepare_resume(source, destination, plan)


def test_partial_source_and_changed_native_receipts_are_rejected(campaign):
    source, destination, plan, directory = campaign
    status = json.loads((source / 'status.json').read_text())
    status['status'] = 'running'
    put(source / 'status.json', status)
    with pytest.raises(ValueError, match='complete focused'):
        prepare_resume(source, destination, plan)
    status['status'] = 'round_complete'
    put(source / 'status.json', status)
    native = next(directory.glob('*/native/result.json'))
    native.write_text(native.read_text() + ' ')
    with pytest.raises(ValueError, match='hash mismatch'):
        prepare_resume(source, destination, plan)
    assert not destination.exists()


def test_active_supervisor_and_changed_plan_are_rejected(campaign):
    source, destination, plan, _ = campaign
    with (source / '.native_full_workflow.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match='still active'):
            prepare_resume(source, destination, plan)
    changed = dict(plan, budget_change='not allowed')
    changed['plan_hash'] = sha256({k: v for k, v in changed.items() if k != 'plan_hash'})
    with pytest.raises(ValueError, match='cannot change'):
        prepare_resume(source, destination, changed)


def test_only_proven_undispatched_later_preparations_are_allowed(campaign):
    source, destination, plan, _ = campaign
    put(source / 'full_workflow/H0001/cap_base_resources.json', {'frozen': 'preparation fixture'})
    put(source / 'full_workflow/formal_144/round_manifest.json', {'phase': 'formal_144', 'not_dispatched': True})
    result = prepare_resume(source, destination, plan)
    assert set(result['undispatched_preparations_not_resumed']) == {'H0001', 'formal_144'}
    assert not (destination / 'full_workflow').exists()


def test_later_unknown_request_and_same_round_unclosed_intent_are_rejected(campaign):
    source, destination, plan, directory = campaign
    put(source / 'full_workflow/H0001/proposal_requests/task/r0/request.json', {'sensitive_fixture': 'must not read'})
    with pytest.raises(ValueError, match='ambiguous work'):
        prepare_resume(source, destination, plan)
    assert not destination.exists()


def test_same_round_unclosed_intent_is_rejected(campaign):
    source, destination, plan, directory = campaign
    put(directory / 'unknown_root/intent.json', {'unit_test_fixture': True})
    with pytest.raises(ValueError, match='unclosed native dispatch'):
        prepare_resume(source, destination, plan)


def test_recomputed_score_cannot_be_overridden(campaign):
    source, destination, plan, directory = campaign
    status = json.loads((source / 'status.json').read_text())
    status['score']['successes'] = 4
    put(source / 'status.json', status)
    with pytest.raises(ValueError, match='recomputed'):
        prepare_resume(source, destination, plan)


def test_strict_target_failure_can_coexist_with_global_native_success(campaign):
    source, destination, plan, directory = campaign
    primary = json.loads((directory / 'primary_seal.json').read_text())
    failed = next(row for row in primary['results'] if row['task_success'] is False)
    native_path = Path(failed['native_result_ref']['path'])
    native = json.loads(native_path.read_text())
    native['offline_task_outcome']['task_success'] = True
    put(native_path, native)
    failed['native_result_ref'] = _ref(native_path)
    put(directory / 'primary_seal.json', primary)
    summary = json.loads((directory / 'summary.json').read_text())
    summary['primary_seal'] = _ref(directory / 'primary_seal.json')
    put(directory / 'summary.json', summary)
    result = prepare_resume(source, destination, plan)
    assert result['last_score']['successes'] == 2


@pytest.mark.parametrize('tamper', [False, True])
def test_released_registry_identity_is_verified_and_preserved(campaign, tamper):
    from fede.rsi.agent_updates import SkillRegistry
    source, destination, plan, _ = campaign
    evidence = source / 'fixture_evidence.json'
    put(evidence, {'unit_test_fixture': True})
    ref = _ref(evidence)
    registry = SkillRegistry(source / 'skill_archives/cap')
    skill = registry.register('fixture-skill', {
        'kind': 'debug', 'scope': {'task': ['logistics_sorting'], 'robot': ['g1_dex3']},
        'implementation': 'fixture repair', 'preconditions': ['fixture failure'],
        'postconditions': ['fixture result'], 'failure_exits': [], 'source_examples': [], 'counterexamples': []},
        evidence_refs=[ref])
    # Explicit synthetic fixture lifecycle; no physical skill validity is claimed.
    registry._event('fixture-skill', {'event': 'verify', 'version': 1, 'status': 'verified_in_scope'})
    registry.transition('fixture-skill', 1, 'released', reason='unit fixture', evidence_refs=[ref])
    put(source / 'libraries/cap/library_manifest.json', {'released': [
        {'skill_id': skill['skill_id'], 'version': skill['version'], 'skill_hash': skill['skill_hash']}]})
    version = registry.root / 'fixture-skill/versions/000001.json'
    if tamper:
        value = json.loads(version.read_text())
        value['definition']['implementation'] = 'unverified changed fixture'
        put(version, value)
        with pytest.raises(ValueError, match='implementation changed'):
            prepare_resume(source, destination, plan)
        assert not destination.exists()
    else:
        prepare_resume(source, destination, plan)
        copied = destination / 'skill_archives/cap/skills/fixture-skill/versions/000001.json'
        assert copied.read_bytes() == version.read_bytes()


def test_quota_error_stops_copy_immediately(campaign, monkeypatch):
    import errno
    source, destination, plan, _ = campaign
    original_open = Path.open
    writes = []
    def fail_write(path, mode='r', *args, **kwargs):
        if mode == 'xb' and path.is_relative_to(destination):
            writes.append(path)
            raise OSError(errno.EDQUOT, 'unit fixture quota')
        return original_open(path, mode, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', fail_write)
    with pytest.raises(OSError) as error:
        prepare_resume(source, destination, plan)
    assert error.value.errno == errno.EDQUOT and len(writes) == 1
    assert not (destination / 'resume_provenance.json').exists()


def test_readonly_stopped_supervisor_inspection_uses_exact_resume_validation(campaign):
    import os
    import signal
    import subprocess
    import sys
    import time
    from fede.eal.native_certification import process_identity
    from fede.eal.workflow_resume import inspect_sealed_resume
    source, destination, plan, directory = campaign
    script = """import fcntl,sys,time
with open(sys.argv[1], 'rb') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    print('ready', flush=True)
    time.sleep(60)
"""
    child = subprocess.Popen([sys.executable, '-c', script, str(source / '.native_full_workflow.lock')], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == 'ready'
        identity = process_identity(child.pid)
        put(source / 'workflow_supervisor.json', {'identity': identity})
        with pytest.raises(ValueError, match='fully stopped'):
            inspect_sealed_resume(source, plan, stopped_process_identity=identity)
        os.kill(child.pid, signal.SIGSTOP)
        for _ in range(100):
            state = (Path('/proc') / str(child.pid) / 'stat').read_text().rsplit(')', 1)[1].split()[0]
            if state in {'T', 't'}:
                break
            time.sleep(.01)
        else:
            pytest.fail('owned fixture child did not stop')
        before = {str(path.relative_to(source)): path.read_bytes() for path in source.rglob('*') if path.is_file()}
        result = inspect_sealed_resume(source, plan, stopped_process_identity=identity)
        assert result['source_round_id'] == 'H0000' and result['copy_performed'] is False
        assert result['last_score']['successes'] == 2 and 'copied_state' in result
        assert not destination.exists()
        assert before == {str(path.relative_to(source)): path.read_bytes() for path in source.rglob('*') if path.is_file()}
        with pytest.raises(ValueError, match='still active'):
            prepare_resume(source, destination, plan)
        with pytest.raises(ValueError, match='registered'):
            inspect_sealed_resume(source, plan, stopped_process_identity={**identity, 'start_ticks': identity['start_ticks'] + 1})
    finally:
        if child.poll() is None:
            os.kill(child.pid, signal.SIGCONT)
            child.terminate()
        child.wait(timeout=5)
