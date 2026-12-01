"""Handoff safety checks: every process and every signal is synthetic."""
from __future__ import annotations

import json
from pathlib import Path
import signal
import sys

import pytest

from fede.eal.schema import sha256
from tools.fede.focused_parcel_rsi import round_score
from tools.fede import handoff_workflow_timing as handoff


@pytest.fixture(autouse=True)
def forbid_real_process_mutation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('unit test attempted a real process mutation')
    monkeypatch.setattr(handoff.os, 'kill', forbidden)
    monkeypatch.setattr(handoff.os, 'pidfd_open', forbidden)
    monkeypatch.setattr(handoff.signal, 'pidfd_send_signal', forbidden)
    monkeypatch.setattr(handoff.subprocess, 'Popen', forbidden)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


class Process:
    identity = {'pid': 98765, 'start_ticks': 12345, 'boot_id': 'unit-test-boot'}

    def __init__(self):
        self.signals, self.live, self.stopped = [], True, False
        self.after_stop = lambda: None
        self.death_confirmed = True

    def state(self):
        return 'T' if self.stopped else 'S'

    def alive(self):
        return self.live

    def send(self, sig):
        self.signals.append(sig)
        self.stopped = sig == signal.SIGSTOP

    def wait_stopped(self):
        self.after_stop()

    def wait_dead(self):
        if not self.death_confirmed:
            raise TimeoutError('fixture termination unconfirmed')
        self.live = False


@pytest.fixture
def boundary(tmp_path, monkeypatch):
    source, destination = tmp_path / 'old', tmp_path / 'new'
    episodes = [{'episode_id': robot + '__' + agent, 'agent': agent, 'robot': robot,
                 'scene_id': 'logistics_sorting_s01', 'repetition': 1,
                 'pair_id': robot, 'launch_order': ['cap', 'aspire']}
                for robot in ('g1_dex3', 'pal_tiago_dual') for agent in ('cap', 'aspire')]
    plan = {'episodes': episodes, 'scenes': [{'scene_id': 'logistics_sorting_s01', 'task': 'logistics_sorting',
        'work_order': {'target_count': 1, 'targets': [{'entity_id': 'parcel_020', 'target_id': 'parcel_020'}]}}]}
    plan['plan_hash'] = sha256(plan)
    put(source / 'focused_plan.json', {'episodes': episodes, 'automatic_unknown_request_replay': False})
    put(source / 'source_plan.json', plan)
    directory = source / 'full_workflow/H0000'
    put(directory / 'round_manifest.json', {'round_index': 0, 'phase': 'development', 'episodes': episodes})
    put(source / 'workflow_supervisor.json', {'identity': Process.identity})
    from fede.eal import workflow_resume
    def stopped_guard(path, identity):
        assert path == source and identity == Process.identity
        return handoff.reference(source / 'workflow_supervisor.json')
    monkeypatch.setattr(workflow_resume, '_check_stopped_supervisor', stopped_guard)
    results, scores = [], []
    for i, episode in enumerate(episodes):
        physical, success = f'unit-test-physical-{i}', i < 2
        root = directory / episode['episode_id']
        put(root / 'native/result.json', {'unit_test_fixture': True, 'physical_episode_id': physical,
            'status': 'valid', 'native_execution_verification_status': 'passed',
            'offline_task_outcome': {'status': 'valid', 'task_success': success},
            'levels': {'V3': {'measurements': {'actions': 12}}}})
        put(root / 'comparison.json', {'unit_test_fixture': True, 'physical_episode_id': physical,
            'plan_hash': plan['plan_hash'], 'task_success': success, 'valid_for_metrics': True, 'status': 'valid'})
        results.append({**episode, 'task_id': episode['episode_id'], 'purpose': 'evaluation',
            'physical_episode_id': physical, 'task_success': success, 'valid_for_metrics': True,
            'selected_program': json.dumps({'instructions': [f'unit test selection {i}']}),
            'native_result_ref': handoff.reference(root / 'native/result.json'),
            'comparison_result_ref': handoff.reference(root / 'comparison.json')})
        scores.append({**episode, 'task_success': success, 'valid_for_metrics': True})
    score = round_score(scores)
    put(directory / 'primary_seal.json', {'round_index': 0, 'score': score, 'results': results})
    put(directory / 'summary.json', {'status': 'complete', 'round_index': 0, 'score': score,
        'primary_seal': handoff.reference(directory / 'primary_seal.json'), 'skill_admissions': {'cap': {}, 'aspire': {}}})
    put(source / 'status.json', {'status': 'round_complete', 'round_index': 0, 'score': score,
        'summary': str(directory / 'summary.json')})
    for agent in ('cap', 'aspire'):
        put(source / 'libraries' / agent / 'library_manifest.json', {'released': []})
        (source / 'skill_archives' / agent / 'skills').mkdir(parents=True)
    config = {'source': str(source), 'destination': str(destination), 'prepared_refs': [],
              'command': ['frozen/python', 'frozen/driver', '--resume-from', str(source)]}
    with _journal_context(tmp_path / 'handoff') as journal:
        yield config, Process(), journal


from contextlib import contextmanager


@contextmanager
def _journal_context(output):
    journal = handoff.Journal(output)
    try:
        yield journal
    finally:
        journal.close()


def attempt(fixture, **kwargs):
    config, process, journal = fixture
    return handoff.attempt_handoff(config, process, journal,
        child_scan=kwargs.pop('child_scan', lambda _: []), is_alive=kwargs.pop('is_alive', lambda _: False), **kwargs)


def test_quiescent_boundary_has_exact_signal_order_and_sealed_intent(boundary):
    config, process, journal = boundary
    before = {str(p): p.read_bytes() for p in Path(config['source']).rglob('*') if p.is_file()}
    assert attempt(boundary) is True
    assert process.signals == [signal.SIGSTOP, signal.SIGTERM, signal.SIGCONT]
    intent = handoff.read(journal.output / 'handoff_intent.json')
    assert intent['score']['accounted'] == 4 and intent['old_intents_replayed'] is False
    assert set(intent['learned_state']) == {'libraries', 'skill_archives'}
    assert before == {str(p): p.read_bytes() for p in Path(config['source']).rglob('*') if p.is_file()}
    events = [json.loads(line)['event'] for line in (journal.output / 'transitions.jsonl').read_text().splitlines()]
    assert events.index('handoff_intent_sealed') < events.index('supervisor_terminate_requested') < events.index('supervisor_death_confirmed')


def test_live_descendant_defers_without_termination(boundary):
    _, process, journal = boundary
    child = {'pid': 1234, 'start_ticks': 7654, 'boot_id': 'unit-test-boot'}
    assert attempt(boundary, child_scan=lambda _: [child], is_alive=lambda _: True) is False
    assert process.signals == [signal.SIGSTOP, signal.SIGCONT]
    assert not (journal.output / 'handoff_intent.json').exists()


def test_reparented_but_known_child_still_blocks_handoff(boundary):
    _, process, _ = boundary
    calls = iter([[{'pid': 1234}], []])
    assert attempt(boundary, child_scan=lambda _: next(calls), is_alive=lambda _: True) is False
    assert process.signals == [signal.SIGSTOP, signal.SIGCONT]


def test_status_changes_after_stop_resume_original_without_handoff(boundary):
    config, process, _ = boundary
    process.after_stop = lambda: put(Path(config['source']) / 'status.json', {'status': 'running'})
    assert attempt(boundary) is False
    assert process.signals == [signal.SIGSTOP, signal.SIGCONT]


@pytest.mark.parametrize('kind', ['seal_tamper', 'unknown_later_request', 'same_round_unknown', 'partial_score'])
def test_bad_or_unknown_evidence_never_terminates_supervisor(boundary, kind):
    config, process, journal = boundary
    source = Path(config['source'])
    if kind == 'seal_tamper':
        with (source / 'full_workflow/H0000/primary_seal.json').open('a') as stream:
            stream.write(' ')
    elif kind == 'unknown_later_request':
        put(source / 'full_workflow/H0001/proposal_requests/task/request.json', {'must_not_replay': True})
    elif kind == 'same_round_unknown':
        put(source / 'full_workflow/H0000/unclosed/intent.json', {'must_not_replay': True})
    else:
        status = handoff.read(source / 'status.json')
        status['score']['accounted'] = 3
        put(source / 'status.json', status)
    if kind == 'partial_score':
        with pytest.raises(ValueError):
            attempt(boundary)
    else:
        assert attempt(boundary) is False
        previous_signals = list(process.signals)
        assert attempt(boundary) is False
        assert process.signals == previous_signals  # no repeated stop of a rejected immutable seal
    assert signal.SIGTERM not in process.signals
    assert not process.stopped and not (journal.output / 'handoff_intent.json').exists()


def test_validation_exception_and_journal_write_error_always_resume(boundary, monkeypatch):
    _, process, journal = boundary
    def fail(*args):
        raise OSError(122, 'fixture quota')
    monkeypatch.setattr(handoff, 'write_once', fail)
    with pytest.raises(OSError):
        attempt(boundary)
    assert process.signals == [signal.SIGSTOP, signal.SIGCONT]


def test_new_destination_execution_state_is_detected_before_termination(boundary):
    config, process, _ = boundary
    process.after_stop = lambda: put(Path(config['destination']) / 'workflow_supervisor.json', {'identity': {'pid': 4567}})
    with pytest.raises(FileExistsError, match='automatic replay'):
        attempt(boundary)
    assert process.signals == [signal.SIGSTOP, signal.SIGCONT]


def test_stop_wait_timeout_still_continues_exact_supervisor(boundary):
    _, process, _ = boundary
    def fail():
        raise TimeoutError('fixture stop timeout')
    process.wait_stopped = fail
    with pytest.raises(TimeoutError):
        attempt(boundary)
    assert process.signals == [signal.SIGSTOP, signal.SIGCONT]


def test_unconfirmed_death_cannot_be_reported_as_success_or_replayed(boundary):
    _, process, journal = boundary
    process.death_confirmed = False
    with pytest.raises(TimeoutError):
        attempt(boundary)
    assert process.signals == [signal.SIGSTOP, signal.SIGTERM, signal.SIGCONT, signal.SIGCONT]
    assert (journal.output / 'handoff_intent.json').exists()
    journal.close()
    with pytest.raises(FileExistsError, match='reconcile'):
        handoff.Journal(journal.output)


def test_pid_reuse_rejected_before_any_signal(monkeypatch):
    closed, sent = [], []
    monkeypatch.setattr(handoff.os, 'pidfd_open', lambda *_: 777)
    monkeypatch.setattr(handoff.os, 'close', closed.append)
    monkeypatch.setattr(handoff, 'snapshot', lambda pid: {'identity': {**Process.identity, 'start_ticks': 999}, 'state': 'S'})
    monkeypatch.setattr(handoff.signal, 'pidfd_send_signal', lambda *args: sent.append(args))
    with pytest.raises(ProcessLookupError):
        handoff.ExactProcess(Process.identity)
    assert closed == [777] and sent == []


def test_existing_foreign_stop_is_not_claimed_or_resumed(boundary):
    _, process, _ = boundary
    process.stopped = True
    with pytest.raises(ValueError, match='another owner'):
        attempt(boundary)
    assert process.signals == []


def test_changed_registration_never_signals_former_supervisor(boundary):
    config, process, _ = boundary
    put(Path(config['source']) / 'workflow_supervisor.json', {'identity': {**process.identity, 'pid': 4321}})
    with pytest.raises(ValueError, match='registration changed'):
        attempt(boundary)
    assert process.signals == []


def test_frozen_preflight_accepts_existing_venv_alias_and_rejects_modified_bytes(boundary, monkeypatch):
    config, _, journal = boundary
    source, destination = Path(config['source']), Path(config['destination'])
    tree = destination / 'execution_tree'
    names = ['tools/fede/focused_full_workflow.py', 'tools/fede/watch_workflow_timing.py',
             'tools/fede/handoff_workflow_timing.py', 'src/fede/eal/timing.py', 'src/fede/eal/workflow_resume.py']
    for name in names:
        path = tree / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# immutable unit test fixture\n')
    (tree / '.venv/bin').mkdir(parents=True)
    (tree / '.venv/bin/python').symlink_to(sys.executable)
    for name in ['focused_plan.json', 'source_plan.json']:
        put(destination / name, handoff.read(source / name))
    for name in ['boundary_pin.json', 'materialized_deployments.json', 'execution_source_config.json']:
        put(destination / name, {'unit_test_fixture': True})
    put(destination / 'execution_tree.json', {'tree': str(tree), 'copied_files': {
        name: handoff.reference(tree / name)['sha256'] for name in names}})
    put(source / 'workflow_supervisor.json', {'identity': Process.identity})
    monkeypatch.setattr(handoff, 'validate_registered', lambda *_: None)
    args = (source, destination, tree / names[0], tree / '.venv/bin/python', journal.output)
    result = handoff.prepare(*args)
    assert result['python_resolved'] == str(Path(sys.executable).resolve())
    assert result['command'][-2:] == ['--resume-from', str(source)]
    (tree / names[0]).write_text('# changed fixture\n')
    with pytest.raises(ValueError, match='hash differs'):
        handoff.prepare(*args)


@pytest.mark.parametrize('interrupted', [False, True])
def test_destination_collector_waits_for_registration_and_only_collector_is_cleaned(boundary, monkeypatch, interrupted):
    config, _, journal = boundary
    destination = Path(config['destination'])
    config.update(tree=str(destination / 'execution_tree'), python='frozen/python')
    config['command'] = ['frozen/python', 'frozen/driver', '--output', str(destination), '--resume-from', config['source']]
    driver_identity = {'pid': 8765, 'start_ticks': 222, 'boot_id': 'unit-test-boot'}
    collector_identity = {'pid': 8766, 'start_ticks': 223, 'boot_id': 'unit-test-boot'}
    launched, signalled = [], []

    class Child:
        def __init__(self, pid):
            self.pid, self.returncode = pid, None

        def poll(self):
            return self.returncode

        def wait(self, timeout):
            if self.pid == 8765 and interrupted:
                raise InterruptedError('fixture interruption')
            self.returncode = 0
            return 0

    def popen(command, **kwargs):
        child = Child(8765 if not launched else 8766)
        launched.append((command, kwargs, child))
        if child.pid == 8765:
            put(destination / 'workflow_supervisor.json', {'identity': driver_identity})
        return child

    class Handle:
        def __init__(self, identity):
            self.identity = identity

        def alive(self):
            return True

        def send(self, sig):
            signalled.append((self.identity, sig))

        def close(self):
            pass

    monkeypatch.setattr(handoff.subprocess, 'Popen', popen)
    monkeypatch.setattr(handoff, 'ExactProcess', Handle)
    monkeypatch.setattr(handoff, 'snapshot', lambda pid: {'identity': driver_identity if pid == 8765 else collector_identity, 'state': 'S'})
    if interrupted:
        with pytest.raises(InterruptedError):
            handoff.launch_destination(config, journal)
        assert launched[0][2].poll() is None
    else:
        assert handoff.launch_destination(config, journal) == 0
    assert len(launched) == 2
    assert launched[0][0][-2:] == ['--resume-from', config['source']]
    assert launched[1][0][-3:] == ['--watch', '--interval', '20']
    assert signalled == [(collector_identity, signal.SIGTERM)]
    assert (journal.output / 'driver_launch_intent.json').exists()
    with pytest.raises(FileExistsError):
        handoff.launch_destination(config, journal)
