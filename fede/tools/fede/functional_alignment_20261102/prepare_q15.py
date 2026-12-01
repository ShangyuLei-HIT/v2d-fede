#!/usr/bin/env python3
"""Prepare/activate exactly one fresh four-cell queue after Main source repair.

Reuses q14's native runner, source/host/Agent/Skill collector and real case gate.
The historical q14 and Claude WF roots are read only. Preparation has no native
or model calls. Activation is a separate command covered by the user's existing
authorization; it consumes one durable attempt and never retries.
"""
from pathlib import Path
import argparse
import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path('/workspace/fede')
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from tools.fede.handoff_workflow_timing import reference, snapshot, write_once
from fede.eal import functional_alignment_acceptance as gate, native_source_acceptance as source_gate

HERE = Path(__file__).resolve().parent
OLD = ROOT / 'runs/test/functional_alignment_20261101_v1/serial_native_queue_v14'
TEST = (ROOT / 'runs/test').resolve()


def read(path):
    return json.loads(Path(path).read_text())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replaced(text, old, new):
    if text.count(old) != 1:
        raise ValueError('historical helper layout changed; review before adapting')
    return text.replace(old, new, 1)


def prepare(campaign, queue, tiago_tote_program):
    campaign, queue = Path(campaign).resolve(), Path(queue).resolve()
    if not campaign.is_relative_to(TEST) or not queue.is_relative_to(TEST):
        raise ValueError('diagnostics must remain in Public runs/test')
    if queue.exists():
        raise FileExistsError('queue path already exists; preserve and select another version')
    manifest = read(campaign / 'execution_tree.json')
    tree = Path(manifest['tree']).resolve()
    if tree != campaign / 'execution_tree' or tree == ROOT:
        raise ValueError('fresh immutable campaign tree required')
    old = read(OLD / 'intent.json')
    old_campaign = Path(old['cases'][0]['campaign'])
    if campaign == old_campaign:
        raise ValueError('never reuse the old campaign')
    for name in ('source_plan.json', 'materialized_deployments.json', 'initial_strategy.json'):
        if (campaign / name).read_bytes() != (old_campaign / name).read_bytes():
            raise ValueError('original plan/workorders/H0 changed: ' + name)
    if read(campaign / 'focused_plan.json')['initial_strategy'] != read(old_campaign / 'focused_plan.json')['initial_strategy']:
        raise ValueError('original focused strategy changed')
    if (read(campaign / 'boundary_pin.json') != read(campaign / 'execution_source_config.json')['integrations']['aspire']['upstream_boundary']):
        raise ValueError('prepared boundary pin is stale or not relocated into this fresh tree')
    queue.mkdir(parents=True)
    shutil.copy2(HERE / 'inspect_prior_boundaries.py', queue / 'prior_boundaries.py')
    boundary = load(queue / 'prior_boundaries.py', 'q15_prior_boundary').inspect()
    write_once(queue / 'prior_closure.json', boundary)
    if boundary['status'] != 'quiescent_registered_boundaries':
        raise ValueError('registered q14/WF owners or selected evidence require review')
    shutil.copy2(OLD / 'review_closed_case.py', queue / 'review_closed_case.py')
    cases = json.loads(json.dumps(old['cases']))
    source_plan = read(campaign / 'source_plan.json')
    for index, case in enumerate(cases):
        prior_episode = case['episode']
        scene_id = prior_episode['task'] + '_s01'
        selected = [row for row in source_plan['episodes'] if
            row['task'] == prior_episode['task'] and row['robot'] == prior_episode['robot']
            and row['scene_id'] == scene_id and row['agent'] == 'cap' and row['repetition'] == 1]
        if len(selected) != 1:
            raise ValueError('s01 selection must match exactly one original episode')
        episode = {key: selected[0][key] for key in prior_episode}
        case['episode'] = episode
        label = case['label'].replace('20261101_v1', '20261102_v2').rsplit('_s', 1)[0] + '_s01'
        case.update(label=label, campaign=str(campaign), adopt_existing=False,
            output=str(TEST / ('functional_alignment_native_' + label)),
            supervision=str(queue.parent / (label + '_supervision')))
        program_name = tiago_tote_program if index == 0 else Path(case['program']['path']).name
        source = 'tools/fede/functional_alignment_programs/' + program_name
        case['program'] = reference(tree / source)
        if case['program']['sha256'] != manifest['copied_files'][source] or reference(ROOT / source)['sha256'] != case['program']['sha256']:
            raise ValueError('current/frozen/registered TaskProgram mismatch: ' + source)
        matches = [row for row in source_plan['episodes']
                   if all(row.get(key) == value for key, value in episode.items())]
        if len(matches) != 1:
            raise ValueError('case does not match one exact original episode')
        if any(Path(case[key]).exists() for key in ('output', 'supervision')):
            raise FileExistsError('fresh physical root/control path already exists')
    stagers = ['tools/fede/focused_parcel_rsi.py', 'tools/fede/prepare_eal_agent_research.py',
        'tools/fede/start_functional_diagnostic.py', 'tools/fede/preflight_functional_alignment.py']
    critical = set(gate.REQUIRED_SOURCES) | set(source_gate.G1_RUNTIME_SOURCES) | set(stagers) | {source_gate.TOTE_GUIDE}
    critical.update(str(Path(row['program']['path']).relative_to(tree)) for row in cases)
    for name, expected in manifest['copied_files'].items():
        if reference(tree / name)['sha256'] != expected:
            raise ValueError('frozen source drift: ' + name)
    for name in critical:
        if reference(ROOT / name)['sha256'] != manifest['copied_files'][name]:
            raise ValueError('Main changed after freeze: ' + name)
    counts = {'required': len(gate.REQUIRED_SOURCES), 'native_action': len(gate.NATIVE_ACTION_SOURCES)}
    selection = {'schema': 'fede.functional_alignment.current_source_selection.v15',
        'source_counts': counts, 'critical_source_hashes': {name: manifest['copied_files'][name] for name in sorted(critical)},
        'programs': {Path(row['program']['path']).name: row['program']['sha256'] for row in cases},
        'prior_boundary_ref': reference(queue / 'prior_closure.json'), 'native_calls': 0}
    write_once(queue / 'source_selection.json', selection)
    collector = (OLD / 'check_campaign_sources.py').read_text()
    begin = collector.index("assert release.get('status')==")
    end = collector.index('for n in critical:assert release', begin)
    collector = collector[:begin] + "assert release.get('source_counts')==counts\n" + collector[end:]
    collector = collector.replace("'Root_final_Main_source_review':reference(a.final_source_review)",
        "'current_source_selection':reference(a.final_source_review)")
    collector = collector.replace('fede.fresh_v13_scoped_source_host_Agent_admission.v1',
        'fede.fresh_v15_scoped_source_host_Agent_admission.v1')
    (queue / 'check_campaign_sources.py').write_text(collector)
    command = [str(tree / '.venv/bin/python'), '-B', str(queue / 'check_campaign_sources.py'),
        '--campaign', str(campaign), '--output', str(queue / 'source_admission'),
        '--final-source-review', str(queue / 'source_selection.json'),
        '--tiago-tote-program', tiago_tote_program, '--tiago-tote-sha256', cases[0]['program']['sha256'],
        '--tiago-sorting-program', Path(cases[-1]['program']['path']).name,
        '--tiago-sorting-sha256', cases[-1]['program']['sha256']]
    with (queue / 'source_admission.log').open('x') as log:
        subprocess.run(command, cwd=tree, env=dict(os.environ, PYTHONPATH=os.pathsep.join([str(tree / 'src'), str(tree)]),
            PYTHONDONTWRITEBYTECODE='1'), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
    proof = read(queue / 'source_admission/source_host_admission.json')
    if proof['status'] != 'passed' or proof['source_counts'] != counts:
        raise ValueError('actual source/host/Agent/Skill admission failed')
    runner = (OLD / 'run_queue.py').read_text()
    begin = runner.index('def previous_closure(intent):')
    end = runner.index('\ndef wait_previous(intent):', begin)
    runner = runner[:begin] + '''def previous_closure(intent):
    from prior_boundaries import inspect
    previous = read(intent['immutable_refs']['prior_closure']['path'])
    for expected in previous['references'].values():
        if reference(expected['path']) != expected:
            raise ValueError('historical boundary evidence drift')
    actual = inspect()
    return actual if actual['status'] == 'quiescent_registered_boundaries' else None

''' + runner[end:]
    runner = replaced(runner, 'fede.functional_alignment.diagnostic_serial_queue.v14',
        'fede.functional_alignment.diagnostic_serial_queue.v15')
    begin = runner.index("    authorization=activation.get('authorization');")
    end = runner.index("    with (OUT / 'owner.lock')", begin)
    runner = runner[:begin] + "    if activation.get('runner') != reference(__file__):raise ValueError('activation runner changed')\n" + runner[end:]
    (queue / 'run_queue.py').write_text(runner)
    refs = {'queue_implementation': queue / 'run_queue.py', 'prior_boundary_implementation': queue / 'prior_boundaries.py',
        'prior_closure': queue / 'prior_closure.json', 'case_reviewer': queue / 'review_closed_case.py',
        'source_collector': queue / 'check_campaign_sources.py', 'source_selection': queue / 'source_selection.json',
        'source_admission': queue / 'source_admission/source_host_admission.json',
        'actual_Agent_snapshot': Path(proof['actual_Agent_snapshot']['path']),
        'preparer': Path(__file__), 'manifest': campaign / 'execution_tree.json'}
    for name in ('source_plan.json', 'focused_plan.json', 'boundary_pin.json', 'initial_strategy.json', 'execution_source_config.json'):
        refs[name] = campaign / name
    intent = {'schema': 'fede.functional_alignment.diagnostic_serial_queue.v15', 'cases': cases,
        'immutable_refs': {name: reference(path) for name, path in refs.items()}, 'source_counts': counts,
        'extra_critical_sources': stagers + [source_gate.TOTE_GUIDE],
        'previous_boundary': {'label': 'q14_EDQUOT_and_Claude_WF_watchdog_historical_closed_roots'},
        'gpu_uuid': old['gpu_uuid'], 'minimum_free_GPU_mib': old['minimum_free_GPU_mib'],
        'minimum_available_RAM_mib': old['minimum_available_RAM_mib'],
        'maximum_simultaneously_stepping_roots': 1, 'automatic_replay': False,
        'contributes_to_campaign_success': False, 'workflow_launch_permitted': False,
        'formal_2plus72_launch_permitted': False,
        'authority': 'User explicitly resumed repair, four-cell native acceptance, complete WF and conditional 2-to-72; no repeated approval required.'}
    write_once(queue / 'intent.json', intent)
    with (queue / 'check_only.log').open('x') as log:
        subprocess.run([sys.executable, '-B', str(queue / 'run_queue.py'), '--check-only'],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(json.dumps({'status': 'prepared_actual_source_host_Agent_Skill_admission_passed',
        'intent': reference(queue / 'intent.json'), 'activate_command': [sys.executable, '-B', str(Path(__file__).resolve()),
            'activate', '--queue', str(queue)], 'native_calls': 0}))


def activate(queue):
    queue = Path(queue).resolve()
    if not queue.is_relative_to(TEST):
        raise ValueError('test queue required')
    with (queue / 'activation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ('activation_launch_attempt.json', 'activated.json', 'supervisor.json', 'owner.log'):
            if (queue / name).exists():
                raise FileExistsError('activation already attempted; preserve, never replay: ' + name)
        sys.path.insert(0, str(queue))
        runner = load(queue / 'run_queue.py', 'q15_queue_runner')
        intent = read(queue / 'intent.json')
        runner.validate_immutable(intent)
        runner.validate_inputs(intent)
        if runner.previous_closure(intent) is None:
            raise ValueError('previous registered native owners have not closed')
        command = [sys.executable, '-B', str(queue / 'run_queue.py')]
        attempt = {'intent': reference(queue / 'intent.json'), 'runner': reference(queue / 'run_queue.py'),
            'command': command, 'created_unix': time.time(), 'automatic_replay': False}
        write_once(queue / 'activation_launch_attempt.json', attempt)
        with (queue / 'owner.log').open('xb') as log:
            child = subprocess.Popen(command, cwd=ROOT, env=dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1'),
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        actual = {'identity': snapshot(child.pid)['identity'], 'command': command,
            'intent': reference(queue / 'intent.json'), 'created_unix': time.time(), 'automatic_replay': False}
        write_once(queue / 'activated.json', actual)
        print(json.dumps(actual))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('prepare', 'activate'))
    parser.add_argument('--campaign', type=Path)
    parser.add_argument('--queue', type=Path, required=True)
    parser.add_argument('--tiago-tote-program', default='tote_v18.py')
    args = parser.parse_args()
    if args.operation == 'prepare':
        if args.campaign is None:
            parser.error('--campaign required to prepare')
        prepare(args.campaign, args.queue, args.tiago_tote_program)
    else:
        activate(args.queue)
