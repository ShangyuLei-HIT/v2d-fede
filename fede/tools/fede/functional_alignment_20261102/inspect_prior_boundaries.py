#!/usr/bin/env python3
"""Read-only closure inventory for q14 and Claude's interrupted 2026-11-02 WF.

Writes JSON only to stdout. It never repairs receipts, reruns validators, starts
a worker, sends a signal or interprets an abnormal result as functional success.
Redirect diagnostic output under runs/test. Re-run after source repair before
binding this inventory into a new queue; the old roots remain historical.
"""
from pathlib import Path
import hashlib
import json
import os
import time

ROOT = Path('/workspace/fede')
TEST = (ROOT / 'runs/test').resolve()
Q14 = TEST / 'functional_alignment_20261101_v1/serial_native_queue_v14'
WF = TEST / 'functional_alignment_workflow_20261102_v1'


def read(path):
    return json.loads(Path(path).read_text())


def ref(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': 'sha256:' + hashlib.sha256(path.read_bytes()).hexdigest()}


def inspect():
    references, identities, groups, prefixes = {}, {}, set(), {str(Q14), str(WF)}
    missing, errors, roots = [], [], []

    def evidence(path, required=True):
        path = Path(path)
        if not path.is_file():
            if required:
                missing.append(str(path))
            return None
        references[str(path)] = ref(path)
        try:
            value = read(path)
        except (ValueError, UnicodeError) as exc:
            errors.append({'path': str(path), 'error': type(exc).__name__})
            return None
        for key in ('identity', 'process'):
            identity = value.get(key)
            if isinstance(identity, dict) and {'pid', 'boot_id', 'start_ticks'} <= identity.keys():
                identities[json.dumps(identity, sort_keys=True)] = identity
        if isinstance(value.get('owned_process_group'), int):
            groups.add(value['owned_process_group'])
        return value

    queue = evidence(Q14 / 'intent.json')
    queue_exit = evidence(Q14 / 'exit.json')
    queue_owner = evidence(Q14 / 'supervisor.json')
    if queue_owner:
        groups.add(queue_owner['identity']['pid'])
    if not queue_exit or queue_exit.get('status') != 'requires_review':
        errors.append({'path': str(Q14), 'error': 'q14_abnormal_exit_changed'})
    if queue:
        for case in queue['cases']:
            root, control = Path(case['output']).resolve(), Path(case['supervision']).resolve()
            prefixes.update((str(root), str(control)))
            launched = Q14 / (case['label'] + '_launch_intent.json')
            if not launched.exists():
                absent = not root.exists() and not control.exists()
                if not absent:
                    errors.append({'path': str(root), 'error': 'undispatched_case_acquired_output'})
                roots.append({'label': case['label'], 'never_dispatched': absent})
                continue
            evidence(launched)
            evidence(root / 'intent.json')
            terminal = evidence(control / 'exit.json')
            for name in ('supervisor.json', 'child.json'):
                identity = evidence(control / name)
                if identity:
                    groups.add(identity['identity']['pid'])
            native = root / 'case/native'
            evidence(native / 'process.json')
            evidence(native / 'worker_identity.json')
            evidence(native / 'worker_execution_evidence.json', required=False)
            result = evidence(native / 'result.json')
            roots.append({'label': case['label'], 'root': str(root),
                'driver_status': terminal.get('status') if terminal else None,
                'native_status': result.get('status') if result else None,
                'task_success': result.get('task_success') if result else None,
                'native_action_count': (result.get('native_action_count',
                    result.get('levels', {}).get('V3', {}).get('measurements', {}).get('actions'))
                    if result else None),
                'native_action_count_source': result.get('native_action_count_source') if result else None})

    failure = evidence(WF / 'acceptance_run/failure.json')
    evidence(WF / 'acceptance_run/intent.json')
    if not failure or failure.get('status') != 'acceptance_incomplete':
        errors.append({'path': str(WF), 'error': 'WF_abnormal_exit_changed'})
    search = WF / ('acceptance_run/development/full_workflow/H0000/cap/actors/'
        'logistics_sorting_s04__g1_dex3__r1__cap/search_native')
    native_roots = sorted(search.glob('*/seed_*/native'))
    if len(native_roots) != 2:
        errors.append({'path': str(search), 'error': 'expected_exactly_two_historical_WF_roots'})
    for native in native_roots:
        evidence(native / 'process.json')
        evidence(native / 'worker_identity.json')
        evidence(native / 'worker_execution_evidence.json', required=False)
        result = evidence(native / 'result.json')
        comparison = evidence(native.parent / 'comparison_result.json')
        terminal = evidence(native / 'supervisor_terminal_receipt.json', required=False)
        roots.append({'label': 'Claude_WF/' + native.parent.parent.name,
            'root': str(native.parent), 'native_status': result.get('status') if result else None,
            'task_success': result.get('task_success') if result else None,
            'comparison_status': comparison.get('status') if comparison else None,
            'native_action_count': (result.get('native_action_count',
                result.get('levels', {}).get('V3', {}).get('measurements', {}).get('actions'))
                if result else None),
            'native_action_count_source': result.get('native_action_count_source') if result else None,
            'durable_prefix_action_count': terminal.get('native_action_count') if terminal else None})

    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    live, members, writers, mappings, commands, denied = [], [], [], [], [], []

    def selected(target):
        target = target.removesuffix(' (deleted)')
        return any(target == prefix or target.startswith(prefix + '/') for prefix in prefixes)

    for proc in Path('/proc').glob('[0-9]*'):
        try:
            fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
            actual = {'pid': int(proc.name), 'boot_id': boot, 'start_ticks': int(fields[19])}
            if fields[0] not in ('Z', 'X'):
                if json.dumps(actual, sort_keys=True) in identities:
                    live.append(actual)
                if int(fields[2]) in groups:
                    members.append({'pid': actual['pid'], 'group': int(fields[2])})
                args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
                if actual['pid'] != os.getpid() and any(selected(arg) for arg in args):
                    commands.append({'pid': actual['pid'], 'reason': 'selected_boundary_in_process_arguments'})
            for fd in (proc / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                    if selected(target):
                        flags = next(row.split()[1] for row in (proc / 'fdinfo' / fd.name).read_text().splitlines()
                                     if row.startswith('flags:'))
                        if int(flags, 8) & os.O_ACCMODE:
                            writers.append({'pid': actual['pid'], 'fd': fd.name, 'target': target})
                except (FileNotFoundError, ProcessLookupError):
                    pass
            for line in (proc / 'maps').read_text().splitlines():
                parts = line.split(None, 5)
                if len(parts) == 6 and 'w' in parts[1] and selected(parts[5]):
                    mappings.append({'pid': actual['pid'], 'mapping': line})
        except (FileNotFoundError, ProcessLookupError):
            pass
        except PermissionError as exc:
            try:
                arguments = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            except (OSError, ProcessLookupError):
                arguments = []
            try:
                cwd = os.readlink(proc / 'cwd')
            except (OSError, ProcessLookupError):
                cwd = None
            denied.append({'error': str(exc), 'pid': int(proc.name),
                'command': arguments, 'cwd': cwd,
                'registered_owner': any(row['pid'] == int(proc.name) for row in identities.values()),
                'selected_path_in_arguments_or_cwd': any(selected(arg) for arg in arguments)
                    or bool(cwd and selected(cwd))})
    relevant_denials = [row for row in denied if row['registered_owner']
                       or row['selected_path_in_arguments_or_cwd'] or not row['command']]
    quiet = not any((missing, errors, live, members, writers, mappings, commands, relevant_denials))
    return {'schema': 'fede.functional_alignment.prior_boundaries_readonly.v1',
        'observed_unix': time.time(), 'status': 'quiescent_registered_boundaries' if quiet else 'requires_review',
        'references': references, 'registered_identities': list(identities.values()),
        'owned_process_groups': sorted(groups), 'selected_prefixes': sorted(prefixes),
        'historical_roots': roots, 'missing_required_evidence': missing, 'evidence_errors': errors,
        'live_registered_identities': live, 'live_group_members': members,
        'selected_write_fds': writers, 'selected_writable_mappings': mappings,
        'selected_process_arguments': commands, 'proc_permission_denials': denied,
        'writer_audit_complete_for_all_host_processes': not bool(denied),
        'writer_audit_limitations': 'Unrelated processes with inaccessible descriptors are recorded; '
            'this inventory establishes closure of registered task owners, not absence of every possible host writer.',
        'functional_success_claimed': False, 'historical_native_sourcegates_reexecuted': False,
        'old_roots_replayed': False, 'native_model_or_GPU_calls': 0,
        'dispatch_authorized_by_this_inventory': False}


if __name__ == '__main__':
    result = inspect()
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(0 if result['status'] == 'quiescent_registered_boundaries' else 2)
