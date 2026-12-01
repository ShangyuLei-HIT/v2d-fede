"""Require actual SDK phase and physical-root coverage in acceptance timing."""
from collections import defaultdict
import json
from pathlib import Path


def verify_timing_coverage(reader, event_refs, bundles, *, outer_directories=()):
    from fede.rsi.round_archive import native_fields
    expected = {}
    for bundle in bundles:
        root = bundle['root']
        actions = native_fields(bundle['native'])['native_action_count']
        identity = root['physical_episode_id']
        native = reader.path(root['native_result_ref']).parent
        expected[identity] = {'directory':native/'timing','actions':actions}
    allowed = {value['directory'] for value in expected.values()} | {Path(path).resolve() for path in outer_directories}
    found = defaultdict(list)
    for ref in event_refs:
        path = reader.path(ref)
        if path.parent not in allowed:
            raise ValueError('timing includes an unrelated or qualification evidence recorder: ' + str(path))
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        starts = [row for row in rows if row.get('event_type') == 'recorder_start']
        closes = [row for row in rows if row.get('event_type') == 'recorder_close']
        if len(starts) != 1 or len(closes) != 1 or starts[0]['recorder_id'] != closes[0]['recorder_id']:
            raise ValueError('timing requires a complete source recorder, not an outer span or live prefix')
        start = starts[0]
        identity = start.get('context', {}).get('physical_episode_id')
        if identity not in expected or path.parent != expected[identity]['directory']:
            # Outer campaign timing can add orchestration cost, never SDK proof.
            if path.parent not in {Path(value).resolve() for value in outer_directories}:
                raise ValueError('SDK timing recorder root differs from its actual native outcome')
            continue
        stages = defaultdict(int)
        cumulative = {}
        for row in rows:
            if row.get('recorder_id') != start['recorder_id'] or row.get('process_id') != start['process_id']:
                raise ValueError('timing recorder changed process or recorder identity')
            if row.get('event_type') == 'span_end':
                stages[row['stage']] += 1
            for aggregate in row.get('aggregates', []):
                count = aggregate.get('count')
                if type(count) is not int or count < 0:
                    raise ValueError('timing aggregate has invalid native phase counts')
                if row.get('snapshot_mode') == 'delta':
                    stages[aggregate['stage']] += count
                else:
                    key = aggregate.get('aggregation_id', aggregate['stage'])
                    cumulative[key] = (aggregate['stage'], count)
        for stage, count in cumulative.values():
            stages[stage] += count
        found[identity].append(stages)
    for identity, value in expected.items():
        # Its real startup/closing cost may be counted, while an audited
        # zero-action rejection never supplies physical-step coverage.
        if value['actions'] == 0:
            continue
        if not any(stages['native.physics.step'] >= value['actions']
                   and any(stages[name] > 0 for name in ('native.state.boundary',
                       'native.state.observation', 'native.state.evaluation_readback', 'native.state.objects_and_contacts'))
                   and any(count > 0 for stage,count in stages.items() if stage.startswith('native.recording.'))
                   and stages['native.finalization.archive'] > 0
                   for stages in found[identity]):
            raise ValueError('timing lacks actual SDK physics/readback/recording/archive coverage for ' + identity)
    physical = sorted(identity for identity,value in expected.items() if value['actions'] > 0)
    if not physical:
        raise ValueError('timing has no actual physical roots to cover')
    return {'covered_physical_roots':physical,'source_recorder_files':len(event_refs),
            'zero_action_rejection_roots':sorted(identity for identity,value in expected.items() if value['actions'] == 0)}
