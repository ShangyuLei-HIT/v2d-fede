"""Dataset catalog lineage; annotations and privileged identities stay offline.

Existing sealed producers are never rewritten. A catalog binds their hashes and
declares connected groups before any consumer assigns train/validation/test.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from fede.annotations import digest
from fede.rsi.program import write_new


def connected_groups(records, *, requested_splits=None):
    records = list(records)
    keys = [record['key'] for record in records]
    if len(set(keys)) != len(keys):
        raise ValueError('duplicate catalog shard identity')
    parent, token_owner = list(range(len(records))), {}

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, row in enumerate(records):
        tokens = [('family', row.get('scene_asset_family') or 'aspire:' + str(row.get('task') or 'unknown'))]
        for field in ('physical_episode_id', 'root_physical_episode_id', 'initial_state_hash', 'near_duplicate_group'):
            if row.get(field):
                # Own physical id and lineage-root id share a namespace.
                tokens.append(('physical_root' if field.endswith('physical_episode_id') else field, row[field]))
        tokens.extend(('checkpoint_file', value) for value in row.get('checkpoint_paths', []) if value)
        tokens.extend(('checkpoint_sha256', value.removeprefix('sha256:'))
                      for value in row.get('checkpoint_hashes', []) if value)
        for token in tokens:
            if token in token_owner:
                parent[find(index)] = find(token_owner[token])
            else:
                token_owner[token] = index
    groups = {}
    for index, row in enumerate(records):
        groups.setdefault(find(index), []).append(row['key'])
    requested_splits = requested_splits or {}
    if set(requested_splits) - set(keys):
        raise ValueError('split assignment refers to an unknown shard')
    assignments = []
    for index, row in enumerate(records):
        members = sorted(groups[find(index)])
        splits = {requested_splits[key] for key in members if key in requested_splits}
        if len(splits) > 1 or splits - {'train', 'validation', 'test'}:
            raise ValueError('connected physical/checkpoint/near-duplicate/asset-family group crosses splits')
        assignments.append({**row, 'connected_group': digest(members), 'split': next(iter(splits)) if splits else None})
    return assignments


def _sha(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return 'sha256:' + checksum.hexdigest()


def build_aspire_catalog(dataset_roots, output, *, requested_splits=None):
    from fede.export.aspire import AspireDataset

    rows, cards = [], []
    for directory in dataset_roots:
        directory = Path(directory).resolve()
        data = AspireDataset(directory)  # Validate every immutable shard/media hash.
        card = data.manifest
        cards.append({'dataset_root': str(directory), 'dataset_hash': card['dataset_hash'],
                      'dataset_manifest_sha256': _sha(directory / 'dataset_manifest.json')})
        for shard in card['shards']:
            attempt = Path(shard['source_attempt'])
            result_path = attempt / 'result.json'
            if _sha(result_path) != shard['source']['result_sha256']:
                raise ValueError('catalog source result differs from sealed dataset provenance')
            result = json.loads(result_path.read_text())
            paths = [str(Path(result[key]).resolve()) for key in ('checkpoint_path', 'resume_from') if result.get(key)]
            artifact_path = attempt / 'artifact_manifest.json'
            if _sha(artifact_path) != shard['source']['artifact_manifest_sha256']:
                raise ValueError('catalog source artifact inventory differs from dataset provenance')
            artifact = json.loads(artifact_path.read_text())
            artifact_hashes = {str((attempt / row['path']).resolve()): row['sha256']
                               for row in artifact['files']}
            checkpoint_hashes = [artifact_hashes[path] for path in paths if path in artifact_hashes]
            if result.get('resume_checkpoint_sha256'):
                checkpoint_hashes.append(result['resume_checkpoint_sha256'])
            rows.append({'key': digest({'dataset': card['dataset_hash'], 'shard': shard['path']}),
                'dataset_hash': card['dataset_hash'], 'shard': shard['path'], 'source_attempt': str(attempt),
                'source_result_sha256': _sha(result_path), 'physical_episode_id': result.get('physical_episode_id'),
                'root_physical_episode_id': result.get('root_physical_episode_id'),
                'initial_state_hash': result.get('initial_state_hash'), 'task': result.get('task'),
                'scene_asset_family': result.get('scene_asset_family') or 'aspire:' + str(result.get('task') or 'unknown'),
                'family_source': 'explicit native metadata' if result.get('scene_asset_family') else 'conservative same-task template family',
                'checkpoint_paths': paths, 'checkpoint_hashes': checkpoint_hashes,
                'execution_role': result.get('execution_role'),
                'program_hash': result.get('program_hash'), 'rows': shard['rows']})
    assignments = connected_groups(rows, requested_splits=requested_splits)
    value = {'schema': 'fede.aspire.dataset_lineage_catalog.v1', 'datasets': cards, 'shards': assignments,
        'connected_group_count': len({row['connected_group'] for row in assignments}),
        'split_assignment': 'unassigned' if not requested_splits else 'explicit connected-component assignment',
        'group_policy': ['physical_root', 'checkpoint_lineage', 'exact_initial_state_duplicate', 'scene_asset_family'],
        'missing_asset_family_policy': 'conservatively group the complete declared task template family',
        'generalization_scope': 'new initial states only; no unseen asset/task/program claim',
        'catalog_is_online_input': False, 'existing_datasets_modified': False}
    value['catalog_hash'] = digest(value)
    write_new(Path(output), value)
    return value
