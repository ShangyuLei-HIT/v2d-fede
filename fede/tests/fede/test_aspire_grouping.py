"""Catalog grouping is separate from producer inputs and sealed shard bytes."""
from __future__ import annotations

import pytest

from fede.export.aspire_grouping import connected_groups


def test_connected_lineage_duplicate_states_and_asset_family_cannot_cross_splits():
    records = [
        {'key': 'parent', 'physical_episode_id': 'rootA', 'scene_asset_family': 'familyA', 'checkpoint_paths': ['parent.npz']},
        {'key': 'child', 'physical_episode_id': 'childA', 'root_physical_episode_id': 'rootA', 'scene_asset_family': 'other'},
        {'key': 'same-family', 'physical_episode_id': 'rootB', 'scene_asset_family': 'familyA', 'initial_state_hash': 'state1'},
        {'key': 'duplicate', 'physical_episode_id': 'rootC', 'scene_asset_family': 'familyC', 'initial_state_hash': 'state1'},
        {'key': 'checkpoint', 'physical_episode_id': 'rootD', 'scene_asset_family': 'familyD', 'checkpoint_paths': ['parent.npz']},
        {'key': 'checkpoint-alias', 'physical_episode_id': 'rootF', 'scene_asset_family': 'familyF', 'checkpoint_paths': ['alias.npz'], 'checkpoint_hashes': ['sha256:abc']},
        {'key': 'independent', 'physical_episode_id': 'rootE', 'scene_asset_family': 'familyE'},
    ]
    records[0]['checkpoint_hashes'] = ['abc']
    grouped = connected_groups(records)
    assert len({r['connected_group'] for r in grouped[:-1]}) == 1
    assert grouped[-1]['connected_group'] != grouped[0]['connected_group']
    assert all(r['split'] is None for r in grouped)
    with pytest.raises(ValueError, match='crosses splits'):
        connected_groups(records, requested_splits={'parent': 'train', 'duplicate': 'test'})
    assigned = connected_groups(records, requested_splits={'parent': 'train', 'independent': 'test'})
    assert all(r['split'] == 'train' for r in assigned[:-1]) and assigned[-1]['split'] == 'test'


def test_missing_asset_family_conservatively_groups_one_task_template():
    grouped = connected_groups([{'key': 'a', 'task': 'handover', 'physical_episode_id': 'a'},
        {'key': 'b', 'task': 'handover', 'physical_episode_id': 'b'},
        {'key': 'c', 'task': 'other', 'physical_episode_id': 'c'}])
    assert grouped[0]['connected_group'] == grouped[1]['connected_group']
    assert grouped[0]['connected_group'] != grouped[2]['connected_group']
    with pytest.raises(ValueError, match='duplicate'):
        connected_groups([{'key': 'a'}, {'key': 'a'}])
