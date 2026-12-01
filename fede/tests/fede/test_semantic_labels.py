"""Synthetic approval/join fixtures; physical pilot consumption is separate."""
from __future__ import annotations

import copy
import hashlib
import json

import numpy as np
import pytest

from fede.annotations import digest
from fede.export import semantic_labels


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False))


def sha(path):
    return 'sha256:' + hashlib.sha256(path.read_bytes()).hexdigest()


class Parent:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return copy.deepcopy(self.rows[index])

    def batch(self, indices):
        return {'action': np.stack([self.rows[i]['action'] for i in indices]),
            'proprio_position': np.stack([self.rows[i]['observation']['proprio_position'] for i in indices])}

    def load_rgb(self, index):
        return np.zeros((2, 3, 3), dtype=np.uint8)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    source, parent_root = tmp_path / 'native', tmp_path / 'parent'
    write(source / 'result.json', {'physical_episode_id': 'root'})
    action_path = source / 'native_stream/actions.jsonl'
    action_path.parent.mkdir()
    action_path.write_text(''.join(json.dumps({'requested_env_action': [.1] * 16,
        'accepted_env_action': [.1] * 16}) + '\n' for _ in range(2)))
    rows = [{'episode_id': 'root', 'start_env_tick': i, 'end_env_tick': i + 1,
        'pre_sample_id': f's{i}', 'post_sample_id': f's{i+1}', 'action': np.full(16, .1),
        'requested_action': np.full(16, .1), 'observation': {'proprio_position': np.full(18, i),
            'proprio_velocity': np.zeros(18), 'rgb': None}, 'labels': {'imitation_mask': i == 0}}
        for i in range(2)]
    parent = Parent(rows)
    card = {'dataset_hash': digest('synthetic-parent'), 'view': 'online_runtime',
        'shards': [{'source_attempt': str(source), 'source': {'result_sha256': sha(source / 'result.json')}}]}
    card_path = parent_root / 'dataset_manifest.json'
    write(card_path, card)
    monkeypatch.setattr(semantic_labels, '_base', lambda path, backend: (parent, card, card_path))
    refs = tmp_path / 'refs.json'
    write(refs, {'refs': {}})
    text = {'text': 'teacher posthoc explanation; never an observation', 'claim_type': 'derived'}
    candidate = {'schema': 'fede.semantic.annotation_candidate.v1', 'case_id': 'case',
        'annotator': {'reviewer_id': 'generator'}, 'source_refs_manifest_sha256': sha(refs),
        'source_root': str(source), 'native_action_count': 2, 'start_tick': 0, 'end_tick': 2,
        'physical_episode_id': 'root', 'tick_domain': 'environment_action_edge',
        'segments': [{'start_tick': 0, 'end_tick': 2, 'pre_sample_id': 's0', 'post_sample_id': 's2',
            'task_stage': 'approach', 'subgoal': 'recorded approach'}],
        'task_intent': text, 'robot_observable_descriptions': [], 'teacher_explanation': text,
        'executed_correction_description': text, 'uncertainty_and_missing_evidence': text,
        'optional_hypothesis': {'text': 'unknown cause', 'claim_type': 'unknown'}, 'key_failure': {},
        'recovery_chain': [], 'final_outcome': 'first_success', 'task_success': True,
        'unfinished_subgoals': [], 'stop_description': text, 'label_generated_at': 'after-original-episode'}
    candidate['annotation_revision'] = digest(candidate)
    candidate_path = tmp_path / 'candidate.json'
    write(candidate_path, candidate)
    sampling = tmp_path / 'sampling.json'
    write(sampling, {'roots': [{'case_id': 'case', 'path': str(candidate_path), 'sha256': sha(candidate_path)}]})
    review = tmp_path / 'review.json'
    approval = {'case_id': 'case', 'candidate_sha256': sha(candidate_path),
        'annotation_revision': candidate['annotation_revision'], 'verdict': semantic_labels.ACCEPTED,
        'unsupported_causal_claims': False, **{name: True for name in (
            'entities_consistent', 'native_predicates_and_final_outcome_consistent',
            'recovery_lineage_valid', 'robot_teacher_hypothesis_separation', 'temporal_and_alignment',
            'visual_quality_flags_reviewed')}}
    write(review, {'schema': 'fede.semantic.independent_review.v1', 'reviewer_id': 'independent-fixture-reviewer',
        'generator_self_checks_cannot_approve': True, 'source_manifest_sha256': sha(sampling),
        'source_refs_manifest_sha256': sha(refs), 'candidate_reviews': [approval]})
    return {'sampling_manifest': sampling, 'review_receipt': review, 'source_refs': refs,
        'parents': {'case': {'backend': 'aspire', 'root': parent_root}},
        'expected_review_sha256': sha(review)}, candidate_path, parent


def test_language_parquet_joins_native_samples_without_becoming_input(prepared, tmp_path):
    kwargs, _candidate, parent = prepared
    output = tmp_path / 'reviewed'
    manifest = semantic_labels.export_reviewed_labels(**kwargs, output=output)
    dataset = semantic_labels.ReviewedSemanticDataset(output)
    assert len(dataset) == 2 and manifest['rows'] == 2
    assert dataset[0]['labels']['semantic']['teacher_explanation']['text'].startswith('teacher posthoc')
    assert 'teacher posthoc' not in str(dataset[0]['observation'])
    assert dataset[0]['labels']['imitation_mask'] is True and dataset[1]['labels']['imitation_mask'] is False
    np.testing.assert_array_equal(dataset[1]['action'], parent[1]['action'])
    np.testing.assert_array_equal(dataset[1]['observation']['proprio_position'], parent[1]['observation']['proprio_position'])
    assert dataset.batch([0, 1])['action'].shape == (2, 16)
    assert len(dataset.batch([0, 1])['label_semantics']) == 2
    shard = output / manifest['sources'][0]['labels']
    with shard.open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError, match='artifact changed'):
        semantic_labels.ReviewedSemanticDataset(output)


@pytest.mark.parametrize('change', ['self_review', 'rejected', 'candidate_bytes', 'shifted_boundary'])
def test_unapproved_or_shifted_language_does_not_publish(prepared, tmp_path, change):
    kwargs, candidate_path, _parent = prepared
    review = json.loads(kwargs['review_receipt'].read_text())
    if change == 'self_review':
        review['reviewer_id'] = 'generator'
    elif change == 'rejected':
        review['candidate_reviews'][0]['verdict'] = 'rejected'
    elif change == 'candidate_bytes':
        with candidate_path.open('a') as stream:
            stream.write(' ')
    else:
        candidate = json.loads(candidate_path.read_text())
        candidate['segments'][0]['post_sample_id'] = 'wrong-sample'
        candidate.pop('annotation_revision')
        candidate['annotation_revision'] = digest(candidate)
        write(candidate_path, candidate)
        sampling = json.loads(kwargs['sampling_manifest'].read_text())
        sampling['roots'][0]['sha256'] = sha(candidate_path)
        write(kwargs['sampling_manifest'], sampling)
        review['source_manifest_sha256'] = sha(kwargs['sampling_manifest'])
        review['candidate_reviews'][0].update(candidate_sha256=sha(candidate_path),
            annotation_revision=candidate['annotation_revision'])
    write(kwargs['review_receipt'], review)
    kwargs['expected_review_sha256'] = sha(kwargs['review_receipt'])
    with pytest.raises(ValueError):
        semantic_labels.export_reviewed_labels(**kwargs, output=tmp_path / 'rejected')
    assert not (tmp_path / 'rejected').exists()
