"""Reviewed language labels joined to immutable native dataset transitions.

Numeric controls, robot observations and masks remain in their parent shards.
This revision adds only Parquet labels after a different reviewer has approved
the exact candidate bytes. Posthoc language is never an online observation.
"""
from __future__ import annotations

import copy
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np

from fede.annotations import digest
from fede.rsi.program import write_new

SCHEMA = 'fede.semantic.label_dataset.v1'
ACCEPTED = 'accepted_for_posthoc_label_sidecar'


def _read(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return 'sha256:' + value.hexdigest()


def _identity(value):
    return digest({key: item for key, item in value.items() if key != 'annotation_revision'})


def _base(path, backend):
    if backend == 'aspire':
        from fede.export.aspire import AspireDataset
        data = AspireDataset(path)
        if data.manifest['view'] != 'online_runtime':
            raise ValueError('reviewed default view requires robot-only parent observations')
        return data, data.manifest, Path(path) / 'dataset_manifest.json'
    if backend == 'eal':
        from fede.export.continuous import ContinuousDataset
        data = ContinuousDataset(path)
        if data.card['view'] == 'offline_teacher':
            raise ValueError('reviewed default view requires robot-only parent observations')
        return data, data.card, Path(path) / 'dataset_card.json'
    raise ValueError('semantic labels require a declared native parent backend')


def _transition(row, backend):
    if backend == 'aspire':
        return (row['episode_id'], row['start_env_tick'], row['end_env_tick'], row['pre_sample_id'],
                row['post_sample_id'], float(row['labels']['imitation_mask']))
    return (row['physical_episode_id'], row['start_tick'], row['end_tick'], row['pre_sample_id'],
            row['post_sample_id'], float(row['imitation_mask']))


def _validate_review(candidate, item, approval, review):
    fields = ('entities_consistent', 'native_predicates_and_final_outcome_consistent',
              'recovery_lineage_valid', 'robot_teacher_hypothesis_separation', 'temporal_and_alignment',
              'visual_quality_flags_reviewed')
    if (approval.get('verdict') != ACCEPTED or any(approval.get(key) is not True for key in fields)
            or approval.get('unsupported_causal_claims') is not False):
        raise ValueError('candidate lacks independent posthoc-label approval')
    if (approval.get('candidate_sha256') != item['sha256']
            or approval.get('annotation_revision') != candidate['annotation_revision']
            or candidate['annotation_revision'] != _identity(candidate)):
        raise ValueError('review did not approve these exact candidate bytes')
    if (not review.get('reviewer_id') or review['reviewer_id'] == candidate['annotator']['reviewer_id']
            or review.get('generator_self_checks_cannot_approve') is not True):
        raise ValueError('generator self-checks cannot substitute for independent review')


def export_reviewed_labels(sampling_manifest, review_receipt, source_refs, parents, output, *, expected_review_sha256):
    """Publish one immutable derived revision, keeping old datasets untouched.

    ``parents`` maps each approved case id to ``{'backend': ..., 'root': ...}``.
    The expected review hash must come from the independent reviewer/coordinator.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    sampling_manifest, review_receipt, source_refs = map(Path, (sampling_manifest, review_receipt, source_refs))
    sampling, review, evidence = map(_read, (sampling_manifest, review_receipt, source_refs))
    if (review.get('schema') != 'fede.semantic.independent_review.v1'
            or _sha(review_receipt) != expected_review_sha256
            or review.get('source_manifest_sha256') != _sha(sampling_manifest)
            or review.get('source_refs_manifest_sha256') != _sha(source_refs)):
        raise ValueError('independent review/sampling/source-reference binding mismatch')
    if set(parents) != {item['case_id'] for item in sampling['roots']}:
        raise ValueError('every approved pilot case requires its explicit parent dataset')
    hashes = {}
    for reference in evidence['refs'].values():
        path = Path(reference['path']).resolve()
        if path not in hashes:
            hashes[path] = _sha(path)
        if hashes[path] != reference['sha256']:
            raise ValueError('reviewed source evidence changed')
    approvals = {entry['case_id']: entry for entry in review['candidate_reviews']}
    prepared = []
    for item in sampling['roots']:
        candidate_path = Path(item['path'])
        candidate = _read(candidate_path)
        if (candidate.get('schema') != 'fede.semantic.annotation_candidate.v1'
                or _sha(candidate_path) != item['sha256']
                or candidate.get('source_refs_manifest_sha256') != _sha(source_refs)):
            raise ValueError('candidate/source-reference bytes differ from approval')
        _validate_review(candidate, item, approvals.get(item['case_id'], {}), review)
        backend = parents[item['case_id']]['backend']
        parent_root = Path(parents[item['case_id']]['root']).resolve()
        base, card, card_path = _base(parent_root, backend)
        if len(base) != candidate['native_action_count']:
            raise ValueError('parent transition count differs from reviewed trajectory')
        if backend == 'aspire':
            sources = {str(Path(shard['source_attempt']).resolve()) for shard in card['shards']}
            if sources != {str(Path(candidate['source_root']).resolve())}:
                raise ValueError('parent dataset and reviewed candidate reference different native attempts')
            raw_sha = _sha(Path(candidate['source_root']) / 'result.json')
            if any(shard['source']['result_sha256'] != raw_sha for shard in card['shards']):
                raise ValueError('parent dataset native result differs from reviewed evidence')
            raw_actions = [json.loads(line) for line in (Path(candidate['source_root']) /
                'native_stream/actions.jsonl').read_text().splitlines() if line]
            applied_field = None
        else:
            from fede.export.continuous import load_eal_attempt
            raw_results = list(Path(candidate['source_root']).glob('bundle/**/execution_result.json'))
            if len(raw_results) != 1:
                raise ValueError('EAL candidate must bind one sealed native attempt')
            raw_record = load_eal_attempt(raw_results[0].parent)
            inventory = [entry for entry in card['inventory'] if entry.get('shard')]
            if (len(inventory) != 1
                    or inventory[0]['source_receipt_hash'] != raw_record['source_receipt_hash']):
                raise ValueError('EAL parent dataset comes from different native evidence')
            raw_actions = raw_record['actions']
            applied_field = raw_record['action_schema']['applied_field']
        if len(raw_actions) != len(base):
            raise ValueError('native action evidence differs from parent count')
        segments = candidate['segments']
        if (not segments or segments[0]['start_tick'] != candidate['start_tick']
                or segments[-1]['end_tick'] != candidate['end_tick']
                or any(a['end_tick'] != b['start_tick'] for a, b in pairwise(segments))):
            raise ValueError('reviewed semantic stages contain a gap or overlap')
        rows, stage_index, previous = [], 0, candidate['start_tick']
        for index in range(len(base)):
            row = base[index]
            raw_action = raw_actions[index]
            if backend == 'aspire':
                controls_match = np.array_equal(row['action'], raw_action['accepted_env_action']) and np.array_equal(
                    row['requested_action'], raw_action['requested_env_action'])
            else:
                controls_match = np.array_equal(row['action_applied'], raw_action['applied'][applied_field]) and np.array_equal(
                    row['action_requested'], raw_action['requested'][applied_field])
            if not controls_match:
                raise ValueError('parent controls differ from reviewed native command evidence')
            physical, start, end, pre_id, post_id, mask = _transition(row, backend)
            if physical != candidate['physical_episode_id'] or start != previous or not start < end:
                raise ValueError('native trajectory/tick join is shifted or crosses roots')
            previous = end
            while stage_index < len(segments) and start >= segments[stage_index]['end_tick']:
                stage_index += 1
            if stage_index == len(segments):
                raise ValueError('native action has no reviewed semantic stage')
            stage = segments[stage_index]
            if not stage['start_tick'] <= start < end <= stage['end_tick']:
                raise ValueError('native action crosses a reviewed semantic stage boundary')
            if ((start == stage['start_tick'] and pre_id != stage['pre_sample_id'])
                    or (end == stage['end_tick'] and post_id != stage['post_sample_id'])):
                raise ValueError('reviewed pre/post samples differ from native transitions')
            semantic = {'stage': stage, 'task_intent': candidate['task_intent'],
                'robot_observable_descriptions': candidate['robot_observable_descriptions'],
                'teacher_explanation': candidate['teacher_explanation'],
                'executed_correction_description': candidate['executed_correction_description'],
                'uncertainty_and_missing_evidence': candidate['uncertainty_and_missing_evidence'],
                'optional_hypothesis': candidate['optional_hypothesis'], 'key_failure': candidate['key_failure'],
                'recovery_chain': candidate['recovery_chain'], 'final_outcome': candidate['final_outcome'],
                'task_success': candidate['task_success'], 'unfinished_subgoals': candidate['unfinished_subgoals'],
                'stop_description': candidate['stop_description'], 'candidate_annotation_revision': candidate['annotation_revision'],
                'source_refs_manifest_sha256': _sha(source_refs), 'independent_review_sha256': expected_review_sha256,
                'label_generated_at': candidate['label_generated_at'], 'independent_reviewed_at': review.get('reviewed_at'),
                'online_input_eligible': False, 'language_available_during_original_control': False,
                'available_at_tick_interpretation': 'latest contributing evidence boundary only; language was generated posthoc'}
            rows.append({'parent_dataset_hash': card['dataset_hash'], 'case_id': item['case_id'],
                'parent_transition_index': index, 'physical_episode_id': physical, 'start_tick': start, 'end_tick': end,
                'tick_domain': candidate['tick_domain'], 'pre_sample_id': pre_id, 'post_sample_id': post_id,
                'task_stage': stage['task_stage'], 'subgoal': stage['subgoal'],
                'teacher_explanation': candidate['teacher_explanation']['text'],
                'executed_correction_description': candidate['executed_correction_description']['text'],
                'semantic_label_json': json.dumps(semantic, ensure_ascii=False, sort_keys=True, allow_nan=False),
                'parent_imitation_mask': mask})
        if previous != candidate['end_tick']:
            raise ValueError('parent transition terminal tick differs from reviewed annotation')
        reviewed = {**candidate, 'schema': 'fede.semantic.annotation_reviewed.v1',
            'parent_annotation_revision': candidate['annotation_revision'], 'parent_annotation_sha256': item['sha256'],
            'candidate_annotation_revision': candidate['annotation_revision'],
            'independent_review': {'status': ACCEPTED, 'receipt_sha256': expected_review_sha256,
                'reviewer_id': review['reviewer_id'], 'reviewer_kind': review.get('reviewer_kind'),
                'model_id': review.get('model_id'), 'reviewed_at': review.get('reviewed_at'),
                'acceptance_scope': review.get('acceptance_scope')},
            'availability_contract': {'language_available_during_original_control': False,
                'original_control_available_at_tick': None, 'online_input_eligible': False,
                'candidate_available_at_tick': 'latest contributing source evidence boundary; not delivery of language'}}
        reviewed.pop('annotation_revision')
        reviewed['annotation_revision'] = digest(reviewed)
        prepared.append((item['case_id'], backend, parent_root, card, card_path, reviewed, rows))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'schema': SCHEMA, 'sources': [], 'files': {}, 'rows': 0,
        'independent_review_sha256': expected_review_sha256, 'source_refs_sha256': _sha(source_refs),
        'source_refs_path': str(source_refs.resolve()), 'review_receipt_path': str(review_receipt.resolve()),
        'parent_sampling_manifest_sha256': _sha(sampling_manifest),
        'materialization': 'new Parquet labels with immutable parent data/media references',
        'online_inputs': 'exact parent robot-only observations; no language, world facts or future descriptions added',
        'action_contracts': 'inherited per parent; different control/tick/unit schemas are not concatenated',
        'split_policy': 'inherits parent connected lineage groups; use the ASPIRE lineage catalog; no new split assignment',
        'acceptance_scope': review.get('acceptance_scope'), 'parent_datasets_modified': False,
        'new_physical_actions': 0, 'producer_source_sha256': _sha(Path(__file__))}
    for case_id, backend, parent_root, card, card_path, reviewed, rows in prepared:
        annotation_ref = f"annotations/{case_id}/{reviewed['annotation_revision'][7:]}.json"
        write_new(output / annotation_ref, reviewed)
        relative = f'labels/{case_id}.parquet'
        (output / 'labels').mkdir(exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), output / relative, compression='zstd')
        for name in (relative, annotation_ref):
            manifest['files'][name] = _sha(output / name)
        manifest['sources'].append({'case_id': case_id, 'backend': backend, 'root': str(parent_root),
            'parent_dataset_hash': card['dataset_hash'], 'parent_card_sha256': _sha(card_path),
            'rows': len(rows), 'labels': relative, 'annotation': annotation_ref,
            'reviewed_annotation_revision': reviewed['annotation_revision'],
            'physical_episode_id': reviewed['physical_episode_id']})
        manifest['rows'] += len(rows)
    manifest['dataset_hash'] = digest(manifest)
    write_new(output / 'semantic_dataset_manifest.json', manifest)
    return manifest


class ReviewedSemanticDataset:
    """Join approved Parquet language labels without extending model inputs."""
    def __init__(self, root):
        import pyarrow.parquet as pq

        self.root = Path(root).resolve()
        self.manifest = _read(self.root / 'semantic_dataset_manifest.json')
        if (self.manifest.get('schema') != SCHEMA or self.manifest['dataset_hash'] != digest(
                {key: value for key, value in self.manifest.items() if key != 'dataset_hash'})):
            raise ValueError('semantic dataset manifest changed')
        if (_sha(self.manifest['review_receipt_path']) != self.manifest['independent_review_sha256']
                or _sha(self.manifest['source_refs_path']) != self.manifest['source_refs_sha256']):
            raise ValueError('semantic independent review/source-reference bytes changed')
        for relative, expected in self.manifest['files'].items():
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root) or _sha(path) != expected:
                raise ValueError('semantic label artifact changed')
        self.sources, self.rows = [], []
        for source in self.manifest['sources']:
            base, card, card_path = _base(source['root'], source['backend'])
            if (card['dataset_hash'] != source['parent_dataset_hash']
                    or _sha(card_path) != source['parent_card_sha256']):
                raise ValueError('semantic parent dataset identity changed')
            annotation = _read(self.root / source['annotation'])
            if (annotation['annotation_revision'] != _identity(annotation)
                    or annotation['independent_review']['status'] != ACCEPTED
                    or annotation['independent_review']['receipt_sha256'] != self.manifest['independent_review_sha256']):
                raise ValueError('reviewed annotation identity changed')
            label_rows = pq.read_table(self.root / source['labels']).to_pylist()
            if len(label_rows) != len(base) or len(base) != source['rows']:
                raise ValueError('semantic label count differs from native parent')
            source_index = len(self.sources)
            self.sources.append((source, base))
            for index, label in enumerate(label_rows):
                physical, start, end, pre, post, mask = _transition(base[index], source['backend'])
                if ((label['physical_episode_id'], label['start_tick'], label['end_tick'], label['pre_sample_id'],
                     label['post_sample_id'], label['parent_imitation_mask']) != (physical, start, end, pre, post, mask)
                        or label['parent_transition_index'] != index or label['parent_dataset_hash'] != card['dataset_hash']):
                    raise ValueError('semantic labels are shifted relative to native transitions')
                self.rows.append((source_index, index, label))
        if len(self.rows) != self.manifest['rows']:
            raise ValueError('semantic dataset inventory differs')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        source_index, parent_index, label = self.rows[index]
        source, base = self.sources[source_index]
        row = copy.deepcopy(base[parent_index])
        semantic = json.loads(label['semantic_label_json'])
        semantic['reviewed_annotation_revision'] = source['reviewed_annotation_revision']
        row['labels']['semantic'] = semantic
        return row

    def load_rgb(self, index):
        source_index, parent_index, _ = self.rows[index]
        source, base = self.sources[source_index]
        image = base.load_rgb(parent_index) if source['backend'] == 'aspire' else base.image(parent_index)
        return np.asarray(image) if image is not None else None

    def batch(self, indices):
        selected = [self.rows[index] for index in indices]
        if len({row[0] for row in selected}) != 1:
            raise ValueError('batch one parent action contract at a time')
        source, base = self.sources[selected[0][0]]
        if source['backend'] == 'aspire':
            result = base.batch([row[1] for row in selected])
        else:
            rows = [base[row[1]] for row in selected]
            result = {'action': np.asarray([row['action_applied'] for row in rows]),
                'requested_action': np.asarray([row['action_requested'] for row in rows]),
                'proprio_position': np.asarray([row['observation_state'] for row in rows]),
                'imitation_mask': np.asarray([row['imitation_mask'] for row in rows])}
        result['label_semantics'] = [self[index]['labels']['semantic'] for index in indices]
        return result
