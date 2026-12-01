"""Failed search preserves full scene access without copying meshes per candidate."""
import copy
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal import logistics_motion, logistics_planning_scene, logistics_planning_models
from fede.eal.offline_cap import SortingDataEngineAPI
from fede.eal.logistics_providers import upstream


def test_eighty_failed_candidates_share_one_readable_hash_bound_scene(tmp_path, monkeypatch):
    upstream()
    from cap_harness.providers.http import HttpProviderClient
    source = tmp_path / 'robot.xml'
    source.write_text('<source/>')
    monkeypatch.setitem(logistics_planning_models.SOURCES, 'pal_tiago_dual', source)
    monkeypatch.setattr(logistics_planning_models, 'provider_revision', lambda: 'frozen_test_provider')
    context = {'base': np.eye(4).tolist(), 'joint_positions': {'left_0': .1},
        'attachments': [], 'information_channel': 'world_fact', 'source': 'CPU geometry fixture',
        'scene': [{'name': 'large_mesh', 'vertices': [[i / 1000, 0., 0.] for i in range(4000)],
                   'faces': [[0, 1, 2]]}]}
    context['scene_hash'] = logistics_planning_models.digest(
        {key: context[key] for key in ('scene', 'attachments')})
    monkeypatch.setattr(logistics_planning_scene, 'capture', lambda _: copy.deepcopy(context))
    planner_requests = []
    def fail(self, path, payload):
        planner_requests.append(payload)
        return {'ok': False, 'error': {'type': 'no_solution', 'message': 'CPU no result'}}
    monkeypatch.setattr(HttpProviderClient, 'post_json', fail)
    api = object.__new__(SortingDataEngineAPI)
    api._knowledge = {'robot_profile': {'id': 'pal_tiago_dual', 'joint_groups': {'left_arm': ['left_0']}},
        'action_contract': {'duration': {'quantum_seconds': .004, 'maximum_seconds': 1.}}}
    api._output, api.access, api.calls = tmp_path, [], []
    api._backend = SimpleNamespace(native=SimpleNamespace(time=0.))
    skills = SimpleNamespace(owner=api, _names=lambda _: ['left_0'],
        _validate_joints=lambda _, q: np.asarray(q))
    results = [logistics_motion.plan(skills, {'left': [.2]}, {}) for _ in range(80)]
    assert len(planner_requests) == 80
    assert all(request['scene'] == context['scene'] for request in planner_requests)
    assert all(request['scene_hash'] == context['scene_hash'] for request in planner_requests)
    assert all(result['error']['type'] == 'no_solution' for result in results)
    assert len(json.dumps(results)) < 200000
    assert all('scene' not in r['diagnostics']['planning_context'] for r in results)
    artifacts = list((tmp_path / 'planning_contexts').glob('*.json'))
    assert len(artifacts) == 1
    ref = results[0]['diagnostics']['planning_context']['scene_ref']
    assert ref['artifact_sha256'] == 'sha256:' + hashlib.sha256(artifacts[0].read_bytes()).hexdigest()
    readback = api.knowledge(ref['knowledge_key'])[ref['knowledge_selector']]
    assert readback['scene'] == context['scene']
    assert json.loads(artifacts[0].read_text())['scene'] == context['scene']
    readback['scene'][0]['vertices'][0][0] = 999
    assert api.knowledge(ref['knowledge_key'])[ref['knowledge_selector']]['scene'] == context['scene']
    # Base/joint readback stays current even when collision geometry is shared.
    context['base'][0][3] = .5
    next_result = logistics_motion.plan(skills, {'left': [.2]}, {})
    assert next_result['diagnostics']['planning_context']['base'][0][3] == .5
    assert len(list((tmp_path / 'planning_contexts').glob('*.json'))) == 1
    old_hash = context['scene_hash']
    context['scene'][0]['vertices'][0][0] = .123
    context['scene_hash'] = logistics_planning_models.digest(
        {key: context[key] for key in ('scene', 'attachments')})
    changed = logistics_motion.plan(skills, {'left': [.2]}, {})
    changed_ref = changed['diagnostics']['planning_context']['scene_ref']
    assert changed_ref['scene_hash'] != old_hash
    assert len(list((tmp_path / 'planning_contexts').glob('*.json'))) == 2
    assert len(api.knowledge(ref['knowledge_key'])) == 2
    assert api.knowledge(ref['knowledge_key'])[old_hash]['scene'][0]['vertices'][0][0] == 0.
    assert api.knowledge(changed_ref['knowledge_key'])[changed_ref['knowledge_selector']]['scene'] == context['scene']


def test_failed_planning_context_rejects_mismatched_geometry_before_publication(tmp_path):
    owner = SimpleNamespace(_output=tmp_path, _knowledge={})
    context = {'scene': [], 'attachments': [], 'scene_hash': 'sha256:' + '0' * 64}
    with pytest.raises(ValueError, match='differs from its scene hash'):
        logistics_motion._failed_planning_context(SimpleNamespace(owner=owner), context)
    assert not (tmp_path / 'planning_contexts').exists()
