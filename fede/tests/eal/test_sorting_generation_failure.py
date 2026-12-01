"""CPU failure accounting tests; no fixture here is native qualification proof."""
from copy import deepcopy
from types import SimpleNamespace
import json
from pathlib import Path

import pytest
from test_sorting_controller_reconstruction import source_and_backend

from fede.eal.comparison import budget_for
from fede.eal.comparison_campaign import AgentPolicyError
from fede.eal.native_budget import NativeBudgetGuard
from fede.eal.schema import sha256


def backend():
    _, adapter, _ = source_and_backend()
    adapter.native.render = True
    adapter.native._evaluation_sink = None
    original = adapter.native.evaluation_state
    def state():
        value = original()
        value['objects'] = {'parcel': {'contacts_valid': True}}
        return value
    adapter.native.evaluation_state = state
    adapter.initial_state = deepcopy(state())
    adapter.deliveries=[]
    adapter.evaluator_visibility=[]
    adapter._capture_media = lambda trace, delivered: {'sample_id':'cpu_sensor','joint_positions':[0.],
        'sim_time':adapter.native.time}
    config=json.loads(Path('configs/eal/aspire_cap_comparison_v1.json').read_text())
    adapter.episode['effective_budget']=budget_for(config,'logistics_sorting',1,100)
    return adapter


@pytest.mark.parametrize('failure',['none','program','invalid_action'])
def test_known_zero_action_has_actual_boundary_and_typed_generation_failure(failure):
    adapter=backend()
    def policy(obs):
        if failure=='program': raise AgentPolicyError('policy_program_error: generated syntax invalid')
        return None if failure=='none' else {'set_object_pose':True}
    result=adapter.run_attempt({'attempt_id':'known_zero','agent_profile':'online_runtime','policy':policy})
    assert result['status']=='invalid_vacuous' and result['execution_role']=='agent'
    assert result['generation_failure']['schema']=='fede.eal.policy_rejection.v1'
    assert result['generation_failure']['attributable_to_agent'] is True
    assert result['actions']==[] and len(result['observations'])==1 and adapter.native.time==0.
    assert result['native_execution']['executed'] is False and result['valid_for_metrics'] is False
    assert result['state_digest']==sha256(result['observations'][0]['world_fact'])
    report=result['native_budget_enforcement']
    assert report['agent_profile']=='online_runtime' and report['used']['native_commands']==report['used']['physics_ticks']==0
    assert report['unsettled_physics_ticks']==0


def test_engineering_reference_no_action_is_not_agent_generation_failure():
    adapter=backend()
    result=adapter.run_attempt({'attempt_id':'reference','agent_profile':'online_runtime',
        'reference_executor':lambda native:None,'privileged_inputs_used':['authored_controller']})
    assert result['execution_role']=='engineering_reference' and not result.get('generation_failure')
    assert result['valid_for_metrics'] is False
    assert result['native_budget_enforcement']['agent_profile']=='online_runtime'


@pytest.mark.parametrize('failure',['sensor','contact','hidden_step'])
def test_unknown_initial_evidence_never_becomes_generation_failure(failure):
    adapter=backend()
    if failure=='sensor':
        def capture(*a,**kw): raise ValueError('native RGB-D readback missing')
        adapter._capture_media=capture
    if failure=='contact':
        original=adapter.native.evaluation_state
        def invalid():
            value=original();value['objects']['parcel']['contacts_valid']=False;return value
        adapter.native.evaluation_state=invalid
    def policy(obs):
        if failure=='hidden_step': adapter.native.world.step(render=False)
        return None
    result=adapter.run_attempt({'attempt_id':'unknown','agent_profile':'online_runtime','policy':policy})
    assert result['status']=='infra_error' and not result.get('generation_failure')
    assert result['native_execution']['executed'] is False


def test_malformed_generated_action_after_physics_is_valid_failure_not_infrastructure():
    adapter=backend()
    commands=iter([{'seconds':.04,'base_velocity':[.1,0.,0.]},{'set_object_pose':True}])
    adapter.native.limits.duration=lambda value:value
    result=adapter.run_attempt({'attempt_id':'partial','agent_profile':'online_runtime','policy':lambda obs:next(commands)})
    assert result['status']=='valid' and result['task_success'] is False
    assert len(result['actions'])==4 and result['policy_failure']['kind']=='invalid_policy_action'
    assert not result.get('generation_failure') and result['valid_for_metrics'] is True


@pytest.mark.parametrize('history',['legacy_json_v1','streaming_jsonl_v2','streaming_zstd_v3','compact_native_v4'])
def test_zero_action_seals_a_real_initial_sample_and_actual_embodiment(tmp_path, monkeypatch,history):
    import sys
    from dataclasses import dataclass
    from fede.eal.recorder import read_finalized
    from tools import run_eal_sorting_native as worker
    from tools import run_tote_exchange_eal as tote_worker
    monkeypatch.setitem(sys.modules,'run_tote_exchange_eal',tote_worker)
    monkeypatch.setattr(tote_worker,'runtime_version',lambda:'CPU_metadata_fixture')
    monkeypatch.setattr('fede.eal.native_media.validate_native_media',lambda *a,**kw:{'status':'fixture_only'})
    @dataclass
    class Physics: timestep:float=.01;control_hz:int=25;command_timeout:float=.2
    @dataclass
    class Settings: physics:Physics
    adapter=backend()
    monkeypatch.setenv('FEDE_EAL_HISTORY_SPOOL_DIR',str(tmp_path/'spool'))
    adapter.native.settings=Settings(Physics())
    result=adapter.run_attempt({'attempt_id':'sealed_zero','agent_profile':'online_runtime','policy':lambda obs:None,'sorting_history':history})
    from test_scene_contracts import scene_spec as spec_fixture, manifest as manifest_fixture
    spec = spec_fixture.__wrapped__()
    spec['embodiment']['id'] = 'pal_tiago_dual'
    from fede.eal.scenes.random import named_streams
    spec['streams'] = named_streams(task='logistics_sorting',embodiment='pal_tiago_dual',split='dev',episode_seed=23001)
    source_dir = tmp_path/'source_scene'
    source_dir.mkdir()
    adapter.scene_manifest = manifest_fixture.__wrapped__(source_dir, spec)
    adapter.scene_package = source_dir
    adapter.native.judgement_profile={}
    adapter.frames,adapter.depth_frames,adapter.semantic_frames=[],[],[]
    adapter.native.scene=tmp_path
    output=tmp_path/'sealed'
    receipt=worker.save_sorting_episode(output,adapter,result,diagnostic=True)
    run=json.loads((output/'run_manifest.json').read_text())
    episode=json.loads(next(output.rglob('episode.json')).read_text())
    attempt=json.loads(next(output.rglob('attempt.json')).read_text())
    assert run['embodiments']==['pal_tiago_dual'] and episode['embodiment']['id']==attempt['embodiment']=='pal_tiago_dual'
    path=Path(receipt['attempt_path'])
    assert read_finalized(path)
    if history == 'compact_native_v4':
        from fede.eal.native_history_stream import load_sorting_history
        loaded = load_sorting_history(path)
        assert not loaded['actions'] and not (path/'action_edges.jsonl').exists()
        assert not (path/'observations.jsonl').exists()
        observations = list(loaded['observations'])
    else:
        assert not (path/'action_edges.jsonl').read_text().strip()
        observations=[json.loads(row) for row in (path/'observations.jsonl').read_text().splitlines()]
    assert len(observations)==1 and observations[0]==result['observations'][0]
    sealed=json.loads((path/'execution_result.json').read_text())
    assert sealed['status']=='invalid_vacuous' and sealed['generation_failure']==result['generation_failure']
    assert attempt['valid_for_metrics'] is False
    if history in {'streaming_jsonl_v2','streaming_zstd_v3','compact_native_v4'}:
        from fede.eal.native_history_stream import load_sorting_history,VerifiedJsonlSequence
        loaded=load_sorting_history(path)
        assert 'observations' not in sealed and 'actions' not in sealed and len(loaded['observations'])==1
        assert isinstance(loaded['observations'],VerifiedJsonlSequence) and not loaded['actions']
