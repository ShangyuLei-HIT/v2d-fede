"""CPU request-provenance tests; no provider or simulator is contacted."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.comparison import budget_for
from fede.eal.native_budget import (NativeBudgetGuard, activate_native_budget_guard,
    task_bound_request, public_task_block, validate_task_bound_request)
from fede.eal.native_task_context import observation_summary, bind_callback_context
from fede.eal.schema import sha256
from fede.eal.scenes.contracts import file_sha256
from fede.providers.base import GenerationRequest, GenerationResponse, Provider, ProviderError


@pytest.fixture
def binding(tmp_path, monkeypatch):
    config=json.loads(Path('configs/eal/aspire_cap_comparison_v1.json').read_text())
    guard=NativeBudgetGuard(budget_for(config,'tote_exchange',1,100))
    manifest={'scene_spec_hash':sha256('actual_spec'),'scene_content_hash':sha256('actual_scene')}
    calls=[]
    monkeypatch.setattr('fede.eal.scenes.generator.load_scene',lambda path:calls.append(path) or copy.deepcopy(manifest))
    request={'scene_manifest':'immutable_scene.json','work_order':{'horizon':'short','targets':[{'entity_id':'HIDDEN_ALL_INVENTORY_ID'}]}}
    integration={'agent_profile':'aspire_reference','revision_sha256':sha256('actual_source')}
    actor={'rgb':np.arange(18,dtype=np.uint8).reshape(2,3,3),'joint_positions':[.2]}
    task={'task_id':'tote_exchange','goal':{'old_bin_id':'operator_selected_tote'}}
    bind_callback_context(guard,request,'tote_exchange',(actor,task),integration)
    monkeypatch.setenv('FEDE_EAL_PROVIDER_TRACE_DIR',str(tmp_path/'provider_usage'))
    return guard,request,integration,actor,task,calls


def test_array_observation_identity_is_byte_dtype_shape_exact():
    value=np.arange(18,dtype=np.uint8).reshape(2,3,3)
    summary=observation_summary({'rgb':value})
    assert summary==observation_summary({'rgb':value.copy()})
    assert summary!=observation_summary({'rgb':value.reshape(3,2,3)})
    assert summary!=observation_summary({'rgb':value.astype(np.int16)})
    value[0,0,0]+=1
    assert summary!=observation_summary({'rgb':value})


def test_bound_prompt_contains_only_actual_public_job_and_is_idempotent(binding):
    guard,request,integration,actor,task,calls=binding
    original=GenerationRequest(messages=({'role':'user','content':'generate native actions'},),max_output_tokens=100)
    with activate_native_budget_guard(guard):
        actual=task_bound_request(original)
        assert task_bound_request(actual) is actual
    assert validate_task_bound_request(actual,guard.task_context)
    wire=json.dumps(actual.as_dict())
    assert 'operator_selected_tote' in wire and 'HIDDEN_ALL_INVENTORY_ID' not in wire
    assert 'array_sha256' not in wire and 'rgb' not in wire
    assert original.metadata=={} and len(original.messages)==1
    assert guard.task_context['observation_sha256']==sha256(observation_summary(actor))
    actor['rgb'][0,0,0]+=1
    old=copy.deepcopy(guard.task_context)
    bind_callback_context(guard,request,'tote_exchange',(actor,task),integration)
    assert old['observation_sha256']!=guard.task_context['observation_sha256']
    assert calls==['immutable_scene.json']  # Never rehash the USD closure per callback.
    with activate_native_budget_guard(guard):updated=task_bound_request(actual)
    assert len(updated.messages)==len(actual.messages)
    with pytest.raises(ValueError,match='metadata'):validate_task_bound_request(actual,guard.task_context)


@pytest.mark.parametrize('damage',['hello','metadata','taskblock','old_observation'])
def test_unbound_hello_or_different_callback_input_fails_before_provider(binding,damage):
    guard,*_=binding
    class Never(Provider):
        native_output_limit_enforced=True
        def generate(self,request):pytest.fail('unbound provider must not dispatch')
    with activate_native_budget_guard(guard):
        req=task_bound_request(GenerationRequest(messages=({'role':'user','content':'hello'},),max_output_tokens=100))
        value=req.as_dict()
        if damage=='hello':req=GenerationRequest(messages=({'role':'user','content':'hello'},),max_output_tokens=100)
        elif damage=='metadata':req=GenerationRequest(messages=req.messages,max_output_tokens=100)
        elif damage=='taskblock':req=GenerationRequest(messages=({'role':'user','content':'hello'},),metadata=req.metadata,max_output_tokens=100)
        else:
            guard.task_context={**guard.task_context,'observation_sha256':sha256('next_callback')}
        with pytest.raises(ProviderError):Never().generate(req)
    assert guard.used['provider_calls']==0


def test_actual_provider_event_binds_exact_request_context_files_and_usage(binding,tmp_path):
    guard,*_=binding
    class Exact(Provider):
        native_output_limit_enforced=True
        def generate(self,request):
            return GenerationResponse('invalid generated program',usage={'input_tokens':21,'output_tokens':4},raw={'usage_is_exact':True})
    with activate_native_budget_guard(guard):
        req=task_bound_request(GenerationRequest(messages=({'role':'user','content':'generate'},),max_output_tokens=100))
        Exact().generate(req)
    event=guard.report()['provider_usage_events'][0]
    request_path=tmp_path/event['request_ref'];context_path=tmp_path/event['context_ref']
    assert event['request_sha256']==file_sha256(request_path) and event['context_sha256']==file_sha256(context_path)
    payload=json.loads(request_path.read_text())
    assert event['request_hash']==GenerationRequest(**payload).cache_key()
    assert validate_task_bound_request(payload,event['task_context'])
    context=json.loads(context_path.read_text())
    assert context['task_context']==event['task_context']
    assert sha256(context['observation'])==event['task_context']['observation_sha256']
    assert event['usage']=={'input_tokens':21,'output_tokens':4}


def test_sorting_job_block_excludes_full_inventory_pose_and_barcode_table(binding):
    guard,request,integration,actor,task,calls=binding
    job={'task_id':'physical_sorting_single_v2','operation':'sort_single_parcel','target_id':'parcel_target','target_barcode':'2026100900017'}
    observation={'robot_observable':{**actor,'job_instruction':job},'world_fact':{'HIDDEN_ALL_INVENTORY_ID':{'position':[1,2,3]}}}
    bind_callback_context(guard,request,'logistics_sorting',(observation,),integration)
    block=public_task_block(guard.task_context)
    assert '2026100900017' in block and 'parcel_target' in block
    assert 'position' not in block and 'HIDDEN_ALL_INVENTORY_ID' not in block


def test_repeated_native_trials_do_not_reuse_another_trials_generation(binding):
    from fede.providers.cache import CachedProvider
    guard,request,integration,actor,task,_=binding
    calls=[]
    class Exact(Provider):
        native_output_limit_enforced=True
        def generate(self,request):
            calls.append(request)
            return GenerationResponse('native actions',usage={'input_tokens':21,'output_tokens':4},
                                      raw={'usage_is_exact':True})
    provider=CachedProvider(Exact(),mapping={})
    original=GenerationRequest(messages=({'role':'user','content':'generate'},),max_output_tokens=100)
    prompts=[]
    with activate_native_budget_guard(guard):
        for repetition in (0,1):
            request['episode_context']={'episode_id':f'trial_{repetition}', 'execution_seed':7,
                                        'agent_seed':100+repetition, 'repetition':repetition}
            bind_callback_context(guard,request,'tote_exchange',(actor,task),integration)
            actual=task_bound_request(original)
            assert guard.task_context['episode_context_sha256']==sha256(request['episode_context'])
            prompts.append(actual.messages)
            assert not provider.generate(actual).cache_hit
            assert provider.generate(actual).cache_hit
    assert len(calls)==2 and prompts[0]==prompts[1]
    assert all('trial_' not in json.dumps(message) for message in prompts)


def test_non_native_provider_cache_keeps_its_historical_identity():
    from fede.providers.cache import CachedProvider
    from fede_runtime.ids import sha256 as cache_sha256
    request=GenerationRequest(messages=({'role':'user','content':'hello'},),
                              metadata={'unrelated_trace':'new_value'})
    expected=cache_sha256({key:request.as_dict()[key] for key in (
        'prompt_hash','messages','model','temperature','max_output_tokens','sample_idx','top_p')})
    assert CachedProvider.key(request)==expected
