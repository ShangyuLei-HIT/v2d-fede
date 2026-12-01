"""Streaming native archive contracts; CPU fixtures never qualify task physics."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from fede.eal.adapters.base import action_digest
from fede.eal.backends.isaac_sorting import NativeSortingTrace
from fede.eal.native_history_stream import (
    AppendJsonlSequence, VerifiedJsonlSequence, STREAMING, COMPRESSED, COMPACT, ALL_COMPRESSED, STREAMS,
    history_schema, history_stream_paths, append_auxiliary_rows,
    history_hash, load_sorting_history, stream_descriptor, encode_auxiliary_streams,
)
from fede.eal.schema import sha256
from fede.eal.validate import check_action_alignment
from test_sorting_trace_memory import _edge, _state


def disk(rows,path):
    capture=AppendJsonlSequence(path)
    for row in rows:
        capture.append(deepcopy(row))
    return capture.snapshot()


def seal(result, root, name='attempt', *, profile=STREAMING):
    from fede.eal.recorder import BundleRecorder
    recorder=BundleRecorder(root,name)
    paths=history_stream_paths(profile)
    for key,filename in paths.items():
        rows=result.get(key,[])
        if filename.endswith('.zst'):
            append_auxiliary_rows(recorder,filename,rows,batch_size=2,profile=profile)
        else:
            recorder.append_jsonl_batch(filename,rows,batch_size=2)
            if not rows:recorder.write_bytes(filename,b'')
    metadata={key:value for key,value in result.items() if key not in STREAMS}
    metadata['sorting_history']={'schema':history_schema(profile),'profile':profile,'streams':{
        key:stream_descriptor(recorder.path/filename,len(result.get(key,[])),logical_path=filename)
        for key,filename in paths.items()}}
    recorder.write_json('execution_result.json',encode_auxiliary_streams(recorder,metadata,profile=profile),validate=False)
    recorder.seal()
    return recorder.final_path


@pytest.mark.parametrize('profile',[STREAMING,COMPRESSED,COMPACT,ALL_COMPRESSED])
def test_capture_preserves_asymmetric_pre_post_media_and_all_canonical_bytes(tmp_path,monkeypatch,profile):
    monkeypatch.setenv('FEDE_EAL_HISTORY_SPOOL_DIR',str(tmp_path/'spool'))
    plain=NativeSortingTrace('source')
    streamed=NativeSortingTrace('source',sorting_history=profile)
    for tick in range(25):
        rows=_edge(tick,_state(tick,controller=2*tick),_state(tick+1,controller=2*tick+1))
        for trace in (plain,streamed):
            for row in deepcopy(rows):trace(row)
            trace.bind_media(tick+1,{'ego_image':{'ref':f'media/{tick}.png'},'ego_depth':{'ref':f'media/{tick}.npy'}})
    for name in ('actions','observations','events','raw_edges'):
        view=getattr(streamed,name).snapshot()
        expected=getattr(plain,name)
        assert list(view)==expected
        assert history_hash(view)==sha256(expected)
        assert history_hash(view,normalise=False)==__import__('fede.eal.adapters.base',fromlist=['canonical_hash']).canonical_hash(expected)
        assert view.offset_count==len(view)+1
    assert action_digest(streamed.actions)==action_digest(plain.actions)
    assert check_action_alignment(streamed.actions,observations=streamed.observations,events=streamed.events)==check_action_alignment(plain.actions,observations=plain.observations,events=plain.events)
    assert len(streamed.media)==1
    assert streamed.raw_edges[1]['begin']['pre']['controller']!=streamed.raw_edges[0]['commit']['post']['controller']


def test_verified_rows_are_detached_and_changed_files_fail_closed(tmp_path):
    view=disk([{'world':{'qpos':[1.,-0.]}}],tmp_path/'source.jsonl')
    copy=deepcopy(view)
    copy[0]['world']['qpos'][0]=99.
    assert view[0]['world']['qpos'][0]==1.
    with pytest.raises(AttributeError):view.sha256='sha256:'+'0'*64
    with pytest.raises(AttributeError):view.path=tmp_path/'other.jsonl'
    view.path.write_text('{"world":{"qpos":[9.,0.]}}\n')
    with pytest.raises(ValueError,match='changed after opening'):
        view[0]


def test_lossless_storage_and_both_existing_hash_encodings_preserve_number_contract(tmp_path):
    from fede.eal.adapters.base import canonical_hash
    rows=[{'negative_zero':-0.,'positive_zero':0.,'integer':0,'float':0.}]
    view=disk(rows,tmp_path/'numbers.jsonl')
    assert b'-0.0' in view.path.read_bytes()
    assert history_hash(view)==sha256(rows)
    assert history_hash(view,normalise=False)==canonical_hash(rows)


@pytest.mark.parametrize('raw',[
    b'{"b": 1e0, "a": -0.00}\n',
    b'{ "a": -0.0, "b": 1.0 }\n',
    b'{"a":9,"a":-0.0,"b":1.0}\n',
])
def test_cached_stream_hash_canonicalizes_valid_noncanonical_rows(tmp_path,raw):
    import hashlib
    from fede.eal.adapters.base import canonical_hash
    path=tmp_path/'noncanonical.jsonl';path.write_bytes(raw)
    source=VerifiedJsonlSequence(path,sha256='sha256:'+hashlib.sha256(raw).hexdigest(),count=1)
    expected=[json.loads(raw)]
    assert list(source)==expected
    assert history_hash(source,normalise=False)==canonical_hash(expected)
    assert history_hash(source,normalise=False)!='sha256:'+hashlib.sha256(b'['+raw[:-1]+b']').hexdigest()


@pytest.mark.parametrize('profile',[STREAMING,COMPRESSED])
def test_completed_traversal_hash_is_cached_but_partial_or_changed_history_is_not(tmp_path,monkeypatch,profile):
    from fede.eal.native_history_stream import new_history_rows
    from fede.eal.adapters.base import canonical_hash
    rows=[{'zero':-0.,'value':index/7.} for index in range(5)]
    capture=new_history_rows(tmp_path/'capture.jsonl',profile)
    for row in rows:capture.append(row)
    source=capture.snapshot()
    iterator=iter(source);next(iterator);iterator.close()
    assert not hasattr(source,'_canonical_array_hash')
    assert list(source)==rows
    assert history_hash(source,normalise=False)==canonical_hash(rows)
    with monkeypatch.context() as context:
        context.setattr(type(source),'__iter__',lambda self:(_ for _ in ()).throw(AssertionError('duplicate full traversal')))
        assert history_hash(source,normalise=False)==canonical_hash(rows)
    source.path.write_bytes(source.path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='changed after opening'):
        history_hash(source,normalise=False)


@pytest.mark.parametrize('profile',[STREAMING,COMPRESSED,'compact_native_v4'])
def test_reopened_verified_contents_reuse_only_a_complete_canonical_hash(tmp_path,monkeypatch,profile):
    from fede.eal import native_history_stream as history
    from fede.eal.adapters.base import canonical_hash
    rows=[{'reopened_hash_contract':profile,'value':index/11.,'negative_zero':-0.}
          for index in range(3)]
    capture=history.new_history_rows(tmp_path/'capture.jsonl',profile)
    for row in rows:capture.append(row)
    first=capture.snapshot()
    def reopen():
        descriptor={'sha256':first.sha256,'count':len(first)}
        if isinstance(first,history.VerifiedZstdJsonlSequence):
            descriptor.update(index_sha256=first.index_sha256,decoded_sha256=first.decoded_sha256)
        return type(first)(first.path,**descriptor)
    partial=iter(first);next(partial);partial.close()
    second=reopen()
    assert not hasattr(second,'_canonical_array_hash')
    expected=canonical_hash(rows)
    assert history.history_hash(second,normalise=False)==expected
    with monkeypatch.context() as context:
        context.setattr(history,'_canonical_row_bytes',lambda row:pytest.fail('duplicate canonical encoding'))
        third=reopen()
        detached=list(third)
        detached[0]['value']=999.
        assert history.history_hash(third,normalise=False)==expected
        assert third[0]['value']==0.
    first.path.write_bytes(first.path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='changed after opening'):
        history.history_hash(third,normalise=False)
    with pytest.raises(ValueError,match='hash|content|tail'):
        reopen()


def test_canonical_cache_distinguishes_compact_logical_rows_from_same_transport(tmp_path):
    from fede.eal import native_history_stream as history
    from fede.eal.adapters.base import canonical_hash
    capture=history.AppendCompactJsonlSequence(tmp_path/'rows.jsonl')
    logical=[{'same_transport_different_projection':-0.}, {'value':1.}]
    for row in logical:capture.append(row)
    compact=capture.snapshot()
    assert history.history_hash(compact,normalise=False)==canonical_hash(logical)
    transport=history.VerifiedZstdJsonlSequence(compact.path,sha256=compact.sha256,count=len(compact),
        index_sha256=compact.index_sha256,decoded_sha256=compact.decoded_sha256)
    envelopes=[json.loads(transport._reader.read_raw(index)) for index in range(len(transport))]
    assert history.history_hash(transport,normalise=False)==canonical_hash(envelopes)
    assert history.history_hash(transport,normalise=False)!=history.history_hash(compact,normalise=False)


def test_versioned_visibility_auxiliary_rows_use_their_own_validator_not_core_schema_registry(tmp_path):
    from fede.eal.native_history_stream import append_auxiliary_rows
    from fede.eal.sorting_visibility import write_visibility_evidence
    from fede.eal.recorder import BundleRecorder
    from fede.eal.schema import canonical_json
    rows=[{'schema':'fede.eal.sorting_ego_visibility.v1','physics_tick':index} for index in range(20)]
    recorder=BundleRecorder(tmp_path,'auxiliary')
    write_visibility_evidence(recorder,rows)
    assert (recorder.path/'evaluation/ego_visibility.jsonl').read_bytes()==b''.join((canonical_json(row)+'\n').encode() for row in rows)


@pytest.mark.parametrize('fault',['hash','count','tail','path','symlink'])
def test_archive_cannot_self_certify_corrupt_or_redirected_streams(tmp_path,fault):
    result={'attempt_id':'sample','actions':[],'observations':[{'sample_id':'initial'}],
        'events':[],'native_edges':[],'media_delivery':[],'evaluator_ego_visibility':[]}
    path=seal(result,tmp_path)
    metadata=json.loads((path/'execution_result.json').read_text())
    row=metadata['sorting_history']['streams']['observations']
    if fault=='hash':row['sha256']='sha256:'+'0'*64
    elif fault=='count':row['count']+=1
    elif fault=='path':row['path']='../outside.jsonl'
    elif fault=='tail':(path/'observations.jsonl').write_bytes(b'{"sample_id":"initial"}')
    else:
        (path/'observations.jsonl').rename(path/'real.jsonl')
        (path/'observations.jsonl').symlink_to('real.jsonl')
    (path/'execution_result.json').write_text(json.dumps(metadata))
    # Skip the outer seal in this negative check to exercise the stream gate itself.
    with pytest.raises(ValueError):load_sorting_history(path,verified=False)


@pytest.mark.parametrize('profile',[STREAMING,COMPRESSED])
def test_cold_controller_replay_and_nested_audits_remain_complete_in_stream_profile(tmp_path,monkeypatch,profile):
    from test_sorting_controller_reconstruction import source_and_backend
    from fede.eal.sorting_replay import compare_sorting_execution,controller_reconstruction_plan
    monkeypatch.setenv('FEDE_EAL_HISTORY_SPOOL_DIR',str(tmp_path/'spool'))
    source,backend,_=source_and_backend()
    backend._validator_cold_start=lambda actual,state:{'status':'passed','scope':'actual_reconstructed_native_world'}
    rebuilt=backend.replay({'source':source,'attempt_id':'replayed','sorting_history':profile})
    assert isinstance(rebuilt['observations'],VerifiedJsonlSequence)
    assert rebuilt['replay_validation']['status']=='pass'
    assert len(rebuilt['replay_validation']['edge_comparisons'])==len(source['actions'])
    path=seal(rebuilt,tmp_path/'sealed',profile=profile)
    loaded=load_sorting_history(path)
    assert isinstance(loaded['replay_validation']['edge_comparisons'],VerifiedJsonlSequence)
    assert loaded['replay_validation']['edge_comparisons']==rebuilt['replay_validation']['edge_comparisons']
    assert list(controller_reconstruction_plan(loaded['native_edges']))==list(controller_reconstruction_plan(source['native_edges']))
    report=compare_sorting_execution(loaded,loaded,audit_directory=tmp_path/'audit')
    assert report['status']=='pass' and report['native_t1_certified'] is False
    audit=report['edge_comparisons']
    assert len(VerifiedJsonlSequence(audit['path'],sha256=audit['sha256'],count=audit['count']))==len(source['actions'])


def test_streamed_alignment_cannot_drop_or_reorder_actual_evidence(tmp_path):
    trace=NativeSortingTrace('source')
    for tick in range(3):
        for row in _edge(tick):trace(row)
    observations=disk(trace.observations,tmp_path/'observations.jsonl')
    changed=deepcopy(trace.actions);changed[1]['pre_sample_id']='absent'
    actions=disk(changed,tmp_path/'actions.jsonl')
    with pytest.raises(ValueError,match='dangling observation'):
        check_action_alignment(actions,observations=observations,events=[])
    changed=deepcopy(trace.actions);changed[1]['native_action_index']=0
    actions=disk(changed,tmp_path/'reordered.jsonl')
    with pytest.raises(ValueError,match='not monotonic'):
        check_action_alignment(actions,observations=observations,events=[])


def test_missing_public_spool_root_is_rejected_without_retaining_unbounded_lists(monkeypatch):
    monkeypatch.delenv('FEDE_EAL_HISTORY_SPOOL_DIR',raising=False)
    monkeypatch.delenv('FEDE_EAL_FRAME_SPOOL_DIR',raising=False)
    with pytest.raises(ValueError,match='explicit Public output'):
        NativeSortingTrace('source',sorting_history=STREAMING)


@pytest.mark.parametrize('profile',[STREAMING,COMPRESSED])
def test_archiving_verified_edges_copies_exact_frames_without_reencoding(tmp_path,monkeypatch,profile):
    from fede.eal.native_history_stream import new_history_rows, _open_history_rows
    from fede.eal.recorder import BundleRecorder
    filename=history_stream_paths(profile)['native_edges']
    capture=new_history_rows(tmp_path/'capture.jsonl',profile)
    expected=[{'tick':index,'pre':{'signed_zero':-0.,'value':index/7.},
        'post':{'joints':[index,-index]}} for index in range(30)]
    for row in expected:capture.append(row)
    source=capture.snapshot()
    original=source.path.read_bytes()
    # Finalization must not parse and recompress a verified native edge stream.
    def forbidden_iteration(self):
        raise AssertionError('verified history was unnecessarily reencoded')
    with monkeypatch.context() as context:
        context.setattr(type(source),'__iter__',forbidden_iteration)
        recorder=BundleRecorder(tmp_path/'sealed','attempt')
        descriptor=append_auxiliary_rows(recorder,filename,source,profile=profile)
    assert (recorder.path/filename).read_bytes()==original
    if profile==COMPRESSED:
        assert (recorder.path/(filename+'.idx')).read_bytes()==source.index_path.read_bytes()
    loaded=_open_history_rows(recorder.path,descriptor,filename)
    assert list(loaded)==expected
    assert history_hash(loaded)==sha256(expected)
    assert b'-0.0' in (loaded._reader.read_raw(0) if profile==COMPRESSED else loaded.path.read_bytes())


def test_archiving_changed_capture_rejects_before_creating_destination(tmp_path):
    from fede.eal.recorder import BundleRecorder
    source=disk([{'tick':0}],tmp_path/'capture.jsonl')
    source.path.write_bytes(b'{"tick":9}\n')
    recorder=BundleRecorder(tmp_path/'sealed','attempt')
    with pytest.raises(ValueError,match='changed after opening'):
        append_auxiliary_rows(recorder,'native_edges.jsonl',source)
    assert not (recorder.path/'native_edges.jsonl').exists()


def test_fast_core_stream_copy_still_rejects_invalid_canonical_contract(tmp_path):
    from fede.eal.native_history_stream import copy_verified_history
    from fede.eal.recorder import BundleRecorder
    from fede.eal.schema import SchemaError
    source=disk([{'schema':'fede.eal.observation.v1','sample_id':9}],tmp_path/'capture.jsonl')
    recorder=BundleRecorder(tmp_path/'sealed','attempt')
    with pytest.raises(SchemaError):
        copy_verified_history(recorder,'observations.jsonl',source,validate_contracts=True)
    assert not (recorder.path/'observations.jsonl').exists()


def test_compressed_core_capture_archives_original_bytes_with_contract_validation(tmp_path,monkeypatch):
    from fede.eal.native_history_stream import new_history_rows, copy_verified_history
    from fede.eal.recorder import BundleRecorder
    trace=NativeSortingTrace('source')
    for row in _edge(0):trace(row)
    capture=new_history_rows(tmp_path/'capture.jsonl',COMPRESSED)
    for row in trace.observations:capture.append(row)
    source=capture.snapshot()
    expected=b''.join(source._reader.read_raw(i) for i in range(len(source)))
    recorder=BundleRecorder(tmp_path/'sealed','attempt')
    # The fast path still validates decoded schemas; only duplicate JSON
    # normalization/serialization is removed.
    import fede.eal.schema as schema
    actual=schema.validate_document
    validated=[]
    def validate(row):
        validated.append(row['sample_id'])
        return actual(row)
    monkeypatch.setattr(schema,'validate_document',validate)
    descriptor=copy_verified_history(recorder,'observations.jsonl',source,validate_contracts=True)
    assert len(validated)==len(source)
    assert (recorder.path/'observations.jsonl').read_bytes()==expected
    assert descriptor['sha256']==source.decoded_sha256
    restored=VerifiedJsonlSequence(recorder.path/'observations.jsonl',sha256=descriptor['sha256'],count=len(source))
    assert list(restored)==trace.observations


def test_native_terminal_checkpoint_precedes_archive_and_does_not_claim_metrics(tmp_path):
    from tools.run_eal_sorting_native import write_sorting_terminal_summary
    result={'attempt_id':'native','status':'valid','task_success':False,
        'actions':[{'native_action_index':0}], 'observations':[{'sample_id':'pre'},{'sample_id':'post'}],
        'task_verdict':{'success':False},'action_digest':'sha256:'+'a'*64,
        'execution_binding':{'physical_episode_id':'root'}}
    receipt=write_sorting_terminal_summary(tmp_path,result)
    assert json.loads((tmp_path/'policy_terminal_summary.json').read_text())==receipt
    assert receipt['native_action_count']==1 and receipt['observation_count']==2
    assert receipt['task_success'] is False and receipt['valid_for_campaign_metrics'] is False
    assert receipt['archive_validation']=='pending_bundle_seal'
    assert 'actions' not in receipt and 'observations' not in receipt


def test_live_retention_grows_with_small_offsets_not_the_full_native_state(tmp_path,monkeypatch):
    import gc,tracemalloc
    monkeypatch.setenv('FEDE_EAL_HISTORY_SPOOL_DIR',str(tmp_path/'spool'))
    trace=NativeSortingTrace('resource',sorting_history=STREAMING)
    tracemalloc.start()
    checkpoints=[]
    try:
        for tick in range(300):
            before,after=_state(tick),_state(tick+1)
            for state in (before,after):
                state['physics']['objects']={f'parcel_{i}':{'position':[float(tick),i/100,1.],
                    'velocity':[0.,0.,0.],'contacts_valid':True,'support':['rack']} for i in range(50)}
            for row in _edge(tick,before,after):trace(row)
            if tick in (49,299):
                gc.collect();checkpoints.append(tracemalloc.get_traced_memory()[0])
        assert checkpoints[1]-checkpoints[0]<2*1024*1024
        assert len(trace.actions)==300 and trace.observations.latest is not None
        assert (trace.history_directory/'native_edges.jsonl').stat().st_size>2*1024*1024
    finally:
        tracemalloc.stop()
