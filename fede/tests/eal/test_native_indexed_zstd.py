"""Indexed compression cannot promote corrupt, unindexed or altered native rows."""
from copy import deepcopy
from pathlib import Path
import json

import pytest
import zstandard

from fede.eal.native_indexed_zstd import (
    IndexedZstdWriter,IndexedZstdReader,compressed_descriptor,index_path,decode_row,file_hash,
)
from fede.eal.native_history_stream import (
    AppendZstdJsonlSequence,VerifiedZstdJsonlSequence,new_history_rows,
    COMPRESSED,STREAMING,STREAMS,history_stream_paths,history_schema,
    append_auxiliary_rows,stream_descriptor,load_sorting_history,encode_auxiliary_streams,
)


def writer(tmp_path,rows=None):
    value=IndexedZstdWriter(tmp_path/'native.jsonl.zst')
    for raw in rows if rows is not None else [b'{"a":-0.0,"b":1}\n',b'{"c":[1,2,3]}\n']:
        value.append(raw)
    value.sync()
    return value


def reader(path,descriptor=None):
    descriptor=compressed_descriptor(path) if descriptor is None else dict(descriptor)
    descriptor.pop('codec',None)
    return IndexedZstdReader(path,**descriptor)


@pytest.mark.parametrize('rows',[[],[b'{"zero":-0.0}\n'],[b'{"counter":1}\n',b'{"counter":2}\n']])
def test_exact_rows_empty_stream_and_indexed_random_access(tmp_path,rows):
    capture=writer(tmp_path,rows)
    source=reader(capture.path)
    assert [source.read_raw(i) for i in range(len(source))]==rows
    assert list(source.offsets)==list(capture.offsets)
    if rows:assert source.read_raw(-1)==rows[-1]
    assert compressed_descriptor(capture.path)==capture.descriptor()


@pytest.mark.parametrize('damage',['checksum','truncated_frame','unindexed_frame','partial_index',
    'wrong_offset','wrong_count','wrong_decoded_hash','missing_checksum','multiple_rows_in_frame'])
def test_even_rehashed_files_cannot_bypass_frame_index_and_decoded_proof(tmp_path,damage):
    capture=writer(tmp_path);path=capture.path;idx=index_path(path)
    descriptor=capture.descriptor();raw=path.read_bytes();index=bytearray(idx.read_bytes())
    if damage=='checksum':
        broken=bytearray(raw);broken[capture.offsets[1]-1]^=1;path.write_bytes(broken)
    elif damage=='truncated_frame':path.write_bytes(raw[:-1])
    elif damage=='unindexed_frame':path.write_bytes(raw+zstandard.ZstdCompressor(write_checksum=True).compress(b'{"extra":1}\n'))
    elif damage=='partial_index':idx.write_bytes(index+b'\0')
    elif damage=='wrong_offset':
        index[24:32]=(1).to_bytes(8,'little');idx.write_bytes(index)
    elif damage=='wrong_count':descriptor['count']+=1
    elif damage=='wrong_decoded_hash':descriptor['decoded_sha256']='sha256:'+'0'*64
    elif damage in {'missing_checksum','multiple_rows_in_frame'}:
        payload=b'{"x":1}\n' if damage=='missing_checksum' else b'{"x":1}\n{"x":2}\n'
        frame=zstandard.ZstdCompressor(write_checksum=damage!='missing_checksum').compress(payload)
        path.write_bytes(frame);idx.write_bytes(bytes(index[:16])+b'\0'*8+len(frame).to_bytes(8,'little'))
        descriptor['count']=1
    descriptor['sha256']=file_hash(path);descriptor['index_sha256']=file_hash(idx)
    with pytest.raises((ValueError,TypeError,OSError)):
        reader(path,descriptor)


def test_corrupted_bytes_after_open_and_public_row_mutation_are_independent(tmp_path):
    capture=new_history_rows(tmp_path/'history.jsonl',COMPRESSED)
    assert isinstance(capture,AppendZstdJsonlSequence)
    capture.append({'world':{'position':[1.,2.,3.]}})
    view=capture.snapshot();assert isinstance(view,VerifiedZstdJsonlSequence)
    detached=deepcopy(view);detached[0]['world']['position'][0]=999.
    assert view[0]['world']['position'][0]==1.
    view.index_path.write_bytes(view.index_path.read_bytes()+b'\0'*8)
    with pytest.raises(ValueError,match='changed after opening'):view[0]


@pytest.mark.parametrize('payload',[b'not_json\n',b'[]\n',b'{"x":NaN}\n'])
def test_bad_logical_rows_fail_closed_before_verified_sequence_exists(tmp_path,payload):
    capture=writer(tmp_path,[payload])
    with pytest.raises((ValueError,TypeError)):
        reader(capture.path)


def sealed_archive(tmp_path):
    from fede.eal.recorder import BundleRecorder
    rec=BundleRecorder(tmp_path,'attempt');paths=history_stream_paths(COMPRESSED)
    logical={name:[{'field':name,'number':index}] for index,name in enumerate(STREAMS)}
    for name,filename in paths.items():
        if filename.endswith('.zst'):
            append_auxiliary_rows(rec,filename,logical[name],profile=COMPRESSED)
        else:
            # Raw canonical public streams must remain readable without a codec.
            rec.write_bytes(filename,(json.dumps(logical[name][0])+'\n').encode())
    extra=new_history_rows(tmp_path/'live_extra.jsonl',COMPRESSED);extra.append({'action_index':0,'status':'pass'})
    metadata={'sorting_history':{'schema':history_schema(COMPRESSED),'profile':COMPRESSED,'streams':{
        name:stream_descriptor(rec.path/filename,1,logical_path=filename) for name,filename in paths.items()}},
        'replay_validation':{'edge_comparisons':extra.snapshot()}}
    rec.write_json('execution_result.json',encode_auxiliary_streams(rec,metadata,profile=COMPRESSED),validate=False)
    rec.seal()
    return rec.final_path,logical


def test_archive_keeps_four_canonical_jsonl_and_compresses_every_auxiliary_row(tmp_path):
    path,logical=sealed_archive(tmp_path)
    value=load_sorting_history(path)
    for name,rows in logical.items():assert list(value[name])==rows
    for name in ('actions','observations','events','media_delivery'):
        assert (path/STREAMS[name]).is_file()
        assert not isinstance(value[name],VerifiedZstdJsonlSequence)
    for name in ('native_edges','evaluator_ego_visibility'):
        assert not (path/STREAMS[name]).exists()
        assert isinstance(value[name],VerifiedZstdJsonlSequence)
    assert list(value['replay_validation']['edge_comparisons'])==[{'action_index':0,'status':'pass'}]


@pytest.mark.parametrize('damage',['path','index_path','missing_index','symlink','decoded_hash','schema'])
def test_archive_descriptor_cannot_redirect_or_self_certify_auxiliary_data(tmp_path,damage):
    path,_=sealed_archive(tmp_path)
    metadata=json.loads((path/'execution_result.json').read_text());row=metadata['sorting_history']['streams']['native_edges']
    if damage=='path':row['path']='../outside.zst'
    elif damage=='index_path':row['index_path']='other.idx'
    elif damage=='missing_index':(path/row['index_path']).rename(path/'preserved_original_index')
    elif damage=='symlink':
        actual=path/row['index_path'];actual.rename(path/'preserved_original_index');actual.symlink_to('../preserved_original_index')
    elif damage=='decoded_hash':row['decoded_sha256']='sha256:'+'0'*64
    else:metadata['sorting_history']['schema']='fede.eal.sorting_history.v2'
    (path/'execution_result.json').write_text(json.dumps(metadata))
    with pytest.raises((ValueError,TypeError,OSError)):
        load_sorting_history(path,verified=False)
