"""Lossless native command frames retain durable proof and interrupted tails."""
import json
from pathlib import Path

import pytest

from fede.eal.native_journal_codec import ZSTD, JSONL, detect_codec, journal_lines, journal_filename
from fede.eal.tote_native_journal import ToteNativeJournal, committed_commands


def command(journal, index, tick, *, commit=True):
    journal.write('begin',index,tick,requested={'hold_ticks':3},clipped={'hold_ticks':3})
    journal.write('applied',index,tick,actual={'efforts':[1.25,-0.]})
    for number in range(1,4):
        journal.write('step',index,tick+number,contact_reports=[{'path':'/World/robot/arm',
            'points':[{'normal':[0.,-0.,1.], 'impulse':[.12345,1.2345,12.345]}]*5}],dt=.001)
    if commit:
        journal.write('commit',index,tick+3,post_sample_id='post'+str(index),action_sha256='sha256:'+'a'*64)


def files(tmp_path, *, count=2):
    plain=tmp_path/'native_steps.jsonl'; encoded=tmp_path/'native_steps.jsonl.zst'
    for path,codec in ((plain,JSONL),(encoded,ZSTD)):
        journal=ToteNativeJournal(path,codec=codec)
        for index in range(count): command(journal,index,3*index)
        journal.close()
    return plain,encoded


def test_decoded_rows_and_native_commands_are_byte_identical(tmp_path):
    plain,encoded=files(tmp_path)
    assert b''.join(journal_lines(encoded))==plain.read_bytes()
    assert list(committed_commands(encoded))==list(committed_commands(plain))
    assert detect_codec(encoded)==ZSTD and detect_codec(plain)==JSONL
    assert encoded.stat().st_size<plain.stat().st_size


def test_begin_apply_and_commit_are_flushed_before_each_durable_sync(tmp_path,monkeypatch):
    import os
    import zstandard
    path=tmp_path/'native_steps.jsonl.zst'; calls=[]
    actual=os.fsync
    def sync(fd):
        raw=path.read_bytes(); decoder=zstandard.ZstdDecompressor().decompressobj()
        decoded=decoder.decompress(raw)
        calls.append((json.loads(decoded.splitlines()[-1])['phase'],decoder.eof))
        actual(fd)
    monkeypatch.setattr(os,'fsync',sync)
    journal=ToteNativeJournal(path,codec=ZSTD)
    command(journal,0,0);journal.close()
    assert calls==[('begin',False),('applied',False),('commit',True),('commit',True)]


def test_missing_frame_footer_cannot_promote_even_decoded_commit(tmp_path):
    plain,encoded=files(tmp_path,count=1)
    raw=encoded.read_bytes()
    # The final four bytes are the zstd checksum. All JSON can already be decoded.
    encoded.write_bytes(raw[:-4])
    result=list(committed_commands(encoded))
    assert len(result)==1 and result[0]['committed'] is False
    assert result[0]['reason']=='incomplete_zstd_command_frame'
    assert len(result[0]['pending']['steps'])==3
    assert 'commit' not in result[0]['pending']


def test_committed_prefix_and_uncertain_open_frame_are_both_preserved(tmp_path):
    path=tmp_path/'native_steps.jsonl.zst'; journal=ToteNativeJournal(path,codec=ZSTD)
    command(journal,0,0)
    prefix_bytes=path.stat().st_size
    command(journal,1,3,commit=False)
    journal.stream.flush()
    # Simulate an abruptly terminated process; do not finish the current frame.
    journal.stream.stream.close()
    rows=list(committed_commands(path))
    assert rows[0]['committed'] is True and rows[1]['committed'] is False
    assert rows[1]['prefix_action_count']==1 and rows[1]['reason']=='incomplete_zstd_command_frame'
    assert rows[1]['pending']['begin']['action_index']==1
    assert path.stat().st_size>prefix_bytes


def test_bad_checksum_in_committed_frame_is_error_not_partial_success(tmp_path):
    plain,encoded=files(tmp_path,count=1)
    raw=bytearray(encoded.read_bytes());raw[-1]^=1;encoded.write_bytes(raw)
    with pytest.raises(ValueError,match='zstd frame is corrupt'):
        list(committed_commands(encoded))


def test_empty_native_attempt_has_no_fabricated_rows(tmp_path):
    path=tmp_path/journal_filename(ZSTD); journal=ToteNativeJournal(path,codec=ZSTD);journal.close()
    assert path.read_bytes()==b'' and list(committed_commands(path))==[] and detect_codec(path)==ZSTD


def test_unsupported_codec_fails_before_creating_journal(tmp_path):
    path=tmp_path/'bad'
    with pytest.raises(ValueError,match='unsupported native journal codec'):
        ToteNativeJournal(path,codec='lossy_contacts')
    assert not path.exists()
