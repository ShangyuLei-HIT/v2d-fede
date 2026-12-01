"""Lossless independently checked JSONL rows with compressed-byte offsets.

The canonical logical row remains exactly the original UTF-8 JSONL bytes.
Data and its little-endian uint64 index are separate immutable evidence files.
No incomplete or unindexed tail can become a verified row sequence.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from array import array
from pathlib import Path

CODEC = "zstd_checksum_rows_v1"
INDEX_MAGIC = b"FEDEZSTDROWSv3\0\0"


def index_path(path):
    path=Path(path)
    return path.with_name(path.name+".idx")


def file_hash(path):
    value=hashlib.sha256()
    with Path(path).open('rb',buffering=64*1024) as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            value.update(block)
    return 'sha256:'+value.hexdigest()


def _row_bytes(raw):
    if not isinstance(raw,bytes) or not raw.endswith(b'\n') or raw.count(b'\n')!=1:
        raise ValueError('indexed native history requires one complete JSONL row per frame')


class IndexedZstdWriter:
    def __init__(self,path):
        import zstandard
        self.path=Path(path);self.index_path=index_path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        if self.path.exists() or self.index_path.exists():
            raise FileExistsError('native compressed history or index already exists')
        self.stream=self.path.open('x+b',buffering=64*1024)
        self.index=self.index_path.open('xb',buffering=64*1024)
        self.offsets=array('Q',[0])
        self.encoded_digest=hashlib.sha256();self.decoded_digest=hashlib.sha256()
        self.index_digest=hashlib.sha256(INDEX_MAGIC+b'\0'*8)
        self.index.write(INDEX_MAGIC+b'\0'*8)
        self.compressor=zstandard.ZstdCompressor(level=1,write_checksum=True,write_content_size=True)

    def append(self,raw):
        _row_bytes(raw)
        frame=self.compressor.compress(raw)
        # A quota/I/O failure propagates, with an unverified prefix preserved.
        self.stream.write(frame)
        offset=self.offsets[-1]+len(frame)
        encoded=offset.to_bytes(8,'little')
        self.index.write(encoded)
        self.offsets.append(offset)
        self.encoded_digest.update(frame);self.index_digest.update(encoded);self.decoded_digest.update(raw)
        self.flush()

    def __len__(self):
        return len(self.offsets)-1

    def flush(self):
        self.stream.flush();self.index.flush()

    def sync(self):
        self.flush()
        os.fsync(self.stream.fileno())
        os.fsync(self.index.fileno())

    def descriptor(self):
        return {'codec':CODEC,'count':len(self),'sha256':'sha256:'+self.encoded_digest.hexdigest(),
            'index_sha256':'sha256:'+self.index_digest.hexdigest(),
            'decoded_sha256':'sha256:'+self.decoded_digest.hexdigest()}

    def read_raw(self,index):
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        self.flush()
        frame=os.pread(self.stream.fileno(),self.offsets[index+1]-self.offsets[index],self.offsets[index])
        return decode_row(frame)

    def close(self):
        if not self.stream.closed:
            self.sync();self.stream.close();self.index.close()

    def __del__(self):
        for name in ('stream','index'):
            stream=getattr(self,name,None)
            if stream is not None:stream.close()


def decode_row(frame):
    import zstandard
    try:
        parameters=zstandard.get_frame_parameters(frame)
        if not parameters.has_checksum or parameters.dict_id:
            raise ValueError('native compressed row lacks its required checksum or uses an external dictionary')
        raw=zstandard.ZstdDecompressor().decompress(frame,allow_extra_data=False)
    except zstandard.ZstdError as exc:
        raise ValueError('native compressed row is corrupt or truncated') from exc
    _row_bytes(raw)
    return raw


def read_offsets(path,*,count=None):
    path=Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('native compressed history index is absent or symlinked')
    with path.open('rb',buffering=64*1024) as stream:
        if stream.read(len(INDEX_MAGIC))!=INDEX_MAGIC:
            raise ValueError('native compressed history index version differs')
        remaining=path.stat().st_size-len(INDEX_MAGIC)
        if remaining<8 or remaining%8:
            raise ValueError('native compressed history has a partial uint64 index tail')
        values=array('Q');values.fromfile(stream,remaining//8)
    if sys.byteorder!='little':values.byteswap()
    if count is not None and (type(count) is not int or count<0 or len(values)!=count+1):
        raise ValueError('native compressed history row count differs from its index')
    if values[0]!=0 or any(b<=a for a,b in zip(values,values[1:])):
        raise ValueError('native compressed history offsets are not consecutive nonempty frame ranges')
    return values


class IndexedZstdReader:
    def __init__(self,path,*,count,sha256,index_sha256,decoded_sha256):
        self.path=Path(path);self.index_path=index_path(path)
        if (self.path.is_symlink() or not self.path.is_file()
                or file_hash(self.path)!=sha256 or file_hash(self.index_path)!=index_sha256):
            raise ValueError('native compressed history data/index content hash differs')
        self.offsets=read_offsets(self.index_path,count=count)
        self.stream=self.path.open('rb',buffering=64*1024)
        self.index=self.index_path.open('rb',buffering=64*1024)
        self.identities=[os.fstat(s.fileno()) for s in (self.stream,self.index)]
        if self.offsets[-1]!=self.identities[0].st_size:
            raise ValueError('native compressed history has an unindexed or truncated frame tail')
        digest=hashlib.sha256()
        for index in range(len(self)):
            raw=self.read_raw(index,check=False)
            def reject_constant(value):
                raise ValueError('nonfinite native compressed JSON row: '+value)
            if not isinstance(json.loads(raw,parse_constant=reject_constant),dict):
                raise TypeError('native compressed history row must be an object')
            digest.update(raw)
        if 'sha256:'+digest.hexdigest()!=decoded_sha256:
            raise ValueError('decoded native history checksum differs')
        self.sha256,self.index_sha256,self.decoded_sha256=sha256,index_sha256,decoded_sha256
        self.check()

    def __len__(self):
        return len(self.offsets)-1

    def check(self):
        fields=lambda value:(value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns)
        for stream,path,identity in zip((self.stream,self.index),(self.path,self.index_path),self.identities,strict=True):
            if fields(os.fstat(stream.fileno()))!=fields(identity) or fields(path.stat(follow_symlinks=False))!=fields(identity):
                raise ValueError('verified compressed native history changed after opening')

    def read_raw(self,index,*,check=True):
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        if check:self.check()
        return decode_row(os.pread(self.stream.fileno(),self.offsets[index+1]-self.offsets[index],self.offsets[index]))

    def __del__(self):
        for name in ('stream','index'):
            stream=getattr(self,name,None)
            if stream is not None:stream.close()


def compressed_descriptor(path,*,count=None):
    path=Path(path);idx=index_path(path)
    offsets=read_offsets(idx,count=count)
    digest=hashlib.sha256()
    with path.open('rb',buffering=64*1024) as stream:
        if offsets[-1]!=path.stat().st_size:
            raise ValueError('native compressed history has an unindexed or truncated tail')
        for begin,end in zip(offsets,offsets[1:]):
            digest.update(decode_row(os.pread(stream.fileno(),end-begin,begin)))
    return {'codec':CODEC,'count':len(offsets)-1,'sha256':file_hash(path),
        'index_sha256':file_hash(idx),'decoded_sha256':'sha256:'+digest.hexdigest()}
