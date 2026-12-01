"""Explicit bounded-memory native history; every original JSON fact is retained.

The streaming profile stores append-only rows and a compact byte-offset index.
Public readers are immutable file views whose individual rows are detached
ordinary dictionaries. No snapshot is substituted for an executed motor edge.
"""
from __future__ import annotations

from .timing import timing_measure

import hashlib
import json
import os
import uuid
from array import array
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path

LEGACY = "legacy_json_v1"
STREAMING = "streaming_jsonl_v2"
COMPRESSED = "streaming_zstd_v3"
COMPACT = "compact_native_v4"
ALL_COMPRESSED = "streaming_zstd_all_v5"
SCHEMA = "fede.eal.sorting_history.v2"
ZSTD_SCHEMA = "fede.eal.sorting_history.v3"
COMPACT_SCHEMA = "fede.eal.sorting_history.v4"
COMPACT_CODEC = "native_delta_zstd_rows_v1"
COMPACT_ROW_SCHEMA = "fede.eal.compact_history_row.v1"
COMPACT_KEYFRAME_INTERVAL = 128
STREAMS = {"actions": "action_edges.jsonl", "observations": "observations.jsonl",
           "events": "events.jsonl", "native_edges": "native_edges.jsonl",
           "media_delivery": "ego_delivery.jsonl", "evaluator_ego_visibility": "evaluation/ego_visibility.jsonl"}

# Reopened immutable views often validate the same capture in several gates.
# Cache only a digest obtained after a complete identity-checked traversal.
# New readers still verify every encoded/decoded byte and frame before reuse;
# no parsed row, native observation or caller-supplied receipt is trusted here.
_CANONICAL_ARRAY_HASHES = OrderedDict()
_CANONICAL_ARRAY_HASH_CACHE_LIMIT = 128


def validate_sorting_history(value):
    if value not in {LEGACY, STREAMING, COMPRESSED, COMPACT, ALL_COMPRESSED}:
        raise ValueError("unsupported sorting history profile: " + str(value))
    return value


def history_schema(profile):
    profile = validate_sorting_history(profile)
    return COMPACT_SCHEMA if profile == COMPACT else ZSTD_SCHEMA if profile in {COMPRESSED, ALL_COMPRESSED} else SCHEMA


def history_stream_paths(profile):
    paths=dict(STREAMS)
    if validate_sorting_history(profile) == COMPACT:
        return {key: value + '.delta.zst' for key, value in paths.items()}
    if profile == ALL_COMPRESSED:
        return {key: value + '.zst' for key, value in paths.items()}
    if validate_sorting_history(profile)==COMPRESSED:
        for key in ('native_edges','evaluator_ego_visibility'):
            paths[key]+='.zst'
    return paths


class JsonlSlice(Sequence):
    def __init__(self, source, selected):
        self.source, self.selected = source, selected
    def __len__(self):
        return len(self.selected)
    def __getitem__(self, index):
        if isinstance(index, slice):
            return JsonlSlice(self.source, self.selected[index])
        return self.source[self.selected[index]]
    def __iter__(self):
        for index in self.selected:
            yield self.source[index]


class VerifiedJsonlSequence(Sequence):
    """Hash-verified immutable file contents, with only uint64 offsets resident.

    Returned rows are independent mutable copies. Sharing this read-only view
    through deepcopy cannot let a caller mutate the retained native trace.
    """
    def __init__(self, path, *, sha256, count):
        self._path = Path(path)
        if self.path.is_symlink() or not self.path.is_file():
            raise ValueError("native history stream is absent or symlinked")
        self._offsets, self._digest = array("Q", [0]), hashlib.sha256()
        # Public's filesystem block size is4MiB; Python's default allocates that
        # much per open stream. Fixed64KiB buffers keep even empty logs small.
        self._stream = self.path.open("rb",buffering=64*1024)
        for raw in self._stream:
            if not raw.endswith(b"\n"):
                self._stream.close()
                raise ValueError("native history has an uncertain JSONL tail")
            self._digest.update(raw)
            self._offsets.append(self._offsets[-1]+len(raw))
        if type(count) is not int or count < 0 or len(self) != count or "sha256:"+self._digest.hexdigest() != sha256:
            self._stream.close()
            raise ValueError("native history stream content hash or row count differs")
        self._sha256 = sha256
        self._identity = os.fstat(self._stream.fileno())
        self._reuse_canonical_hash()

    def _canonical_cache_key(self):
        return (type(self), self.sha256, len(self),
                getattr(self, 'index_sha256', None), getattr(self, 'decoded_sha256', None))

    def _reuse_canonical_hash(self):
        cached = _CANONICAL_ARRAY_HASHES.get(self._canonical_cache_key())
        if cached is not None:
            self._check()
            self._canonical_array_hash = cached

    def _publish_canonical_hash(self, value):
        self._check()
        self._canonical_array_hash = value
        _CANONICAL_ARRAY_HASHES[self._canonical_cache_key()] = value
        if len(_CANONICAL_ARRAY_HASHES) > _CANONICAL_ARRAY_HASH_CACHE_LIMIT:
            _CANONICAL_ARRAY_HASHES.popitem(last=False)

    @property
    def path(self):
        return self._path

    @property
    def sha256(self):
        return self._sha256

    @property
    def offset_index_bytes(self):
        import sys
        return sys.getsizeof(self._offsets)

    @property
    def offset_count(self):
        return len(self._offsets)

    def __len__(self):
        return len(self._offsets)-1

    def _check(self):
        actual = os.fstat(self._stream.fileno())
        current = self.path.stat(follow_symlinks=False)
        fields = lambda value:(value.st_dev,value.st_ino,value.st_size,value.st_mtime_ns,value.st_ctime_ns)
        if fields(actual) != fields(self._identity) or fields(current) != fields(self._identity):
            raise ValueError("verified native history changed after opening")

    def __getitem__(self, index):
        if isinstance(index, slice):
            return JsonlSlice(self, range(len(self))[index])
        if not isinstance(index, int):
            raise TypeError("native history index must be an integer")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        self._check()
        raw = os.pread(self._stream.fileno(), self._offsets[index+1]-self._offsets[index], self._offsets[index])
        row = json.loads(raw)
        if not isinstance(row, dict):
            raise TypeError("native history row must be an object")
        return row

    def __iter__(self):
        self._check()
        canonical = None if hasattr(self, '_canonical_array_hash') else hashlib.sha256(b'[')
        count = 0
        offset, pending = 0, b""
        while offset < self._offsets[-1]:
            block = os.pread(self._stream.fileno(),1024*1024,offset)
            if not block:
                raise ValueError("verified native history was truncated")
            offset += len(block)
            lines = (pending+block).split(b"\n")
            pending = lines.pop()
            for raw in lines:
                row = json.loads(raw)
                if not isinstance(row,dict):
                    raise TypeError("native history row must be an object")
                if canonical is not None:
                    if count:canonical.update(b',')
                    canonical.update(_canonical_row_bytes(row))
                count += 1
                yield row
        if pending:
            raise ValueError("verified native history has an uncertain tail")
        self._check()
        if canonical is not None:
            canonical.update(b']')
            self._publish_canonical_hash('sha256:'+canonical.hexdigest())

    def canonical_array_hash(self):
        """Reuse a complete identity-checked traversal, never raw JSON syntax.

        A verified JSONL file may still use whitespace, unsorted keys or a
        different valid float spelling. Cache the hash of parsed canonical rows
        rather than substituting a digest of those raw bytes. Partial iteration
        never publishes this cache and every reuse rechecks file identities.
        """
        self._check()
        if not hasattr(self, '_canonical_array_hash'):
            for _ in self:
                pass
        self._check()
        return self._canonical_array_hash

    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self

    def __eq__(self, other):
        if self is other:
            return True
        if isinstance(other,VerifiedJsonlSequence) and self.sha256 == other.sha256 and len(self) == len(other):
            self._check();other._check()
            return True
        return isinstance(other, Sequence) and not isinstance(other, (str, bytes)) and len(self) == len(other) and all(a == b for a,b in zip(self,other))

    def __del__(self):
        stream = getattr(self, "_stream", None)
        if stream is not None:
            stream.close()


class AppendJsonlSequence(Sequence):
    """Private capture buffer: one mutable newest row plus an append-only file."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("xb",buffering=64*1024)
        self.offsets, self.digest = array("Q", [0]), hashlib.sha256()
        self.latest = None

    def append(self, row):
        self.flush_latest()
        self.latest = row

    @timing_measure("native.recording.history_json_flush", category="native_recording")
    def flush_latest(self):
        if self.latest is not None:
            raw = (json.dumps(self.latest, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode()
            self.stream.write(raw)
            self.stream.flush()
            self.digest.update(raw)
            self.offsets.append(self.offsets[-1]+len(raw))
            self.latest = None

    def __len__(self):
        return len(self.offsets)-1+int(self.latest is not None)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return JsonlSlice(self, range(len(self))[index])
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.latest is not None and index == len(self)-1:
            return self.latest
        with self.path.open("rb",buffering=64*1024) as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.read(self.offsets[index+1]-self.offsets[index]))

    def __iter__(self):
        with self.path.open("rb",buffering=64*1024) as stream:
            for raw in stream:
                yield json.loads(raw)
        if self.latest is not None:
            yield self.latest

    @timing_measure("native.finalization.history_json_snapshot", category="native_finalization")
    def snapshot(self):
        self.flush_latest()
        self.stream.flush()
        os.fsync(self.stream.fileno())
        return VerifiedJsonlSequence(self.path, sha256="sha256:"+self.digest.hexdigest(), count=len(self))

    def __del__(self):
        stream = getattr(self, "stream", None)
        if stream is not None:
            stream.close()


class VerifiedZstdJsonlSequence(VerifiedJsonlSequence):
    """Verified independent checksum frames, indexed without loading history."""
    def __init__(self,path,*,sha256,count,index_sha256,decoded_sha256):
        from .native_indexed_zstd import IndexedZstdReader
        self._reader=IndexedZstdReader(path,count=count,sha256=sha256,
            index_sha256=index_sha256,decoded_sha256=decoded_sha256)
        self._path,self._sha256=Path(path),sha256
        self._offsets,self._stream=self._reader.offsets,self._reader.stream
        self._reuse_canonical_hash()

    @property
    def index_path(self):
        return self._reader.index_path

    @property
    def index_sha256(self):
        return self._reader.index_sha256

    @property
    def decoded_sha256(self):
        return self._reader.decoded_sha256

    def _check(self):
        self._reader.check()

    def __getitem__(self,index):
        if isinstance(index,slice):return JsonlSlice(self,range(len(self))[index])
        row=json.loads(self._reader.read_raw(index))
        if not isinstance(row,dict):raise TypeError('native compressed history row must be an object')
        return row

    def __iter__(self):
        self._check()
        canonical = None if hasattr(self, '_canonical_array_hash') else hashlib.sha256(b'[')
        for index in range(len(self)):
            row=json.loads(self._reader.read_raw(index,check=False))
            if not isinstance(row,dict):raise TypeError('native compressed history row must be an object')
            if canonical is not None:
                if index:canonical.update(b',')
                canonical.update(_canonical_row_bytes(row))
            yield row
        self._check()
        if canonical is not None:
            canonical.update(b']')
            self._publish_canonical_hash('sha256:'+canonical.hexdigest())


class AppendZstdJsonlSequence(AppendJsonlSequence):
    def __init__(self,path):
        from .native_indexed_zstd import IndexedZstdWriter
        self.path=Path(path)
        if not str(self.path).endswith('.zst'):self.path=self.path.with_name(self.path.name+'.zst')
        self.writer=IndexedZstdWriter(self.path)
        self.offsets,self.stream=self.writer.offsets,self.writer.stream
        self.latest=None

    @timing_measure("native.recording.history_zstd_flush", category="native_recording")
    def flush_latest(self):
        if self.latest is not None:
            raw=(json.dumps(self.latest,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()
            self.writer.append(raw)
            self.latest=None

    def __getitem__(self,index):
        if isinstance(index,slice):return JsonlSlice(self,range(len(self))[index])
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        if self.latest is not None and index==len(self)-1:return self.latest
        return json.loads(self.writer.read_raw(index))

    def __iter__(self):
        for index in range(len(self)):yield self[index]

    @timing_measure("native.finalization.history_zstd_snapshot", category="native_finalization")
    def snapshot(self):
        self.flush_latest();self.writer.sync()
        descriptor=self.writer.descriptor();descriptor.pop('codec')
        return VerifiedZstdJsonlSequence(self.path,**descriptor)


def _compact_row(raw, index, previous):
    """Validate the logical base chain independently of transport checksums."""
    from .native_compact_json import CODEC, apply_delta
    value = json.loads(raw)
    if (not isinstance(value, dict) or set(value) != {'schema', 'codec', 'index', 'base', 'patch'}
            or value['schema'] != COMPACT_ROW_SCHEMA or value['codec'] != CODEC
            or type(value['index']) is not int or value['index'] != index):
        raise ValueError('compact history row schema or index differs')
    checkpoint = index % COMPACT_KEYFRAME_INTERVAL == 0
    if checkpoint:
        if value['base'] is not None or not isinstance(value['patch'], list) or value['patch'][:1] != ['v']:
            raise ValueError('compact history checkpoint must contain a complete value')
    elif type(value['base']) is not int or value['base'] != index - 1 or previous is None:
        raise ValueError('compact history delta has a missing or different base')
    row = apply_delta(None if checkpoint else previous, value['patch'])
    if not isinstance(row, dict):
        raise TypeError('compact history logical row must be an object')
    return row


class VerifiedCompactJsonlSequence(VerifiedZstdJsonlSequence):
    """Hash-bound deltas exposed as the original detached logical row sequence."""
    def __init__(self, path, **descriptor):
        super().__init__(path, **descriptor)
        self._cached_index, self._cached_row = -1, None
        previous = None
        for index in range(len(self)):
            previous = _compact_row(self._reader.read_raw(index, check=False), index, previous)
        self._check()

    def _expanded(self, index):
        if not isinstance(index, int):
            raise TypeError('compact history index must be an integer')
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        self._check()
        checkpoint = index // COMPACT_KEYFRAME_INTERVAL * COMPACT_KEYFRAME_INTERVAL
        if checkpoint <= self._cached_index <= index:
            start, previous = self._cached_index + 1, self._cached_row
        else:
            start, previous = checkpoint, None
        for number in range(start, index + 1):
            previous = _compact_row(self._reader.read_raw(number, check=False), number, previous)
        self._cached_index, self._cached_row = index, previous
        return previous

    def __getitem__(self, index):
        from .native_compact_json import clone_json
        if isinstance(index, slice):
            return JsonlSlice(self, range(len(self))[index])
        return clone_json(self._expanded(index))

    def __iter__(self):
        from .native_compact_json import clone_json
        self._check()
        canonical = None if hasattr(self, '_canonical_array_hash') else hashlib.sha256(b'[')
        previous = None
        for index in range(len(self)):
            previous = _compact_row(self._reader.read_raw(index, check=False), index, previous)
            self._cached_index, self._cached_row = index, previous
            if canonical is not None:
                if index:
                    canonical.update(b',')
                canonical.update(_canonical_row_bytes(previous))
            yield clone_json(previous)
        self._check()
        if canonical is not None:
            canonical.update(b']')
            self._publish_canonical_hash('sha256:' + canonical.hexdigest())

    def __eq__(self, other):
        if isinstance(other, VerifiedCompactJsonlSequence) and self.sha256 == other.sha256 and len(self) == len(other):
            self._check(); other._check()
            return True
        return isinstance(other, Sequence) and not isinstance(other, (str, bytes)) and len(self) == len(other) and all(a == b for a, b in zip(self, other))


class AppendCompactJsonlSequence(AppendZstdJsonlSequence):
    """Persist changed JSON subtrees, with bounded independent checkpoints.

    owned_rows is reserved for the native trace's private records, which are
    stable after the newest row is flushed. Generic callers retain a detached
    previous row so later mutations cannot corrupt the delta base.
    """
    def __init__(self, path, *, owned_rows=False):
        path = Path(path)
        if not str(path).endswith('.delta.zst'):
            path = path.with_name(path.name + '.delta.zst')
        super().__init__(path)
        self._previous = None
        self._owned_rows = bool(owned_rows)
        self._cached_index, self._cached_row = -1, None

    @timing_measure('native.recording.history_compact_flush', category='native_recording')
    def flush_latest(self):
        if self.latest is None:
            return
        from .native_compact_json import CODEC, clone_json, encode_delta
        index = len(self.writer)
        checkpoint = index % COMPACT_KEYFRAME_INTERVAL == 0
        patch = ['v', self.latest] if checkpoint else encode_delta(self.latest, self._previous, trusted_immutable=self._owned_rows)
        envelope = {'schema': COMPACT_ROW_SCHEMA, 'codec': CODEC, 'index': index,
                    'base': None if checkpoint else index - 1, 'patch': patch}
        # Preserve dict order in replacement values and patches; canonical
        # verifier hashes are still computed from the expanded logical rows.
        raw = (json.dumps(envelope, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
        self.writer.append(raw)
        self._previous = self.latest if self._owned_rows else clone_json(self.latest)
        self.latest = None

    def __getitem__(self, index):
        from .native_compact_json import clone_json
        if isinstance(index, slice):
            return JsonlSlice(self, range(len(self))[index])
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.latest is not None and index == len(self) - 1:
            return self.latest
        checkpoint = index // COMPACT_KEYFRAME_INTERVAL * COMPACT_KEYFRAME_INTERVAL
        if checkpoint <= self._cached_index <= index:
            start, previous = self._cached_index + 1, self._cached_row
        else:
            start, previous = checkpoint, None
        for number in range(start, index + 1):
            previous = _compact_row(self.writer.read_raw(number), number, previous)
        self._cached_index, self._cached_row = index, previous
        return clone_json(previous)

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]

    @timing_measure('native.finalization.history_compact_snapshot', category='native_finalization')
    def snapshot(self):
        self.flush_latest()
        self.writer.sync()
        descriptor = self.writer.descriptor()
        descriptor.pop('codec')
        return VerifiedCompactJsonlSequence(self.path, **descriptor)


def new_history_rows(path,profile, *, owned_rows=False):
    if validate_sorting_history(profile) == COMPACT:
        return AppendCompactJsonlSequence(path, owned_rows=owned_rows)
    return AppendZstdJsonlSequence(path) if validate_sorting_history(profile) in {COMPRESSED, ALL_COMPRESSED} else AppendJsonlSequence(path)


def new_history_directory():
    root = os.environ.get("FEDE_EAL_HISTORY_SPOOL_DIR") or os.environ.get("FEDE_EAL_FRAME_SPOOL_DIR")
    if not root:
        raise ValueError("streaming native history requires an explicit Public output directory")
    path = Path(root)/("sorting_history_"+uuid.uuid4().hex)
    path.mkdir(parents=True, exist_ok=False)
    return path


def is_history_rows(value):
    return isinstance(value, (list, VerifiedJsonlSequence))


def is_disk_sequence(value):
    return isinstance(value, (VerifiedJsonlSequence, AppendJsonlSequence, JsonlSlice))


def _contains_stream(value):
    return is_disk_sequence(value) or isinstance(value, Mapping) and any(_contains_stream(v) for v in value.values())


def _canonical_row_bytes(row):
    return json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()


def canonical_chunks(value, *, normalise=True):
    """The existing canonical encoding, emitted without materializing arrays."""
    from .schema import canonical_json
    if is_disk_sequence(value):
        yield b"["
        for index,row in enumerate(value):
            if index:
                yield b"," 
            encoder = canonical_json if normalise else lambda x: json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",", ":"),allow_nan=False)
            yield encoder(row).encode()
        yield b"]"
    elif isinstance(value, Mapping):
        yield b"{"
        for index,key in enumerate(sorted(value)):
            if index:
                yield b"," 
            yield json.dumps(key,ensure_ascii=False).encode()+b":"
            yield from canonical_chunks(value[key],normalise=normalise)
        yield b"}"
    else:
        encoded = canonical_json(value) if normalise else json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",", ":"),allow_nan=False)
        yield encoded.encode()


def history_hash(value, *, normalise=True):
    if isinstance(value,VerifiedJsonlSequence) and not normalise:
        return value.canonical_array_hash()
    if not _contains_stream(value):
        if normalise:
            from .schema import sha256
        else:
            from .adapters.base import canonical_hash as sha256
        return sha256(value)
    digest = hashlib.sha256()
    for chunk in canonical_chunks(value,normalise=normalise):
        digest.update(chunk)
    return "sha256:"+digest.hexdigest()


def stream_descriptor(path, count, *, logical_path=None):
    from .scenes.contracts import file_sha256
    logical_path=str(path) if logical_path is None else str(logical_path)
    if str(path).endswith('.zst'):
        from .native_indexed_zstd import compressed_descriptor
        descriptor = compressed_descriptor(path,count=count)
        if str(path).endswith('.delta.zst'):
            descriptor['codec'] = COMPACT_CODEC
        return {'path':logical_path,'index_path':logical_path+'.idx',**descriptor}
    return {"path": logical_path, "count": count, "sha256": file_sha256(path)}


def copy_verified_history(recorder, filename, rows, *, validate_contracts=False):
    """Copy a verified capture without decoding/re-encoding every native edge.

    Capture snapshots have already verified the complete encoded/decoded stream.
    Copy both immutable files with their checksums, and check the source identity
    again after copying. This retains original JSON numbers (including signed
    zero), every edge and frame checksum. It neither trusts an arbitrary path nor
    accepts a partial index. A compressed capture can also be decoded directly
    into canonical JSONL; return None when fresh compression is required.
    """
    if not isinstance(rows, VerifiedJsonlSequence):
        return None
    compact = isinstance(rows, VerifiedCompactJsonlSequence)
    target_compact = filename.endswith('.delta.zst')
    if compact != target_compact:
        # Never copy delta envelopes into a file declared as logical JSONL,
        # or mislabel ordinary compressed rows as a compact base chain.
        return None
    compressed = isinstance(rows, VerifiedZstdJsonlSequence)
    target_compressed = filename.endswith('.zst')
    if not compressed and target_compressed:
        return None
    if getattr(recorder, '_sealed', False):
        raise ValueError('cannot copy history into a sealed recorder')
    rows._check()
    if compressed and not target_compressed:
        # v3 intentionally keeps canonical observation/action streams as JSONL
        # although the live capture spool compresses all six streams. Decode
        # exact original row bytes once; do not normalize and serialize their
        # large world_fact trees again just to produce the same JSON values.
        from .schema import validate_document
        destination = recorder._target(filename)
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with destination.open('xb', buffering=64*1024) as outgoing:
            for index in range(len(rows)):
                raw = rows._reader.read_raw(index, check=False)
                if validate_contracts:
                    row = json.loads(raw)
                    if isinstance(row.get('schema'), str) and row['schema'].startswith('fede.eal.'):
                        validate_document(row)
                outgoing.write(raw)
                digest.update(raw)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        if 'sha256:'+digest.hexdigest() != rows.decoded_sha256:
            raise ValueError('native decoded history changed while archiving capture')
        rows._check()
        return {'path':filename,'count':len(rows),'sha256':'sha256:'+digest.hexdigest()}
    if validate_contracts:
        from .schema import validate_document
        # Preserve the same schema gate as append_jsonl_batch. The normalized
        # copy is deliberately discarded: the retained original numeric values
        # need no second normalization and JSON serialization for archival.
        for row in rows:
            if isinstance(row.get('schema'), str) and row['schema'].startswith('fede.eal.'):
                validate_document(row)
    descriptor = {'path': filename, 'count': len(rows), 'sha256': rows.sha256}
    files = [(rows.path, filename, rows.sha256)]
    if compressed:
        from .native_indexed_zstd import CODEC
        descriptor.update(codec=COMPACT_CODEC if compact else CODEC, index_path=filename+'.idx',
            index_sha256=rows.index_sha256, decoded_sha256=rows.decoded_sha256)
        files.append((rows.index_path, filename+'.idx', rows.index_sha256))
    for source, relative, expected in files:
        destination = recorder._target(relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with source.open('rb', buffering=64*1024) as incoming, destination.open('xb', buffering=64*1024) as outgoing:
            for block in iter(lambda: incoming.read(1024*1024), b''):
                outgoing.write(block)
                digest.update(block)
            outgoing.flush()
            os.fsync(outgoing.fileno())
        if 'sha256:'+digest.hexdigest() != expected:
            raise ValueError('native history changed while copying verified capture')
    rows._check()
    return descriptor


def append_auxiliary_rows(recorder, filename, rows, *, batch_size=16, profile=STREAMING):
    """Versioned evaluator/audit rows have their own independent validators."""
    from .schema import canonical_json
    if type(batch_size) is not int or not 1 <= batch_size <= 1024:
        raise ValueError("auxiliary history batch size must be an integer between1 and1024")
    profile = validate_sorting_history(profile)
    if (profile in {COMPRESSED, COMPACT, ALL_COMPRESSED}) != filename.endswith('.zst') or (profile == COMPACT) != filename.endswith('.delta.zst'):
        raise ValueError('auxiliary history format differs from its declared profile')
    copied = copy_verified_history(recorder, filename, rows)
    if copied is not None:
        return copied
    if profile == COMPACT:
        if getattr(recorder, '_sealed', False):
            raise ValueError('cannot append compact rows to a sealed recorder')
        path = recorder._target(filename)
        recorder._target(filename + '.idx')
        capture = AppendCompactJsonlSequence(path)
        for row in rows:
            capture.append(row)
        capture.flush_latest()
        capture.writer.close()
        return stream_descriptor(path, len(capture), logical_path=filename)
    if profile in {COMPRESSED, ALL_COMPRESSED}:
        from .native_indexed_zstd import IndexedZstdWriter
        if not filename.endswith('.zst'):
            raise ValueError('compressed auxiliary history requires its explicit.zst physical path')
        if getattr(recorder,'_sealed',False):raise ValueError('cannot append compressed rows to a sealed recorder')
        path=recorder._target(filename);recorder._target(filename+'.idx')
        writer=IndexedZstdWriter(path)
        for index,row in enumerate(rows,1):
            writer.append((canonical_json(row)+'\n').encode())
            if index%batch_size==0:writer.sync()
        writer.close()
        return {'path':filename,'index_path':filename+'.idx',**writer.descriptor()}
    pending = []
    wrote = False
    count = 0
    for row in rows:
        count += 1
        pending.append((canonical_json(row)+"\n").encode())
        if len(pending) == batch_size:
            recorder.write_bytes(filename,b"".join(pending),append=True)
            pending.clear();wrote=True
    if pending:
        recorder.write_bytes(filename,b"".join(pending),append=True)
        wrote=True
    if not wrote:
        recorder.write_bytes(filename,b"")
    return stream_descriptor(recorder.path/filename,count,logical_path=filename)


def encode_auxiliary_streams(recorder, value, trail=(), *, profile=STREAMING):
    """Keep every per-edge replay audit row without embedding it in one JSON."""
    if is_disk_sequence(value):
        filename = "history_aux/"+".".join(trail)+".jsonl"
        if validate_sorting_history(profile) == COMPACT:filename += '.delta.zst'
        elif profile in {COMPRESSED, ALL_COMPRESSED}:filename += '.zst'
        descriptor=append_auxiliary_rows(recorder,filename,value,profile=profile)
        return {"schema":"fede.eal.history_rows.v1",**descriptor}
    if isinstance(value,dict):
        return {key:encode_auxiliary_streams(recorder,child,(*trail,key),profile=profile) for key,child in value.items()}
    return value


def _decode_auxiliary_streams(attempt, value, trail=(), *, profile=STREAMING):
    if isinstance(value,dict) and value.get("schema") == "fede.eal.history_rows.v1":
        filename = "history_aux/"+".".join(trail)+".jsonl"
        if validate_sorting_history(profile) == COMPACT:filename += '.delta.zst'
        elif profile in {COMPRESSED, ALL_COMPRESSED}:filename += '.zst'
        return _open_history_rows(attempt,{key:item for key,item in value.items() if key!='schema'},filename)
    if isinstance(value,dict):
        return {key:_decode_auxiliary_streams(attempt,child,(*trail,key),profile=profile) for key,child in value.items()}
    return value


def _open_history_rows(attempt,row,filename):
    from .native_indexed_zstd import CODEC
    fields={'path','count','sha256'}
    compressed=filename.endswith('.zst')
    compact = filename.endswith('.delta.zst')
    if compressed:fields|={'codec','index_path','index_sha256','decoded_sha256'}
    if not isinstance(row,dict) or set(row)!=fields or row.get('path')!=filename:
        raise ValueError('native history stream declaration differs from canonical path/schema')
    paths=[filename]
    if compressed:
        if row['codec'] != (COMPACT_CODEC if compact else CODEC) or row['index_path']!=filename+'.idx':
            raise ValueError('native compressed history codec or index path differs')
        paths.append(row['index_path'])
    for relative in paths:
        current=attempt
        for part in Path(relative).parts:
            current/=part
            if current.is_symlink():raise ValueError('native history stream has a symlink ancestor')
    if compressed:
        reader = VerifiedCompactJsonlSequence if compact else VerifiedZstdJsonlSequence
        return reader(attempt/filename,sha256=row['sha256'],count=row['count'],
            index_sha256=row['index_sha256'],decoded_sha256=row['decoded_sha256'])
    return VerifiedJsonlSequence(attempt/filename,sha256=row['sha256'],count=row['count'])


def load_sorting_history(attempt, *, verified=True):
    from .recorder import read_finalized
    attempt = Path(attempt).resolve()
    if verified:
        read_finalized(attempt)
    metadata = json.loads((attempt/"execution_result.json").read_text())
    descriptor = metadata.get("sorting_history")
    if descriptor is None:
        return metadata
    if (not isinstance(descriptor, dict) or set(descriptor) != {"schema", "profile", "streams"}
            or descriptor.get('profile') not in {STREAMING,COMPRESSED,COMPACT,ALL_COMPRESSED}
            or descriptor.get("schema") != history_schema(descriptor['profile'])
            or set(descriptor.get("streams", {})) != set(STREAMS)):
        raise ValueError("sorting history archive profile or streams are invalid")
    for name,filename in history_stream_paths(descriptor['profile']).items():
        row = descriptor["streams"][name]
        if name in metadata:
            raise ValueError("sorting history stream declaration differs from its canonical path")
        metadata[name]=_open_history_rows(attempt,row,filename)
    return _decode_auxiliary_streams(attempt,metadata,profile=descriptor['profile'])


def bounded_alignment(actions, *, observations, events):
    """Apply the existing edge predicates while retaining only adjacent states."""
    from .validate import check_action_alignment, ValidationError
    if len(observations) != len(actions)+1:
        raise ValidationError("streaming history requires every pre/post observation")
    event_ids = {str(row.get("event_id")) for row in events if row.get("event_id") is not None}
    previous_index, previous_tick, previous_epoch = -1, -1, None
    samples = iter(observations)
    pre = next(samples)
    count = 0
    for row,post in zip(actions,samples):
        index, start, end = int(row.get("native_action_index",-1)), int(row.get("physics_tick_start",0)), int(row.get("physics_tick_end",0))
        epoch = int(row.get("branch_epoch",0))
        if index <= previous_index or start < previous_tick or previous_epoch is not None and epoch < previous_epoch:
            raise ValidationError("streaming action indices, ticks or epochs are not monotonic")
        check_action_alignment([row],observations=[pre,post],events=None)
        if any(str(identity) not in event_ids for identity in row.get("event_ids",[])):
            raise ValidationError("streaming action has a dangling event ref")
        previous_index,previous_tick,previous_epoch,pre = index,end,epoch,post
        count += 1
    return {"status":"valid","actions":count}
