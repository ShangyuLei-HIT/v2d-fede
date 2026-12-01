"""Lossless compact storage tests; no fixture represents native execution."""
from copy import deepcopy
import json
import math

import pytest

from fede.eal.native_compact_json import CODEC
from fede.eal.native_history_stream import (
    AppendCompactJsonlSequence, VerifiedCompactJsonlSequence, COMPACT_ROW_SCHEMA,
    COMPACT_KEYFRAME_INTERVAL, history_hash,
)
from fede.eal.native_indexed_zstd import IndexedZstdWriter
from fede.eal.adapters.base import canonical_hash


def logical(index):
    return {'last': {'constant': list(range(40)), 'number': index},
            'first': [index, float(index), -0., True, None, '箱子']}


def test_checkpoints_random_access_and_mutable_views_preserve_exact_logical_values(tmp_path):
    capture = AppendCompactJsonlSequence(tmp_path / 'rows.jsonl')
    expected = [logical(index) for index in range(2 * COMPACT_KEYFRAME_INTERVAL + 4)]
    for row in expected:
        capture.append(deepcopy(row))
    view = capture.snapshot()
    assert view.offset_count == len(expected) + 1
    for index in (0, 127, 128, 129, 259, -1, 1, 258):
        assert json.dumps(view[index], ensure_ascii=False) == json.dumps(expected[index], ensure_ascii=False)
    assert list(view) == expected
    assert history_hash(view, normalise=False) == canonical_hash(expected)
    iterator = iter(view)
    detached = next(iterator)
    detached['last']['constant'][0] = 999
    assert next(iterator)['last']['constant'][0] == 0
    assert view[0]['last']['constant'][0] == 0
    assert type(view[0]['first'][0]) is int and type(view[0]['first'][1]) is float
    assert math.copysign(1., view[0]['first'][2]) == -1.
    for index in (0, 128, 256):
        envelope = json.loads(view._reader.read_raw(index))
        assert envelope['base'] is None and envelope['patch'][0] == 'v'


def test_later_caller_mutation_cannot_rewrite_a_flushed_delta_base(tmp_path):
    capture = AppendCompactJsonlSequence(tmp_path / 'rows.jsonl')
    first, second, third = logical(0), logical(1), logical(2)
    capture.append(first)
    capture.append(second)  # first is now immutable on disk
    first['last']['constant'][0] = 999
    capture.append(third)
    second['last']['constant'][1] = 888
    assert list(capture.snapshot()) == [logical(0), logical(1), logical(2)]


def test_empty_stream_has_no_synthetic_native_row(tmp_path):
    capture = AppendCompactJsonlSequence(tmp_path / 'empty.jsonl')
    view = capture.snapshot()
    assert list(view) == [] and len(view) == 0
    assert view.path.stat().st_size == 0
    assert history_hash(view, normalise=False) == canonical_hash([])
    with pytest.raises(IndexError):
        view[0]


@pytest.mark.parametrize('damage', ['checkpoint_base', 'missing_base', 'index_gap', 'invalid_patch'])
def test_valid_transport_hashes_cannot_hide_invalid_delta_chain(tmp_path, damage):
    rows = [{'schema': COMPACT_ROW_SCHEMA, 'codec': CODEC, 'index': 0, 'base': None, 'patch': ['v', logical(0)]},
            {'schema': COMPACT_ROW_SCHEMA, 'codec': CODEC, 'index': 1, 'base': 0, 'patch': None}]
    if damage == 'checkpoint_base':
        rows[0]['base'] = 0
    elif damage == 'missing_base':
        rows[1]['base'] = 9
    elif damage == 'index_gap':
        rows[1]['index'] = 2
    else:
        rows[1]['patch'] = ['l', 4, []]
    writer = IndexedZstdWriter(tmp_path / 'bad.delta.zst')
    for row in rows:
        writer.append((json.dumps(row) + '\n').encode())
    writer.close()
    descriptor = writer.descriptor()
    descriptor.pop('codec')
    with pytest.raises((ValueError, TypeError)):
        VerifiedCompactJsonlSequence(writer.path, **descriptor)
