"""The fast native edge handoff retains the legacy JSON boundary contract."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from fede.eal.scenes.embodiments import BENCHMARK

sys.path.insert(0, str(BENCHMARK / "src"))
from logistics_benchmark.runtime.backends.isaac import IsaacBackend
from logistics_benchmark.runtime.backends.native_json import OWNED_NATIVE_JSON, detach_native_json


def legacy(value):
    def encode(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Native evidence is not JSON: {type(item).__name__}")
    return json.loads(json.dumps(value, default=encode, allow_nan=False))


@pytest.mark.parametrize("value", [
    {"zero": -0., "int": 0, "unicode": "周转箱\ud800", "values": (None, True, False, 3, 2.5)},
    {"array": np.arange(12, dtype=np.float32).reshape(2, 2, 3), "scalar": np.float32(.3)},
    {"array": np.array(3), "int": np.int64(20), "bool": np.bool_(False), "str": np.str_("a")},
    {1: "old", "1": "new", None: "null", True: "true", -0.: "zero", 2.5: "float"},
    {"object_array": np.array([{"a": [1., 2.]}, None], dtype=object)},
    {"empty": np.empty((0, 3)), "void": np.array((3, 4.), dtype="i4,f8")[()]},
])
def test_exact_json_types_key_order_precision_and_numpy_conversions(value):
    expected, actual = legacy(value), detach_native_json(value)
    assert json.dumps(actual, ensure_ascii=True, allow_nan=False) == json.dumps(expected, ensure_ascii=True, allow_nan=False)
    def builtins_only(item):
        assert type(item) in {dict, list, str, bool, int, float, type(None)}
        if isinstance(item, dict):
            assert all(type(key) is str for key in item)
            for value in item.values():
                builtins_only(value)
        elif isinstance(item, list):
            for value in item:
                builtins_only(value)
    builtins_only(actual)


@pytest.mark.parametrize("value", [float("nan"), np.array([np.inf]), np.float32(-np.inf),
                                   {float("nan"): 1}, {np.int64(1): 2}, {"bad": object()}, {"complex": 1j}])
def test_bad_evidence_rejected_with_same_exception_type(value):
    with pytest.raises((ValueError, TypeError)) as expected:
        legacy(value)
    with pytest.raises(type(expected.value)):
        detach_native_json(value)


def test_mutable_aliases_and_cycles_keep_json_roundtrip_semantics():
    shared = {"a": [np.array([1., 2.])]}
    incoming = {"first": shared, "second": shared}
    result = detach_native_json(incoming)
    result["first"]["a"][0][0] = 99
    assert result["second"]["a"][0][0] == 1.
    assert shared["a"][0][0] == 1.
    incoming["cycle"] = incoming
    with pytest.raises(ValueError, match="Circular reference"):
        detach_native_json(incoming)


class OwnedSink:
    native_owned_record_protocol = OWNED_NATIVE_JSON

    def __init__(self):
        self.rows = []

    def accept_owned_native_record(self, row):
        self.rows.append(row)

    def __call__(self, row):
        raise AssertionError("owned protocol should select the ownership handoff")


def test_owned_and_generic_native_emit_have_identical_detached_payloads():
    array = np.array([1., 2.])
    controller = {"positions": [array], "phase": ["move"]}
    owned, generic = OwnedSink(), []
    native = IsaacBackend.__new__(IsaacBackend)
    native._native_edge_sink = generic.append
    native._native_emit("commit", 4, post={"controller": controller})
    native._native_edge_sink = owned
    native._native_emit("commit", 4, post={"controller": controller})
    assert json.dumps(owned.rows) == json.dumps(generic)
    array[:] = 99
    controller["phase"].append("later")
    assert owned.rows[0]["post"]["controller"] == {"positions": [[1., 2.]], "phase": ["move"]}
    owned.rows[0]["post"]["controller"]["positions"][0][0] = 42
    assert generic[0]["post"]["controller"]["positions"][0][0] == 1.


def test_invalid_owned_payload_never_reaches_sink():
    native = IsaacBackend.__new__(IsaacBackend)
    native._native_edge_sink = OwnedSink()
    with pytest.raises(ValueError):
        native._native_emit("begin", 4, requested={"joint_efforts": np.array([np.nan])})
    assert native._native_edge_sink.rows == []
