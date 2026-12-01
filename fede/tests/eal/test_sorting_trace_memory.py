"""Lossless trace compaction contracts; these CPU checks are not native pilots."""
from copy import deepcopy
import json
import math
from pathlib import Path

import pytest

from fede.eal.backends.isaac_sorting import NativeSortingTrace
from fede.eal.comparison import budget_for
from fede.eal.native_budget import NativeBudgetExceeded, NativeBudgetGuard


def _state(tick, *, controller=0, integer=False, negative_zero=False):
    return {"physics": {"time": tick * .01, "qpos": [0.] * 7 + [0 if integer else (-0. if negative_zero else 0.)],
                        "qvel": [0.] * 7, "objects": {"parcel": {"name": "parcel", "pose": [1., 2., 3.]}},
                        "logistics_cycle": {"events": []}}, "controller": {"cycle": controller}}


def _edge(tick, pre=None, post=None):
    return [
        {"phase": "begin", "physics_tick": tick, "pre": pre or _state(tick),
         "requested": {"joint_efforts": [1.]}, "clipped": {"joint_efforts": [1.]}, "source": "test"},
        {"phase": "applied", "physics_tick": tick, "applied": {"joint_efforts": [1.]}},
        {"phase": "commit", "physics_tick": tick, "physics_tick_end": tick + 1, "post": post or _state(tick + 1)}]


def test_native_edge_and_canonical_world_json_bytes_are_unchanged():
    trace = NativeSortingTrace("lossless")
    expected_edges, expected_worlds = [], []
    for tick in range(5):
        rows = _edge(tick, _state(tick, controller=tick // 2), _state(tick + 1, controller=tick // 2))
        if not expected_worlds:
            expected_worlds.append(deepcopy(rows[0]["pre"]))
        expected_worlds.append(deepcopy(rows[-1]["post"]))
        expected_edges.append(dict(zip(("begin", "applied", "commit"), deepcopy(rows))))
        for row in rows:
            trace(row)
    for sort_keys in (True, False):
        options = {"sort_keys": sort_keys, "separators": (",", ":"), "allow_nan": False}
        assert json.dumps(trace.raw_edges, **options) == json.dumps(expected_edges, **options)
        assert json.dumps([o["world_fact"] for o in trace.observations], **options) == json.dumps(expected_worlds, **options)


def test_retained_world_is_immutable_but_public_copies_and_future_state_are_isolated():
    class MutatingEvaluator:
        def observe(self, physics):
            physics["qpos"][-1] = 999.
    trace = NativeSortingTrace("isolated", evaluator=MutatingEvaluator())
    rows = _edge(0)
    for row in rows:
        trace(row)
    retained = trace.observations[-1]["world_fact"]
    assert retained is trace.raw_edges[-1]["commit"]["post"]
    assert retained["physics"]["qpos"][-1] == 0.
    with pytest.raises(TypeError, match="immutable"):
        retained["physics"]["qpos"][-1] = 4.
    with pytest.raises(TypeError, match="immutable"):
        retained["physics"].update(time=99.)
    public = deepcopy({"observations": trace.observations, "native_edges": trace.raw_edges})
    assert type(public["observations"][-1]["world_fact"]) is dict
    public["observations"][-1]["world_fact"]["physics"]["qpos"][-1] = 42.
    rows[-1]["post"]["physics"]["qpos"][-1] = 43.
    for row in _edge(1):
        trace(row)
    assert retained["physics"]["qpos"][-1] == 0.
    assert trace.observations[-1]["world_fact"]["physics"]["qpos"][-1] == 0.
    assert trace.raw_edges[1]["begin"]["pre"] is retained
    assert trace.observations[0]["world_fact"]["physics"]["objects"] is retained["physics"]["objects"]


def test_dedup_preserves_integer_float_signed_zero_and_mapping_order():
    trace = NativeSortingTrace("numeric")
    before = _state(0, integer=True)
    after = _state(1, negative_zero=True)
    after["controller"] = {"second": 2, "first": 1}
    for row in _edge(0, before, after):
        trace(row)
    assert type(trace.observations[0]["world_fact"]["physics"]["qpos"][-1]) is int
    value = trace.observations[1]["world_fact"]["physics"]["qpos"][-1]
    assert type(value) is float and math.copysign(1., value) == -1.
    assert json.dumps(trace.raw_edges[0]["commit"]["post"]) == json.dumps(after)


def test_declined_native_begin_keeps_original_budget_exception_and_no_uncertain_physics():
    from tests.eal.test_sorting_native_edges import bare_backend
    native = bare_backend()
    native._native_boundary_state = lambda: _state(round(native.time / .01))
    config = json.loads(Path("configs/eal/aspire_cap_comparison_v1.json").read_text())
    budget = budget_for(config, "logistics_sorting", 1, 100)
    budget.update(native_commands=1, physics_ticks=1, sim_seconds=.01)
    trace = NativeSortingTrace("budget")
    trace.budget_guard = NativeBudgetGuard(budget)
    native.set_native_edge_sink(trace)
    native._submit_native_tick([1.], [1.], control_boundary=False)
    with pytest.raises(NativeBudgetExceeded):
        native._submit_native_tick([1.], [1.], control_boundary=False)
    assert native.time == .01
    assert trace.complete() and len(trace.actions) == 1
    assert not trace.uncertain_tail and trace.pending is None


def test_fast_detachment_preserves_alias_cycles_numeric_types_and_custom_copy_hooks():
    class Number(int):
        pass
    class Extension:
        def __deepcopy__(self, memo):
            return {'extension_copy': True}
    class MappingSubclass(dict):
        def __deepcopy__(self, memo):
            return {'mapping_hook': True}
    shared = [0, 0., -0., True, None, '箱子', Number(4), Extension(), MappingSubclass(a=1)]
    original = {'left': shared, 'right': shared}
    original['self'] = original
    detached = NativeSortingTrace._detach(original)
    assert detached is not original and detached['self'] is detached
    assert detached['left'] is detached['right'] and detached['left'] is not shared
    assert [type(value) for value in detached['left'][:6]] == [int, float, float, bool, type(None), str]
    assert math.copysign(1., detached['left'][2]) == -1.
    assert type(detached['left'][6]) is Number
    assert detached['left'][7:] == [{'extension_copy': True}, {'mapping_hook': True}]
    memo = {}
    assert NativeSortingTrace._detach(original, memo) is NativeSortingTrace._detach(original, memo)
    assert any(value is original for value in memo[id(memo)])
    assert any(value is shared for value in memo[id(memo)])


def test_journal_mutation_cannot_change_input_or_retained_channels():
    captured = []
    def journal(row):
        if row['phase'] in {'begin', 'commit'}:
            state = row['pre'] if row['phase'] == 'begin' else row['post']
            captured.append(state)
            state['physics']['qpos'][-1] = 999.
    trace = NativeSortingTrace('isolated-journal', journal=journal)
    rows = _edge(0)
    for row in rows:
        trace(row)
    assert len(captured) == 2
    assert rows[0]['pre']['physics']['qpos'][-1] == 0.
    assert rows[-1]['post']['physics']['qpos'][-1] == 0.
    assert trace.observations[0]['world_fact']['physics']['qpos'][-1] == 0.
    assert trace.observations[-1]['world_fact']['physics']['qpos'][-1] == 0.
    assert trace.observations[-1]['robot_observable']['joint_positions'][-1] == 0.


def test_freezing_allocates_only_changed_containers_without_rewriting_previous_state():
    trace = NativeSortingTrace('structural-sharing')
    old = trace._freeze_state({'first': {'nested': [1., 2., 3.]}, 'last': [0., {'value': 1}]})
    assert trace._freeze_state(deepcopy(old), old) is old
    current = deepcopy(old)
    current['last'][1]['value'] = 2
    newer = trace._freeze_state(current, old)
    assert newer is not old and newer['first'] is old['first']
    assert newer['last'] is not old['last'] and newer['last'][1] is not old['last'][1]
    assert old['last'][1]['value'] == 1 and newer['last'][1]['value'] == 2
    assert json.dumps(newer) == json.dumps(current)
