"""The exposed pick prefix retains the original skill boundary and refusal."""
from types import SimpleNamespace
import copy
import numpy as np
import pytest

from logistics_benchmark import scripted


def cell_for(result, *, visible=True):
    frame = SimpleNamespace(rgb=np.zeros((12, 14, 3), dtype=np.uint8),
        labels=np.full((12, 14), 7 if visible else 0, dtype=np.int32),
        depth=np.ones((12, 14), dtype=float))
    calls = []
    def skill(name, arguments):
        calls.append((name, copy.deepcopy(arguments)))
        return result
    cell = SimpleNamespace(backend=SimpleNamespace(snapshot=lambda: frame),
        label_ids={'parcel_target': 7}, skill=skill)
    return cell, calls


@pytest.mark.parametrize('hand', ['left', 'right'])
def test_single_hand_pick_returns_original_verified_pick_result_without_sorting(hand):
    result = {'skill': 'pick', 'code': 'OK', 'message': 'source verified carry',
              'evidence': {'side': hand, 'native_sample': 'source-sample'}}
    cell, calls = cell_for(result)
    returned = scripted.single_hand_pick(cell, 'parcel_target', hand=hand)
    assert returned is result
    assert len(calls) == 1 and calls[0][0] == 'pick'
    assert calls[0][1]['hand'] == hand
    assert all(0 <= value <= 1000 for value in calls[0][1]['point_normalized_1000'])


@pytest.mark.parametrize('code', ['NO_GRASP', 'UNREACHABLE', 'LIFT_NOT_VERIFIED', 'CARRY_CLEARED'])
def test_single_hand_pick_propagates_source_refusal_without_fallback_or_retirement(code):
    result = {'skill': 'pick', 'code': code, 'message': 'original native refusal',
              'evidence': {'source': 'source-readback'}}
    cell, calls = cell_for(result)
    with pytest.raises(scripted.ScriptError) as failure:
        scripted.single_hand_pick(cell, 'parcel_target')
    assert code in str(failure.value)
    assert failure.value.verdict['evidence']['skill_result'] == result
    assert failure.value.verdict['evidence']['sorting_continuation_started'] is False
    assert len(calls) == 1 and calls[0][0] == 'pick'


def test_single_hand_pick_requires_current_visible_target_before_any_skill():
    cell, calls = cell_for({'code': 'OK'}, visible=False)
    with pytest.raises(scripted.ScriptError, match='visible semantic pixel'):
        scripted.single_hand_pick(cell, 'parcel_target')
    assert calls == []


def test_single_hand_pick_rejects_invalid_hand_without_action():
    cell, calls = cell_for({'code': 'OK'})
    with pytest.raises(ValueError, match='left or right'):
        scripted.single_hand_pick(cell, 'parcel_target', hand='both')
    assert calls == []


def test_native_facade_exposes_only_guarded_pick_prefix(tmp_path):
    from fede.eal.offline_cap import SortingDataEngineAPI
    result = {'code': 'OK', 'skill': 'pick', 'message': 'source verified carry'}
    cell, calls = cell_for(result)
    cell.objects = {'parcel_target': {}}
    owner = SimpleNamespace(native=SimpleNamespace(time=0.))
    api = SortingDataEngineAPI(owner, cell, {'robot_profile': {'id': 'g1_dex3'}}, tmp_path)
    assert api.primitive('single_hand_pick', 'parcel_target', hand='left') is result
    assert calls[0][0] == 'pick' and calls[0][1]['hand'] == 'left'


def test_tiago_cannot_use_g1_guarded_pick_prefix(tmp_path):
    from fede.eal.offline_cap import SortingDataEngineAPI
    cell, calls = cell_for({'code': 'OK'})
    cell.objects = {'parcel_target': {}}
    api = SortingDataEngineAPI(SimpleNamespace(native=SimpleNamespace(time=0.)), cell,
        {'robot_profile': {'id': 'pal_tiago_dual'}}, tmp_path)
    with pytest.raises(ValueError, match='unavailable for TIAGo'):
        api.primitive('single_hand_pick', 'parcel_target')
    assert calls == []
