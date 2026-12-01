"""Synthetic force histories prove temporal measurements, never native tasks."""
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'assets/real2sim/logistics_sorting_benchmark/src'))
from logistics_benchmark.judgement.contact import ContactTracker, classify_contact
from logistics_benchmark.judgement.contact_timing import PROTOCOL, RobustBuckets, validate_window
from logistics_benchmark.judgement.profiles import load_profile
from logistics_benchmark.runtime.backends.isaac import aggregate_robot_environment_contacts

PROFILE=load_profile('realistic_v1')


def window(forces, *, start=0, hz=1000):
    ticks=[{'time':(start+i+1)/hz,'pairs':[{'link':'left_hand_thumb','group':'finger','entity':'fixture',
        'part':'wall','force_n':float(f),'min_separation_m':None}] if f else []} for i,f in enumerate(forces)]
    return aggregate_robot_environment_contacts(ticks,dt=1/hz,end_physics_tick=start+len(forces))


def feed(tracker,data,*,offset=0):
    return tracker.observe({'time':data['timing']['engine_end_time_s']+offset,
        'physics_tick':data['timing']['end_physics_tick']+round(offset/data['timing']['tick_dt_s']), 'robot_environment_contacts':data})


def test_1000hz_five_native_ticks_are_5ms_and_005Ns_for_10N():
    data=window([10]*5)
    tracker=ContactTracker(PROFILE,require_native_timing=True)
    feed(tracker,data)
    result,=tracker.finish()
    assert result['duration_s']==pytest.approx(.005)
    assert result['max_50ms_impulse_ns']==pytest.approx(.05)
    assert result['level']=='L0'
    assert result['robust_force_basis']==PROTOCOL['robust_force_basis']


def test_repeated_latest_window_does_not_repeat_impulse_dwell_or_robust_samples():
    tracker=ContactTracker(PROFILE,require_native_timing=True);data=window([10]*5)
    for i in range(5):feed(tracker,copy.deepcopy(data),offset=i*.001)
    result,=tracker.finish()
    assert result['duration_s']==pytest.approx(.005) and result['max_50ms_impulse_ns']==pytest.approx(.05)


@pytest.mark.parametrize('change',['conflict','reorder','overlap','gap','missing','clock','force_length','impulse','scope'])
def test_invalid_or_conflicting_native_windows_fail_closed(change):
    tracker=ContactTracker(PROFILE,require_native_timing=True);first=window([10]*5);feed(tracker,first)
    next_data=window([10]*5,start=5)
    if change=='conflict':next_data=copy.deepcopy(first);next_data['pairs'][0]['peak_n']+=1
    elif change=='reorder':feed(tracker,next_data);next_data=first
    elif change=='overlap':next_data=window([10]*5,start=4)
    elif change=='gap':next_data=window([10]*5,start=6)
    elif change=='missing':next_data.pop('timing')
    elif change=='clock':next_data['timing']['elapsed_s']*=4
    elif change=='force_length':next_data['pairs'][0]['force_ticks_n'].pop()
    elif change=='impulse':next_data['pairs'][0]['impulse_ns']*=4
    elif change=='scope':next_data=window([10]*5,start=5,hz=120)
    now=max(.020,next_data.get('timing',{}).get('end_time_s',0))
    with pytest.raises(ValueError):tracker.observe({'time':now,'physics_tick':round(now/.001),'robot_environment_contacts':next_data})


def test_legacy_metadata_absent_250hz_five_tick_20ms_semantics_remain_exact():
    timed=window([10]*5,hz=250)
    legacy=copy.deepcopy(timed);legacy.pop('timing')
    a,b=ContactTracker(PROFILE),ContactTracker(PROFILE)
    feed(a,timed);b.observe({'time':.02,'robot_environment_contacts':legacy})
    x,=a.finish();y,=b.finish()
    for key in ('level','duration_s','max_50ms_impulse_ns','robust_peak_n','mean_n','peak_n'):
        assert x[key]==pytest.approx(y[key]) if isinstance(x[key],float) else x[key]==y[key]
    assert x['duration_s']==pytest.approx(.02)


def test_diagnostic_120hz_five_samples_are_41p667ms_and_cannot_qualify_250hz_robust():
    data=window([10]*5,hz=120)
    assert data['timing']['elapsed_s']==pytest.approx(5/120)
    assert data['timing']['scope']=='diagnostic_insufficient_250hz_resolution'
    tracker=ContactTracker(PROFILE);feed(tracker,data);result,=tracker.finish()
    assert result['duration_s']==pytest.approx(5/120) and result['measurement_formal'] is False
    with pytest.raises(ValueError,match='resolution'):validate_window(data,require_formal=True)


def run_force_history(forces,chunk=5,start=0):
    tracker=ContactTracker(PROFILE,require_native_timing=True)
    for i in range(0,len(forces),chunk):feed(tracker,window(forces[i:i+chunk],start=start+i))
    return tracker.finish()[0]


def test_robust_keeps_three_complete_4ms_buckets_across_5ms_window_boundaries():
    result=run_force_history([40]*12)
    assert result['robust_peak_n']==pytest.approx(40) and result['level']=='L2'
    result=run_force_history([0]*4+[40]*8+[0]*4)
    assert result['robust_peak_n']==pytest.approx(40) and result['level']=='L2'


def test_single_1ms_peak_is_not_three_250hz_samples_and_all_native_impulse_is_retained():
    result=run_force_history([0]*4+[100]+[0]*11)
    assert result['robust_peak_n']==0 and result['level']=='L0'
    assert result['max_50ms_impulse_ns']==pytest.approx(.1)


def test_partial_4ms_bucket_never_pretends_to_cover_unknown_preceding_ticks():
    timing=window([40]*2,start=2)['timing']
    buckets=RobustBuckets()
    assert buckets.feed([40]*2,timing)==0
    assert list(buckets.history)==[]
    assert buckets.feed([40]*8,window([40]*8,start=4)['timing'])==0  # Only2complete buckets.
    assert buckets.feed([40]*4,window([40]*4,start=12)['timing'])==pytest.approx(40)


def test_formal_sorting_contract_requires_new_protocol_and_rejects_120_60_diagnostic(tmp_path,monkeypatch):
    from fede.eal.scenes.catalog import sorting_runtime_contract
    from tools.run_eal_sorting_native import verify_sorting_runtime_contract,verify_sorting_startup
    from test_sorting_startup_clock import measured
    contract=sorting_runtime_contract()
    assert (contract['physics_hz'],contract['control_hz'],contract['policy_hz'])==(1000,250,50)
    assert contract['contact_measurement']==PROTOCOL
    wrong=copy.deepcopy(contract);wrong.update(physics_hz=120,control_hz=60)
    with pytest.raises(ValueError,match='initialization contract differs'):
        verify_sorting_runtime_contract({'initialization':wrong},tmp_path)
    evidence,old_contract=measured();old_contract['contact_measurement']=PROTOCOL
    native=SimpleNamespace(_startup_settle_evidence=evidence,latest_robot_environment_contacts=window([0]*5))
    assert verify_sorting_startup(native,old_contract)['contact_measurement']==PROTOCOL
    native.latest_robot_environment_contacts={'valid':True,'ticks':5,'pairs':[]}
    with pytest.raises(ValueError,match='timing protocol'):verify_sorting_startup(native,old_contract)


def test_stale_latest_window_and_hidden_peak_underreporting_are_rejected():
    data=window([10]*5);tracker=ContactTracker(PROFILE,require_native_timing=True)
    feed(tracker,data)
    with pytest.raises(ValueError,match='stale'):feed(tracker,data,offset=.006)
    data=window([10]*5);data['pairs'][0]['peak_n']=0.
    with pytest.raises(ValueError,match='force ticks'):feed(ContactTracker(PROFILE),data)


def test_native_partial_windows_cannot_be_replaced_with_legacy_zero_tick_metadata():
    tracker=ContactTracker(PROFILE,require_native_timing=True)
    with pytest.raises(ValueError,match='metadata'):
        tracker.observe({'time':0.,'robot_environment_contacts':{'valid':True,'ticks':0,'pairs':[]}})


def test_new_measurement_cannot_loosen_frozen_threshold_numbers():
    expected=json.loads((ROOT/'assets/real2sim/logistics_sorting_benchmark/tasks/judgement/realistic_v1.json').read_text())['contact']
    assert PROFILE['contact']==expected
    assert PROFILE['contact']['robust_peak_ticks']==3
    assert PROFILE['contact']['impulse_window_s']==.05


@pytest.mark.parametrize('field,value', [('end_time_s',.02),('engine_end_time_s',.02),('valid',False),('nan_impulse',float('nan'))])
def test_window_time_is_bound_to_physical_ticks_and_impulse_is_finite(field,value):
    data=window([10]*5)
    if field=='valid':data['valid']=value
    elif field=='nan_impulse':data['pairs'][0]['impulse_ns']=value
    else:data['timing'][field]=value
    with pytest.raises(ValueError):validate_window(data,require_formal=True)


def test_sdk_float32_engine_clock_is_retained_but_cannot_change_canonical_contact_duration():
    import struct
    dt=struct.unpack('f',struct.pack('f',.001))[0]
    data=window([10]*5,start=100000)
    data['timing']['engine_end_time_s']=100005*dt
    assert data['timing']['end_time_s']==100.005
    validate_window(data,require_formal=True)
    tracker=ContactTracker(PROFILE,require_native_timing=True);feed(tracker,data)
    result,=tracker.finish()
    assert result['duration_s']==pytest.approx(.005)
    assert result['max_50ms_impulse_ns']==pytest.approx(.05)


def test_legacy_zero_tick_empty_row_retains_original_contact_close_behavior():
    legacy=window([10]*5,hz=250);legacy.pop('timing')
    tracker=ContactTracker(PROFILE)
    tracker.observe({'time':.02,'robot_environment_contacts':legacy})
    closed=tracker.observe({'time':.1,'robot_environment_contacts':{'valid':True,'ticks':0,'pairs':[]}})
    assert len(closed)==1 and closed[0]['duration_s']==pytest.approx(.02)
