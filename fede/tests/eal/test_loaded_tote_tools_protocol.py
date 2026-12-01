"""Production protocol boundaries with small CPU SDK/physics facades.

These tests execute no simulator, physical action, IK solver or GPU planner.
Synthetic native-shaped facts exercise unchanged predicates, never certify a
native task. Old-versus-new legacy compatibility is separate recorded evidence.
"""
from pathlib import Path
import copy
import importlib.util
import json
import sys
from types import SimpleNamespace
import numpy as np
import pytest

from fede.eal import g1_exchange_policy as leaf
from fede.eal import loaded_tote_tools as thin
from fede.eal import trial_capabilities as caps
from fede.eal import tote_native_api as bridge
from fede.eal.tasks.tote_exchange import get_task_spec
from fede.eal.interactive_trial import compile_trial_program

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def synthetic_native_inputs():
    spec=get_task_spec()
    spec['regions']={
        'target_slot':{'center_xyz':[0.,0.,1.],'half_extents_xyz':[.03,.03,.02]},
        'old_tote_destination':{'center_xyz':[1.,0.,1.],'half_extents_xyz':[.1,.1,.02]}}
    ids=[spec['goal']['old_bin_id'],*spec['goal']['spare_bin_ids']]
    spec['bin_geometry']={identity:{'interior_half_extents':[.3,.2,.2]} for identity in ids}
    spec['product_geometry']={identity:{'half_extents':[.04,.04,.04]} for identity in spec['goal']['product_ids']}
    nominal=[];bins={}
    for index,identity in enumerate(ids):
        position=[float(index),0.,1.]
        nominal.append({'id':identity,'position_xyz':position,'rotation_xyzw':[0.,0.,0.,1.],
            'half_extents_xyz':[.3000240898132324,.2002172660827637,.21403823856264353],
            'grasp_sites':[{'position_local_xyz':[sign*.3000240898132324,0.,.14403823856264353],
                            'approach_xyz':[-sign,0.,0.]} for sign in [-1.,1.]]})
        bins[identity]={'position':position[:],'quaternion_xyzw':[0.,0.,0.,1.],
            'linear_velocity':[0.,0.,0.],'angular_velocity':[0.,0.,0.],
            'support_id':'target_slot' if index==0 else 'spare_stack','held_by':[]}
    public={'task_id':'tote_exchange','goal':copy.deepcopy(spec['goal']),
        'workcell':{'procedural':True,'physics_hz':1000,'nominal_totes':nominal,
                    'regions':copy.deepcopy(spec['regions']),
                    'navigation':{'bounds_xy':[[-4.,-4.],[4.,4.]],'obstacles':[],'spawn_xyz':[0.,-2.8,0.]}}}
    names=['waist_yaw_joint','waist_roll_joint','waist_pitch_joint']
    names += [side+'_'+name+'_joint' for side in ['left','right']
              for name in ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw']]
    actor={'sim_time':59.224,'joint_names':names,'joint_positions':[0.]*len(names),
        'joint_velocities':[0.]*len(names),'elevation_stations':{},
        'odometry':{'position_xyz':[0.,0.,.746],'quaternion_xyzw':[0.,0.,0.,1.],
                    'pose_window_ready':True,'pose_window_velocity_xyz':[0.,0.,0.],
                    'linear_velocity':[0.,0.,0.],'angular_velocity':[0.,0.,0.]}}
    products={identity:{'position':[.1 if i%2 else -.1,.08 if i<2 else -.08,1.],
        'quaternion_xyzw':[0.,0.,0.,1.],'damaged':False,'recoverable':True}
        for i,identity in enumerate(spec['goal']['product_ids'])}
    delivered={'sample_id':'synthetic_CPU_only','sim_time':59.224,'physics_tick':59224,
        'robot_observable':actor,'world_fact':{'physics_valid':True,'robot_fallen':False,
            'tote_exchange':{'bins':bins,'products':products}},
        'scene':{'authored_workcell_task':copy.deepcopy(public)},'task':copy.deepcopy(spec)}
    return public,delivered,{'task':spec}


PUBLIC,ACTUAL,INITIAL=synthetic_native_inputs()


def test_tiago_pickup_status_exposes_actual_source_phase_without_completing_it():
    body = SimpleNamespace(status='running', phase_index=1,
        phases=[{'name':'loaded_insert_handles'}, {'name':'loaded_lift_contact'}])
    wrapper = thin.LoadedToteToolsController(body, 'pal_tiago_dual', PUBLIC, {},
        {'tote_id':'loaded_tote'}, INITIAL['task'])
    assert wrapper.phase == 'loaded_lift_contact'
    assert wrapper.status == 'running' and wrapper.stage == 'pickup'
    assert wrapper.pickup_complete is False
    assert wrapper.report['source_pickup_controller_complete'] is False
    assert 'loaded_tools_handoff' not in wrapper.report
    assert body.status == 'running' and body.phase_index == 1


@pytest.mark.parametrize('index', [-1, 2, None, True])
def test_tiago_pickup_phase_does_not_fabricate_unknown_source_state(index):
    body = SimpleNamespace(status='running', phase_index=index,
        phases=[{'name':'loaded_insert_handles'}, {'name':'loaded_lift_contact'}])
    assert thin.LoadedToteToolsController._source_phase(body) is None


def test_pickup_phase_retains_explicit_g1_phase_and_wrapper_terminal_phase():
    body = SimpleNamespace(status='running', phase='clearance_redock_v2',
        phase_index=0, phases=[{'name':'unselected_tiago_phase'}])
    wrapper = thin.LoadedToteToolsController(body, 'g1_dex3', PUBLIC, {}, {}, INITIAL['task'])
    assert wrapper.phase == 'clearance_redock_v2'
    wrapper._fail('source_pickup_failed')
    assert wrapper.phase == 'source_pickup_failed'
    assert wrapper.source_failure['phase'] == 'clearance_redock_v2'
    assert wrapper.report['source_pickup_controller_complete'] is False


_PROGRAM=ROOT/'tools/fede/functional_alignment_programs/tote_v13.py'
consumer=SimpleNamespace(**compile_trial_program(_PROGRAM.read_text(),str(_PROGRAM),
    execution_mode='native_api_program').__globals__)

def make_controller(module=leaf,opt_in=True,full=False):
    c=(module.G1ExchangeController(copy.deepcopy(PUBLIC),native_rest_preparation=True,
                                  loaded_pickup_only=not full) if opt_in else
       module.G1ExchangeController(copy.deepcopy(PUBLIC)))
    c.grasp=module.G1ToteGraspProbe(c._public_for(c.goal['old_bin_id']))
    c.grasp.phase='navigate'
    c._navigate=lambda *args,**kwargs:(c._idle(),True)
    return c


def observation(c,time,*,rest=False,height=.746):
    d=copy.deepcopy(ACTUAL);a=d['robot_observable'];d['sim_time']=a['sim_time']=time
    a['odometry']['pose_window_ready']=True
    a['odometry']['pose_window_velocity_xyz']=[0.,0.,0.]
    a['joint_velocities']=[0.]*len(a['joint_names'])
    if rest:
        a['odometry']['position_xyz'][2]=height
        desired={n:q for values in c._pick_rest['targets'].values() for n,q in values.items()}
        a['joint_positions']=[desired.get(n,q) for n,q in zip(a['joint_names'],a['joint_positions'])]
    return d


def test_legacy_default_keeps_original_preflight_refusal_without_recovery_request():
    c=make_controller(opt_in=False)
    c.grasp.select_elevation=lambda *args:None
    assert c(copy.deepcopy(ACTUAL),PUBLIC) is None
    assert c.native_rest_preparation is False and c.loaded_pickup_only is False
    assert c.report['status']=='failed'
    assert 'rest_preparation_request' not in c.report


def test_first_protocol_is_locked_unknown_modes_reject_and_legacy_status_is_unchanged(monkeypatch):
    made=[]
    class Controller:
        def __init__(self,public,**kwargs):
            made.append(kwargs);self.phase='pick_old';self.report={'status':'running'}
        def __call__(self,*args):return {'hold_ticks':100}
    monkeypatch.setattr(leaf,'G1ExchangeController',Controller)
    delivered=copy.deepcopy(ACTUAL)
    delivered['scene']={'authored_workcell_task':copy.deepcopy(PUBLIC)}
    delivered['task']=copy.deepcopy(INITIAL['task'])
    old=caps.PlanningCapabilities('tote_exchange','g1_dex3',{'agent_profile':'offline_data_engine'})
    old.bind_observation(delivered,public_task=PUBLIC)
    old.controller_step(delivered,PUBLIC)
    assert made[-1]=={}
    assert set(old.controller_status())=={'initialized','status','failure_reason','phase',
                                        'native_task_verdict_authoritative','task_success'}
    with pytest.raises(ValueError,match='locked'):
        old.controller_step(delivered,PUBLIC,protocol='loaded_tote_tools_v1')
    new=caps.PlanningCapabilities('tote_exchange','g1_dex3',{'agent_profile':'offline_data_engine'})
    new.bind_observation(delivered,public_task=PUBLIC)
    for invalid in ['unknown',[]]:
        with pytest.raises(ValueError,match='unsupported'):
            new.controller_step(delivered,PUBLIC,protocol=invalid)
    new.controller_step(delivered,PUBLIC,protocol='loaded_tote_tools_v1')
    assert made[-1]=={'native_rest_preparation':True,'loaded_pickup_only':True}
    assert new.controller_status()['protocol']=='loaded_tote_tools_v1'
    with pytest.raises(ValueError,match='locked'):
        new.controller_step(delivered,PUBLIC)


@pytest.mark.parametrize('full',[False,True])
def test_token_consumer_handles_multiple_requests_once_and_never_retries_failure(full):
    c=make_controller(full=full);c(copy.deepcopy(ACTUAL),PUBLIC)
    first=copy.deepcopy(c.report['rest_preparation_request'])
    c.phase='pick_new';second_time=first['requested_time_s']+10.
    c._request_pick_rest(second_time,'spare_tote_01')
    second=copy.deepcopy(c.report['rest_preparation_request'])
    assert first['token']!=second['token']
    class API:
        def __init__(self):self.clock=second_time;self.calls=[];self.targets=first['joint_goals'];self.fail=False;self.reads=0
        def get_robot_state(self):
            self.reads+=1
            return {'embodiment':'g1_dex3','timestamp_s':self.clock,
                'arms':{s:{'joint_names':first['joint_names'][s],
                           'joint_positions':list(self.targets[s])} for s in ['left','right']}}
        def get_controller_metadata(self):return {'duration':{'quantum_seconds':.001}}
        def move_synchronized(self,targets,**kwargs):
            self.calls.append((copy.deepcopy(targets),kwargs));self.clock+=1.;self.targets=targets
            assert kwargs['strategy']['trajectory_planner']=='curobo'
            assert kwargs['tolerance']==.01 and kwargs['max_steps']<=300
            return {'ok':not self.fail}
    api=API();memory={}
    for request in [first,second]:
        status={'protocol':request['protocol'],'status':'running','request':request}
        assert consumer.restore_for_pending_pick(api,memory,status) is True
        assert consumer.restore_for_pending_pick(api,memory,status) is False
    assert len(api.calls)==2 and api.reads==4
    bad=copy.deepcopy(second);bad['token']+='new_failed_token';api.fail=True
    status={'protocol':bad['protocol'],'status':'running','request':bad}
    with pytest.raises(ValueError,match='did not converge'):
        consumer.restore_for_pending_pick(api,memory,status)
    with pytest.raises(ValueError,match='already failed'):
        consumer.restore_for_pending_pick(api,memory,status)
    assert len(api.calls)==3


def test_production_native_proxy_trace_preserves_accepted_mode_and_rejected_mode(tmp_path,monkeypatch):
    from fede.eal.offline_cap import CapabilityProxy
    from fede.eal.execution_engine import RobotExecutionEngine,PrimitiveTrace
    interactive=load('fede.eal._mode_trace_interactive_test',SOURCE/'src/fede/eal/interactive_trial.py')
    delivered=copy.deepcopy(ACTUAL)
    delivered['scene']={'authored_workcell_task':copy.deepcopy(PUBLIC)}
    delivered['task']=copy.deepcopy(INITIAL['task'])
    class Controller:
        def __init__(self,public,**kwargs):self.phase='pick_old';self.report={'status':'running'}
        def __call__(self,*args):return {'hold_ticks':100}
    monkeypatch.setattr(leaf,'G1ExchangeController',Controller)
    planning=caps.PlanningCapabilities('tote_exchange','g1_dex3',{'agent_profile':'offline_data_engine'})
    planning.bind_observation(delivered,public_task=PUBLIC)
    class API:
        def __init__(self):
            self.planning=planning;self._request={'agent_profile':'offline_data_engine'}
            self._observation={'physics_tick':59224,'sample_id':'CPU_fixture_only'};self.calls=[]
        def controller_step(self,*args,**kwargs):
            return bridge.ToteDataEngineAPI.controller_step(self,*args,**kwargs)
    api=API()
    driver=interactive.InteractiveTrialDriver.__new__(interactive.InteractiveTrialDriver)
    driver.native_api=api;driver.output=tmp_path/'agent_trial'
    driver.config={'task':'tote_exchange','initial_contract':{'robot':'g1_dex3'}}
    driver.execution_engine=RobotExecutionEngine(lambda *args:None,
        output_dir=driver.output/'execution_engine',trace_id_prefix='CPU_fixture_only')
    proxy=CapabilityProxy(api,trace=driver._record_native_api_trace)
    proxy.controller_step(delivered,PUBLIC,protocol='loaded_tote_tools_v1')
    with pytest.raises(ValueError,match='locked'):
        proxy.controller_step(delivered,PUBLIC,protocol='native_rest_preparation_v1')
    with pytest.raises(ValueError,match='locked'):
        proxy.controller_step(delivered,PUBLIC)
    paths=sorted((driver.output/'execution_engine/traces').glob('*.json'))
    assert len(paths)==3
    rows=[json.loads(path.read_text()) for path in paths]
    for row in rows:PrimitiveTrace.from_dict(row)  # real immutable trace hash checks
    assert rows[0]['primitive']=='cap.api.controller_step'
    assert rows[0]['status']=='ok' and rows[0]['error'] is None
    assert rows[0]['inputs']['kwargs']=={'protocol':'loaded_tote_tools_v1'}
    assert rows[1]['status']=='error' and rows[1]['error_type']=='ValueError'
    assert rows[1]['inputs']['kwargs']=={'protocol':'native_rest_preparation_v1'}
    assert rows[2]['status']=='error' and rows[2]['inputs']['kwargs']=={}
    assert planning._controller_protocol=='loaded_tote_tools_v1'
    # Only accepted explicit kwargs can reduce action-source scope. Final memory
    # cannot turn a missing/error call into an accepted host-locked protocol.
    assert [row['inputs']['kwargs']['protocol'] for row in rows
        if row['status']=='ok' and row['error'] is None
        and 'protocol' in row['inputs']['kwargs']]==['loaded_tote_tools_v1']


@pytest.mark.parametrize('raised',[False,True])
def test_actual_compiled_rest_failure_preserves_original_error_and_failed_ledger(raised):
    interactive=load('fede.eal._compiled_rest_failure_test',SOURCE/'src/fede/eal/interactive_trial.py')
    policy=interactive.compile_trial_program(
        _PROGRAM.read_text(),
        'inactive_tote_v13_compiled_failure.py',execution_mode='native_api_program')
    restore=policy.__globals__['restore_for_pending_pick']
    assert 'BaseException' not in policy.__globals__['__builtins__']
    c=make_controller();c(copy.deepcopy(ACTUAL),PUBLIC)
    request=copy.deepcopy(c.report['rest_preparation_request'])
    status={'protocol':request['protocol'],'status':'running','request':request}
    class API:
        calls=0
        def get_robot_state(self):
            return {'embodiment':'g1_dex3','timestamp_s':request['requested_time_s'],
                'arms':{side:{'joint_names':request['joint_names'][side],
                        'joint_positions':request['joint_goals'][side]} for side in ['left','right']}}
        def get_controller_metadata(self):return {'duration':{'quantum_seconds':.001}}
        def move_synchronized(self,*args,**kwargs):
            self.calls+=1
            if raised:raise ValueError('CPU_planner_failure_marker')
            return {'ok':False}
    api=API();memory={}
    message='CPU_planner_failure_marker' if raised else 'native collision-aware rest recovery did not converge'
    with pytest.raises(ValueError,match=message):restore(api,memory,status)
    assert memory['root_local_pick_rest_recoveries'][request['token']]['status']=='failed_or_uncertain'
    with pytest.raises(ValueError,match='already failed or is uncertain'):restore(api,memory,status)
    assert api.calls==1


def test_full_g1_rest_mode_uses_same_recovery_and_keeps_full_controller_suffix(monkeypatch):
    c=make_controller(full=True)
    assert c.loaded_pickup_only is False
    c(copy.deepcopy(ACTUAL),PUBLIC)
    request=c.report['rest_preparation_request']
    assert request['protocol']=='native_rest_preparation_v1'
    assert request['token'].startswith('native_rest_preparation_v1:')
    # At the real pickup-completed seam the original full-controller suffix
    # remains selected. This facade never claims a native grasp or task pass.
    c.phase='pick_old';c.grasp.phase='done'
    c.grasp.report['native_grasp_verified']=True
    class DoneProbe:
        def __init__(self,actual):self.__dict__.update(actual.__dict__)
        def __call__(self,*args):return None
    c.grasp=DoneProbe(c.grasp)
    c._capture_carry=lambda *args:None
    assert c(copy.deepcopy(ACTUAL),PUBLIC) is not None
    assert c.phase=='withdraw_old'
    assert c.report['status']=='running'
    assert c.report.get('qualification_scope') is None
    tiago=caps.PlanningCapabilities('tote_exchange','pal_tiago_dual',{'agent_profile':'offline_data_engine'})
    with pytest.raises(ValueError,match='G1-only'):
        tiago.controller_step({}, {},protocol='native_rest_preparation_v1')


@pytest.mark.parametrize('height',[0.,None])
def test_fresh_host_body_gate_and_complete_source_refusal_are_preserved(height):
    c=make_controller();seen=[]
    def select(actor,joints,base):
        seen.append((actor['sim_time'],base.copy()))
        c.grasp.report['elevation_ik_preflight']={'selected_height_m':height}
        return height
    c.grasp.select_elevation=select
    c(copy.deepcopy(ACTUAL),PUBLIC)
    c(observation(c,59.4),PUBLIC)
    assert not seen
    c(observation(c,60.,rest=True),PUBLIC)
    c(observation(c,60.2,rest=True,height=.756),PUBLIC)
    assert not seen
    c(observation(c,60.8,rest=True,height=.756),PUBLIC)
    assert len(seen)==1 and seen[0][0]==60.8 and seen[0][1][2,3]==.756
    if height is None:
        assert c.report['status']=='failed'
        assert c.report['rest_preparation_request']['status']=='full_source_preflight_refused'
        assert c(observation(c,61.,rest=True),PUBLIC) is None
        assert len(seen)==1
    else:
        assert c.grasp.phase=='retracted_pregrasp'
        assert c.report['rest_preparation_request']['requires_action'] is False
        with pytest.raises(ValueError,match='may_not_repeat'):
            c._request_pick_rest(61.,c.goal['old_bin_id'])


def test_unfulfilled_protocol_request_expires_explicitly_without_preflight():
    c=make_controller();calls=[]
    c.grasp.select_elevation=lambda *args:calls.append(args)
    c(copy.deepcopy(ACTUAL),PUBLIC)
    assert c(observation(c,75.),PUBLIC) is None
    assert c.report['reason']=='protocol_request_unfulfilled'
    assert not calls


def test_tiago_short_builder_reuses_original_loaded_contact_without_dispatch_or_scans(monkeypatch):
    from fede.eal import tiago_exchange_program as recipe
    from fede.eal import tiago_procedural_reference as procedural
    public=copy.deepcopy(PUBLIC)
    profile=json.loads((ROOT/'assets/robots/pal_tiago_dual/profile.json').read_text())
    source=next(t for t in public['workcell']['nominal_totes'] if t['id']==public['goal']['old_bin_id'])
    approach={'nominal_tote':source,'far_xy':[0.,0.],'dock_xy':[0.,.1],'yaw':0.}
    monkeypatch.setattr(recipe,'choose_public_approach',lambda *args:copy.deepcopy(approach))
    def forbidden(*args,**kwargs):raise AssertionError('unused full-exchange suffix was planned')
    monkeypatch.setattr(procedural,'dispatch_station_approach',forbidden)
    monkeypatch.setattr(procedural,'_scan_phases',forbidden)
    # The explicit qualification reserves actuator authority. Full exchange retains
    # its original 15cm default and the complete source contact/hold recipe.
    original=procedural.contact_phases(source,profile,name='loaded')
    assert original==procedural.contact_phases(source,profile,name='loaded',lift=.15)
    expected=procedural.contact_phases(source,profile,name='loaded',lift=.105)
    lift=next(phase for phase in expected if phase['name']=='loaded_lift_contact')
    lift.update(torso=.3465,ik_joint_trust_region_rad=.06,
                ik_joint_limit_reserve={'arm_left_5_joint':[0.,.15]})
    phases=thin.build_loaded_pickup_phases(public,profile)
    assert [p['name'] for p in phases[:4]]==['fold_arms_source_draft','plan_far_target_approach',
        'face_selected_shelf_before_scanning','short_front_docking']
    assert phases[4:]==expected
    assert not any('dispatch' in p['name'] or 'scan' in p['name'] for p in phases[4:])


def test_tote_bridge_preserves_legacy_call_shape_and_forwards_only_explicit_mode():
    calls=[]
    obj=SimpleNamespace(_request={'agent_profile':'offline_data_engine'},planning=SimpleNamespace(controller_step=lambda *args,**kwargs:calls.append((args,kwargs))))
    bridge.ToteDataEngineAPI.controller_step(obj,{}, {})
    assert calls[-1][1]=={}
    bridge.ToteDataEngineAPI.controller_step(obj,{}, {},protocol='loaded_tote_tools_v1')
    assert calls[-1][1]=={'protocol':'loaded_tote_tools_v1'}


@pytest.mark.parametrize('profile',[None,'online_runtime','aspire_reference'])
def test_nonlegacy_modes_do_not_grant_online_or_reference_permissions(profile):
    initial={} if profile is None else {'agent_profile':profile}
    value=caps.PlanningCapabilities('tote_exchange','g1_dex3',initial)
    for protocol in ['native_rest_preparation_v1','loaded_tote_tools_v1']:
        with pytest.raises(ValueError,match='offline_data_engine'):
            value.controller_step({}, {},protocol=protocol)
    assert value._controller is None
    calls=[]
    obj=SimpleNamespace(_request={'agent_profile':profile},planning=SimpleNamespace(
        controller_step=lambda *args,**kwargs:calls.append((args,kwargs))))
    with pytest.raises(ValueError,match='offline_data_engine'):
        bridge.ToteDataEngineAPI.controller_step(obj,{}, {},protocol='loaded_tote_tools_v1')
    assert not calls


def test_tiago_explicit_mode_selects_thin_pickup_legacy_keeps_full_builder(monkeypatch):
    from fede.eal import tiago_exchange_program as program
    from fede.eal import tiago_exchange_policy as policy
    observed=copy.deepcopy(ACTUAL)
    observed['controller_geometry']={'robot_profile':json.loads((ROOT/'assets/robots/pal_tiago_dual/profile.json').read_text())}
    public=observed['scene']['authored_workcell_task']
    built=[]
    class Policy:
        def __init__(self,profile,layout,phases):
            built.append(phases);self.status='running'
        def __call__(self,*args):return {'hold_ticks':6}
    monkeypatch.setattr(policy,'TiagoPhasePolicy',Policy)
    monkeypatch.setattr(program,'build_phases',lambda *args:['original_full_controller'])
    monkeypatch.setattr(thin,'build_loaded_pickup_phases',lambda *args:['original_loaded_pickup_only'])
    for mode,expected in [('legacy','original_full_controller'),('loaded_tote_tools_v1','original_loaded_pickup_only')]:
        cap=caps.PlanningCapabilities('tote_exchange','pal_tiago_dual',{'agent_profile':'offline_data_engine'})
        cap.bind_observation(observed,public_task=public)
        cap.controller_step(observed,public,protocol=mode)
        assert built[-1]==[expected]


def test_loaded_empty_targets_uses_original_single_goal_fallback(monkeypatch):
    class Controller:
        def __init__(self,*args,**kwargs):self.report={'status':'running'};self.phase='pick_old'
        def __call__(self,*args):return {'hold_ticks':100}
    monkeypatch.setattr(leaf,'G1ExchangeController',Controller)
    delivered=copy.deepcopy(ACTUAL);public=copy.deepcopy(PUBLIC)
    public['goal']['targets']=[]
    delivered['scene']={'authored_workcell_task':public};delivered['task']=copy.deepcopy(INITIAL['task'])
    value=caps.PlanningCapabilities('tote_exchange','g1_dex3',{'agent_profile':'offline_data_engine'})
    value.bind_observation(delivered,public_task=public)
    value.controller_step(delivered,public,protocol='loaded_tote_tools_v1')
    assert value._loaded_tools_initial['tote_id']==public['goal']['old_bin_id']


@pytest.mark.parametrize('fault',['unsupported','already_held'])
def test_loaded_mode_requires_actual_initial_support_and_no_existing_custody(fault):
    delivered=copy.deepcopy(ACTUAL)
    tote=delivered['world_fact']['tote_exchange']['bins'][PUBLIC['goal']['old_bin_id']]
    if fault=='unsupported':tote['support_id']=None
    else:tote['held_by']=['left_gripper','right_gripper']
    value=caps.PlanningCapabilities('tote_exchange','g1_dex3',{'agent_profile':'offline_data_engine'})
    value.bind_observation(delivered,public_task=PUBLIC)
    with pytest.raises(ValueError,match='supported, initially unheld'):
        value.controller_step(delivered,PUBLIC,protocol='loaded_tote_tools_v1')
    assert value._controller is None


@pytest.mark.parametrize('robot',['g1_dex3','pal_tiago_dual'])
def test_loaded_handoff_uses_same_original_order_as_body_without_changing_public(monkeypatch,robot):
    from fede.eal import tiago_exchange_program as recipe,tiago_exchange_policy as policy
    from fede.eal.tote_work_order import ordered_exchange_targets
    public=copy.deepcopy(PUBLIC);first=copy.deepcopy(public['goal'])
    first['spare_bin_ids']=['spare_tote_01'];first['reserve_id']='z_stack'
    second={**copy.deepcopy(first),'old_bin_id':'second_loaded','slot_id':'second_slot',
            'reserve_id':'a_stack','spare_bin_ids':['spare_tote_02'],'product_ids':['second_product']}
    public['goal']={'targets':[first,second]}
    public['workcell']['nominal_totes'].append({**copy.deepcopy(public['workcell']['nominal_totes'][0]),
        'id':'second_loaded'})
    assert ordered_exchange_targets(public)[0]==second
    before=copy.deepcopy(public);delivered=copy.deepcopy(ACTUAL)
    delivered['scene']['authored_workcell_task']=copy.deepcopy(public)
    delivered['world_fact']['tote_exchange']['bins']['second_loaded']=copy.deepcopy(
        delivered['world_fact']['tote_exchange']['bins']['loaded_tote'])
    if robot=='pal_tiago_dual':
        delivered['controller_geometry']={'robot_profile':json.loads(
            (ROOT/'assets/robots/pal_tiago_dual/profile.json').read_text())}
    selected=[]
    def approach(chosen,profile):
        selected.append(copy.deepcopy(chosen['goal']))
        return {'nominal_tote':next(row for row in chosen['workcell']['nominal_totes']
                if row['id']==chosen['goal']['old_bin_id']),
                'far_xy':[0.,0.],'dock_xy':[0.,.1],'yaw':0.}
    monkeypatch.setattr(recipe,'choose_public_approach',approach)
    monkeypatch.setattr(leaf.G1ExchangeController,'__call__',lambda self,*args:{'hold_ticks':100})
    class PhaseFacade:
        def __init__(self,*args):self.status='running'
        def __call__(self,*args):return {'hold_ticks':6}
    monkeypatch.setattr(policy,'TiagoPhasePolicy',PhaseFacade)
    value=caps.PlanningCapabilities('tote_exchange',robot,{'agent_profile':'offline_data_engine'})
    value.bind_observation(delivered,public_task=public)
    value.controller_step(delivered,public,protocol='loaded_tote_tools_v1')
    assert value._loaded_tools_initial['tote_id']=='second_loaded'
    assert value._loaded_tools_initial['expected_product_ids']==['second_product']
    assert value._loaded_tools_initial['selected_goal']==second
    assert value._loaded_tools_initial['selection_source']=='original_tote_work_order.ordered_exchange_targets[0]'
    if robot=='g1_dex3':assert value._controller.body.goal==second
    else:assert selected==[second]
    value._loaded_tools_initial['selected_goal']['product_ids'].append('detached_only')
    assert public==before


def test_program_compiler_and_separate_fede_skill_preserve_reference_seed(monkeypatch):
    interactive=load('fede.eal._protocol_interactive_test',SOURCE/'src/fede/eal/interactive_trial.py')
    source=_PROGRAM.read_text()
    interactive.compile_trial_program(source,'inactive_tote_v13.py',execution_mode='native_api_program')
    seed=load('fede.eal._protocol_seed_test',SOURCE/'src/fede/eal/skill_seed.py')
    official=ROOT/'configs/fede/skills/official_aspire'
    monkeypatch.setattr(seed,'SEED_ROOT',official)
    monkeypatch.setattr(seed,'MANIFEST_PATH',official/'manifest.json')
    for robot in ['g1_dex3','pal_tiago_dual']:
        context=seed.load_skill_context(task='tote_exchange',robot=robot)
        entry=next(row for row in context['skills'] if row['skill_id']=='fede.native.loaded_tote_tools')
        read=seed.read_frozen_skill(context,entry['skill_id'],version=entry['version'],skill_hash=entry['skill_hash'])
        assert 'loaded_tote_tools_v1' in read['content']
    reference=seed.load_skill_context(task='tote_exchange',robot='g1_dex3',agent_profile='aspire_reference')
    assert not any(row['skill_id'].startswith('fede.native.') for row in reference['skills'])


def test_actual_compiled_diagnostic_rejects_multiple_targets_before_any_api():
    policy=compile_trial_program(_PROGRAM.read_text(),str(_PROGRAM),execution_mode='native_api_program')
    public=copy.deepcopy(PUBLIC)
    public['goal']={'targets':[copy.deepcopy(PUBLIC['goal']),copy.deepcopy(PUBLIC['goal'])]}
    calls=[]
    class ForbiddenAPI:
        def __getattr__(self,name):
            calls.append(name)
            raise AssertionError('no API access is permitted before single-target admission')
    memory={}
    with pytest.raises(ValueError,match='requires exactly one exchange target'):
        policy(ForbiddenAPI(),memory,public)
    assert calls==[] and memory=={}


@pytest.mark.parametrize('filename',['g1_sorting_v6.py','tiago_sorting_v8.py','tote_v13.py','tote_v18.py','tote_v19.py'])
def test_real_host_task_program_accepts_current_complete_diagnostic_sources(filename):
    from tools.fede.focused_full_workflow import task_program
    source=(ROOT/'tools/fede/functional_alignment_programs'/filename).read_text()
    payload={'instructions':['Run the bounded native functional diagnostic.'],
             'hypothesis':'Use the complete frozen native tool program.', 'source':source}
    assert task_program(payload)==payload


def test_selected_sources_and_real_agent_blob_include_consumed_protocol_md(tmp_path,monkeypatch):
    from fede.rsi.round_archive import snapshot_agent
    preparation=load('inactive_protocol_preparation',SOURCE/'tools/fede/prepare_eal_agent_research.py')
    workspace=tmp_path/'workspace'
    selected_names=['tools/run_isaac_python.sh',
        'assets/robots/pal_tiago_dual/grasp_calibration.json',
        'assets/real2sim/logistics_sorting_benchmark/assets/robot/calibration.json',
        'configs/fede/skills/native_protocols/loaded_tote_tools_v1.md']
    for name in selected_names:
        path=workspace/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text((SOURCE/name).read_text() if (SOURCE/name).exists() else '# CPU fixture only; never executed\n')
    monkeypatch.setattr(preparation,'ROOT',workspace)
    files=preparation.selected_sources({'source_files':[]})
    protocol='configs/fede/skills/native_protocols/loaded_tote_tools_v1.md'
    assert protocol in files
    snapshot=snapshot_agent(tmp_path/'archive',workspace,files,{'cpu_fixture_only':True})
    entry=snapshot['files'][protocol]
    blob=tmp_path/'archive/agent_revisions'/snapshot['agent_revision'][7:]/entry['blob']
    assert blob.read_bytes()==(SOURCE/protocol).read_bytes()


def initial_handoff():
    return {'schema':'fede.native_controller.loaded_tote_tools_handoff.v1',
        'protocol':'loaded_tote_tools_v1','token':'CPU_fixture_only',
        'tote_id':PUBLIC['goal']['old_bin_id'],
        'expected_product_ids':PUBLIC['goal']['product_ids'],
        'initial_tote':copy.deepcopy(ACTUAL['world_fact']['tote_exchange']['bins'][PUBLIC['goal']['old_bin_id']]),
        'original_support_id':'target_slot','information_channel':'world_fact',
        'world_fact_provenance':'actual_PhysX_body_poses_and_native_contact_report_derived_support'}


def test_pickup_failure_never_reports_a_completed_pickup_or_handoff():
    class Failure:
        report={'status':'failed'}
        def __call__(self,*args):return None
    wrapper=thin.LoadedToteToolsController(Failure(),'g1_dex3',PUBLIC,{},initial_handoff(),INITIAL['task'])
    assert wrapper(copy.deepcopy(ACTUAL),PUBLIC) is None
    report=wrapper.report
    assert wrapper.status=='failed' and report['source_pickup_controller_complete'] is False
    assert 'loaded_tools_handoff' not in report and 'source_release' not in report
    class Complete:
        report={'status':'loaded_pickup_complete'}
        def __call__(self,*args):return None
    after=thin.LoadedToteToolsController(Complete(),'g1_dex3',PUBLIC,{},initial_handoff(),INITIAL['task'])
    assert after(copy.deepcopy(ACTUAL),PUBLIC) is None
    assert after.report['source_pickup_controller_complete'] is True
    after._fail('later_native_return_failure')
    assert after.report['source_pickup_controller_complete'] is True
    assert after.report['loaded_tools_handoff']['source_pickup_controller_complete'] is True


def test_fresh_native_predicates_reject_post_release_cargo_loss():
    handoff=initial_handoff()
    initial=thin.final_native_return_evidence(ACTUAL,handoff,PUBLIC,INITIAL['task'])
    assert initial['complete'] and initial['information_channel']=='world_fact'
    assert initial['native_task_success_claimed'] is False
    changed=copy.deepcopy(ACTUAL)
    changed['world_fact']['tote_exchange']['products'][handoff['expected_product_ids'][0]]['position'][0]+=5.
    final=thin.final_native_return_evidence(changed,handoff,PUBLIC,INITIAL['task'])
    assert final['all_expected_products_contained'] is False and final['complete'] is False
    wrapper=thin.LoadedToteToolsController(SimpleNamespace(report={}), 'g1_dex3',PUBLIC,{},handoff,INITIAL['task'])
    wrapper.stage='complete';wrapper._status='source_release_complete'
    wrapper.refresh_native_final_checks(changed)
    assert wrapper.status=='failed'
    wrapper.refresh_native_final_checks(ACTUAL)
    assert wrapper.status=='failed'  # no clearing a terminal failed check


def test_actual_support_precedes_held_loss_and_mutable_ack_cannot_trigger_release(monkeypatch):
    handoff=initial_handoff()
    class Release:
        def __init__(self,*args):self.status='complete'
        def __call__(self,*args):return {'hold_ticks':100}
    monkeypatch.setattr(thin,'G1OriginalSourceRelease',Release)
    wrapper=thin.LoadedToteToolsController(SimpleNamespace(report={}), 'g1_dex3',PUBLIC,{},handoff,INITIAL['task'])
    wrapper.stage='handoff'
    # Actual correct support and no held contacts is a legitimate first-support
    # boundary. A handoff's mutable requires-release flag is not an input.
    assert wrapper(copy.deepcopy(ACTUAL),PUBLIC) is not None
    assert wrapper.status=='source_release_complete'
    bad=copy.deepcopy(ACTUAL)
    bad['world_fact']['tote_exchange']['bins'][handoff['tote_id']]['support_id']=None
    other=thin.LoadedToteToolsController(SimpleNamespace(report={}), 'g1_dex3',PUBLIC,{},handoff,INITIAL['task'])
    other.stage='handoff'
    assert other(bad,{**PUBLIC,'consumer_claimed_release_ok':True}) is None
    assert other.status=='failed' and other.release is None


def test_tiago_release_is_exact_original_post_support_suffix_without_descent():
    from fede.eal import tiago_procedural_reference as source
    public=copy.deepcopy(PUBLIC)
    profile=json.loads((ROOT/'assets/robots/pal_tiago_dual/profile.json').read_text())
    original=next(t for t in public['workcell']['nominal_totes'] if t['id']==public['goal']['old_bin_id'])
    handoff={'tote_id':original['id'],'initial_tote':{
        'position':original['position_xyz'],'quaternion_xyzw':original['rotation_xyzw']}}
    suffix=thin.build_original_tiago_release_suffix(public,profile,handoff)
    all_phases=source.contact_phases(original,profile,name='loaded_return',placement=True,
        target=original,high_z=original['position_xyz'][2]+.25,torso=.3465)
    index=next(i for i,p in enumerate(all_phases) if p['name']=='loaded_return_settle_support')
    assert suffix==all_phases[index:]
    assert not any(p['name'].endswith(('_extend','_lower_support')) for p in suffix)
    assert any(p['name']=='loaded_return_close_forks_before_withdrawal' for p in suffix)


def test_g1_release_uses_original_open_and_retract_helpers_without_second_descent():
    handoff=initial_handoff();trace=[]
    class Body:
        def __init__(self):
            self.report={};self.grasp=SimpleNamespace(kinematics=SimpleNamespace(frames=lambda *args:{
                'left_palm':__import__('numpy').eye(4),'right_palm':__import__('numpy').eye(4)}))
        def _base(self,actor):return __import__('numpy').eye(4)
        def _transition(self,phase,time):trace.append(('transition',phase,time))
        def _targets(self,actor,targets):trace.append(('targets',targets));return {'hold_ticks':100},True
        def _fingers(self,command,closed):trace.append(('fingers',closed))
        def _placement_targets(self,*args,**kwargs):trace.append(('original_retract',args,kwargs));return {}
    body=Body();release=thin.G1OriginalSourceRelease(body,ACTUAL,handoff,PUBLIC,INITIAL['task'])
    release(copy.deepcopy(ACTUAL))
    later=copy.deepcopy(ACTUAL);later['robot_observable']['sim_time']+=1.1
    release(later)
    later['robot_observable']['sim_time']+=.1
    release(later)
    assert all(row[1] is False for row in trace if row[0]=='fingers')
    retract=next(row for row in trace if row[0]=='original_retract')
    assert retract[2]=={'lift':.10,'retract':.14}



def test_tiago_short_action_contract_declares_reserved_strategy_without_full_exchange_claim():
    wrapper=thin.LoadedToteToolsController(SimpleNamespace(report={}),
        'pal_tiago_dual',PUBLIC,{},initial_handoff(),INITIAL['task'])
    declared=wrapper.initial['pickup_action_contract']
    assert declared['revision']=='tiago_loaded_tools_0105m_authority_v3'
    assert declared['qualification_lift_target_m']==.105
    assert declared['qualification_lift_target_kind']=='source_recipe_tcp_height_offset'
    assert declared['required_actual_tote_lift_m']==.07
    assert declared['qualification_lift_torso_target_m']==.3465
    assert declared['qualification_lift_ik_trust_region_rad']==.06
    assert declared['qualification_lift_joint_limit_reserve']=={'arm_left_5_joint':[0.,.15]}
    assert declared['legacy_lift_target_m']==.15
    assert declared['original_full_exchange_pickup_completed'] is False
    assert declared['source_pose_contact_motor_guards_unchanged'] is True
    # The caller's detached initial evidence and the G1 contract stay intact.
    original=initial_handoff()
    g1=thin.LoadedToteToolsController(SimpleNamespace(report={}),
        'g1_dex3',PUBLIC,{},original,INITIAL['task'])
    assert g1.initial==original and 'pickup_action_contract' not in original


@pytest.mark.parametrize('measured_tick', ['11785', '13237'])
def test_q14_readback_lift_target_fits_unchanged_pose_gate_with_legal_torso(
        measured_tick, monkeypatch):
    """Actual sealed q14 FK/IK regression; this certifies no physical action."""
    from fede.eal import tiago_exchange_program as recipe
    from fede.eal.tiago_exchange_policy import TiagoPhasePolicy
    fixture = json.loads((Path(__file__).parent / 'fixtures' /
                          'tiago_q14_lift_readback_v1.json').read_text())
    source = fixture['source_tote']
    profile = json.loads((ROOT / 'assets/robots/pal_tiago_dual/profile.json').read_text())
    monkeypatch.setattr(recipe, 'choose_public_approach', lambda *args: {
        'nominal_tote': copy.deepcopy(source), 'far_xy': [0., 0.],
        'dock_xy': [0., .1], 'yaw': 0.})
    phases = thin.build_loaded_pickup_phases(copy.deepcopy(PUBLIC), profile)
    phase = next(p for p in phases if p['name'] == 'loaded_lift_contact')
    assert phase['torso'] == profile['joints']['torso_lift_joint']['control_limits'][1]
    policy = TiagoPhasePolicy(profile, {'navigation': PUBLIC['workcell']['navigation'],
        'physics_hz': 120, 'hold_ticks': 6}, [phase])
    entry = fixture['samples']['10837']['robot_observable']
    policy._enter(entry, policy._joint_state(entry), policy._base(entry), PUBLIC)
    measured = fixture['samples'][measured_tick]['robot_observable']
    joints, base = policy._joint_state(measured), policy._base(measured)
    qualities = {}
    for torso in [.34, phase['torso']]:
        answer, quality = policy.kinematics.solve(policy.state['targets'], joints,
            base=base, torso=torso, max_nfev=300,
            joint_limit_reserve=phase['ik_joint_limit_reserve'])
        qualities[torso] = quality
        for name, value in answer.items():
            lo, hi = profile['joints'][name]['control_limits']
            assert lo <= value <= hi
        assert answer['arm_left_5_joint'] <= (
            profile['joints']['arm_left_5_joint']['control_limits'][1] - .15)
    assert qualities[.34]['rotation_errors_rad']['left'] > phase['rotation_tolerance_rad']
    assert max(qualities[phase['torso']]['rotation_errors_rad'].values()) < phase['rotation_tolerance_rad']
    assert max(qualities[phase['torso']]['position_errors_m'].values()) < phase['position_tolerance_m']


def test_complete_tiago_v19_consumer_contract_matches_actual_producer_before_endpoint_checks():
    import ast
    program = ROOT / 'tools/fede/functional_alignment_programs/tote_v19.py'
    source = program.read_text()
    code = compile_trial_program(source, str(program),
        execution_mode='native_api_program').__globals__
    producer = thin.LoadedToteToolsController(SimpleNamespace(report={}),
        'pal_tiago_dual', PUBLIC, {}, initial_handoff(), INITIAL['task'])
    actual = producer.initial['pickup_action_contract']
    function = next(n for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == 'stable_short_pickup')
    expected = ast.literal_eval(next(n.value for n in function.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'expected'
                                             for t in n.targets)))
    assert expected == {key: actual[key] for key in expected}
    waits = []
    code['wait_native_stability_window'] = lambda *args: waits.append(args[-1])
    class API:
        def __init__(self): self.reads = 0
        def observe(self):
            self.reads += 1
            return {'world_fact': {'tote_exchange': {'bins': {'loaded': {
                'position': [0., 0., 1.1], 'quaternion_xyzw': [0., 0., 0., 1.],
                'linear_velocity': [0., 0., 0.], 'angular_velocity': [0., 0., 0.],
                'held_by': ['left_gripper', 'right_gripper'], 'support_id': None}}}}}
    api = API()
    initial = {'position': [0., 0., 1.], 'quaternion_xyzw': [0., 0., 0., 1.]}
    memory = {'combination_source_pickup_handoff': {'pickup_action_contract': actual}}
    code['stable_short_pickup'](api, memory, 'loaded', initial)
    assert api.reads == 2 and waits == [.5]
    assert memory['combination_pickup_stability']['action_contract'] == actual
    stale = copy.deepcopy(actual)
    stale.update(revision='tiago_loaded_tools_0105m_authority_v2',
                 qualification_lift_torso_target_m=.34)
    memory['combination_source_pickup_handoff']['pickup_action_contract'] = stale
    with pytest.raises(ValueError, match='action contract missing'):
        code['stable_short_pickup'](api, memory, 'loaded', initial)
    assert api.reads == 2
