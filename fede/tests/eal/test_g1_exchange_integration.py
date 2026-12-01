"""Controller causality over synthetic native sensor fixtures, never native proof."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from fede.eal.g1_exchange_policy import G1ExchangeController
from fede.eal.g1_navigation import cargo_corners, deck_contains_cargo
from fede.eal.g1_scan_plan import FreshReadLedger


def public():
    goal={'old_bin_id':'old','spare_bin_ids':['spare'],'slot_id':'slot','reserve_id':'reserve',
          'destination_id':'destination','terminal_id':'terminal'}
    return {'goal':goal,'workcell':{'nominal_totes':[
        {'id':key,'position_xyz':[0,0,1],'rotation_xyzw':[0,0,0,1],'half_extents_xyz':[.3,.2,.17]}
        for key in ['old','spare']], 'regions':{
            'slot':{'center_xyz':[0,0,1.],'rotation_xyzw':[0,0,0,1],'half_extents_xyz':[.04,.04,.04]},
            'destination':{'center_xyz':[3,0,.814],'rotation_xyzw':[0,0,0,1],'half_extents_xyz':[.04,.04,.04]}},
        'elevation_stations':{'shelf_lift':{'center_xyz':[0,0,.02],'dimensions_xyz':[4,1.8,.04],
            'yaw_rad':0.,'lower_m':0.,'upper_m':1.,'max_speed_m_s':.04,'dock_margin_m':.23}}}}


def actor(time=1.):
    return {'sim_time':time,'joint_names':['joint'],'joint_positions':[0.],
            'odometry':{'position_xyz':[0,0,.7],'quaternion_xyzw':[0,0,0,1],
                'pose_window_ready':True,'pose_window_velocity_xyz':[0,0,0]},
            'elevation_stations':{'shelf_lift':{'position_m':.3,'target_m':.3,'velocity_m_s':0.,
                'valid':True,'guides_open':True,'deck_contact':True,'ready_to_elevate':True,
                'operation_ready':True,'machine_home':False}}}


def state(position=(0,0,1.),*,held=True,support=None):
    return {'position':list(position),'quaternion_xyzw':[0,0,0,1],
            'held_by':['left_gripper','right_gripper'] if held else [],'support_id':support,
            'linear_velocity':[0,0,0],'angular_velocity':[0,0,0]}


def world(old=None,spare=None):
    return {'physics_valid':True,'tote_exchange':{'bins':{'old':old or state(),'spare':spare or state()}}}


def controller():
    c=G1ExchangeController(public())
    c.grasp=SimpleNamespace(hold_ticks=100,profile={'base':{'physics_hz':1000}},
        station_command=lambda a,h: {'elevation_target_m':h},hand_positions=lambda q:{})
    c._hold=lambda a,w,**kw: {**c._idle(),**({'base_velocity':kw['base_velocity']} if 'base_velocity'in kw else {})}
    c.held_identity='old';c.carry_tracking_ready=True
    return c


def test_deck_cargo_gate_uses_all_eight_actual_corners_not_only_center():
    station=public()['workcell']['elevation_stations']['shelf_lift']
    assert len(cargo_corners(state(),[.3,.2,.17]))==8
    assert deck_contains_cargo(state((0,0,1)),[.3,.2,.17],station)
    assert not deck_contains_cargo(state((0,.75,1)),[.3,.2,.17],station)
    c=controller()
    with pytest.raises(ValueError,match='corners_not_inside'):
        c._station(actor(),world(old=state((0,.75,1))),0.,loaded=True)


def test_current_native_ready_sensor_required_before_new_lift_reference():
    c=controller();a=actor();a['elevation_stations']['shelf_lift']['ready_to_elevate']=False
    command,reached=c._station(a,world(),0.,loaded=True)
    assert 'elevation_target_m' not in command and not reached
    a['elevation_stations']['shelf_lift']['ready_to_elevate']=True
    command,reached=c._station(a,world(),0.,loaded=True)
    assert command['elevation_target_m']==0. and not reached


def test_biped_must_not_close_or_claim_wheel_guides():
    c=controller();a=actor();a['elevation_stations']['shelf_lift']['guides_open']=False
    with pytest.raises(ValueError,match='guides_open'):c._station(a,world(),0.,loaded=True)


def test_far_dispatch_scan_can_finish_with_already_home_machine_and_no_deck_contact():
    c=controller();a=actor();a['elevation_stations']['shelf_lift'].update(
        position_m=0.,target_m=0.,machine_home=True,deck_contact=False,operation_ready=False)
    command,reached=c._station(a,world(),0.,loaded=False)
    assert reached and 'elevation_target_m' not in command


def test_foreign_contact_name_cannot_replace_missing_second_real_gripper():
    c=controller();w=world();w['tote_exchange']['bins']['old']['held_by']=['left_gripper','foreign']
    with pytest.raises(ValueError,match='grip_lost'):c._secure(w)


def test_actual_support_and_release_must_precede_new_barcode_placement_boundary():
    c=controller();c.phase='release_new';c.held_identity='spare';c.phase_time=0.
    c._targets=lambda a,t: (c._idle(),True)
    c._placement_targets=lambda *a,**kw: {}
    c._fingers=lambda *a,**kw: None
    a=actor(10.)
    # Reached palms do not acknowledge a box still in the hands.
    c({'robot_observable':a,'world_fact':world()},c.public)
    assert c.phase=='release_new' and c.placement_complete_time is None
    released=state((0,0,1),held=False,support='slot')
    c({'robot_observable':a,'world_fact':world(spare=released)},c.public)
    assert c.phase=='release_new'
    a['sim_time']=11.1
    c({'robot_observable':a,'world_fact':world(spare=released)},c.public)
    assert c.phase=='retract_new' and c.placement_complete_time==11.1 and c.held_identity is None


def test_expired_actual_reads_cannot_emit_scan_or_confirmation():
    for phase in ['scan','confirm']:
        c=controller();c.phase=phase;c.phase_time=1.
        c.scan_ledger=FreshReadLedger(['old','spare','slot'],10.)
        for i,key in enumerate(['old','spare','slot']):
            c.scan_ledger.observe({'accepted':True,'entity_id':key,'sim_time':11.+i,'evidence_id':'synthetic-'+key})
        assert c({'robot_observable':actor(71.01),'world_fact':world()},c.public) is None
        assert 'TTL_exceeded' in c.report['reason']


def test_complete_placement_IK_height_search_is_not_fixed_quarter_or_ninety_cm():
    c=controller();a=actor();a['elevation_stations']['shelf_lift']['position_m']=0.
    phases=[]
    def solve(targets,seed,*,base,**kwargs):
        phases.append((targets['phase'],round(float(base[2,3]-.7),5)))
        passed=bool(base[2,3] >= 1.05-1e-9)
        return {'joint':0.}, {'converged':passed,'position_errors_m':{'left':0. if passed else .02},
                              'rotation_errors_rad':{'left':0.}}
    c.grasp.kinematics=SimpleNamespace(solve=solve)
    c._placement_targets=lambda p,q,**kw: {'phase':(kw['lift'],kw['retract'])}
    selected=c._select_placement_height(a,c.public['workcell']['regions']['slot'],[0,0])
    assert selected==pytest.approx(.35)
    assert len([p for p,h in phases if h==.35])==4
    assert c.report['placement_elevation_plan']['scope'].endswith('actual_raise_and_recheck_required')


def test_actual_raised_IK_recheck_rejects_failed_prediction_before_placement():
    c=controller()
    c.grasp.kinematics=SimpleNamespace(solve=lambda *args,**kw: ({},{'converged':False,
        'position_errors_m':{'left':.02},'rotation_errors_rad':{'left':0.}}))
    c._placement_targets=lambda *args,**kw: {}
    with pytest.raises(ValueError,match='actual_raised_stance'):
        c._select_placement_height_at_actual_pose(actor(),c.public['workcell']['regions']['slot'])


def test_reference_has_no_180_second_wrapper_cutoff_for_long_episode_phase():
    c=controller();c.phase='home_after_confirmation';c.phase_time=0.
    c._station=lambda *args,**kw:(c._idle(),False)
    assert c({'robot_observable':actor(500.),'world_fact':world()},c.public)['hold_ticks']==100
    assert c.report['status']=='running'


def test_carry_targets_follow_actual_pelvis_and_wait_for_measured_palm_tracking():
    c=G1ExchangeController(public());c.held_identity='old'
    c.grasp=SimpleNamespace(hold_ticks=100,hand_positions=lambda q:{})
    relative=np.eye(4);relative[:3,3]=[.3,.2,.5]
    c.carry_frames={'left':relative,'right':relative.copy()}
    captured=[]
    def targets(a,t):
        captured.append(copy.deepcopy(t))
        return c._idle(),False
    c._targets=targets
    a=actor();a['odometry']['position_xyz']=[1.,2.,1.2]
    command=c._hold(a,world(),base_velocity=[.2,0.,0.])
    assert captured[-1]['left']['position']==pytest.approx([1.3,2.2,1.7])
    assert command['base_velocity']==[0.,0.,0.] and not c.carry_tracking_ready
    a['odometry']['position_xyz'][2]+=.1
    c._hold(a,world())
    assert captured[-1]['left']['position'][2]==pytest.approx(1.8)


def test_verified_pick_requires_native_base_withdrawal_before_any_lowering():
    c=G1ExchangeController(public())
    class Grasp:
        tote={'id':'old','position_xyz':[0,0,1.],'rotation_xyzw':[0,0,0,1]}
        phase='done';report={'native_grasp_verified':True};hold_ticks=100
        kinematics=SimpleNamespace(frames=lambda *args:{'left_palm':np.eye(4),'right_palm':np.eye(4)})
        def __call__(self,*args):return None
    c.grasp=Grasp()
    a=actor(1.);w=world(old=state((0,0,1.1)))
    first=c({'robot_observable':a,'world_fact':w},c.public)
    assert c.phase=='withdraw_old' and 'elevation_target_m' not in first
    assert c.withdraw_xy==pytest.approx([0.,-.55])
    c._navigate=lambda *args,**kw: ({**c._idle(),'base_velocity':[0.,-.12,0.]},False)
    a['sim_time']=1.1
    moving=c({'robot_observable':a,'world_fact':w},c.public)
    assert c.phase=='withdraw_old' and moving['base_velocity'][1]<0 and 'elevation_target_m' not in moving
    c._navigate=lambda *args,**kw: (c._idle(),True)
    a['sim_time']=1.2
    c({'robot_observable':a,'world_fact':w},c.public)
    assert c.phase=='lower_old'
    # Completing the base program alone cannot acknowledge cargo clearance.
    w['tote_exchange']['bins']['old']['position'][1]=.75
    a['sim_time']=1.3
    assert c({'robot_observable':a,'world_fact':w},c.public) is None
    assert 'corners_not_inside_deck' in c.report['reason']


def test_lift_and_hold_stop_if_native_goods_leave_the_actual_container():
    c=controller();w=world()
    product={'position':[0.,0.,1.],'quaternion_xyzw':[0,0,0,1],'damaged':False,'recoverable':True}
    w['tote_exchange']['products']={'p':product}
    c.latest_delivered={'scene':{'manifest':{'bins':[{'id':'old','expected_product_ids':['p']}]}},
        'task':{'product_geometry':{'p':{'half_extents':[.05,.05,.05]}},
            'bin_geometry':{'old':{'interior_half_extents':[.28,.18,.15]}},
            'thresholds':{'containment_tolerance_m':.002}}}
    assert c._secure(w)['held_by']==['left_gripper','right_gripper']
    product['position'][0]=.4
    with pytest.raises(ValueError,match='goods_not_intact_and_contained'):c._secure(w)


def test_three_actual_postplacement_appends_scan_confirm_and_home_complete_in_order():
    c=controller();c.phase='scan_read_new';c.phase_time=90.;c.placement_complete_time=90.
    c.held_identity=None;c.scan_first=True
    c.scan_route={'order':'rack_pair_then_old','rack_station':{'xy':[0,0],'yaw_rad':0.,'elevation_m':.7},
                  'old_station':{'xy':[3,-2],'yaw_rad':0.,'elevation_m':0.}}
    c.scan_ledger=FreshReadLedger(['old','spare','slot'],90.)
    a=actor(100.);a['terminal_results']=[]
    w=world()
    def step():
        a['sim_time']+=.1
        return c({'robot_observable':a,'world_fact':w},c.public)
    for identity,next_phase in [('spare','scan_read_slot'),('slot','scan_lower')]:
        assert step()['terminal']['entity_id']==identity
        assert 'terminal' not in step()  # no append, no fabricated acknowledgement
        a['terminal_results'].append({'entity_id':identity,'evidence_id':'synthetic-'+identity,
            'accepted':True,'sim_time':a['sim_time']})
        step();assert c.phase==next_phase
    c._station=lambda *args,**kw:(c._idle(),True)
    step();assert c.phase=='scan_transit'
    a['elevation_stations']['shelf_lift']['position_m']=0.
    c._navigate=lambda *args,**kw:(c._idle(),True)
    step();assert c.phase=='scan_read_old'
    assert step()['terminal']['entity_id']=='old'
    a['terminal_results'].append({'entity_id':'old','evidence_id':'synthetic-old','accepted':True,'sim_time':a['sim_time']})
    step();assert c.phase=='scan'
    scan=step()['terminal'];assert scan['operation']=='scan_exchange'
    a['terminal_results'].append({'type':'scan','transaction_id':'g1_exchange_0','new_bin_id':'spare',
        'receipt_id':'synthetic-scan','accepted':True})
    step();assert c.phase=='confirm'
    confirmation=step()['terminal'];assert confirmation['scan_receipt_id']=='synthetic-scan'
    a['terminal_results'].append({'type':'confirm','transaction_id':'g1_exchange_0','new_bin_id':'spare',
        'scan_receipt_id':'synthetic-scan','accepted':True})
    step();assert c.phase=='home_after_confirmation'
    step();assert c.report['status']=='controller_complete_pending_native_verdict'
    assert c.index==1
