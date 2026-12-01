"""Synthetic planner checks. No test fabricates a native scan receipt for output."""
import copy,math
import numpy as np
import pytest
from fede.eal.g1_scan_plan import CameraModel,FootMap,FreshReadLedger,label_geometry,project,inside_platform,plan_fresh_read_routes


def camera():
    return type('Optics',(),{'width':640,'height':480,'K':{'fx':500.,'fy':500.,'cx':320.,'cy':240.}})()


def label():
    return {'corners_world':np.asarray([[-.1,-.05,1.],[.1,-.05,1.],[.1,.05,1.],[-.1,.05,1.]]),'normal_world':np.asarray([0,0,-1.])}


def test_exact_optical_thresholds_remain_native_and_first_hit_unknown():
    l=label();m=project(camera(),np.eye(4),l)
    assert m['projection_pass'] and m['minimum_pixel_edge']==pytest.approx(50.)
    assert m['native_first_hit']=='unknown_required_for_each_read' and m['native_read_accepted'] is False
    bad=copy.deepcopy(l);bad['normal_world']*=-1
    assert 'label_facing_away' in project(camera(),np.eye(4),bad)['reasons']
    bad=copy.deepcopy(l);bad['corners_world'][:,2]=2.01
    assert 'outside_range' in project(camera(),np.eye(4),bad)['reasons']
    bad=copy.deepcopy(l);bad['corners_world'][:,:2]*=.1
    assert 'insufficient_pixel_size' in project(camera(),np.eye(4),bad)['reasons']
    bad=copy.deepcopy(l);bad['corners_world'][:,0]+=.64
    assert 'outside_camera' in project(camera(),np.eye(4),bad)['reasons']


def test_missing_actual_actor_calibration_and_missing_corners_stay_unknown():
    with pytest.raises(ValueError,match='unknown_missing_camera'):CameraModel.from_actor({})
    with pytest.raises(ValueError,match='exact_label_corners'):
        label_geometry({'id':'box','label_local_pose':{'position':[0,0,0],'normal_local':[0,-1,0]}})


def test_authored_corners_use_owner_rotation_and_no_runtime_cargo_pose():
    rec={'id':'box','position_xyz':[1,2,3],'rotation_xyzw':[0,0,math.sin(math.pi/4),math.cos(math.pi/4)],
        'label_local_pose':{'corners_local_xyz':[[-.1,-.2,-.05],[.1,-.2,-.05],[.1,-.2,.05],[-.1,-.2,.05]],'normal_local':[0,-1,0]}}
    geom=label_geometry(rec)
    assert geom['corners_world'].mean(0)==pytest.approx([1.2,2.,3.])
    assert geom['normal_world']==pytest.approx([1,0,0],abs=1e-12)
    assert 'nominal_not_live' in geom['pose_scope']


def test_all_37_public_obstacles_retained_and_rotated_footprint_blocked():
    obs=[{'id':str(i),'center_xyz':[50+i,50,0],'dimensions_xyz':[1,1,1],'yaw_rad':0} for i in range(36)]
    obs.append({'id':'rotated','center_xyz':[0,0,1],'dimensions_xyz':[2,.1,2],'yaw_rad':math.pi/2})
    nav=FootMap({'bounds_xy':[[-10,-10],[100,100]],'obstacles':obs},radius=.36)
    assert len(nav.ids)==37 and nav.free([0,.8]) is False and nav.free([2,2]) is True
    assert all(str(i) in nav.ids for i in range(36))


def test_nonzero_elevation_candidate_requires_real_platform_foot_zone():
    station={'center_xyz':[0,0,.02],'dimensions_xyz':[4,1.8,.04],'yaw_rad':0}
    assert inside_platform([0,0],station,.36)
    assert not inside_platform([0,.7],station,.36)


def test_three_reads_must_be_after_placement_and_within_60s_and_failure_invalidates():
    ledger=FreshReadLedger(['old','new','slot'],100.)
    with pytest.raises(ValueError,match='follow_completed_placement'):
        ledger.observe({'accepted':True,'entity_id':'old','sim_time':99,'evidence_id':'synthetic-test1'})
    for i,key in enumerate(['old','new','slot']):
        ledger.observe({'accepted':True,'entity_id':key,'sim_time':101+i,'evidence_id':f'synthetic-test{i}'})
    assert ledger.before_scan(161.) and not ledger.before_scan(161.01)
    assert ledger.observe({'accepted':False,'entity_id':'old'}) is False
    assert ledger.before_scan(104.) is False


def test_old_read_before_swap_cannot_survive_multi_minute_new_pick_and_placement():
    ledger=FreshReadLedger(['old','new','slot'],400.)
    with pytest.raises(ValueError):ledger.observe({'accepted':True,'entity_id':'old','sim_time':100.,'evidence_id':'synthetic-only'})


def test_sequence_has_no_swap_between_reads_and_never_claims_native_success():
    nav=FootMap({'bounds_xy':[[-10,-10],[10,10]],'obstacles':[]})
    rack={'xy':[0.,0.],'yaw_rad':0.,'elevation_m':.8}
    old={'xy':[5.,0.],'yaw_rad':math.pi}
    result=plan_fresh_read_routes([rack],[old],nav,{'max_speed_m_s':.04})
    assert result['status']=='nominal_candidates'
    for route in result['routes']:
        steps=route['steps'];assert steps[0]=='finish_replacement_placement_and_release'
        assert route['native_verified'] is False and route['ttl_verified'] is False
        assert route['native_first_hits_verified'] is False
        assert all('pick' not in s and 'swap' not in s for s in steps[steps.index('prepare_first_station_before_any_read')+1:])
        assert route['ranking_estimate_seconds']>route['optimistic_cap_bound_seconds']


def test_source_hull_occlusion_is_never_relabelled_as_native_first_hit():
    from fede.eal.g1_scan_plan import SourceSelfRays
    points=np.array(list(__import__('itertools').product([-.2,.2],[-.2,.2],[.4,.6])))
    checker=SourceSelfRays([{'body':'pelvis','path':'/synthetic/blocker','points_body_local':points}],{'pelvis':np.eye(4)})
    result=checker.inspect(np.eye(4),np.eye(4),label())
    assert result['status']=='blocked' and result['native_first_hit_verified'] is False


def test_native_receipt_ids_cannot_be_replayed_for_another_label():
    ledger=FreshReadLedger(['old','new','slot'],0.)
    ledger.observe({'accepted':True,'entity_id':'old','sim_time':1,'evidence_id':'synthetic-unique'})
    with pytest.raises(ValueError,match='duplicate_native_evidence'):
        ledger.observe({'accepted':True,'entity_id':'new','sim_time':2,'evidence_id':'synthetic-unique'})


def test_empty_hand_holonomic_reference_uses_source_caps_without_tangent_turn_tax():
    nav=FootMap({'bounds_xy':[[-10,-10],[10,10]],'obstacles':[]})
    rack={'xy':[0.,0.],'yaw_rad':math.pi/2,'elevation_m':0.}
    old={'xy':[5.,0.],'yaw_rad':math.pi/2}
    result=plan_fresh_read_routes([rack],[old],nav,{'max_speed_m_s':.04})
    for route in result['routes']:
        motion=route['motion_reference']
        assert motion['ground_speed_m_s']==.35 and motion['ground_turn_speed_rad_s']==.45
        assert motion['near_station_speed_m_s']==.25
        assert 'holonomic' in motion['ground_mode'] and motion['native_validated'] is False
        assert route['comparison_estimates']['prior_allground_0p25_tangent_turn_seconds']>route['ranking_estimate_seconds']
        assert route['steps'][-1]=='native_home_after_confirmation_if_elevated'
        assert route['prediction_reserve_s']==10.


def test_public_entrypoint_does_not_read_world_facts_or_invent_missing_camera():
    from fede.eal.g1_scan_plan import plan_exchange_reads
    result=plan_exchange_reads({'robot_observable':{'sim_time':10.},'world_fact':object()}, {}, {}, placement_complete_time=9.)
    assert result['status']=='unknown' and 'missing_camera_calibration' in result['reason']
    assert result['native_first_hits_verified'] is False


def test_motion_reference_is_actual_frozen_G1_source_caps():
    from fede.eal.g1_scan_plan import g1_motion_contract
    actual=g1_motion_contract()
    assert actual['drive_speed']==.35 and actual['turn_speed']==.45 and actual['final_speed']==.25
    assert actual['robot_radius']+actual['route_clearance_margin']==pytest.approx(.36)


def test_G1_camera_cannot_acquire_a_fictional_head_joint_or_free_look_rotation():
    cal={'head_link_name':'torso_link','head_to_optical_matrix':np.eye(4).tolist(),
        'width':640,'height':480,'intrinsics':{'fx':500,'fy':500,'cx':320,'cy':240}}
    with pytest.raises(ValueError,match='fixed_camera_rotation'):CameraModel(cal,provenance='synthetic_invalid')


@pytest.mark.parametrize('key',['fx','fy','cx','cy'])
def test_nonfinite_delivered_optics_fail_closed(key):
    from fede.eal.g1_camera import g1_tote_camera_mount
    cal={'head_link_name':'torso_link','head_to_optical_matrix':(g1_tote_camera_mount(np.eye(4))@np.diag([1.,-1.,-1.,1.])).tolist(),
        'width':640,'height':480,'intrinsics':{'fx':500.,'fy':500.,'cx':320.,'cy':240.}}
    cal['intrinsics'][key]=float('nan')
    with pytest.raises(ValueError,match='camera_intrinsics'):CameraModel(cal,provenance='synthetic_fault')


def test_nonfinite_label_cannot_pass_projection():
    bad=label();bad['corners_world'][0,0]=float('nan')
    with pytest.raises(ValueError,match='invalid_label_geometry'):project(camera(),np.eye(4),bad)


@pytest.mark.parametrize('fault',['negative_dimensions','nonfinite_center','unordered_bounds'])
def test_invalid_public_obstacle_map_is_unknown(fault):
    nav={'bounds_xy':[[-10,-10],[10,10]],'obstacles':[{'id':'kept','center_xyz':[0,0,1],'dimensions_xyz':[1,1,1]}]}
    if fault=='negative_dimensions':nav['obstacles'][0]['dimensions_xyz'][0]=-1
    elif fault=='nonfinite_center':nav['obstacles'][0]['center_xyz'][1]=float('nan')
    else:nav['bounds_xy'][1]=[-11,10]
    with pytest.raises(ValueError,match='invalid_public'):FootMap(nav)


def test_unknown_elevator_rate_is_not_replaced_with_a_guessed_speed():
    nav=FootMap({'bounds_xy':[[-10,-10],[10,10]],'obstacles':[]})
    with pytest.raises(ValueError,match='native_elevation_rate'):
        plan_fresh_read_routes([{'xy':[0,0],'yaw_rad':0,'elevation_m':.7}],
            [{'xy':[5,0],'yaw_rad':0}],nav,{})


def test_elevated_scan_candidate_obeys_actual_machine_docking_margin():
    from fede.eal.g1_scan_plan import enumerate_stations
    class SidewaysCamera:
        provenance='synthetic_exact_optics'
        width,height,K=640,480,{'fx':500.,'fy':500.,'cx':320.,'cy':240.}
        def optical(self,actor,*,base):
            frame=np.eye(4);frame[:3,:3]=[[1,0,0],[0,0,1],[0,-1,0]]
            frame[:3,3]=[base[0,3],base[1,3],.8];return frame
    # y=-.35 is both foot-safe and machine-dockable; y=-.55 is
    # foot-safe alone and must be excluded by the machine's .45m margin.
    l={'corners_world':np.asarray([[-.1,.2,.75],[.1,.2,.75],[.1,.2,.85],[-.1,.2,.85]]),
       'normal_world':np.asarray([0.,-1.,0.])}
    nav=FootMap({'bounds_xy':[[-10,-10],[10,10]],'obstacles':[]})
    actor={'odometry':{'quaternion_xyzw':[0,0,0,1]},
           'elevation_stations':{'shelf_lift':{'docking_margin_m':.45}}}
    station={'center_xyz':[0,0,.02],'dimensions_xyz':[4,1.8,.04],'upper_m':1.,'dock_margin_m':.4}
    result=enumerate_stations(SidewaysCamera(),actor,[l],nav,station,floor_pelvis_z=.7,heights=(.7,))
    assert result
    for row in result:
        assert row['docking_margin_m']==.45 and row['nominal_docking_zone']
        assert inside_platform(row['xy'],station,.45)
    # A source foot radius alone must never serve as the lift interlock.
    actor['elevation_stations']={};station.pop('dock_margin_m')
    with pytest.raises(ValueError,match='missing_native_docking_margin'):
        enumerate_stations(SidewaysCamera(),actor,[l],nav,station,floor_pelvis_z=.7,heights=(.7,))
