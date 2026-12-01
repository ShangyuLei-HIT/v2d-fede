"""Synthetic geometric/controller checks, not native stability certificates."""
import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import ConvexHull

from fede.eal.g1_navigation import SourceEnvelope,NativeNavigator,DockNavigator,base_matrix
from fede.eal.g1_scan_plan import FootMap


def actor(x=0.,y=0.,z=.7,time=1.,yaw=0.):
    return {'sim_time':time,'odometry':{'position_xyz':[x,y,z],
        'quaternion_xyzw':[0,0,math.sin(yaw/2),math.cos(yaw/2)],
        'pose_window_ready':True,'pose_window_velocity_xyz':[0.,0.,0.]}}


def box(center,half):
    points=np.asarray(list(itertools.product(*[[-h,h] for h in half])))+center
    hull=ConvexHull(points)
    return points,hull.equations


def envelope(obstacles):
    e=object.__new__(SourceEnvelope)
    e.navigation={'bounds_xy':[[-5,-5],[5,5]],'obstacles':obstacles}
    e.obstacles=[];e.static_hulls=[];e.placed=[]
    e.held_identity=None;e.contained_ids=set();e.support_paths=set();e.foot_paths=set();e.gripper_paths=set();e.contacts=[]
    for row in obstacles:
        points,planes=box(np.asarray(row['center_xyz']),np.asarray(row['dimensions_xyz'])/2)
        encoded=(row['id'],planes[:,:3],-planes[:,3],points.min(0),points.max(0))
        e.obstacles.append(encoded);e.static_hulls.append(encoded)
        e.placed.append({'path':row['id'],'vertices':points,'representation':'analytic_box','vertex_frame':'world','canonical_entity_id':None})
    e.placed_bounds=np.asarray([[row['vertices'].min(0),row['vertices'].max(0)] for row in e.placed]).reshape(-1,2,3)
    points,planes=box(np.zeros(3),np.full(3,.1))
    e.measured_parts=lambda a,base=None:[('/synthetic/robot',points,planes,base_matrix(a) if base is None else base)]
    e.radius=lambda *args,**kw:.55
    return e


def motion():
    return SimpleNamespace(drive_speed=.35,final_speed=.25,turn_speed=.45,min_close_speed=.05,min_turn_speed=.15,close_gain=1.,
        loaded_drive_speed=.25,loaded_turn_speed=.3,loaded_approach_distance=.65,
        loaded_approach_drive_speed=.12,loaded_approach_turn_speed=.15)


def test_exact_3D_source_dock_does_not_treat_whole_table_height_as_solid():
    row={'id':'table','center_xyz':[0,0,.2],'dimensions_xyz':[2.,2.,.1]}
    e=envelope([row])
    assert not FootMap(e.navigation,.55).free([0,0])
    assert e.clear(actor())[0]  # source robot hull is above the actual tabletop
    e.straight(actor(-1),[1,0],0.)
    assert e.navigation['obstacles']==[row]


def test_source_linear_dock_checks_midpoint_and_cannot_drop_a_real_obstacle():
    e=envelope([{'id':'rack-post','center_xyz':[0,0,.7],'dimensions_xyz':[.2,.2,1.]}])
    assert e.clear(actor(-1))[0] and e.clear(actor(1))[0]
    with pytest.raises(ValueError,match='dock_collision'):e.straight(actor(-1),[1,0],0.)
    assert e.navigation['obstacles'][0]['id']=='rack-post'


def test_global_route_retains_all_obstacles_and_uses_source_full_radius():
    rows=[{'id':str(i),'center_xyz':[-4.+i*.02,4.,1.],'dimensions_xyz':[.01,.01,1.]} for i in range(36)]
    rows.append({'id':'blocking-post','center_xyz':[1,0,.7],'dimensions_xyz':[.2,1.,1.]})
    e=envelope(rows);n=NativeNavigator(e,actor(),[2.,0.],0.,motion())
    assert len(n.report['all_public_obstacle_ids'])==37 and n.radius==.55
    assert any(abs(point[1])>.7 for point in n.path)
    velocity,reached=n.command(actor())
    assert np.linalg.norm(velocity[:2])<=.35 and not reached


def test_complete_dock_connects_global_staging_to_goal_even_when_coarse_goal_is_blocked():
    row={'id':'table','center_xyz':[3.,.4,.7],'dimensions_xyz':[.4,.6,.4]}
    e=envelope([row]);goal=[3.,-.4]
    assert not FootMap(e.navigation,.55).free(goal)
    assert e.clear(actor(*goal))[0]
    navigator=DockNavigator(e,actor(0.,-.4),goal,0.,motion())
    assert navigator.report['path'][-1]==goal
    assert navigator.report['all_public_obstacle_ids']==['table']
    assert navigator.stage=='transit'
    # The final source-exact segment is a separate native stage, not a false
    # arrival when the conservative global route only reaches its staging.
    first,_=navigator.command(actor(0.,-.4))
    assert first[0]>0
    a=actor(*navigator.end,time=2.)
    navigator.command(a);a['sim_time']=2.6
    _,reached=navigator.command(a)
    assert not reached and navigator.stage=='dock'


def test_missing_actual_pose_velocity_cannot_report_native_arrival():
    e=envelope([]);n=NativeNavigator(e,actor(),[1.,0.],0.,motion())
    a=actor(1.);a['odometry']['pose_window_ready']=False
    with pytest.raises(ValueError,match='pose_velocity_window'):n.command(a)


def test_loaded_navigation_reads_real_source_caps_and_no_progress_is_explicit_failure():
    e=envelope([])
    cargo={'position':[0.,0.,1.2],'quaternion_xyzw':[0,0,0,1]}
    n=NativeNavigator(e,actor(),[1.5,0.],0.,motion(),cargo=cargo,half_extents=[.2,.2,.2])
    velocity,_=n.command(actor(),cargo=cargo)
    assert np.linalg.norm(velocity[:2])<=motion().loaded_drive_speed
    assert abs(velocity[2])<=motion().loaded_turn_speed
    with pytest.raises(ValueError,match='no_measured_progress'):n.command(actor(time=16.1),cargo=cargo)


def test_real_heading_error_outside_original_tolerance_uses_existing_turn_floor():
    error=.08374481668228917  # measured controlled-interruption evidence
    m=motion();old_command=float(np.clip(error,-m.turn_speed,m.turn_speed))
    # A CPU dead-zone fixture demonstrates the original small command cannot
    # move this actuator. This is not a physical G1 reachability certificate.
    assert abs(old_command)<m.min_turn_speed
    old_yaw=0. if abs(old_command)<m.min_turn_speed else old_command*.1
    assert old_yaw==0.
    n=NativeNavigator(envelope([]),actor(),[0.,0.],error,m)
    velocity,reached=n.command(actor())
    assert velocity[:2]==[0.,0.] and not reached
    assert velocity[2]==pytest.approx(m.min_turn_speed)
    moved_yaw=velocity[2]*.1
    assert abs(error-moved_yaw)<.08
    assert n.command(actor(time=1.1,yaw=moved_yaw))==([0.,0.,0.],False)
    assert n.command(actor(time=1.61,yaw=moved_yaw))==([0.,0.,0.],True)


def test_stalled_yaw_is_rejected_after_15s_even_while_position_makes_progress():
    n=NativeNavigator(envelope([]),actor(),[2.,0.],.2,motion())
    for time,x in [(1.,0.),(6.,.4),(11.,.8)]:
        assert not n.command(actor(x=x,time=time))[1]
    with pytest.raises(ValueError,match='no_measured_yaw_progress_for_15s'):
        n.command(actor(x=1.2,time=16.))


def test_stalled_yaw_is_bounded_when_position_is_already_reached():
    n=NativeNavigator(envelope([]),actor(),[0.,0.],.08374481668228917,motion())
    n.command(actor())
    with pytest.raises(ValueError,match='no_measured_yaw_progress_for_15s'):
        n.command(actor(time=16.))


def test_stalled_position_is_rejected_even_while_yaw_makes_progress():
    n=NativeNavigator(envelope([]),actor(),[2.,0.],.8,motion())
    for time,yaw in [(1.,0.),(6.,.03),(11.,.06)]:
        n.command(actor(time=time,yaw=yaw))
    with pytest.raises(ValueError,match='no_measured_progress_for_15s'):
        n.command(actor(time=16.,yaw=.09))


def test_measured_yaw_progress_renews_only_yaw_clock_and_wraps_angles():
    n=NativeNavigator(envelope([]),actor(yaw=math.pi-.1),[0.,0.],-math.pi+.1,motion())
    first,_=n.command(actor(yaw=math.pi-.1))
    assert first[2]>0.  # cross +pi by the short .2rad rotation
    n.command(actor(time=15.,yaw=math.pi-.07))
    assert n.yaw_progress_time==15.
    assert not n.command(actor(time=16.,yaw=math.pi-.07))[1]


@pytest.mark.parametrize('error',[-.08374481668228917,.08374481668228917,-1.,1.])
def test_loaded_near_goal_turn_floor_never_exceeds_loaded_approach_cap(error):
    cargo={'position':[0.,0.,1.2],'quaternion_xyzw':[0,0,0,1]}
    m=motion();m.loaded_approach_turn_speed=.12  # cap has precedence over .15 floor
    n=NativeNavigator(envelope([]),actor(),[.5,0.],error,m,cargo=cargo,half_extents=[.2,.2,.2])
    velocity,reached=n.command(actor(),cargo=cargo)
    assert not reached and math.copysign(1.,velocity[2])==math.copysign(1.,error)
    assert abs(velocity[2])==pytest.approx(.12)
    assert np.linalg.norm(velocity[:2])<=m.loaded_approach_drive_speed


def test_original_arrival_threshold_stopped_window_and_half_second_settle_remain():
    n=NativeNavigator(envelope([]),actor(),[0.,0.],.079,motion())
    assert n.command(actor())==([0.,0.,0.],False)
    assert n.command(actor(time=1.49))==([0.,0.,0.],False)
    assert n.command(actor(time=1.5))==([0.,0.,0.],True)
    n=NativeNavigator(envelope([]),actor(),[0.,0.],.081,motion())
    assert n.command(actor())[0][2]==pytest.approx(.15)
    moving=actor();moving['odometry']['pose_window_velocity_xyz']=[.026,0.,0.]
    n=NativeNavigator(envelope([]),moving,[0.,0.],0.,motion())
    assert n.command(moving)[1] is False and n.settled_since is None


@pytest.mark.parametrize('loaded,expected_drive,expected_turn',[(False,.35,.45),(True,.25,.30)])
def test_far_route_still_honors_original_normal_and_loaded_caps(loaded,expected_drive,expected_turn):
    cargo={'position':[0.,0.,1.2],'quaternion_xyzw':[0,0,0,1]} if loaded else None
    n=NativeNavigator(envelope([]),actor(),[2.,0.],1.,motion(),cargo=cargo,half_extents=[.2,.2,.2])
    velocity,reached=n.command(actor(),cargo=cargo)
    assert not reached and np.linalg.norm(velocity[:2])==pytest.approx(expected_drive)
    assert velocity[2]==pytest.approx(expected_turn)


def test_heading_floor_does_not_bypass_actual_robot_or_carried_cargo_collision():
    e=envelope([{'id':'rack-post','center_xyz':[0,0,.7],'dimensions_xyz':[.2,.2,1.]}])
    n=NativeNavigator(e,actor(-1),[-1.,0.],.08374481668228917,motion())
    with pytest.raises(ValueError,match='actual_source_footprint_blocked'):
        n.command(actor())
    cargo={'position':[0.,0.,.7],'quaternion_xyzw':[0,0,0,1]}
    n=NativeNavigator(e,actor(-1),[-1.,0.],.08374481668228917,motion(),cargo=cargo,half_extents=[.2,.2,.2])
    with pytest.raises(ValueError,match='carried_assembly_outer_bound'):
        n.command(actor(-1),cargo=cargo)
