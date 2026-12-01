"""CPU contract checks; these fixtures are not physical trajectory evidence."""
from types import SimpleNamespace
import copy
import numpy as np
import pytest

from fede.eal.logistics_skills import LogisticsSkills, SHARED_TOOLS


@pytest.fixture
def host(monkeypatch):
    class FakeKinematics:
        arms = {hand: SimpleNamespace(shoulder=np.array([0., sign * .1, .2]))
                for hand, sign in (("left", 1), ("right", -1))}
        def frames(self, joints, base):
            return {"torso": np.eye(4), **{arm + suffix: np.eye(4)
                for arm in ("left", "right") for suffix in ("_grasp", "_palm")}}
    monkeypatch.setattr(LogisticsSkills, "_model", lambda self: FakeKinematics())
    names = [f"{side}_{i}" for side in ("left", "right") for i in range(7)]
    names += ["left_finger", "right_finger"]
    q = np.zeros(len(names))
    articulation = SimpleNamespace(dof_names=names, get_joint_positions=lambda: q.copy())
    controller = SimpleNamespace(arm_names={side: [f"{side}_{i}" for i in range(7)] for side in ("left", "right")},
        closed={"left": np.array([0.]), "right": np.array([0.])},
        hand_q={"left": np.array([14]), "right": np.array([15])})
    profile = {"id": "pal_tiago_dual", "joints": {name: {"control_limits": [-2., 2.]} for name in names}}
    profile["joints"]["left_finger"]["control_limits"] = [0., .045]
    profile["joints"]["right_finger"]["control_limits"] = [0., .045]
    controller.profile = profile
    native = SimpleNamespace(time=0., articulation=articulation, controller=controller,
        pelvis=SimpleNamespace(get_world_pose=lambda: (np.array([1., 0., 0.]), np.array([1., 0., 0., 0.]))),
        label_ids={"parcel_020": 1}, manifest={"objects": {"parcel_020": {"label": "cardboard box"}}})
    def snapshot():
        return SimpleNamespace(time=native.time, labels=np.array([[1, 1], [1, 1]]), depth=np.ones((2, 2)),
            rgb=np.zeros((2, 2, 3), dtype=np.uint8), intrinsics=np.array([[10., 0., 0.], [0., 10., 0.], [0., 0., 1.]]),
            world_camera=np.eye(4))
    native.snapshot = snapshot
    calls = []
    def command(value):
        calls.append(copy.deepcopy(value))
        for arm, values in value.get("arm_targets", {}).items():
            for name, v in zip(controller.arm_names[arm], values): q[names.index(name)] = v
        for arm, values in value.get("hand_targets", {}).items(): q[controller.hand_q[arm]] = values
        native.time += value["seconds"]
    backend = SimpleNamespace(native=native, initial_state={"qpos": [0.] * 7 + q.tolist()}, scene_manifest={},
        _public_job_instruction=lambda: {"target_id": "parcel_020"})
    owner = SimpleNamespace(_backend=backend, _knowledge={"robot_profile": profile,
        "action_contract": {"duration": {"quantum_seconds": .004, "maximum_seconds": 1.}}},
        command=command, observe=lambda: {"world_fact": {}, "robot_observable": {}}, calls=calls)
    return owner


def test_registered_tool_inventory_is_callable(host):
    api = LogisticsSkills(host)
    assert all(callable(getattr(api, name)) for name in SHARED_TOOLS)


def test_tiago_normalized_gripper_endpoints_use_real_source_control_bounds(host):
    from fede.eal.scenes.embodiments import native_profile
    source=native_profile('pal_tiago_dual')
    joint=source['joints'][source['joint_groups']['left_gripper'][0]]
    host._knowledge['robot_profile']['joints']['left_finger']=copy.deepcopy(joint)
    host._backend.native.gripper_contact_state=lambda arm:{'valid':True,'objects':[],'environment':[]}
    skills=LogisticsSkills(host)
    low,high=joint['control_limits']
    assert low>joint['limits'][0]  # The frozen safety margin must remain.
    assert skills._hand_targets({'left':0.})['left']==[low]
    assert skills._hand_targets({'left':1.})['left']==[high]
    result=skills.set_gripper(1.,arm='left')
    assert result['ok'] and skills.get_robot_state()['arms']['left']['gripper_position']==1.
    result=skills.close_gripper(arm='left')
    assert result['ok'] and host.calls[-1]['hand_targets']['left']==[low]
    assert skills.get_robot_state()['arms']['left']['gripper_position']==0.


@pytest.mark.parametrize('initial,reference,expected_bound',[(-6.5e-8,0.,0),(.35000001,.35,1)])
def test_tiago_home_uses_submitted_reference_and_retains_real_control_margin(host,initial,reference,expected_bound):
    from fede.eal.scenes.embodiments import native_profile
    native=host._backend.native
    original_read=native.articulation.get_joint_positions
    torso=[initial]
    native.articulation.dof_names.append('torso_lift_joint')
    native.articulation.get_joint_positions=lambda:np.r_[original_read(),torso[0]]
    native.controller.fixed_target=np.r_[original_read(),torso[0]]
    native.controller.arm_target=np.full(14,-6.5e-8)
    native.controller.last_submitted_targets={'joint_positions':{
        name:0. for name in native.articulation.dof_names}}
    native.controller.last_submitted_targets['joint_positions']['torso_lift_joint']=reference
    source_torso=native_profile('pal_tiago_dual')['joints']['torso_lift_joint']
    host._knowledge['robot_profile']['joints']['torso_lift_joint']=source_torso
    original_command=host.command
    def command(value):
        if 'torso_lift_joint' in value.get('joint_positions',{}):
            torso[0]=value['joint_positions']['torso_lift_joint']
        original_command(value)
    host.command=command
    skills=LogisticsSkills(host)
    assert skills.home['torso_lift_joint']==initial
    assert skills.home_commands['torso_lift_joint']==reference
    np.testing.assert_array_equal(skills._motor_references(['left'])['left'],np.zeros(7))
    torso[0]=.02
    result=skills.reset_torso()
    assert result['ok'] and result['steps_executed']==1
    assert host.calls[-1]['joint_positions']=={'torso_lift_joint':source_torso['control_limits'][expected_bound]}
    assert result['home_reference_projected'] is True
    assert result['recorded_home_reference_m']==reference
    assert result['recorded_home_encoder_m']==initial
    assert result['final_home_encoder_error_m']<=.01


def test_g1_arm_order_uses_actual_source_slice_contract(host):
    controller = host._backend.native.controller
    del controller.arm_names
    controller.profile = SimpleNamespace(robot=SimpleNamespace(joint_names=["body_" + str(i) for i in range(29)]))
    skills = LogisticsSkills(host)
    assert skills._names("left") == ["body_" + str(i) for i in range(15, 22)]
    assert skills._names("right") == ["body_" + str(i) for i in range(22, 29)]


def test_semantics_depth_geometry_and_frame_provenance(host):
    api = LogisticsSkills(host)
    segmented = api.segment_text("ego", "parcel_020")
    assert segmented["ok"] and segmented["uses_world_fact"]
    cloud = api.mask_to_point_cloud(segmented["masks"][0], "ego", "robot_base")
    assert np.allclose(cloud["points"][0], [-1., 0., 1.])
    assert cloud["pixels_uv"] == [[0, 0], [1, 0], [0, 1], [1, 1]]
    cropped = api.crop_point_cloud(cloud, [-1., -.01, .9], [-.95, .2, 1.1])
    assert cropped["pixels_uv"] == [[0, 0], [0, 1]]
    assert len(cropped["points"]) == len(cropped["colors"]) == len(cropped["pixels_uv"])
    localized = api.localize_object("parcel_020")
    assert localized["ok"] and localized["geometry"]["point_count"] == 4
    grasps = api.generate_grasps("ego", segmented["masks"][0])
    # This 100 mm square exceeds the actual source finger-line gap. A
    # successful geometric query must not fabricate five fitting grasps.
    assert grasps["ok"] and grasps["grasps"] == [] and not grasps["collision_verified"]
    assert grasps["reason"] == "no_source_calibrated_width_fit"
    assert api.select_grasp(grasps) is None
    host._backend.native.time = .004
    with pytest.raises(ValueError, match="stale"):
        api.mask_to_point_cloud(segmented["masks"][0], "ego")


def test_unavailable_requested_backend_not_silently_replaced(host):
    api = LogisticsSkills(host)
    mask = api.segment_text("ego", "parcel_020")["masks"][0]
    assert not api.generate_grasps("ego", mask, backend="unconfigured-grasp-provider")["ok"]
    assert not api.plan_motion([0.] * 7, strategy={"trajectory_planner": "curobo"})["ok"]
    assert host.calls == []


def test_joint_trajectory_and_home_have_measured_completion(host):
    api = LogisticsSkills(host)
    result = api.move_to_joints([.06] * 7, arm="left")
    assert result["ok"] and result["final_error_rad"] <= .01
    assert result["task_success"] is None
    assert api.go_home(arm="left")["ok"]
    assert np.allclose(host._backend.native.articulation.get_joint_positions()[:7], 0.)


def test_home_restores_original_motor_reference_and_checks_recorded_encoder_pose(host):
    native=host._backend.native
    native.controller.arm_target=np.r_[np.full(7,-.012),np.zeros(7)]
    api=LogisticsSkills(host)
    original=host.command
    def loaded_servo(command):
        changed=copy.deepcopy(command)
        if 'left' in changed.get('arm_targets',{}):
            changed['arm_targets']['left']=(np.asarray(changed['arm_targets']['left'])+.012).tolist()
        original(changed)
    host.command=loaded_servo
    host.command({'seconds':.04,'arm_targets':{'left':[.2]*7}})
    result=api.go_home(arm='left')
    assert result['ok'] and result['final_error_rad']<1e-9
    assert np.allclose(native.articulation.get_joint_positions()[:7],0.)
    assert result['task_success'] is None


def test_planned_measured_joint_coordinates_preserve_native_drive_sag_offset(host):
    native=host._backend.native
    original=host.command
    native.controller.arm_target=np.zeros(14)
    def loaded(command):
        changed=copy.deepcopy(command)
        for arm,values in changed.get('arm_targets',{}).items():
            index=0 if arm=='left' else 7
            native.controller.arm_target[index:index+7]=values
            changed['arm_targets'][arm]=(np.asarray(values)+.02).tolist()
        original(changed)
    host.command=loaded
    host.command({'seconds':.04,'arm_targets':{'left':[0.]*7}})
    api=LogisticsSkills(host)
    result=api.move_to_joints([.08]*7,arm='left')
    assert result['ok'] and result['final_error_rad']<1e-8
    assert result['target_space']=='measured_joint_position'
    assert np.allclose(native.controller.arm_target[:7],.06)
    assert api.go_home(arm='left')['ok']
    assert np.allclose(native.articulation.get_joint_positions()[:7],.02)


def test_tracking_reference_limits_reject_entire_path_before_first_command(host):
    native=host._backend.native
    native.controller.arm_target=np.r_[np.full(7,-.03),np.zeros(7)]
    api=LogisticsSkills(host)
    plan=api.plan_motion([-1.99]*7,arm='left')
    result=api.execute_trajectory(plan['trajectory'])
    assert not result['ok'] and result['error']['type']=='native_tracking_limit'
    assert result['diagnostics']['steps_executed']==0 and host.calls==[]


def test_complete_plan_prevalidation_before_first_action(host):
    api = LogisticsSkills(host)
    plan = api.plan_motion([.06] * 7, arm="left")["trajectory"]
    plan["joint_positions"][-1][0] = 20.
    with pytest.raises(ValueError, match="limits"):
        api.execute_trajectory(plan)
    assert not host.calls
    assert not api.move_to_joints([1.] * 7, max_steps=2)["ok"]
    assert not host.calls


def test_stale_plan_rejected_and_synchronized_commands_same_native_tick(host):
    api = LogisticsSkills(host)
    plan = api.plan_synchronized_motion({"left": [.04] * 7, "right": [-.08] * 7})
    assert plan["ok"]
    assert api.execute_trajectory(plan["trajectory"])["ok"]
    assert all(set(row["arm_targets"]) == {"left", "right"} for row in host.calls)
    before = len(host.calls)
    result = api.execute_trajectory(plan["trajectory"])
    assert not result["ok"] and result["error"]["type"] == "stale_start"
    assert len(host.calls) == before


def test_no_pixel_or_frame_substitution(host):
    api = LogisticsSkills(host)
    with pytest.raises(ValueError): api.segment_points("ego", [[100, 0]])
    with pytest.raises(ValueError): api.segment_text("invented_camera", "parcel_020")
    mask = api.segment_text("ego", "parcel_020")["masks"][0]
    with pytest.raises(ValueError): api.mask_to_point_cloud(mask, "ego", "unknown_frame")


def test_top_down_selection_filters_out_higher_scoring_side_grasps(host):
    api = LogisticsSkills(host)
    candidates = {"ok": True, "grasps": [
        {"score": .99, "pose": {"position": [0,0,0], "rpy_deg": [0,0,0], "frame": "world"}},
        {"score": .5, "pose": {"position": [0,0,0], "rpy_deg": [180,0,0], "frame": "world"}}]}
    assert api.select_grasp(candidates,"highest_score")["score"] == .99
    assert api.select_grasp(candidates,"top_down")["score"] == .5
    assert api.select_grasp({"ok":True,"grasps":candidates["grasps"][:1]},"top_down") is None


def test_pose_helpers_verify_cartesian_readback_and_preserve_requested_dt(host,monkeypatch):
    api = LogisticsSkills(host)
    pose = {"position": [0.,0.,1.], "quaternion_wxyz": [1.,0.,0.,0.], "frame":"world"}
    def solve(goal,**kwargs):
        return {"ok":True,"joint_positions":[.02]*7,"quality":{"converged":True}}
    host.solve_ik = solve
    result = api.move_to_pose(pose,strategy={"dt_s":.08})
    assert not result["ok"] and result["position_error_m"] == 1.
    assert all(row["seconds"] == .08 for row in host.calls)
    host.calls.clear()
    result = api.move_synchronized({"left":pose,"right":pose})
    assert not result["ok"] and result["pose_errors"]["right"]["position_m"] == 1.


@pytest.mark.parametrize('synchronized',[False,True])
@pytest.mark.parametrize('budget,converges',[(12,True),(4,False)])
def test_pose_helpers_wait_for_actual_motor_tracking_within_command_budget(host,monkeypatch,synchronized,budget,converges):
    api=LogisticsSkills(host)
    native=host._backend.native
    original=host.command
    def lagging(command):
        before=native.articulation.get_joint_positions()
        changed=copy.deepcopy(command)
        for arm,values in changed.get('arm_targets',{}).items():
            indices=[native.articulation.dof_names.index(n) for n in api._names(arm)]
            changed['arm_targets'][arm]=((before[indices]+values)/2).tolist()
        original(changed)
    host.command=lagging
    def measured_pose(arm):
        pose=np.eye(4)
        pose[0,3]=api._measured_joints()[api._names(arm)[0]]
        return pose
    monkeypatch.setattr(api,'_end_pose',measured_pose)
    host.solve_ik=lambda *args,**kwargs:{'joint_positions':[.08]*7,'quality':{'converged':True}}
    pose={'position':[.08,0,0],'quaternion_wxyz':[1,0,0,0],'frame':'world'}
    result=(api.move_synchronized({'left':pose,'right':pose},max_steps=budget,tolerance=.005)
            if synchronized else api.move_to_pose(pose,arm='left',max_steps=budget,tolerance=.005))
    assert result['ok'] is converges
    assert result['steps_executed']==len(host.calls)<=budget
    assert result['status']==('converged' if converges else 'step_limit')
    assert len(host.calls)>4 if converges else len(host.calls)==4
    assert all(command['seconds']==.04 for command in host.calls)
    assert result['task_success'] is None


def test_gripper_normalization_and_no_grasp_success_claim(host):
    api = LogisticsSkills(host)
    result = api.set_grippers({"left": 1., "right": .5})
    assert result["ok"] and result["grasp_verified"] is False
    assert np.allclose(host.calls[-1]["hand_targets"]["left"], [.045])
    before = len(host.calls)
    with pytest.raises(ValueError): api.set_grippers({"left": 2.})
    assert len(host.calls) == before


@pytest.mark.parametrize('robot,stroke',[('g1_dex3',1.),('pal_tiago_dual',.045)])
def test_gripper_completion_uses_source_normalized_stroke_and_reports_precision(host,robot,stroke):
    native=host._backend.native
    host._knowledge['robot_profile']['id']=robot
    if robot=='g1_dex3':
        native.controller.closed['left']=np.array([-stroke])
        measured=-.04*stroke
    else:
        measured=.96*stroke
    host.command({'seconds':.004,'hand_targets':{'left':[measured]}})
    before=len(host.calls)
    result=LogisticsSkills(host).open_gripper(arm='left')
    assert result['ok'] and result['steps_executed']==0
    assert result['final_normalized_error']==pytest.approx(.04)
    assert result['normalized_tolerance']==.05
    assert result['grasp_verified'] is False and len(host.calls)==before


@pytest.mark.parametrize('mode,ok,status', [
    ('object', True, 'contact_stall'), ('environment', False, 'environment_contact'),
    ('invalid', False, 'contact_sensor_invalid'), ('no_contact', False, 'gripper_step_limit')])
def test_gripper_stall_requires_valid_stable_object_contact(host,mode,ok,status):
    native = host._backend.native
    host.command({'seconds': .004, 'hand_targets': {'left': [.03]}})
    def blocked(command):
        host.calls.append(copy.deepcopy(command))
        native.time += command['seconds']
    host.command = blocked
    native.gripper_contact_state = lambda arm: {'valid': mode != 'invalid',
        'objects': ['box'] if mode == 'object' else [],
        'environment': ['shelf'] if mode == 'environment' else [], 'source':'CPU_fixture'}
    result = LogisticsSkills(host).close_gripper(max_steps=30)
    assert result['ok'] == ok
    assert result.get('status',result.get('error',{}).get('type')) == status
    assert result.get('grasp_verified',result.get('diagnostics',{}).get('grasp_verified')) is False
    if mode == 'object': assert result['steps_executed'] < 30


@pytest.mark.parametrize('rotation_offset_m',[0.,.05])
def test_native_navigation_uses_feedback_and_stops_on_blocked_goal(host,rotation_offset_m):
    from fede.eal.logistics_navigation import drive
    from fede.eal.scenes.embodiments import native_profile
    native = host._backend.native
    source = native_profile('pal_tiago_dual')
    host._knowledge['robot_profile'].update(base=source['base'],joint_groups={'wheels':source['joint_groups']['wheels']})
    for name in source['joint_groups']['wheels']:
        host._knowledge['robot_profile']['joints'][name] = source['joints'][name]
    pose = np.array([.4,.4,0.])
    native.pelvis.get_world_pose = lambda: (np.r_[pose[:2],0.], np.array([np.cos(pose[2]/2),0.,0.,np.sin(pose[2]/2)]))
    native.navigation = SimpleNamespace(occupied=np.zeros((60,60),dtype=bool),resolution=.05,T_map_px=np.diag([.05,.05,1.]))
    native.settings = SimpleNamespace(motion=SimpleNamespace(robot_radius=.01,route_clearance_margin=0.))
    velocity = np.zeros(3)
    angular = np.zeros(3)
    native.pelvis.get_linear_velocity = lambda: velocity.copy()
    native.pelvis.get_angular_velocity = lambda: angular.copy()
    def move(command):
        host.calls.append(copy.deepcopy(command))
        dt=command['seconds']
        if 'joint_velocities' in command:
            wheels=command['joint_velocities']
            left=np.mean([v for n,v in wheels.items() if 'left' in n])
            right=np.mean([v for n,v in wheels.items() if 'right' in n])
            v=(left+right)*source['base']['wheel_radius_m']/2
            # Explicit CPU feedback double with yaw resistance; this is not
            # a tire/contact simulation or evidence of native arrival.
            w=(right-left)*source['base']['wheel_radius_m']/source['base']['wheel_track_m']*.03
        else:
            v,_,w=command['base_velocity']
        # A body readback point offset from the rotation center moves during
        # turning even with zero common wheel speed. This CPU kinematic double
        # exposes the final-position/heading coupling; it is not native physics.
        velocity[:] = [v*np.cos(pose[2])-rotation_offset_m*w*np.sin(pose[2]),
                       v*np.sin(pose[2])+rotation_offset_m*w*np.cos(pose[2]),0.]
        pose[:2] += velocity[:2]*dt
        pose[2] += w*dt
        angular[:] = [0.,0.,w]
        native.time += dt
    host.command = move
    api = LogisticsSkills(host)
    plan={'route_waypoints_xy':[[.4,.4],[.7,.4]]}
    result=drive(api,plan,[.7,.4,1.2],tolerance_m=.02,tolerance_rad=.02,max_steps=5000)
    assert result['ok'] and result['position_error_m'] <= .02 and len(host.calls)>2, result
    assert set(host.calls[-1]['joint_velocities'].values()) == {0.}
    assert all(set(c['joint_velocities'])==set(source['joint_groups']['wheels'])
               for c in host.calls if 'joint_velocities' in c)
    before=len(host.calls)
    native.navigation.occupied[8,14]=True
    bad=drive(api,plan,[.7,.4,1.2],tolerance_m=.001,tolerance_rad=.001,max_steps=10)
    assert not bad['ok'] and bad['status']=='pose_approach_blocked'
    assert len(host.calls)==before


def test_g1_navigation_returns_native_arrival_miss_with_actual_readback(host):
    calls=[]
    host._cell=SimpleNamespace(navigate=lambda *args,**kwargs: pytest.fail('lossy exception wrapper'),
        skill=lambda name,arguments: calls.append((name,arguments)) or {
            'skill':'navigate','code':'ARRIVAL_NOT_VERIFIED','message':'settled outside requested precision','details':{}})
    host.plan_navigation=lambda goal: {'route_exists':True,'snap_distance_m':0.}
    result=LogisticsSkills(host).navigate_to_pose(1.029,0.,0.,tolerance_m=.015)
    assert result['ok'] is False and result['status']=='arrival_not_verified'
    assert result['position_error_m']==pytest.approx(.029)
    assert result['native_result']['code']=='ARRIVAL_NOT_VERIFIED'
    assert result['task_success'] is None
    assert calls==[('navigate',{'goal_xy_m':[1.029,0.],'snap':False,'yaw':0.,'arrival_precision_m':.015})]
    assert host.calls==[{'seconds':.004,'base_velocity':[0.,0.,0.]}]
    assert host._backend.native.time==.004


def test_g1_navigation_never_swallows_native_or_budget_stop(host):
    def latched_stop(*args,**kwargs):
        raise RuntimeError('latched native physical stop')
    host._cell=SimpleNamespace(navigate=lambda *args,**kwargs: None,skill=latched_stop)
    host.plan_navigation=lambda goal: {'route_exists':True,'snap_distance_m':0.}
    with pytest.raises(RuntimeError,match='latched native physical stop'):
        LogisticsSkills(host).navigate_to_pose(1.1,0.,0.)
    assert not host.calls


def test_g1_blocked_navigation_never_submits_even_a_stop_command(host):
    host._cell=SimpleNamespace(navigate=lambda *args,**kwargs:pytest.fail('blocked source navigation'))
    host.plan_navigation=lambda goal:{'route_exists':False,'snap_distance_m':100.}
    result=LogisticsSkills(host).navigate_to_pose(100.,100.,0.)
    assert result['error']['type']=='blocked_goal' and not host.calls


def test_collision_sync_is_one_joint_problem_without_interpolation_fallback(host,monkeypatch):
    from fede.eal import logistics_motion
    calls=[]
    def planner(skills,targets,options):
        calls.append(copy.deepcopy(targets))
        return {'ok':False,'error':{'type':'no_solution','message':'CPU obstructed joint problem'}}
    monkeypatch.setattr(logistics_motion,'plan',planner)
    api=LogisticsSkills(host)
    result=api.plan_synchronized_motion({'left':[.05]*7,'right':[-.05]*7},strategy={'trajectory_planner':'curobo'})
    assert result['error']['type']=='no_solution' and len(calls)==1 and set(calls[0])=={'left','right'}
    assert not host.calls


@pytest.mark.parametrize('change', ['other_arm','base','scene'])
def test_collision_context_changes_prevent_all_native_commands(host,monkeypatch,change):
    from fede.eal import logistics_planning_scene
    api=LogisticsSkills(host)
    path=api.plan_motion([.04]*7)['trajectory']
    context={'base':np.eye(4).tolist(),'joint_positions':api._measured_joints(),'scene_hash':'sha256:fixture'}
    current=copy.deepcopy(context)
    if change=='other_arm': current['joint_positions']['right_0'] += .1
    if change=='base': current['base'][0][3] += .1
    if change=='scene': current['scene_hash']='sha256:changed'
    path.update(collision_aware=True,planning_context=context)
    monkeypatch.setattr(logistics_planning_scene,'capture',lambda skills:copy.deepcopy(current))
    result=api.execute_trajectory(path)
    assert not result['ok'] and result['error']['type'].startswith('stale_')
    assert not host.calls
