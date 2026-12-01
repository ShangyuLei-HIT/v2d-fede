"""Unscored G1 v2 native lift/carry/return diagnostic.

Original mechanical two_hand_pick performs the grasp on this fresh root.
The diagnostic returns the parcel to its original fixed support; it never
labels conveyor transport or a completed sorting task as static placement.
"""

def plan_summary(value):
    if not value.get('ok'):
        context = value.get('diagnostics',{}).get('planning_context',{})
        return {'ok':False,'error':value.get('error'),'status':value.get('status'),
            'scene_hash':context.get('scene_hash'),'collision_aware':value.get('collision_aware')}
    path = value['trajectory']
    return {'ok':True, 'collision_aware':value.get('collision_aware'),
        'trajectory':{key:path.get(key) for key in ['joint_positions','expected_start','joint_names','arm','dt_s','planner','planning_provider','planning_diagnostics']},
        'scene_hash':path['planning_context']['scene_hash'],
        'attachments':[{'object_id':row['object_id'],'carrier':row['carrier'],'arms':row['arms'],
            'sphere_count':len(row['spheres']),'contained_by':row.get('contained_by')}
            for row in path['planning_context']['attachments']]}

def require_ok(result, label):
    if result.get('ok') is not True:
        raise ValueError(label + ': ' + str(result))
    return result

def quat_rotation(q):
    w, x, y, z = q
    return np.asarray([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def pose_frame(pose):
    result = np.eye(4)
    result[:3,:3] = quat_rotation(pose['quaternion_wxyz'])
    result[:3,3] = pose['position']
    return result

def rotation_error(left,right):
    value = (float(np.sum(np.diag(np.asarray(left) @ np.asarray(right).T)))-1.)*.5
    return math.acos(max(-1.,min(1.,value)))

def relative_grip_errors(object_pose,tcp_poses,frozen_object_from_tcp):
    inverse = np.linalg.inv(pose_frame(object_pose))
    errors = {}
    for arm in ['left','right']:
        current = inverse @ pose_frame(tcp_poses[arm])
        previous = np.asarray(frozen_object_from_tcp[arm])
        errors[arm] = {'translation_m':float(np.linalg.norm(current[:3,3]-previous[:3,3])),
            'rotation_rad':rotation_error(current[:3,:3],previous[:3,:3])}
    return errors

def return_guard(parcel,grip_errors):
    evidence = parcel.get('hand_link_force_evidence',{})
    if (parcel.get('contacts_valid') is not True or evidence.get('valid') is not True
            or evidence.get('source') != 'PhysX_contact_force_matrix'):
        return 'missing native force channels'
    if float(np.linalg.norm(np.asarray(parcel['angular_velocity']))) > .5:
        return 'cargo angular speed exceeds diagnostic stop speed'
    for name,value in parcel.get('hand_link_force_n',{}).items():
        if not math.isfinite(float(value)) or value < 0.:
            return 'invalid native force'
        if value > (30. if 'finger' in name or 'hand' in name else 60.):
            return 'native hand contact exceeds diagnostic stop force'
    if any(row['translation_m'] > .03 or row['rotation_rad'] > .15 for row in grip_errors.values()):
        return 'measured object-to-hand relation changed beyond carry guard'
    return None

def stop_return(api,memory,observation,reason):
    state = api.get_robot_state()
    target = api.get_task_context()['target_id']
    parcel = observation['world_fact']['physics']['objects'][target]
    memory['return_abort'] = {'reason':reason,'parcel':parcel,'no_further_descent':True}
    api.command({'seconds':.004,'base_velocity':[0.,0.,0.],
        'arm_targets':{arm:state['arms'][arm]['joint_positions'] for arm in ['left','right']}})
    if parcel.get('support_contacts'):
        api.set_grippers({'left':1.,'right':1.})
    raise ValueError('native G1 return stopped: '+reason)

def measured_bimanual_return(api,memory,initial):
    target = api.get_task_context()['target_id']
    state = api.get_robot_state()
    parcel = api.observe()['world_fact']['physics']['objects'][target]
    inverse = np.linalg.inv(pose_frame(parcel))
    frozen = {arm:(inverse @ pose_frame(state['arms'][arm]['end_effector_pose'])).tolist()
        for arm in ['left','right']}
    memory['return_grip_relation'] = {'object_from_tcp':frozen,
        'source':'measured native object and TCP transforms at return start',
        'scope':'planning assumption checked against native readback after every command'}
    profile = api.knowledge('robot_profile')
    names = {arm:state['arms'][arm]['joint_names'] for arm in ['left','right']}
    bounds = {arm:np.asarray([profile['joints'][name].get('control_limits',profile['joints'][name]['limits'])
        for name in names[arm]]) for arm in names}
    offsets = {arm:np.zeros(len(names[arm])) for arm in names}
    initialized = False
    phase = 'clearance'
    initial_center = np.asarray(initial['position'])
    clearance = initial_center + np.asarray([0.,0.,.12])
    desired_q = np.asarray(initial['quaternion_wxyz'])
    memory['measured_return'] = {'phase':phase,'samples':[],
        'max_translation_step_m':.002,'max_rotation_step_rad':.012,
        'command_period_s':.04,'object_state_written':False,'task_success_claimed':False}
    for count in range(900):
        observation = api.observe()
        parcel = observation['world_fact']['physics']['objects'][target]
        state = api.get_robot_state()
        tcp_poses = {arm:state['arms'][arm]['end_effector_pose'] for arm in names}
        grip_errors = relative_grip_errors(parcel,tcp_poses,frozen)
        guard = return_guard(parcel,grip_errors)
        if guard is not None:
            stop_return(api,memory,observation,guard)
        if phase == 'descent' and parcel.get('support_contacts'):
            memory['measured_return'].update(phase='support_observed',support_contact_object=parcel,
                grip_errors_at_support=grip_errors)
            if abs(parcel['position'][2]-initial_center[2]) > .02:
                stop_return(api,memory,observation,'support reached outside original return height')
            api.command({'seconds':.004,'base_velocity':[0.,0.,0.],
                'arm_targets':{arm:state['arms'][arm]['joint_positions'] for arm in names}})
            return
        if not all(arm in parcel.get('hand_contacts',[]) for arm in names):
            stop_return(api,memory,observation,'bilateral native contact lost before support')
        current = np.asarray(parcel['position'])
        current_q = np.asarray(parcel['quaternion_wxyz'])
        if float(np.dot(current_q,desired_q)) < 0.:
            current_q = -current_q
        angle = 2*math.acos(min(1.,abs(float(np.dot(current_q,desired_q)))))
        if phase == 'clearance' and float(np.linalg.norm(current-clearance)) <= .004:
            phase = 'upright'
        if phase == 'upright' and angle <= .04:
            phase = 'descent'
        destination = initial_center if phase == 'descent' else clearance
        delta = destination-current
        next_position = current+delta*min(1.,.002/max(float(np.linalg.norm(delta)),1e-9))
        fraction = 0. if phase == 'clearance' else min(1.,.012/max(angle,1e-9))
        next_q = current_q*(1-fraction)+desired_q*fraction
        next_q = next_q/np.linalg.norm(next_q)
        object_goal = np.eye(4)
        object_goal[:3,:3] = quat_rotation(next_q)
        object_goal[:3,3] = next_position
        goals = {}
        for arm in names:
            tcp_goal = object_goal @ np.asarray(frozen[arm])
            goals[arm] = {'position':tcp_goal[:3,3].tolist(),'rotation':tcp_goal[:3,:3].tolist()}
        seed = {name:state['joint_positions'][name] for arm in names for name in names[arm]}
        solved = api.solve_ik(goals,seed_joints=seed,max_nfev=300)
        quality = solved['quality']
        if (quality['converged'] is not True
                or any(value > .003 for value in quality['position_errors_m'].values())
                or any(value > .04 for value in quality['rotation_errors_rad'].values())):
            stop_return(api,memory,observation,'source dual IK failed within declared accuracy')
        raw = observation['world_fact']['controller']['arm_target']
        references = {'left':np.asarray(raw[:7]),'right':np.asarray(raw[7:])}
        motors = {}
        for arm in names:
            measured = np.asarray([state['joint_positions'][name] for name in names[arm]])
            desired = np.asarray([solved['joint_positions'][name] for name in names[arm]])
            if not initialized:
                offsets[arm] = references[arm]-measured
            offsets[arm] = np.clip(offsets[arm]+.6*(desired-measured)*.04,-.15,.15)
            motor = references[arm]+np.clip(desired+offsets[arm]-references[arm],-.02,.02)
            if bool(np.any(motor < bounds[arm][:,0])) or bool(np.any(motor > bounds[arm][:,1])):
                stop_return(api,memory,observation,'source motor limit reached')
            motors[arm] = motor.tolist()
        initialized = True
        memory['measured_return']['phase'] = phase
        if count % 10 == 0:
            memory['measured_return']['samples'].append({'time':state['timestamp_s'],'phase':phase,
                'object_position':parcel['position'],'rotation_error_rad':angle,
                'grip_errors':grip_errors,'hand_force_n':parcel['hand_force_n']})
        api.command({'seconds':.04,'base_velocity':[0.,0.,0.],'arm_targets':motors})
    stop_return(api,memory,api.observe(),'bounded physical return budget exhausted')

def check_stable_placement(before,final,initial):
    dot = abs(sum(a*b for a,b in zip(before['quaternion_wxyz'],final['quaternion_wxyz'])))
    return bool(before.get('support_contacts') and final.get('support_contacts')
        and not before.get('hand_contacts') and not final.get('hand_contacts')
        and abs(final['position'][2]-initial['position'][2]) <= .02
        and float(np.linalg.norm(np.asarray(before['linear_velocity']))) <= .02
        and float(np.linalg.norm(np.asarray(final['linear_velocity']))) <= .02
        and float(np.linalg.norm(np.asarray(before['angular_velocity']))) <= .1
        and float(np.linalg.norm(np.asarray(final['angular_velocity']))) <= .1
        and 2*math.acos(min(1.,dot)) <= .02
        and float(np.linalg.norm(np.asarray(final['position'])-before['position'])) <= .003)

def policy(api,memory,public_task):
    if api.get_robot_state()['embodiment'] != 'g1_dex3':
        raise ValueError('this functional diagnostic requires native G1')
    shared_tool_checks(api,memory,public_task)
    memory['scope'] = 'unscored lift/carry/return tools; full sorting judged independently by frozen native predicates'
    memory['task_success_claimed'] = False
    memory['torso_applicability'] = api.move_torso(0.)
    memory['empty_close'] = require_ok(api.close_gripper(arm='left',max_steps=250),'empty close')
    memory['empty_open'] = require_ok(api.open_gripper(arm='left'),'empty open')
    before = api.get_base_pose()
    memory['navigation_candidates'] = []
    chosen = None
    for distance in [.25,.18,.4]:
        for offset in [0.,math.pi/2.,-math.pi/2.,math.pi]:
            point = [before[0]+distance*math.cos(before[2]+offset),before[1]+distance*math.sin(before[2]+offset)]
            route = api.plan_navigation(point)
            memory['navigation_candidates'].append({'goal':point,'plan':route})
            if route['route_exists'] and route['snap_distance_m'] <= .015:
                chosen = point
                break
        if chosen is not None:
            break
    if chosen is None:
        raise ValueError('no exact reachable native navigation test')
    memory['navigation'] = require_ok(api.navigate_to_pose(chosen[0],chosen[1],before[2],tolerance_m=.1),'nonzero navigation')
    memory['base_after'] = api.get_base_pose()
    memory['base_displacement_m'] = math.hypot(memory['base_after'][0]-before[0],memory['base_after'][1]-before[1])
    clock = api.get_robot_state()['timestamp_s']
    memory['blocked_navigation'] = api.navigate_to_pose(100.,100.,0.)
    memory['blocked_navigation_no_action'] = api.get_robot_state()['timestamp_s'] == clock
    if memory['blocked_navigation'].get('ok') is True or not memory['blocked_navigation_no_action']:
        raise ValueError('blocked route was not rejected without movement')
    target = api.get_task_context()['target_id']
    initial = api.observe()['world_fact']['physics']['objects'][target]
    memory['contact_initial_object'] = initial
    memory['native_pick_result'] = api.primitive('two_hand_pick',target,standoff=.34,opening=.04,lift=.10)
    lifted = api.observe()['world_fact']['physics']['objects'][target]
    memory['contact_lifted_object'] = lifted
    memory['actual_object_lift_m'] = lifted['position'][2]-initial['position'][2]
    if (memory['actual_object_lift_m'] < .06 or lifted.get('support_contacts')
            or not all(arm in lifted.get('hand_contacts',[]) for arm in ['left','right'])):
        raise ValueError('original native pick lacks bilateral contact and unsupported lift')
    memory['contact_close'] = require_ok(api.close_gripper(arm='left',max_steps=250),'actual contact close')
    state = api.get_robot_state()
    goals = {}
    for arm in ['left','right']:
        goal = state['arms'][arm]['end_effector_pose']
        goal['position'][2] += .02
        goals[arm] = goal
    planned = api.plan_synchronized_motion(goals,strategy={'trajectory_planner':'curobo'})
    memory['actual_held_plan'] = plan_summary(planned)
    if planned.get('ok') is True:
        memory['actual_held_execution'] = api.execute_trajectory(planned['trajectory'])
    measured_bimanual_return(api,memory,initial)
    memory['contact_release'] = require_ok(api.set_grippers({'left':1.,'right':1.}),'native bilateral release')
    for count in range(10):
        api.command({'seconds':.1,'base_velocity':[0.,0.,0.]})
    before_settle = api.observe()['world_fact']['physics']['objects'][target]
    for count in range(5):
        api.command({'seconds':.1,'base_velocity':[0.,0.,0.]})
    final = api.observe()['world_fact']['physics']['objects'][target]
    memory['contact_placed_object_before'] = before_settle
    memory['contact_placed_object'] = final
    memory['stable_place_observed'] = check_stable_placement(before_settle,final,initial)
    if not memory['stable_place_observed']:
        raise ValueError('native static support/release at original height did not stabilize')
    if memory['actual_held_plan'].get('ok') is not True or memory.get('actual_held_execution',{}).get('ok') is not True:
        raise ValueError('carried cuRobo plan/execution failed; actual return evidence retained')
    api.mark('unscored_g1_lift_carry_return_combination_closed')


def shared_tool_checks(api, memory, public_task):
    before = api.observe()
    state = api.get_robot_state()
    memory['initial_state'] = state
    memory['task_context'] = api.get_task_context()
    memory['skill_read'] = api.read_skill('aspire.working.navigation', start=35, end=52)
    read = memory['skill_read']
    memory['skill_usage'] = api.report_skill_usage(read['skill_id'],read['version'],read['skill_hash'],'useful',['inspected frozen navigation guidance before measured route planning'])
    memory['task_metadata'] = api.get_task_metadata()
    memory['controller_metadata'] = api.get_controller_metadata()
    memory['base_before'] = api.get_base_pose()
    memory['observed'] = bool(api.get_observation())
    segmented = api.segment_text('head', 'box')
    memory['segmentation'] = segmented
    if segmented['masks']:
        mask = segmented['masks'][0]
        index = mask['runs'][0][0]
        memory['point_segmentation'] = api.segment_points('head', [[index % mask['shape'][1], index // mask['shape'][1]]])
        memory['localization_world'] = api.localize_object(segmented['labels'][0], source='world_fact')
        cloud = api.mask_to_point_cloud(mask, 'head', 'world')
        memory['geometry'] = api.estimate_geometry(cloud)
        cropped = api.crop_point_cloud(cloud, [-100., -100., -100.], [100., 100., 100.])
        memory['cropped_geometry'] = api.estimate_geometry(cropped)
        grasps = api.generate_grasps('head', mask)
        memory['grasp_proposal'] = api.select_grasp(grasps)
    target = list(state['arms']['left']['joint_positions'])
    target[0] += .02
    plan = api.plan_motion(target, arm='left', strategy={'trajectory_planner':'curobo'})
    memory['single_plan'] = plan_summary(plan)
    if plan['ok']:
        memory['single_execution'] = api.execute_trajectory(plan['trajectory'])
        if memory['single_execution']['ok']:
            measured = memory['single_execution']['robot_state']['arms']['left']['joint_positions']
            expected = plan['trajectory']['joint_positions'][-1]
            memory['single_readback_error_rad'] = max(abs(a-b) for a,b in zip(measured,expected))
            memory['single_measured_displacement_rad'] = max(abs(a-b) for a,b in zip(measured,memory['initial_state']['arms']['left']['joint_positions']))
    updated = api.get_robot_state()
    memory['known_nonzero_pose'] = updated['arms']['left']['end_effector_pose']
    targets = {}
    for arm in ['left', 'right']:
        values = list(updated['arms'][arm]['joint_positions'])
        values[0] += .02
        targets[arm] = values
    plan = api.plan_synchronized_motion(targets, strategy={'trajectory_planner':'curobo'})
    memory['dual_start_state'] = updated
    memory['dual_plan'] = plan_summary(plan)
    if plan['ok']:
        memory['dual_execution'] = api.execute_trajectory(plan['trajectory'])
        if memory['dual_execution'].get('ok'):
            memory['dual_readback_errors_rad'] = {}
    execution = memory.get('dual_execution')
    arms = execution.get('robot_state',{}).get('arms',{}) if isinstance(execution,dict) else {}
    missing = [arm for arm in ['left','right'] if not isinstance(arms.get(arm),dict)
        or not isinstance(arms[arm].get('joint_positions'),list)
        or len(arms[arm]['joint_positions']) != len(memory['dual_start_state']['arms'][arm]['joint_positions'])]
    memory['dual_readback_status'] = {'status':'missing_native_readback' if missing else 'available',
        'missing_arms':missing,'execution_dispatched':isinstance(execution,dict),
        'execution_ok':execution.get('ok') if isinstance(execution,dict) else None}
    memory['dual_measured_displacements_rad'] = {}
    require_ok(memory['dual_plan'],'shared tools: dual_plan')
    if not isinstance(execution,dict):
        raise ValueError('shared tools: dual execution absent; original plan result retained')
    require_ok(execution,'shared tools: dual_execution')
    if missing:
        raise ValueError('shared tools: dual readback missing: '+str(missing))
    memory['dual_measured_displacements_rad'] = {arm:max(abs(a-b) for a,b in zip(
        arms[arm]['joint_positions'],memory['dual_start_state']['arms'][arm]['joint_positions']))
        for arm in ['left','right']}
    memory['dual_readback_errors_rad'] = {arm:max(abs(a-b) for a,b in zip(
        arms[arm]['joint_positions'],values[-1])) for arm,values in plan['trajectory']['joint_positions'].items()}
    updated = api.get_robot_state()
    desired = memory['initial_state']['arms']['left']['end_effector_pose']
    memory['source_ik_nonzero'] = api.solve_ik(desired, arm='left')
    plan = api.plan_motion(desired, arm='left', strategy={'trajectory_planner':'curobo'})
    memory['pose_plan'] = plan_summary(plan)
    if plan['ok']:
        memory['pose_execution'] = api.execute_trajectory(plan['trajectory'])
        if memory['pose_execution']['ok']:
            actual = memory['pose_execution']['robot_state']['arms']['left']['end_effector_pose']
            memory['pose_readback_position_error_m'] = float(np.linalg.norm(np.asarray(actual['position'])-desired['position']))
            dot = abs(sum(a*b for a,b in zip(actual['quaternion_wxyz'],desired['quaternion_wxyz'])))
            memory['pose_readback_rotation_error_rad'] = 2*math.acos(min(1.,dot))
    state = api.get_robot_state()
    memory['move_joints'] = api.move_to_joints(memory['initial_state']['arms']['left']['joint_positions'], arm='left')
    state = api.get_robot_state()
    desired = memory['known_nonzero_pose']
    memory['move_pose'] = api.move_to_pose(desired, arm='left', tolerance=.02, strategy={'trajectory_planner':'curobo'})
    state = api.get_robot_state()
    memory['move_dual'] = api.move_synchronized({arm: memory['initial_state']['arms'][arm]['joint_positions'] for arm in ['left','right']}, tolerance=.02, strategy={'trajectory_planner':'curobo'})
    memory['home'] = api.go_home(arm='left')
    state = api.get_robot_state()
    memory['step'] = api.step({'arms':{'left':{'mode':'joint_position','target':state['arms']['left']['joint_positions']}}})
    state = api.get_robot_state()
    goal = list(state['arms']['left']['joint_positions'])
    goal[0] += .01
    stale = api.plan_motion(goal, arm='left', strategy={'trajectory_planner':'curobo'})
    other = list(state['arms']['right']['joint_positions'])
    other[0] += .04
    memory['change_other_arm'] = api.move_to_joints(other, arm='right')
    if stale['ok']:
        clock = api.get_robot_state()['timestamp_s']
        memory['stale_execution'] = api.execute_trajectory(stale['trajectory'])
        memory['stale_no_native_action'] = api.get_robot_state()['timestamp_s'] == clock
    state = api.get_robot_state()
    impossible = state['arms']['left']['end_effector_pose']
    impossible['position'] = [100.,100.,100.]
    clock = state['timestamp_s']
    memory['unreachable_plan'] = plan_summary(api.plan_motion(impossible, arm='left', strategy={'trajectory_planner':'curobo'}))
    memory['unreachable_no_native_action'] = api.get_robot_state()['timestamp_s'] == clock
    for key in ['single_plan','single_execution','dual_plan','dual_execution','pose_plan','pose_execution','move_joints','move_pose','move_dual','home','step']:
        require_ok(memory.get(key,{}), 'shared tools: '+key)
    if memory.get('single_measured_displacement_rad',0.) <= .005 or any(value <= .005 for value in memory['dual_measured_displacements_rad'].values()):
        raise ValueError('shared plans did not cause measured nonzero native motion')
