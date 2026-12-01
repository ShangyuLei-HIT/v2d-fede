"""Unscored G1 s06 original-work-order single-hand lift/carry/return diagnostic.

Grasp uses the original source guarded pick prefix on a fresh native root.
Return references stay fixed while real native encoder/pose errors settle.
Original s01/parcel020 focus is unchanged and remains independently unresolved.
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

def return_contact_guard(parcel):
    evidence = parcel.get('hand_link_force_evidence',{})
    if parcel.get('contacts_valid') is not True or evidence.get('valid') is not True:
        return 'native contact channels invalid'
    if evidence.get('source') != 'PhysX_contact_force_matrix':
        return 'native contact force provenance invalid'
    forces = parcel.get('hand_link_force_n',{})
    if not forces or any(not math.isfinite(float(v)) or v < 0. for v in forces.values()):
        return 'native contact forces invalid'
    # Conservative action guard, separate from the frozen native grader.
    # The source realistic_v1 judgement declares 30N finger/60N wrist severe.
    for name,value in forces.items():
        if value > (30. if 'finger' in name or 'hand' in name else 60.):
            return 'native hand contact exceeds diagnostic stop force'
    if float(np.linalg.norm(np.asarray(parcel['angular_velocity']))) > .5:
        return 'cargo rotation exceeds diagnostic stop speed'
    return None

def stop_return(api,memory,observation,reason):
    state = api.get_robot_state()
    target = memory['functional_target_id']
    parcel = observation['world_fact']['physics']['objects'][target]
    memory['return_abort'] = {'reason':reason,'parcel':parcel,
        'native_time':state['timestamp_s'],'no_further_descent':True}
    api.command({'seconds':.004,'base_velocity':[0.,0.,0.],
        'arm_targets':{'right':state['arms']['right']['joint_positions']}})
    if parcel.get('support_contacts'):
        api.open_gripper(arm='right')
    raise ValueError('native G1 return stopped: '+reason)

def object_goal_tcp(parcel,tcp,position,rotation):
    # Re-estimate the instantaneous grasp relation from measured channels.
    # It is a motion hypothesis; native contact and slip are checked below.
    object_now = pose_frame(parcel)
    tcp_now = pose_frame(tcp)
    tcp_from_object = np.linalg.inv(tcp_now) @ object_now
    object_goal = np.eye(4)
    object_goal[:3,:3] = rotation
    object_goal[:3,3] = position
    return object_goal @ np.linalg.inv(tcp_from_object)

def rotation_distance(a,b):
    return math.acos(min(1.,max(-1.,float((np.sum(np.diag(a.T @ b))-1.)/2.))))

def quaternion_step(current,goal,max_angle):
    # Shortest-path slerp gives an actual bounded rotation, including small
    # angles. Both endpoints are command references, not a drifting readback.
    goal = np.asarray(goal)
    current = np.asarray(current)
    dot = float(np.dot(current,goal))
    if dot < 0.:
        goal = -goal
        dot = -dot
    half_angle = math.acos(min(1.,max(-1.,dot)))
    if half_angle < 1e-9:
        return goal.copy()
    weight = min(1.,max_angle/(2*half_angle))
    result = (math.sin((1-weight)*half_angle)*current + math.sin(weight*half_angle)*goal)/math.sin(half_angle)
    return result/np.linalg.norm(result)

def fixed_target_motor_reference(desired,measured,offsets,previous):
    # IK returns measured encoder coordinates. The native controller submits
    # arm_targets directly, without another gravity/reference compensation.
    # Initialize motor-minus-measured once; integrate the FIXED encoder error.
    updated = np.clip(offsets+.6*(desired-measured)*.04,-.15,.15)
    motor = previous+np.clip(desired+updated-previous,-.02,.02)
    return motor,updated

def measured_return_to_support(api,memory,initial):
    target = memory['functional_target_id']
    names = api.get_robot_state()['arms']['right']['joint_names']
    limits = np.asarray(api.knowledge('calibration')['arm_limits']['right']).T
    initial_center = np.asarray(initial['position'])
    original_q = np.asarray(initial['quaternion_wxyz'])
    clearance_center = initial_center + np.asarray([0.,0.,.12])
    log = {'source':'measured native object/TCP with fixed object and encoder waypoints',
        'parent_programs':['g1_sorting_v2.py','tiago_sorting_v7.py'],'feedback_revision':'g1_v3_fixed_segment_reference',
        'object_state_written':False,'stable_place_thresholds_changed':False,
        'max_translation_step_m':.002,'max_rotation_step_rad':.02,
        'command_period_s':.04,'max_commands':900,'max_commands_per_segment':75,
        'max_reanchors_per_reference':3,'joint_tolerance_rad':.004,
        'grasp_relation_translation_guard_m':.03,'grasp_relation_rotation_guard_rad':.15,
        'tcp_position_tolerance_m':.003,'tcp_rotation_tolerance_rad':.04,
        'object_position_tolerance_m':.004,'object_rotation_tolerance_rad':.04,
        'original_support_plane_z_m':min(row[2] for row in initial['corners']),
        'samples':[],'segments':[],'phase':'clearance'}
    memory['measured_return'] = log
    offsets = None
    phase = 'clearance'
    segment = None
    cursor = None
    clearance_q = None
    reanchors = 0
    for count in range(900):
        observation = api.observe()
        physics = observation['world_fact']['physics']
        parcel = physics['objects'][target]
        state = api.get_robot_state()
        log['command_count'] = count
        guard = return_contact_guard(parcel)
        if guard is not None:
            stop_return(api,memory,observation,guard)
        if physics.get('physics_valid') is not True or physics.get('robot_upright') is not True:
            stop_return(api,memory,observation,'native physics invalid or robot not upright')
        supported = bool(parcel.get('support_contacts'))
        if phase == 'descent' and supported:
            # First support ends descent BEFORE any error integration, even
            # when a fixed endpoint has not converged. Never press against it.
            log.update(phase='support_observed',support_contact_object=parcel,
                support_contact_time=state['timestamp_s'])
            if abs(parcel['position'][2]-initial['position'][2]) > .02:
                stop_return(api,memory,observation,'support reached outside original return-height requirement')
            api.command({'seconds':.004,'base_velocity':[0.,0.,0.],
                'arm_targets':{'right':state['arms']['right']['joint_positions']}})
            return
        if supported:
            stop_return(api,memory,observation,'unexpected support before guarded descent')
        if 'right' not in parcel.get('hand_contacts',[]):
            stop_return(api,memory,observation,'measured right-hand custody lost before support')
        current = pose_frame(parcel)
        tcp = pose_frame(state['arms']['right']['end_effector_pose'])
        measured = np.asarray([state['joint_positions'][name] for name in names])
        references = observation['world_fact']['controller']['arm_target']
        previous = np.asarray(references[7:])
        if offsets is None:
            offsets = previous-measured
            if any(abs(float(value)) > .15 for value in offsets):
                stop_return(api,memory,observation,'initial native reference offset exceeds original compensation bound')
            cursor = current.copy()
            cursor_q = np.asarray(parcel['quaternion_wxyz'])
            clearance_q = cursor_q.copy()
            log['initial_reference_coordinates'] = {'joint_names':names,
                'measured_encoder_rad':measured.tolist(),'submitted_motor_rad':previous.tolist(),
                'motor_minus_measured_rad':offsets.tolist(),'offset_application_count':1,
                'native_controller_adds_reference_offset':False}
            grasp_reference = np.linalg.inv(tcp) @ current
            log['initial_tcp_from_object'] = grasp_reference.tolist()
        measured_grasp = np.linalg.inv(tcp) @ current
        grasp_translation = float(np.linalg.norm(measured_grasp[:3,3]-grasp_reference[:3,3]))
        grasp_rotation = rotation_distance(measured_grasp[:3,:3],grasp_reference[:3,:3])
        log['latest_grasp_relation_errors'] = {'translation_m':grasp_translation,'rotation_rad':grasp_rotation}
        if grasp_translation > .03 or grasp_rotation > .15:
            stop_return(api,memory,observation,'native object-to-hand relation changed beyond source carry guard')
        if segment is not None:
            joint_error = max(abs(float(value)) for value in segment['desired']-measured)
            tcp_error = float(np.linalg.norm(tcp[:3,3]-segment['tcp_goal'][:3,3]))
            tcp_angle = rotation_distance(tcp[:3,:3],segment['tcp_goal'][:3,:3])
            object_error = float(np.linalg.norm(current[:3,3]-cursor[:3,3]))
            object_angle = rotation_distance(current[:3,:3],cursor[:3,:3])
            errors = {'joint_error_rad':joint_error,'tcp_error_m':tcp_error,
                'tcp_error_rad':tcp_angle,'object_error_m':object_error,'object_error_rad':object_angle}
            segment['record']['latest_errors'] = errors
            segment['record']['last_native_time'] = state['timestamp_s']
            joint_settled = joint_error <= .004
            complete = (joint_settled and tcp_error <= .003 and tcp_angle <= .04
                and object_error <= .004 and object_angle <= .04)
            if segment['commands'] > 0 and complete:
                segment['record']['settled'] = True
                segment['record']['commands'] = segment['commands']
                segment = None
                reanchors = 0
            elif segment['commands'] >= 5 and joint_settled and (tcp_error > .003 or tcp_angle > .04
                    or object_error > .004 or object_angle > .04):
                # A settled encoder target can reveal real base/grasp motion.
                # Re-measure only at this boundary; preserve the absolute
                # object reference and phase orientation while solving again.
                segment['record']['settled'] = False
                segment['record']['commands'] = segment['commands']
                segment['record']['reanchor_same_object_reference'] = True
                segment = None
                reanchors += 1
                if reanchors > 3:
                    stop_return(api,memory,observation,'fixed object reference did not converge after bounded measured reanchors')
            elif segment['commands'] >= 75:
                stop_return(api,memory,observation,'fixed encoder/pose segment did not converge within bounded hold')
        phase_rotation = quat_rotation(clearance_q if phase == 'clearance' else original_q)
        phase_position = clearance_center if phase != 'descent' else initial_center
        if segment is None:
            at_position = float(np.linalg.norm(current[:3,3]-phase_position)) <= .004
            at_rotation = rotation_distance(current[:3,:3],phase_rotation) <= .04
            if at_position and at_rotation and phase != 'descent':
                phase = 'upright' if phase == 'clearance' else 'descent'
                # A transition starts from the last fixed reference. The next
                # phase endpoint stays tied to the original scene object.
                reanchors = 0
                phase_rotation = quat_rotation(original_q)
                phase_position = clearance_center if phase == 'upright' else initial_center
            if reanchors == 0:
                delta = phase_position-cursor[:3,3]
                cursor[:3,3] = cursor[:3,3] + delta*min(1.,.002/max(float(np.linalg.norm(delta)),1e-9))
                cursor_q = quaternion_step(cursor_q,clearance_q if phase == 'clearance' else original_q,.02)
                cursor[:3,:3] = quat_rotation(cursor_q)
            tcp_goal = object_goal_tcp(parcel,state['arms']['right']['end_effector_pose'],
                cursor[:3,3],cursor[:3,:3])
            seed = {name:state['joint_positions'][name] for name in names}
            solved = api.solve_ik({'right':{'position':tcp_goal[:3,3].tolist(),
                'rotation':tcp_goal[:3,:3].tolist()}},seed_joints=seed,max_nfev=150)
            quality = solved['quality']
            if (quality['converged'] is not True or quality['position_errors_m']['right'] > .003
                    or quality['rotation_errors_rad']['right'] > .04):
                stop_return(api,memory,observation,'source IK failed within declared native-source accuracy')
            desired = np.asarray([solved['joint_positions'][name] for name in names])
            record = {'index':len(log['segments']),'phase':phase,'native_start_time':state['timestamp_s'],
                'object_reference':cursor.tolist(),'tcp_reference':tcp_goal.tolist(),
                'fixed_measured_encoder_goal_rad':desired.tolist(),'source_ik_quality':quality,
                'reanchors_for_reference':reanchors,'commands':0,'settled':False}
            log['segments'].append(record)
            segment = {'desired':desired,'tcp_goal':tcp_goal,'commands':0,'record':record}
        motor,offsets = fixed_target_motor_reference(segment['desired'],measured,offsets,previous)
        if bool(np.any(motor < limits[:,0])) or bool(np.any(motor > limits[:,1])):
            stop_return(api,memory,observation,'source motor limit reached')
        if count % 10 == 0:
            log['samples'].append({'phase':phase,'time':state['timestamp_s'],
                'segment_index':segment['record']['index'],'position':parcel['position'],
                'rotation_error_rad':rotation_distance(current[:3,:3],quat_rotation(original_q)),
                'fixed_object_reference':cursor.tolist(),'fixed_encoder_goal_rad':segment['desired'].tolist(),
                'hand_force_n':parcel['hand_force_n'],'support_contacts':parcel['support_contacts']})
        log['phase'] = phase
        segment['commands'] += 1
        segment['record']['commands'] = segment['commands']
        api.command({'seconds':.04,'base_velocity':[0.,0.,0.],
            'arm_targets':{'right':motor.tolist()}})
    stop_return(api,memory,api.observe(),'bounded return motion budget exhausted')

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
    memory['scope'] = 'unscored single-hand lift/carry/return tools; original full sorting work order remains native judged'
    memory['task_success_claimed'] = False
    memory['functional_target_id'] = 'parcel_target'
    memory['functional_target_selection'] = {'source':'existing parcel_target in unchanged original s06 full-inventory work order',
        'work_order_modified':False,'formal_s01_focus_replaced':False}
    target = memory['functional_target_id']
    if target not in api.knowledge('native_manifest')['objects']:
        raise ValueError('functional target is absent from original native inventory')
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
    initial = api.observe()['world_fact']['physics']['objects'][target]
    memory['contact_initial_object'] = initial
    memory['native_pick_result'] = api.primitive('single_hand_pick',target,hand='right')
    lifted = api.observe()['world_fact']['physics']['objects'][target]
    memory['contact_lifted_object'] = lifted
    memory['actual_object_lift_m'] = lifted['position'][2]-initial['position'][2]
    if (memory['actual_object_lift_m'] < .06 or lifted.get('support_contacts')
            or 'right' not in lifted.get('hand_contacts',[])):
        raise ValueError('original native pick lacks right-hand contact and unsupported actual lift')
    memory['contact_close'] = require_ok(api.close_gripper(arm='right',max_steps=250),'actual contact close')
    state = api.get_robot_state()
    pose = state['arms']['right']['end_effector_pose']
    pose['position'][2] += .02
    planned = api.plan_motion(pose,arm='right',strategy={'trajectory_planner':'curobo'})
    memory['actual_held_plan'] = plan_summary(planned)
    if planned.get('ok') is True:
        memory['actual_held_execution'] = api.execute_trajectory(planned['trajectory'])
    measured_return_to_support(api,memory,initial)
    memory['contact_release'] = require_ok(api.open_gripper(arm='right'),'native right-hand release')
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
    api.mark('unscored_g1_single_hand_lift_carry_return_combination_closed')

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
