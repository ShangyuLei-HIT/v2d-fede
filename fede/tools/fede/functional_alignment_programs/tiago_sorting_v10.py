"""Unscored fresh-root TIAGO functional combination diagnostic.

Derived from v8, whose fixed-reference return remains unmodified.
Use explicit offline world-fact rigid-box geometry in the actual visible
initial API call; retain separate sensor/world geometry receipts and reject
original API poses that cannot pass the full box through the open jaw.
The selected target API candidate supplies actual pickup goals; this source is
a fresh-root diagnostic, not evidence of native grasp or sorting success.
All movement uses published native motor actions; no imported physical state.
The original return height, velocity and stability conditions remain below.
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
        if 'right' in name and value > (30. if 'finger' in name else 60.):
            return 'native hand contact exceeds diagnostic stop force'
    if float(np.linalg.norm(np.asarray(parcel['angular_velocity']))) > .5:
        return 'cargo rotation exceeds diagnostic stop speed'
    return None

def stop_return(api,memory,observation,reason):
    state = api.get_robot_state()
    values = state['arms']['right']['joint_positions']
    target = api.get_task_context()['target_id']
    parcel = observation['world_fact']['physics']['objects'][target]
    memory['return_abort'] = {'reason':reason,'parcel':parcel,
        'native_time':state['timestamp_s'],'no_further_descent':True}
    # Remove the accumulated downward reference before stopping. If support
    # already carries the object, open by one native controller quantum too.
    # This is physical relief, never an object state edit or success claim.
    command = {'seconds':.004,'base_velocity':[0.,0.,0.],
        'arm_targets':{'right':values}}
    if parcel.get('support_contacts'):
        profile = api.knowledge('robot_profile')
        command['hand_targets'] = {'right':[profile['joints'][name]['control_limits'][1]
            for name in profile['joint_groups']['right_gripper']]}
    api.command(command)
    raise ValueError('measured return stopped: '+reason)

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

def measured_return_to_support(api,memory,initial,closed):
    target = api.get_task_context()['target_id']
    profile = api.knowledge('robot_profile')
    names = profile['joint_groups']['right_arm']
    limits = np.asarray([profile['joints'][name]['control_limits'] for name in names])
    initial_center = np.asarray(initial['position'])
    original_q = np.asarray(initial['quaternion_wxyz'])
    clearance_center = initial_center + np.asarray([0.,0.,.12])
    log = {'source':'measured native object/TCP with fixed object and encoder waypoints',
        'parent_program':'tiago_sorting_v6.py','feedback_revision':'v7_fixed_segment_reference',
        'object_state_written':False,'stable_place_thresholds_changed':False,
        'max_translation_step_m':.002,'max_rotation_step_rad':.02,
        'command_period_s':.04,'max_commands':900,'max_commands_per_segment':75,
        'max_reanchors_per_reference':3,'joint_tolerance_rad':.004,
        'grasp_relation_translation_guard_m':.02,'grasp_relation_rotation_guard_rad':.15,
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
            if abs(parcel['position'][2]-closed['position'][2]) > .02:
                stop_return(api,memory,observation,'support reached outside original return-height requirement')
            api.command({'seconds':.004,'base_velocity':[0.,0.,0.],
                'arm_targets':{'right':state['arms']['right']['joint_positions']}})
            return
        if supported:
            stop_return(api,memory,observation,'unexpected support before guarded descent')
        if not parcel.get('hand_contacts') or parcel.get('hand_force_n',{}).get('right',0.) <= 1.:
            stop_return(api,memory,observation,'measured right-hand custody lost before support')
        current = pose_frame(parcel)
        tcp = pose_frame(state['arms']['right']['end_effector_pose'])
        measured = np.asarray([state['joint_positions'][name] for name in names])
        references = observation['world_fact']['controller']['last_submitted_targets']['joint_positions']
        previous = np.asarray([references[name] for name in names])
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
        if grasp_translation > .02 or grasp_rotation > .15:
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
                'rotation':tcp_goal[:3,:3].tolist()}},seed_joints=seed,max_nfev=150,
                joint_limit_reserve={name:[.08,.08] for name in names})
            quality = solved['quality']
            if (quality['converged'] is not True or quality['position_errors_m']['right'] > .003
                    or quality['rotation_errors_rad']['right'] > .04):
                stop_return(api,memory,observation,'source IK failed within original accuracy/reserve')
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

def source_waypoint(api, memory, point, rotation, label):
    current = api.get_robot_state()
    names = current['arms']['right']['joint_names']
    seed = {name: current['joint_positions'][name] for name in names}
    solved = api.solve_ik({'right':{'position':point.tolist(), 'rotation':rotation.tolist()}},
        seed_joints=seed, max_nfev=300, joint_limit_reserve={name:[.08,.08] for name in names})
    memory['contact_waypoints'].append({'label':label, 'source_ik_quality':solved['quality']})
    if (solved['quality']['converged'] is not True
            or solved['quality']['position_errors_m']['right'] > .003
            or solved['quality']['rotation_errors_rad']['right'] > .04):
        raise ValueError('source IK position/rotation requirement failed: ' + label)
    target = [solved['joint_positions'][name] for name in names]
    path = require_ok(api.plan_motion(target, arm='right',
        strategy={'trajectory_planner':'interpolation','dt_s':.1}), label + ': native joint path')
    require_ok(api.execute_trajectory(path['trajectory']), label + ': execution')
    settled = require_ok(api.move_to_joints(target, arm='right', tolerance=.004, max_steps=150), label + ': readback')
    memory['contact_waypoints'][-1]['final_joint_error_rad'] = settled['final_error_rad']
    memory['contact_waypoints'][-1]['actual_tcp'] = api.get_robot_state()['arms']['right']['end_effector_pose']

def contact_check(api, memory):
    target = api.get_task_context()['target_id']
    native = api.observe()['world_fact']['physics']
    initial = native['objects'][target]
    memory['contact_initial_object'] = initial
    memory['contact_waypoints'] = []
    memory['contact_recipe_posture_revision'] = 'v10: unchanged v8 return, source accuracy and limits; explicit offline native_geometry world_fact_box_corners on initial real mask; full measured object/open-jaw feasibility gate; no program pose/offset adaptation'
    memory['contact_recipe_sources'] = ['src/fede/eal/tiago_sorting_grasp_probe.py',
        'src/fede/eal/tiago_narrow_sorting_probe.py']
    require_ok(api.move_torso(.2), 'compact torso')
    state = api.get_robot_state()
    base = np.asarray(state['world_from_robot_base'])
    profile = api.knowledge('robot_profile')
    memory['compact_candidates'] = []
    compact_done = False
    for forward,lateral,height in [[.35,.4,.95],[.4,.35,1.],[.4,.4,1.]]:
        compact = {arm:{'position':(base[:3,:3] @ np.asarray([forward,lateral*(1 if arm=='left' else -1),height]) + base[:3,3]).tolist()} for arm in ['left','right']}
        compact_seed = {name:value for arm in ['left','right'] for name,value in zip(state['arms'][arm]['joint_names'],[.2,-.8,1.4,2.2,0.,0.,0.])}
        solved = api.solve_ik(compact,seed_joints=compact_seed,max_nfev=300)
        margin = min(min(solved['joint_positions'][name]-profile['joints'][name]['control_limits'][0],profile['joints'][name]['control_limits'][1]-solved['joint_positions'][name]) for arm in ['left','right'] for name in state['arms'][arm]['joint_names'])
        row = {'position_base':[forward,lateral,height],'source_ik_quality':solved['quality'],'minimum_joint_margin_rad':margin}
        memory['compact_candidates'].append(row)
        if solved['quality']['converged'] is not True or margin < .06:
            continue
        goals = {arm:[solved['joint_positions'][name] for name in state['arms'][arm]['joint_names']] for arm in ['left','right']}
        compact_path = require_ok(api.plan_synchronized_motion(goals,strategy={'dt_s':.1}),'compact path')
        executed = api.execute_trajectory(compact_path['trajectory'])
        row['execution'] = executed
        if not executed['ok'] and executed.get('error',{}).get('type')=='native_tracking_limit' and executed.get('diagnostics',{}).get('steps_executed')==0:
            continue
        require_ok(executed,'compact execution')
        require_ok(api.move_synchronized(goals,tolerance=.01,max_steps=180),'compact readback')
        compact_done = True
        break
    if not compact_done:
        raise ValueError('no source compact pose with executable motor-reference reserve')
    parcel = api.observe()['world_fact']['physics']['objects'][target]
    rotation = quat_rotation(parcel['quaternion_wxyz'])
    yaw = math.atan2(rotation[1,0],rotation[0,0]) + math.pi/2.
    forward = np.asarray([math.cos(yaw), math.sin(yaw)])
    left = np.asarray([-forward[1],forward[0]])
    dock = np.asarray(parcel['position'][:2]) - forward*.70 + left*.15
    memory['source_recipe_dock'] = [float(dock[0]),float(dock[1]),yaw]
    route = api.plan_navigation(dock.tolist())
    memory['source_recipe_dock_route'] = route
    if not route['route_exists'] or route['snap_distance_m'] > .15:
        raise ValueError('source dock has no nearby legal native route')
    dock = np.asarray(route['nearest_reachable_goal_xy'])
    memory['contact_dock'] = [float(dock[0]),float(dock[1]),yaw]
    memory['contact_navigation'] = require_ok(api.navigate_to_pose(float(dock[0]),float(dock[1]),yaw,
        tolerance_m=.015,tolerance_rad=.015,max_steps=2000), 'source dock navigation')
    memory['navigation'] = memory['contact_navigation']
    memory['base_after'] = api.get_base_pose()
    memory['base_displacement_m'] = math.hypot(memory['base_after'][0]-memory['base_before'][0],memory['base_after'][1]-memory['base_before'][1])
    require_ok(api.move_torso(.33,tolerance=.01,max_steps=500), 'grasp torso')
    require_ok(api.open_gripper(arm='right'), 'pregrasp open')
    selected = choose_pick_candidate(api, memory)
    execute_selected_pick_candidate(api,memory,selected)
    memory['contact_close'] = api.close_gripper(arm='right',max_steps=400)
    require_ok(memory['contact_close'], 'measured contact closure')
    closed = api.observe()['world_fact']['physics']['objects'][target]
    memory['contact_closed_object'] = closed
    if not closed.get('hand_contacts') or closed.get('hand_force_n',{}).get('right',0.) <= 1.:
        raise ValueError('native right hand contact not established')
    grasp_tcp = api.get_robot_state()['arms']['right']['end_effector_pose']
    actual_wrist = quat_rotation(grasp_tcp['quaternion_wxyz'])
    source_waypoint(api,memory,np.asarray(grasp_tcp['position'])+np.asarray([0.,0.,.12]),actual_wrist,'physical_lift')
    lifted = api.observe()['world_fact']['physics']['objects'][target]
    memory['contact_lifted_object'] = lifted
    memory['actual_object_lift_m'] = lifted['position'][2] - closed['position'][2]
    if (memory['actual_object_lift_m'] < .06 or lifted.get('support_contacts')
            or lifted.get('hand_force_n',{}).get('right',0.) <= 1.):
        raise ValueError('native contact plus lift plus support clearance not established')
    carry_goal = api.get_robot_state()['arms']['right']['end_effector_pose']
    carry_goal['position'][2] += .025
    carry = api.plan_motion(carry_goal,arm='right',strategy={'trajectory_planner':'curobo'})
    memory['actual_held_plan'] = plan_summary(carry)
    if carry['ok']:
        memory['actual_held_execution'] = api.execute_trajectory(carry['trajectory'])
    measured_return_to_support(api, memory, initial, closed)
    memory['contact_release'] = require_ok(api.open_gripper(arm='right'), 'native release')
    for count in range(10):
        api.command({'seconds':.1,'base_velocity':[0.,0.,0.]})
    before_settle = api.observe()['world_fact']['physics']['objects'][target]
    for count in range(5):
        api.command({'seconds':.1,'base_velocity':[0.,0.,0.]})
    final = api.observe()['world_fact']['physics']['objects'][target]
    memory['contact_placed_object'] = final
    orientation_dot = abs(sum(a*b for a,b in zip(before_settle['quaternion_wxyz'],final['quaternion_wxyz'])))
    memory['place_angle_change_rad'] = 2*math.acos(min(1.,orientation_dot))
    memory['stable_place_observed'] = bool(final.get('support_contacts') and not final.get('hand_contacts')
        and abs(final['position'][2]-closed['position'][2]) <= .02
        and before_settle.get('support_contacts') and not before_settle.get('hand_contacts')
        and float(np.linalg.norm(np.asarray(before_settle['linear_velocity']))) <= .02
        and float(np.linalg.norm(np.asarray(final['linear_velocity']))) <= .02
        and float(np.linalg.norm(np.asarray(before_settle['angular_velocity']))) <= .1
        and float(np.linalg.norm(np.asarray(final['angular_velocity']))) <= .1
        and memory['place_angle_change_rad'] <= .02
        and float(np.linalg.norm(np.asarray(final['position'])-before_settle['position'])) <= .003)
    if memory['stable_place_observed'] is not True:
        raise ValueError('native stable support, hand separation or original-height return not established')
    if carry.get('ok') is not True or memory.get('actual_held_execution',{}).get('ok') is not True:
        raise ValueError('actual held collision-aware plan/execution not passed; physical return preserved')
    api.mark('unscored_contact_lift_place_closed')

def execute_selected_pick_candidate(api, memory, selected):
    point = np.asarray(selected['pose']['position'])
    wrist = quat_rotation(selected['pose']['quaternion_wxyz'])
    pre = np.asarray(selected['pregrasp_pose']['position'])
    pre_rotation = quat_rotation(selected['pregrasp_pose']['quaternion_wxyz'])
    check_pick_target_stability(api, memory)
    source_waypoint(api,memory,pre,pre_rotation,'API_pregrasp')
    for step in range(1,25):
        check_pick_target_stability(api, memory)
        waypoint = point if step == 24 else pre+(point-pre)*(step/24.)
        source_waypoint(api,memory,waypoint,wrist,'API_insert_'+str(step))
    memory['pickup_commanded_API_pose'] = selected['pose']
    memory['pickup_endpoint_native_readback'] = api.get_robot_state()['arms']['right']['end_effector_pose']


def capture_pick_candidates(api, memory):
    target = api.get_task_context()['target_id']
    observed = api.observe()
    original = observed['world_fact']['physics']['objects'][target]
    segmented = api.segment_text('head', target)
    memory['pickup_target_segmentation'] = segmented
    if (segmented.get('ok') is not True or segmented.get('labels') != [target]
            or len(segmented.get('masks',[])) != 1):
        raise ValueError('actual pickup target lacks one visible native semantic mask')
    request = {'arm':'right','max_candidates':32,'backend':'native_geometry','approach_tilt_deg':70.,
        'geometry_source':'world_fact_box_corners','object_id':target}
    memory['pickup_generation_request'] = request
    generated = api.generate_grasps('head',segmented['masks'][0],arm='right',max_candidates=32,
        backend='native_geometry',approach_tilt_deg=70.,geometry_source='world_fact_box_corners',object_id=target)
    memory['pickup_candidates'] = generated
    memory['pickup_sensor_geometry_receipt'] = generated.get('sensor_geometry_receipt')
    memory['pickup_world_geometry'] = generated.get('world_geometry')
    if (generated.get('geometry_source') != 'world_fact_box_corners'
            or generated.get('uses_world_fact') is not True
            or generated.get('world_geometry',{}).get('object_id') != target
            or generated.get('world_geometry',{}).get('information_channel') != 'world_fact'
            or generated.get('sensor_geometry_receipt',{}).get('information_channel') != 'robot_observable'):
        raise ValueError('pickup requires separate actual sensor and explicit offline world geometry receipts')
    memory['pickup_target_reference'] = original
    if (generated.get('ok') is not True or generated.get('pose_contract') != 'native_tcp'
            or generated.get('arm') != 'right' or not generated.get('grasps')):
        raise ValueError('target native TCP candidate generation did not return a usable set')
    for candidate in generated['grasps']:
        if (candidate.get('geometry_source') != 'world_fact_box_corners'
                or candidate.get('source_object_id') != target or candidate.get('uses_world_fact') is not True
                or candidate.get('pose_contract') != 'native_tcp' or candidate.get('arm') != 'right'
                or candidate.get('embodiment') != 'pal_tiago_dual'
                or candidate['pose'].get('frame') != 'world'
                or candidate['pregrasp_pose'].get('frame') != 'world'
                or candidate.get('grasp_verified') is not False
                or candidate.get('collision_verified') is not False):
            raise ValueError('pickup candidate native TCP/provenance contract differs')
    memory['pickup_capture_native_time'] = api.get_robot_state()['timestamp_s']
    memory['pickup_candidate_poses_changed_in_program'] = False


def check_pick_target_stability(api, memory):
    target = api.get_task_context()['target_id']
    current = api.observe()['world_fact']['physics']['objects'][target]
    original = memory['pickup_target_reference']
    distance = float(np.linalg.norm(np.asarray(current['position'])-original['position']))
    angle = rotation_distance(quat_rotation(current['quaternion_wxyz']),quat_rotation(original['quaternion_wxyz']))
    memory['pickup_latest_target_drift'] = {'position_m':distance,'rotation_rad':angle,
        'position_limit_m':.003,'rotation_limit_rad':.04,'source':'actual native target readback'}
    if distance > .003 or angle > .04:
        raise ValueError('captured API target moved beyond unchanged source pickup accuracy')
    return current


def pickup_pose_frame(pose):
    position = np.asarray(pose['position'])
    quaternion = np.asarray(pose['quaternion_wxyz'])
    if (position.shape != (3,) or quaternion.shape != (4,)
            or not bool(np.all(np.isfinite(position))) or not bool(np.all(np.isfinite(quaternion)))
            or abs(float(np.linalg.norm(quaternion))-1.) > 1e-6):
        raise ValueError('pickup API pose needs finite position and unit quaternion')
    return pickup_rigid_matrix(pose_frame(pose))


def pickup_rigid_matrix(matrix):
    if (matrix.shape != (4,4) or not bool(np.all(np.isfinite(matrix)))
            or not bool(np.allclose(matrix[3],[0.,0.,0.,1.],atol=1e-6,rtol=0.))):
        raise ValueError('pickup API pose must be a finite homogeneous transform')
    rotation = matrix[:3,:3]
    determinant = float(np.dot(np.cross(rotation[:,0],rotation[:,1]),rotation[:,2]))
    if (not bool(np.allclose(rotation.T @ rotation,np.eye(3),atol=1e-6,rtol=0.))
            or abs(determinant-1.) > 1e-6):
        raise ValueError('pickup API pose must retain a rigid source rotation')
    return matrix


def pickup_open_jaw_clearance(candidate,parcel):
    # Frozen source geometry prior, not a scene state or grasp certificate.
    # assets/robots/pal_tiago_dual/grasp_calibration.json closure=0 samples,
    # canonical calibration hash below (the backend also verifies its source
    # robot description, meshes and profile hashes before producing poses).
    if candidate.get('calibration_hash') != 'sha256:8889e450c9355050c2f28f90193059831aa08d3b84fc3786f2a081a70dfc2767':
        raise ValueError('pickup open-jaw source calibration differs from frozen geometry')
    apertures = [[0.,.05926454840369968],[.05,.08130436899259913]]
    matched = [row[1] for row in apertures if abs(candidate['calibration_plane_forward_m']-row[0]) < 1e-9]
    if len(matched) != 1:
        raise ValueError('pickup candidate lacks a frozen source open-jaw plane')
    corners = np.asarray(parcel['corners'])
    jaw = pickup_pose_frame(candidate['jaw_pose'])
    tcp = pickup_pose_frame(candidate['pose'])
    pickup_pose_frame(candidate['pregrasp_pose'])
    relation = pickup_rigid_matrix(np.asarray(candidate['tcp_to_jaw']))
    source_relation = np.asarray([[0.,-1.,0.,0.],[1.,0.,0.,0.],
        [0.,0.,1.,candidate['calibration_plane_forward_m']],[0.,0.,0.,1.]])
    if not bool(np.allclose(relation,source_relation,atol=1e-6,rtol=0.)):
        raise ValueError('pickup API TCP-to-jaw transform differs from frozen source geometry')
    if (corners.shape != (8,3) or not bool(np.all(np.isfinite(corners)))
            or relation.shape != (4,4) or not bool(np.all(np.isfinite(relation)))
            or not bool(np.allclose(tcp @ relation,jaw,atol=1e-6,rtol=0.))):
        raise ValueError('pickup needs complete measured box corners and original rigid API jaw frame')
    closing = jaw[:3,0]
    if (not bool(np.all(np.isfinite(jaw))) or abs(float(np.linalg.norm(closing))-1.) > 1e-6):
        raise ValueError('pickup native API jaw frame is invalid')
    projected = (corners-jaw[:3,3]) @ closing
    lower,upper = float(np.min(projected)),float(np.max(projected))
    half_aperture = matched[0]/2.
    left_clearance,right_clearance = lower+half_aperture,half_aperture-upper
    clearance = min(left_clearance,right_clearance)
    return {'accepted':clearance >= .003,'minimum_clearance_m':clearance,
        'required_clearance_m':.003,'object_interval_in_jaw_m':[lower,upper],
        'object_center_offset_m':(lower+upper)/2.,'open_aperture_m':matched[0],
        'source':'full native world-fact box corners and frozen source open-jaw geometry',
        'scope':'closing-axis feasibility only; native collision/contact validation still required'}


def choose_pick_candidate(api, memory):
    check_pick_target_stability(api, memory)
    profile = api.knowledge('robot_profile')
    names = profile['joint_groups']['right_arm']
    state = api.get_robot_state()
    seed = {name:state['joint_positions'][name] for name in names}
    reserve = {name:[.08,.08] for name in names}
    checks = []
    eligible = []
    for index,candidate in enumerate(memory['pickup_candidates']['grasps']):
        clearance = pickup_open_jaw_clearance(candidate,memory['pickup_target_reference'])
        if clearance['accepted'] is not True:
            checks.append({'candidate_index':index,'open_jaw_clearance':clearance,
                'pregrasp_strict_accepted':False,'grasp_strict_accepted':False,
                'source_IK_not_called':'full object does not clear the open source jaw'})
            continue
        pre = candidate['pregrasp_pose']
        pre_answer = api.solve_ik({'right':{'position':pre['position'],
            'rotation':quat_rotation(pre['quaternion_wxyz']).tolist()}},
            seed_joints=seed,max_nfev=300,joint_limit_reserve=reserve)
        quality = pre_answer['quality']
        pre_ok = bool(quality['converged'] and quality['position_errors_m']['right'] <= .003
            and quality['rotation_errors_rad']['right'] <= .04)
        row = {'candidate_index':index,'open_jaw_clearance':clearance,
            'pregrasp_source_ik_quality':quality,'pregrasp_strict_accepted':pre_ok}
        if pre_ok:
            grasp = candidate['pose']
            answer = api.solve_ik({'right':{'position':grasp['position'],
                'rotation':quat_rotation(grasp['quaternion_wxyz']).tolist()}},
                seed_joints={name:pre_answer['joint_positions'][name] for name in names},
                max_nfev=300,joint_limit_reserve=reserve)
            quality = answer['quality']
            accepted = bool(quality['converged'] and quality['position_errors_m']['right'] <= .003
                and quality['rotation_errors_rad']['right'] <= .04)
            row['grasp_source_ik_quality'] = quality
            row['grasp_strict_accepted'] = accepted
            if accepted:
                eligible.append(candidate)
        checks.append(row)
    memory['pickup_candidate_ik_checks'] = checks
    check_pick_target_stability(api, memory)
    selected = api.select_grasp({'ok':True,'grasps':eligible},strategy='highest_score')
    if selected is None:
        raise ValueError('no original API candidate passed full-object open-jaw clearance and strict source IK')
    memory['pickup_selected'] = selected
    memory['grasp_proposal'] = selected
    selected_index = None
    for index,candidate in enumerate(memory['pickup_candidates']['grasps']):
        if candidate == selected:
            selected_index = index
    if selected_index is None:
        raise ValueError('selector changed the source API candidate')
    memory['pickup_selected_source_index'] = selected_index
    memory['pickup_selection_contract'] = 'explicit offline world-geometry original API pose -> full-object source open-jaw clearance -> strict source IK -> original native joint plan/execution; no jaw/tilt/offset reapplied'
    return selected


def policy(api,memory,public_task):
    state=api.get_robot_state()
    if state['embodiment']!='pal_tiago_dual':
        raise ValueError('this diagnostic requires the actual TIAGO embodiment')
    capture_pick_candidates(api,memory)
    memory['set_gripper'] = require_ok(api.set_gripper(.9,arm='right',max_steps=400),'explicit single gripper setter')
    memory['set_grippers'] = require_ok(api.set_grippers({'left':1.,'right':1.}),'explicit same-tick gripper setter')
    shared_tool_checks(api, memory, public_task)
    state=api.get_robot_state()
    memory['task_context']=api.get_task_context()
    memory['torso_move']=require_ok(api.move_torso(state['joint_positions']['torso_lift_joint']+.02),'torso move')
    memory['torso_reset']=require_ok(api.reset_torso(),'canonical torso home')
    memory['empty_open_before_close']=require_ok(api.open_gripper(arm='right'),'empty opening')
    memory['empty_close']=require_ok(api.close_gripper(arm='right',max_steps=400),'empty closure')
    memory['empty_open']=require_ok(api.open_gripper(arm='right'),'empty reopening')
    clock=api.get_robot_state()['timestamp_s']
    memory['blocked_navigation']=api.navigate_to_pose(100.,100.,0.)
    memory['blocked_navigation_no_action']=api.get_robot_state()['timestamp_s']==clock
    if memory['blocked_navigation'].get('ok') is True or not memory['blocked_navigation_no_action']:
        raise ValueError('blocked route was not rejected before physical actions')
    contact_check(api,memory)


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
    segmented = api.segment_text('head', api.get_task_context()['target_id'])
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
        if memory['dual_execution']['ok']:
            memory['dual_readback_errors_rad'] = {arm:max(abs(a-b) for a,b in zip(memory['dual_execution']['robot_state']['arms'][arm]['joint_positions'],values[-1])) for arm,values in plan['trajectory']['joint_positions'].items()}
    memory['dual_measured_displacements_rad'] = {arm:max(abs(a-b) for a,b in zip(memory.get('dual_execution',{}).get('robot_state',{}).get('arms',{}).get(arm,{}).get('joint_positions',[]), memory['dual_start_state']['arms'][arm]['joint_positions'])) for arm in ['left','right']}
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
