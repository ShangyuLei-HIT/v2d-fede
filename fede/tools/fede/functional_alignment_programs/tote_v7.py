"""Unscored G1/TIAGO tote combination, derived from native v6 development source.

Reuses the original authored physical controller on this fresh root and records
actual failures. A functional combination is not a completed exchange claim.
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

def policy_tools(api, memory, public_task):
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
    memory['dual_plan'] = plan_summary(plan)
    if plan['ok']:
        memory['dual_execution'] = api.execute_trajectory(plan['trajectory'])
        if memory['dual_execution']['ok']:
            memory['dual_readback_errors_rad'] = {arm:max(abs(a-b) for a,b in zip(memory['dual_execution']['robot_state']['arms'][arm]['joint_positions'],values[-1])) for arm,values in plan['trajectory']['joint_positions'].items()}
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
    state = api.get_robot_state()
    if state['embodiment'] == 'pal_tiago_dual':
        torso = state['joint_positions']['torso_lift_joint']
        high = api.knowledge('robot_profile')['joints']['torso_lift_joint']['control_limits'][1]
        memory['torso_move'] = api.move_torso(torso+.02 if torso+.02 <= high else torso-.02)
        memory['torso_reset'] = api.reset_torso()
    else:
        memory['torso_applicability'] = api.move_torso(0.)
    memory['empty_close'] = api.close_gripper(arm='left', max_steps=250)
    memory['empty_open'] = api.open_gripper(arm='left')
    memory['set_gripper'] = api.set_gripper(1., arm='right')
    memory['set_grippers'] = api.set_grippers({'left':1., 'right':1.})
    base = api.get_base_pose()
    goal = None
    memory['navigation_candidates'] = []
    for distance in ([.25, .18, .4] if state['embodiment']=='g1_dex3' else [.08, .06, .12, .18]):
        for offset in [0., math.pi/2., -math.pi/2., math.pi]:
            candidate = [base[0]+distance*math.cos(base[2]+offset),base[1]+distance*math.sin(base[2]+offset),base[2]]
            route = api.plan_navigation(candidate[:2])
            memory['navigation_candidates'].append({'goal':candidate,'plan':route})
            if route['route_exists'] and route['snap_distance_m'] <= .015:
                goal = candidate
                break
        if goal is not None:
            break
    if goal is not None:
        memory['navigation'] = api.navigate_to_pose(goal[0],goal[1],goal[2],tolerance_m=(.1 if state['embodiment']=='g1_dex3' else .015))
    else:
        memory['navigation'] = {'ok':False,'reason':'no exact reachable test route'}
    memory['base_free'] = api.base_pose_is_free(base[0],base[1])
    clock = api.get_robot_state()['timestamp_s']
    memory['blocked_navigation'] = api.navigate_to_pose(100., 100., 0.)
    memory['blocked_navigation_no_action'] = api.get_robot_state()['timestamp_s'] == clock
    memory['base_after'] = api.get_base_pose()
    memory['base_displacement_m'] = math.hypot(memory['base_after'][0]-base[0], memory['base_after'][1]-base[1])
    memory['final_state'] = api.get_robot_state()
    api.mark('functional_alignment_native_tools_closed')

# Continue the existing authored controller on the same physical root. Stop
# after the original loaded tote is physically placed; no exchange claim.
def held_arms(value):
    contacts = value.get('held_by') or value.get('hand_contacts',[])
    return [arm for arm in ['left','right'] if any(arm in str(link) for link in contacts)]

def native_tote_combination(api,memory,public_task):
    observation = api.observe()
    contract = api.knowledge('initial_contract')
    memory['combination_public_task'] = public_task
    goal = public_task['goal']
    targets = goal.get('targets')
    identity = targets[0]['old_bin_id'] if targets else goal['old_bin_id']
    destination = targets[0]['destination_id'] if targets else goal['destination_id']
    initial = observation['world_fact']['tote_exchange']['bins'][identity]
    memory['combination_scope'] = 'unscored loaded-tote lift/carry/place tools; complete exchange decided only by unchanged native grader'
    memory['combination_task_success_claimed'] = False
    memory['combination_initial_world'] = observation['world_fact']['tote_exchange']
    memory['combination_initial_tote'] = initial
    memory['combination_initial_observation_clock'] = api.get_robot_state()['timestamp_s']
    memory['combination_initial_contract_available'] = bool(contract)
    memory['combination_controller_states'] = []
    lifted = False
    placed = False
    for index in range(12000):
        observation = api.observe()
        tote = observation['world_fact']['tote_exchange']['bins'][identity]
        arms = held_arms(tote)
        if not lifted and len(arms)==2 and tote['position'][2]-initial['position'][2] >= .07 and tote.get('support_id') is None:
            lifted = True
            memory['combination_lifted_tote'] = tote
            memory['combination_lifted_world'] = observation['world_fact']['tote_exchange']
            memory['combination_actual_lift_m'] = tote['position'][2]-initial['position'][2]
            memory['combination_contact_close'] = api.close_gripper(arm='left',max_steps=250)
            state = api.get_robot_state()
            goals = {}
            for arm in ['left','right']:
                pose = state['arms'][arm]['end_effector_pose']
                pose['position'][2] += .02
                goals[arm] = pose
            planned = api.plan_synchronized_motion(goals,strategy={'trajectory_planner':'curobo'})
            memory['actual_held_plan'] = plan_summary(planned)
            memory['combination_carried_geometry'] = memory['actual_held_plan'].get('attachments',[])
            memory['combination_contained_geometry_ids'] = [row['object_id'] for row in memory['combination_carried_geometry'] if row.get('contained_by')==identity]
            if planned['ok']:
                memory['actual_held_execution'] = api.execute_trajectory(planned['trajectory'])
            memory['combination_after_held_plan'] = api.observe()['world_fact']['tote_exchange']['bins'][identity]
        # The original source controller's native release occurs at the old
        # tote destination, never at the original shelf. Detect its actual
        # displacement and contact-free rest without overriding its phases.
        if lifted and not arms and tote.get('support_id') == destination:
            for count in range(10):
                api.command({'hold_ticks':6})
            before = api.observe()['world_fact']['tote_exchange']['bins'][identity]
            for count in range(10):
                api.command({'hold_ticks':6})
            final_world = api.observe()['world_fact']['tote_exchange']
            final = final_world['bins'][identity]
            memory['combination_placed_world'] = final_world
            memory['combination_placed_tote_before'] = before
            memory['combination_placed_tote_final'] = final
            memory['combination_place_motion_m'] = float(np.linalg.norm(np.asarray(final['position'])-before['position']))
            orientation_dot = abs(sum(a*b for a,b in zip(before['quaternion_xyzw'],final['quaternion_xyzw'])))
            memory['combination_place_rotation_rad'] = 2*math.acos(min(1.,orientation_dot))
            placed = bool(not held_arms(before) and not held_arms(final)
                and before.get('support_id') == destination and final.get('support_id') == destination
                and float(np.linalg.norm(np.asarray(before['linear_velocity']))) <= .02
                and float(np.linalg.norm(np.asarray(final['linear_velocity']))) <= .02
                and float(np.linalg.norm(np.asarray(before['angular_velocity']))) <= .1
                and float(np.linalg.norm(np.asarray(final['angular_velocity']))) <= .1
                and memory['combination_place_rotation_rad'] <= .02
                and memory['combination_place_motion_m'] <= .003)
            memory['combination_stable_placement'] = placed
            break
        command = api.controller_step(observation,public_task)
        status = api.controller_status()
        if not memory['combination_controller_states'] or memory['combination_controller_states'][-1] != status:
            memory['combination_controller_states'].append(status)
        if command is None:
            memory['combination_controller_stop'] = status
            break
        api.command(command)
    memory['combination_lift_observed'] = lifted
    if not lifted or not placed:
        raise ValueError('native contact, lift and stable placement combination incomplete')
    if memory['combination_contact_close'].get('ok') is not True:
        raise ValueError('native contact-close helper has not passed')
    if memory['actual_held_plan'].get('ok') is not True or memory.get('actual_held_execution',{}).get('ok') is not True:
        raise ValueError('actual carried geometry path has not passed; source placement evidence preserved')
    api.mark('unscored_tote_tool_combination_closed')

def policy(api,memory,public_task):
    policy_tools(api,memory,public_task)
    native_tote_combination(api,memory,public_task)
